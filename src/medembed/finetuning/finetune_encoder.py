"""CPU partial fine-tuning of the pinned BiomedCLIP visual encoder.

Only the final transformer block and binary classification head may change.
Frozen-prefix token caches are independent of labels and optimizer state.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from ..paths import project_root
from ..core import (atomic_write, average, digest, initialization, load_encoder,
                      one_image_per_patient, patients, sample_patients, scores,
                      write_arrays, write_json)

BASE = project_root()
OUT = BASE / 'runs/encoder-finetuning'
SEEDS = [17, 29, 43]
RATES = [0.0003, 0.001, 0.003]
EPOCHS = [1, 5, 10]
METHODS = ['frozen_random', 'frozen_text', 'partial_random', 'partial_text']
EXT_COLUMNS = [0, 1, 2, 4]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def save_torch(path, state):
    atomic_write(path, lambda f: torch.save(state, f), 'wb')


def setup():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    config = json.loads((BASE/'runs/full/protocol.json').read_text())
    manifest = json.loads((BASE/'runs/full/manifest.json').read_text())
    for value in manifest['source'].values():
        assert sha(value['path']) == value['sha256']
    rows = one_image_per_patient(manifest['splits']['train'], 320)
    pool = patients(rows)
    subsets = {str(seed): list(map(int, sample_patients(pool, seed, 500))) for seed in SEEDS}
    selected = set(sum(subsets.values(), []))
    train = [r for r in rows if r['patient'] in selected]
    splits = {'train': train,
              'validation': one_image_per_patient(manifest['splits']['validation'], 321),
              'expert': manifest['splits']['test']}
    for split, group in splits.items():
        splits[split] = [{**r, 'path': 'data/CheXpert-v1.0-small/'+r['image']} for r in group]
    annotations = json.loads((BASE/'runs/chestxdet-corrected/annotations.json').read_text())
    hashes = json.loads((BASE/'runs/chestxdet-corrected/image-manifest.json').read_text())['images']
    ext_labels = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Effusion']
    external = []
    for item in annotations:
        name = item['file_name']; path = BASE/'runs/chestxdet/images'/name
        assert sha(path) == hashes[name]
        external.append({'image': name, 'path': str(path.relative_to(BASE)), 'patient': None,
                         'y': [int(label in item['syms']) for label in ext_labels]})
    splits['external'] = external
    assert [len(splits[x]) for x in ('validation','expert','external')] == [6453,202,553]
    assert not (set(patients(train)) & set(patients(splits['validation'])))
    assert not (set(patients(train)) & set(patients(splits['expert'])))
    for group in splits.values():
        for r in group:
            assert (BASE/r['path']).is_file(), r['path']
            r['sha256'] = sha(BASE/r['path'])
    protocol = {'model': config['model'], 'revision': config['revision'],
        'analysis_status': 'additional exploratory experiment; evaluation sets previously used',
        'train_patients_per_seed': 500, 'seeds': SEEDS, 'methods': METHODS,
        'head_learning_rates': RATES, 'encoder_rate_ratio': 0.01,
        'epochs': EPOCHS, 'optimizer': 'AdamW', 'betas': [0.9,0.999], 'eps': 1e-8,
        'weight_decay_matrices': 0.01, 'weight_decay_bias_norm': 0,
        'batch_size': 64, 'microbatch': 8, 'image_batch': 8,
        'dtype': 'float32', 'augmentation': 'deterministic pretrained evaluation transform',
        'trainable_encoder': 'visual.trunk.blocks[-1] only',
        'frozen': 'all other encoder parameters, including final norm and visual projection; text encoder',
        'selection': 'mean validation macro-AP across three seeds, separately per method; ties <=1e-12: earlier epoch then lower rate',
        'loss': 'masked BCE sum / max(1, known labels in the entire effective batch)',
        'bootstrap_replicates': 5000, 'bootstrap_seeds': [2407,2408],
        'bootstrap_units': ['CheXpert patient','ChestX-Det image'],
        'simultaneous_family': 'four contrasts on each of two evaluation datasets (8 total)',
        'fixed_training_seeds_and_tuning_in_bootstrap': True,
        'source_manifest_sha256': sha(BASE/'runs/full/manifest.json'),
        'source_protocol_sha256': sha(BASE/'runs/full/protocol.json'),
        'external_annotations_sha256': sha(BASE/'runs/chestxdet-corrected/annotations.json')}
    bundle = {'labels': manifest['labels'], 'subsets': subsets, 'splits': splits}
    protocol['manifest_sha256'] = digest(bundle)
    if (OUT/'protocol.json').exists():
        assert json.loads((OUT/'protocol.json').read_text()) == protocol, 'Protocol changed; use a new output directory'
        assert json.loads((OUT/'manifest.json').read_text()) == bundle
    else:
        write_json(OUT/'manifest.json', bundle); write_json(OUT/'protocol.json', protocol)
    return config, protocol, bundle


def prefix(visual, images):
    trunk = visual.trunk
    x = trunk.norm_pre(trunk.patch_drop(trunk._pos_embed(trunk.patch_embed(images))))
    return trunk.blocks[:-1](x)


def tail_reference(visual, tokens):
    trunk = visual.trunk
    x = trunk.norm(trunk.blocks[-1](tokens))
    return F.normalize(visual.head(trunk.forward_head(x)), dim=-1)


def tail_cls(visual, tokens):
    """Exact CLS-only last-block computation; patch output tokens are discarded by pooling.

    Computing query and MLP rows for discarded patch outputs is unnecessary.
    The equivalence in both output and parameter gradients is tested before use.
    """
    trunk = visual.trunk; block = trunk.blocks[-1]; attn = block.attn
    z = block.norm1(tokens); d = z.shape[-1]; heads = attn.num_heads; hd = attn.head_dim
    bias = attn.qkv.bias
    q = F.linear(z[:, :1], attn.qkv.weight[:d], None if bias is None else bias[:d]).reshape(len(z),1,heads,hd).transpose(1,2)
    kv = F.linear(z, attn.qkv.weight[d:], None if bias is None else bias[d:])
    k,v = kv.reshape(len(z),z.shape[1],2,heads,hd).permute(2,0,3,1,4).unbind(0)
    q = attn.q_norm(q); k = attn.k_norm(k)
    x = F.scaled_dot_product_attention(q,k,v,dropout_p=0).transpose(1,2).reshape(len(z),1,d)
    x = attn.proj_drop(attn.proj(attn.norm(x)))
    x = tokens[:, :1] + block.drop_path1(block.ls1(x))
    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
    return F.normalize(visual.head(trunk.forward_head(trunk.norm(x))), dim=-1)


@torch.enable_grad()
def verify_tail(visual, tokens):
    assert visual.trunk.global_pool == 'token' and visual.trunk.attn_pool is None
    for module in visual.modules():
        if isinstance(module, nn.Dropout):
            assert module.p == 0, 'Caching/CLS optimization requires deterministic dropout-free visual model'
        if hasattr(module, 'drop_prob'):
            assert module.drop_prob == 0
    for p in visual.parameters(): p.requires_grad_(False)
    block = visual.trunk.blocks[-1]
    for p in block.parameters(): p.requires_grad_(True)
    tokens = tokens[:2].clone()
    expected = tail_reference(visual, tokens)
    weights = torch.linspace(-1,1,expected.numel()).reshape_as(expected)
    (expected*weights).sum().backward()
    gradients = [p.grad.detach().clone() for p in block.parameters()]
    visual.zero_grad(set_to_none=True)
    actual = tail_cls(visual, tokens)
    (actual*weights).sum().backward()
    error = float((expected-actual).abs().max().detach())
    assert torch.allclose(expected, actual, atol=1e-5, rtol=1e-5), error
    grad_error = max(float((p.grad-g).abs().max()) for p,g in zip(block.parameters(),gradients))
    for p,g in zip(block.parameters(),gradients):
        assert torch.allclose(p.grad,g,atol=2e-5,rtol=2e-4), grad_error
    visual.zero_grad(set_to_none=True)
    for p in visual.parameters(): p.requires_grad_(False)
    return {'output_max_error': error, 'parameter_gradient_max_error': grad_error}


def cache(config, protocol, bundle):
    started = time.perf_counter()
    model, transform, tokenizer = load_encoder(config, 'cpu')
    model.eval()
    from ..core import encode_prompts
    short, _ = encode_prompts(model,tokenizer,config,'cpu')
    write_arrays(OUT/'prototypes.npz', short=short)
    visual = model.visual
    # Retain only the visual model; no text gradients or text training occur.
    del model, tokenizer
    base_sha = digest({k: hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in visual.state_dict().items()})
    timings = {}
    for split, rows in bundle['splits'].items():
        directory = OUT/'cache'/split; directory.mkdir(parents=True,exist_ok=True)
        state_path = directory/'progress.json'
        identity = digest([protocol, rows, base_sha])
        state = json.loads(state_path.read_text()) if state_path.exists() else {'identity': identity,'completed': 0,'elapsed_seconds':0}
        assert state['identity'] == identity
        mode = 'r+' if state_path.exists() else 'w+'
        if state.get('done'):
            assert sha(directory/'tokens.npy') == state['tokens_sha256']
            assert sha(directory/'features.npy') == state['features_sha256']
            timings[split] = state['elapsed_seconds']; continue
        tokens_array = np.lib.format.open_memmap(directory/'tokens.npy',mode=mode,dtype=np.float32,shape=(len(rows),197,768))
        features = np.lib.format.open_memmap(directory/'features.npy',mode=mode,dtype=np.float32,shape=(len(rows),512))
        phase_start = time.perf_counter(); previous_time = state['elapsed_seconds']
        for offset in range(state['completed'],len(rows),8):
            selected = rows[offset:offset+8]
            images = []
            for row in selected:
                path=BASE/row['path']; assert sha(path)==row['sha256']
                with Image.open(path) as im:images.append(transform(im.convert('RGB')))
            images = torch.stack(images)
            with torch.no_grad():
                tokens = prefix(visual,images)
                result = tail_reference(visual,tokens)
                if offset == 0:
                    direct = F.normalize(visual(images),dim=-1)
                    assert torch.allclose(result,direct,atol=1e-5,rtol=1e-5)
                    if split == 'train':
                        parity = verify_tail(visual,tokens)
                        write_json(OUT/'cache-equivalence.json',parity)
                tokens_array[offset:offset+len(selected)] = tokens.numpy()
                features[offset:offset+len(selected)] = result.numpy()
            tokens_array.flush();features.flush()
            state.update(completed=offset+len(selected),elapsed_seconds=previous_time+time.perf_counter()-phase_start)
            write_json(state_path,state)
            if offset%128 == 0:
                print(f'CACHE {split}: {state["completed"]}/{len(rows)}; {state["elapsed_seconds"]:.1f}s',flush=True)
        state.update(done=True,tokens_sha256=sha(directory/'tokens.npy'),features_sha256=sha(directory/'features.npy'))
        write_json(state_path,state); timings[split]=state['elapsed_seconds']
    save_torch(OUT/'visual-base.pt', visual.state_dict())
    write_json(OUT/'cache-completion.json',{'protocol_sha256':digest(protocol),'visual_state_digest':base_sha,
        'timings_seconds':timings,'wall_seconds_this_invocation':time.perf_counter()-started,
        'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})


def arrays(bundle):
    return {split:{'tokens':np.load(OUT/'cache'/split/'tokens.npy',mmap_mode='r'),
                   'features':np.load(OUT/'cache'/split/'features.npy',mmap_mode='r'),
                   'y':np.array([r['y'] for r in rows],dtype=np.float32)} for split,rows in bundle['splits'].items()}


def bce_sum(logits, targets):
    known = targets>=0
    return (F.binary_cross_entropy_with_logits(logits,targets.clamp(min=0),reduction='none')*known).sum()


def head_from(short, seed, kind):
    start=initialization(short,seed)[kind]
    head=nn.Linear(512,5)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(start[:-1].T).float());head.bias.zero_()
    return head


def optimizer_for(visual, head, partial, rate):
    groups=[]
    modules=[(head,rate)]+([(visual.trunk.blocks[-1],rate*0.01)] if partial else [])
    for module,lr in modules:
        params=list(module.named_parameters())
        for decay in [False,True]:
            selected=[p for _,p in params if (p.ndim>=2)==decay]
            if selected: groups.append({'params':selected,'lr':lr,'weight_decay':0.01 if decay else 0.})
    return torch.optim.AdamW(groups,betas=(0.9,0.999),eps=1e-8,foreach=False)


def predictions(visual,head,data,partial,columns=None):
    head.eval();visual.eval()
    active=np.flatnonzero((data['y']>=0).any(axis=1))
    out=np.zeros((len(data['y']),5 if columns is None else len(columns)),dtype=np.float32)
    with torch.no_grad():
        for offset in range(0,len(active),32):
            ids=active[offset:offset+32]
            values=data['tokens' if partial else 'features'][ids]
            x=torch.from_numpy(np.array(values))
            if partial:x=tail_cls(visual,x)
            z=head(x).numpy()
            out[ids]=z if columns is None else z[:,columns]
    return out


def train(config,protocol,bundle):
    assert json.loads((OUT/'cache-completion.json').read_text())['protocol_sha256']==digest(protocol)
    data=arrays(bundle)
    model,_,_=load_encoder(config,'cpu');visual=model.visual;del model
    base=torch.load(OUT/'visual-base.pt',weights_only=True)
    for p in visual.parameters():p.requires_grad_(False)
    short=np.load(OUT/'prototypes.npz')['short']
    equivalence=verify_tail(visual,torch.from_numpy(np.array(data['train']['tokens'][:2])))
    write_json(OUT/'train-equivalence.json',{**equivalence,'implementation_sha256':sha(__file__),
        'prototypes_sha256':sha(OUT/'prototypes.npz')})
    train_index={r['patient']:i for i,r in enumerate(bundle['splits']['train'])}
    for method in METHODS:
        partial=method.startswith('partial');kind=method.split('_')[1]
        for rate in RATES:
            for seed in SEEDS:
                key=f'{method}-lr{rate:g}-seed{seed}'
                directory=OUT/'candidates'/key;directory.mkdir(parents=True,exist_ok=True)
                if (directory/'complete.json').exists():continue
                torch.manual_seed(seed);np.random.seed(seed)
                visual.load_state_dict(base);visual.eval()
                for p in visual.parameters():p.requires_grad_(False)
                if partial:
                    for p in visual.trunk.blocks[-1].parameters():p.requires_grad_(True)
                frozen_before={k:sha_tensor(v) for k,v in visual.state_dict().items() if not k.startswith('trunk.blocks.11.')}
                head=head_from(short,seed,kind);opt=optimizer_for(visual,head,partial,rate)
                indices=np.array([train_index[p] for p in bundle['subsets'][str(seed)]])
                generator=np.random.default_rng(seed)
                epoch=1;offset=0;order=generator.permutation(len(indices));history=[];elapsed=0.;updates=0
                checkpoint=directory/'latest.pt'
                if checkpoint.exists():
                    state=torch.load(checkpoint,weights_only=False)
                    assert state['protocol_sha256']==digest(protocol)
                    visual.trunk.blocks[-1].load_state_dict(state['block']);head.load_state_dict(state['head']);opt.load_state_dict(state['optimizer'])
                    generator.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
                    epoch=state['epoch'];offset=state['offset'];order=state['order'];history=state['history'];elapsed=state['elapsed'];updates=state['updates']
                phase_start=time.perf_counter()
                while epoch<=10:
                    head.train();visual.eval()
                    if partial:visual.trunk.blocks[-1].train()
                    for start in range(offset,len(order),64):
                        batch_indices=indices[order[start:start+64]]
                        count=max(1,int((data['train']['y'][batch_indices]>=0).sum()))
                        active_indices=batch_indices[(data['train']['y'][batch_indices]>=0).any(axis=1)]
                        opt.zero_grad(set_to_none=True)
                        if len(active_indices)==0:
                            for group in opt.param_groups:
                                for p in group['params']:p.grad=torch.zeros_like(p)
                        for micro in range(0,len(active_indices),8):
                            ids=active_indices[micro:micro+8]
                            x=torch.from_numpy(np.array(data['train']['tokens' if partial else 'features'][ids]))
                            y=torch.from_numpy(data['train']['y'][ids])
                            if partial:x=tail_cls(visual,x)
                            loss=bce_sum(head(x),y)/count
                            assert torch.isfinite(loss)
                            loss.backward()
                        for group in opt.param_groups:
                            for p in group['params']:assert p.grad is not None and torch.isfinite(p.grad).all()
                        opt.step();updates+=1
                        state={'protocol_sha256':digest(protocol),'block':visual.trunk.blocks[-1].state_dict(),
                            'head':head.state_dict(),'optimizer':opt.state_dict(),'numpy_rng':generator.bit_generator.state,
                            'torch_rng':torch.get_rng_state(),'epoch':epoch,'offset':start+64,'order':order,
                            'history':history,'elapsed':elapsed+time.perf_counter()-phase_start,'updates':updates}
                        # Epoch-boundary checkpoints bound disk traffic on the CPU host.
                        # An interrupted epoch is deterministically replayed from its start.
                    if epoch in EPOCHS:
                        z=predictions(visual,head,data['validation'],partial)
                        value=average(scores(data['validation']['y'],z),'ap')
                        history.append({'epoch':epoch,'macro_ap':value,'training_seconds':elapsed+time.perf_counter()-phase_start})
                        save_torch(directory/f'epoch-{epoch}.pt',{'block':visual.trunk.blocks[-1].state_dict(),'head':head.state_dict(),
                           'protocol_sha256':digest(protocol),'method':method,'seed':seed,'rate':rate,'epoch':epoch})
                        print(f'TRAIN {key} epoch={epoch} validation_AP={value:.6f}',flush=True)
                    epoch+=1;offset=0;order=generator.permutation(len(indices))
                    state.update(epoch=epoch,offset=offset,order=order,history=history,numpy_rng=generator.bit_generator.state,
                                 torch_rng=torch.get_rng_state(),elapsed=elapsed+time.perf_counter()-phase_start)
                    save_torch(checkpoint,state)
                assert all(sha_tensor(v)==frozen_before[k] for k,v in visual.state_dict().items() if k in frozen_before)
                changed=any(not torch.equal(v,base[k]) for k,v in visual.state_dict().items() if k.startswith('trunk.blocks.11.'))
                assert changed==partial
                write_json(directory/'complete.json',{'method':method,'seed':seed,'rate':rate,'history':history,'updates':updates,
                    'seconds':elapsed+time.perf_counter()-phase_start,'encoder_block_changed':changed,
                    'frozen_parameters_unchanged':True,'trainable_parameters':sum(p.numel() for group in opt.param_groups for p in group['params']),
                    'implementation_sha256':sha(__file__),
                    'frozen_parameter_digest':digest(frozen_before),
                    'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})


def sha_tensor(value):
    return hashlib.sha256(value.detach().numpy().tobytes()).hexdigest()


def weighted_ap_sorted(target, logits, weights):
    """AP at complete tied-score thresholds, for scores sorted descending."""
    ends = np.r_[np.flatnonzero(np.diff(logits)), len(target)-1]
    tp = np.cumsum(weights*target)[ends]
    total = np.cumsum(weights)[ends]
    precision = np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total!=0)
    return float(np.sum(np.diff(np.r_[0,tp])*precision)/tp[-1])


def analyze(config,protocol,bundle):
    data=arrays(bundle);records=[];selected={}
    for method in METHODS:
        choices=[]
        for rate in RATES:
            for epoch in EPOCHS:
                values=[]
                for seed in SEEDS:
                    record=json.loads((OUT/'candidates'/f'{method}-lr{rate:g}-seed{seed}'/'complete.json').read_text())
                    values.append(next(x['macro_ap'] for x in record['history'] if x['epoch']==epoch))
                choices.append({'rate':rate,'epoch':epoch,'validation_macro_ap':float(np.mean(values))})
        best_value=max(x['validation_macro_ap'] for x in choices)
        selected[method]=min([x for x in choices if best_value-x['validation_macro_ap']<=1e-12],key=lambda x:(x['epoch'],x['rate']))
    # Persist selection before reading expert/external predictions or metrics.
    write_json(OUT/'selection.json',{'protocol_sha256':digest(protocol),'selected':selected})
    model,_,_=load_encoder(config,'cpu');visual=model.visual;del model
    for p in visual.parameters():p.requires_grad_(False)
    all_predictions={};summary={}
    for method in METHODS:
        result={};partial=method.startswith('partial');choice=selected[method]
        for split in ['expert','external']:
            zs=[];per_seed=[]
            for seed in SEEDS:
                state=torch.load(OUT/'candidates'/f'{method}-lr{choice["rate"]:g}-seed{seed}'/f'epoch-{choice["epoch"]}.pt',weights_only=True)
                visual.trunk.blocks[-1].load_state_dict(state['block'])
                head=nn.Linear(512,5);head.load_state_dict(state['head'])
                z=predictions(visual,head,data[split],partial,EXT_COLUMNS if split=='external' else None)
                zs.append(z);cl=scores(data[split]['y'],z,with_auc=True)
                per_seed.append({'seed':seed,'macro_ap':average(cl,'ap'),'macro_auroc':average(cl,'auroc'),'classes':cl})
            all_predictions[f'{split}_{method}']=np.stack(zs)
            result[split]={'macro_ap':float(np.mean([x['macro_ap'] for x in per_seed])),
                'macro_auroc':float(np.mean([x['macro_auroc'] for x in per_seed])),'per_seed':per_seed}
        summary[method]=result
    write_arrays(OUT/'predictions.npz',**all_predictions,expert_y=data['expert']['y'],external_y=data['external']['y'],
        expert_patient=np.array([r['patient'] for r in bundle['splits']['expert']]))
    write_json(OUT/'metrics.json',{'protocol_sha256':digest(protocol),'selected':selected,'methods':summary})
    bootstrap(protocol,bundle,data,all_predictions,summary)


def bootstrap(protocol,bundle,data,pred,summary):
    # Weighted, paired AP recomputation with a shared resampling for every method.
    from sklearn.metrics import average_precision_score
    estimates=[];boot=[];names=['partial_text_minus_frozen_text','partial_random_minus_frozen_random',
                              'partial_text_minus_partial_random','interaction']
    def contrasts(ap):
        fr,ft,pr,pt=ap
        return np.array([pt-ft,pr-fr,pt-pr,(pt-ft)-(pr-fr)])
    for split,seed in [('expert',2407),('external',2408)]:
        y=data[split]['y'];group=np.array([r['patient'] for r in bundle['splits'][split]]) if split=='expert' else np.arange(len(y))
        units,inv=np.unique(group,return_inverse=True);rng=np.random.default_rng(seed)
        # Sort scores once; AP with weighted patient bootstrap uses cumulative sums.
        order={};target={}
        for method in METHODS:
            for rep in range(3):
                for j in range(y.shape[1]):
                    ids=np.flatnonzero(y[:,j]>=0);o=ids[np.argsort(-pred[f'{split}_{method}'][rep,ids,j],kind='stable')]
                    order[method,rep,j]=o;target[method,rep,j]=y[o,j]
        values=[]
        for b in range(5000):
            weights=rng.multinomial(len(units),np.full(len(units),1/len(units)))[inv]
            if any((weights*(y[:,j]==1)).sum()==0 or (weights*(y[:,j]==0)).sum()==0 for j in range(y.shape[1])):
                # Deterministic replacement; preserve the requested number of valid replicates.
                while any((weights*(y[:,j]==1)).sum()==0 or (weights*(y[:,j]==0)).sum()==0 for j in range(y.shape[1])):
                    weights=rng.multinomial(len(units),np.full(len(units),1/len(units)))[inv]
            aps=[]
            for method in METHODS:
                parts=[]
                for rep in range(3):
                    for j in range(y.shape[1]):
                        o=order[method,rep,j];t=target[method,rep,j];w=weights[o]
                        # Aggregate tied scores at their final threshold, exactly as sklearn AP.
                        logits=pred[f'{split}_{method}'][rep,o,j]
                        parts.append(weighted_ap_sorted(t,logits,w))
                aps.append(np.mean(parts))
            values.append(contrasts(aps))
            if b%1000==0:print('BOOTSTRAP',split,b,flush=True)
        original=contrasts([summary[m][split]['macro_ap'] for m in METHODS])
        estimates.extend([{'dataset':split,'contrast':n,'estimate':float(x)} for n,x in zip(names,original)])
        boot.append(np.array(values))
    distribution=np.column_stack(boot);point=np.array([x['estimate'] for x in estimates]);sd=distribution.std(axis=0,ddof=1)
    standardized=np.divide(np.abs(distribution-point),sd,out=np.zeros_like(distribution),where=sd>0)
    critical=float(np.quantile(standardized.max(axis=1),.95))
    for i,row in enumerate(estimates):
        row['ordinary_ci_95']=np.quantile(distribution[:,i],[.025,.975]).tolist()
        row['simultaneous_ci_95']=[float(point[i]-critical*sd[i]),float(point[i]+critical*sd[i])]
    write_arrays(OUT/'bootstrap.npz',contrasts=distribution)
    write_json(OUT/'uncertainty.json',{'family_size':8,'replicates':5000,'critical_value':critical,'contrasts':estimates})
    write_json(OUT/'completion.json',{'protocol_sha256':digest(protocol),'candidates':36,'selected_models':12,
        'implementation_sha256':sha(__file__),
        'base_visual_sha256':sha(OUT/'visual-base.pt'),
        'cache_equivalence_sha256':sha(OUT/'cache-equivalence.json'),
        'train_equivalence_sha256':sha(OUT/'train-equivalence.json'),
        'prototypes_sha256':sha(OUT/'prototypes.npz'),
        'environment':{'torch':torch.__version__,'threads':torch.get_num_threads(),'dtype':'float32','device':'cpu'},
        'metrics_sha256':sha(OUT/'metrics.json'),'predictions_sha256':sha(OUT/'predictions.npz'),
        'uncertainty_sha256':sha(OUT/'uncertainty.json')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','cache','train','analyze','run'])
    args=parser.parse_args();setup();config,protocol,bundle=prepare()
    for phase in (['cache','train','analyze'] if args.command=='run' else [args.command]):
        if phase!='prepare':globals()[phase](config,protocol,bundle)


if __name__=='__main__':main()
