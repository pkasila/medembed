"""Matched CheXpert comparison of text SGD and binary ports of LP+text/SS-Text.

Both protocols retain the original 24 cohorts, patient prefixes, three repeats,
and expert evaluation. The expert set is reused: every result is exploratory.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from . import robustness as robust
from ..core import (load_cache, digest, scores, average, initialization, objective,
                      write_arrays, write_json, with_bias)
from .peer_methods import lp_text, ss_text, unit

OUT=Path('runs/peer-comparison')
BUDGETS=(50,100,250,500)
CHECKPOINTS=(40,80,120,160,200)


def masked_loss(y,z):
    known=y>=0
    if not known.any(): return None
    return float((np.logaddexp(0,z[known])-y[known]*z[known]).mean())


def train_sgd(x,y,start,seed,rate,penalty):
    rng=np.random.default_rng(seed); w=start.copy(); offset=len(y)
    for _ in range(40):
        if offset>=len(y): order=rng.permutation(len(y));offset=0
        idx=order[offset:offset+64];offset+=64
        w-=rate*objective(w,x[idx],y[idx],penalty)[1]
    return w


def metric_summary(y,z,labels):
    per=[scores(y,a,with_auc=True) for a in z]
    return {'macro_ap':float(np.mean([average(a,'ap') for a in per])),
            'macro_auroc':float(np.mean([average(a,'auroc') for a in per])),
            'by_label':{label:{'ap':float(np.mean([a[i]['ap'] for a in per])),
                               'auroc':float(np.mean([a[i]['auroc'] for a in per])),
                               'positive':per[0][i]['positive'],'negative':per[0][i]['negative']}
                        for i,label in enumerate(labels)}}


def main():
    args=SimpleNamespace(full=Path('runs/full'),cache=Path('runs/cache'),image_batch=8,
                         device='cpu',root=Path('data/CheXpert-v1.0-small'))
    config,manifest,cohorts,reference=robust.design(args)
    data,short,_=load_cache(args,config,manifest)
    vx,vy,vp=data['validation'];tx,ty,groups,_=robust.acquire_evaluation(args,config,manifest)
    features=robust.encode_cohorts(args,config,cohorts,reference['source_manifest_sha256'])
    if not (OUT/'text.npz').exists():
        import torch
        from ..core import load_encoder
        model,_,tokenizer=load_encoder(config,'cpu')
        prompts=[]
        for short_name,*_ in config['prompts'].values():
            prompts += [f'Chest X-ray without {short_name}.',f'Chest X-ray with {short_name}.']
        with torch.inference_mode():
            vectors=model.encode_text(tokenizer(prompts),normalize=True).numpy().reshape(5,2,-1)
            scale=float(model.logit_scale.exp())
        write_arrays(OUT/'text.npz',vectors=vectors,scale=np.array(scale))
    with np.load(OUT/'text.npz') as text:
        vectors=text['vectors'];scale=float(text['scale'])
    np.testing.assert_allclose(vectors[:,1]-vectors[:,0],short,atol=1e-6,rtol=1e-5)
    source=json.loads((OUT/'upstream/sources.json').read_text())
    protocol={'source_manifest_sha256':digest(manifest),'cohort_protocol_sha256':digest(reference),
              'labels':manifest['labels'],'encoder':config['model'],'revision':config['revision'],
              'budgets':BUDGETS,'cohorts':24,'repeats':3,'lp_checkpoints':CHECKPOINTS,
              'source':source,'text_sha256':hashlib.sha256((OUT/'text.npz').read_bytes()).hexdigest(),
              'pretrained_logit_scale':scale,'bootstrap_replicates':2000,
              'regimes':{'shared_validation':'N support + same 6453 validation patients available to all; AP selection',
                         'total_budget':'N acquired patients per cohort; prefix floor(.8N) support, suffix tuning; checkpoint/hyperparameters selected only within that cohort, mean BCE over three repeats'},
              'binary_extension':'five independent 2-class tasks; mask unknown labels; negative and positive prompts unchanged',
              'lp_changes':['strict budget selection is independent per cohort; empty tuning mask uses first candidate',
                            'fixed two outcomes even if one is absent; absent outcome contributes 0 to alpha mean',
                            'zero known labels => original text head; reproducible uniform bias; float64 NumPy CPU',
                            'five fixed checkpoints; shared-validation common AP selection; total-budget independent per-cohort BCE selection',
                            'retain released accumulating alpha gradient and momentum .9'],
              'ss_changes':['zero known labels => text fallback; missing outcome handled as zero visual contribution',
                            'retain released lambda/temperature and 2*w-mean(w) repulsion',
                            'evaluate stable positive-minus-negative logits instead of saturated probabilities'],
              'scope':'exploratory; same previously inspected 200 expert patients; binary adaptations, not original multiclass benchmark replication'}
    robust.lock_json(OUT/'protocol.json',protocol)
    robust.lock_json(OUT/'manifest.json',{'cohorts':cohorts,'validation_patient_hash':digest(vp.tolist()),
                                        'expert_patients':groups.tolist(),'expert_targets':ty.tolist()})
    labels=manifest['labels']
    test=tx
    summary=[]
    for regime in ('shared_validation','total_budget'):
        for n in BUDGETS:
            file=OUT/f'{regime}-{n}.npz'; metadata_file=OUT/f'{regime}-{n}.json'
            if file.exists() and metadata_file.exists():
                summary.append(json.loads(metadata_file.read_text()));continue
            begun=time.perf_counter();support=n if regime=='shared_validation' else n*4//5
            # [cohort, repeat, checkpoint, d+bias, finding]
            heads=np.empty((24,3,5,513,5));ss=np.empty((24,513,5));ssp=np.empty_like(ss)
            train=[];valid=[]
            for ci,rows in enumerate(cohorts):
                y=np.array([r['y'] for r in rows[:support]]);x=features[ci][:support]
                train.append((x,y))
                valid.append((with_bias(vx),vy) if regime=='shared_validation' else
                             (features[ci][support:n],np.array([r['y'] for r in rows[support:n]])))
                for j in range(5):
                    for plus,target in ((False,ss),(True,ssp)):
                        h=ss_text(x[:,:-1],y[:,j],vectors[j],scale,plus)
                        target[ci,:,j]=np.r_[scale*(h[1]-h[0]),0.]
                    for ri,(_,seed) in enumerate(reference['fit_seeds'][ci]):
                        snaps=lp_text(x[:,:-1],y[:,j],vectors[j],seed,CHECKPOINTS)
                        for si,step in enumerate(CHECKPOINTS):
                            w,b=snaps[step];heads[ci,ri,si,:,j]=np.r_[w[1]-w[0],b[1]-b[0]]
            # Select one checkpoint per budget; expert data are not involved.
            values=np.zeros(5)
            best_by_cohort=None
            if regime=='shared_validation':
                flat=heads.transpose(3,0,1,2,4).reshape(513,-1)
                val_logits=(valid[0][0]@flat).reshape(len(vy),24,3,5,5)
                for si in range(5):
                    values[si]=np.mean([average(scores(vy,val_logits[:,ci,ri,si]),'ap') for ci in range(24) for ri in range(3)])
                best=int(np.argmax(values))
            else:
                values=np.empty((24,5))
                for ci,(x,y) in enumerate(valid):
                    for si in range(5):
                        vals=[masked_loss(y,x@heads[ci,ri,si]) for ri in range(3)]
                        values[ci,si]=np.mean([v for v in vals if v is not None]) if any(v is not None for v in vals) else 0.
                best_by_cohort=np.argmin(values,axis=1)
                best=0
            preds={'lp_text':np.array([[test@heads[ci,ri,best if best_by_cohort is None else best_by_cohort[ci]] for ri in range(3)] for ci in range(24)]).reshape(72,*ty.shape),
                   'lp_text_40':np.array([[test@heads[ci,ri,0] for ri in range(3)] for ci in range(24)]).reshape(72,*ty.shape),
                   'ss_text':np.repeat(np.array([test@h for h in ss]),3,axis=0),
                   'ss_text_plus':np.repeat(np.array([test@h for h in ssp]),3,axis=0)}
            candidates=[]
            if regime=='shared_validation':
                with np.load(f'runs/strengthened/tuned-{n}-text.npz') as original:preds['text_sgd']=original['logits']
                sgd_params=json.loads(Path(f'runs/strengthened/tuned-{n}.json').read_text())['methods']['text']
            else:
                best_score=np.full(24,np.inf);best_sgd=[None]*24;sgd_params=[None]*24
                for rate in (.01,.1,.5,1.,2.,5.):
                    for penalty in (.0001,.001,.01):
                        selected=[];loss=[]
                        for ci,((x,y),(v,vy_local)) in enumerate(zip(train,valid,strict=True)):
                            for bs,seed in reference['fit_seeds'][ci]:
                                w=train_sgd(x,y,initialization(short,seed)['text'],bs,rate,penalty)
                                selected.append(w);loss.append(masked_loss(vy_local,v@w))
                        by_cohort=[]
                        for ci in range(24):
                            vals=[v for v in loss[ci*3:(ci+1)*3] if v is not None]
                            score=float(np.mean(vals)) if vals else 0.
                            by_cohort.append(score)
                            if score<best_score[ci]:
                                best_score[ci]=score;best_sgd[ci]=selected[ci*3:(ci+1)*3]
                                sgd_params[ci]={'rate':rate,'l2':penalty,'tune_bce':score}
                        candidates.append({'rate':rate,'l2':penalty,'tune_bce_by_cohort':by_cohort})
                preds['text_sgd']=np.array([test@w for cohort_heads in best_sgd for w in cohort_heads])
            metadata={'regime':regime,'budget':n,'support_patients_per_fit':support,
                      'tune_patients_per_fit':6453 if regime=='shared_validation' else n-support,
                      'acquired_patients_per_fit':n+6453 if regime=='shared_validation' else n,
                      'actual_used_patients':{'text_sgd':n+6453 if regime=='shared_validation' else n,
                                              'lp_text':n+6453 if regime=='shared_validation' else n,
                                              'ss_text':support,'ss_text_plus':support},
                      'lp_selected_step':CHECKPOINTS[best] if best_by_cohort is None else [CHECKPOINTS[i] for i in best_by_cohort],'lp_selection_values':values.tolist(),
                      'text_sgd_params':sgd_params,'text_sgd_candidates':candidates,
                      'per_cohort_support_label_counts':[[[(y[:,j]==v).sum().item() for v in (0,1)] for j in range(5)] for _,y in train],
                      'results':{m:metric_summary(ty,z,labels) for m,z in preds.items()},
                      'zero_shot':metric_summary(ty,(test[:,:-1]@short.T)[None],labels),
                      'wall_seconds':time.perf_counter()-begun,'protocol_sha256':digest(protocol)}
            write_arrays(file,y=ty,patient=groups,protocol_sha256=np.array(digest(protocol)),**preds)
            write_json(metadata_file,metadata);summary.append(metadata)
            print(regime,n,{k:round(v['macro_ap'],5) for k,v in metadata['results'].items()},flush=True)
            write_json(OUT/'metrics.json',{'protocol_sha256':digest(protocol),'studies':summary})
    write_json(OUT/'metrics.json',{'protocol_sha256':digest(protocol),'studies':summary})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
