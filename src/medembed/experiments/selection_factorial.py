"""Controlled 2x2x2 selection study on cached CheXpert embeddings.

Training size, validation size and selection criterion vary independently.
Candidate models and per-cohort selection are shared across the paired cells.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from . import robustness as robust
from ..core import (load_cache,with_bias,initialization,write_arrays,write_json,
                      digest,scores,average)
from .compare_peers import train_sgd,metric_summary,CHECKPOINTS
from .peer_methods import lp_text,ss_text

OUT=Path('runs/selection-factorial')
BUDGETS=(50,100,250,500)
RATES=(.01,.1,.5,1.,2.,5.)
PENALTIES=(.0001,.001,.01)
METHODS=('text_sgd','lp_text')
VALIDATION_SEED=20261127


def ap_columns(y,logits):
    """Sklearn-compatible step AP of many columns, including tied scores."""
    order=np.argsort(-logits,axis=0,kind='stable')
    target=y[order];ordered=np.take_along_axis(logits,order,axis=0)
    tp=target.cumsum(axis=0)
    precision=tp/np.arange(1,len(y)+1)[:,None]
    ends=np.ones(ordered.shape,dtype=bool)
    ends[:-1]=ordered[:-1]!=ordered[1:]
    end_index=np.where(ends,np.arange(len(y))[:,None],len(y))
    next_end=np.minimum.accumulate(end_index[::-1],axis=0)[::-1]
    precision_at_end=np.take_along_axis(precision,next_end,axis=0)
    return (target*precision_at_end).sum(axis=0)/y.sum()


def selection_scores(x,y,heads,ap_labels=None):
    """Return AP and BCE for K candidates, averaged over the same three seeds.

    AP uses only labels with both outcomes in this validation set. If none are
    eligible, every candidate ties at 0: use first candidate, never switch to BCE.
    """
    repeats,k,d,labels=heads.shape
    z=(x@heads.transpose(2,0,1,3).reshape(d,-1)).reshape(len(x),repeats,k,labels)
    known=y>=0
    if not known.any():bce=np.zeros(k)
    else:
        loss=np.where(known[:,None,None,:],np.logaddexp(0,z)-y[:,None,None,:]*z,0)
        bce=(loss.sum(axis=(0,3))/known.sum()).mean(axis=0)
    eligible=((y==0).any(axis=0)&(y==1).any(axis=0))
    if ap_labels is not None:eligible &= np.asarray(ap_labels,dtype=bool)
    aps=[]
    for j in np.flatnonzero(eligible):
        mask=known[:,j]
        aps.append(ap_columns(y[mask,j],z[mask,:,:,j].reshape(mask.sum(),-1)).reshape(repeats,k).mean(axis=0))
    ap=np.mean(aps,axis=0) if aps else np.zeros(k)
    return {'ap':ap,'bce':bce},eligible


def choose(values,criterion):
    # Stable first-candidate tie-breaking for both criteria.
    return int(np.argmax(values) if criterion=='ap' else np.argmin(values))


def contrast_weights():
    """Main differences and difference-of-differences in [train,val,criterion]."""
    result={}
    for subset in ((0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)):
        name='_x_'.join(('train','validation','criterion')[i] for i in subset)
        weights=np.ones((2,2,2))
        for axis in subset:
            shape=[1,1,1];shape[axis]=2
            weights*=np.array([-1.,1.]).reshape(shape)
        result[name]=weights/(2**(3-len(subset)))
    return result


def run():
    args=SimpleNamespace(full=Path('runs/full'),cache=Path('runs/cache'),image_batch=8,
                         device='cpu',root=Path('data/CheXpert-v1.0-small'))
    config,manifest,cohorts,reference=robust.design(args)
    data,short,_=load_cache(args,config,manifest)
    vx,vy,vp=data['validation'];vx=with_bias(vx)
    tx,ty,groups,_=robust.acquire_evaluation(args,config,manifest)
    features=robust.encode_cohorts(args,config,cohorts,reference['source_manifest_sha256'])
    with np.load('runs/peer-comparison/text.npz') as a:vectors,scale=a['vectors'],float(a['scale'])
    order=[np.random.default_rng(np.random.SeedSequence([VALIDATION_SEED,ci])).permutation(len(vp)) for ci in range(24)]
    train_ids={r['patient'] for c in cohorts for r in c}
    if train_ids & set(vp.tolist()) or train_ids & set(groups.tolist()) or set(vp.tolist()) & set(groups.tolist()):
        raise ValueError('Patient overlap')
    protocol={'source_manifest_sha256':digest(manifest),'cohort_protocol_sha256':digest(reference),
              'encoder':config['model'],'revision':config['revision'],'labels':manifest['labels'],
              'budgets':BUDGETS,'train_levels':['first floor(.8B)','first B'],
              'validation_levels':['first B//5 of fixed per-cohort held-out permutation','all 6453 held-out patients'],
              'validation_seed':VALIDATION_SEED,'criteria':['eligible-label masked macro-AP','masked BCE'],
              'ap_policy':'both outcomes required per label; common eligible labels across candidates; if none, all tie; first candidate wins; never BCE fallback',
              'selection':'independent within each cohort; criterion averaged over its three fixed repeats; same in every cell',
              'rates':RATES,'l2':PENALTIES,'sgd_steps':40,'lp_checkpoints':CHECKPOINTS,
              'cohorts':24,'repeats':3,'methods':METHODS,'ss_control':'released SS-Text+ binary implementation; training only',
              'contrasts':52,'contrast_definition':'7 factorial contrasts of SGD-minus-LP AP per B, plus 3 main effects per method per B',
              'bootstrap':2000,'patient_seed':109,'cohort_seed':20261128,
              'multiplicity':'one simultaneous 95% band for all 52 contrasts',
              'head_sources_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ('peer_methods.py','compare_peers.py')},
              'scope':'exploratory, reused 200-patient expert set; protocol locked before this factorial run; no registry claim',
              'interpretation':'conditional controlled pipeline effects; no causal clinical claim; selection granularity fixed; small validation population is external for all cells, unlike prior strict suffix'}
    robust.lock_json(OUT/'protocol.json',protocol)
    robust.lock_json(OUT/'manifest.json',{'cohorts':cohorts,'validation_patients':vp.tolist(),
                        'small_validation_indices':[o[:100].tolist() for o in order],
                        'expert_patients':groups.tolist(),'expert_targets':ty.tolist()})
    studies=[]
    for budget in BUDGETS:
        output=OUT/f'budget-{budget}.npz';meta=OUT/f'budget-{budget}.json'
        if output.exists() and meta.exists():studies.append(json.loads(meta.read_text()));continue
        selected=np.empty((2,2,2,24,3,2,513,5))
        ss_heads=np.empty((2,24,513,5));selection=np.empty((2,2,2,24,2),dtype=int)
        coverage=np.empty((2,24,5),dtype=bool)
        candidate_hashes=[];selection_log=[]
        for ti,n in enumerate((budget*4//5,budget)):
            cache=OUT/f'candidates-{budget}-{n}.npz'
            if not cache.exists():
                sg=np.empty((24,3,18,513,5));lp=np.empty((24,3,5,513,5))
                for ci,c in enumerate(cohorts):
                    x=features[ci][:n];y=np.array([r['y'] for r in c[:n]])
                    for ri,(bs,seed) in enumerate(reference['fit_seeds'][ci]):
                        for ki,(rate,penalty) in enumerate(itertools.product(RATES,PENALTIES)):
                            sg[ci,ri,ki]=train_sgd(x,y,initialization(short,seed)['text'],bs,rate,penalty)
                        for j in range(5):
                            snaps=lp_text(x[:,:-1],y[:,j],vectors[j],seed,CHECKPOINTS)
                            for ki,step in enumerate(CHECKPOINTS):
                                w,b=snaps[step];lp[ci,ri,ki,:,j]=np.r_[w[1]-w[0],b[1]-b[0]]
                write_arrays(cache,text_sgd=sg,lp_text=lp,protocol_sha256=np.array(digest(protocol)))
            candidate_hashes.append(hashlib.sha256(cache.read_bytes()).hexdigest())
            with np.load(cache) as a:
                if a['protocol_sha256'].item()!=digest(protocol):raise ValueError('Candidate protocol mismatch')
                all_heads=[a[m] for m in METHODS]
            for ci,c in enumerate(cohorts):
                x=features[ci][:n];y=np.array([r['y'] for r in c[:n]])
                for j in range(5):
                    h=ss_text(x[:,:-1],y[:,j],vectors[j],scale,True)
                    ss_heads[ti,ci,:,j]=np.r_[scale*(h[1]-h[0]),0.]
                for vi,indices in enumerate((order[ci][:budget//5],np.arange(len(vp)))):
                    for mi,m in enumerate(METHODS):
                        values,eligible=selection_scores(vx[indices],vy[indices],all_heads[mi][ci])
                        coverage[vi,ci]=eligible
                        for qi,criterion in enumerate(('ap','bce')):
                            best=choose(values[criterion],criterion)
                            selection[ti,vi,qi,ci,mi]=best
                            selected[ti,vi,qi,ci,:,mi]=all_heads[mi][ci,:,best]
                        selection_log.append({'train':n,'validation':len(indices),'cohort':ci,'method':m,
                                              'ap':values['ap'].tolist(),'bce':values['bce'].tolist()})
            print('Factorial candidates/selection:',budget,n,flush=True)
        logits=np.einsum('ed,tvqcrmdj->tvqcrmej',tx,selected,optimize=True)
        ss_logits=np.einsum('ed,tcdj->tcej',tx,ss_heads,optimize=True)
        cells=[]
        for ti,vi,qi in itertools.product(range(2),repeat=3):
            predictions=logits[ti,vi,qi].reshape(72,2,*ty.shape)
            cells.append({'train_level':ti,'validation_level':vi,'criterion_level':qi,
                          'train_patients':budget*4//5 if ti==0 else budget,
                          'validation_patients':budget//5 if vi==0 else len(vp),
                          'criterion':('ap','bce')[qi],
                          'acquired_per_fit':(budget*4//5 if ti==0 else budget)+(budget//5 if vi==0 else len(vp)),
                          'results':{m:metric_summary(ty,predictions[:,mi],manifest['labels']) for mi,m in enumerate(METHODS)}})
        result={'budget':budget,'protocol_sha256':digest(protocol),'candidate_sha256':candidate_hashes,
                'cells':cells,'selection_indices':selection.tolist(),'selection_scores':selection_log,
                'eligible_labels':coverage.tolist(),
                'ss_control_ap':[float(np.mean([average(scores(ty,z),'ap') for z in ss_logits[ti]])) for ti in range(2)]}
        write_arrays(output,logits=logits,ss_logits=ss_logits,heads=selected,y=ty,patient=groups,
                     selection=selection,protocol_sha256=np.array(digest(protocol)))
        write_json(meta,result);studies.append(result)
        write_json(OUT/'metrics.json',{'protocol_sha256':digest(protocol),'studies':studies})
        print('Factorial predictions saved:',budget,flush=True)
    write_json(OUT/'metrics.json',{'protocol_sha256':digest(protocol),'studies':studies})


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
