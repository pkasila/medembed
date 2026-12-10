"""Paired inference for the controlled selection factorial, 64 contrasts including a matched-label control."""
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .selection_factorial import OUT,BUDGETS,METHODS,contrast_weights
from .followup import weights_by_patient,resampled_ap
from ..core import write_arrays,write_json,digest
from . import robustness as robust


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    with np.load(OUT/'budget-50.npz') as a:y,groups=a['y'],a['patient']
    weights=weights_by_patient(groups,y)
    cohort_draw=np.random.default_rng(20261128).multinomial(24,np.full(24,1/24),size=len(weights)-1)
    matched_protocol=json.loads((OUT/'matched-labels-protocol.json').read_text())
    inference={'matched_labels_sha256':digest(matched_protocol),'source_protocol_sha256':digest(protocol),'replicates':len(weights)-1,
               'patient_seed':109,'cohort_seed':20261128,'family_size':64,
               'method':'same paired patient and cohort draws for all cells and contrasts; fixed tuning and optimization repeats',
               'directions':{'train':'100% minus 80% support','validation':'6453 minus B//5 validation patients','criterion':'BCE minus eligible-label AP'},
               'interactions':'difference-of-differences, averaging over remaining factor; triple third-order difference',
               'multiplicity':'one max standardized bootstrap band over 64 effects: 52 core plus 12 matched-label validation effects',
               'degenerate':'bootstrap SD <=1e-12 excluded from max standardization; constant intervals reported; estimates <=1e-12 rounded to zero'}
    robust.lock_json(OUT/'uncertainty-protocol.json',inference)
    records=[];observed=[];draws=[]
    for budget in BUDGETS:
        cache=OUT/f'bootstrap-{budget}.npz'
        if not cache.exists():
            with np.load(OUT/f'budget-{budget}.npz') as a:
                if a['protocol_sha256'].item()!=digest(protocol):raise ValueError('Prediction protocol mismatch')
                logits=a['logits'];indices=a['selection']
            # [train,val,criterion,cohort,bootstrap,method], averaged over seeds/classes.
            ap=np.empty((2,2,2,24,len(weights),2))
            computed={}
            for ti,vi,qi in np.ndindex(2,2,2):
                for ci in range(24):
                    for mi in range(2):
                        key=(ti,ci,mi,int(indices[ti,vi,qi,ci,mi]))
                        if key not in computed:
                            z=logits[ti,vi,qi,ci,:,mi]
                            computed[key]=np.mean([resampled_ap(y,zz,weights).mean(axis=1) for zz in z],axis=0)
                        ap[ti,vi,qi,ci,:,mi]=computed[key]
                print('Bootstrap cell:',budget,ti,vi,qi,flush=True)
            write_arrays(cache,ap=ap,protocol_sha256=np.array(digest(protocol)),unique_candidate_cohort_pairs=np.array(len(computed)))
        with np.load(cache) as a:
            if a['protocol_sha256'].item()!=digest(protocol):raise ValueError('Bootstrap protocol mismatch')
            ap=a['ap']
        def record(name,endpoint,w,values):
            # values [t,v,q,cohort,draw]
            by_cohort=np.einsum('tvq,tvqcj->cj',w,values)
            point=float(by_cohort[:,0].mean())
            joint=(by_cohort[:,1:].T*cohort_draw).sum(axis=1)/24
            records.append({'budget':budget,'contrast':name,'endpoint':endpoint,'estimate':point,
                            'joint_ci_95':np.quantile(joint,[.025,.975]).tolist()})
            observed.append(point);draws.append(joint)
        for name,w in contrast_weights().items():
            record(name,'text_sgd_minus_lp_text',w,ap[...,0]-ap[...,1])
            if '_x_' not in name:
                for mi,m in enumerate(METHODS):record(name,m,w,ap[...,mi])
        matched_cache=OUT/f'bootstrap-matched-{budget}.npz'
        if not matched_cache.exists():
            with np.load(OUT/f'matched-{budget}.npz') as a:
                matched_logits=a['logits'];matched_indices=a['selection']
            with np.load(OUT/f'budget-{budget}.npz') as a:base_indices=a['selection']
            matched_ap=np.empty((2,2,24,len(weights),2))
            matched_ap[:,0]=ap[:,0,0]
            for ti,ci,mi in np.ndindex(2,24,2):
                index=int(matched_indices[ti,1,ci,mi])
                found=np.argwhere(base_indices[ti,:,:,ci,mi]==index)
                if len(found):
                    vi,qi=found[0];matched_ap[ti,1,ci,:,mi]=ap[ti,vi,qi,ci,:,mi]
                else:
                    z=matched_logits[ti,1,ci,:,mi]
                    matched_ap[ti,1,ci,:,mi]=np.mean([resampled_ap(y,zz,weights).mean(axis=1) for zz in z],axis=0)
            write_arrays(matched_cache,ap=matched_ap,protocol_sha256=np.array(digest(matched_protocol)))
        with np.load(matched_cache) as a:
            if a['protocol_sha256'].item()!=digest(matched_protocol):raise ValueError('Matched bootstrap protocol mismatch')
            matched_ap=a['ap']
        # Repeat an identical dummy criterion axis; its average cancels exactly.
        matched_values=np.repeat(matched_ap[:,:,None],2,axis=2)
        w=contrast_weights()['validation']
        record('validation_matched_labels','text_sgd_minus_lp_text',w,matched_values[...,0]-matched_values[...,1])
        for mi,m in enumerate(METHODS):record('validation_matched_labels',m,w,matched_values[...,mi])
        print('Factorial contrasts ready:',budget,flush=True)
    assert len(records)==64
    point=np.array(observed);sample=np.array(draws);scale=sample.std(axis=1,ddof=1)
    active=scale>1e-12
    critical=float(np.quantile(np.max(np.abs((sample[active]-point[active,None])/scale[active,None]),axis=0),.95)) if active.any() else 0.
    for row,p,s in zip(records,point,scale,strict=True):
        row['degenerate']=bool(s<=1e-12)
        if s<=1e-12 and abs(p)<=1e-12:
            row['estimate']=0.;row['joint_ci_95']=[0.,0.];row['simultaneous_ci_95']=[0.,0.]
        else:row['simultaneous_ci_95']=[float(p-critical*s),float(p+critical*s)]
    write_json(OUT/'uncertainty.json',{'protocol_sha256':digest(inference),'critical':critical,'contrasts':records})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
