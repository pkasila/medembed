"""Patient/cohort paired intervals, simultaneous over all peer contrasts."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .compare_peers import OUT,BUDGETS
from .followup import weights_by_patient,resampled_ap
from ..core import write_arrays,write_json,digest
from . import robustness as robust

PEERS=('lp_text','ss_text','ss_text_plus','ss_text_plus_paper')


def main():
    base=json.loads((OUT/'protocol.json').read_text());extension=json.loads((OUT/'extensions-protocol.json').read_text())
    with np.load(OUT/'shared_validation-50.npz') as a:y,groups=a['y'],a['patient']
    weights=weights_by_patient(groups,y)
    cw=np.random.default_rng(20261126).multinomial(24,np.full(24,1/24),size=len(weights)-1)
    protocol={'base':digest(base),'extensions':digest(extension),'patient_seed':109,'cohort_seed':20261126,
              'replicates':len(weights)-1,'contrasts':44,'primary':'text_sgd minus peers; positive favors text_sgd',
              'multiplicity':'one simultaneous max standardized bootstrap band across all 44 contrasts',
              'scope':'conditional on tuning; paired patient and cohort bootstrap; optimization repeats fixed'}
    robust.lock_json(OUT/'uncertainty-protocol.json',protocol)
    cells=[];points=[];samples=[]
    for regime in ('shared_validation','total_budget'):
        for n in BUDGETS:
            cache=OUT/f'{regime}-{n}-bootstrap.npz'
            methods=list(PEERS)
            if regime=='total_budget':methods+=['ss_text_all_budget','ss_text_plus_all_budget','ss_text_plus_paper_all_budget']
            if not cache.exists():
                pred={}
                with np.load(OUT/f'{regime}-{n}.npz') as a:
                    for m in ('text_sgd','lp_text','ss_text','ss_text_plus'):pred[m]=a[m]
                with np.load(OUT/f'{regime}-{n}-extensions.npz') as a:
                    for m in methods:
                        if m in a:pred[m]=a[m]
                ap={}
                for m,z in pred.items():
                    z=z.reshape(24,3,*y.shape)
                    if m.startswith('ss_text'):
                        np.testing.assert_array_equal(z[:,0],z[:,1]);np.testing.assert_array_equal(z[:,0],z[:,2])
                        values=np.array([resampled_ap(y,a,weights) for a in z[:,0]])
                    else:
                        values=np.array([[resampled_ap(y,a,weights) for a in repeats] for repeats in z]).mean(axis=1)
                    ap[m]=values.mean(axis=-1)
                write_arrays(cache,**ap)
            with np.load(cache) as a:
                for m in methods:
                    effect=a['text_sgd']-a[m];point=float(effect[:,0].mean())
                    joint=(effect[:,1:].T*cw).sum(axis=1)/24
                    points.append(point);samples.append(joint)
                    cells.append({'regime':regime,'budget':n,'reference':m,'delta':point,
                                  'joint_ci_95':np.quantile(joint,[.025,.975]).tolist(),
                                  'positive_cohorts':int((effect[:,0]>0).sum())})
            print('Intervals',regime,n,flush=True)
    assert len(cells)==44
    point=np.array(points);draw=np.array(samples);scale=draw.std(axis=1,ddof=1)
    if np.any(scale<=0):raise ValueError('Degenerate bootstrap')
    critical=float(np.quantile(np.max(np.abs((draw-point[:,None])/scale[:,None]),axis=0),.95))
    for c,p,s in zip(cells,point,scale,strict=True):c['simultaneous_ci_95']=[float(p-critical*s),float(p+critical*s)]
    write_json(OUT/'uncertainty.json',{'protocol_sha256':digest(protocol),'critical':critical,'cells':cells})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
