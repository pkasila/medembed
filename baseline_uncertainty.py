"""Paired patient/cohort uncertainty for separately tuned frozen baselines."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from medembed import write_arrays, write_json
from followup import weights_by_patient, resampled_ap


def main():
    out=Path('runs/strengthened')
    with np.load('runs/full/test_predictions.npz') as saved: y,groups=saved['y'],saved['patient']
    weights=weights_by_patient(groups,y)
    cw=np.random.default_rng(20261125).multinomial(24,np.full(24,1/24),size=len(weights)-1)
    cells=[];points=[];draws=[]
    for n in (50,100,250,500):
        if not (out/f'tuned-{n}.json').exists(): continue
        cached=out/f'tuned-uncertainty-{n}.npz'
        if not cached.exists():
            ap={}
            for method in ('text','zero','random'):
                with np.load(out/f'tuned-{n}-{method}.npz') as saved:
                    ap[method]=np.stack([resampled_ap(y,z,weights) for z in saved['logits']]).reshape(24,3,len(weights),5).mean(axis=(1,3))
            effects=np.stack([ap['text']-ap[m] for m in ('zero','random')])
            write_arrays(cached,effects=effects)
        with np.load(cached) as saved: effects=saved['effects']
        for method,effect in zip(('zero','random'),effects,strict=True):
            point=float(effect[:,0].mean());draw=(effect[:,1:].T*cw).sum(axis=1)/24
            points.append(point);draws.append(draw)
            cells.append({'budget':n,'reference':method,'delta':point,'joint_ci_95':np.quantile(draw,[.025,.975]).tolist()})
        print('Baseline intervals:',n,flush=True)
    if len(cells)!=8: return
    point=np.asarray(points); sample=np.asarray(draws); scale=sample.std(axis=1,ddof=1)
    critical=np.quantile(np.max(np.abs((sample-point[:,None])/scale[:,None]),axis=0),.95)
    for cell,p,s in zip(cells,point,scale,strict=True):cell['simultaneous_ci_95']=[float(p-critical*s),float(p+critical*s)]
    write_json(out/'tuned-uncertainty.json',{'scope':'Exploratory; tuning fixed; paired expert-patient and training-cohort bootstrap',
        'bootstrap_replicates':len(weights)-1,'cohort_bootstrap_seed':20261125,'family_size':8,'cells':cells})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
