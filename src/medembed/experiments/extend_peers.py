"""Declared implementation sensitivity and full-budget validation-free SS controls."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import robustness as robust
from .peer_methods import ss_text_plus_paper
from .compare_peers import OUT,BUDGETS,metric_summary
from ..core import write_arrays,write_json,digest


def main():
    args=SimpleNamespace(full=Path('runs/full'),cache=Path('runs/cache'),image_batch=8,device='cpu',root=Path('data/CheXpert-v1.0-small'))
    config,manifest,cohorts,reference=robust.design(args)
    tx,ty,groups,short=robust.acquire_evaluation(args,config,manifest)
    features=robust.encode_cohorts(args,config,cohorts,reference['source_manifest_sha256'])
    with np.load(OUT/'text.npz') as a:vectors,scale=a['vectors'],float(a['scale'])
    protocol={'base_protocol_sha256':digest(json.loads((OUT/'protocol.json').read_text())),
              'status':'additional exploratory implementation sensitivity after initial peer point estimates',
              'ss_paper':'equations 5-8 with lambda=1/(K*tau), g=w-mean(other); normalized inference as official code',
              'total_budget_ss_all':'SS uses all N support patients; iterative methods spend floor(.8N) for support and remaining for tuning; same acquired cohort N'}
    robust.lock_json(OUT/'extensions-protocol.json',protocol)
    summaries=[]
    for regime in ('shared_validation','total_budget'):
        for n in BUDGETS:
            m=json.loads((OUT/f'{regime}-{n}.json').read_text());support=m['support_patients_per_fit']
            pred={}
            for count,name in ((support,'ss_text_plus_paper'),(n,'ss_text_plus_paper_all_budget')):
                if regime=='shared_validation' and name.endswith('all_budget'):continue
                heads=[]
                for ci,rows in enumerate(cohorts):
                    y=np.array([r['y'] for r in rows[:count]]);h=np.empty((513,5))
                    for j in range(5):
                        p=ss_text_plus_paper(features[ci][:count,:-1],y[:,j],vectors[j])
                        h[:,j]=np.r_[scale*(p[1]-p[0]),0.]
                    heads.append(h)
                pred[name]=np.repeat(np.array([tx@h for h in heads]),3,axis=0)
            if regime=='total_budget':
                with np.load(OUT/f'shared_validation-{n}.npz') as original:
                    for name in ('ss_text','ss_text_plus'):pred[name+'_all_budget']=original[name]
            write_arrays(OUT/f'{regime}-{n}-extensions.npz',y=ty,patient=groups,**pred)
            row={'regime':regime,'budget':n,'results':{k:metric_summary(ty,v,manifest['labels']) for k,v in pred.items()}}
            summaries.append(row);print(regime,n,{k:round(v['macro_ap'],5) for k,v in row['results'].items()},flush=True)
    write_json(OUT/'extensions.json',{'protocol_sha256':digest(protocol),'studies':summaries})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
