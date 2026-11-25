"""Add a per-seed global blend control using frozen existing ridge heads."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from medembed import cache_layout, write_arrays, write_json
from text_prior import read_split, SPLIT_SEED, BLEND, BUDGETS, unit_columns, column_ap


def main():
    source=Path('runs/text-prior'); output=Path('runs/text-prior-revised')
    config=json.loads(Path('runs/full/protocol.json').read_text())
    manifest=json.loads(Path('runs/full/manifest.json').read_text())
    args=SimpleNamespace(cache=Path('runs/cache'),device='cpu',image_batch=8)
    batches,cache=cache_layout(args,manifest,config)
    x,y,groups=read_split(batches,cache,'validation')
    order=np.random.default_rng(SPLIT_SEED).permutation(np.argsort(groups));tune,audit=np.array_split(order,2)
    with np.load(source/'heads.npz') as archive: heads={k:archive[k] for k in archive.files}
    with np.load(cache/'prototypes.npz') as p: text=np.vstack((p['short'].T,np.zeros((1,5))))
    metrics=json.loads((source/'metrics.json').read_text())
    for n in BUDGETS:
        selected=[];alphas=[]
        for seed in config['seeds']:
            head=heads[f'ridge_{n}_{seed}']
            options=[(1-a)*unit_columns(head)+a*unit_columns(text) for a in BLEND]
            best=int(np.argmax([column_ap(y[tune],x[tune],w).mean() for w in options]))
            selected.append(options[best]);alphas.append(BLEND[best]);heads[f'blend_per_seed_{n}_{seed}']=options[best]
        audit_ap=np.stack([column_ap(y[audit],x[audit],w) for w in selected])
        metrics['budgets'][str(n)]['blend_per_seed']={'params':{'text_weights':alphas,**metrics['budgets'][str(n)]['ridge']['params']},
            'tune_macro_ap':float(np.mean([column_ap(y[tune],x[tune],w).mean() for w in selected])),
            'audit_macro_ap':float(audit_ap.mean()),'audit_macro_ap_by_cohort':audit_ap.mean(axis=1).tolist(),
            'audit_ap_by_label':dict(zip(manifest['labels'],audit_ap.mean(axis=0).tolist()))}
    write_arrays(output/'heads.npz',**heads)
    metrics['heads_sha256']=hashlib.sha256((output/'heads.npz').read_bytes()).hexdigest()
    metrics['revision']='Existing frozen heads retained; only new per-seed global blend selected on tune'
    write_json(output/'metrics.json',metrics)
    protocol=json.loads((source/'protocol.json').read_text());protocol['methods'].append('blend_per_seed')
    protocol['heads_sha256']=metrics['heads_sha256'];protocol['revision']=metrics['revision']
    protocol['primary_external_contrast']='adaptive_blend vs blend_per_seed at 100 patients; revised before external evaluation'
    write_json(output/'protocol.json',protocol)
    print('Frozen mixture controls completed')

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
