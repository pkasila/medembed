"""Hold AP target labels fixed while varying validation size; no new training."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from .selection_factorial import OUT,BUDGETS,METHODS,selection_scores,choose
from ..core import load_cache,with_bias,write_arrays,write_json,digest
from . import robustness as robust


def main():
    protocol=json.loads((OUT/'protocol.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text())
    source=json.loads(Path('runs/full/manifest.json').read_text());config=json.loads(Path('runs/full/protocol.json').read_text())
    args=SimpleNamespace(cache=Path('runs/cache'),device='cpu',image_batch=8)
    data,_,_=load_cache(args,config,source);vx,vy,vp=data['validation'];vx=with_bias(vx);tx=with_bias(data['test'][0])
    extension={'source':digest(protocol),'scope':'additional diagnostic after initial factorial point estimates; no new candidate training',
               'selection':'AP label subset equals labels eligible on each small validation draw; use same subset for full validation; independent per cohort',
               'contrasts':12,'contrast':'large minus small AP validation averaged over the two training levels, per method and SGD-minus-LP'}
    robust.lock_json(OUT/'matched-labels-protocol.json',extension)
    studies=[]
    for budget in BUDGETS:
        out=OUT/f'matched-{budget}.npz';metadata=OUT/f'matched-{budget}.json'
        if out.exists() and metadata.exists():studies.append(json.loads(metadata.read_text()));continue
        with np.load(OUT/f'budget-{budget}.npz') as a:
            base_logits=a['logits'];base_selected=a['selection'];y,patients=a['y'],a['patient']
        logits=np.empty((2,2,24,3,2,*y.shape));indices=np.empty((2,2,24,2),dtype=int)
        for ti,n in enumerate((budget*4//5,budget)):
            with np.load(OUT/f'candidates-{budget}-{n}.npz') as a:banks=[a[m] for m in METHODS]
            for ci in range(24):
                small=np.array(manifest['small_validation_indices'][ci][:budget//5]);small_y=vy[small]
                labels=((small_y==0).any(axis=0)&(small_y==1).any(axis=0))
                for mi,bank in enumerate(banks):
                    indices[ti,0,ci,mi]=base_selected[ti,0,0,ci,mi]
                    logits[ti,0,ci,:,mi]=base_logits[ti,0,0,ci,:,mi]
                    vals,eligible=selection_scores(vx,vy,bank[ci],ap_labels=labels)
                    np.testing.assert_array_equal(eligible,labels)
                    best=choose(vals['ap'],'ap');indices[ti,1,ci,mi]=best
                    logits[ti,1,ci,:,mi]=np.einsum('ed,rdj->rej',tx,bank[ci,:,best])
        cells=[]
        from .compare_peers import metric_summary
        for ti,vi in np.ndindex(2,2):
            cells.append({'train_level':ti,'validation_level':vi,'results':{m:metric_summary(y,logits[ti,vi,:,:,mi].reshape(72,*y.shape),protocol['labels']) for mi,m in enumerate(METHODS)}})
        result={'budget':budget,'selection':indices.tolist(),'cells':cells,'protocol_sha256':digest(extension)}
        write_arrays(out,logits=logits,selection=indices,y=y,patient=patients,protocol_sha256=np.array(digest(extension)))
        write_json(metadata,result);studies.append(result);print('Matched-label control:',budget,flush=True)
    write_json(OUT/'matched-labels.json',{'studies':studies,'protocol_sha256':digest(extension)})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
