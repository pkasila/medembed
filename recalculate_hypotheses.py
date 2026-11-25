"""Correct six-comparison intervals from frozen predictions, without retraining."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from hypotheses import bootstrap_weights, compute_hypotheses
from medembed import write_json, digest

if __name__ == '__main__':
    source=Path('runs/hypotheses'); output=Path('runs/hypotheses-revised')
    with threadpool_limits(limits=2), np.load(source/'predictions.npz') as saved:
        y,groups=saved['y'],saved['patient']
        summaries,_,_,_=compute_hypotheses(saved,None,y,bootstrap_weights(groups,y),[])
    report=json.loads((source/'metrics.json').read_text()); report['hypotheses']=summaries
    protocol=json.loads((source/'protocol.json').read_text())
    protocol['design']['multiplicity']='Six contrasts; two-sided Bonferroni 99.1667% percentile intervals, family alpha=0.05'
    protocol['correction']='Recomputed intervals only; original predictions and exploratory status retained'
    report['protocol_sha256']=digest(protocol)
    write_json(output/'protocol.json',protocol);write_json(output/'metrics.json',report)
    print(json.dumps(summaries,indent=2))
