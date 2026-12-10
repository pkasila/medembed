"""Cached-embedding sensitivity and separately tuned baseline study.

All expert-set evaluations are exploratory: this set was previously inspected.
"""
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from . import robustness as robust
from ..core import (load_cache, initialization, scores, average, fit_steps,
                      fit_converged, with_bias, write_json, write_arrays)
from .followup import resampled_ap, weights_by_patient
from .zero_grid import fit as fit_grid

OUT = Path('runs/strengthened')
BUDGETS = (50, 100, 250, 500)
RATES = (.01, .1, .5, 1., 2., 5.)
PENALTIES = (.0001, .001, .01)


def ap(y, logits): return average(scores(y, logits), 'ap')


def summarize(y, labels):
    return {label: {name: int((y[:, i] == value).sum())
                    for name, value in [('positive', 1), ('negative', 0), ('masked', -1)]}
            for i, label in enumerate(labels)}


def raw_targets(root, labels):
    with (root / 'train.csv').open() as f:
        return {r['Path'].split('/', 1)[1]: [r[k] for k in labels] for r in csv.DictReader(f)}


def targets(rows, raw, blank_zero):
    return np.array([[0 if v == '' and blank_zero else (-1 if v == '' else int(float(v)))
                      for v in raw[r['image']]] for r in rows])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(full=Path('runs/full'), cache=Path('runs/cache'), image_batch=8,
                           device='cpu', root=Path('data/CheXpert-v1.0-small'))
    config, manifest, cohorts, protocol = robust.design(args)
    labels = manifest['labels']
    data, short, _ = load_cache(args, config, manifest)
    vx, vy, _ = data['validation']; vx = with_bias(vx)
    tx, ty, groups, short = robust.acquire_evaluation(args, config, manifest)
    features = robust.encode_cohorts(args, config, cohorts, protocol['source_manifest_sha256'])
    raw = raw_targets(args.root, labels)
    from ..core import one_image_per_patient
    val_rows = one_image_per_patient(manifest['splits']['validation'], 321)
    assert np.array_equal(targets(val_rows, raw, False), vy)
    selection = {'scope': 'Exploratory, reused expert set; training budgets exclude tuning patients',
                 'budgets': BUDGETS, 'steps': [8,40,80,160,320], 'rates': RATES,
                 'l2': PENALTIES, 'cohorts': 24, 'repeats': 3,
                 'tuning_patients': len(vy), 'baseline_updates': 40,
                 'source_protocol': protocol, 'selection': 'mean validation macro-AP over cohorts and repeats'}
    robust.lock_json(OUT / 'protocol.json', selection)
    counts = {name: summarize(y, labels) for name, (_, y, _) in data.items()}
    counts['cohorts'] = {str(n): {'mean_patients_with_known_label': float(np.mean([
        (targets(c[:n], raw, False) >= 0).any(axis=1).sum() for c in cohorts])),
        'cohorts_without_negative': dict(zip(labels, np.sum([
            (targets(c[:n], raw, False) == 0).sum(axis=0) == 0 for c in cohorts], axis=0).tolist()))}
        for n in BUDGETS}
    write_json(OUT / 'label-counts.json', counts)
    raw_counts = {}
    for name, seed_value in (("train", 320), ("validation", 321)):
        rows = one_image_per_patient(manifest['splits'][name], seed_value)
        raw_counts[name] = {label: {kind: sum(raw[r['image']][i] in values for r in rows)
            for kind, values in (("positive", ("1", "1.0")), ("negative", ("0", "0.0")),
                                 ("blank", ("",)), ("uncertain", ("-1", "-1.0")))}
            for i, label in enumerate(labels)}
    write_json(OUT / 'raw-label-counts.json', raw_counts)
    weights = weights_by_patient(groups, ty)
    report = json.loads((OUT / 'sensitivity.json').read_text()) if (OUT / 'sensitivity.json').exists() else []
    for n in BUDGETS:
        for blank_zero in (False, True):
            policy = 'blank_zero_u_ignore' if blank_zero else 'explicit_only'
            if sum(r['budget'] == n and r['policy'] == policy for r in report) == 5:
                continue
            output = OUT / f'{policy}-{n}.npz'
            if not output.exists():
                logits = np.empty((5,24,3,2,*ty.shape))
                for ci, c in enumerate(cohorts):
                    y = targets(c[:n], raw, blank_zero)
                    for ri, (bs, _) in enumerate(protocol['fit_seeds'][ci]):
                        for mi, initial in enumerate((initialization(short, 0)['text'], np.zeros((513,5)))):
                            for si, head in enumerate(fit_grid(features[ci][:n], y, initial, bs)):
                                logits[si,ci,ri,mi] = tx @ head
                write_arrays(output, logits=logits)
            with np.load(output) as a:
                for si, step in enumerate((8,40,80,160,320)):
                    aps = np.array([[[resampled_ap(ty, z, weights) for z in repeat]
                                     for repeat in cohort] for cohort in a['logits'][si]])
                    effects = (aps[:,: ,0]-aps[:,:,1]).mean(axis=(0,1))
                    macro = effects.mean(axis=1)
                    report.append({'budget': n, 'policy': policy, 'step':step,
                                   'delta':float(macro[0]), 'conditional_ci_95':np.quantile(macro[1:],[.025,.975]).tolist(),
                                   'delta_without_edema':float(np.delete(effects[0],3).mean()),
                                   'delta_by_label': dict(zip(labels,effects[0].tolist()))})
            print('sensitivity', n, policy, flush=True)
            write_json(OUT / 'sensitivity.json', report)
        output = OUT / f'tuned-{n}.json'
        if output.exists(): continue
        result = {'budget':n, 'methods':{}, 'zero_shot':ap(ty, tx[:,:-1] @ short.T)}
        for method in ('zero','random','text'):
            candidates=[]; best_heads=None; best_score=-np.inf
            for rate in RATES:
                for penalty in PENALTIES:
                    heads=[]; val=[]; started=time.perf_counter()
                    for ci,c in enumerate(cohorts):
                        y=targets(c[:n],raw,False)
                        for bs, ins in protocol['fit_seeds'][ci]:
                            starts=initialization(short,ins); starts['zero']=np.zeros_like(starts['text'])
                            # Use exactly 40 updates, including partial epoch.
                            from ..core import objective
                            rng=np.random.default_rng(bs); w=starts[method].copy(); offset=n
                            for _ in range(40):
                                if offset>=n: order=rng.permutation(n); offset=0
                                idx=order[offset:offset+64]; offset+=64
                                w-=rate*objective(w,features[ci][:n][idx],y[idx],penalty)[1]
                            heads.append(w)
                    combined = vx @ np.concatenate(heads, axis=1)
                    val = [ap(vy, combined[:, i:i+len(labels)])
                           for i in range(0, combined.shape[1], len(labels))]
                    score=float(np.mean(val)); candidates.append({'rate':rate,'l2':penalty,'validation_ap':score,'seconds':time.perf_counter()-started})
                    if score>best_score: best_score=score; best_heads=heads; chosen=(rate,penalty)
            logits=[tx@w for w in best_heads]
            write_arrays(OUT / f'tuned-{n}-{method}.npz',logits=np.array(logits))
            result['methods'][method]={'rate':chosen[0],'l2':chosen[1],'validation_ap':best_score,
                                      'expert_ap':float(np.mean([ap(ty,z) for z in logits])), 'candidates':candidates}
            print('baseline', n, method, result['methods'][method]['expert_ap'],flush=True)
        # Converged zero-start head; L2 selected independently on validation.
        options=[]
        for penalty in PENALTIES:
            heads=[fit_converged(np.zeros((513,5)),features[ci][:n],targets(c[:n],raw,False),penalty) for ci,c in enumerate(cohorts)]
            options.append((float(np.mean([ap(vy,vx@w) for w in heads])),penalty,heads))
        quality,penalty,heads=max(options,key=lambda item:item[0])
        result['methods']['converged']={'l2':penalty,'validation_ap':quality,'expert_ap':float(np.mean([ap(ty,tx@w) for w in heads]))}
        write_json(output,result)


if __name__ == '__main__':
    with threadpool_limits(limits=2): main()
