"""Internal core helpers. Public compatibility imports remain in :mod:`medembed.core`."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def scores(y, logits, with_auc=False):
    result = []
    for label in range(y.shape[1]):
        known = y[:, label] >= 0
        target, prediction = y[known, label], logits[known, label]
        positives, negatives = int(target.sum()), int(len(target) - target.sum())
        ap = float(average_precision_score(target, prediction)) if positives and negatives else None
        item = {"ap": ap, "positive": positives, "negative": negatives}
        if with_auc:
            item["auroc"] = float(roc_auc_score(target, prediction)) if ap is not None else None
        result.append(item)
    return result


def average(items, key):
    values = [item[key] for item in items]
    if any(value is None for value in values):
        return None
    return float(np.mean(values))


def bootstrap_difference(y, groups, paired, replicates):
    unique = np.unique(groups)
    indices = [np.flatnonzero(groups == patient) for patient in unique]
    generator = np.random.default_rng(109)
    effects = []
    for _ in range(replicates):
        sample = np.concatenate(
            [indices[i] for i in generator.integers(len(unique), size=len(unique))]
        )
        target = y[sample]
        if not ((target == 0).any(axis=0) & (target == 1).any(axis=0)).all():
            continue
        effects.append(
            np.mean(
                [
                    average(scores(target, text[sample]), "ap")
                    - average(scores(target, random[sample]), "ap")
                    for text, random in paired
                ]
            )
        )
    interval = (
        np.quantile(effects, [0.025, 0.975]).tolist() if len(effects) >= 0.95 * replicates else None
    )
    return {"interval_95": interval, "valid_replicates": len(effects), "requested": replicates}
