"""Paired CheXpert comparison of text and zero starts across data and step budgets."""

from types import SimpleNamespace

import numpy as np

from . import robustness as robust
from ..core import digest, initialization, objective, write_arrays, write_json

BUDGETS = (50, 100, 250, 500)
REFINEMENT_BUDGETS = (100, 125, 150, 175, 200, 225, 250)
STEPS = (8, 40, 80, 160, 320)
DRAWS = 5000
SEED = 20261122


def fit(x, y, initial, seed):
    rng = np.random.default_rng(seed)
    head = initial.copy()
    offset = len(y)
    for step in range(1, STEPS[-1] + 1):
        if offset >= len(y):
            order = rng.permutation(len(y))
            offset = 0
        batch = order[offset:offset + robust.BATCH]
        offset += robust.BATCH
        gradient = objective(head, x[batch], y[batch], robust.PENALTY)[1]
        head -= robust.RATE * gradient
        if step in STEPS:
            yield head.copy()


def draw_weights(y, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    count = int(inverse.max()) + 1
    patient_seed, cohort_seed = np.random.SeedSequence(SEED).spawn(2)
    rng = np.random.default_rng(patient_seed)
    draws, remaining = [], DRAWS
    while remaining:
        weights = rng.multinomial(count, np.full(count, 1 / count), size=remaining)[:, inverse]
        valid = ((weights @ (y == 1) > 0) & (weights @ (y == 0) > 0)).all(axis=1)
        draws.append(weights[valid])
        remaining -= int(valid.sum())
    patient_weights = np.vstack([np.ones(len(y), dtype=np.int16), *draws]).astype(np.int16)
    cohort_weights = np.random.default_rng(cohort_seed).multinomial(
        robust.COHORTS, np.full(robust.COHORTS, 1 / robust.COHORTS), size=DRAWS
    )
    return patient_weights, cohort_weights


def analyze(logits, y, groups, budgets=BUDGETS):
    from .followup import resampled_ap

    if not ((y == 1).any(axis=0) & (y == 0).any(axis=0)).all():
        raise ValueError("Each evaluation label requires both outcomes")
    weights, cohort_weights = draw_weights(y, groups)
    observed, sampled, cells = [], [], []
    for budget, prediction_budget in zip(budgets, logits, strict=True):
        for step, predictions in zip(STEPS, prediction_budget, strict=True):
            ap = np.zeros((robust.COHORTS, 2, DRAWS + 1))
            for c, repeats in enumerate(predictions):
                for repeat in repeats:
                    for m, scores in enumerate(repeat):
                        ap[c, m] += resampled_ap(y, scores, weights).mean(axis=1) / robust.REPEATS
            effects = ap[:, 0] - ap[:, 1]
            point = float(effects[:, 0].mean())
            draws = (effects[:, 1:].T * cohort_weights).sum(axis=1) / robust.COHORTS
            observed.append(point)
            sampled.append(draws)
            cells.append({"patients": budget, "steps": step, "delta_macro_ap": point,
                          "macro_ap": dict(zip(("text", "zero"), ap[:, :, 0].mean(axis=0).tolist())),
                          "positive_cohorts": int((effects[:, 0] > 0).sum()),
                          "by_cohort": effects[:, 0].tolist(),
                          "pointwise_ci_95": np.quantile(draws, [0.025, 0.975]).tolist()})
        print(f"Bootstrap complete: {budget} patients", flush=True)
    bootstrap = np.asarray(sampled)
    point = np.asarray(observed)
    scale = bootstrap.std(axis=1, ddof=1)
    if np.any(scale <= 0):
        raise ValueError("Bootstrap variance must be positive for every grid cell")
    critical = float(np.quantile(np.max(np.abs((bootstrap - point[:, None]) / scale[:, None]), axis=0), 0.95))
    for row, effect, error in zip(cells, point, scale * critical, strict=True):
        row["simultaneous_ci_95"] = [float(effect - error), float(effect + error)]
    return cells, critical


def plot(output, cells, budgets=BUDGETS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = np.array([c["delta_macro_ap"] for c in cells]).reshape(len(budgets), len(STEPS))
    supported = np.array([c["simultaneous_ci_95"][0] > 0 for c in cells]).reshape(points.shape)
    fig, ax = plt.subplots(figsize=(8.3, 0.55 * len(budgets) + 1.1), layout="constrained")
    limit = max(abs(points.min()), abs(points.max()))
    image = ax.imshow(points, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(points):
        ax.text(j, i, f"{value:+.4f}".replace(".", ",") + (" ★" if supported[i, j] else ""),
                ha="center", va="center", color="white" if abs(value) > 0.67 * limit else "black")
    ax.set(xticks=range(len(STEPS)), xticklabels=STEPS, xlabel="Обновления SGD",
           yticks=range(len(budgets)), yticklabels=budgets, ylabel="Обучающие пациенты")
    fig.colorbar(image, ax=ax, label="Δ macro-AP")
    fig.savefig(output / "zero-grid.png", dpi=200)
    plt.close(fig)


def run(args):
    args.device = "cpu"
    config, original, cohorts, reference = robust.design(args)
    reference_hash = digest(reference)
    saved_manifest = robust.read_json(args.robustness / "manifest.json")
    if saved_manifest["protocol_sha256"] != reference_hash or saved_manifest["cohorts"] != cohorts:
        raise ValueError("Training cohorts do not match the completed robustness study")
    if not (args.robustness / "metrics.json").is_file():
        raise ValueError("The original robustness study must be complete")
    protocol = {
        "cohort_protocol_sha256": reference_hash, "source_manifest_sha256": digest(original),
        "model": config["model"], "revision": config["revision"], "labels": original["labels"],
        "methods": ["text", "zero"], "budgets": BUDGETS, "steps": STEPS,
        "cohorts": robust.COHORTS, "repeats": robust.REPEATS, "batch_size": robust.BATCH,
        "learning_rate": robust.RATE, "l2": robust.PENALTY, "bootstrap_replicates": DRAWS,
        "bootstrap_seed": SEED, "training_subsets": "nested prefixes of the locked random cohort order",
        "inference": "paired patient and training-cohort bootstrap; one simultaneous band for the entire grid",
    }
    budgets = BUDGETS
    reference_grid = None
    if args.refine_from is not None:
        if digest(robust.read_json(args.refine_from / "protocol.json")) != digest(protocol):
            raise ValueError("The base grid protocol does not match the refinement configuration")
        reference_grid = args.refine_from / "predictions.npz"
        base_hash = digest(protocol)
        budgets = REFINEMENT_BUDGETS
        protocol["budgets"] = budgets
        protocol["base_grid_protocol_sha256"] = base_hash
        protocol["reused_budgets"] = [100, 250]
    output = args.output
    robust.lock_json(output / "protocol.json", protocol)
    predictions = output / "predictions.npz"
    if not predictions.exists():
        evaluation, y, groups, short = robust.acquire_evaluation(args, config, original)
        x_cohorts = robust.encode_cohorts(args, config, cohorts, protocol["source_manifest_sha256"])
        logits = np.empty((len(budgets), len(STEPS), robust.COHORTS, robust.REPEATS, 2, *y.shape))
        text = initialization(short, 0)["text"]
        if reference_grid is not None:
            with np.load(reference_grid) as base:
                if base["protocol_sha256"].item() != base_hash:
                    raise ValueError("The base predictions do not match their protocol")
                np.testing.assert_array_equal(y, base["targets"])
                np.testing.assert_array_equal(groups, base["patients"])
                for budget in protocol["reused_budgets"]:
                    logits[budgets.index(budget)] = base["logits"][BUDGETS.index(budget)]
        for c, rows in enumerate(cohorts):
            train_y = np.asarray([r["y"] for r in rows])
            for i, n in enumerate(budgets):
                if reference_grid is not None and n in protocol["reused_budgets"]:
                    continue
                for r, (batch_seed, _) in enumerate(reference["fit_seeds"][c]):
                    for m, initial in enumerate((text, np.zeros_like(text))):
                        for j, head in enumerate(fit(x_cohorts[c][:n], train_y[:n], initial, batch_seed)):
                            logits[i, j, c, r, m] = evaluation @ head
        if reference_grid is None:
            with np.load(args.robustness / "predictions.npz") as anchor:
                if anchor["protocol_sha256"].item() != reference_hash:
                    raise ValueError("Saved reference predictions do not match their protocol")
                np.testing.assert_array_equal(anchor["targets"], y)
                np.testing.assert_array_equal(anchor["patients"], groups)
                for epoch_index, step in enumerate((8, 40, 160)):
                    np.testing.assert_allclose(logits[-1, STEPS.index(step)],
                                               anchor["logits"][epoch_index][:, :, (0, 2)],
                                               atol=1e-12, rtol=0)
        write_arrays(predictions, logits=logits, targets=y, patients=groups,
                     protocol_sha256=np.asarray(digest(protocol)))
    with np.load(predictions) as saved:
        if saved["protocol_sha256"].item() != digest(protocol):
            raise ValueError("Predictions do not match the grid protocol")
        logits, y, groups = saved["logits"], saved["targets"], saved["patients"]
        expected = (len(budgets), len(STEPS), robust.COHORTS, robust.REPEATS, 2, *y.shape)
        if logits.shape != expected or not np.isfinite(logits).all():
            raise ValueError("Invalid prediction grid")
        cells, critical = analyze(logits, y, groups, budgets)
    plot(output, cells, budgets)
    write_json(output / "metrics.json", {"protocol_sha256": digest(protocol),
               "evaluation_patients": len(np.unique(groups)), "evaluation_images": len(y),
               "simultaneous_critical_value": critical, "cells": cells})
