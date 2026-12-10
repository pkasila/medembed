"""Confirmation of the 320-step text-vs-zero comparison on fresh CheXpert cohorts."""

import argparse
from pathlib import Path

import numpy as np

from . import robustness as robust
from .followup import resampled_ap
from ..core import digest, initialization, write_arrays, write_json
from .zero_grid import fit

BUDGETS = (200, 225, 250)
STEPS = (320,)
COHORTS = 24
REPEATS = robust.REPEATS
DRAW_SEED = 20261123
FIT_SEED = 20261124
BOOTSTRAP_SEED = 20261125
DRAWS = 5000


def fresh_design(args):
    config, original, _, base_protocol = robust.design(args)
    base_selection = robust.read_json(args.robustness / "manifest.json")
    if base_selection["protocol_sha256"] != digest(base_protocol):
        raise ValueError("Existing robustness cohorts do not match their saved protocol")
    old = {int(row["patient"]) for cohort in base_selection["cohorts"] for row in cohort}

    rows = robust.one_image_per_patient(original["splits"]["train"], 320)
    pool = robust.patients(rows)
    previous = {int(patient) for seed in config["seeds"]
                for patient in robust.sample_patients(pool, seed, max(config["sizes"]))}
    held_out = (set(robust.patients(original["splits"]["validation"]))
                | set(robust.patients(original["splits"]["test"])))
    eligible = sorted(set(pool) - previous - held_out - old)
    if len(eligible) < COHORTS * max(BUDGETS):
        raise ValueError("Insufficient unused patients for fresh confirmation cohorts")
    selected = np.random.default_rng(DRAW_SEED).permutation(eligible)[:COHORTS * max(BUDGETS)].tolist()
    by_id = {int(row["patient"]): row for row in rows}
    cohorts = [[by_id[pid] for pid in selected[offset:offset + max(BUDGETS)]]
               for offset in range(0, len(selected), max(BUDGETS))]
    seeds = np.random.SeedSequence(FIT_SEED).generate_state(COHORTS * REPEATS)
    if len(set(seeds.tolist())) != seeds.size:
        raise ValueError("Fit seeds must be unique")
    protocol = {
        "source_manifest_sha256": digest(original), "model": config["model"],
        "revision": config["revision"], "labels": original["labels"],
        "dataset": "CheXpert-v1.0-small", "method_comparison": ["text", "zero"],
        "budgets": BUDGETS, "steps": 320, "cohorts": COHORTS,
        "patients_per_cohort": max(BUDGETS), "repeats": REPEATS,
        "batch_size": robust.BATCH, "learning_rate": robust.RATE, "l2": robust.PENALTY,
        "cohort_draw_seed": DRAW_SEED, "fit_seed": FIT_SEED,
        "fit_seeds": seeds.reshape(COHORTS, REPEATS).tolist(),
        "excluded_prior_training_and_robustness_patients": len(previous | old),
        "disjoint_from_previous_cohorts": True,
        "evaluation": "same official valid.csv expert-labeled evaluation as prior grid",
        "bootstrap_replicates": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "inference": "paired patient and training-cohort bootstrap; simultaneous 95% interval across three budgets",
        "comparison_target": "independent fresh training cohorts; evaluation set held fixed",
    }
    selection = {"cohorts": cohorts, "protocol_sha256": digest(protocol)}
    return config, original, cohorts, protocol, selection


def analyze(logits, y, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    n_patients = int(inverse.max()) + 1
    rng_patient, rng_cohort = [np.random.default_rng(s) for s in
                               np.random.SeedSequence(BOOTSTRAP_SEED).spawn(2)]
    blocks, remaining = [], DRAWS
    while remaining:
        weights = rng_patient.multinomial(n_patients, np.full(n_patients, 1 / n_patients),
                                          size=remaining)[:, inverse]
        valid = ((weights @ (y == 1) > 0) & (weights @ (y == 0) > 0)).all(axis=1)
        blocks.append(weights[valid])
        remaining -= int(valid.sum())
    weights = np.vstack([np.ones(len(y), dtype=np.int16), *blocks]).astype(np.int16)
    cohort_weights = rng_cohort.multinomial(COHORTS, np.full(COHORTS, 1 / COHORTS), size=DRAWS)

    sampled, cells = [], []
    for bi, budget in enumerate(BUDGETS):
        ap = np.zeros((COHORTS, 2, DRAWS + 1))
        for c in range(COHORTS):
            for repeat in range(REPEATS):
                for method in range(2):
                    ap[c, method] += resampled_ap(y, logits[bi, c, repeat, method], weights).mean(axis=1) / REPEATS
        effect = ap[:, 0] - ap[:, 1]
        point = float(effect[:, 0].mean())
        draws = (effect[:, 1:].T * cohort_weights).sum(axis=1) / COHORTS
        sampled.append(draws)
        cells.append({"patients": budget, "steps": 320, "delta_macro_ap": point,
                      "macro_ap": {"text": float(ap[:, 0, 0].mean()),
                                   "zero": float(ap[:, 1, 0].mean())},
                      "positive_cohorts": int((effect[:, 0] > 0).sum()),
                      "by_cohort": effect[:, 0].tolist(),
                      "pointwise_ci_95": np.quantile(draws, [0.025, 0.975]).tolist()})
        print(f"Bootstrap complete: {budget} patients", flush=True)
    sampled = np.asarray(sampled)
    centers = np.asarray([cell["delta_macro_ap"] for cell in cells])
    scales = sampled.std(axis=1, ddof=1)
    critical = float(np.quantile(np.max(np.abs((sampled - centers[:, None]) / scales[:, None]), axis=0), .95))
    for cell, center, scale in zip(cells, centers, scales, strict=True):
        cell["simultaneous_ci_95"] = [float(center - critical * scale), float(center + critical * scale)]
    return cells, critical


def run(args):
    args.device = "cpu"
    config, original, cohorts, protocol, selection = fresh_design(args)
    robust.lock_json(args.output / "protocol.json", protocol)
    robust.lock_json(args.output / "manifest.json", selection)
    predictions = args.output / "predictions.npz"
    evaluation, y, groups, short = robust.acquire_evaluation(args, config, original)
    x_cohorts = robust.encode_cohorts(args, config, cohorts, protocol["source_manifest_sha256"])
    if not predictions.exists():
        logits = np.empty((len(BUDGETS), COHORTS, REPEATS, 2, *y.shape), dtype=np.float64)
        text = initialization(short, 0)["text"]
        for c, rows in enumerate(cohorts):
            train_y = np.asarray([r["y"] for r in rows])
            for budget_index, budget in enumerate(BUDGETS):
                for r, batch_seed in enumerate(protocol["fit_seeds"][c]):
                    for m, initial in enumerate((text, np.zeros_like(text))):
                        head = list(fit(x_cohorts[c][:budget], train_y[:budget], initial, batch_seed))[-1]
                        logits[budget_index, c, r, m] = evaluation @ head
        write_arrays(predictions, logits=logits, targets=y, patients=groups,
                     protocol_sha256=np.asarray(digest(protocol)))
    with np.load(predictions) as saved:
        if saved["protocol_sha256"].item() != digest(protocol):
            raise ValueError("Predictions do not match the fresh-cohort protocol")
        np.testing.assert_array_equal(y, saved["targets"])
        np.testing.assert_array_equal(groups, saved["patients"])
        expected = (len(BUDGETS), COHORTS, REPEATS, 2, *y.shape)
        if saved["logits"].shape != expected or not np.isfinite(saved["logits"]).all():
            raise ValueError("Invalid confirmation prediction array")
        cells, critical = analyze(saved["logits"], y, groups)
    write_json(args.output / "metrics.json", {
        "protocol_sha256": digest(protocol), "evaluation_patients": len(np.unique(groups)),
        "evaluation_images": len(y), "simultaneous_critical_value": critical, "cells": cells})
    print({"critical": critical, "cells": cells}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--full", type=Path, default=Path("runs/full"))
    parser.add_argument("--robustness", type=Path, default=Path("runs/robustness"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
