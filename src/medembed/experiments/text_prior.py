"""Exploratory CheXpert validation of text priors after full convergence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ..core import (cache_layout, digest, objective, patients, sample_patients,
                      scores, shard_path, with_bias, write_arrays, write_json,
                      average, encode_prompts, load_encoder)


BUDGETS = (100, 250, 500, 1000, 5000)
PENALTIES = (0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0)
BLEND = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
SPLIT_SEED = 2206
BOOTSTRAP_REPLICATES = 10_000
VINDR_BOOTSTRAP_SEED = 20261118
METHODS = ("ridge", "text_center", "shuffled_center", "text_subspace", "randomized_subspace")


def read_split(batches, cache, name):
    blocks = batches[name]
    rows = [row for block in blocks for row in block]
    features = []
    for block in blocks:
        with np.load(shard_path(cache, name, block)) as archive:
            features.append(archive["x"])
    return (with_bias(np.concatenate(features).astype(np.float64)),
            np.array([row["y"] for row in rows]), np.array([row["patient"] for row in rows]))


def fit(x, y, penalty, center, basis):
    shape = center.shape

    def evaluate(flat):
        head = flat.reshape(shape)
        loss, grad = objective(head, x, y, 0.0)
        difference = head - center
        loss += 0.5 * penalty * np.square(difference).sum()
        grad += penalty * difference
        if basis is not None:
            outside = head[:-1] - basis @ (basis.T @ head[:-1])
            loss += 0.5 * 9 * penalty * np.square(outside).sum()
            grad[:-1] += 9 * penalty * outside
        return loss, grad.ravel()

    result = minimize(evaluate, np.zeros(center.size), method="L-BFGS-B", jac=True,
                      options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 2000})
    max_gradient = float(np.max(np.abs(result.jac)))
    if not np.isfinite(result.fun) or max_gradient > 1e-6:
        raise RuntimeError(f"Convergence check failed: {result.message}, gradient={max_gradient:g}")
    return result.x.reshape(shape), max_gradient


def column_ap(y, x, head):
    return np.asarray([row["ap"] for row in scores(y, x @ head)], dtype=float)


def mean_ap(x, y, heads):
    return np.mean([column_ap(y, x, head) for head in heads], axis=0)


def unit_columns(head):
    return head / np.linalg.norm(head[:-1], axis=0)


def run(args):
    config = json.loads((args.full / "protocol.json").read_text())
    manifest = json.loads((args.full / "manifest.json").read_text())
    batches, cache = cache_layout(args, manifest, config)
    train_x, train_y, train_groups = read_split(batches, cache, "train")
    val_x, val_y, val_groups = read_split(batches, cache, "validation")
    if len(set(val_groups)) != len(val_groups) or set(train_groups) & set(val_groups):
        raise ValueError("Expected one validation image per patient and disjoint patient splits")
    ordered = np.argsort(val_groups)
    order = np.random.default_rng(SPLIT_SEED).permutation(ordered)
    tune, audit = np.array_split(order, 2)
    with np.load(cache / "prototypes.npz") as prototypes:
        vectors = prototypes["short"].T.astype(np.float64)
    text = np.vstack((vectors, np.zeros((1, vectors.shape[1]))))
    zero = np.zeros_like(text)
    basis, _, _ = np.linalg.svd(vectors, full_matrices=False)
    pool = patients(manifest["splits"]["train"])
    index = {pid: i for i, pid in enumerate(train_groups)}
    rows = {}
    saved_heads = {}
    max_gradient = 0.0
    for n in BUDGETS:
        heads = {method: {p: [] for p in PENALTIES} for method in METHODS}
        for seed in config["seeds"]:
            indices = [index[pid] for pid in sample_patients(pool, seed, n)]
            rng = np.random.default_rng(np.random.SeedSequence([seed, SPLIT_SEED]))
            shifted = np.roll(vectors, 1 + seed % (vectors.shape[1] - 1), axis=1)
            shifted *= np.linalg.norm(vectors, axis=0) / np.linalg.norm(shifted, axis=0)
            shifted = np.vstack((shifted, zero[-1:]))
            order = rng.permutation(len(vectors))
            signs = rng.choice([-1, 1], len(vectors))
            control_basis = basis[order] * signs[:, None]
            designs = ((zero, None), (text, None), (shifted, None), (zero, basis), (zero, control_basis))
            for method, (center, projection) in zip(METHODS, designs, strict=True):
                for penalty in PENALTIES:
                    head, grad = fit(train_x[indices], train_y[indices], penalty, center, projection)
                    heads[method][penalty].append(head)
                    max_gradient = max(max_gradient, grad)
        candidates = {}
        for method, grid in heads.items():
            penalty = max(grid, key=lambda p: mean_ap(val_x[tune], val_y[tune], grid[p]).mean())
            candidates[method] = ({"l2": penalty}, grid[penalty])
        ridge = candidates["ridge"][1]
        mixes = {a: [(1 - a) * unit_columns(w) + a * unit_columns(text) for w in ridge] for a in BLEND}
        alpha = max(mixes, key=lambda a: mean_ap(val_x[tune], val_y[tune], mixes[a]).mean())
        candidates["blend"] = ({"text_weight": alpha, **candidates["ridge"][0]}, mixes[alpha])
        per_seed_blend = []
        per_seed_weights = []
        for head in ridge:
            options = [(1 - a) * unit_columns(head) + a * unit_columns(text) for a in BLEND]
            best = int(np.argmax([column_ap(val_y[tune], val_x[tune], w).mean() for w in options]))
            per_seed_blend.append(options[best])
            per_seed_weights.append(BLEND[best])
        candidates["blend_per_seed"] = ({"text_weights": per_seed_weights,
                                          **candidates["ridge"][0]}, per_seed_blend)
        adaptive, adaptive_weights = [], []
        for head in ridge:
            columns, weights = [], []
            for label in range(val_y.shape[1]):
                ap_values = []
                for weight in BLEND:
                    mixed = (1 - weight) * unit_columns(head[:, [label]]) + weight * unit_columns(text[:, [label]])
                    ap_values.append(scores(val_y[tune][:, [label]], val_x[tune] @ mixed)[0]["ap"])
                weight = BLEND[int(np.argmax(ap_values))]
                columns.append((1 - weight) * unit_columns(head[:, [label]]) + weight * unit_columns(text[:, [label]]))
                weights.append(weight)
            adaptive.append(np.concatenate(columns, axis=1))
            adaptive_weights.append(weights)
        candidates["adaptive_blend"] = ({}, adaptive)
        candidates["zero_shot"] = ({}, [text] * len(ridge))
        rows[n] = {}
        for method, (params, selected) in candidates.items():
            audit_ap = np.stack([column_ap(val_y[audit], val_x[audit], head) for head in selected])
            tune_ap = mean_ap(val_x[tune], val_y[tune], selected)
            rows[n][method] = {
                "params": params,
                "tune_macro_ap": float(tune_ap.mean()),
                "audit_macro_ap": float(audit_ap.mean()),
                "audit_macro_ap_by_cohort": audit_ap.mean(axis=1).tolist(),
                "audit_ap_by_label": dict(zip(manifest["labels"], audit_ap.mean(axis=0).tolist())),
            }
            if method == "adaptive_blend":
                rows[n][method]["text_weight_by_label"] = dict(zip(manifest["labels"], np.mean(adaptive_weights, axis=0).tolist()))
            for seed, head in zip(config["seeds"], selected):
                saved_heads[f"{method}_{n}_{seed}"] = head
        print(n, {name: round(row["audit_macro_ap"], 5) for name, row in rows[n].items()}, flush=True)
    write_arrays(args.output / "heads.npz", **saved_heads)
    heads_sha256 = hashlib.sha256((args.output / "heads.npz").read_bytes()).hexdigest()
    write_json(args.output / "metrics.json", {
        "scope": "Exploratory, reused CheXpert development validation split into disjoint tuning and audit patients. No expert or external test scored.",
        "encoder": config["model"], "encoder_revision": config["revision"], "manifest_sha256": digest(manifest),
        "seeds": config["seeds"], "split_seed": SPLIT_SEED, "l2_grid": PENALTIES,
        "blend_grid": BLEND, "relative_outside_text_subspace_penalty": 10,
        "text_subspace_dimension": basis.shape[1], "max_gradient": max_gradient,
        "tune_patients": len(tune), "audit_patients": len(audit),
        "audit_patients_sha256": digest(val_groups[audit].tolist()),
        "heads_sha256": heads_sha256, "budgets": rows,
    })


def analyze(args):
    """Paired patient bootstrap of the frozen internal audit predictions."""
    from .followup import resampled_ap

    config = json.loads((args.full / "protocol.json").read_text())
    manifest = json.loads((args.full / "manifest.json").read_text())
    batches, cache = cache_layout(args, manifest, config)
    val_x, val_y, val_groups = read_split(batches, cache, "validation")
    order = np.random.default_rng(SPLIT_SEED).permutation(np.argsort(val_groups))
    _, audit = np.array_split(order, 2)
    audit_x, audit_y = val_x[audit], val_y[audit]
    audit_groups = val_groups[audit]
    if len(set(audit_groups)) != len(audit_groups):
        raise ValueError("Expected one validation image per patient")
    unique, group = np.unique(audit_groups, return_inverse=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    draws = np.asarray([
        np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        for _ in range(args.replicates)
    ], dtype=np.int16)
    expanded = draws[:, group]
    valid = ((expanded @ (audit_y == 0) > 0) & (expanded @ (audit_y == 1) > 0)).all(axis=1)
    weights = np.vstack((np.ones(len(audit_y), dtype=np.int16), expanded[valid]))

    predictions = {}
    with np.load(args.study / "heads.npz") as existing:
        analysis_methods = tuple(m for m in ("ridge", "blend", "blend_per_seed", "adaptive_blend")
                                 if f"{m}_100_{config['seeds'][0]}" in existing)
    with np.load(args.study / "heads.npz") as heads:
        for method in analysis_methods:
            for budget in BUDGETS:
                per_seed = [resampled_ap(audit_y, audit_x @ heads[f"{method}_{budget}_{seed}"], weights)
                            for seed in config["seeds"]]
                predictions[method, budget] = np.mean(per_seed, axis=0)

    source_metrics = json.loads((args.study / "metrics.json").read_text())
    for method in analysis_methods:
        for budget in BUDGETS:
            actual = float(predictions[method, budget][0].mean())
            expected = source_metrics["budgets"][str(budget)][method]["audit_macro_ap"]
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0,
                                       err_msg=f"Audit reconstruction mismatch for {method}/{budget}")

    def interval(values):
        return {"delta_macro_ap": float(values[0]),
                "interval_95": np.quantile(values[1:], [0.025, 0.975]).tolist(),
                "valid_replicates": len(values) - 1}

    comparisons = {}
    baseline = predictions["ridge", 500]
    threshold = float(baseline[0].mean())
    for budget in BUDGETS:
        comparisons[f"adaptive_minus_blend_{budget}"] = interval(
            predictions["adaptive_blend", budget].mean(axis=1)
            - predictions["blend", budget].mean(axis=1))
        for method in ("blend", "adaptive_blend"):
            comparison = predictions[method, budget].mean(axis=1) - baseline.mean(axis=1)
            comparisons[f"{method}_minus_ridge_500_threshold_{budget}"] = interval(comparison)
        if "blend_per_seed" in analysis_methods:
            comparisons[f"adaptive_minus_blend_per_seed_{budget}"] = interval(
                predictions["adaptive_blend", budget].mean(axis=1)
                - predictions["blend_per_seed", budget].mean(axis=1))
    attainment = {}
    for method in ("blend", "adaptive_blend"):
        attainment[method] = next((budget for budget in BUDGETS
                                   if source_metrics["budgets"][str(budget)][method]["audit_macro_ap"] >= threshold), None)

    per_label = {}
    for budget in (100, 500):
        per_label[str(budget)] = {}
        for method, reference in (("adaptive_blend", "blend"), ("adaptive_blend", "ridge_500")):
            right = baseline if reference == "ridge_500" else predictions[reference, budget]
            difference = predictions[method, budget] - right
            per_label[str(budget)][f"{method}_minus_{reference}"] = {
                label: interval(difference[:, index])
                for index, label in enumerate(manifest["labels"])
            }

    result = {
        "scope": "Exploratory patient-cluster bootstrap on the fixed CheXpert internal audit split. Hyperparameters and heads are frozen.",
        "audit_patients": len(unique), "audit_images": len(audit_y),
        "bootstrap_unit": "patient", "bootstrap_requested": args.replicates,
        "bootstrap_valid": len(weights) - 1, "bootstrap_seed": args.bootstrap_seed,
        "audit_split_seed": SPLIT_SEED, "audit_patients_sha256": digest(unique.tolist()),
        "baseline": {"method": "ridge", "budget": 500, "macro_ap": threshold},
        "comparisons": comparisons, "first_budget_reaching_baseline": attainment,
        "per_label_secondary": per_label,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "uncertainty.json", result)
    print(json.dumps({"baseline": result["baseline"], "attainment": attainment,
                      "primary": comparisons["adaptive_minus_blend_100"]}, indent=2))


def evaluate_vindr(args):
    import torch
    from ..datasets.vindr import LABELS, PREPROCESS, dicom_image, read_labels

    study = args.study
    metrics = json.loads((study / "metrics.json").read_text())
    heads_path = study / "heads.npz"
    if hashlib.sha256(heads_path.read_bytes()).hexdigest() != metrics["heads_sha256"]:
        raise ValueError("Saved study heads do not match the selected CheXpert checkpoint")
    config = json.loads((args.full / "protocol.json").read_text())
    manifest = json.loads((args.full / "manifest.json").read_text())
    if digest(manifest) != metrics["manifest_sha256"]:
        raise ValueError("The full-run manifest does not match the selected CheXpert heads")
    if manifest["labels"] != list(LABELS):
        raise ValueError("VinDr label order does not match the selected CheXpert heads")
    if list(config["prompts"]) != manifest["labels"]:
        raise ValueError("The full-run prompt order does not match the selected CheXpert heads")
    if config["seeds"] != metrics["seeds"]:
        raise ValueError("The full-run seed list does not match the selected CheXpert heads")
    if (config["model"] != metrics["encoder"] or
            config["revision"] != metrics["encoder_revision"]):
        raise ValueError("The full-run encoder does not match the selected CheXpert heads")
    labels_path = args.root / "annotations" / "image_labels_test.csv"
    paths_dir = args.root / "test"
    if not labels_path.is_file() or not paths_dir.is_dir():
        raise SystemExit(f"VinDr-CXR test data are missing under {args.root}")
    rows = read_labels(labels_path)
    image_paths = [paths_dir / f"{image_id}.dicom" for image_id, _ in rows]
    if not all(path.is_file() for path in image_paths):
        raise SystemExit("At least one annotated VinDr test DICOM is missing")
    model, transform, tokenizer = load_encoder(config, args.device)
    short, _ = encode_prompts(model, tokenizer, config, args.device)
    identifiers, features = [], []
    for offset in range(0, len(rows), 8):
        images = []
        for image_path in image_paths[offset:offset + 8]:
            import pydicom
            dicom = pydicom.dcmread(image_path)
            identifiers.append(str(dicom.get("PatientID") or "").strip())
            images.append(transform(dicom_image(dicom)))
        with torch.inference_mode():
            features.extend(model.encode_image(torch.stack(images).to(args.device), normalize=True).cpu().numpy())
    x = with_bias(np.asarray(features, dtype=np.float64))
    y = np.asarray([target for _, target in rows])
    groups = identifiers if all(identifiers) else [image_id for image_id, _ in rows]
    unit = "patient" if all(identifiers) else "image"
    predictions = {}
    with np.load(heads_path) as archive:
        for budget in BUDGETS:
            for method in ("ridge", "text_center", "shuffled_center", "text_subspace",
                           "randomized_subspace", "blend", "blend_per_seed", "adaptive_blend"):
                if f"{method}_{budget}_{metrics['seeds'][0]}" not in archive:
                    continue
                predictions[f"{method}_{budget}"] = np.stack([
                    x @ archive[f"{method}_{budget}_{seed}"] for seed in config["seeds"]
                ], axis=0)
    predictions["zero_shot"] = np.asarray(features) @ short.T
    results = {}
    for method, logits in predictions.items():
        by_seed = [scores(y, z, with_auc=True) for z in (logits if logits.ndim == 3 else [logits])]
        per_label = [{key: (float(np.mean([rows[i][key] for rows in by_seed]))
                            if key in {"ap", "auroc"} else by_seed[0][i][key])
                      for key in by_seed[0][i]} for i in range(y.shape[1])]
        results[method] = {"macro_ap": average(per_label, "ap"),
                           "macro_auroc": average(per_label, "auroc"),
                           "by_label": dict(zip(LABELS, per_label))}
    unique = sorted(set(groups))
    group_index = {group: index for index, group in enumerate(unique)}
    row_groups = np.asarray([group_index[group] for group in groups])
    rng = np.random.default_rng(VINDR_BOOTSTRAP_SEED)
    effects = []
    reference = "blend_per_seed_100" if "blend_per_seed_100" in predictions else "blend_100"
    weight_values = [predictions["adaptive_blend_100"], predictions[reference]]
    from .followup import resampled_ap
    batch_weights = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        batch_weights.append(sampled[row_groups])
    patient_weights = np.asarray(batch_weights, dtype=np.int16)
    valid = ((patient_weights @ (y == 0) > 0) & (patient_weights @ (y == 1) > 0)).all(axis=1)
    weights = np.vstack((np.ones(len(y), dtype=np.int16), patient_weights[valid]))
    effect = np.mean([resampled_ap(y, a, weights) - resampled_ap(y, b, weights)
                      for a, b in zip(*weight_values, strict=True)], axis=0)
    macro = effect.mean(axis=1)
    output = {"dataset": "VinDr-CXR 1.0.0 consensus test", "images": len(y),
              "bootstrap_unit": unit, "bootstrap_groups": len(unique),
              "bootstrap_requested": BOOTSTRAP_REPLICATES, "bootstrap_valid": len(macro)-1,
              "bootstrap_seed": VINDR_BOOTSTRAP_SEED,
              "primary": {"reference": reference, "delta_macro_ap": float(macro[0]),
                          "interval_95": np.quantile(macro[1:], [0.025, .975]).tolist()},
              "preprocessing": PREPROCESS, "label_mapping": LABELS,
              "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
              "encoder_revision": config["revision"], "heads_sha256": metrics["heads_sha256"],
              "results": results}
    write_json(args.output / "metrics.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    chexpert = sub.add_parser("chexpert")
    vindr = sub.add_parser("vindr")
    analysis = sub.add_parser("analyze")
    for command in (chexpert, vindr, analysis):
        command.add_argument("--full", type=Path, default=Path("runs/full"))
    chexpert.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    chexpert.add_argument("--cache", type=Path, default=Path("runs/cache"))
    chexpert.add_argument("--output", type=Path, default=Path("runs/text-prior"))
    chexpert.add_argument("--image-batch", type=int, default=8)
    vindr.add_argument("--study", type=Path, default=Path("runs/text-prior"))
    vindr.add_argument("--root", type=Path, default=Path("data/vindr-cxr"))
    vindr.add_argument("--output", type=Path, default=Path("runs/text-prior-vindr"))
    analysis.add_argument("--study", type=Path, default=Path("runs/text-prior"))
    analysis.add_argument("--output", type=Path, default=Path("runs/text-prior"))
    analysis.add_argument("--replicates", type=int, default=10000)
    analysis.add_argument("--bootstrap-seed", type=int, default=20261119)
    analysis.add_argument("--image-batch", type=int, default=8)
    analysis.add_argument("--cache", type=Path, default=Path("runs/cache"))
    analysis.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.command == "chexpert":
            run(args)
        elif args.command == "vindr":
            evaluate_vindr(args)
        else:
            analyze(args)
