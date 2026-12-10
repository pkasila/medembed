"""Additional CheXpert analysis and locked VinDr-CXR evaluation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ..core import (average, digest, initialization, load_cache, objective, patients,
                      permuted_start, sample_patients, scores, with_bias, write_arrays,
                      write_json)

STEPS = (0, 8, 40, 160)
RATE, PENALTY, BATCH = 0.5, 0.001, 64
SIZES, SEEDS = (500, 2000, 5000), (17, 29, 43)
METHODS = ("random", "text", "permuted_text")
REPLICATES = 2000


def weights_by_patient(groups, y):
    _, group = np.unique(groups, return_inverse=True)
    count = int(group.max()) + 1
    rng = np.random.default_rng(109)
    draws = [np.bincount(rng.integers(count, size=count), minlength=count) for _ in range(REPLICATES)]
    weights = np.asarray(draws, dtype=np.int16)[:, group]
    valid = ((weights @ (y == 0) > 0) & (weights @ (y == 1) > 0)).all(axis=1)
    return np.vstack([np.ones(len(y), dtype=np.int16), weights[valid]])


def resampled_ap(y, logits, weights):
    """AP for all resamples, with equal scores treated as one threshold."""
    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[1] != len(y) or logits.shape != y.shape:
        raise ValueError("AP inputs have incompatible shapes")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("AP weights must be finite and nonnegative")
    columns = []
    for label in range(y.shape[1]):
        order = np.flatnonzero(y[:, label] >= 0)
        if not len(order):
            raise ValueError("Every AP resample requires both observed outcomes per label")
        order = order[np.argsort(-logits[order, label], kind="stable")]
        sorted_logits = logits[order, label]
        ends = np.r_[np.flatnonzero(np.diff(sorted_logits)), len(order) - 1]
        values = []
        for offset in range(0, len(weights), 128):
            w = weights[offset:offset + 128, order]
            total = np.cumsum(w, axis=1)[:, ends]
            tp = np.cumsum(w * y[order, label], axis=1)[:, ends]
            if np.any(tp[:, -1] <= 0) or np.any(total[:, -1] - tp[:, -1] <= 0):
                raise ValueError("Every AP resample requires both observed outcomes per label")
            precision = np.divide(tp, total, out=np.zeros(total.shape), where=total > 0)
            values.extend((precision * np.diff(tp, axis=1, prepend=0)).sum(axis=1) / tp[:, -1])
        columns.append(values)
    return np.asarray(columns).T


def paired_effect(y, weights, left, right):
    return np.mean([resampled_ap(y, a, weights) - resampled_ap(y, b, weights)
                    for a, b in zip(left, right, strict=True)], axis=0)


def estimate(values):
    return {"delta": float(values[0]),
            "interval_95": np.quantile(values[1:], [0.025, 0.975]).tolist()
            if len(values) - 1 >= 0.95 * REPLICATES else None,
            "valid_replicates": len(values) - 1}


def audit_original(full, weights, y, previous):
    effects = {}
    curves = {}
    for size in SIZES:
        for epoch in (1, 5, 20):
            def compare(left, right):
                return paired_effect(y, weights,
                                     [previous[f"{left}_{size}_{s}_{epoch}"] for s in SEEDS],
                                     [previous[f"{right}_{size}_{s}_{epoch}"] for s in SEEDS])

            effect = compare("text", "random")
            curves[size, epoch] = effect.mean(axis=1)
            effects[f"{size}_{epoch}_text_random"] = estimate(curves[size, epoch])
            if epoch == 5:
                effects[f"{size}_5_text_permuted"] = estimate(compare("text", "permuted_text").mean(axis=1))
                effects[f"{size}_5_descriptive_text"] = estimate(compare("text_descriptive", "text").mean(axis=1))
            if size == 500 and epoch == 5:
                effects["500_5_without_edema"] = estimate(np.delete(effect, 3, axis=1).mean(axis=1))
                effects["500_5_by_label"] = [estimate(column) for column in effect.T]

    primary = json.loads((full / "metrics.json").read_text())["primary"]
    reproduced = effects["500_5_text_random"]
    np.testing.assert_allclose(reproduced["delta"], primary["delta_macro_ap"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(reproduced["interval_95"], primary["interval_95"], atol=1e-12, rtol=0)
    effects["500_minus_5000_at_5_epochs"] = estimate(curves[500, 5] - curves[5000, 5])
    return effects


def optimize_heads(x, y, test_x, test_y, short, seed):
    heads = {**initialization(short, seed), "permuted_text": permuted_start(short, seed)}
    seconds = dict.fromkeys(heads, 0.0)
    rng = np.random.default_rng(seed)
    update = 0
    order = rng.permutation(len(x))
    batches = []
    for step in STEPS:
        while update < step:
            offset = update % ((len(x) + BATCH - 1) // BATCH) * BATCH
            if offset == 0 and update:
                order = rng.permutation(len(x))
            indices = order[offset:offset + BATCH]
            batches.append(indices.tolist())
            bx, by = x[indices], y[indices]
            for name, head in heads.items():
                started = time.perf_counter()
                _, gradient = objective(head, bx, by, PENALTY)
                heads[name] = head - RATE * gradient
                seconds[name] += time.perf_counter() - started
            update += 1
        for name, head in heads.items():
            logits = test_x @ head
            yield name, step, logits, {
                "macro_ap": average(scores(test_y, logits), "ap"),
                "train_objective": float(objective(head, x, y, PENALTY)[0]),
                "head_update_seconds": seconds[name], "updates": update,
                "batch_order_sha256": digest(batches),
            }


def chexpert(args):
    config = json.loads((args.full / "protocol.json").read_text())
    if tuple(config["sizes"]) != SIZES or tuple(config["seeds"]) != SEEDS:
        raise ValueError("Expected the original full CheXpert protocol")
    args.manifest = args.full / "manifest.json"
    manifest = json.loads(args.manifest.read_text())
    splits = [set(patients(manifest["splits"][name])) for name in ("train", "validation", "test")]
    if sum(map(len, splits)) != len(set.union(*splits)):
        raise ValueError("Patients overlap between CheXpert splits")
    data, short, _ = load_cache(args, config, manifest)
    train_x, train_y, train_patients = data["train"]
    test_x, test_y, groups = data["test"]
    train_x, test_x = with_bias(train_x), with_bias(test_x)
    by_patient = {p: idx for idx, p in enumerate(train_patients)}
    weights = weights_by_patient(groups, test_y)
    with np.load(args.full / "test_predictions.npz") as previous:
        np.testing.assert_array_equal(previous["patient"], groups)
        np.testing.assert_array_equal(previous["y"], test_y)
        original = audit_original(args.full, weights, test_y, previous)

    rows, predictions = [], {}
    for size in SIZES:
        for seed in SEEDS:
            idx = [by_patient[p] for p in sample_patients(sorted(splits[0]), seed, size)]
            for method, step, logits, row in optimize_heads(
                train_x[idx], train_y[idx], test_x, test_y, short, seed
            ):
                predictions[f"{method}_{size}_{seed}_{step}"] = logits
                rows.append(dict(row, method=method, size=size, seed=seed, step=step))

    contrasts, deltas = {}, {}
    for size in SIZES:
        for step in STEPS:
            text_logits = [predictions[f"text_{size}_{s}_{step}"] for s in SEEDS]
            for method in ("random", "permuted_text"):
                other_logits = [predictions[f"{method}_{size}_{s}_{step}"] for s in SEEDS]
                per_label = paired_effect(test_y, weights, text_logits, other_logits)
                key = f"{size}_{step}_text_{method}"
                deltas[key] = per_label.mean(axis=1)
                contrasts[key] = {"macro": estimate(deltas[key]),
                                  "by_label": dict(zip(manifest["labels"], map(estimate, per_label.T)))}
    primary = estimate(deltas["500_40_text_random"] - deltas["5000_40_text_random"])
    write_json(args.output / "metrics.json", {
        "steps": STEPS, "rate": RATE, "penalty": PENALTY, "batch_size": BATCH,
        "bootstrap_unit": "patient", "bootstrap_requested": REPLICATES,
        "test_patients": len(np.unique(groups)), "test_images": len(groups),
        "manifest_sha256": digest(manifest), "original": original,
        "primary": primary, "contrasts": contrasts, "runs": rows,
    })
    write_arrays(args.output / "test_predictions.npz", y=test_y, patient=groups, **predictions)
    plot_steps(args.output, rows)
    print(json.dumps(primary))


def factorial(args):
    config = json.loads((args.full / "protocol.json").read_text())
    args.manifest = args.full / "manifest.json"
    manifest = json.loads(args.manifest.read_text())
    data, short, _ = load_cache(args, config, manifest)
    train_x, train_y, train_patients = data["train"]
    test_x, test_y, groups = data["test"]
    train_x, test_x = with_bias(train_x), with_bias(test_x)
    patient_index = {patient: index for index, patient in enumerate(train_patients)}
    weights = weights_by_patient(groups, test_y)
    steps = (8, 40, 160)
    penalties = (0.0001, 0.001, 0.01)
    rows, predictions = [], {}

    for size in SIZES:
        for seed in SEEDS:
            indices = [patient_index[patient]
                       for patient in sample_patients(sorted(patients(manifest["splits"]["train"])), seed, size)]
            x, y = train_x[indices], train_y[indices]
            for penalty in penalties:
                heads = initialization(short, seed)
                generator = np.random.default_rng(seed)
                batches = []
                order = generator.permutation(len(x))
                for step in range(1, max(steps) + 1):
                    offset = (step - 1) % ((len(x) + BATCH - 1) // BATCH) * BATCH
                    if offset == 0 and step > 1:
                        order = generator.permutation(len(x))
                    batch = order[offset:offset + BATCH]
                    batches.append(batch.tolist())
                    for method, head in list(heads.items()):
                        _, gradient = objective(head, x[batch], y[batch], penalty)
                        heads[method] = head - RATE * gradient
                    if step in steps:
                        for method, head in heads.items():
                            logits = test_x @ head
                            predictions[f"{method}_{size}_{seed}_{penalty}_{step}"] = logits
                            rows.append({"method": method, "size": size, "seed": seed,
                                         "penalty": penalty, "step": step,
                                         "macro_ap": average(scores(test_y, logits), "ap"),
                                         "batch_order_sha256": digest(batches),
                                         "train_objective": float(objective(head, x, y, penalty)[0])})

    contrasts = {}
    for size in SIZES:
        for penalty in penalties:
            for step in steps:
                left = [predictions[f"text_{size}_{seed}_{penalty}_{step}"] for seed in SEEDS]
                right = [predictions[f"random_{size}_{seed}_{penalty}_{step}"] for seed in SEEDS]
                effect = paired_effect(test_y, weights, left, right).mean(axis=1)
                contrasts[f"{size}_{penalty}_{step}"] = estimate(effect)
    write_json(args.output / "metrics.json", {
        "steps": steps, "l2_penalties": penalties, "learning_rate": RATE,
        "batch_size": BATCH, "seeds": SEEDS, "bootstrap_unit": "patient",
        "test_patients": len(np.unique(groups)), "test_images": len(groups),
        "contrasts": contrasts, "runs": rows,
    })
    write_arrays(args.output / "test_predictions.npz", y=test_y, patient=groups, **predictions)
    plot_factorial(args.output, rows, steps, penalties)
    print(json.dumps(contrasts))


def plot_steps(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharey=True, layout="constrained")
    styles = {"random": ("Случайный", "#546273", "o"),
              "text": ("Текстовый", "#006d70", "s"),
              "permuted_text": ("Переставленный", "#a65120", "^")}
    for axis, size in zip(axes, SIZES):
        for method, (label, color, marker) in styles.items():
            aps = [np.mean([r["macro_ap"] for r in rows if
                            (r["size"], r["step"], r["method"]) == (size, step, method)]) for step in STEPS]
            axis.plot(STEPS, aps, label=label, color=color, marker=marker)
        axis.set(title=f"{size:,} пациентов".replace(",", " "), xlabel="Шаги SGD", xticks=STEPS)
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Macro-AP")
    axes[0].legend(fontsize=8, loc="lower right")
    figure.savefig(output / "step-curve.png", dpi=180)
    plt.close(figure)


def plot_factorial(output, rows, steps, penalties):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True, layout="constrained")
    for axis, size in zip(axes, SIZES):
        for penalty in penalties:
            means = []
            for step in steps:
                values = [row["macro_ap"] for row in rows
                          if row["size"] == size and row["penalty"] == penalty
                          and row["step"] == step and row["method"] == "text"]
                means.append(float(np.mean(values)))
            axis.plot(steps, means, marker="o", label=f"L2={penalty:g}")
        axis.set(title=f"{size:,} пациентов".replace(",", " "), xlabel="Шаги SGD", xticks=steps)
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Macro-AP, текстовая инициализация")
    axes[0].legend(fontsize=8)
    figure.savefig(output / "step-l2-curve.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    local = sub.add_parser("chexpert")
    local.add_argument("--cache", type=Path, default=Path("runs/cache"))
    local.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    local.add_argument("--image-batch", type=int, default=8)
    factorial_command = sub.add_parser("factorial")
    factorial_command.add_argument("--cache", type=Path, default=Path("runs/cache"))
    factorial_command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    factorial_command.add_argument("--image-batch", type=int, default=8)
    external = sub.add_parser("vindr")
    external.add_argument("--root", type=Path, required=True)
    external.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    robustness = sub.add_parser("robustness")
    robustness.add_argument("--root", type=Path, required=True)
    robustness.add_argument("--cache", type=Path, default=Path("runs/cache"))
    robustness.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    zero_grid = sub.add_parser("zero-grid")
    zero_grid.add_argument("--root", type=Path, required=True)
    zero_grid.add_argument("--cache", type=Path, default=Path("runs/cache"))
    zero_grid.add_argument("--robustness", type=Path, default=Path("runs/robustness"))
    zero_grid.add_argument("--refine-from", type=Path, help="Reuse 100 and 250 patient anchors from the base grid")
    for command in (local, factorial_command, external, robustness, zero_grid):
        command.add_argument("--full", type=Path, default=Path("runs/full"))
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.full.resolve():
        parser.error("--output must be separate from the original --full run")
    if args.command == "zero-grid" and args.output.resolve() == args.robustness.resolve():
        parser.error("--output must be separate from the robustness run")
    if args.command == "zero-grid" and args.refine_from and args.output.resolve() == args.refine_from.resolve():
        parser.error("--output must be separate from the base grid")
    with threadpool_limits(limits=2):
        if args.command == "chexpert":
            chexpert(args)
        elif args.command == "factorial":
            factorial(args)
        elif args.command == "robustness":
            from .robustness import run
            run(args)
        elif args.command == "zero-grid":
            from .zero_grid import run
            run(args)
        else:
            from ..datasets.vindr import evaluate
            evaluate(args, estimate, paired_effect, weights_by_patient, SEEDS, REPLICATES)


if __name__ == "__main__":
    main()
