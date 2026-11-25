"""Exploratory follow-up hypotheses for CheXpert text initialization."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from followup import resampled_ap, weights_by_patient as legacy_weights_by_patient
from medembed import (average, digest, initialization, load_cache, objective,
                      patients, sample_patients, scores, with_bias, write_arrays,
                      write_json)


SIZES = (500, 5000)
COHORT_SEEDS = (17, 29, 43)
REPEATS = (101, 211, 307, 401, 503)
PENALTIES = (0.0, 0.0001, 0.001, 0.01)
CHECKPOINTS = (0, 8, 40, 80, 160, 320)
RATE, BATCH = 0.5, 64
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261118


def seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1, dtype=np.uint32)[0])


def initial_heads(short, cohort_seed, repeat):
    init_seed = seed(cohort_seed, repeat, 1)
    heads = initialization(short, init_seed)
    vectors = short.copy()
    norms = np.linalg.norm(vectors, axis=1)
    rng = np.random.default_rng(seed(cohort_seed, repeat, 2))
    geometric = {}
    for index in range(4):
        permutation = rng.permutation(vectors.shape[1])
        signs = rng.choice(np.array([-1.0, 1.0]), size=vectors.shape[1])
        transformed = vectors[:, permutation] * signs
        np.testing.assert_allclose(transformed @ transformed.T,
                                   vectors @ vectors.T, atol=1e-7, rtol=1e-6)
        geometric[f"coordinate_{index}"] = np.vstack((transformed.T, np.zeros(5)))

    # Every nonzero cyclic shift assigns a different label prototype to each head.
    # Rescaling restores the original target-column norm after reassignment.
    shifted = {}
    for offset in range(1, len(vectors)):
        prototypes = np.roll(vectors, offset, axis=0).copy()
        prototypes *= (norms / np.linalg.norm(prototypes, axis=1))[:, None]
        shifted[f"label_shift_{offset}"] = np.vstack((prototypes.T, np.zeros(5)))
    return heads, geometric, shifted, init_seed


def make_batches(n, rng, count):
    """Epoch-shuffled mini-batches; preserve the final partial batch."""
    batches = []
    order = rng.permutation(n)
    per_epoch = (n + BATCH - 1) // BATCH
    for step in range(count):
        batch_index = step % per_epoch
        offset = batch_index * BATCH
        if batch_index == 0 and step:
            order = rng.permutation(n)
        batches.append(order[offset:min(offset + BATCH, n)])
    return batches


def head_metrics(y, logits):
    return {"macro_ap": average(scores(y, logits), "ap"),
            "per_label_ap": [row["ap"] for row in scores(y, logits)]}


def fit_grid(x, y, short, cohort_seed, repeat):
    heads, geometric, shifted, init_seed = initial_heads(short, cohort_seed, repeat)
    rng = np.random.default_rng(seed(cohort_seed, repeat, 3))
    batches = make_batches(len(x), rng, max(CHECKPOINTS))
    snapshots = {"init_random_seed": init_seed,
                 "batch_order_sha256": digest([b.tolist() for b in batches])}
    all_heads = {**heads}
    heads = dict(heads)
    for penalty in PENALTIES:
        current = {key: value.copy() for key, value in heads.items()}
        penalty_rows = {}
        for step in range(0, max(CHECKPOINTS) + 1):
            if step in CHECKPOINTS:
                penalty_rows[step] = {name: value.copy() for name, value in current.items()}
            if step == max(CHECKPOINTS):
                break
            indices = batches[step]
            for name, value in current.items():
                _, gradient = objective(value, x[indices], y[indices], penalty)
                current[name] = value - RATE * gradient
        snapshots[penalty] = penalty_rows

    # Negative controls are only evaluated at the pre-specified H1 endpoint.
    all_heads.update(geometric)
    all_heads.update(shifted)
    control = {}
    for name, start in {**geometric, **shifted}.items():
        value = start.copy()
        for indices in batches[:40]:
            _, gradient = objective(value, x[indices], y[indices], 0.001)
            value -= RATE * gradient
        control[name] = value
    snapshots["controls_40"] = control
    return snapshots


def fit_exposure_controls(x, y, short, cohort_seed, repeat):
    """H4: exactly 2,560 presentations in 40 batches, shared first 500."""
    heads, _, _, init_seed = initial_heads(short, cohort_seed, repeat)
    rng = np.random.default_rng(seed(cohort_seed, repeat, 4))
    first = rng.permutation(len(x))[:500]
    available = np.setdiff1d(np.arange(len(x)), first, assume_unique=False)
    extra = rng.permutation(available)[:2060]
    # Both streams share their first 500 patient presentations exactly.
    # Batch eight contains those last 52 shared observations plus 12 observations
    # that are replayed from the 500-patient cohort or are new in the unique arm.
    replay_stream = np.concatenate([first, rng.choice(first, size=2060, replace=True)])
    unique_stream = np.concatenate([first, extra])
    assert replay_stream.shape == unique_stream.shape == (40 * BATCH,)
    np.testing.assert_array_equal(replay_stream[:500], unique_stream[:500])
    snapshots = {"init_random_seed": init_seed,
                 "shared_prefix_presentations": 500,
                 "replay_unique_patients": int(np.unique(replay_stream).size),
                 "unique_arm_patients": int(np.unique(unique_stream).size),
                 "replay_stream_sha256": digest(replay_stream.tolist()),
                 "unique_stream_sha256": digest(unique_stream.tolist())}
    result = {}
    for method, start in heads.items():
        for arm, stream in (("replay", replay_stream), ("unique", unique_stream)):
            value = start.copy()
            checkpoints = {0: value.copy()}
            for step in range(1, 41):
                indices = stream[(step - 1) * BATCH:step * BATCH]
                _, gradient = objective(value, x[indices], y[indices], 0.001)
                value -= RATE * gradient
                if step in (8, 40):
                    checkpoints[step] = value.copy()
            result[f"{method}_{arm}"] = checkpoints
    return snapshots, result


def bootstrap_weights(groups, y):
    # Generate the point estimate plus 10,000 valid patient-cluster draws.
    _, group = np.unique(groups, return_inverse=True)
    count = int(group.max()) + 1
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.bincount
    rows = [np.ones(count, dtype=np.int16)]
    # Draw in chunks to avoid a second large temporary allocation.
    chunks = []
    for _ in range(BOOTSTRAP_REPLICATES):
        chunks.append(draws(rng.integers(count, size=count), minlength=count))
    patient_weights = np.asarray(chunks, dtype=np.int16)
    expanded = patient_weights[:, group]
    valid = ((expanded @ (y == 0) > 0) & (expanded @ (y == 1) > 0)).all(axis=1)
    return np.vstack((np.ones(len(y), dtype=np.int16), expanded[valid]))


def bootstrap_summary(values):
    values = np.asarray(values)
    if len(values) < BOOTSTRAP_REPLICATES * 0.95:
        raise RuntimeError(f"Only {len(values) - 1} valid patient bootstrap draws")
    return {"estimate": float(values[0]),
            "interval_95": np.quantile(values[1:], [0.025, 0.975]).tolist(),
            "interval_bonferroni_99_1667": np.quantile(values[1:], [0.05 / (2 * 6), 1 - 0.05 / (2 * 6)]).tolist(),
            "valid_replicates": int(len(values) - 1)}


def reproduce_legacy_anchor(test_y, groups, full):
    """Recompute the original 500-patient / 40-update result from frozen logits."""
    saved = full.parent / "step-l2"
    with np.load(saved / "test_predictions.npz") as pred:
        np.testing.assert_array_equal(pred["y"], test_y)
        np.testing.assert_array_equal(pred["patient"], groups)
        weights = legacy_weights_by_patient(groups, test_y)
        seed_effects = []
        for cohort in COHORT_SEEDS:
            text = resampled_ap(test_y, pred[f"text_500_{cohort}_0.001_40"], weights)
            random = resampled_ap(test_y, pred[f"random_500_{cohort}_0.001_40"], weights)
            seed_effects.append(text - random)
        values = np.mean(seed_effects, axis=0).mean(axis=1)
    estimate = {"delta": float(values[0]),
                "interval_95": np.quantile(values[1:], [0.025, 0.975]).tolist(),
                "valid_replicates": len(values) - 1}
    expected = json.loads((saved / "metrics.json").read_text())["contrasts"]["500_0.001_40"]
    np.testing.assert_allclose(estimate["delta"], expected["delta"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(estimate["interval_95"], expected["interval_95"], atol=1e-12, rtol=0)
    return {**estimate, "matches_saved_factorial_result": True,
            "source": "Recomputed from frozen per-seed test logits in runs/step-l2"}


def aggregate_runs(run_effects):
    """Equal-weight repeats within cohort, then equal-weight cohorts."""
    # [draw, cohort, repeat, ...]
    return run_effects.mean(axis=2).mean(axis=1)


def q_contrasts(scores_by_key, y, weights, cohort_count=3, repeat_count=5):
    cache = {}

    def aps(key):
        if key not in cache:
            cache[key] = resampled_ap(y, scores_by_key[key], weights).mean(axis=1)
        return cache[key]

    return aps, cache


def compute_hypotheses(all_preds, val_preds, y_test, weights, labels):
    aps, cache = q_contrasts(all_preds, y_test, weights)
    shape = (len(weights), len(COHORT_SEEDS), len(REPEATS))
    h1_geo = np.zeros(shape)
    h1_label = np.zeros(shape)
    for ci, cohort in enumerate(COHORT_SEEDS):
        for ri, repeat in enumerate(REPEATS):
            suffix = f"c{cohort}_r{repeat}"
            text = aps(f"text_n500_p0.001_s40_{suffix}")
            geo = np.mean([aps(f"coordinate_{i}_n500_s40_{suffix}") for i in range(4)], axis=0)
            lab = np.mean([aps(f"label_shift_{i}_n500_s40_{suffix}") for i in range(1, 5)], axis=0)
            h1_geo[:, ci, ri] = text - geo
            h1_label[:, ci, ri] = text - lab

    def delta(penalty, step, ci, ri):
        suf = f"c{COHORT_SEEDS[ci]}_r{REPEATS[ri]}"
        return (aps(f"text_n500_p{penalty}_s{step}_{suf}")
                - aps(f"random_n500_p{penalty}_s{step}_{suf}"))

    h2, h3, h3_interaction = (np.zeros(shape) for _ in range(3))
    for ci in range(len(COHORT_SEEDS)):
        for ri in range(len(REPEATS)):
            d8, d160 = delta("0.001", 8, ci, ri), delta("0.001", 160, ci, ri)
            h2[:, ci, ri] = d8 - d160
            low8 = delta("0.0001", 8, ci, ri)
            high8 = delta("0.01", 8, ci, ri)
            low160 = delta("0.0001", 160, ci, ri)
            high160 = delta("0.01", 160, ci, ri)
            h3[:, ci, ri] = low160 - high160
            h3_interaction[:, ci, ri] = (low160 - high160) - (low8 - high8)

    h4 = np.zeros(shape)
    for ci, cohort in enumerate(COHORT_SEEDS):
        for ri, repeat in enumerate(REPEATS):
            suf = f"c{cohort}_r{repeat}"
            replay = aps(f"random_replay_s40_{suf}")
            unique = aps(f"random_unique_s40_{suf}")
            text_replay = aps(f"text_replay_s40_{suf}")
            text_unique = aps(f"text_unique_s40_{suf}")
            d_replay, d_unique = text_replay - replay, text_unique - unique
            h4[:, ci, ri] = d_replay - d_unique

    summaries = {
        "H1a_text_vs_geometry_preserving_coordinate_controls": bootstrap_summary(aggregate_runs(h1_geo)),
        "H1b_text_vs_norm_matched_label_shift_controls": bootstrap_summary(aggregate_runs(h1_label)),
        "H2_decay_8_minus_160_steps_l2_0.001": bootstrap_summary(aggregate_runs(h2)),
        "H3_l2_contrast_0.0001_minus_0.01_at_160": bootstrap_summary(aggregate_runs(h3)),
        "H3_time_by_l2_interaction": bootstrap_summary(aggregate_runs(h3_interaction)),
        "H4_replay_gap_minus_unique_patient_gap": bootstrap_summary(aggregate_runs(h4)),
    }
    for name in summaries:
        summaries[name]["supports_directional_hypothesis_bonferroni"] = bool(
            summaries[name]["interval_bonferroni_99_1667"][0] > 0)

    if val_preds is None:
        return summaries, {}, [], len(cache)

    # Curves retain descriptive estimates over all L2 and checkpoints. This makes
    # duration and regularization trends inspectable without inflating claims.
    trajectories = {}
    for penalty in ("0.0", "0.0001", "0.001", "0.01"):
        for step in CHECKPOINTS:
            block = []
            for ci in range(len(COHORT_SEEDS)):
                for ri in range(len(REPEATS)):
                    block.append(delta(penalty, step, ci, ri)[0])
            trajectories[f"{penalty}_{step}"] = float(np.mean(block))

    if val_preds is None:
        return summaries, trajectories, [], len(cache)

    validation = {}
    for key, logits in val_preds.items():
        if key != "y":
            validation[key] = head_metrics(val_preds["y"], logits)["macro_ap"]
    # First evaluated checkpoint where each model reaches its paired random@160 AP.
    threshold_results = []
    for cohort in COHORT_SEEDS:
        for repeat in REPEATS:
            suffix = f"c{cohort}_r{repeat}"
            threshold = validation[f"random_n500_p0.001_s160_{suffix}"]
            for method in ("random", "text"):
                reached = next((step for step in CHECKPOINTS
                                if validation[f"{method}_n500_p0.001_s{step}_{suffix}"] >= threshold), None)
                threshold_results.append({"cohort_seed": cohort, "repeat": repeat,
                                          "method": method, "threshold": threshold,
                                          "first_checkpoint": reached})
    return summaries, trajectories, threshold_results, len(cache)


def plot_curves(output, rows, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, size in zip(axes, SIZES):
        for penalty in PENALTIES:
            means = []
            for step in CHECKPOINTS:
                vals = [row["macro_ap"] for row in rows
                        if row["size"] == size and row["penalty"] == penalty
                        and row["step"] == step and row["method"] == "text"]
                means.append(float(np.mean(vals)))
            ax.plot(CHECKPOINTS, means, marker="o", label=f"L2={penalty:g}")
        ax.set(title=f"{size} train patients", xlabel="SGD updates", xticks=CHECKPOINTS)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Expert-test macro-AP")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "hypothesis-curves.png", dpi=180)
    plt.close(fig)


def run(args):
    started = time.perf_counter()
    config = json.loads((args.full / "protocol.json").read_text())
    manifest = json.loads((args.full / "manifest.json").read_text())
    args.manifest = args.full / "manifest.json"
    data, short, _ = load_cache(args, config, manifest)
    train_x, train_y, train_patients = data["train"]
    val_x, val_y, val_groups = data["validation"]
    test_x, test_y, test_groups = data["test"]
    train_x, val_x, test_x = map(with_bias, (train_x, val_x, test_x))
    splits = {name: set(patients(rows)) for name, rows in manifest["splits"].items()}
    if (splits["train"] & splits["validation"] or splits["train"] & splits["test"]
            or splits["validation"] & splits["test"]):
        raise ValueError("Patient overlap between train, validation, and test")
    patient_index = {patient: index for index, patient in enumerate(train_patients)}
    weights = bootstrap_weights(test_groups, test_y)

    all_preds, val_preds, metric_rows, exposure_rows = {}, {"y": val_y}, [], []
    for cohort in COHORT_SEEDS:
        sampled = sample_patients(sorted(splits["train"]), cohort, max(SIZES))
        selected = {size: sampled[:size] for size in SIZES}
        for size in SIZES:
            indices = [patient_index[p] for p in selected[size]]
            x, y = train_x[indices], train_y[indices]
            # One identical initialization and minibatch order is shared over L2
            # values and both main methods within each cohort/repeat block.
            for repeat in REPEATS:
                fit = fit_grid(x, y, short, cohort, repeat)
                suffix = f"c{cohort}_r{repeat}"
                for penalty in PENALTIES:
                    for step in CHECKPOINTS:
                        for method in ("random", "text"):
                            head = fit[penalty][step][method]
                            key = f"{method}_n{size}_p{penalty}_s{step}_{suffix}"
                            val_logits, test_logits = val_x @ head, test_x @ head
                            if size == 500:
                                val_preds[key] = val_logits
                            all_preds[key] = test_logits
                            metric_rows.append({"size": size, "cohort_seed": cohort,
                                                "repeat": repeat, "penalty": penalty,
                                                "step": step, "method": method,
                                                **head_metrics(test_y, test_logits),
                                                "batch_order_sha256": fit["batch_order_sha256"]})
                if size == 500:
                    for name, head in fit["controls_40"].items():
                        key = f"{name}_n500_s40_{suffix}"
                        logits = test_x @ head
                        all_preds[key] = logits
                        metric_rows.append({"size": size, "cohort_seed": cohort,
                                            "repeat": repeat, "penalty": .001,
                                            "step": 40, "method": name,
                                            **head_metrics(test_y, logits),
                                            "batch_order_sha256": fit["batch_order_sha256"]})
                    exposure_indices = [patient_index[p] for p in selected[5000]]
                    exposure_meta, exposure = fit_exposure_controls(
                        train_x[exposure_indices], train_y[exposure_indices], short, cohort, repeat)
                    exposure_rows.append({"cohort_seed": cohort, "repeat": repeat, **exposure_meta})
                    for arm, checkpoints in exposure.items():
                        method, stream = arm.split("_")
                        for step, head in checkpoints.items():
                            key = f"{method}_{stream}_s{step}_{suffix}"
                            logits = test_x @ head
                            all_preds[key] = logits
                            metric_rows.append({"size": 500, "cohort_seed": cohort,
                                                "repeat": repeat, "penalty": .001,
                                                "step": step, "method": arm,
                                                **head_metrics(test_y, logits)})

    # H1 contrasts use explicit class names independent of size-specific records.
    summaries, trajectories, threshold_results, bootstrap_cached = compute_hypotheses(
        all_preds, val_preds, test_y, weights, manifest["labels"])
    legacy_anchor = reproduce_legacy_anchor(test_y, test_groups, args.full)
    protocol = {
        "hypotheses": {
            "H1a": "At 500 patients, L2=0.001 and 40 updates, correct text initialization has higher test macro-AP than the mean of four globally signed/permuted-coordinate controls, which preserve prototype Gram matrix and norms.",
            "H1b": "At the same endpoint, correct text initialization has higher test macro-AP than the mean of four nonzero cyclic label-shift controls with target-column norms restored.",
            "H2": "At 500 patients and L2=0.001, the text-minus-random macro-AP gap at 8 updates exceeds the gap at 160 updates.",
            "H3": "At 500 patients and 160 updates, the text-minus-random gap under L2=0.0001 exceeds that under L2=0.01. The time-by-L2 interaction is also estimated.",
            "H4": "After equal 2,560 presentations / 40 updates, the text-minus-random gap under replay of 500 patients is larger than under 2,560 unique patients. Both arms share their first 500 patient presentations exactly."
        },
        "design": {"encoder": config["model"], "revision": config["revision"],
                   "sizes": SIZES, "cohort_seeds": COHORT_SEEDS,
                   "minibatch_order_repeats": REPEATS, "penalties": PENALTIES,
                   "checkpoints": CHECKPOINTS, "learning_rate": RATE,
                   "batch_size": BATCH, "bootstrap_unit": "patient",
                   "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                   "bootstrap_seed": BOOTSTRAP_SEED,
                   "multiplicity": "Six exploratory contrasts; Bonferroni 99.1667% two-sided percentile intervals. H1 is split into geometry and label controls; report both.",
                   "pointwise_and_bonferroni_intervals": True,
                   "training_splits_fixed": True,
                   "test_reuse": "Same 200-patient CheXpert expert test used in prior analyses; conditional exploratory inference."},
        "resolved_h4_batching": "40 batches of 64 = 2560 presentations. The first 500 presentation indices are identical; batches 1-7 are identical, while the last 12 entries of batch 8 are the first arm divergence.",
        "manifest_sha256": digest(manifest),
        "code": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()},
    }
    write_json(args.output / "protocol.json", protocol)
    write_json(args.output / "metrics.json", {
        "protocol_sha256": digest(protocol), "hypotheses": summaries,
        "historical_anchor_reproduction": legacy_anchor,
        "mean_text_test_macro_ap_trajectories": trajectories,
        "validation_threshold_attainment": threshold_results,
        "validation_threshold_attainment_counts": {
            method: {str(step): sum(r["method"] == method and r["first_checkpoint"] == step
                                    for r in threshold_results)
                     for step in CHECKPOINTS + (None,)}
            for method in ("random", "text")},
        "test_patients": int(np.unique(test_groups).size),
        "test_images": len(test_groups), "valid_bootstrap_replicates": len(weights) - 1,
        "bootstrap_ap_cache_entries": bootstrap_cached,
        "exposure_design": exposure_rows,
        "runs": metric_rows,
        "elapsed_seconds": time.perf_counter() - started,
    })
    arrays = {"y": test_y, "patient": test_groups}
    arrays.update(all_preds)
    write_arrays(args.output / "predictions.npz", **arrays)
    plot_curves(args.output, metric_rows, summaries)
    print(json.dumps(summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--image-batch", type=int, default=8)
    parser.add_argument("--full", type=Path, default=Path("runs/full"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.full.resolve():
        parser.error("--output must be separate from runs/full")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        run(args)


if __name__ == "__main__":
    main()
