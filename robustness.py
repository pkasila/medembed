"""CheXpert training-cohort robustness with a fixed expert evaluation set."""

import json
import time
from types import SimpleNamespace

import numpy as np

from medembed import (cache_layout, digest, encode_images, fit_steps, initialization,
                      load_encoder, one_image_per_patient, patients, sample_patients,
                      shard_path, with_bias, write_arrays, write_json)

COHORTS, SIZE = 24, 500
DRAW_SEED, FIT_SEED, BOOTSTRAP_SEED = 20261119, 20261120, 20261121
REPEATS, REPLICATES = 3, 10_000
EPOCHS = (1, 5, 20)
METHODS = ("text", "random", "zero")
RATE, PENALTY, BATCH = 0.5, 0.001, 64
IMAGE_BATCH = 8


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock_json(path, value):
    if path.exists() and digest(read_json(path)) != digest(value):
        raise ValueError(f"Existing artifact disagrees with the original design: {path}")
    if not path.exists():
        write_json(path, value)


def design(args):
    config = read_json(args.full / "protocol.json")
    manifest = read_json(args.full / "manifest.json")
    expected = read_json(args.full / "metrics.json")
    rows = one_image_per_patient(manifest["splits"]["train"], 320)
    pool = patients(rows)
    previous = {int(patient) for seed in config["seeds"]
                for patient in sample_patients(pool, seed, max(config["sizes"]))}
    held_out = set(patients(manifest["splits"]["validation"])) | set(patients(manifest["splits"]["test"]))
    eligible = sorted(set(pool) - previous - held_out)
    if len(eligible) < COHORTS * SIZE:
        raise ValueError("Insufficient unused CheXpert patients")
    selected = np.random.default_rng(DRAW_SEED).permutation(eligible)[:COHORTS * SIZE].tolist()
    by_id = {row["patient"]: row for row in rows}
    cohorts = [[by_id[pid] for pid in selected[offset:offset + SIZE]]
               for offset in range(0, len(selected), SIZE)]
    seeds = np.random.SeedSequence(FIT_SEED).generate_state(COHORTS * REPEATS * 2)
    if len(set(seeds.tolist())) != seeds.size:
        raise ValueError("Fit seeds must be unique")
    protocol = {
        "source_manifest_sha256": digest(manifest), "encoder": config["model"],
        "revision": config["revision"], "labels": manifest["labels"],
        "dataset": "CheXpert-v1.0-small",
        "evaluation": "official valid.csv, all frontal images as in the original run",
        "eligible_patients": len(eligible), "excluded_original_training_patients": len(previous),
        "cohorts": COHORTS, "patients_per_cohort": SIZE, "repeats": REPEATS,
        "cohort_draw_seed": DRAW_SEED, "single_image_seed": 320,
        "fit_seeds": seeds.reshape(COHORTS, REPEATS, 2).tolist(),
        "fit_seed_columns": ["batch_order", "random_initialization"],
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": REPLICATES,
        "rate": RATE, "l2": PENALTY, "batch_size": BATCH, "epochs": EPOCHS,
        "methods": METHODS, "primary": {"epoch": 5, "reference": "random"},
        "original_delta_macro_ap": expected["primary"]["delta_macro_ap"],
    }
    return config, manifest, cohorts, protocol


def encode_cohorts(args, config, cohorts, source_hash):
    cache = args.cache / "robustness" / digest([source_hash, config, IMAGE_BATCH]) / args.device
    model = None
    output, encoded = [], 0
    for cohort in cohorts:
        blocks = []
        for offset in range(0, len(cohort), IMAGE_BATCH):
            rows = cohort[offset:offset + IMAGE_BATCH]
            shard = shard_path(cache, "train", rows)
            if not shard.is_file():
                if model is None:
                    model, transform, _ = load_encoder(config, args.device)
                features = encode_images(model, transform, [args.root / row["image"] for row in rows], args.device)
                write_arrays(shard, x=features)
                encoded += len(rows)
                if encoded % 256 < len(rows):
                    print(f"Encoded {encoded} new training images", flush=True)
            with np.load(shard) as arrays:
                blocks.append(arrays["x"])
        output.append(with_bias(np.concatenate(blocks).astype(np.float64)))
        print(f"Training cohorts ready: {len(output)}/{COHORTS}", flush=True)
    return output


def acquire_evaluation(args, config, manifest):
    # Preserve the original evaluation representation even when training extraction uses CUDA.
    layout = SimpleNamespace(cache=args.cache, device="cpu", image_batch=IMAGE_BATCH)
    batches, cache = cache_layout(layout, manifest, config)
    with np.load(cache / "prototypes.npz") as prototypes:
        short = prototypes["short"]
    features = []
    for batch in batches["test"]:
        with np.load(shard_path(cache, "test", batch)) as saved:
            features.append(saved["x"])
    rows = manifest["splits"]["test"]
    y = np.asarray([row["y"] for row in rows])
    groups = np.asarray([row["patient"] for row in rows])
    with np.load(args.full / "test_predictions.npz") as saved:
        np.testing.assert_array_equal(groups, saved["patient"])
        np.testing.assert_array_equal(y, saved["y"])
        np.testing.assert_allclose(np.concatenate(features).astype(np.float64) @ short.T,
                                   saved["zero_shot"], atol=1e-12, rtol=0)
    return with_bias(np.concatenate(features).astype(np.float64)), y, groups, short


def fit_all(protocol, cohorts, features, evaluation, short):
    scores = np.empty((len(EPOCHS), COHORTS, REPEATS, len(METHODS),
                       len(evaluation), short.shape[0]))
    for index, (rows, x) in enumerate(zip(cohorts, features, strict=True)):
        y = np.asarray([row["y"] for row in rows])
        for repeat, (batch_seed, init_seed) in enumerate(protocol["fit_seeds"][index]):
            starts = initialization(short, init_seed)
            starts["zero"] = np.zeros_like(starts["text"])
            for method_index, method in enumerate(METHODS):
                heads = fit_steps(starts[method], x, y, RATE, PENALTY, BATCH, EPOCHS, batch_seed)
                for epoch_index, epoch in enumerate(EPOCHS):
                    scores[epoch_index, index, repeat, method_index] = evaluation @ heads[epoch]
    return scores


def bootstrap(y, groups):
    _, index = np.unique(groups, return_inverse=True)
    n = len(np.unique(index))
    seed_patient, seed_cohort = np.random.SeedSequence(BOOTSTRAP_SEED).spawn(2)
    patient_rng = np.random.default_rng(seed_patient)
    cohort_rng = np.random.default_rng(seed_cohort)
    probabilities = np.full(n, 1 / n)
    blocks, remaining = [], REPLICATES
    if not ((y == 0).any(axis=0) & (y == 1).any(axis=0)).all():
        raise ValueError("Every evaluation label needs both outcomes")
    while remaining:
        weights = patient_rng.multinomial(n, probabilities, size=remaining)[:, index]
        valid = ((weights @ (y == 0) > 0) & (weights @ (y == 1) > 0)).all(axis=1)
        blocks.append(weights[valid])
        remaining -= int(valid.sum())
    weights = np.vstack([np.ones(len(y), dtype=int), *blocks]).astype(np.int16)
    cohort_weights = cohort_rng.multinomial(COHORTS, np.full(COHORTS, 1 / COHORTS), size=REPLICATES)
    return weights, cohort_weights


def analyze(logits, y, groups):
    from followup import resampled_ap

    if logits.shape != (len(EPOCHS), COHORTS, REPEATS, len(METHODS), *y.shape):
        raise ValueError(f"Unexpected prediction dimensions: {logits.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("Predictions contain nonfinite values")
    weights, cohort_weights = bootstrap(y, groups)
    results = {}
    for epoch, predictions in zip(EPOCHS, logits, strict=True):
        ap = np.empty((COHORTS, len(METHODS), len(weights)))
        for cohort, repeats in enumerate(predictions):
            ap[cohort] = 0.0
            for repeat in repeats:
                for method, scores in enumerate(repeat):
                    ap[cohort, method] += resampled_ap(y, scores, weights).mean(axis=1) / REPEATS
        contrasts = {}
        for index, method in enumerate(METHODS[1:], start=1):
            differences = ap[:, 0, :] - ap[:, index, :]
            point = differences[:, 0]
            patient_only = differences[:, 1:].mean(axis=0)
            joint = (differences[:, 1:].T * cohort_weights).sum(axis=1) / COHORTS
            contrasts[method] = {
                "delta_macro_ap": float(point.mean()), "by_cohort": point.tolist(),
                "positive_cohorts": int((point > 0).sum()),
                "evaluation_ci_95": np.quantile(patient_only, [0.025, 0.975]).tolist(),
                "joint_ci_95": np.quantile(joint, [0.025, 0.975]).tolist(),
            }
        results[str(epoch)] = {
            "macro_ap": dict(zip(METHODS, ap[:, :, 0].mean(axis=0).tolist(), strict=True)),
            "contrasts": contrasts,
        }
        print(f"Bootstrap complete for epoch {epoch}", flush=True)
    return results


def plot(output, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = results["5"]["contrasts"]["random"]
    zero = results["5"]["contrasts"]["zero"]
    order = np.argsort(primary["by_cohort"])
    position = np.arange(1, COHORTS + 1)
    figure, ax = plt.subplots(figsize=(8.2, 4.1), layout="constrained")
    ax.axhline(0, color="#555555", linewidth=0.9)
    ax.plot(position, np.asarray(primary["by_cohort"])[order], "o", color="#23628d",
            label="Текстовый − случайный старт")
    ax.plot(position, np.asarray(zero["by_cohort"])[order], "^", color="#a35120",
            label="Текстовый − нулевой старт")
    ax.set(xlabel="Обучающие группы (по возрастанию основного эффекта)",
           ylabel="Разность macro-AP после пяти эпох", xticks=(1, 6, 12, 18, 24))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    figure.savefig(output / "cohort-effects.png", dpi=200)
    plt.close(figure)


def run(args):
    config, original, cohorts, protocol = design(args)
    output = args.output
    started = time.perf_counter()
    lock_json(output / "protocol.json", protocol)
    selection = {"cohorts": cohorts, "protocol_sha256": digest(protocol)}
    lock_json(output / "manifest.json", selection)
    predictions = output / "predictions.npz"
    if not predictions.is_file():
        evaluation, y, groups, short = acquire_evaluation(args, config, original)
        features = encode_cohorts(args, config, cohorts, protocol["source_manifest_sha256"])
        logits = fit_all(protocol, cohorts, features, evaluation, short)
        write_arrays(predictions, logits=logits, targets=y, patients=groups,
                     protocol_sha256=np.asarray(digest(protocol)))
    with np.load(predictions) as saved:
        if saved["protocol_sha256"].item() != digest(protocol):
            raise ValueError("Predictions do not match the locked protocol")
        y, groups = saved["targets"], saved["patients"]
        expected = original["splits"]["test"]
        np.testing.assert_array_equal(y, [row["y"] for row in expected])
        np.testing.assert_array_equal(groups, [row["patient"] for row in expected])
        results = analyze(saved["logits"], y, groups)
    plot(output, results)
    write_json(output / "metrics.json", {
        "protocol_sha256": digest(protocol), "training_patients": COHORTS * SIZE,
        "evaluation_patients": len(np.unique(groups)), "evaluation_images": len(y),
        "bootstrap_replicates": REPLICATES, "results": results,
        "analysis_seconds_including_any_new_encoding": time.perf_counter() - started,
    })
    print(json.dumps(results["5"], ensure_ascii=False), flush=True)
