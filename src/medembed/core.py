"""Reproducible text-initialization experiment for frontal CheXpert images."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
import re
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


def atomic_write(path, writer, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda handle: json.dump(value, handle, indent=2, allow_nan=False), "w")


def write_arrays(path, **arrays):
    atomic_write(path, lambda handle: np.savez(handle, **arrays), "wb")


def patients(rows):
    return sorted({row["patient"] for row in rows})


def read_csv(path, root, labels):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["Frontal/Lateral"].strip().lower() != "frontal":
                continue
            location = Path(row["Path"])
            if location.parts[0] in {"CheXpert-v1.0", "CheXpert-v1.0-small"}:
                location = Path(*location.parts[1:])
            match = re.search(r"(?:^|/)patient(\d+)(?:/|$)", location.as_posix())
            if not match:
                raise ValueError(f"No CheXpert patient ID in {location}")
            image = (root / location).resolve()
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Image missing or outside data root: {image}")
            targets = []
            for label in labels:
                value = row[label].strip()
                if value not in {"", "-1", "-1.0", "0", "0.0", "1", "1.0"}:
                    raise ValueError(f"Unexpected label {label}={value!r} for {location}")
                targets.append(int(float(value)) if value else -1)
            rows.append({"image": location.as_posix(), "patient": int(match[1]), "y": targets})
    return rows


def prepare(args, config):
    root = args.root.resolve()
    labels = list(config["prompts"])
    development = read_csv(args.train_csv, root, labels)
    test = read_csv(args.expert_csv, root, labels)
    pool = patients(development)
    if len(pool) < max(config["sizes"]) + 1 or not test:
        raise ValueError("Insufficient development patients or no expert test images")
    if set(pool) & set(patients(test)):
        raise ValueError("Development and expert evaluation share patient IDs")

    generator = np.random.default_rng(2026)
    validation_count = max(1, round(len(pool) * 0.10))
    validation = set(generator.permutation(pool)[:validation_count].tolist())
    train = [row for row in development if row["patient"] not in validation]
    if len(patients(train)) < max(config["sizes"]):
        raise ValueError("Insufficient training patients after validation split")
    splits = {
        "train": train,
        "validation": [row for row in development if row["patient"] in validation],
        "test": test,
    }
    for split in splits.values():
        if len({row["image"] for row in split}) != len(split):
            raise ValueError("Duplicate image paths in input CSV")
    source = {
        name: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in (("train", args.train_csv), ("expert", args.expert_csv))
    }
    write_json(args.manifest, {"labels": labels, "source": source, "splits": splits})


def normalized(features):
    return features / np.linalg.norm(features, axis=-1, keepdims=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_encoder(config, device):
    import open_clip
    import torch
    from huggingface_hub import snapshot_download

    torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this runtime")
    snapshot = snapshot_download(
        config["model"], revision=config["revision"], allow_patterns=[
            "open_clip_config.json", "open_clip_pytorch_model.bin",
            "tokenizer*.json", "special_tokens_map.json", "vocab.txt",
        ],
    )
    model, transform = open_clip.create_model_from_pretrained(
        f"local-dir:{snapshot}", device=device,
    )
    tokenizer = open_clip.get_tokenizer(f"local-dir:{snapshot}")
    return model.eval(), transform, tokenizer


def encode_images(model, transform, paths, device):
    import torch

    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGB")))
    with torch.inference_mode():
        features = model.encode_image(torch.stack(tensors).to(device), normalize=True)
    return features.cpu().numpy()


def encode_prompts(model, tokenizer, config, device):
    import torch

    prompts = []
    for short, positive, negative in config["prompts"].values():
        prompts.extend((f"Chest X-ray with {short}.", f"Chest X-ray without {short}.",
                        f"Chest X-ray showing {positive}.", f"Chest X-ray showing {negative}."))
    with torch.inference_mode():
        prototypes = model.encode_text(tokenizer(prompts).to(device), normalize=True)
    prototypes = prototypes.cpu().numpy().reshape(len(config["prompts"]), 2, 2, -1)
    return prototypes[:, 0, 0] - prototypes[:, 0, 1], prototypes[:, 1, 0] - prototypes[:, 1, 1]


def sample_patients(pool, seed, size):
    return np.random.default_rng(seed).permutation(pool)[:size]


def one_image_per_patient(rows, seed):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["patient"], []).append(row)
    generator = np.random.default_rng(seed)
    return [grouped[patient][generator.integers(len(grouped[patient]))]
            for patient in sorted(grouped)]


def cache_layout(args, manifest, config):
    if manifest["labels"] != list(config["prompts"]):
        raise ValueError("Manifest label order does not match protocol")
    splits = manifest["splits"]
    train = one_image_per_patient(splits["train"], 320)
    pool = patients(train)
    by_patient = {row["patient"]: row for row in train}
    selected = set()
    batches = {"train": [], "validation": [], "test": []}

    def add_batches(split, rows):
        for offset in range(0, len(rows), args.image_batch):
            batches[split].append(rows[offset:offset + args.image_batch])

    for size in config["sizes"]:
        needed = set()
        for seed in config["seeds"]:
            needed.update(sample_patients(pool, seed, size))
        add_batches("train", [by_patient[patient] for patient in sorted(needed - selected)])
        selected.update(needed)
    add_batches("validation", one_image_per_patient(splits["validation"], 321))
    add_batches("test", splits["test"])
    identity = digest([config["model"], config["revision"], list(config["prompts"].items()),
                       manifest, args.image_batch])
    return batches, args.cache / identity / args.device


def shard_path(cache, split, batch):
    return cache / f"{split}-{digest([row['image'] for row in batch])}.npz"


def extract(args, config):
    started = time.perf_counter()
    manifest = json.loads(args.manifest.read_text())
    batches, cache = cache_layout(args, manifest, config)
    counts = {split: sum(map(len, blocks)) for split, blocks in batches.items()}
    print(f"Images by split: {counts}", flush=True)
    state = cache / "prototypes.npz"
    model = None
    if not state.exists():
        model, transform, tokenizer = load_encoder(config, args.device)
        short, descriptive = encode_prompts(model, tokenizer, config, args.device)
        write_arrays(state, short=short, descriptive=descriptive)
    encoded = 0
    inference_seconds = 0.0
    for split, blocks in batches.items():
        for batch in blocks:
            shard = shard_path(cache, split, batch)
            if shard.exists():
                continue
            if model is None:
                model, transform, _ = load_encoder(config, args.device)
            tick = time.perf_counter()
            features = encode_images(model, transform, [args.root / row["image"] for row in batch], args.device)
            inference_seconds += time.perf_counter() - tick
            write_arrays(shard, x=features)
            encoded += len(batch)
            if encoded % 256 < len(batch):
                print(f"Encoded {encoded} new images", flush=True)
    import resource

    stats = {
        "cache": str(cache), "images_encoded": encoded, "encoding_seconds": inference_seconds,
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    stats.update(device=args.device, model=config["model"], revision=config["revision"],
                 rows=counts,
                 packages=package_versions("torch", "torchvision", "open_clip_torch", "transformers"))
    print(json.dumps(stats), flush=True)
    return stats


def benchmark(args, config):
    if getattr(args, "manifest", None):
        manifest = json.loads(args.manifest.read_text())
        paths = [args.root / row["image"] for row in
                 one_image_per_patient(manifest["splits"]["train"], 320)[:100]]
    else:
        paths = sorted(path for path in args.root.rglob("*")
                       if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) < 100:
        raise ValueError("Benchmark requires at least 100 JPEG/PNG images")
    import resource
    import torch

    model, transform, tokenizer = load_encoder(config, args.device)
    short, descriptive = encode_prompts(model, tokenizer, config, args.device)
    start = time.perf_counter()
    features = np.concatenate([
        encode_images(model, transform, paths[offset:min(offset + args.image_batch, 100)], args.device)
        for offset in range(0, 100, args.image_batch)
    ])
    elapsed = time.perf_counter() - start
    write_arrays(args.output, x=features, short=short, descriptive=descriptive,
                 images=np.array([path.relative_to(args.root).as_posix() for path in paths[:100]]),
                 hashes=np.array([hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in paths[:100]]),
                 logits=features @ short.T)
    stats = {
        "seconds_per_image": elapsed / 100,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None,
    }
    print(json.dumps(stats), flush=True)
    return stats


def compare(args):
    with np.load(args.cpu) as cpu, np.load(args.gpu) as gpu:
        np.testing.assert_array_equal(cpu["images"], gpu["images"])
        np.testing.assert_array_equal(cpu["hashes"], gpu["hashes"])
        np.testing.assert_allclose(cpu["logits"], gpu["logits"], atol=0.002, rtol=0.002)
        print(f"Maximum absolute logit difference: {np.max(np.abs(cpu['logits'] - gpu['logits'])):.6g}")


def load_cache(args, config, manifest):
    batches, cache = cache_layout(args, manifest, config)
    with np.load(cache / "prototypes.npz") as prototypes:
        short, descriptive = prototypes["short"], prototypes["descriptive"]
    data = {}
    for split, blocks in batches.items():
        items = [row for batch in blocks for row in batch]
        features = []
        for batch in blocks:
            with np.load(shard_path(cache, split, batch)) as block:
                features.append(block["x"])
        data[split] = (np.concatenate(features).astype(np.float64),
                       np.array([row["y"] for row in items]),
                       np.array([row["patient"] for row in items]))
    return data, short, descriptive


def objective(weights, x, y, penalty):
    logits = x @ weights
    known = y >= 0
    residual = np.where(known, expit(logits) - y, 0)
    count = max(known.sum(), 1)
    loss = np.where(known, np.logaddexp(0, logits) - y * logits, 0).sum() / count
    return loss + 0.5 * penalty * np.square(weights).sum(), x.T @ residual / count + penalty * weights


def fit_steps(start, x, y, rate, penalty, batch_size, epochs, seed):
    generator = np.random.default_rng(seed)
    weights = start.copy()
    snapshots = {}
    for epoch in range(1, max(epochs) + 1):
        order = generator.permutation(len(x))
        for offset in range(0, len(x), batch_size):
            batch = order[offset:offset + batch_size]
            _, gradient = objective(weights, x[batch], y[batch], penalty)
            weights -= rate * gradient
        if epoch in epochs:
            snapshots[epoch] = weights.copy()
    return snapshots


def fit_converged(start, x, y, penalty):
    def evaluate(flat):
        loss, gradient = objective(flat.reshape(start.shape), x, y, penalty)
        return loss, gradient.ravel()

    result = minimize(evaluate, start.ravel(), method="L-BFGS-B", jac=True,
                      options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 2000})
    if not np.isfinite(result.fun) or np.max(np.abs(result.jac)) > 1e-5:
        raise RuntimeError(f"Convergence check failed: {result.message}")
    return result.x.reshape(start.shape)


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


def with_bias(x):
    return np.column_stack((x, np.ones(len(x))))


def initialization(short, seed):
    text = short.T.astype(np.float64)
    random = np.random.default_rng(seed).normal(size=short.shape)
    random = normalized(random) * np.linalg.norm(short, axis=1, keepdims=True)
    return {"random": np.vstack((random.T, np.zeros(text.shape[1]))),
            "text": np.vstack((text, np.zeros(text.shape[1])))}


def permuted_start(short, seed):
    shift = np.random.default_rng(seed + 700).integers(1, len(short))
    permuted = normalized(np.roll(short, shift, axis=0))
    permuted *= np.linalg.norm(short, axis=1, keepdims=True)
    return np.vstack((permuted.T, np.zeros(len(short))))


def bootstrap_difference(y, groups, paired, replicates):
    unique = np.unique(groups)
    indices = [np.flatnonzero(groups == patient) for patient in unique]
    generator = np.random.default_rng(109)
    effects = []
    for _ in range(replicates):
        sample = np.concatenate([indices[i] for i in generator.integers(len(unique), size=len(unique))])
        target = y[sample]
        if not ((target == 0).any(axis=0) & (target == 1).any(axis=0)).all():
            continue
        effects.append(np.mean([
            average(scores(target, text[sample]), "ap") -
            average(scores(target, random[sample]), "ap")
            for text, random in paired
        ]))
    interval = np.quantile(effects, [0.025, 0.975]).tolist() if len(effects) >= 0.95 * replicates else None
    return {"interval_95": interval, "valid_replicates": len(effects), "requested": replicates}


def package_versions(*packages):
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}


def run_experiment(args, config, data, short, descriptive, pool, provenance=None):
    import resource

    started = time.perf_counter()
    train_x, train_y, train_patients = data["train"]
    val_x, val_y, _ = data["validation"]
    test_x, test_y, test_patients = data["test"]
    train_x, val_x, test_x = map(with_bias, (train_x, val_x, test_x))
    labels = list(config["prompts"])
    train_by_patient = {int(patient): index for index, patient in enumerate(train_patients)}
    output = []
    paired = []
    predictions = {}
    heads = {"labels": np.array(labels)}

    def record(method, logits, **metadata):
        class_scores = scores(test_y, logits, with_auc=True)
        output.append({"method": method, **metadata, "macro_ap": average(class_scores, "ap"),
                       "macro_auroc": average(class_scores, "auroc"),
                       "classes": dict(zip(labels, class_scores))})
        key = "_".join(str(value) for value in (method, *metadata.values()))
        predictions[key] = logits
        return key

    record("zero_shot", test_x[:, :-1] @ short.T)
    record("zero_shot_descriptive", test_x[:, :-1] @ descriptive.T)
    for size in config["sizes"]:
        subsets = {}
        for seed in config["seeds"]:
            ids = sample_patients(pool, seed, size)
            if not np.isin(ids, train_patients).all():
                raise ValueError("Training cache does not cover the requested patient sample")
            indices = np.array([train_by_patient[int(patient)] for patient in ids])
            starts = initialization(short, seed)
            starts["permuted_text"] = permuted_start(short, seed)
            subsets[seed] = (train_x[indices], train_y[indices], starts)
        candidates = []
        for rate in config["learning_rates"]:
            for penalty in config["penalties"]:
                aps = []
                for seed, (x, y, starts) in subsets.items():
                    for start in starts.values():
                        weights = fit_steps(start, x, y, rate, penalty, config["batch_size"], [5], seed)[5]
                        ap = average(scores(val_y, val_x @ weights), "ap")
                        if ap is None:
                            raise ValueError("Validation lacks both outcomes for at least one label")
                        aps.append(ap)
                candidates.append((float(np.mean(aps)), rate, penalty))
        _, rate, penalty = max(candidates, key=lambda candidate: candidate[0])
        for seed, (x, y, starts) in subsets.items():
            explored = {**starts, "text_descriptive": initialization(descriptive, seed)["text"]}
            milestones = {}
            for method, start in explored.items():
                begin = time.perf_counter()
                snapshots = fit_steps(start, x, y, rate, penalty, config["batch_size"], config["epochs"], seed)
                elapsed = time.perf_counter() - begin
                for epoch, weights in snapshots.items():
                    logits = test_x @ weights
                    key = record(method, logits, size=size, seed=seed, epoch=epoch)
                    heads[key] = weights
                    output[-1].update(rate=rate, penalty=penalty, fit_seconds_all_epochs=elapsed)
                    if epoch == 5:
                        milestones[method] = logits
            if size == config["sizes"][0]:
                paired.append((milestones["text"], milestones["random"]))
            converged = {}
            for method, start in starts.items():
                weights = fit_converged(start, x, y, penalty)
                converged[method] = test_x @ weights
                key = record(method, converged[method], size=size, seed=seed, epoch="converged")
                heads[key] = weights
                output[-1].update(rate=rate, penalty=penalty)
            np.testing.assert_allclose(converged["text"], converged["random"], atol=0.02, rtol=0.005)

    effects = [
        average(scores(test_y, text), "ap") - average(scores(test_y, random), "ap")
        for text, random in paired
    ] if all(row["ap"] is not None for row in scores(test_y, paired[0][0])) else []
    report = {
        "mode": args.command, "protocol": config, "provenance": provenance,
        "packages": package_versions("numpy", "scipy", "scikit-learn", "matplotlib"),
        "primary": {"size": config["sizes"][0], "epoch": 5,
                    "delta_macro_ap": float(np.mean(effects)) if effects else None,
                    "effects_by_seed": dict(zip(config["seeds"], effects)),
                    **bootstrap_difference(test_y, test_patients, paired, config["bootstrap"])},
        "results": output, "wall_seconds": time.perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    write_json(args.output / "metrics.json", report)
    write_arrays(args.output / "test_predictions.npz", y=test_y, patient=test_patients, **predictions)
    write_arrays(args.output / "heads.npz", **heads)
    render_report(args.output, report)
    print(json.dumps(report["primary"]), flush=True)


def render_report(output, report):
    fields = ["method", "size", "seed", "epoch", "label", "ap", "auroc", "positive", "negative"]

    def write_table(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["results"]:
            metadata = {key: row.get(key) for key in ("method", "size", "seed", "epoch")}
            for label, metrics in row["classes"].items():
                writer.writerow({**metadata, "label": label, **metrics})

    atomic_write(output / "per-finding.csv", write_table, "w")
    plot_results(output, report)
    primary = report["primary"]
    lines = [
        "# Результаты MedEmbed",
        "",
        f"Режим запуска — `{report['mode']}`.",
        f"Основное сравнение — {primary['size']} пациентов, {primary['epoch']} проходов.",
        "",
        "| Разница macro-AP | Парный 95% интервал | Допустимые выборки бутстрепа |",
        "| ---: | --- | ---: |",
    ]
    effect = primary["delta_macro_ap"]
    interval = primary["interval_95"]
    estimate = f"{effect:+.4f}" if effect is not None else "недоступна"
    bounds = f"[{interval[0]:+.4f}, {interval[1]:+.4f}]" if interval else "недоступен"
    lines.append(f"| {estimate} | {bounds} | {primary['valid_replicates']}/{primary['requested']} |")
    if interval is None:
        interpretation = "Доступных оценок недостаточно для вывода по доверительному интервалу."
    elif interval[0] > 0:
        interpretation = "Текстовый старт повысил macro-AP в основном сравнении."
    elif interval[1] < 0:
        interpretation = "Текстовый старт снизил macro-AP в основном сравнении."
    else:
        interpretation = "Доверительный интервал включает ноль. Направление эффекта остаётся неопределённым."
    lines.extend(["", interpretation, "",
                  "Интервал отражает вариативность экспертной выборки при фиксированных обучающих разбиениях."])
    lines.extend(["", "| Признак | AP, текстовый старт | AP, случайный старт | AUROC, текстовый старт | AUROC, случайный старт | Положительные / отрицательные |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    primary_rows = [row for row in report["results"] if row.get("size") == primary["size"]
                    and row.get("epoch") == primary["epoch"]]
    for label in report["protocol"]["prompts"]:
        methods = {method: [row["classes"][label] for row in primary_rows if row["method"] == method]
                   for method in ("text", "random")}
        entries = [average(methods[method], metric) for metric in ("ap", "auroc")
                   for method in ("text", "random")]
        values = " | ".join(f"{value:.4f}" if value is not None else "—" for value in entries)
        counts = methods["text"][0]
        lines.append(f"| {label} | {values} | {counts['positive']} / {counts['negative']} |")
    lines.extend(["", "| Пациенты | Метод | Средняя macro-AP после пяти проходов |",
                  "| ---: | --- | ---: |"])
    titles = {"random": "Случайный старт", "text": "Текстовый старт",
              "permuted_text": "Переставленные признаки", "text_descriptive": "Развёрнутые описания"}
    for size in report["protocol"]["sizes"]:
        for method, title in titles.items():
            matching = [row for row in report["results"] if row["method"] == method
                        and row.get("size") == size and row.get("epoch") == primary["epoch"]]
            if matching:
                macro_ap = average(matching, "macro_ap")
                value = f"{macro_ap:.4f}" if macro_ap is not None else "—"
                lines.append(f"| {size} | {title} | {value} |")
    if primary["effects_by_seed"]:
        lines.extend(["", "| Seed | Разница macro-AP |", "| ---: | ---: |"])
        for seed, value in primary["effects_by_seed"].items():
            lines.append(f"| {seed} | {value:+.4f} |")
    lines.extend(["", "![Кривые обучения](learning-curve.png)"])
    if len(report["protocol"]["sizes"]) > 1:
        lines.extend(["", "![Качество по объёму разметки](label-budget.png)"])
    atomic_write(output / "summary.md", lambda handle: handle.write("\n".join(lines) + "\n"), "w")


def plot_results(output, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(layout="constrained")
    size = report["primary"]["size"]
    for method, title in [("random", "Случайный старт"), ("text", "Текстовый старт"),
                          ("permuted_text", "Переставленные признаки"),
                          ("text_descriptive", "Развёрнутые описания")]:
        epochs = report["protocol"]["epochs"]
        means = []
        for epoch in epochs:
            values = [row["macro_ap"] for row in report["results"]
                      if row["method"] == method and row.get("epoch") == epoch and row["size"] == size]
            means.append(np.mean(values) if values and None not in values else np.nan)
        axis.plot(epochs, means, marker="o", label=title)
    baseline = report["results"][0]["macro_ap"]
    if baseline is not None:
        axis.axhline(baseline, linestyle="--", color="gray", label="Zero-shot")
    axis.set(xlabel="Проходы по обучающей выборке", ylabel="Macro-AP",
             title=f"Число обучающих пациентов: {size}")
    axis.legend()
    figure.savefig(output / "learning-curve.png", dpi=180)
    plt.close(figure)
    sizes = report["protocol"]["sizes"]
    if len(sizes) > 1:
        figure, axis = plt.subplots(layout="constrained")
        for method, title in [("random", "Случайный старт"), ("text", "Текстовый старт"),
                              ("permuted_text", "Переставленные признаки")]:
            means = []
            for size in sizes:
                values = [row["macro_ap"] for row in report["results"] if row["method"] == method
                          and row.get("epoch") == report["primary"]["epoch"] and row.get("size") == size]
                means.append(np.mean(values) if values and None not in values else np.nan)
            axis.plot(sizes, means, marker="o", label=title)
        axis.set(xlabel="Число обучающих пациентов", ylabel="Macro-AP", xticks=sizes)
        if baseline is not None:
            axis.axhline(baseline, linestyle="--", color="gray", label="Zero-shot")
        axis.legend()
        figure.savefig(output / "label-budget.png", dpi=180)
        plt.close(figure)


def demo(args, config):
    config = {**config, "sizes": [30, 60], "bootstrap": 100}
    rng = np.random.default_rng(865)
    short = normalized(rng.normal(size=(len(config["prompts"]), 24)))
    descriptive = normalized(short + 0.1 * rng.normal(size=short.shape))
    data = {}
    for split, count, start in [("train", 90, 0), ("validation", 30, 100), ("test", 40, 200)]:
        repeats = 2 if split == "test" else 1
        x = normalized(rng.normal(size=(repeats * count, short.shape[1])))
        y = ((x @ short.T + rng.normal(0, 0.15, size=(len(x), len(short)))) > 0).astype(int)
        y[rng.random(y.shape) < 0.1] = -1
        data[split] = x, y, np.repeat(np.arange(start, start + count), repeats)
    test_x = data["test"][0]
    np.testing.assert_allclose(with_bias(test_x) @ initialization(short, 17)["text"], test_x @ short.T)
    run_experiment(args, config, data, short, descriptive, np.unique(data["train"][2]))


def evaluate(args, config, extraction=None):
    manifest = json.loads(args.manifest.read_text())
    data, short, descriptive = load_cache(args, config, manifest)
    provenance = {"manifest_sha256": digest(manifest), "source": manifest["source"],
                  "feature_device": args.device, "extraction": extraction}
    run_experiment(args, config, data, short, descriptive,
                   patients(manifest["splits"]["train"]), provenance)


def run(args, config):
    started = time.perf_counter()
    full_config = config
    if args.profile == "pilot":
        config = {**config, "sizes": config["sizes"][:1]}
    args.train_csv = args.root / "train.csv"
    args.expert_csv = args.root / "valid.csv"
    args.manifest = args.output / "manifest.json"
    args.cache = args.cache or args.output.parent / "cache"
    prepare(args, config)
    prepare_seconds = time.perf_counter() - started
    write_json(args.output / "protocol.json", config)
    if args.profile == "pilot":
        benchmark_path = args.output / "benchmark.json"
        if not benchmark_path.exists():
            pilot_args = argparse.Namespace(**vars(args))
            pilot_args.output = args.output / "benchmark.npz"
            measured = benchmark(pilot_args, config)
            manifest = json.loads(args.manifest.read_text())
            for profile, settings in (("pilot", config), ("full", full_config)):
                batches, _ = cache_layout(args, manifest, settings)
                count = sum(len(batch) for blocks in batches.values() for batch in blocks)
                measured[profile] = {"images": count,
                                     "estimated_encoding_seconds": count * measured["seconds_per_image"]}
            write_json(benchmark_path, measured)
            print(json.dumps(measured), flush=True)
    stats = extract(args, config)
    evaluation_started = time.perf_counter()
    evaluate(args, config, stats)
    write_json(args.output / "timing.json", {
        "prepare_seconds": prepare_seconds, "extraction": stats,
        "evaluate_and_report_seconds": time.perf_counter() - evaluation_started,
        "total_seconds": time.perf_counter() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, paths=(), device=False):
        item = sub.add_parser(name)
        for path in paths:
            item.add_argument(f"--{path}", required=True, type=Path)
        if device:
            item.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            item.add_argument("--image-batch", type=int, choices=range(1, 65), default=8, metavar="1–64")
        return item

    command("prepare", ("root", "train-csv", "expert-csv", "manifest"))
    command("extract", ("root", "manifest", "cache"), device=True)
    command("benchmark", ("root", "output"), device=True).add_argument("--manifest", type=Path)
    command("compare", ("cpu", "gpu"))
    command("evaluate", ("manifest", "cache", "output"), device=True)
    command("demo", ("output",))
    runner = command("run", ("root", "output"), device=True)
    runner.add_argument("--profile", choices=("pilot", "full"), default="full")
    runner.add_argument("--cache", type=Path)
    command("report", ("output",))
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text())
    if args.command == "compare":
        compare(args)
    elif args.command == "report":
        render_report(args.output, json.loads((args.output / "metrics.json").read_text()))
    else:
        {"prepare": prepare, "extract": extract, "benchmark": benchmark,
         "evaluate": evaluate, "run": run, "demo": demo}[args.command](args, config)



if __name__ == "__main__":
    # Small matrix operations run faster with a bounded BLAS thread pool.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        main()
