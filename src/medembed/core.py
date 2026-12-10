"""Reproducible text-initialization experiment for frontal CheXpert images."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np


from ._core.data import (
    cache_layout,
    load_cache,
    one_image_per_patient,
    patients,
    read_csv,
    sample_patients,
    shard_path,
)
from ._core.io import atomic_write, digest, package_versions, write_arrays, write_json
from ._core.metrics import average, bootstrap_difference, scores
from ._core.model import (
    encode_images,
    encode_prompts,
    fit_converged,
    fit_steps,
    initialization,
    load_encoder,
    normalized,
    objective as objective,
    permuted_start,
    with_bias,
)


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
            features = encode_images(
                model, transform, [args.root / row["image"] for row in batch], args.device
            )
            inference_seconds += time.perf_counter() - tick
            write_arrays(shard, x=features)
            encoded += len(batch)
            if encoded % 256 < len(batch):
                print(f"Encoded {encoded} new images", flush=True)
    import resource

    stats = {
        "cache": str(cache),
        "images_encoded": encoded,
        "encoding_seconds": inference_seconds,
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    stats.update(
        device=args.device,
        model=config["model"],
        revision=config["revision"],
        rows=counts,
        packages=package_versions("torch", "torchvision", "open_clip_torch", "transformers"),
    )
    print(json.dumps(stats), flush=True)
    return stats


def benchmark(args, config):
    if getattr(args, "manifest", None):
        manifest = json.loads(args.manifest.read_text())
        paths = [
            args.root / row["image"]
            for row in one_image_per_patient(manifest["splits"]["train"], 320)[:100]
        ]
    else:
        paths = sorted(
            path
            for path in args.root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    if len(paths) < 100:
        raise ValueError("Benchmark requires at least 100 JPEG/PNG images")
    import resource
    import torch

    model, transform, tokenizer = load_encoder(config, args.device)
    short, descriptive = encode_prompts(model, tokenizer, config, args.device)
    start = time.perf_counter()
    features = np.concatenate(
        [
            encode_images(
                model, transform, paths[offset : min(offset + args.image_batch, 100)], args.device
            )
            for offset in range(0, 100, args.image_batch)
        ]
    )
    elapsed = time.perf_counter() - start
    write_arrays(
        args.output,
        x=features,
        short=short,
        descriptive=descriptive,
        images=np.array([path.relative_to(args.root).as_posix() for path in paths[:100]]),
        hashes=np.array([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths[:100]]),
        logits=features @ short.T,
    )
    stats = {
        "seconds_per_image": elapsed / 100,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20
        if args.device == "cuda"
        else None,
    }
    print(json.dumps(stats), flush=True)
    return stats


def compare(args):
    with np.load(args.cpu) as cpu, np.load(args.gpu) as gpu:
        np.testing.assert_array_equal(cpu["images"], gpu["images"])
        np.testing.assert_array_equal(cpu["hashes"], gpu["hashes"])
        np.testing.assert_allclose(cpu["logits"], gpu["logits"], atol=0.002, rtol=0.002)
        print(
            f"Maximum absolute logit difference: {np.max(np.abs(cpu['logits'] - gpu['logits'])):.6g}"
        )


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
        output.append(
            {
                "method": method,
                **metadata,
                "macro_ap": average(class_scores, "ap"),
                "macro_auroc": average(class_scores, "auroc"),
                "classes": dict(zip(labels, class_scores)),
            }
        )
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
                        weights = fit_steps(
                            start, x, y, rate, penalty, config["batch_size"], [5], seed
                        )[5]
                        ap = average(scores(val_y, val_x @ weights), "ap")
                        if ap is None:
                            raise ValueError(
                                "Validation lacks both outcomes for at least one label"
                            )
                        aps.append(ap)
                candidates.append((float(np.mean(aps)), rate, penalty))
        _, rate, penalty = max(candidates, key=lambda candidate: candidate[0])
        for seed, (x, y, starts) in subsets.items():
            explored = {**starts, "text_descriptive": initialization(descriptive, seed)["text"]}
            milestones = {}
            for method, start in explored.items():
                begin = time.perf_counter()
                snapshots = fit_steps(
                    start, x, y, rate, penalty, config["batch_size"], config["epochs"], seed
                )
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
            np.testing.assert_allclose(
                converged["text"], converged["random"], atol=0.02, rtol=0.005
            )

    effects = (
        [
            average(scores(test_y, text), "ap") - average(scores(test_y, random), "ap")
            for text, random in paired
        ]
        if all(row["ap"] is not None for row in scores(test_y, paired[0][0]))
        else []
    )
    report = {
        "mode": args.command,
        "protocol": config,
        "provenance": provenance,
        "packages": package_versions("numpy", "scipy", "scikit-learn", "matplotlib"),
        "primary": {
            "size": config["sizes"][0],
            "epoch": 5,
            "delta_macro_ap": float(np.mean(effects)) if effects else None,
            "effects_by_seed": dict(zip(config["seeds"], effects)),
            **bootstrap_difference(test_y, test_patients, paired, config["bootstrap"]),
        },
        "results": output,
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    write_json(args.output / "metrics.json", report)
    write_arrays(
        args.output / "test_predictions.npz", y=test_y, patient=test_patients, **predictions
    )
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
    lines.append(
        f"| {estimate} | {bounds} | {primary['valid_replicates']}/{primary['requested']} |"
    )
    if interval is None:
        interpretation = "Доступных оценок недостаточно для вывода по доверительному интервалу."
    elif interval[0] > 0:
        interpretation = "Текстовый старт повысил macro-AP в основном сравнении."
    elif interval[1] < 0:
        interpretation = "Текстовый старт снизил macro-AP в основном сравнении."
    else:
        interpretation = (
            "Доверительный интервал включает ноль. Направление эффекта остаётся неопределённым."
        )
    lines.extend(
        [
            "",
            interpretation,
            "",
            "Интервал отражает вариативность экспертной выборки при фиксированных обучающих разбиениях.",
        ]
    )
    lines.extend(
        [
            "",
            "| Признак | AP, текстовый старт | AP, случайный старт | AUROC, текстовый старт | AUROC, случайный старт | Положительные / отрицательные |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    primary_rows = [
        row
        for row in report["results"]
        if row.get("size") == primary["size"] and row.get("epoch") == primary["epoch"]
    ]
    for label in report["protocol"]["prompts"]:
        methods = {
            method: [row["classes"][label] for row in primary_rows if row["method"] == method]
            for method in ("text", "random")
        }
        entries = [
            average(methods[method], metric)
            for metric in ("ap", "auroc")
            for method in ("text", "random")
        ]
        values = " | ".join(f"{value:.4f}" if value is not None else "—" for value in entries)
        counts = methods["text"][0]
        lines.append(f"| {label} | {values} | {counts['positive']} / {counts['negative']} |")
    lines.extend(
        ["", "| Пациенты | Метод | Средняя macro-AP после пяти проходов |", "| ---: | --- | ---: |"]
    )
    titles = {
        "random": "Случайный старт",
        "text": "Текстовый старт",
        "permuted_text": "Переставленные признаки",
        "text_descriptive": "Развёрнутые описания",
    }
    for size in report["protocol"]["sizes"]:
        for method, title in titles.items():
            matching = [
                row
                for row in report["results"]
                if row["method"] == method
                and row.get("size") == size
                and row.get("epoch") == primary["epoch"]
            ]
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
    for method, title in [
        ("random", "Случайный старт"),
        ("text", "Текстовый старт"),
        ("permuted_text", "Переставленные признаки"),
        ("text_descriptive", "Развёрнутые описания"),
    ]:
        epochs = report["protocol"]["epochs"]
        means = []
        for epoch in epochs:
            values = [
                row["macro_ap"]
                for row in report["results"]
                if row["method"] == method and row.get("epoch") == epoch and row["size"] == size
            ]
            means.append(np.mean(values) if values and None not in values else np.nan)
        axis.plot(epochs, means, marker="o", label=title)
    baseline = report["results"][0]["macro_ap"]
    if baseline is not None:
        axis.axhline(baseline, linestyle="--", color="gray", label="Zero-shot")
    axis.set(
        xlabel="Проходы по обучающей выборке",
        ylabel="Macro-AP",
        title=f"Число обучающих пациентов: {size}",
    )
    axis.legend()
    figure.savefig(output / "learning-curve.png", dpi=180)
    plt.close(figure)
    sizes = report["protocol"]["sizes"]
    if len(sizes) > 1:
        figure, axis = plt.subplots(layout="constrained")
        for method, title in [
            ("random", "Случайный старт"),
            ("text", "Текстовый старт"),
            ("permuted_text", "Переставленные признаки"),
        ]:
            means = []
            for size in sizes:
                values = [
                    row["macro_ap"]
                    for row in report["results"]
                    if row["method"] == method
                    and row.get("epoch") == report["primary"]["epoch"]
                    and row.get("size") == size
                ]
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
    np.testing.assert_allclose(
        with_bias(test_x) @ initialization(short, 17)["text"], test_x @ short.T
    )
    run_experiment(args, config, data, short, descriptive, np.unique(data["train"][2]))


def evaluate(args, config, extraction=None):
    manifest = json.loads(args.manifest.read_text())
    data, short, descriptive = load_cache(args, config, manifest)
    provenance = {
        "manifest_sha256": digest(manifest),
        "source": manifest["source"],
        "feature_device": args.device,
        "extraction": extraction,
    }
    run_experiment(
        args, config, data, short, descriptive, patients(manifest["splits"]["train"]), provenance
    )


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
                measured[profile] = {
                    "images": count,
                    "estimated_encoding_seconds": count * measured["seconds_per_image"],
                }
            write_json(benchmark_path, measured)
            print(json.dumps(measured), flush=True)
    stats = extract(args, config)
    evaluation_started = time.perf_counter()
    evaluate(args, config, stats)
    write_json(
        args.output / "timing.json",
        {
            "prepare_seconds": prepare_seconds,
            "extraction": stats,
            "evaluate_and_report_seconds": time.perf_counter() - evaluation_started,
            "total_seconds": time.perf_counter() - started,
        },
    )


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
            item.add_argument(
                "--image-batch", type=int, choices=range(1, 65), default=8, metavar="1–64"
            )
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
        {
            "prepare": prepare,
            "extract": extract,
            "benchmark": benchmark,
            "evaluate": evaluate,
            "run": run,
            "demo": demo,
        }[args.command](args, config)


if __name__ == "__main__":
    # Small matrix operations run faster with a bounded BLAS thread pool.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        main()
