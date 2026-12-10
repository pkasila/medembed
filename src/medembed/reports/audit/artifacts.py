"""Document, figure, and artifact integrity checks for the coursework report."""

import json
import re

from .common import (
    ROOT,
    PAPER,
    check_table_row,
    load_json,
    number,
    table_rows,
)

HISTORICAL_FINETUNE_SOURCE_SHA256 = (
    "1719d1428afe4aee64967eb46e4c4e417cb1b8d954383809293d7c17445d911a"
)
HISTORICAL_EXTERNAL_SOURCE_SHA256 = {
    "external_chestxdet.py": "8d7be18be845d27d75116381e4b4092e729b4216bafa997aa611e221abbc22ed",
    "peer_methods.py": "0dfdff2478948a91b4055241f71f014ef92f2bef0a1b6ce1897a630fcefddaef",
    "compare_peers.py": "cecd1460a290018c21a30779e41f623108965731977671f74acab8779df93e29",
    "followup.py": "ef685f59448b53334d2a0597f63fb11ce54da8d15182df477d33816a9bb559ad",
}


def check_document_structure(tex, external_labels=()):
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate cross-reference labels in coursework")
    references = re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex)
    missing = set(references) - set(labels) - set(external_labels)
    if missing:
        raise ValueError(f"Undefined cross-references: {sorted(missing)}")
    for environment, prefix in (("longtable", "tab:"), ("figure", "fig:")):
        blocks = re.findall(
            r"\\begin\{" + environment + r"\}(.*?)\\end\{" + environment + r"\}",
            tex,
            flags=re.DOTALL,
        )
        for block in blocks:
            if len(re.findall(r"\\caption(?:\[[^]]*\])?\{", block)) != 1:
                raise ValueError(f"Every {environment} must have one caption")
            if len(re.findall(r"\\label\{" + prefix + r"[^}]+\}", block)) != 1:
                raise ValueError(f"Every {environment} must have one {prefix} label")
    images = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
    if len(images) != len(set(images)):
        raise ValueError("The same figure is embedded more than once")
    for image in images:
        if not (ROOT / image).is_file():
            raise ValueError(f"Missing embedded coursework figure: {image}")
    for target in re.findall(r"\\href\{([^}]+)\}", tex):
        if not target.startswith(("http://", "https://", "mailto:", "#")):
            relative = target.replace(r"\_", "_").replace(r"\#", "#").split("#", 1)[0]
            if not (ROOT / relative).exists() and not (PAPER.parent / relative).exists():
                raise ValueError(f"Missing linked artifact: {target}")


def check_figure_data(tex):
    """Verify the renderer's actual plotted values against saved result files."""
    import hashlib
    import numpy as np

    manifest = load_json("runs/coursework-figures/manifest.json")
    if (
        hashlib.sha256((ROOT / "src/medembed/reports/render_figures.py").read_bytes()).hexdigest()
        != manifest["renderer_sha256"]
    ):
        raise ValueError("Figure renderer changed; render the figures again")
    for relative, expected in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Figure source changed: {relative}; render the figures again")
    figures = {row["name"]: row for row in manifest["figures"]}
    if len(figures) != len(manifest["figures"]):
        raise ValueError("Duplicate figures in rendering manifest")
    embedded = re.findall(
        r"\\includegraphics\[[^]]*\]\{runs/coursework-figures/([^}]+)\.pdf\}", tex
    )
    if set(embedded) != set(figures):
        raise ValueError("Embedded figures and renderer manifest disagree")
    for row in figures.values():
        if not set(row["sources"]) <= set(manifest["source_sha256"]):
            raise ValueError(f"Figure sources are not hashed: {row['name']}")
        for extension, expected in row["output_sha256"].items():
            path = ROOT / "runs/coursework-figures" / f"{row['name']}.{extension}"
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Rendered figure changed: {path.name}")

    full = load_json("runs/full/metrics.json")
    budget = figures["main-budget"]["data"]
    for method, data in budget["methods"].items():
        means = [
            np.mean(
                [
                    r["macro_ap"]
                    for r in full["results"]
                    if r["method"] == method and r.get("size") == n and r.get("epoch") == 5
                ]
            )
            for n in budget["sizes"]
        ]
        np.testing.assert_allclose(data["mean"], means, atol=1e-12, rtol=0)
    zero = next(r for r in full["results"] if r["method"] == "zero_shot")
    np.testing.assert_allclose(budget["zero_shot"], zero["macro_ap"], atol=1e-12, rtol=0)
    labels = list(full["protocol"]["prompts"])
    for metric, methods in figures["per-finding"]["data"].items():
        for method, actual in methods.items():
            rows = [
                r
                for r in full["results"]
                if r["method"] == method
                and (method == "zero_shot" or (r.get("size") == 500 and r.get("epoch") == 5))
            ]
            expected = [np.mean([r["classes"][label][metric] for r in rows]) for label in labels]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    raw = load_json("runs/strengthened/raw-label-counts.json")
    with np.load(ROOT / "runs/full/test_predictions.npz") as predictions:
        expected_design = {
            "expert_images": len(predictions["y"]),
            "expert_patients": len(np.unique(predictions["patient"])),
            "validation_patients": sum(raw["validation"][labels[0]].values()),
        }
    if figures["study-design"]["data"] != expected_design:
        raise ValueError("Study diagram gives incorrect sample counts")
    for split, data in figures["label-coverage"]["data"].items():
        counts = np.array(
            [
                [
                    raw[split][label][status]
                    for status in ("positive", "negative", "blank", "uncertain")
                ]
                for label in labels
            ]
        )
        np.testing.assert_array_equal(data["counts"], counts)
        np.testing.assert_allclose(
            data["percent"], 100 * counts / counts.sum(axis=1, keepdims=True), atol=1e-12, rtol=0
        )
    for name, source in (
        ("zero-grid", "runs/zero-grid/metrics.json"),
        ("zero-grid-refinement", "runs/zero-grid-refinement/metrics.json"),
    ):
        data = figures[name]["data"]
        saved = load_json(source)["cells"]
        if data["cells"] != saved:
            raise ValueError(f"Grid intervals changed in figure {name}")
        index = {(r["patients"], r["steps"]): r for r in saved}
        expected = [[index[b, t]["delta_macro_ap"] for t in data["steps"]] for b in data["budgets"]]
        np.testing.assert_allclose(data["values"], expected, atol=1e-12, rtol=0)
    saved = load_json("runs/strengthened/sensitivity.json")
    if sorted(
        figures["label-policy"]["data"], key=lambda r: (r["policy"], r["budget"], r["step"])
    ) != sorted(saved, key=lambda r: (r["policy"], r["budget"], r["step"])):
        raise ValueError("Label-policy figure differs from saved sensitivity analysis")
    for figure, source, key in (
        ("peer-budget", "runs/peer-comparison/uncertainty.json", "cells"),
        ("factor-effects", "runs/selection-factorial/uncertainty.json", "contrasts"),
    ):
        saved = load_json(source)[key]
        if any(row not in saved for row in figures[figure]["data"]):
            raise ValueError(f"Effect intervals changed in figure {figure}")
    external = load_json("runs/chestxdet-corrected/metrics.json")
    for row in figures["external-effects"]["data"]:
        saved = external[row["regime"]]
        np.testing.assert_allclose(row["delta"], saved["delta_macro_ap"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(row["simultaneous_ci_95"], saved["simultaneous_ci_95"])
    robust = load_json("runs/robustness/metrics.json")["results"]["5"]["contrasts"]
    for method, values in figures["cohort-effects"]["data"].items():
        np.testing.assert_array_equal(values, robust[method]["by_cohort"])
    steps = load_json("runs/fixed-steps/metrics.json")
    for row in figures["step-curve"]["data"]["curves"]:
        expected = [
            np.mean(
                [
                    r["macro_ap"]
                    for r in steps["runs"]
                    if r["size"] == row["patients"]
                    and r["method"] == row["method"]
                    and r["step"] == t
                ]
            )
            for t in steps["steps"]
        ]
        np.testing.assert_allclose(row["mean"], expected, atol=1e-12, rtol=0)


def check_additional_tables(text):
    table = table_rows(text, "| Пациенты | Нулевой | Случайный | Текстовый")
    for budget in (50, 100, 250, 500):
        metrics = load_json(f"runs/strengthened/tuned-{budget}.json")
        expected = {
            i: number(metrics["methods"][method]["expert_ap"])
            for i, method in enumerate(("zero", "random", "text"), 1)
        }
        check_table_row(table, str(budget), expected, "individually tuned starts")
    table = table_rows(text, "| Пациенты | Только явные метки |")
    saved = load_json("runs/strengthened/sensitivity.json")
    for budget in (50, 100, 250, 500):
        expected = {
            i: number(
                next(
                    r["delta"]
                    for r in saved
                    if r["budget"] == budget and r["step"] == 40 and r["policy"] == policy
                ),
                signed=True,
            )
            for i, policy in enumerate(("explicit_only", "blank_zero_u_ignore"), 1)
        }
        check_table_row(table, str(budget), expected, "label-policy sensitivity")


def check_external_corrected(text):
    """Check transferred classifiers, provenance, paired draws, and displayed data."""
    import hashlib
    from types import SimpleNamespace
    import numpy as np
    from threadpoolctl import threadpool_limits
    from ...core import digest, load_cache, scores, with_bias

    root = ROOT / "runs/chestxdet-corrected"
    completed = load_json("runs/chestxdet-corrected/completion.json")
    if completed["status"] != "complete":
        raise ValueError("Corrected external evaluation is incomplete")
    for name, expected in completed["output_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"External output changed: {name}")
    protocol = load_json("runs/chestxdet-corrected/protocol.json")
    if protocol["prospective_preregistration"] or protocol["seed_roles"] != {
        "sgd_order": 0,
        "lp_initialization": 1,
    }:
        raise ValueError("Incorrect status or seed roles in the external protocol")
    if protocol["family_size"] != 3 or protocol["bootstrap_replicates"] != 2000:
        raise ValueError("Unexpected external inference family")
    for path, key in (
        (ROOT / "runs/chestxdet/features.npz", "feature_sha256"),
        (root / "annotations.json", "annotation_sha256"),
        (root / "image-manifest.json", "image_manifest_sha256"),
        (root / "heads.npz", "heads_sha256"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError(f"External input changed: {path.name}")
    images = load_json("runs/chestxdet-corrected/image-manifest.json")["images"]
    for name, expected in images.items():
        if (
            hashlib.sha256((ROOT / "runs/chestxdet/images" / name).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"External image changed: {name}")
    for relative, expected in protocol["code_sha256"].items():
        if HISTORICAL_EXTERNAL_SOURCE_SHA256.get(relative) != expected:
            raise ValueError(f"External source code changed: {relative}")
    manifest = load_json("runs/full/manifest.json")
    config = load_json("runs/full/protocol.json")
    cohorts = load_json("runs/robustness/manifest.json")["cohorts"]
    fit_seeds = load_json("runs/robustness/protocol.json")["fit_seeds"]
    if protocol["fit_seeds"] != fit_seeds:
        raise ValueError("External replay used different source seeds")
    data, _, _ = load_cache(
        SimpleNamespace(cache=ROOT / "runs/cache", device="cpu", image_batch=8), config, manifest
    )
    tx, ty, patients = data["test"]
    tx = with_bias(tx)
    with np.load(ROOT / "runs/chestxdet/features.npz") as archive:
        ex = with_bias(archive["x"])
        image_names = archive["image"]
    annotations = load_json("runs/chestxdet-corrected/annotations.json")
    expected_y = np.array(
        [[int(label in row["syms"]) for label in protocol["dataset_labels"]] for row in annotations]
    )
    np.testing.assert_array_equal(image_names, [row["file_name"] for row in annotations])
    with np.load(root / "predictions.npz") as archive:
        y = archive["y"]
        np.testing.assert_array_equal(y, expected_y)
        np.testing.assert_array_equal(archive["image"], image_names)
        if archive["protocol_sha256"].item() != digest(protocol):
            raise ValueError("External predictions are bound to a different protocol")
        predictions = {
            key: archive[key] for key in ("shared_text", "shared_lp", "strict_text", "strict_lp")
        }
    with np.load(root / "heads.npz") as archive:
        heads = {key: archive[key] for key in predictions}
        np.testing.assert_array_equal(archive["labels"], manifest["labels"])
    with threadpool_limits(limits=2):
        for regime, support, prefix in (
            ("shared_validation", 100, "shared"),
            ("total_budget", 80, "strict"),
        ):
            record = protocol["regimes"][regime]
            if record["support_patients"] != support or record["tuning_patients"] != (
                6453 if support == 100 else 20
            ):
                raise ValueError("External train/tuning split is incorrect")
            if record["support_patient_sha256"] != [
                digest([row["patient"] for row in c[:support]]) for c in cohorts
            ]:
                raise ValueError("External replay used different support patients")
            metadata_path = ROOT / f"runs/peer-comparison/{regime}-100.json"
            source_path = ROOT / f"runs/peer-comparison/{regime}-100.npz"
            for file, key in (
                (metadata_path, "source_metadata_sha256"),
                (source_path, "source_predictions_sha256"),
            ):
                if hashlib.sha256(file.read_bytes()).hexdigest() != record[key]:
                    raise ValueError("External source artifacts changed")
            metadata = load_json(str(metadata_path.relative_to(ROOT)))
            if (
                record["lp_checkpoints"] != metadata["lp_selected_step"]
                or record["text_parameters"] != metadata["text_sgd_params"]
            ):
                raise ValueError("External tuning parameters differ from source")
            with np.load(source_path) as source:
                np.testing.assert_array_equal(ty, source["y"])
                np.testing.assert_array_equal(patients, source["patient"])
                for method, suffix in (("text_sgd", "text"), ("lp_text", "lp")):
                    h = heads[f"{prefix}_{suffix}"]
                    if h.shape != (72, 513, 5):
                        raise ValueError("Invalid transferred head dimensions")
                    actual = np.array([tx @ w for w in h])
                    np.testing.assert_allclose(actual, source[method], atol=1e-10, rtol=0)
                    actual_external = np.array([ex @ w[:, [0, 1, 2, 4]] for w in h])
                    np.testing.assert_allclose(
                        actual_external, predictions[f"{prefix}_{suffix}"], atol=1e-10, rtol=0
                    )

    metrics = load_json("runs/chestxdet-corrected/metrics.json")
    ap = {}
    prediction_hash = hashlib.sha256((root / "predictions.npz").read_bytes()).hexdigest()
    for key, pred in predictions.items():
        with np.load(root / f"bootstrap-{key}.npz") as cached:
            if cached["predictions_sha256"].item() != prediction_hash:
                raise ValueError("Stale external bootstrap cache")
            ap[key] = cached["ap"]
        direct = (
            np.array([[r["ap"] for r in scores(y, run)] for run in pred])
            .reshape(24, 3, 4)
            .mean(axis=1)
        )
        np.testing.assert_allclose(ap[key][:, 0], direct, atol=1e-12, rtol=0)
    cw = np.random.default_rng(731).multinomial(24, np.full(24, 1 / 24), size=2000)
    a = (ap["shared_text"] - ap["shared_lp"]).mean(axis=2)
    b = (ap["strict_text"] - ap["strict_lp"]).mean(axis=2)
    effects = (a, b, a - b)
    points = np.array([effect[:, 0].mean() for effect in effects])
    draws = np.array([(effect[:, 1:].T * cw).sum(axis=1) / 24 for effect in effects])
    with np.load(root / "contrasts-bootstrap.npz") as saved:
        np.testing.assert_allclose(saved["points"], points, atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved["draws"], draws, atol=1e-12, rtol=0)
    scale = draws.std(axis=1, ddof=1)
    critical = np.quantile(np.max(np.abs((draws - points[:, None]) / scale[:, None]), axis=0), 0.95)
    for i, regime in enumerate(
        ("shared_validation", "total_budget", "difference_shared_minus_strict")
    ):
        row = metrics[regime]
        np.testing.assert_allclose(row["delta_macro_ap"], points[i], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            row["ci_95"], np.quantile(draws[i], [0.025, 0.975]), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            row["simultaneous_ci_95"],
            [points[i] - critical * scale[i], points[i] + critical * scale[i]],
            atol=1e-12,
            rtol=0,
        )
    table = table_rows(text, "| Режим | Δ на CheXpert, четыре признака |")
    for regime, label in (
        ("shared_validation", "Общая валидация"),
        ("total_budget", "Всего 100 пациентов"),
    ):
        row = metrics[regime]
        low, high = row["simultaneous_ci_95"]
        expected = {
            1: number(row["chexpert_delta"], signed=True),
            2: number(row["delta_macro_ap"], signed=True),
            3: f"[{number(low, signed=True)}; {number(high, signed=True)}]",
        }
        check_table_row(table, label, expected, "corrected external comparison")
    table = table_rows(text, "| Признак | Положительные / отрицательные | Текст, общая валидация |")
    display_labels = ("Ателектаз", "Кардиомегалия", "Консолидация", "Плевральный выпот")
    for j, (source_label, label) in enumerate(zip(protocol["labels"], display_labels, strict=True)):
        a = metrics["shared_validation"]["by_label"][source_label]
        b = metrics["total_budget"]["by_label"][source_label]
        if a["positive"] != int(y[:, j].sum()) or a["negative"] != int((y[:, j] == 0).sum()):
            raise ValueError("External class counts differ from annotations")
        values = [
            ap[key][:, 0, j].mean()
            for key in ("shared_text", "shared_lp", "strict_text", "strict_lp")
        ]
        np.testing.assert_allclose(
            values,
            [a["text_ap"], a["lp_text_ap"], b["text_ap"], b["lp_text_ap"]],
            atol=1e-12,
            rtol=0,
        )
        expected = {
            1: f"{a['positive']} / {a['negative']}",
            **{k: number(v) for k, v in enumerate(values, 2)},
        }
        check_table_row(table, label, expected, "external per-finding AP")


def check_finetuning(text):
    import numpy as np
    from ...finetuning.finetune_encoder import METHODS, SEEDS, RATES, EPOCHS, sha, digest

    root = ROOT / "runs/encoder-finetuning"
    protocol = load_json("runs/encoder-finetuning/protocol.json")
    manifest = load_json("runs/encoder-finetuning/manifest.json")
    metrics = load_json("runs/encoder-finetuning/metrics.json")
    completion = load_json("runs/encoder-finetuning/completion.json")
    assert digest(manifest) == protocol["manifest_sha256"]
    assert sha(ROOT / "runs/full/manifest.json") == protocol["source_manifest_sha256"]
    assert sha(ROOT / "runs/full/protocol.json") == protocol["source_protocol_sha256"]
    assert completion["candidates"] == 36 and completion["selected_models"] == 12
    assert sha(root / "visual-base.pt") == completion["base_visual_sha256"]
    assert sha(root / "cache-equivalence.json") == completion["cache_equivalence_sha256"]
    assert sha(root / "train-equivalence.json") == completion["train_equivalence_sha256"]
    parity = load_json("runs/encoder-finetuning/cache-equivalence.json")
    assert parity["output_max_error"] < 1e-5 and parity["parameter_gradient_max_error"] < 2e-5
    trained_parity = load_json("runs/encoder-finetuning/train-equivalence.json")
    assert (
        trained_parity["output_max_error"] < 1e-5
        and trained_parity["parameter_gradient_max_error"] < 2e-5
    )
    assert (
        sha(root / "prototypes.npz")
        == completion["prototypes_sha256"]
        == trained_parity["prototypes_sha256"]
    )
    assert completion["implementation_sha256"] == HISTORICAL_FINETUNE_SOURCE_SHA256
    assert completion["implementation_sha256"] == trained_parity["implementation_sha256"]
    reextracted = load_json("runs/encoder-finetuning/external-reextraction-verification.json")
    assert sha(ROOT / "runs/chestxdet/features.npz") == reextracted["legacy_cache_sha256"]
    assert sha(root / "cache/external/features.npy") == reextracted["fresh_features_sha256"]
    with np.load(ROOT / "runs/chestxdet/features.npz") as legacy:
        np.testing.assert_array_equal(
            legacy["image"], [r["image"] for r in manifest["splits"]["external"]]
        )
        np.testing.assert_array_equal(
            legacy["x"], np.load(root / "cache/external/features.npy", mmap_mode="r")
        )
    assert (
        reextracted["maximum_absolute_error"] == 0
        and not reextracted["historical_extraction_manifest_present"]
    )
    cache_completion = load_json("runs/encoder-finetuning/cache-completion.json")
    for split, rows in manifest["splits"].items():
        progress = json.loads((root / "cache" / split / "progress.json").read_text())
        assert progress["done"] and progress["completed"] == len(rows)
        assert progress["identity"] == digest(
            [protocol, rows, cache_completion["visual_state_digest"]]
        )
        for name in ["tokens", "features"]:
            assert sha(root / "cache" / split / f"{name}.npy") == progress[f"{name}_sha256"]
    for name in ["metrics", "predictions", "uncertainty"]:
        suffix = "npz" if name == "predictions" else "json"
        assert sha(root / f"{name}.{suffix}") == completion[f"{name}_sha256"]
    assert metrics["protocol_sha256"] == digest(protocol)
    with np.load(root / "predictions.npz") as data:
        from ...core import scores, average

        np.testing.assert_array_equal(data["external_y"].sum(axis=0), [48, 70, 293, 256])
        for dataset in ["expert", "external"]:
            np.testing.assert_array_equal(
                data[f"{dataset}_y"], [r["y"] for r in manifest["splits"][dataset]]
            )
        np.testing.assert_array_equal(
            data["expert_patient"], [r["patient"] for r in manifest["splits"]["expert"]]
        )
        for method in METHODS:
            choices = []
            for rate in RATES:
                for epoch in EPOCHS:
                    values = []
                    for seed in SEEDS:
                        r = json.loads(
                            (
                                root
                                / "candidates"
                                / f"{method}-lr{rate:g}-seed{seed}"
                                / "complete.json"
                            ).read_text()
                        )
                        assert r["frozen_parameters_unchanged"]
                        assert r["implementation_sha256"] == completion["implementation_sha256"]
                        assert r["encoder_block_changed"] == method.startswith("partial")
                        assert r["updates"] == 80
                        values.append(
                            next(x["macro_ap"] for x in r["history"] if x["epoch"] == epoch)
                        )
                    choices.append((float(np.mean(values)), epoch, rate))
            best = max(x[0] for x in choices)
            choice = min((x for x in choices if best - x[0] <= 1e-12), key=lambda x: (x[1], x[2]))
            assert metrics["selected"][method]["rate"] == choice[2]
            assert metrics["selected"][method]["epoch"] == choice[1]
            for dataset in ["expert", "external"]:
                values = [
                    scores(data[f"{dataset}_y"], z, with_auc=True)
                    for z in data[f"{dataset}_{method}"]
                ]
                for actual, stored in zip(values, metrics["methods"][method][dataset]["per_seed"]):
                    for observed, saved in zip(actual, stored["classes"]):
                        for key in ["ap", "auroc", "positive", "negative"]:
                            np.testing.assert_allclose(
                                observed[key], saved[key], atol=1e-12, rtol=0
                            )
                for key in ["ap", "auroc"]:
                    actual = float(np.mean([average(v, key) for v in values]))
                    np.testing.assert_allclose(
                        actual,
                        metrics["methods"][method][dataset][f"macro_{key}"],
                        atol=1e-12,
                        rtol=0,
                    )
        uncertainty = load_json("runs/encoder-finetuning/uncertainty.json")
        assert uncertainty["family_size"] == 8 and uncertainty["replicates"] == 5000
        with np.load(root / "bootstrap.npz") as bootstrap:
            distribution = bootstrap["contrasts"]
        assert distribution.shape == (5000, 8)
        from sklearn.metrics import average_precision_score

        for offset, dataset, seed in [(0, "expert", 2407), (4, "external", 2408)]:
            y = data[f"{dataset}_y"]
            groups = data["expert_patient"] if dataset == "expert" else np.arange(len(y))
            units, inverse = np.unique(groups, return_inverse=True)
            rng = np.random.default_rng(seed)
            for b in range(3):
                while True:
                    weights = rng.multinomial(len(units), np.full(len(units), 1 / len(units)))[
                        inverse
                    ]
                    if all(
                        (weights * (y[:, j] == 1)).sum() > 0
                        and (weights * (y[:, j] == 0)).sum() > 0
                        for j in range(y.shape[1])
                    ):
                        break
                values = []
                for method in METHODS:
                    aps = []
                    for logits in data[f"{dataset}_{method}"]:
                        for j in range(y.shape[1]):
                            known = y[:, j] >= 0
                            aps.append(
                                average_precision_score(
                                    y[known, j], logits[known, j], sample_weight=weights[known]
                                )
                            )
                    values.append(float(np.mean(aps)))
                fr, ft, pr, pt = values
                expected = [pt - ft, pr - fr, pt - pr, (pt - ft) - (pr - fr)]
                np.testing.assert_allclose(
                    distribution[b, offset : offset + 4], expected, atol=1e-12, rtol=0
                )
        point = np.array([x["estimate"] for x in uncertainty["contrasts"]])
        deviation = distribution.std(axis=0, ddof=1)
        standardized = np.divide(
            abs(distribution - point),
            deviation,
            out=np.zeros_like(distribution),
            where=deviation > 0,
        )
        critical = np.quantile(standardized.max(axis=1), 0.95)
        np.testing.assert_allclose(critical, uncertainty["critical_value"], atol=1e-12, rtol=0)
        for i, row in enumerate(uncertainty["contrasts"]):
            values = {m: metrics["methods"][m][row["dataset"]]["macro_ap"] for m in METHODS}
            expected = {
                "partial_text_minus_frozen_text": values["partial_text"] - values["frozen_text"],
                "partial_random_minus_frozen_random": values["partial_random"]
                - values["frozen_random"],
                "partial_text_minus_partial_random": values["partial_text"]
                - values["partial_random"],
                "interaction": values["partial_text"]
                - values["frozen_text"]
                - values["partial_random"]
                + values["frozen_random"],
            }[row["contrast"]]
            np.testing.assert_allclose(row["estimate"], expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                row["simultaneous_ci_95"],
                [point[i] - critical * deviation[i], point[i] + critical * deviation[i]],
                atol=1e-12,
                rtol=0,
            )
    import torch

    base = torch.load(root / "visual-base.pt", weights_only=True)
    base_block = {
        k.removeprefix("trunk.blocks.11."): v
        for k, v in base.items()
        if k.startswith("trunk.blocks.11.")
    }
    for method in METHODS:
        choice = metrics["selected"][method]
        for seed in SEEDS:
            path = (
                root
                / "candidates"
                / f"{method}-lr{choice['rate']:g}-seed{seed}"
                / f"epoch-{choice['epoch']}.pt"
            )
            state = torch.load(path, weights_only=True)
            assert state["protocol_sha256"] == digest(protocol)
            assert (state["method"], state["seed"], state["rate"], state["epoch"]) == (
                method,
                seed,
                choice["rate"],
                choice["epoch"],
            )
            assert set(state["block"]) == set(base_block)
            changed = any(not torch.equal(v, base_block[k]) for k, v in state["block"].items())
            assert changed == method.startswith("partial")
    table = table_rows(text, "| Вариант адаптации | CheXpert AP | CheXpert AUROC")
    display = {
        "frozen_random": "Фиксированный, случайный",
        "frozen_text": "Фиксированный, текстовый",
        "partial_random": "Частичная настройка, случайный",
        "partial_text": "Частичная настройка, текстовый",
    }
    for method, label in display.items():
        r = metrics["methods"][method]
        check_table_row(
            table,
            label,
            {
                1: number(r["expert"]["macro_ap"]),
                2: number(r["expert"]["macro_auroc"]),
                3: number(r["external"]["macro_ap"]),
                4: number(r["external"]["macro_auroc"]),
            },
            "partial fine-tuning",
        )
    from ..write_finetuning_report import CONTRASTS, LABELS

    contrast_table = table_rows(text, "| Набор и контраст | Δ macro-AP")
    for row in uncertainty["contrasts"]:
        dataset = "CheXpert" if row["dataset"] == "expert" else "ChestX-Det"
        label = dataset + ": " + CONTRASTS[row["contrast"]].lower()
        interval = lambda ci: f"[{number(ci[0], signed=True)}; {number(ci[1], signed=True)}]"
        check_table_row(
            contrast_table,
            label,
            {
                1: number(row["estimate"], signed=True),
                2: interval(row["ordinary_ci_95"]),
                3: interval(row["simultaneous_ci_95"]),
            },
            "fine-tuning contrast",
        )
    for key, name in [("ap", "AP"), ("auroc", "AUROC")]:
        detail_table = table_rows(text, f"| Набор и признак ({name}) |")
        for dataset in ["expert", "external"]:
            labels = LABELS if dataset == "expert" else [LABELS[i] for i in [0, 1, 2, 4]]
            for j, label in enumerate(labels):
                row_label = (
                    ("CheXpert" if dataset == "expert" else "ChestX-Det") + ": " + label.lower()
                )
                first_column = 2 if key == "ap" else 1
                values = {
                    i + first_column: number(
                        np.mean(
                            [
                                r["classes"][j][key]
                                for r in metrics["methods"][m][dataset]["per_seed"]
                            ]
                        )
                    )
                    for i, m in enumerate(METHODS)
                }
                if key == "ap":
                    counts = metrics["methods"]["frozen_random"][dataset]["per_seed"][0]["classes"][
                        j
                    ]
                    values[1] = f"{counts['positive']} / {counts['negative']}"
                check_table_row(detail_table, row_label, values, "fine-tuning per-finding " + name)
    figures = load_json("runs/coursework-figures/manifest.json")["figures"]
    effects = next(x for x in figures if x["name"] == "finetuning-effects")
    assert effects["data"] == uncertainty["contrasts"]
    curves = next(x for x in figures if x["name"] == "finetuning-curves")
    for method, value in curves["data"].items():
        assert value["choice"] == metrics["selected"][method]
        for i, seed in enumerate(SEEDS):
            record = json.loads(
                (
                    root
                    / "candidates"
                    / f"{method}-lr{value['choice']['rate']:g}-seed{seed}"
                    / "complete.json"
                ).read_text()
            )
            assert value["seeds"][i] == record["history"]
