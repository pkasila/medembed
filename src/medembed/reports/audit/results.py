"""Numerical and protocol checks for reported coursework claims."""

import re

from .common import ROOT, check_table_cells, check_table_row, load_json, number, require, table_rows


def check_references(tex):
    marker = r"\chapter*{Список использованных источников}"
    if marker not in tex:
        raise ValueError("Missing bibliography section in the LaTeX source")
    bibliography = tex.split(marker, 1)[1].split(r"\appendixheading", 1)[0]
    entries = re.findall(
        r"\\item\\label\{(bib:[^}]+)\}\s+(.*?)(?=\\item\b|\\end\{enumerate\})",
        bibliography,
        flags=re.DOTALL,
    )
    if not entries or len(entries) != len(re.findall(r"\\item\b", bibliography)):
        raise ValueError("Every bibliography entry must have a citation label")
    labels, entries = zip(*entries)
    if len(labels) != len(set(labels)):
        raise ValueError("Bibliography contains duplicate citation labels")
    first_urls = [re.search(r"\\(?:url|href)\{(https?://[^}]+)\}", entry) for entry in entries]
    if any(url is None for url in first_urls):
        raise ValueError("Every bibliography entry must contain a source URL")
    urls = [url.group(1) for url in first_urls]
    if len(set(urls)) != len(urls):
        raise ValueError("Bibliography contains duplicate source URLs")
    if not any("Navigating Data Scarcity" in entry for entry in entries):
        raise ValueError("The bibliography is missing the data-scarcity benchmark")
    if not any("ChestX-Det" in entry for entry in entries):
        raise ValueError("The bibliography is missing the ChestX-Det source")

    first_mentions = tuple(dict.fromkeys(re.findall(r"\\ref\{(bib:[^}]+)\}", tex)))
    citations = set(first_mentions)
    references = set(labels)
    if references != citations:
        raise ValueError(
            f"Reference/citation mismatch: uncited={sorted(references - citations)}, "
            f"missing={sorted(citations - references)}"
        )
    if first_mentions != labels:
        raise ValueError("Bibliography must follow the order of first citation")


def check_input_protocol(text, *, json_loader=load_json):
    """Keep the documented prompts tied to the actual experiment configuration."""
    config = json_loader("runs/full/protocol.json")
    rows = table_rows(text, "| Подстановка q |")
    expected = list(config["prompts"].values())
    if rows != expected:
        raise ValueError("Documented short/descriptive prompts differ from the experiment protocol")
    for template in (
        "Chest X-ray with {q}.",
        "Chest X-ray without {q}.",
        "Chest X-ray showing {d}.",
    ):
        require(template, text, "the exact text-query template")


def check_main_results(text):
    pilot = load_json("runs/pilot/metrics.json")
    pilot_table = table_rows(text, "| Метод при 500 пациентах | Средняя macro-AP")
    pilot_labels = {
        "random": "Случайная инициализация",
        "text": "Текстовая инициализация",
        "permuted_text": "Переставленные текстовые признаки",
        "text_descriptive": "Развёрнутые описания проявлений",
    }
    for method, label in pilot_labels.items():
        rows = [
            row
            for row in pilot["results"]
            if row.get("size") == 500 and row.get("epoch") == 5 and row["method"] == method
        ]
        mean_value = sum(row["macro_ap"] for row in rows) / len(rows)
        check_table_row(pilot_table, label, {1: number(mean_value)}, "pilot table")

    metrics = load_json("runs/full/metrics.json")
    primary = metrics["primary"]
    require(number(primary["delta_macro_ap"], signed=True), text, "primary macro-AP effect")
    for bound in primary["interval_95"]:
        require(number(bound, signed=True), text, "primary confidence interval")

    for seed, effect in primary["effects_by_seed"].items():
        require(number(effect, signed=True), text, f"primary effect for seed {seed}")

    # Compare each budget row against the seed-averaged full-run metrics.
    table = table_rows(text, "| Пациенты | Случайный старт | Текстовый старт")
    values = {}
    for row in metrics["results"]:
        if row.get("epoch") == 5 and row["method"] in {
            "random",
            "text",
            "permuted_text",
            "text_descriptive",
        }:
            key = (row["size"], row["method"])
            values.setdefault(key, []).append(row["macro_ap"])
    method_columns = {"random": 1, "text": 2, "permuted_text": 3, "text_descriptive": 4}
    for size in metrics["protocol"]["sizes"]:
        means = {
            method: sum(values[size, method]) / len(values[size, method])
            for method in method_columns
        }
        delta = means["text"] - means["random"]
        expected = {0: f"{size:,}".replace(",", " ")}
        expected.update(
            {column: number(means[method]) for method, column in method_columns.items()}
        )
        expected[5] = number(delta, signed=True)
        check_table_row(table, expected[0], expected, "full-run table")

    fixed = load_json("runs/fixed-steps/metrics.json")["original"]
    label_table = table_rows(
        text, "| Признак | AP: текстовая инициализация | AP: случайная инициализация"
    )
    display_labels = {
        "Atelectasis": "Ателектаз",
        "Cardiomegaly": "Кардиомегалия",
        "Consolidation": "Консолидация",
        "Edema": "Отёк",
        "Pleural Effusion": "Плевральный выпот",
    }
    # Aggregate each finding directly from its three per-seed rows.
    for finding_index, label in enumerate(metrics["protocol"]["prompts"]):
        ap = {}
        for method in ("text", "random"):
            per_seed = [
                row["classes"][label]["ap"]
                for row in metrics["results"]
                if row.get("size") == 500 and row.get("epoch") == 5 and row["method"] == method
            ]
            ap[method] = sum(per_seed) / len(per_seed)
        delta = fixed["500_5_by_label"][finding_index]
        expected = {
            1: number(ap["text"]),
            2: number(ap["random"]),
            3: number(delta["delta"], signed=True),
            4: f"[{number(delta['interval_95'][0], signed=True)}; "
            f"{number(delta['interval_95'][1], signed=True)}]",
        }
        check_table_row(label_table, display_labels[label], expected, "per-finding table")


def check_step_l2(text):
    contrasts = load_json("runs/step-l2/metrics.json")["contrasts"]
    table = table_rows(text, "| L2 | Δ macro-AP, 8 шагов")
    for penalty in (0.0001, 0.001, 0.01):
        row_key = f"{penalty:g}".replace(".", ",")
        expected = {
            index: number(contrasts[f"500_{penalty}_{step}"]["delta"], digits=4, signed=True)
            for index, step in enumerate((8, 40, 160), start=1)
        }
        check_table_row(table, row_key, expected, "step/L2 table")


def check_fixed_step_table(text):
    metrics = load_json("runs/fixed-steps/metrics.json")
    table = table_rows(text, "| Пациенты | Случайный старт | Краткий текст")
    for size in (500, 2000, 5000):
        means = {
            method: sum(
                row["macro_ap"]
                for row in metrics["runs"]
                if row["size"] == size and row["step"] == 40 and row["method"] == method
            )
            / 3
            for method in ("random", "text", "permuted_text")
        }
        contrast = metrics["contrasts"][f"{size}_40_text_random"]["macro"]
        expected = {
            0: f"{size:,}".replace(",", " "),
            1: number(means["random"]),
            2: number(means["text"]),
            3: number(means["permuted_text"]),
            4: number(means["text"] - means["random"], signed=True),
            5: f"[{number(contrast['interval_95'][0], signed=True)}; "
            f"{number(contrast['interval_95'][1], signed=True)}]",
        }
        check_table_row(table, expected[0], expected, "fixed-step table")


def check_hypotheses(text):
    hypotheses = load_json("runs/hypotheses-revised/metrics.json")["hypotheses"]
    table = table_rows(text, "| Гипотеза и контраст | Δ macro-AP")
    hypothesis_rows = [row for row in table if row[0].startswith(("H1", "H2", "H3", "H4"))]
    if len(hypothesis_rows) != len(hypotheses):
        raise ValueError("Hypothesis table row count does not match experiment artifacts")
    for row, (name, result) in zip(hypothesis_rows, hypotheses.items(), strict=True):
        expected = {
            1: number(result["estimate"], digits=5, signed=True),
            2: f"[{number(result['interval_95'][0], 5, True)}; "
            f"{number(result['interval_95'][1], 5, True)}]",
            3: f"[{number(result['interval_bonferroni_99_1667'][0], 5, True)}; "
            f"{number(result['interval_bonferroni_99_1667'][1], 5, True)}]",
        }
        check_table_cells(row, expected, f"hypothesis table ({name})", row[0])


def check_text_prior(text):
    metrics = load_json("runs/text-prior-revised/metrics.json")
    table = table_rows(text, "| Пациенты | L2-регуляризация | Текстовый центр")
    methods = ("ridge", "text_center", "blend_per_seed", "adaptive_blend", "zero_shot")
    columns = {method: index for index, method in enumerate(methods, start=1)}
    for budget, methods in metrics["budgets"].items():
        expected = {
            column: number(methods[method]["audit_macro_ap"]) for method, column in columns.items()
        }
        check_table_row(
            table, f"{int(budget):,}".replace(",", " "), expected, "text-prior score table"
        )

    uncertainty = load_json("runs/text-prior-revised/uncertainty.json")
    table = table_rows(text, "| Бюджет пациентов | Разность с общей смесью")
    for name, comparison in uncertainty["comparisons"].items():
        if not name.startswith(
            ("adaptive_minus_blend_per_seed_", "adaptive_blend_minus_ridge_500_threshold_")
        ):
            continue
        if name.startswith("adaptive_minus_blend_per_seed_"):
            budget = name.rsplit("_", 1)[1]
            first_column, interval_column = 1, 2
        else:
            budget = name.rsplit("_", 1)[1]
            first_column, interval_column = 3, 4
        expected = {
            first_column: number(comparison["delta_macro_ap"], 5, True),
            interval_column: f"[{number(comparison['interval_95'][0], 5, True)}; "
            f"{number(comparison['interval_95'][1], 5, True)}]",
        }
        check_table_row(
            table, f"{int(budget):,}".replace(",", " "), expected, "text-prior uncertainty table"
        )


def check_robustness(text):
    table = table_rows(text, "| Сравнение после пяти эпох | Δ macro-AP")
    metrics = load_json("runs/robustness/metrics.json")
    protocol = load_json("runs/robustness/protocol.json")
    for method, label in (("random", "Текстовый − случайный"), ("zero", "Текстовый − нулевой")):
        contrast = metrics["results"]["5"]["contrasts"][method]
        cells = {
            1: number(contrast["delta_macro_ap"], 4, True),
            4: f"{contrast['positive_cohorts']} из {protocol['cohorts']}",
        }
        for column, field in ((2, "evaluation_ci_95"), (3, "joint_ci_95")):
            low, high = (number(v, 4, True) for v in contrast[field])
            cells[column] = f"[{low}; {high}]"
        check_table_row(table, label, cells, "training-cohort robustness table")


def check_zero_grid(text):
    table = table_rows(text, "| Пациенты | Шаги SGD | Δ macro-AP")
    metrics = load_json("runs/zero-grid/metrics.json")
    if len(table) != len(metrics["cells"]):
        raise ValueError("Text versus zero table does not cover the saved grid")
    for row, result in zip(table, metrics["cells"], strict=True):
        expected = {
            0: str(result["patients"]),
            1: str(result["steps"]),
            2: number(result["delta_macro_ap"], 4, True),
            5: f"{result['positive_cohorts']} из 24",
        }
        for column, key in ((3, "pointwise_ci_95"), (4, "simultaneous_ci_95")):
            low, high = (number(value, 4, True) for value in result[key])
            expected[column] = f"[{low}; {high}]"
        check_table_cells(row, expected, "text versus zero grid", row[:2])


def check_zero_grid_refinement(text):
    table = table_rows(text, "| Бюджет пациентов | 8 шагов | 40 шагов")
    protocol = load_json("runs/zero-grid-refinement/protocol.json")
    cells = load_json("runs/zero-grid-refinement/metrics.json")["cells"]
    results = {(cell["patients"], cell["steps"]): cell for cell in cells}
    budgets, steps = protocol["budgets"], protocol["steps"]
    if (
        len(table) != len(budgets)
        or len(results) != len(cells)
        or len(cells) != len(budgets) * len(steps)
    ):
        raise ValueError("Refinement table does not cover the saved grid")
    for row, budget in zip(table, budgets, strict=True):
        expected = {0: str(budget)}
        for column, step in enumerate(steps, start=1):
            cell = results[budget, step]
            delta = number(cell["delta_macro_ap"], 4, True)
            low, high = (number(v, 4, True) for v in cell["simultaneous_ci_95"])
            expected[column] = f"{delta} [{low}; {high}]"
        check_table_cells(row, expected, "text versus zero refinement", budget)


def check_zero_grid_new_cohorts(text):
    study = load_json("runs/zero-grid-new-cohorts/metrics.json")
    protocol = load_json("runs/zero-grid-new-cohorts/protocol.json")
    selection = load_json("runs/zero-grid-new-cohorts/manifest.json")
    prior = load_json("runs/robustness/manifest.json")
    previous_ids = {str(row["patient"]) for group in prior["cohorts"] for row in group}
    fresh_ids = {str(row["patient"]) for group in selection["cohorts"] for row in group}
    if (
        len(selection["cohorts"]) != protocol["cohorts"]
        or len(fresh_ids) != protocol["cohorts"] * protocol["patients_per_cohort"]
    ):
        raise ValueError("Fresh confirmation cohorts are not unique and complete")
    if previous_ids & fresh_ids:
        raise ValueError("Fresh confirmation cohorts overlap the earlier robustness cohorts")
    if protocol["steps"] != 320 or protocol["budgets"] != [200, 225, 250]:
        raise ValueError("Unexpected fresh-cohort confirmation design")
    table = table_rows(text, "| Пациенты | Ранее: Δ macro-AP")
    old = load_json("runs/zero-grid-refinement/metrics.json")["cells"]
    old = {cell["patients"]: cell for cell in old if cell["steps"] == 320}
    fresh = {cell["patients"]: cell for cell in study["cells"]}
    if len(table) != 3:
        raise ValueError("Fresh-cohort table must contain three budgets")
    for row, budget in zip(table, (200, 225, 250), strict=True):
        expected = {0: str(budget)}
        for column, result in ((1, old[budget]), (2, fresh[budget])):
            low, high = (number(value, 4, True) for value in result["simultaneous_ci_95"])
            expected[column] = f"{number(result['delta_macro_ap'], 4, True)} [{low}; {high}]"
        expected[3] = f"{fresh[budget]['positive_cohorts']} из 24"
        check_table_cells(row, expected, "new-cohort confirmation table", budget)


def check_strengthened():
    import numpy as np
    from ...core import average, scores

    with np.load(ROOT / "runs/full/test_predictions.npz") as original:
        target = original["y"]
    for budget in (50, 100, 250, 500):
        metrics = load_json(f"runs/strengthened/tuned-{budget}.json")
        for method in ("zero", "random", "text"):
            with np.load(ROOT / f"runs/strengthened/tuned-{budget}-{method}.npz") as saved:
                actual = np.mean(
                    [average(scores(target, logits), "ap") for logits in saved["logits"]]
                )
            np.testing.assert_allclose(
                actual, metrics["methods"][method]["expert_ap"], atol=1e-12, rtol=0
            )


def check_peer_comparison(text):
    import numpy as np
    from ...core import scores, average, digest

    root = ROOT / "runs/peer-comparison"
    if not root.exists() and "## Сравнение с LP+text и SS-Text" not in text:
        return
    completed = load_json("runs/peer-comparison/completion.json")
    if completed != {"studies": 8, "extension_studies": 8, "contrasts": 44}:
        raise ValueError("Peer comparison incomplete")
    protocol = load_json("runs/peer-comparison/protocol.json")
    studies = load_json("runs/peer-comparison/metrics.json")["studies"]
    extensions = load_json("runs/peer-comparison/extensions.json")["studies"]
    means = {}
    with np.load(ROOT / "runs/full/test_predictions.npz") as original:
        y, patients = original["y"], original["patient"]
    for rows, suffix in ((studies, ""), (extensions, "-extensions")):
        for study in rows:
            regime, budget = study["regime"], study["budget"]
            with np.load(root / f"{regime}-{budget}{suffix}.npz") as saved:
                np.testing.assert_array_equal(saved["y"], y)
                np.testing.assert_array_equal(saved["patient"], patients)
                for method, metrics in study["results"].items():
                    predictions = saved[method]
                    if predictions.shape != (72, *y.shape) or not np.isfinite(predictions).all():
                        raise ValueError("Invalid peer predictions")
                    value = float(np.mean([average(scores(y, z), "ap") for z in predictions]))
                    np.testing.assert_allclose(value, metrics["macro_ap"], atol=1e-12, rtol=0)
                    means[regime, budget, method] = value
                if not suffix:
                    if saved["protocol_sha256"].item() != digest(protocol):
                        raise ValueError("Peer predictions disagree with protocol")
                    support, tune = (
                        study["support_patients_per_fit"],
                        study["tune_patients_per_fit"],
                    )
                    expected = budget + 6453 if regime == "shared_validation" else budget
                    if support + tune != expected or study["acquired_patients_per_fit"] != expected:
                        raise ValueError("Peer label-budget accounting mismatch")
                    if regime == "total_budget" and (
                        len(study["lp_selected_step"]) != 24 or len(study["text_sgd_params"]) != 24
                    ):
                        raise ValueError(
                            "Strict selection is not recorded independently per cohort"
                        )
    uncertainty = load_json("runs/peer-comparison/uncertainty.json")["cells"]
    if len(uncertainty) != 44:
        raise ValueError("Missing peer contrasts")
    for cell in uncertainty:
        key = cell["regime"], cell["budget"]
        expected = means[*key, "text_sgd"] - means[*key, cell["reference"]]
        np.testing.assert_allclose(cell["delta"], expected, atol=1e-12, rtol=0)
    # Verify both displayed mean-score tables from independently reconstructed AP.
    for regime, heading in (
        ("shared_validation", "### Сравнение при общей валидации"),
        ("total_budget", "### Сравнение при общем лимите пациентов"),
    ):
        fragment = text[text.index(heading) :]
        table = table_rows(fragment, "| N | Текстовый SGD | LP+text, выбранный шаг")
        for budget in (50, 100, 250, 500):
            methods = ["text_sgd", "lp_text", "lp_text_40"] + [
                m + ("_all_budget" if regime == "total_budget" else "")
                for m in ("ss_text", "ss_text_plus", "ss_text_plus_paper")
            ]
            expected = {
                i: number(means[regime, budget, method]) for i, method in enumerate(methods, 1)
            }
            check_table_row(table, str(budget), expected, "peer mean-score table")


def check_selection_factorial(text):
    import hashlib
    import numpy as np
    from ...core import average, scores, digest, one_image_per_patient
    from ...experiments.selection_factorial import contrast_weights

    root = ROOT / "runs/selection-factorial"
    if not root.exists() and "## Влияние объёма данных и критерия подбора" not in text:
        return
    completed = load_json("runs/selection-factorial/completion.json")
    if completed != {"budgets": 4, "cells": 32, "matched_cells": 16, "contrasts": 64}:
        raise ValueError("Factorial study incomplete")
    protocol = load_json("runs/selection-factorial/protocol.json")
    manifest = load_json("runs/selection-factorial/manifest.json")
    validation_ids = manifest["validation_patients"]
    train_ids = {r["patient"] for c in manifest["cohorts"] for r in c}
    expert_ids = set(manifest["expert_patients"])
    if (
        train_ids & set(validation_ids)
        or train_ids & expert_ids
        or set(validation_ids) & expert_ids
    ):
        raise ValueError("Factorial patients overlap")
    if len(validation_ids) != 6453 or len(set(validation_ids)) != 6453:
        raise ValueError("Incorrect factorial validation population")
    original_manifest = load_json("runs/full/manifest.json")
    validation_rows = one_image_per_patient(original_manifest["splits"]["validation"], 321)
    by_patient = {row["patient"]: row["y"] for row in validation_rows}
    vy = np.array([by_patient[patient] for patient in validation_ids])
    studies = load_json("runs/selection-factorial/metrics.json")["studies"]
    matched_studies = load_json("runs/selection-factorial/matched-labels.json")["studies"]
    effects = load_json("runs/selection-factorial/uncertainty.json")["contrasts"]
    if len(studies) != 4 or len(matched_studies) != 4 or len(effects) != 64:
        raise ValueError("Incomplete factorial tables")
    expected_effects = {}
    with np.load(ROOT / "runs/full/test_predictions.npz") as a:
        target, patients = a["y"], a["patient"]
    for study in studies:
        b = study["budget"]
        with np.load(root / f"budget-{b}.npz") as a:
            np.testing.assert_array_equal(a["y"], target)
            np.testing.assert_array_equal(a["patient"], patients)
            if a["protocol_sha256"].item() != digest(protocol):
                raise ValueError("Factorial protocol mismatch")
            logits = a["logits"]
            selection = a["selection"]
        if logits.shape != (2, 2, 2, 24, 3, 2, 202, 5) or not np.isfinite(logits).all():
            raise ValueError("Invalid factorial predictions")
        grid = np.empty((2, 2, 2, 2))
        for cell in study["cells"]:
            t, v, q = (cell[k] for k in ("train_level", "validation_level", "criterion_level"))
            if cell["train_patients"] != (b * 4 // 5 if t == 0 else b) or cell[
                "validation_patients"
            ] != (b // 5 if v == 0 else 6453):
                raise ValueError("Factorial sizes are not independent")
            if cell["acquired_per_fit"] != cell["train_patients"] + cell["validation_patients"]:
                raise ValueError("Factorial budget ledger mismatch")
            for mi, method in enumerate(("text_sgd", "lp_text")):
                value = np.mean(
                    [
                        average(scores(target, z), "ap")
                        for z in logits[t, v, q, :, :, mi].reshape(72, 202, 5)
                    ]
                )
                np.testing.assert_allclose(
                    value, cell["results"][method]["macro_ap"], atol=1e-12, rtol=0
                )
                grid[t, v, q, mi] = value
        for name, w in contrast_weights().items():
            expected_effects[b, "text_sgd_minus_lp_text", name] = float(
                (w * (grid[..., 0] - grid[..., 1])).sum()
            )
            if "_x_" not in name:
                for mi, method in enumerate(("text_sgd", "lp_text")):
                    expected_effects[b, method, name] = float((w * grid[..., mi]).sum())
        for ti, n in enumerate((b * 4 // 5, b)):
            source = root / f"candidates-{b}-{n}.npz"
            if hashlib.sha256(source.read_bytes()).hexdigest() != study["candidate_sha256"][ti]:
                raise ValueError("Candidate bank changed after selection")
        for record in study["selection_scores"]:
            t = 0 if record["train"] == b * 4 // 5 else 1
            v = 0 if record["validation"] == b // 5 else 1
            mi = 0 if record["method"] == "text_sgd" else 1
            ci = record["cohort"]
            for q, criterion in enumerate(("ap", "bce")):
                best = int(
                    np.argmax(record[criterion])
                    if criterion == "ap"
                    else np.argmin(record[criterion])
                )
                if best != selection[t, v, q, ci, mi]:
                    raise ValueError("Factorial selection ignores its recorded criterion")
        coverage = np.array(study["eligible_labels"])
        for ci, indices in enumerate(manifest["small_validation_indices"]):
            if len(indices) != 100 or len(set(indices)) != 100:
                raise ValueError("Validation prefixes are not unique")
            y = vy[np.array(indices[: b // 5])]
            eligible = (y == 0).any(axis=0) & (y == 1).any(axis=0)
            np.testing.assert_array_equal(coverage[0, ci], eligible)
        matched = next(r for r in matched_studies if r["budget"] == b)
        with np.load(root / f"matched-{b}.npz") as a:
            mlogits = a["logits"]
            np.testing.assert_array_equal(mlogits[:, 0], logits[:, 0, 0])
        mgrid = np.empty((2, 2, 2))
        for cell in matched["cells"]:
            t, v = cell["train_level"], cell["validation_level"]
            for mi, method in enumerate(("text_sgd", "lp_text")):
                value = np.mean(
                    [
                        average(scores(target, z), "ap")
                        for z in mlogits[t, v, :, :, mi].reshape(72, 202, 5)
                    ]
                )
                np.testing.assert_allclose(
                    value, cell["results"][method]["macro_ap"], atol=1e-12, rtol=0
                )
                mgrid[t, v, mi] = value
        difference = (mgrid[:, 1] - mgrid[:, 0]).mean(axis=0)
        for mi, method in enumerate(("text_sgd", "lp_text")):
            expected_effects[b, method, "validation_matched_labels"] = difference[mi]
        expected_effects[b, "text_sgd_minus_lp_text", "validation_matched_labels"] = (
            difference[0] - difference[1]
        )
    for effect in effects:
        key = effect["budget"], effect["endpoint"], effect["contrast"]
        np.testing.assert_allclose(effect["estimate"], expected_effects[key], atol=1e-12, rtol=0)
    main_table = table_rows(text, "| B | Обучение: 100% − 80% | Валидация: большая − малая")
    for b in (50, 100, 250, 500):
        cells = {}
        for col, name in enumerate(("train", "validation", "criterion"), 1):
            row = next(
                r
                for r in effects
                if (r["budget"], r["endpoint"], r["contrast"])
                == (b, "text_sgd_minus_lp_text", name)
            )
            low, high = row["simultaneous_ci_95"]
            cells[col] = (
                f"{number(row['estimate'], signed=True)} [{number(low, signed=True)}; {number(high, signed=True)}]"
            )
        check_table_row(main_table, str(b), cells, "factorial main effects")
