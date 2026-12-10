"""Check key coursework claims against saved experiment artifacts."""

import json
import re
import subprocess
from pathlib import Path

from ..paths import project_root

ROOT = project_root()
PAPER = ROOT / "reports" / "coursework" / "main.tex"
# The fine-tuning artifacts predate this source-layout migration.
HISTORICAL_FINETUNE_SOURCE_SHA256 = "1719d1428afe4aee64967eb46e4c4e417cb1b8d954383809293d7c17445d911a"
HISTORICAL_EXTERNAL_SOURCE_SHA256 = {
    "external_chestxdet.py": "8d7be18be845d27d75116381e4b4092e729b4216bafa997aa611e221abbc22ed",
    "peer_methods.py": "0dfdff2478948a91b4055241f71f014ef92f2bef0a1b6ce1897a630fcefddaef",
    "compare_peers.py": "cecd1460a290018c21a30779e41f623108965731977671f74acab8779df93e29",
    "followup.py": "ef685f59448b53334d2a0597f63fb11ce54da8d15182df477d33816a9bb559ad",
}


def load_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def number(value, digits=4, signed=False):
    rendered = f"{abs(value):.{digits}f}".replace(".", ",")
    if value < 0:
        return f"−{rendered}"
    return f"+{rendered}" if signed else rendered


def require(needle, text, description):
    if needle not in text:
        raise ValueError(f"Coursework does not report {description}: {needle}")


def table_rows(text, header_fragment):
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines)
                  if header_fragment in line and line.lstrip().startswith("|")), None)
    if start is None:
        raise ValueError(f"Could not find Markdown table: {header_fragment}")
    rows = []
    for line in lines[start + 1:]:
        if not line.lstrip().startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip().replace("**", "").replace("`", "")
                 for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r"[-: ]+", cell or " ") for cell in cells):
            continue
        rows.append(cells)
    return rows


def check_table_row(rows, key, expected, description):
    row = next((row for row in rows if row and row[0].startswith(key)), None)
    if row is None:
        raise ValueError(f"Missing row {key!r} in {description}")
    check_table_cells(row, expected, description, key)


def check_table_cells(row, expected, description, key):
    for column, value in expected.items():
        if column >= len(row) or row[column] != value:
            actual = row[column] if column < len(row) else "<missing>"
            raise ValueError(
                f"{description}, row {key!r}, column {column}: "
                f"expected {value!r}, found {actual!r}"
            )


def check_links(text):
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for target in pattern.findall(text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        relative = target.split("#", 1)[0]
        if relative and not (PAPER.parent / relative).exists() and not (ROOT / relative).exists():
            raise ValueError(f"Broken local Markdown link: {target}")


def latex_table_to_markdown(block):
    """Render one Pandoc-style LaTeX longtable for the existing claim checks."""
    caption = re.search(
        r"\\caption(?:\[[^\]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}"
        r"(?:\\label\{[^}]+\})?\\\\",
        block,
        flags=re.DOTALL,
    )
    if caption is None:
        raise ValueError("Could not find a caption in a coursework longtable")
    body = block[caption.end():]
    # Only the first heading belongs to the audit table. LaTeX repeats the
    # subsequent heading on later pages; it is not an experimental observation.
    body = re.sub(r"\\endfirsthead.*?\\endhead", "", body, flags=re.DOTALL)
    body = re.sub(r"\\endhead", "", body)
    body = body.replace(r"\end{longtable}", "")
    body = re.sub(r"\\begin\{minipage\}\[[^]]*\]\{[^}]*\}", "", body)
    body = body.replace(r"\end{minipage}", "")
    body = re.sub(r"\\(?:toprule|midrule|bottomrule|endhead|endlastfoot)", "", body)
    body = re.sub(r"\\noalign\{[^}]*\}", "", body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    body = re.sub(r"\\(?:raggedleft|raggedright|centering|arraybackslash)", "", body)
    body = body.replace("{[}", "[").replace("{]}", "]")
    body = re.sub(r"\\(?:textbf|textit|texttt|emph|mathrm|mathbf)\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\\href\{[^}]*\}\{([^{}]*)\}", r"\1", body)
    body = body.replace(r"\textgreater{}", ">")
    body = body.replace(r"\textless{}", "<")
    body = body.replace("{[}", "[").replace("{]}", "]")
    body = body.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&")
    body = body.replace(r"\{[}", "[").replace(r"\{]}", "]")
    body = body.replace("{[}", "[").replace("{]}", "]")
    body = body.replace("{\\[}", "[").replace("{\\]}", "]")
    body = body.replace(r"\Delta", "Δ").replace(r"\times", "×")
    body = body.replace(r"\allowbreak", "").replace(r"\-", "")
    body = body.replace("$", "")

    rendered = []
    for raw_row in re.split(r"\\\\", body):
        raw_row = re.sub(r"\\(?:hline|cline\{[^}]*\})", "", raw_row)
        cells = [re.sub(r"\s+", " ", cell).strip()
                 for cell in re.split(r"(?<!\\)\s*&\s*", raw_row)]
        cells = [cell for cell in cells if cell]
        if not cells:
            continue
        cells = [re.sub(r"\\([{}])", r"\1", cell) for cell in cells]
        rendered.append(cells)
    if len(rendered) < 2:
        raise ValueError("Could not parse the header and rows of a coursework longtable")
    width = max(map(len, rendered))
    rows = ["| " + " | ".join(row + [""] * (width - len(row))) + " |"
            for row in rendered]
    rows.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(rows)


def latex_audit_view(tex):
    """Convert LaTeX prose and tables to a transient Markdown audit view."""
    tables = []

    def replace_table(match):
        tables.append(latex_table_to_markdown(match.group(0)))
        return f"AUDITTABLEMARKER{len(tables):04d}"

    prose = re.sub(r"\\begin\{longtable\}.*?\\end\{longtable\}",
                   replace_table, tex, flags=re.DOTALL)
    converted = subprocess.run(
        ["pandoc", "--from=latex", "--to=gfm", "--wrap=none"],
        input=prose, text=True, capture_output=True, check=True,
    ).stdout
    text = re.sub(r"^(#{1,5}) ", lambda match: "#" + match.group(1) + " ",
                  converted, flags=re.MULTILINE)
    for index, table in enumerate(tables, 1):
        text = text.replace(f"AUDITTABLEMARKER{index:04d}", table)
    return text


def check_references(tex):
    marker = r"\chapter*{Список использованной литературы}"
    if marker not in tex:
        raise ValueError("Missing bibliography section in the LaTeX source")
    bibliography = tex.split(marker, 1)[1].split(r"\appendixheading", 1)[0]
    entries = re.findall(r"\\item\s+(.*?)(?=\\item\b|\\end\{enumerate\})",
                         bibliography, flags=re.DOTALL)
    if not entries:
        raise ValueError("The bibliography is empty")
    first_urls = [re.search(r"\\url\{([^}]+)\}", entry) for entry in entries]
    if any(url is None for url in first_urls):
        raise ValueError("Every bibliography entry must contain a source URL")
    urls = [url.group(1) for url in first_urls]
    if len(set(urls)) != len(urls):
        raise ValueError("Bibliography contains duplicate source URLs")
    if not any("Navigating Data Scarcity" in entry for entry in entries):
        raise ValueError("The bibliography is missing the data-scarcity benchmark")
    if not any("ChestX-Det" in entry for entry in entries):
        raise ValueError("The bibliography is missing the ChestX-Det source")

    citations = {
        int(value)
        for group in re.findall(r"\{\[}([\d, ]+)\{]}", tex)
        for value in re.findall(r"\d+", group)
    }
    references = set(range(1, len(entries) + 1))
    if not references or references != citations:
        raise ValueError(
            f"Reference/citation mismatch: uncited={sorted(references-citations)}, "
            f"missing={sorted(citations-references)}"
        )


def check_input_protocol(text):
    """Keep the documented prompts tied to the actual experiment configuration."""
    config = load_json("runs/full/protocol.json")
    rows = table_rows(text, "| Подстановка q |")
    expected = list(config["prompts"].values())
    if rows != expected:
        raise ValueError("Documented short/descriptive prompts differ from the experiment protocol")
    for template in ("Chest X-ray with {q}.", "Chest X-ray without {q}.",
                     "Chest X-ray showing {d}."):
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
        rows = [row for row in pilot["results"] if row.get("size") == 500
                and row.get("epoch") == 5 and row["method"] == method]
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
            "random", "text", "permuted_text", "text_descriptive"
        }:
            key = (row["size"], row["method"])
            values.setdefault(key, []).append(row["macro_ap"])
    method_columns = {"random": 1, "text": 2, "permuted_text": 3,
                      "text_descriptive": 4}
    for size in metrics["protocol"]["sizes"]:
        means = {method: sum(values[size, method]) / len(values[size, method])
                 for method in method_columns}
        delta = means["text"] - means["random"]
        expected = {0: f"{size:,}".replace(",", " ")}
        expected.update({column: number(means[method])
                         for method, column in method_columns.items()})
        expected[5] = number(delta, signed=True)
        check_table_row(table, expected[0], expected, "full-run table")

    fixed = load_json("runs/fixed-steps/metrics.json")["original"]
    label_table = table_rows(text, "| Признак | AP: текст | AP: случайный старт")
    # Aggregate each finding directly from its three per-seed rows.
    for finding_index, label in enumerate(metrics["protocol"]["prompts"]):
        ap = {}
        for method in ("text", "random"):
            per_seed = [row["classes"][label]["ap"] for row in metrics["results"]
                        if row.get("size") == 500 and row.get("epoch") == 5
                        and row["method"] == method]
            ap[method] = sum(per_seed) / len(per_seed)
        delta = fixed["500_5_by_label"][finding_index]
        expected = {
            1: number(ap["text"]), 2: number(ap["random"]),
            3: number(delta["delta"], signed=True),
            4: f"[{number(delta['interval_95'][0], signed=True)}; "
               f"{number(delta['interval_95'][1], signed=True)}]",
        }
        check_table_row(label_table, label, expected, "per-finding table")


def check_step_l2(text):
    contrasts = load_json("runs/step-l2/metrics.json")["contrasts"]
    table = table_rows(text, "| L2 | Δ macro-AP, 8 шагов")
    for penalty in (0.0001, 0.001, 0.01):
        row_key = f"{penalty:g}".replace(".", ",")
        expected = {index: number(contrasts[f"500_{penalty}_{step}"]["delta"],
                                  digits=4, signed=True)
                    for index, step in enumerate((8, 40, 160), start=1)}
        check_table_row(table, row_key, expected, "step/L2 table")


def check_fixed_step_table(text):
    metrics = load_json("runs/fixed-steps/metrics.json")
    table = table_rows(text, "| Пациенты | Случайный старт | Краткий текст")
    for size in (500, 2000, 5000):
        means = {
            method: sum(row["macro_ap"] for row in metrics["runs"]
                        if row["size"] == size and row["step"] == 40
                        and row["method"] == method) / 3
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
    table = table_rows(text, "| Пациенты | L2-голова | Текстовый центр")
    methods = ("ridge", "text_center", "blend_per_seed", "adaptive_blend", "zero_shot")
    columns = {method: index for index, method in enumerate(methods, start=1)}
    for budget, methods in metrics["budgets"].items():
        expected = {column: number(methods[method]["audit_macro_ap"])
                    for method, column in columns.items()}
        check_table_row(table, f"{int(budget):,}".replace(",", " "), expected,
                        "text-prior score table")

    uncertainty = load_json("runs/text-prior-revised/uncertainty.json")
    table = table_rows(text, "| Бюджет пациентов | Адаптивная смесь минус общая смесь")
    for name, comparison in uncertainty["comparisons"].items():
        if not name.startswith(("adaptive_minus_blend_per_seed_",
                                "adaptive_blend_minus_ridge_500_threshold_")):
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
        check_table_row(table, f"{int(budget):,}".replace(",", " "), expected,
                        "text-prior uncertainty table")



def check_robustness(text):
    table = table_rows(text, "| Сравнение после пяти эпох | Δ macro-AP")
    metrics = load_json("runs/robustness/metrics.json")
    protocol = load_json("runs/robustness/protocol.json")
    for method, label in (("random", "Текстовый − случайный"),
                          ("zero", "Текстовый − нулевой")):
        contrast = metrics["results"]["5"]["contrasts"][method]
        cells = {1: number(contrast["delta_macro_ap"], 4, True),
                 4: f"{contrast['positive_cohorts']} из {protocol['cohorts']}"}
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
        expected = {0: str(result["patients"]), 1: str(result["steps"]),
                    2: number(result["delta_macro_ap"], 4, True),
                    5: f"{result['positive_cohorts']} из 24"}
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
    if len(table) != len(budgets) or len(results) != len(cells) or len(cells) != len(budgets) * len(steps):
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
    if len(selection["cohorts"]) != protocol["cohorts"] or len(fresh_ids) != protocol["cohorts"] * protocol["patients_per_cohort"]:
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
    from ..core import average, scores
    with np.load(ROOT / "runs/full/test_predictions.npz") as original:
        target = original["y"]
    for budget in (50, 100, 250, 500):
        metrics = load_json(f"runs/strengthened/tuned-{budget}.json")
        for method in ("zero", "random", "text"):
            with np.load(ROOT / f"runs/strengthened/tuned-{budget}-{method}.npz") as saved:
                actual = np.mean([average(scores(target, logits), "ap") for logits in saved["logits"]])
            np.testing.assert_allclose(actual, metrics["methods"][method]["expert_ap"], atol=1e-12, rtol=0)


def check_peer_comparison(text):
    import numpy as np
    from ..core import scores, average, digest
    root = ROOT / "runs/peer-comparison"
    if not root.exists() and "## Прямое сравнение с LP+text и SS-Text" not in text:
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
                    support, tune = study["support_patients_per_fit"], study["tune_patients_per_fit"]
                    expected = budget + 6453 if regime == "shared_validation" else budget
                    if support + tune != expected or study["acquired_patients_per_fit"] != expected:
                        raise ValueError("Peer label-budget accounting mismatch")
                    if regime == "total_budget" and (len(study["lp_selected_step"]) != 24 or len(study["text_sgd_params"]) != 24):
                        raise ValueError("Strict selection is not recorded independently per cohort")
    uncertainty = load_json("runs/peer-comparison/uncertainty.json")["cells"]
    if len(uncertainty) != 44:
        raise ValueError("Missing peer contrasts")
    for cell in uncertainty:
        key = cell["regime"], cell["budget"]
        expected = means[*key, "text_sgd"] - means[*key, cell["reference"]]
        np.testing.assert_allclose(cell["delta"], expected, atol=1e-12, rtol=0)
    # Verify both displayed mean-score tables from independently reconstructed AP.
    for regime, heading in (("shared_validation", "### Общая настройочная выборка"),
                            ("total_budget", "### Ограничение на полное число пациентов N")):
        fragment = text[text.index(heading):]
        table = table_rows(fragment, "| N | Текстовый SGD | LP+text, выбранный шаг")
        for budget in (50, 100, 250, 500):
            methods = ["text_sgd", "lp_text", "lp_text_40"] + [m + ("_all_budget" if regime == "total_budget" else "") for m in ("ss_text", "ss_text_plus", "ss_text_plus_paper")]
            expected = {i: number(means[regime, budget, method]) for i, method in enumerate(methods, 1)}
            check_table_row(table, str(budget), expected, "peer mean-score table")


def check_selection_factorial(text):
    import hashlib
    import numpy as np
    from ..core import average, scores, digest, one_image_per_patient
    from ..experiments.selection_factorial import contrast_weights
    root = ROOT / "runs/selection-factorial"
    if not root.exists() and "## Контролируемая проверка обучения, валидации и критерия" not in text:
        return
    completed = load_json("runs/selection-factorial/completion.json")
    if completed != {"budgets": 4, "cells": 32, "matched_cells": 16, "contrasts": 64}:
        raise ValueError("Factorial study incomplete")
    protocol = load_json("runs/selection-factorial/protocol.json")
    manifest = load_json("runs/selection-factorial/manifest.json")
    validation_ids = manifest["validation_patients"]
    train_ids = {r["patient"] for c in manifest["cohorts"] for r in c}
    expert_ids = set(manifest["expert_patients"])
    if train_ids & set(validation_ids) or train_ids & expert_ids or set(validation_ids) & expert_ids:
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
            logits = a["logits"]; selection = a["selection"]
        if logits.shape != (2,2,2,24,3,2,202,5) or not np.isfinite(logits).all():
            raise ValueError("Invalid factorial predictions")
        grid = np.empty((2,2,2,2))
        for cell in study["cells"]:
            t,v,q = (cell[k] for k in ("train_level","validation_level","criterion_level"))
            if cell["train_patients"] != (b*4//5 if t == 0 else b) or cell["validation_patients"] != (b//5 if v == 0 else 6453):
                raise ValueError("Factorial sizes are not independent")
            if cell["acquired_per_fit"] != cell["train_patients"] + cell["validation_patients"]:
                raise ValueError("Factorial budget ledger mismatch")
            for mi,method in enumerate(("text_sgd","lp_text")):
                value = np.mean([average(scores(target,z),"ap") for z in logits[t,v,q,:,:,mi].reshape(72,202,5)])
                np.testing.assert_allclose(value,cell["results"][method]["macro_ap"],atol=1e-12,rtol=0)
                grid[t,v,q,mi] = value
        for name,w in contrast_weights().items():
            expected_effects[b,"text_sgd_minus_lp_text",name] = float((w*(grid[...,0]-grid[...,1])).sum())
            if "_x_" not in name:
                for mi,method in enumerate(("text_sgd","lp_text")):
                    expected_effects[b,method,name] = float((w*grid[...,mi]).sum())
        for ti,n in enumerate((b*4//5,b)):
            source = root / f"candidates-{b}-{n}.npz"
            if hashlib.sha256(source.read_bytes()).hexdigest() != study["candidate_sha256"][ti]:
                raise ValueError("Candidate bank changed after selection")
        for record in study["selection_scores"]:
            t = (0 if record["train"] == b*4//5 else 1)
            v = (0 if record["validation"] == b//5 else 1)
            mi = (0 if record["method"] == "text_sgd" else 1)
            ci = record["cohort"]
            for q,criterion in enumerate(("ap","bce")):
                best = int(np.argmax(record[criterion]) if criterion == "ap" else np.argmin(record[criterion]))
                if best != selection[t,v,q,ci,mi]:
                    raise ValueError("Factorial selection ignores its recorded criterion")
        coverage = np.array(study["eligible_labels"])
        for ci,indices in enumerate(manifest["small_validation_indices"]):
            if len(indices) != 100 or len(set(indices)) != 100:
                raise ValueError("Validation prefixes are not unique")
            y = vy[np.array(indices[:b//5])]
            eligible = (y == 0).any(axis=0) & (y == 1).any(axis=0)
            np.testing.assert_array_equal(coverage[0,ci],eligible)
        matched = next(r for r in matched_studies if r["budget"] == b)
        with np.load(root / f"matched-{b}.npz") as a:
            mlogits = a["logits"]
            np.testing.assert_array_equal(mlogits[:,0],logits[:,0,0])
        mgrid = np.empty((2,2,2))
        for cell in matched["cells"]:
            t,v = cell["train_level"],cell["validation_level"]
            for mi,method in enumerate(("text_sgd","lp_text")):
                value = np.mean([average(scores(target,z),"ap") for z in mlogits[t,v,:,:,mi].reshape(72,202,5)])
                np.testing.assert_allclose(value,cell["results"][method]["macro_ap"],atol=1e-12,rtol=0)
                mgrid[t,v,mi] = value
        difference = (mgrid[:,1] - mgrid[:,0]).mean(axis=0)
        for mi,method in enumerate(("text_sgd","lp_text")):
            expected_effects[b,method,"validation_matched_labels"] = difference[mi]
        expected_effects[b,"text_sgd_minus_lp_text","validation_matched_labels"] = difference[0]-difference[1]
    for effect in effects:
        key = effect["budget"],effect["endpoint"],effect["contrast"]
        np.testing.assert_allclose(effect["estimate"],expected_effects[key],atol=1e-12,rtol=0)
    main_table = table_rows(text,"| B | Обучение: 100% − 80% | Валидация: большая − малая")
    for b in (50,100,250,500):
        cells = {}
        for col,name in enumerate(("train","validation","criterion"),1):
            row = next(r for r in effects if (r["budget"],r["endpoint"],r["contrast"]) == (b,"text_sgd_minus_lp_text",name))
            low,high = row["simultaneous_ci_95"]
            cells[col] = f"{number(row['estimate'],signed=True)} [{number(low,signed=True)}; {number(high,signed=True)}]"
        check_table_row(main_table,str(b),cells,"factorial main effects")


def check_document_structure(tex, external_labels=()):
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate cross-reference labels in coursework")
    references = re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex)
    missing = set(references) - set(labels) - set(external_labels)
    if missing:
        raise ValueError(f"Undefined cross-references: {sorted(missing)}")
    for environment, prefix in (("longtable", "tab:"), ("figure", "fig:")):
        blocks = re.findall(r"\\begin\{" + environment + r"\}(.*?)\\end\{" + environment + r"\}",
                            tex, flags=re.DOTALL)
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
    if hashlib.sha256((ROOT / "src/medembed/reports/render_figures.py").read_bytes()).hexdigest() != manifest["renderer_sha256"]:
        raise ValueError("Figure renderer changed; render the figures again")
    for relative, expected in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Figure source changed: {relative}; render the figures again")
    figures = {row["name"]: row for row in manifest["figures"]}
    if len(figures) != len(manifest["figures"]):
        raise ValueError("Duplicate figures in rendering manifest")
    embedded = re.findall(r"\\includegraphics\[[^]]*\]\{runs/coursework-figures/([^}]+)\.pdf\}", tex)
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
        means = [np.mean([r["macro_ap"] for r in full["results"]
                          if r["method"] == method and r.get("size") == n
                          and r.get("epoch") == 5]) for n in budget["sizes"]]
        np.testing.assert_allclose(data["mean"], means, atol=1e-12, rtol=0)
    zero = next(r for r in full["results"] if r["method"] == "zero_shot")
    np.testing.assert_allclose(budget["zero_shot"], zero["macro_ap"], atol=1e-12, rtol=0)
    labels = list(full["protocol"]["prompts"])
    for metric, methods in figures["per-finding"]["data"].items():
        for method, actual in methods.items():
            rows = [r for r in full["results"] if r["method"] == method and
                    (method == "zero_shot" or (r.get("size") == 500 and r.get("epoch") == 5))]
            expected = [np.mean([r["classes"][label][metric] for r in rows]) for label in labels]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    raw = load_json("runs/strengthened/raw-label-counts.json")
    with np.load(ROOT / "runs/full/test_predictions.npz") as predictions:
        expected_design = {"expert_images": len(predictions["y"]),
                           "expert_patients": len(np.unique(predictions["patient"])),
                           "validation_patients": sum(raw["validation"][labels[0]].values())}
    if figures["study-design"]["data"] != expected_design:
        raise ValueError("Study diagram gives incorrect sample counts")
    for split, data in figures["label-coverage"]["data"].items():
        counts = np.array([[raw[split][label][status] for status in
                            ("positive", "negative", "blank", "uncertain")] for label in labels])
        np.testing.assert_array_equal(data["counts"], counts)
        np.testing.assert_allclose(data["percent"], 100 * counts / counts.sum(axis=1, keepdims=True), atol=1e-12, rtol=0)
    for name, source in (("zero-grid", "runs/zero-grid/metrics.json"),
                         ("zero-grid-refinement", "runs/zero-grid-refinement/metrics.json")):
        data = figures[name]["data"]
        saved = load_json(source)["cells"]
        if data["cells"] != saved:
            raise ValueError(f"Grid intervals changed in figure {name}")
        index = {(r["patients"], r["steps"]): r for r in saved}
        expected = [[index[b, t]["delta_macro_ap"] for t in data["steps"]] for b in data["budgets"]]
        np.testing.assert_allclose(data["values"], expected, atol=1e-12, rtol=0)
    saved = load_json("runs/strengthened/sensitivity.json")
    if sorted(figures["label-policy"]["data"], key=lambda r:(r["policy"],r["budget"],r["step"])) != sorted(saved, key=lambda r:(r["policy"],r["budget"],r["step"])):
        raise ValueError("Label-policy figure differs from saved sensitivity analysis")
    for figure, source, key in (("peer-budget", "runs/peer-comparison/uncertainty.json", "cells"),
                                ("factor-effects", "runs/selection-factorial/uncertainty.json", "contrasts")):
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
        expected = [np.mean([r["macro_ap"] for r in steps["runs"] if
                             r["size"] == row["patients"] and r["method"] == row["method"]
                             and r["step"] == t]) for t in steps["steps"]]
        np.testing.assert_allclose(row["mean"], expected, atol=1e-12, rtol=0)


def check_additional_tables(text):
    table = table_rows(text, "| Пациенты | Нулевой | Случайный | Текстовый")
    for budget in (50, 100, 250, 500):
        metrics = load_json(f"runs/strengthened/tuned-{budget}.json")
        expected = {i: number(metrics["methods"][method]["expert_ap"])
                    for i, method in enumerate(("zero", "random", "text"), 1)}
        check_table_row(table, str(budget), expected, "individually tuned starts")
    table = table_rows(text, "| Пациенты | Только явные метки |")
    saved = load_json("runs/strengthened/sensitivity.json")
    for budget in (50, 100, 250, 500):
        expected = {i: number(next(r["delta"] for r in saved if r["budget"] == budget
                                  and r["step"] == 40 and r["policy"] == policy), signed=True)
                    for i, policy in enumerate(("explicit_only", "blank_zero_u_ignore"), 1)}
        check_table_row(table, str(budget), expected, "label-policy sensitivity")


def check_external_corrected(text):
    """Check transferred classifiers, provenance, paired draws, and displayed data."""
    import hashlib
    from types import SimpleNamespace
    import numpy as np
    from threadpoolctl import threadpool_limits
    from ..core import digest, load_cache, scores, with_bias

    root = ROOT / "runs/chestxdet-corrected"
    completed = load_json("runs/chestxdet-corrected/completion.json")
    if completed["status"] != "complete":
        raise ValueError("Corrected external evaluation is incomplete")
    for name, expected in completed["output_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"External output changed: {name}")
    protocol = load_json("runs/chestxdet-corrected/protocol.json")
    if protocol["prospective_preregistration"] or protocol["seed_roles"] != {"sgd_order": 0, "lp_initialization": 1}:
        raise ValueError("Incorrect status or seed roles in the external protocol")
    if protocol["family_size"] != 3 or protocol["bootstrap_replicates"] != 2000:
        raise ValueError("Unexpected external inference family")
    for path, key in ((ROOT / "runs/chestxdet/features.npz", "feature_sha256"),
                      (root / "annotations.json", "annotation_sha256"),
                      (root / "image-manifest.json", "image_manifest_sha256"),
                      (root / "heads.npz", "heads_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError(f"External input changed: {path.name}")
    images = load_json("runs/chestxdet-corrected/image-manifest.json")["images"]
    for name, expected in images.items():
        if hashlib.sha256((ROOT / "runs/chestxdet/images" / name).read_bytes()).hexdigest() != expected:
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
    data, _, _ = load_cache(SimpleNamespace(cache=ROOT / "runs/cache", device="cpu", image_batch=8), config, manifest)
    tx, ty, patients = data["test"]
    tx = with_bias(tx)
    with np.load(ROOT / "runs/chestxdet/features.npz") as archive:
        ex = with_bias(archive["x"])
        image_names = archive["image"]
    annotations = load_json("runs/chestxdet-corrected/annotations.json")
    expected_y = np.array([[int(label in row["syms"]) for label in protocol["dataset_labels"]] for row in annotations])
    np.testing.assert_array_equal(image_names, [row["file_name"] for row in annotations])
    with np.load(root / "predictions.npz") as archive:
        y = archive["y"]
        np.testing.assert_array_equal(y, expected_y)
        np.testing.assert_array_equal(archive["image"], image_names)
        if archive["protocol_sha256"].item() != digest(protocol):
            raise ValueError("External predictions are bound to a different protocol")
        predictions = {key: archive[key] for key in ("shared_text", "shared_lp", "strict_text", "strict_lp")}
    with np.load(root / "heads.npz") as archive:
        heads = {key: archive[key] for key in predictions}
        np.testing.assert_array_equal(archive["labels"], manifest["labels"])
    with threadpool_limits(limits=2):
        for regime, support, prefix in (("shared_validation", 100, "shared"), ("total_budget", 80, "strict")):
            record = protocol["regimes"][regime]
            if record["support_patients"] != support or record["tuning_patients"] != (6453 if support == 100 else 20):
                raise ValueError("External train/tuning split is incorrect")
            if record["support_patient_sha256"] != [digest([row["patient"] for row in c[:support]]) for c in cohorts]:
                raise ValueError("External replay used different support patients")
            metadata_path = ROOT / f"runs/peer-comparison/{regime}-100.json"
            source_path = ROOT / f"runs/peer-comparison/{regime}-100.npz"
            for file, key in ((metadata_path, "source_metadata_sha256"), (source_path, "source_predictions_sha256")):
                if hashlib.sha256(file.read_bytes()).hexdigest() != record[key]:
                    raise ValueError("External source artifacts changed")
            metadata = load_json(str(metadata_path.relative_to(ROOT)))
            if record["lp_checkpoints"] != metadata["lp_selected_step"] or record["text_parameters"] != metadata["text_sgd_params"]:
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
                    np.testing.assert_allclose(actual_external, predictions[f"{prefix}_{suffix}"], atol=1e-10, rtol=0)

    metrics = load_json("runs/chestxdet-corrected/metrics.json")
    ap = {}
    prediction_hash = hashlib.sha256((root / "predictions.npz").read_bytes()).hexdigest()
    for key, pred in predictions.items():
        with np.load(root / f"bootstrap-{key}.npz") as cached:
            if cached["predictions_sha256"].item() != prediction_hash:
                raise ValueError("Stale external bootstrap cache")
            ap[key] = cached["ap"]
        direct = np.array([[r["ap"] for r in scores(y, run)] for run in pred]).reshape(24, 3, 4).mean(axis=1)
        np.testing.assert_allclose(ap[key][:, 0], direct, atol=1e-12, rtol=0)
    cw = np.random.default_rng(731).multinomial(24, np.full(24, 1/24), size=2000)
    a = (ap["shared_text"]-ap["shared_lp"]).mean(axis=2)
    b = (ap["strict_text"]-ap["strict_lp"]).mean(axis=2)
    effects = (a, b, a-b)
    points = np.array([effect[:, 0].mean() for effect in effects])
    draws = np.array([(effect[:, 1:].T*cw).sum(axis=1)/24 for effect in effects])
    with np.load(root / "contrasts-bootstrap.npz") as saved:
        np.testing.assert_allclose(saved["points"], points, atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved["draws"], draws, atol=1e-12, rtol=0)
    scale = draws.std(axis=1, ddof=1)
    critical = np.quantile(np.max(np.abs((draws-points[:, None])/scale[:, None]), axis=0), .95)
    for i, regime in enumerate(("shared_validation", "total_budget", "difference_shared_minus_strict")):
        row = metrics[regime]
        np.testing.assert_allclose(row["delta_macro_ap"], points[i], atol=1e-12, rtol=0)
        np.testing.assert_allclose(row["ci_95"], np.quantile(draws[i], [.025, .975]), atol=1e-12, rtol=0)
        np.testing.assert_allclose(row["simultaneous_ci_95"], [points[i]-critical*scale[i], points[i]+critical*scale[i]], atol=1e-12, rtol=0)
    table = table_rows(text, "| Режим | Δ на CheXpert, четыре признака |")
    for regime, label in (("shared_validation", "Общая валидация"), ("total_budget", "Всего 100 пациентов")):
        row = metrics[regime]
        low, high = row["simultaneous_ci_95"]
        expected = {1: number(row["chexpert_delta"], signed=True), 2: number(row["delta_macro_ap"], signed=True),
                    3: f"[{number(low,signed=True)}; {number(high,signed=True)}]"}
        check_table_row(table, label, expected, "corrected external comparison")
    table = table_rows(text, "| Признак | Положительные / отрицательные | Текст, общая валидация |")
    display_labels = ("Ателектаз", "Кардиомегалия", "Консолидация", "Плевральный выпот")
    for j, (source_label, label) in enumerate(zip(protocol["labels"], display_labels, strict=True)):
        a = metrics["shared_validation"]["by_label"][source_label]
        b = metrics["total_budget"]["by_label"][source_label]
        if a["positive"] != int(y[:, j].sum()) or a["negative"] != int((y[:,j]==0).sum()):
            raise ValueError("External class counts differ from annotations")
        values = [ap[key][:, 0, j].mean() for key in ("shared_text", "shared_lp", "strict_text", "strict_lp")]
        np.testing.assert_allclose(values, [a["text_ap"], a["lp_text_ap"], b["text_ap"], b["lp_text_ap"]], atol=1e-12, rtol=0)
        expected = {1: f"{a['positive']} / {a['negative']}", **{k: number(v) for k,v in enumerate(values, 2)}}
        check_table_row(table, label, expected, "external per-finding AP")


def expanded_document(path):
    """Expand report and generated-result includes without omitting missing files."""
    raw = path.read_text(encoding="utf-8")
    def include(match):
        relative = Path(match.group(1))
        target = path.parent / relative
        if not target.exists():
            target = ROOT / relative
        if target.suffix != ".tex":
            target = target.with_suffix(".tex")
        if not target.resolve().is_relative_to(ROOT) or not target.is_file():
            raise ValueError(f"Missing or nonlocal LaTeX include: {target}")
        return expanded_document(target)
    return re.sub(r"\\input\{([^}]+)\}", include, raw)


def check_finetuning(text):
    import hashlib
    import numpy as np
    from ..finetuning.finetune_encoder import METHODS, SEEDS, RATES, EPOCHS, sha, digest
    root = ROOT / "runs/encoder-finetuning"
    protocol = load_json("runs/encoder-finetuning/protocol.json")
    manifest = load_json("runs/encoder-finetuning/manifest.json")
    metrics = load_json("runs/encoder-finetuning/metrics.json")
    completion = load_json("runs/encoder-finetuning/completion.json")
    assert digest(manifest) == protocol["manifest_sha256"]
    assert sha(ROOT/"runs/full/manifest.json")==protocol["source_manifest_sha256"]
    assert sha(ROOT/"runs/full/protocol.json")==protocol["source_protocol_sha256"]
    assert completion["candidates"] == 36 and completion["selected_models"] == 12
    assert sha(root/"visual-base.pt") == completion["base_visual_sha256"]
    assert sha(root/"cache-equivalence.json") == completion["cache_equivalence_sha256"]
    assert sha(root/"train-equivalence.json") == completion["train_equivalence_sha256"]
    parity = load_json("runs/encoder-finetuning/cache-equivalence.json")
    assert parity["output_max_error"] < 1e-5 and parity["parameter_gradient_max_error"] < 2e-5
    trained_parity = load_json("runs/encoder-finetuning/train-equivalence.json")
    assert trained_parity["output_max_error"] < 1e-5 and trained_parity["parameter_gradient_max_error"] < 2e-5
    assert sha(root/"prototypes.npz") == completion["prototypes_sha256"] == trained_parity["prototypes_sha256"]
    assert completion["implementation_sha256"] == HISTORICAL_FINETUNE_SOURCE_SHA256
    assert completion["implementation_sha256"] == trained_parity["implementation_sha256"]
    reextracted=load_json("runs/encoder-finetuning/external-reextraction-verification.json")
    assert sha(ROOT/"runs/chestxdet/features.npz")==reextracted["legacy_cache_sha256"]
    assert sha(root/"cache/external/features.npy")==reextracted["fresh_features_sha256"]
    with np.load(ROOT/"runs/chestxdet/features.npz") as legacy:
        np.testing.assert_array_equal(legacy["image"],[r["image"] for r in manifest["splits"]["external"]])
        np.testing.assert_array_equal(legacy["x"],np.load(root/"cache/external/features.npy",mmap_mode="r"))
    assert reextracted["maximum_absolute_error"]==0 and not reextracted["historical_extraction_manifest_present"]
    cache_completion=load_json("runs/encoder-finetuning/cache-completion.json")
    for split,rows in manifest["splits"].items():
        progress=json.loads((root/"cache"/split/"progress.json").read_text())
        assert progress["done"] and progress["completed"]==len(rows)
        assert progress["identity"]==digest([protocol,rows,cache_completion["visual_state_digest"]])
        for name in ["tokens","features"]:
            assert sha(root/"cache"/split/f"{name}.npy")==progress[f"{name}_sha256"]
    for name in ["metrics", "predictions", "uncertainty"]:
        suffix = "npz" if name == "predictions" else "json"
        assert sha(root/f"{name}.{suffix}") == completion[f"{name}_sha256"]
    assert metrics["protocol_sha256"] == digest(protocol)
    with np.load(root/"predictions.npz") as data:
        from ..core import scores, average
        np.testing.assert_array_equal(data["external_y"].sum(axis=0),[48,70,293,256])
        for dataset in ["expert","external"]:
            np.testing.assert_array_equal(data[f"{dataset}_y"],[r["y"] for r in manifest["splits"][dataset]])
        np.testing.assert_array_equal(data["expert_patient"],[r["patient"] for r in manifest["splits"]["expert"]])
        for method in METHODS:
            choices = []
            for rate in RATES:
                for epoch in EPOCHS:
                    values = []
                    for seed in SEEDS:
                        r = json.loads((root/"candidates"/f"{method}-lr{rate:g}-seed{seed}"/"complete.json").read_text())
                        assert r["frozen_parameters_unchanged"]
                        assert r["implementation_sha256"]==completion["implementation_sha256"]
                        assert r["encoder_block_changed"] == method.startswith("partial")
                        assert r["updates"] == 80
                        values.append(next(x["macro_ap"] for x in r["history"] if x["epoch"] == epoch))
                    choices.append((float(np.mean(values)),epoch,rate))
            best = max(x[0] for x in choices)
            choice = min((x for x in choices if best-x[0]<=1e-12),key=lambda x:(x[1],x[2]))
            assert metrics["selected"][method]["rate"] == choice[2]
            assert metrics["selected"][method]["epoch"] == choice[1]
            for dataset in ["expert","external"]:
                values = [scores(data[f"{dataset}_y"], z, with_auc=True) for z in data[f"{dataset}_{method}"]]
                for actual,stored in zip(values,metrics["methods"][method][dataset]["per_seed"]):
                    for observed,saved in zip(actual,stored["classes"]):
                        for key in ["ap","auroc","positive","negative"]:
                            np.testing.assert_allclose(observed[key],saved[key],atol=1e-12,rtol=0)
                for key in ["ap","auroc"]:
                    actual = float(np.mean([average(v,key) for v in values]))
                    np.testing.assert_allclose(actual,metrics["methods"][method][dataset][f"macro_{key}"],atol=1e-12,rtol=0)
        uncertainty = load_json("runs/encoder-finetuning/uncertainty.json")
        assert uncertainty["family_size"] == 8 and uncertainty["replicates"] == 5000
        with np.load(root/"bootstrap.npz") as bootstrap:
            distribution = bootstrap["contrasts"]
        assert distribution.shape == (5000,8)
        from sklearn.metrics import average_precision_score
        for offset,dataset,seed in [(0,"expert",2407),(4,"external",2408)]:
            y=data[f"{dataset}_y"]
            groups=data["expert_patient"] if dataset=="expert" else np.arange(len(y))
            units,inverse=np.unique(groups,return_inverse=True);rng=np.random.default_rng(seed)
            for b in range(3):
                while True:
                    weights=rng.multinomial(len(units),np.full(len(units),1/len(units)))[inverse]
                    if all((weights*(y[:,j]==1)).sum()>0 and (weights*(y[:,j]==0)).sum()>0 for j in range(y.shape[1])):break
                values=[]
                for method in METHODS:
                    aps=[]
                    for logits in data[f"{dataset}_{method}"]:
                        for j in range(y.shape[1]):
                            known=y[:,j]>=0
                            aps.append(average_precision_score(y[known,j],logits[known,j],sample_weight=weights[known]))
                    values.append(float(np.mean(aps)))
                fr,ft,pr,pt=values
                expected=[pt-ft,pr-fr,pt-pr,(pt-ft)-(pr-fr)]
                np.testing.assert_allclose(distribution[b,offset:offset+4],expected,atol=1e-12,rtol=0)
        point = np.array([x["estimate"] for x in uncertainty["contrasts"]])
        deviation = distribution.std(axis=0,ddof=1)
        standardized = np.divide(abs(distribution-point),deviation,out=np.zeros_like(distribution),where=deviation>0)
        critical = np.quantile(standardized.max(axis=1),.95)
        np.testing.assert_allclose(critical,uncertainty["critical_value"],atol=1e-12,rtol=0)
        for i,row in enumerate(uncertainty["contrasts"]):
            values = {m:metrics["methods"][m][row["dataset"]]["macro_ap"] for m in METHODS}
            expected = {"partial_text_minus_frozen_text":values["partial_text"]-values["frozen_text"],
                        "partial_random_minus_frozen_random":values["partial_random"]-values["frozen_random"],
                        "partial_text_minus_partial_random":values["partial_text"]-values["partial_random"],
                        "interaction":values["partial_text"]-values["frozen_text"]-values["partial_random"]+values["frozen_random"]}[row["contrast"]]
            np.testing.assert_allclose(row["estimate"],expected,atol=1e-12,rtol=0)
            np.testing.assert_allclose(row["simultaneous_ci_95"],[point[i]-critical*deviation[i],point[i]+critical*deviation[i]],atol=1e-12,rtol=0)
    import torch
    base = torch.load(root/"visual-base.pt",weights_only=True)
    base_block = {k.removeprefix("trunk.blocks.11."):v for k,v in base.items() if k.startswith("trunk.blocks.11.")}
    for method in METHODS:
        choice = metrics["selected"][method]
        for seed in SEEDS:
            path = root/"candidates"/f'{method}-lr{choice["rate"]:g}-seed{seed}'/f'epoch-{choice["epoch"]}.pt'
            state = torch.load(path,weights_only=True)
            assert state["protocol_sha256"] == digest(protocol)
            assert (state["method"],state["seed"],state["rate"],state["epoch"]) == (method,seed,choice["rate"],choice["epoch"])
            assert set(state["block"]) == set(base_block)
            changed = any(not torch.equal(v,base_block[k]) for k,v in state["block"].items())
            assert changed == method.startswith("partial")
    table=table_rows(text,"| Вариант адаптации | CheXpert AP | CheXpert AUROC")
    display={"frozen_random":"Фиксированный, случайный", "frozen_text":"Фиксированный, текстовый",
             "partial_random":"Частичная настройка, случайный", "partial_text":"Частичная настройка, текстовый"}
    for method,label in display.items():
        r=metrics["methods"][method]
        check_table_row(table,label,{1:number(r["expert"]["macro_ap"]),2:number(r["expert"]["macro_auroc"]),
                                    3:number(r["external"]["macro_ap"]),4:number(r["external"]["macro_auroc"])},"partial fine-tuning")
    from .write_finetuning_report import CONTRASTS, LABELS
    contrast_table=table_rows(text,"| Набор и контраст | Δ macro-AP")
    for row in uncertainty["contrasts"]:
        dataset="CheXpert" if row["dataset"]=="expert" else "ChestX-Det"
        label=dataset+": "+CONTRASTS[row["contrast"]].lower()
        interval=lambda ci:f"[{number(ci[0],signed=True)}; {number(ci[1],signed=True)}]"
        check_table_row(contrast_table,label,{1:number(row["estimate"],signed=True),
            2:interval(row["ordinary_ci_95"]),3:interval(row["simultaneous_ci_95"])},"fine-tuning contrast")
    for key,name in [("ap","AP"),("auroc","AUROC")]:
        detail_table=table_rows(text,f"| Набор и признак ({name}) |")
        for dataset in ["expert","external"]:
            labels=LABELS if dataset=="expert" else [LABELS[i] for i in [0,1,2,4]]
            for j,label in enumerate(labels):
                row_label=("CheXpert" if dataset=="expert" else "ChestX-Det")+": "+label.lower()
                first_column=2 if key=="ap" else 1
                values={i+first_column:number(np.mean([r["classes"][j][key] for r in metrics["methods"][m][dataset]["per_seed"]])) for i,m in enumerate(METHODS)}
                if key=="ap":
                    counts=metrics["methods"]["frozen_random"][dataset]["per_seed"][0]["classes"][j]
                    values[1]=f'{counts["positive"]} / {counts["negative"]}'
                check_table_row(detail_table,row_label,values,"fine-tuning per-finding "+name)
    figures=load_json("runs/coursework-figures/manifest.json")["figures"]
    effects=next(x for x in figures if x["name"]=="finetuning-effects")
    assert effects["data"]==uncertainty["contrasts"]
    curves=next(x for x in figures if x["name"]=="finetuning-curves")
    for method,value in curves["data"].items():
        assert value["choice"]==metrics["selected"][method]
        for i,seed in enumerate(SEEDS):
            record=json.loads((root/"candidates"/f'{method}-lr{value["choice"]["rate"]:g}-seed{seed}'/"complete.json").read_text())
            assert value["seeds"][i]==record["history"]


def main():
    tex = expanded_document(PAPER)
    supplement = expanded_document(PAPER.parent / "supplement.tex")
    main_labels = re.findall(r"\\label\{([^}]+)\}",tex)
    supplement_labels = re.findall(r"\\label\{([^}]+)\}",supplement)
    check_document_structure(tex, {"supp-"+x for x in supplement_labels})
    check_document_structure(supplement, {"main-"+x for x in main_labels})
    check_figure_data(tex+"\n"+supplement)
    text = latex_audit_view(tex)+"\n"+latex_audit_view(supplement)
    check_input_protocol(text)
    check_finetuning(text)
    check_additional_tables(text)
    check_external_corrected(text)
    completed = load_json("runs/strengthened/completion.json")
    if completed != {"sensitivity_cells": 40, "tuned_budgets": 4, "mixture_budgets": 5}:
        raise ValueError("Revised studies incomplete")
    check_strengthened()
    check_peer_comparison(text)
    check_selection_factorial(text)
    check_links(text)
    check_references(tex)
    check_main_results(text)
    check_step_l2(text)
    check_fixed_step_table(text)
    check_hypotheses(text)
    check_text_prior(text)
    if (ROOT / "runs/robustness/metrics.json").is_file() or "### Устойчивость к выбору обучающих пациентов" in text:
        check_robustness(text)
    if (ROOT / "runs/zero-grid/metrics.json").is_file() or "### Текстовый старт против нулевого" in text:
        check_zero_grid(text)
    if (ROOT / "runs/zero-grid-refinement/metrics.json").is_file() or "### Уточнение границы" in text:
        check_zero_grid_refinement(text)
    if (ROOT / "runs/zero-grid-new-cohorts/metrics.json").is_file():
        check_zero_grid_new_cohorts(text)
    print("Coursework claims, experiment numbers, citations, and local links are consistent.")


if __name__ == "__main__":
    main()
