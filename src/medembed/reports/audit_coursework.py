"""Run the complete coursework audit and preserve its public import paths."""

from .audit.common import (
    ROOT,
    PAPER,
    check_links,
    check_table_cells as check_table_cells,
    expanded_document,
    latex_audit_view,
    latex_table_to_markdown as latex_table_to_markdown,
    load_json,
    number as number,
    require as require,
    table_rows as table_rows,
)
from .audit.artifacts import (
    HISTORICAL_EXTERNAL_SOURCE_SHA256 as HISTORICAL_EXTERNAL_SOURCE_SHA256,
    HISTORICAL_FINETUNE_SOURCE_SHA256 as HISTORICAL_FINETUNE_SOURCE_SHA256,
    check_additional_tables,
    check_document_structure,
    check_external_corrected,
    check_figure_data,
    check_finetuning,
)
from .audit import results as _results
from .audit.results import (
    check_fixed_step_table,
    check_hypotheses,
    check_main_results,
    check_peer_comparison,
    check_references,
    check_robustness,
    check_selection_factorial,
    check_step_l2,
    check_strengthened,
    check_text_prior,
    check_zero_grid,
    check_zero_grid_new_cohorts,
    check_zero_grid_refinement,
)


def check_input_protocol(text):
    """Compatibility wrapper preserving patchable ``load_json`` for callers."""
    return _results.check_input_protocol(text, json_loader=load_json)


def main():
    tex = expanded_document(PAPER)
    check_document_structure(tex)
    check_figure_data(tex)
    text = latex_audit_view(tex)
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
    if (
        ROOT / "runs/robustness/metrics.json"
    ).is_file() or "### Проверка на новых обучающих группах" in text:
        check_robustness(text)
    if (
        ROOT / "runs/zero-grid/metrics.json"
    ).is_file() or "### Сравнение текстовой и нулевой инициализаций" in text:
        check_zero_grid(text)
    if (
        ROOT / "runs/zero-grid-refinement/metrics.json"
    ).is_file() or "### Уточнение границы" in text:
        check_zero_grid_refinement(text)
    if (ROOT / "runs/zero-grid-new-cohorts/metrics.json").is_file():
        check_zero_grid_new_cohorts(text)
    print("Coursework claims, experiment numbers, citations, and local links are consistent.")


if __name__ == "__main__":
    main()
