"""Unified command line for MedEmbed research workflows."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys

from .paths import project_root


CORE_COMMANDS = {"run", "demo", "prepare", "extract", "benchmark", "compare", "evaluate"}
GROUPS = {
    "followup": {"": "medembed.experiments.followup"},
    "cohorts": {"confirm": "medembed.experiments.confirm_new_cohorts"},
    "hypotheses": {
        "": "medembed.experiments.hypotheses",
        "recalculate": "medembed.experiments.recalculate_hypotheses",
        "strengthen": "medembed.experiments.strengthen",
        "baseline-uncertainty": "medembed.experiments.baseline_uncertainty",
        "revise-mixtures": "medembed.experiments.revise_mixtures",
    },
    "text-prior": {"": "medembed.experiments.text_prior"},
    "peers": {
        "fetch": "medembed.experiments.fetch_peer_sources",
        "compare": "medembed.experiments.compare_peers",
        "extend": "medembed.experiments.extend_peers",
        "uncertainty": "medembed.experiments.peer_uncertainty",
        "report": "medembed.reports.peer_report",
    },
    "selection": {
        "factorial": "medembed.experiments.selection_factorial",
        "matched-labels": "medembed.experiments.selection_matched_labels",
        "uncertainty": "medembed.experiments.selection_uncertainty",
        "report": "medembed.reports.selection_report",
    },
    "external": {"chestxdet": "medembed.experiments.external_chestxdet"},
    "finetune": {
        "": "medembed.finetuning.finetune_encoder",
        "worker": "medembed.finetuning.worker",
        "report": "medembed.reports.write_finetuning_report",
    },
    "report": {
        "audit": "medembed.reports.audit_coursework",
        "figures": "medembed.reports.render_figures",
        "finetuning": "medembed.reports.write_finetuning_report",
        "presentation": "medembed.reports.presentation",
    },
}


def _print_help() -> None:
    print("""usage: medembed COMMAND [ARGS...]

Core: run, demo, prepare, extract, benchmark, compare, evaluate, summary
Workflows: followup, cohorts confirm, hypotheses, text-prior, peers, selection,
           external chestxdet, finetune
Reports: report build, report audit, report figures, report finetuning,
         report presentation

Use 'medembed COMMAND --help' for command-specific options.""")


def _run_module(module: str, args: list[str], prefix: list[str] | None = None) -> None:
    sys.argv = ["medembed", *(prefix or []), *args]
    runpy.run_module(module, run_name="__main__")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        _print_help()
        return 0

    root = project_root()
    os.chdir(root)
    command, rest = args[0], args[1:]
    if command == "summary":
        _run_module("medembed.core", rest, ["report"])
        return 0
    if command in CORE_COMMANDS:
        _run_module("medembed.core", rest, [command])
        return 0
    if command == "report" and rest[:1] == ["build"]:
        return subprocess.run(
            ["bash", str(root / "reports" / "coursework" / "build.sh")], cwd=root
        ).returncode
    if command in GROUPS:
        options = GROUPS[command]
        action = rest[0] if rest and not rest[0].startswith("-") else ""
        if action in {"-h", "--help"} and "" in options and len(options) == 1:
            _run_module(options[""], ["--help"])
            return 0
        if action in {"-h", "--help"} or (action == "" and "" not in options):
            print(f"usage: medembed {command} ACTION [ARGS...]")
            print("actions: " + ", ".join(key for key in options if key))
            return 0
        module = options.get(action)
        if module is None:
            module = options.get("")
            if module is None:
                print(
                    f"Unknown {command} action: {action}. Use 'medembed {command} --help'.",
                    file=sys.stderr,
                )
                return 2
        elif action:
            rest = rest[1:]
        _run_module(module, rest)
        return 0

    print(f"Unknown command: {command}. Use 'medembed --help'.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
