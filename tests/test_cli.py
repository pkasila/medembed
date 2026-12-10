"""Command-line routing and project-root contracts."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from medembed import cli
from medembed.paths import project_root


class CliRouting(unittest.TestCase):
    def test_help_does_not_require_a_checkout(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = cli.main(["--help"])
        self.assertEqual(result, 0)
        self.assertIn("usage: medembed COMMAND", output.getvalue())

    def test_core_command_preserves_arguments(self):
        with (
            patch.object(cli, "project_root", return_value=Path("/checkout")),
            patch.object(cli.os, "chdir"),
            patch.object(cli, "_run_module") as run_module,
        ):
            self.assertEqual(cli.main(["run", "--profile", "pilot"]), 0)
        run_module.assert_called_once_with("medembed.core", ["--profile", "pilot"], ["run"])

    def test_group_action_routes_to_its_module(self):
        with (
            patch.object(cli, "project_root", return_value=Path("/checkout")),
            patch.object(cli.os, "chdir"),
            patch.object(cli, "_run_module") as run_module,
        ):
            self.assertEqual(cli.main(["peers", "compare", "--seed", "7"]), 0)
        run_module.assert_called_once_with("medembed.experiments.compare_peers", ["--seed", "7"])

    def test_report_build_propagates_builder_status(self):
        root = Path("/checkout")
        completed = type("Completed", (), {"returncode": 7})()
        with (
            patch.object(cli, "project_root", return_value=root),
            patch.object(cli.os, "chdir"),
            patch.object(cli.subprocess, "run", return_value=completed) as run,
        ):
            self.assertEqual(cli.main(["report", "build"]), 7)
        run.assert_called_once_with(["bash", str(root / "reports/coursework/build.sh")], cwd=root)

    def test_unknown_command_returns_usage_error(self):
        errors = io.StringIO()
        with (
            patch.object(cli, "project_root", return_value=Path("/checkout")),
            patch.object(cli.os, "chdir"),
            contextlib.redirect_stderr(errors),
        ):
            result = cli.main(["not-a-command"])
        self.assertEqual(result, 2)
        self.assertIn("Unknown command", errors.getvalue())

    def test_project_root_finds_checkout_from_an_unrelated_directory(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"MEDEMBED_ROOT": ""}),
        ):
            with patch("os.getcwd", return_value=directory):
                self.assertEqual(project_root(), Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    unittest.main()
