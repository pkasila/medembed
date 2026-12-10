"""Workspace path helpers shared by the command line and report tools."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the source checkout root used for ``data/`` and ``runs/``."""
    configured = os.environ.get("MEDEMBED_ROOT")
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend([Path.cwd(), Path(__file__).resolve().parents[2]])
    seen = set()
    for candidate in candidates:
        for parent in (candidate.resolve(), *candidate.resolve().parents):
            if parent in seen:
                continue
            seen.add(parent)
            if (parent / "pyproject.toml").is_file() and (parent / "src" / "medembed").is_dir():
                return parent
    raise RuntimeError("Could not locate the MedEmbed checkout; set MEDEMBED_ROOT.")
