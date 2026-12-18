# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run Ruff with the unified repository coding style profile."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

from flagmega.lint.sources import SOURCE_DIRECTORY, Finding

STYLE = "style/ruff"


def check_style(repo_root: Path, changed: set[Path]) -> Iterator[Finding]:
    """Run Ruff over all compiler and runtime sources with zero legacy baseline."""
    del changed  # Unified full-tree check; no changed-file-only or legacy exemption.
    executable = shutil.which("ruff")
    if executable is None:
        yield Finding(STYLE, "pyproject.toml", 1, "Ruff is required. Install FlagMega with the test extra.")
        return
    result = subprocess.run(
        [executable, "check", "--output-format", "json", "--no-fix", "--", str(SOURCE_DIRECTORY)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env={"RAYON_NUM_THREADS": "4", **os.environ},
    )
    if result.returncode not in (0, 1):
        yield Finding(STYLE, "pyproject.toml", 1, result.stderr.strip() or "Ruff could not check this checkout")
        return
    for entry in json.loads(result.stdout):
        path = Path(entry["filename"]).relative_to(repo_root)
        yield Finding(STYLE, path.as_posix(), entry["location"]["row"], f"{entry['code']} {entry['message']}")
