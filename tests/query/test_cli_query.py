# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(*args):
    return subprocess.run(
        [sys.executable, "-S", "-m", "flagmega", "query", *args],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )


def test_query_cli_without_site_packages():
    help_result = _run("--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "radar" in help_result.stdout
    result = _run("target", "nvidia-sm120", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert (payload["schema"], payload["command"], payload["ok"]) == ("flagmega.cli/v1", "query", True)
    assert payload["result"]["name"] == "nvidia-sm120"


def test_query_error_and_text():
    result = _run("where", "--role", "microkernel", "--platform", "nvidia/bad", "--json")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert "sm120" in payload["error"]["message"]
    result = _run("recipe", "add-pass")
    assert result.returncode == 0, result.stderr
    assert "flagmega lint --json" in result.stdout
