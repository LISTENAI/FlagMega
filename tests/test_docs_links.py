# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
CHECK_LINKS = REPO / "scripts" / "check_docs_links.py"


def test_repository_docs_links_stay_inside_mkdocs_docs_dir():
    result = subprocess.run([sys.executable, str(CHECK_LINKS)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("link", [
    "[License](../../LICENSE)",
    "[License][ref]\n\n[ref]: ../../LICENSE",
    "[License][ref]\n\n[ref]:../../LICENSE",
    "[License][ref]\n\n[ref]:\n  ../../LICENSE",
    "[License][ref]\n\n[ref]:<../../LICENSE>",
])
def test_link_check_rejects_existing_target_outside_docs(tmp_path, link):
    (tmp_path / "LICENSE").touch()
    (tmp_path / "README.md").write_text("[License](LICENSE)\n", encoding="utf-8")
    docs = tmp_path / "docs"
    (docs / "internals").mkdir(parents=True)
    (docs / "README.md").write_text("# Home\n", encoding="utf-8")
    (docs / "internals" / "page.md").write_text(
        f"[Home](../README.md#home)\n\n{link}\n", encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(CHECK_LINKS), str(tmp_path)], capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "docs/internals/page.md: link escapes docs/: ../../LICENSE" in result.stdout


@pytest.mark.parametrize("fence", ["`", "~"])
def test_link_check_ignores_fenced_links_and_resumes_after_closing_fence(tmp_path, fence):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text(
        f"   {fence * 4}markdown\n"
        "[inside-ref]: ../missing-reference\n"
        f"{fence * 3}\n"
        "[inside-inline](../missing-inline)\n"
        f"   {fence * 4}\n"
        "[outside](missing-outside.md)\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(CHECK_LINKS), str(tmp_path)], capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "docs/page.md: missing target missing-outside.md" in result.stdout
    assert "../missing-" not in result.stdout
