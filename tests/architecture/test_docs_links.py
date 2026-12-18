# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[2]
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
    (docs / "design").mkdir(parents=True)
    (docs / "README.md").write_text("# Home\n", encoding="utf-8")
    (docs / "design" / "page.md").write_text(
        f"[Home](../README.md#home)\n\n{link}\n", encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(CHECK_LINKS), str(tmp_path)], capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "docs/design/page.md: link escapes docs/: ../../LICENSE" in result.stdout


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


@pytest.mark.parametrize(("target", "error"), [
    ("../atlas/index.md#layer-dependencies", None),
    ("../atlas/radar.md#highest-complexity-functions", None),
    ("../atlas/subsystems/runtime.md#module-inventory", None),
    ("../atlas/subsystems/runtime.md#missing", "missing anchor"),
    ("../atlas/subsystems/targets.md", "missing target"),
    ("../atlas/unknown.md", "missing target"),
])
def test_link_check_resolves_live_atlas_pages_and_anchors(tmp_path, target, error):
    runtime = tmp_path / "src" / "flagmega" / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "example.py").write_text("def run():\n    pass\n", encoding="utf-8")
    design = tmp_path / "docs" / "design"
    design.mkdir(parents=True)
    vendors = design.parent / "vendors"
    vendors.mkdir()
    (vendors / "index.md").write_text("# Hardware vendors\n", encoding="utf-8")
    (design / "index.md").write_text(f"[Atlas]({target})\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(CHECK_LINKS), str(tmp_path)], capture_output=True, text=True,
    )
    assert result.returncode == int(error is not None), result.stdout + result.stderr
    if error:
        assert f"docs/design/index.md: {error} {target}" in result.stdout
    assert not (tmp_path / "docs" / "atlas").exists()
