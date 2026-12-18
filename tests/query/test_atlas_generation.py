# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import posixpath
import re
from pathlib import Path

import pytest

from flagmega.query import render_atlas_pages

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def atlas():
    return {locale: render_atlas_pages(ROOT, locale, "docs/check") for locale in ("en", "zh")}


def test_atlas_page_parity_and_navigation(atlas):
    assert atlas["en"].keys() == atlas["zh"].keys()
    assert "# Code Atlas" in atlas["en"]["atlas/index.md"]
    assert "# 代码图谱" in atlas["zh"]["atlas/index.md"]
    assert "架构审查雷达" in atlas["zh"]["atlas/radar.md"]
    for pages in atlas.values():
        subsystems = set()
        for uri, content in pages.items():
            for link in re.findall(r"\]\(([^()\s]+\.md)\)", content):
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(uri), link))
                assert resolved in pages, (uri, link)
                if uri == "atlas/index.md" and "/subsystems/" in resolved:
                    subsystems.add(resolved)
        assert subsystems == {uri for uri in pages if "/subsystems/" in uri}
        assert len(subsystems) >= 14
        assert all('??? note "' in pages[uri] for uri in subsystems)


def test_atlas_mermaid_identifiers_and_line_links(atlas):
    pages = atlas["en"]
    for uri, content in pages.items():
        for diagram in re.findall(r"```mermaid\n(.*?)\n```", content, re.S):
            header, *lines = diagram.splitlines()
            if header == "flowchart LR":
                assert all(re.fullmatch(r'  n\d+\["[^"]+"\]|  n\d+ -->\|\d+\| n\d+', line) for line in lines), uri
            else:
                assert header == "classDiagram"
                nodes = re.findall(r'^  class (C\w+)\["[^"]+"\]$', diagram, re.M)
                assert len(nodes) == len(set(nodes)) > 0
                for line in lines:
                    if " <|-- " in line:
                        assert set(line.strip().split(" <|-- ")) <= set(nodes)
        if uri != "atlas/index.md":
            assert re.search(r"/blob/docs/check/src/flagmega/[^)]+#L\d+\)", content)
    assert "classDiagram" in pages["atlas/subsystems/contracts.md"]
    assert re.search(r"ir/ops/nn/norm/rms_norm.py#L[1-9]\d+", pages["atlas/subsystems/ir.md"])
