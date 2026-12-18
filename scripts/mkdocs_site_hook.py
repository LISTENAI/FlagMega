# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mount the live Code Atlas, portal pages, and example figures in MkDocs."""

import os
import sys
from pathlib import Path, PurePosixPath

from mkdocs.structure.files import File, InclusionLevel
from mkdocs.structure.nav import Section

_CATALOG = "models/index.md"


def _is_example(uri):
    path = PurePosixPath(uri)
    return path.parent == PurePosixPath("models") and path.suffix == ".md" and uri != _CATALOG


def on_files(files, config):
    root = Path(config.config_file_path).resolve().parent
    source = str(root / "src")
    if source not in sys.path:
        sys.path.insert(0, source)

    from flagmega.query import build_codebase_graph, render_atlas_pages, render_portal_pages

    ref = os.environ.get("FLAGMEGA_DOCS_GITHUB_REF") or "main"
    graph = build_codebase_graph(root)
    portal, assets = render_portal_pages(root, github_ref=ref, graph=graph)
    for uri, markdown in {**render_atlas_pages(root, github_ref=ref, graph=graph), **portal}.items():
        inclusion = InclusionLevel.NOT_IN_NAV if _is_example(uri) else InclusionLevel.UNDEFINED
        files.append(File.generated(config, uri, content=markdown, inclusion=inclusion))
    for uri, path in assets.items():
        files.append(File.generated(config, uri, abs_src_path=str(path)))
    return files


def on_nav(nav, config, files):
    catalog = files.get_file_from_path(_CATALOG).page
    pages = [file.page for file in files if file.generated_by and _is_example(file.src_uri)]
    if not pages:
        return nav

    models = catalog.parent
    examples = Section("All Examples", pages)
    examples.parent = models
    models.children.append(examples)
    for page in pages:
        page.parent = examples

    position = nav.pages.index(catalog) + 1
    nav.pages[position:position] = pages
    for previous, following in zip(nav.pages, nav.pages[1:]):
        previous.next_page = following
        following.previous_page = previous
    return nav
