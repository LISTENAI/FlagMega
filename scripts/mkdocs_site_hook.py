# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Add the live Code Atlas to MkDocs without creating Markdown files."""

import os
import sys
from pathlib import Path

from mkdocs.structure.files import File


def on_files(files, config):
    root = Path(config.config_file_path).resolve().parent
    source = str(root / "src")
    if source not in sys.path:
        sys.path.insert(0, source)

    from flagmega.query.atlas import render_atlas_pages

    ref = os.environ.get("FLAGMEGA_DOCS_GITHUB_REF") or "main"
    for uri, markdown in render_atlas_pages(root, github_ref=ref).items():
        files.append(File.generated(config, uri, content=markdown))
    return files
