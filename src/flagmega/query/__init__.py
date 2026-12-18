# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only source introspection and architecture documentation."""

from flagmega.query.atlas import render_atlas_pages
from flagmega.query.domain import (
    query_deps,
    query_ext,
    query_op,
    query_radar,
    query_recipe,
    query_stage,
    query_symbols,
    query_target,
    query_where,
)
from flagmega.query.graph import CodebaseGraph, build_codebase_graph

__all__ = [
    "CodebaseGraph",
    "build_codebase_graph",
    "query_deps",
    "query_ext",
    "query_op",
    "query_radar",
    "query_recipe",
    "query_stage",
    "query_symbols",
    "query_target",
    "query_where",
    "render_atlas_pages",
]
