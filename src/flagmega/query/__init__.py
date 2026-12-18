# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only source introspection and architecture documentation."""

from flagmega.query.artifact import query_artifact, query_kernel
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
from flagmega.query.portal import load_example_catalog, render_portal_pages

__all__ = [
    "CodebaseGraph",
    "build_codebase_graph",
    "load_example_catalog",
    "query_artifact",
    "query_deps",
    "query_ext",
    "query_kernel",
    "query_op",
    "query_radar",
    "query_recipe",
    "query_stage",
    "query_symbols",
    "query_target",
    "query_where",
    "render_atlas_pages",
    "render_portal_pages",
]
