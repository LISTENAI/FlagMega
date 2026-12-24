# SPDX-License-Identifier: Apache-2.0

import hashlib

from flagmega.codegen.triton.templates import TritonTemplateRegistry
from flagmega.codegen.triton.tir_package import _mesh_context


def test_listenai_stage_barrier_is_empty_for_single_core_templates():
    registry = TritonTemplateRegistry()
    rendered = registry.environment.from_string(
        '{% import "entrypoints/_common.py.jinja" as entry with context %}{{ entry.stage_barrier() }}'
    ).render(supports_device_barrier=False, distributed_entry=True)

    assert "tl.debug_barrier()" not in rendered
    assert "tle.distributed_barrier" not in rendered


def test_generic_stage_barrier_keeps_head_behavior_without_capability_override():
    registry = TritonTemplateRegistry()
    rendered = registry.environment.from_string(
        '{% import "entrypoints/_common.py.jinja" as entry with context %}{{ entry.stage_barrier() }}'
    ).render(distributed_entry=True)

    assert "tle.distributed_barrier(FLAGMEGA_GRID_MESH)" in rendered


def test_generic_singleton_mesh_and_barrier_source_hash_matches_head():
    registry = TritonTemplateRegistry()
    context = _mesh_context({"hierarchy": (1,), "hierarchy_levels": "b", "name": "x"})
    rendered = registry.environment.from_string(
        '{% import "entrypoints/_common.py.jinja" as entry with context %}\n'
        'def dispatch():\n{{ entry.mesh_coordinates() }}\n{{ entry.stage_barrier() }}\n'
    ).render(**context, distributed_entry=True)

    assert "shard_coord0 = tle.shard_id(FLAGMEGA_GRID_MESH, 'block_x').to(tl.int64)" in rendered
    assert "tle.distributed_barrier(FLAGMEGA_GRID_MESH)" in rendered
    assert hashlib.sha256(rendered.encode()).hexdigest() == (
        "f78a2c65d61128780e64acde925586a461e207ae1c9409fb3602575f437a7220"
    )
