# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.codegen.triton.catalogs.platforms.listenai.nebula import (
    listenai_triton_implementation_model,
)
from flagmega.targets.listenai.nebula.capability import ListenAINebulaCapability


def _render_listenai_argmax():
    call = {
        "family": "greedy_sample",
        "variant": "distributed_argmax",
        "symbol": "listenai_argmax_test",
        "signature": "logits, result, partial_max, partial_index",
        "internal_grid_barriers": 0,
        "single_owner": True,
        "partial_owner_count": 1,
        "batch_capacity": 1,
        "result_capacity": 1,
        "local_capacity": 64,
        "vocab_size": 64,
        "active": "((batch_local < 1) & (vocab_offsets < 64))",
        "logical_index": "vocab_offsets",
        "logits_offset": "batch_local * 64 + vocab_offsets",
        "result_offset": "result_batch",
        "result_active": "(result_batch < 1)",
        "result_writer": "True",
        "logits": "logits",
        "result": "result",
        "partial_max": "partial_max",
        "partial_index": "partial_index",
    }
    context = {
        "render_calls": (call,),
        "platform": "listenai",
        "distributed_entry": False,
        "mesh_rank": 1,
        "mesh_hierarchy": (1,),
        "mesh_levels": "b",
        "mesh_axis_names": ("x",),
        "mesh_axis_sources": "b",
        "mesh_coordinate_strides": (1,),
    }
    return TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("greedy_sample", "distributed_argmax", "listenai", "nebula"),
        context,
    )


def test_listenai_argmax_template_has_scalar_only_reduction():
    rendered = _render_listenai_argmax()
    assert rendered.template.endswith(
        "platforms/listenai/nebula/distributed_argmax.py.jinja")
    assert "for listenai_argmax_vocab in tl.range(0, 64)" in rendered.source
    assert "tl.reduce(" not in rendered.source
    assert "tl.argmax(" not in rendered.source
    assert "tl.max(" not in rendered.source
    compile(
        "import triton\nimport triton.language as tl\n" + rendered.source,
        rendered.template,
        "exec",
    )


def test_listenai_argmax_catalog_declares_single_owner_contract():
    implementation = listenai_triton_implementation_model(
        ListenAINebulaCapability()).implementation(
            "tir.greedy_sample.listenai_argmax")
    assert implementation is not None
    assert implementation.contract["single_owner"] is True
    assert implementation.parameters["single_owner"] is True


def test_listenai_argmax_scalar_matches_torch_nan_tie_and_infinity_semantics():
    torch = pytest.importorskip("torch")
    values = torch.tensor(
        [float("-inf"), 1.0, 3.0, 3.0, float("nan"), float("nan"), float("inf"), float("inf")]
        + [float("-inf")] * 56,
        dtype=torch.float32,
    )
    best = float("-inf")
    best_index = values.numel()
    for index, value in enumerate(values):
        best_nan = best != best
        value_nan = value != value
        tied = (best == value) or (best_nan and value_nan)
        take = (
            (value_nan and not best_nan)
            or (not value_nan and not best_nan and value > best)
            or (tied and index < best_index)
        )
        if take:
            best = value.item()
            best_index = index
    assert best_index == int(torch.argmax(values).item())
