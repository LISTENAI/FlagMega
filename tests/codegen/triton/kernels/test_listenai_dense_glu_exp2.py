# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


def _render_listenai_dense_glu():
    call = {
        "family": "dense_matmul_glu",
        "variant": "gemv",
        "symbol": "dense_glu_test",
        "signature": "source, gate_weight, up_weight, result",
        "internal_grid_barriers": 0,
        "local_m": 1,
        "local_m_capacity": 1,
        "active_m": 1,
        "local_k_capacity": 128,
        "local_n_capacity": 64,
        "tile_n": 16,
        "block_k": 128,
        "source": "source",
        "source_offset": "dense_glu_local_k_offsets",
        "source_active": "True",
        "source_owner_active": "True",
        "gate_weight": "gate_weight",
        "gate_weight_offset": "dense_glu_local_n_offsets[:, None] * 128 + dense_glu_local_k_offsets[None, :]",
        "up_weight": "up_weight",
        "up_weight_offset": "dense_glu_local_n_offsets[:, None] * 128 + dense_glu_local_k_offsets[None, :]",
        "result": "result",
        "result_offset": "dense_glu_local_n_offsets",
        "result_active": "True",
        "result_writer_active": "True",
        "global_n": "dense_glu_local_n_offsets",
        "global_k": "dense_glu_local_k_offsets",
        "global_n_size": 64,
        "output_type": "tl.float32",
        "round_activation": True,
        "gate_clamp_max": None,
        "up_clamp": None,
    }
    context = {
        "render_calls": (call,),
        "platform": "listenai",
        "listenai_single_core": True,
        "distributed_entry": False,
        "mesh_rank": 1,
        "mesh_hierarchy": (1,),
        "mesh_levels": "b",
        "mesh_axis_names": ("x",),
        "mesh_axis_sources": "b",
        "mesh_coordinate_strides": (1,),
    }
    return TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("dense_matmul_glu", "gemv", "listenai", "nebula"),
        context,
    )


def test_listenai_dense_glu_uses_table_free_exp2_sigmoid():
    rendered = _render_listenai_dense_glu()
    assert rendered.template.endswith(
        "platforms/listenai/nebula/gemv.py.jinja")
    assert "1.4426950408889634" in rendered.source
    assert "for dense_glu_local_k_scalar in tl.range(0, 128)" in rendered.source
    assert "dense_glu_gate_sum += dense_glu_gate_value * dense_glu_source_value" in rendered.source
    assert "tl.exp2(-dense_glu_gate_sum * 1.4426950408889634)" in rendered.source
    assert "tl.sigmoid(" not in rendered.source
    assert "lut_table" not in rendered.source
    assert "tl.sum(" not in rendered.source
    assert "for dense_glu_local_k_start" not in rendered.source
    assert "[:, None]" not in rendered.source
    assert "[None, :]" not in rendered.source
    compile(
        "import triton\nimport triton.language as tl\n" + rendered.source,
        rendered.template,
        "exec",
    )


def test_listenai_table_free_exp2_glu_matches_torch_reference():
    torch = pytest.importorskip("torch")
    functional = torch.nn.functional
    gate = torch.linspace(-20.0, 20.0, 257, dtype=torch.float32)
    up = torch.linspace(-1.25, 1.25, 257, dtype=torch.float32)
    actual = gate * (1.0 / (1.0 + torch.exp2(-gate * 1.4426950408889634))) * up
    expected = functional.silu(gate) * up
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
