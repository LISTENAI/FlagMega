# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


def test_listenai_dense_gemv_uses_scalar_loop_state():
    call = {
        "family": "dense_matmul",
        "variant": "gemv",
        "symbol": "dense_test",
        "signature": "source, weight, result",
        "internal_grid_barriers": 0,
        "local_m_capacity": 1,
        "local_k_capacity": 1024,
        "global_k_size": 1024,
        "local_n_capacity": 64,
        "global_n_size": 64,
        "tile_n": 1,
        "output_type": "tl.float32",
        "source": "source",
        "weight": "weight",
        "result": "result",
        "source_offset_scalar": "dense_local_k_scalar",
        "weight_offset_scalar": "dense_global_n_scalar * 1024 + dense_global_k_scalar",
        "result_offset_scalar": "dense_local_n_scalar",
        "global_n_scalar": "dense_local_n_scalar",
        "global_k_scalar": "dense_local_k_scalar",
        "fusion_post_lines": (),
        "writer_active": "True",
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
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("dense_matmul", "gemv", "listenai", "nebula"), context,
    )

    assert rendered.template.endswith("platforms/listenai/nebula/gemv.py.jinja")
    assert "dense_result_scalar = 0.0" in rendered.source
    assert "for dense_local_k_scalar in tl.range(0, 1024)" in rendered.source
    assert "dense_result_scalar += dense_weight_value * dense_source_value" in rendered.source
    assert "tl.sum(" not in rendered.source
