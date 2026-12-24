# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


def _render_listenai_norm_apply(*, use_mean):
    call = {
        "family": "norm_apply",
        "variant": "local",
        "symbol": "norm_test",
        "signature": "source, stats, scale, bias, result",
        "internal_grid_barriers": 0,
        "active_elements": 1,
        "local_capacity": 1,
        "tile": 1,
        "active": "True",
        "use_mean": use_mean,
        "stats": "stats",
        "stats_sum_offset": "0",
        "stats_square_sum_offset": "0",
        "normalization_size": 1024,
        "accurate_math": False,
        "epsilon": "1.0e-5",
        "source": "source",
        "source_offset": "0",
        "input_conversion_type": None,
        "scale": "scale",
        "scale_offset": "0",
        "bias": "bias",
        "bias_offset": "0",
        "bias_broadcast_scalar": False,
        "result": "result",
        "result_offset": "0",
        "input_type": "tl.float32",
        "output_type": "tl.float32",
        "writer_active": "True",
        "round_before_scale": False,
        "active_fully_covers_capacity": True,
        "listenai_single_writer": True,
        "normalization_reciprocal": "0.0009765625",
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
        KernelTemplateSpec("norm_apply", "local", "listenai", "nebula"), context,
    )


def test_listenai_norm_apply_uses_table_free_fp32_inverse_std():
    rendered = _render_listenai_norm_apply(use_mean=False)
    assert rendered.template.endswith("platforms/listenai/nebula/local.py.jinja")
    assert "1.0 / tl.sqrt(" in rendered.source
    assert "norm_apply_square_sum * 0.0009765625" in rendered.source
    assert "lut_table=" not in rendered.source
    assert "mask=norm_apply_mask" not in rendered.source


def test_listenai_norm_apply_mean_uses_rendered_stats_sum_offset():
    rendered = _render_listenai_norm_apply(use_mean=True)

    assert "norm_apply_mean_sum = tl.load(" in rendered.source
    assert "stats + (0)" in rendered.source
    assert "norm_apply_stats_vector_offsets" not in rendered.source
    compile("import triton\nimport triton.language as tl\n" + rendered.source, rendered.template, "exec")
