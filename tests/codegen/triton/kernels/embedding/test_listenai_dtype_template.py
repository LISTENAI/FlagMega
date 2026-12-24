# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


def test_listenai_embedding_template_keeps_float32_output_dtype():
    call = {
        "family": "embedding",
        "variant": "decode",
        "symbol": "embed_test",
        "signature": "indices, weight, result",
        "internal_grid_barriers": 0,
        "weight_encoding": None,
        "weight_scalar_dtype": "tl.float32",
        "native_value_type": "tl.float32",
        "rows": 1,
        "row_active": "(embedding_row < 1)",
        "indices": "indices",
        "indices_offset": "0",
        "vocab_size": 8,
        "local_capacity": 4,
        "tile": 4,
        "active": "4",
        "weight": "weight",
        "weight_offset": "0",
        "padding_idx": -1,
        "result": "result",
        "result_offset": "0",
        "writer_active": "True",
        "fusion_post_lines": (),
        "semantic_attrs": {"output_data_type": "float32"},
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
        "tasks_per_owner": 1,
        "launch_pdl": False,
    }
    registry = TritonTemplateRegistry()
    rendered = registry.render_kernel(
        KernelTemplateSpec("embedding", "decode", "listenai", "nebula"), context,
    )

    assert rendered.template.endswith("platforms/listenai/nebula/decode.py.jinja")
    assert ").to(tl.float32)" in rendered.source
    assert "tl.bfloat16" not in rendered.source
