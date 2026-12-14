# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the rendered workspace and writer contract for SM120 split-KV."""

import pytest

from flagmega.codegen.triton.renderers.attention.paged_attention_mesh import verify_attention_head_mesh
from flagmega.codegen.triton.layout.physical_access import emit_storage_pointer
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import CodegenError


def workspace_view(name, offset, *, query_result=False):
    abi = {
        "physical_buffer": name, "storage": "workspace", "memory_sharing_scope": "chip",
        "pool_byte_offset": offset, "alignment_bytes": 16,
        "scalar_dtype": "bfloat16" if query_result else "float32",
        "scalar_itemsize": 2 if query_result else 4,
        "scalar_lane_count": 8 if query_result else 1,
    }
    return {"abi": abi, "runtime_argument": "workspace"}


def binding(formal, view):
    return {"formal": formal, "buffers": [view]}


def pointer(view):
    return emit_storage_pointer(view["abi"], view["runtime_argument"])


@pytest.mark.parametrize("result_offset", ["attention_output_offsets", "True"])
def test_sm120_head_mesh_with_both_combine_owners(result_offset):
    placement = {"hierarchy": (2,), "hierarchy_levels": "b"}
    request = {
        "tasks_per_owner": 16, "grid": (32, 1, 1), "num_warps": 4,
        "program_kind": "persistent", "requires_grid_wide_sync": True, "data_placement": placement,
    }
    query = workspace_view("query_result", 0, query_result=True)
    result = {"runtime_argument": "workspace", "abi": {
        **query["abi"], "storage_kind": "compact_per_chip",
        "distributed_type": {
            "placement": placement, "axis_policies": [{"kind": "split", "stages": [{"hierarchy_axes": [0]}]}],
        },
    }}
    fields = ("partial_max", "partial_sum", "partial_accumulator")
    views = [workspace_view(field, offset) for field, offset in zip(fields, (8192, 8320, 8448), strict=True)]
    shared = {"context_shards": 2, "num_query_heads": 16, "head_dim": 256}
    partial = {
        **shared, "family": "paged_attention_partial", "call": "partial", "variant": "decode_t16",
        "token_tile": 16, "block_size": 256, "num_kv_heads": 2, "scale": "0.0625", "local_capacity": 16,
        "query_lanes": 8, "query_dim_stride": 8, "accumulator_dim_stride": 1,
        "probability_rounding": "normalized", "softmax_block_size": 64, "softmax_traversal": "forward",
        "inputs": [binding("q", query)],
        "outputs": [binding(f"result_{i}", view) for i, view in enumerate(views)],
        "query": f"{pointer(query)} + _flagmega_task_index * 256",
        "active": "(shard_index < 2) & (_flagmega_task_index < 16)", "context_shard": "shard_index",
        "head": "_flagmega_task_index", "query_token": "0",
        **{field: f"{pointer(view)} + block_index * {width}"
           for field, view, width in zip(fields, views, (1, 1, 256), strict=True)},
    }
    head = "(shard_index * 8 + attention_output_offsets // 256)"
    combine = {
        **shared, "family": "paged_attention_combine", "call": "combine", "variant": "decode",
        "tile": 128, "local_capacity": 2048, "active": "_flagmega_task_index == 0",
        "writer_active": _canonical_writer_active(result["abi"]), "head": head,
        "dimension": "attention_output_offsets % 256", "result_offset": result_offset,
        "inputs": [binding(name, view) for name, view in zip(("max_state", "sum_state", "acc_state"), views, strict=True)],
        "outputs": [binding("result", result)], "result": f"{pointer(result)} + shard_index * 2048",
        "partial_owner": "attention_part", "partial_sum_owner": "attention_part",
        "partial_accumulator_owner": "attention_part",
        **{field: pointer(view) for field, view in zip(fields, views, strict=True)},
        "partial_max_offset": head, "partial_sum_offset": head,
        "partial_accumulator_offset": f"{head} * 256 + attention_output_offsets % 256",
        "partial_max_owner_stride": 16, "partial_sum_owner_stride": 16,
        "partial_accumulator_owner_stride": 4096,
    }
    call_event = {"kind": "tir.kernel_call", "participation_active": "True", "barrier_before": False}
    events = [
        {**call_event, "call": "partial"},
        {"kind": "barrier", "scope": "grid", "after": ["partial"], "before": "combine",
         "hazards": ["READ->WRITE", "WRITE->READ"],
         "ranges": [{"storage": "workspace", "mode": mode, "offset": offset, "nbytes": size}
                    for mode, offset, size in (("write", 0, 8192), ("read", 8192, 128),
                                               ("read", 8320, 128), ("read", 8448, 32768))]},
        {**call_event, "call": "combine"},
    ]
    assert combine["writer_active"] == "True"
    args = request, {"target_architecture": "sm120"}, [partial, combine], events
    if result_offset == "True":
        with pytest.raises(CodegenError, match="static scalar address arithmetic"):
            verify_attention_head_mesh(*args)
    else:
        proof = verify_attention_head_mesh(*args)
        assert proof["attention_writers"]["combine_ctas"] == [0, 16]
        assert proof["attention_writers"]["result_scalars"] == 4096
