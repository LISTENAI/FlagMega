# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical binding and SM120 lowering of the decode-one router projection."""

from flagmega.codegen.triton.layout.physical_access import emit_buffer_pointer
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.moe.fp32_router_logits import INPUT_ALIGNMENT, Fp32RouterLogits


def __getattr__(name):
    if name in ("router_row_k256", "router_four_rows_k256"):
        from flagmega.codegen.triton.renderers.moe import fp32_router_logits_nvidia

        return getattr(fp32_router_logits_nvidia, name)
    raise AttributeError(name)


def _bind_group(values, specs):
    if tuple(value["formal"] for value in values) != tuple(name for name, _, _ in specs):
        raise CodegenError("FP32 router logits require the ordered native formals.")
    for value, (name, shape, alignment) in zip(values, specs, strict=True):
        if len(value.get("buffers", ())) != 1:
            raise CodegenError(f"FP32 router formal {name!r} requires one buffer.")
        binding, = value["buffers"]
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        proven_alignment = abi["alignment_bytes"]
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["logical_shape"]) != shape
                or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
                or tuple(abi["scalar_storage_strides"]) != (shape[1], 1)
                or tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")
                or (abi["scalar_dtype"], abi["scalar_itemsize"]) not in
                   ((("float32", 4), ("bfloat16", 2)) if name in ("weights", "activation") else (("float32", 4),))
                or abi["scalar_lane_count"] != 1 or abi["scalar_lane_shape"]
                or abi["owner_count"] != 1 or abi.get("placement_owner_count", 1) != 1
                or abi["component_stride_scalar_elements"] or abi.get("pool_scope_stride_bytes", 0)
                or abi["memory_sharing_scope"] != "chip"
                or "view_byte_offset" in abi or binding.get("address_arguments")
                or proven_alignment < alignment or proven_alignment % alignment
                or offset < 0 or offset % alignment):
            raise CodegenError(f"Invalid FP32 router physical ABI for {name!r}.")
        yield binding, offset, offset + shape[0] * shape[1] * abi["scalar_itemsize"]


def fp32_router_logits_call(raw):
    from flagmega.codegen.triton.candidates.moe.fp32_router_logits import SM120_IMPLEMENTATION as implementation

    parameters, facts = raw["parameters"], raw["facts"]
    if (raw["semantic_op"] != Fp32RouterLogits.op_name or raw["variant"] != implementation.variant
            or raw["execution_kind"] != "local_shard"
            or any(type(parameters.get(key)) is not type(expected) or parameters[key] != expected
                   for key, expected in implementation.parameters.items())
            or facts.get("internal_grid_barriers", 0) or "grid_sync" in facts.get("requires", ())
            or raw.get("workspaces") or raw.get("shared_workspaces")):
        raise CodegenError("FP32 router logits require the ordered SM120 row candidate.")
    try:
        activation, weights = (argument["buffers"][0]["abi"]["logical_shape"] for argument in raw["inputs"])
        rows, hidden = activation
        experts, weight_hidden = weights
        tile_k = parameters["tile_k"]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise CodegenError("FP32 router logits require static activation and weight dimensions.") from error
    if (rows != 1 or type(hidden) is not int or type(experts) is not int
            or hidden < 2 or hidden % 2 or experts < 1 or weight_hidden != hidden or type(tile_k) is not int
            or tile_k < 32 or tile_k & (tile_k - 1)):
        raise CodegenError("Invalid FP32 router projection or K tile geometry.")
    inputs = tuple(_bind_group(raw["inputs"], (
        ("activation", (1, hidden), INPUT_ALIGNMENT),
        ("weights", (experts, hidden), INPUT_ALIGNMENT),
    )))
    (result, start, end), = _bind_group(raw["outputs"], (("result", (1, experts), 4),))
    if result["abi"]["storage"] != "workspace":
        raise CodegenError("FP32 router logits require a CHIP workspace result.")
    for binding, read_start, read_end in inputs:
        same_base = (binding["runtime_argument"] == result["runtime_argument"]
                     or binding["abi"]["physical_buffer"] == result["abi"]["physical_buffer"])
        if same_base and start < read_end and read_start < end:
            raise CodegenError("FP32 router logits overlap an input buffer.")
    bindings = (inputs[0][0], inputs[1][0], result)
    pointers = [emit_buffer_pointer(binding["abi"], binding["runtime_argument"]) for binding in bindings]
    rows_per_cta = (4 if bindings[1]["abi"]["scalar_dtype"] == "bfloat16" and hidden % 256 == 0
                    and tile_k == 256 and experts % 4 == 0 else 1)
    return {
        "schema": "flagmega.fp32-router-logits/v1",
        "pointers": pointers,
        "hidden_size": hidden,
        "tile_k": tile_k,
        "masked_k": hidden % tile_k != 0 or hidden % INPUT_ALIGNMENT != 0,
        "rows_per_cta": rows_per_cta,
        "task_partition": {
            "tasks_per_owner": experts // rows_per_cta,
            "owner_extent": experts,
            "task_extent": rows_per_cta,
            "disjoint_writes": True,
        },
    }
