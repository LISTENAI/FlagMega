# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical binding and SM120 lowering of the decode-one router projection."""

import triton
import triton.language as tl
from triton.language.extra.cuda import num_warps

from flagmega.codegen.triton.layout.physical_access import emit_buffer_pointer
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.moe.fp32_router_logits import INPUT_ALIGNMENT, Fp32RouterLogits


_INPUT_ALIGNMENT = tl.constexpr(INPUT_ALIGNMENT)


@triton.jit
def router_row_k256(activation, weights, result, K: tl.constexpr, BLOCK_K: tl.constexpr,
                    MASKED_K: tl.constexpr = False):
    tl.static_assert(num_warps() == 4, "FP32 router logits require a four-warp reduction")
    expert = tl.program_id(0)
    activation = tl.multiple_of(activation, _INPUT_ALIGNMENT)
    if K % _INPUT_ALIGNMENT == 0:
        weights = tl.multiple_of(weights, _INPUT_ALIGNMENT)
    weights_row = weights + expert.to(tl.int64) * K
    lane_k = tl.arange(0, BLOCK_K)
    accumulator = tl.full((), 0.0, tl.float32)
    for start in tl.range(0, K, BLOCK_K):
        if MASKED_K:
            mask = (start + lane_k) < K
            x = tl.load(activation + start + lane_k, mask, other=0.0)
            w = tl.load(weights_row + start + lane_k, mask, other=0.0)
        else:
            x = tl.load(activation + start + lane_k)
            w = tl.load(weights_row + start + lane_k)
        # An explicit non-FTZ, non-contractible round-to-nearest multiply
        # preserves the old store/reload boundary, including subnormals.
        products = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, w], dtype=tl.float32, is_pure=True, pack=1,
        )
        accumulator += tl.sum(products, axis=0)
    tl.store(result + expert, accumulator)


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
                or abi["scalar_dtype"] != "float32" or abi["scalar_itemsize"] != 4
                or abi["scalar_lane_count"] != 1 or abi["scalar_lane_shape"]
                or abi["owner_count"] != 1 or abi.get("placement_owner_count", 1) != 1
                or abi["component_stride_scalar_elements"] or abi.get("pool_scope_stride_bytes", 0)
                or abi["memory_sharing_scope"] != "chip"
                or "view_byte_offset" in abi or binding.get("address_arguments")
                or proven_alignment < alignment or proven_alignment % alignment
                or offset < 0 or offset % alignment):
            raise CodegenError(f"Invalid FP32 router physical ABI for {name!r}.")
        yield binding, offset, offset + shape[0] * shape[1] * 4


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
    return {
        "schema": "flagmega.fp32-router-logits/v1",
        "pointers": pointers,
        "hidden_size": hidden,
        "tile_k": tile_k,
        "masked_k": hidden % tile_k != 0 or hidden % INPUT_ALIGNMENT != 0,
        "task_partition": {
            "tasks_per_owner": experts,
            "owner_extent": experts,
            "task_extent": parameters["tile_n"],
            "disjoint_writes": True,
        },
    }
