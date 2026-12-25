# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Named expert operands and scalar/vector local coordinate domains."""

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_triton_scalar_type,
)
from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_token_rows
from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir import (
    DistributedType,
    DType,
    Node,
    Placement,
    TensorLayout,
    VectorType,
    is_fully_replicated,
    local_shard_descriptor,
)
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

COREX_EXPERT_OPS = frozenset({"nn.sparse_experts_gate_up", "nn.sparse_experts_down"})
COREX_EXPERT_OUTPUT_TILE = 32
COREX_ROUTE_OPS = frozenset({"nn.sparse_experts_dispatch", "nn.sparse_experts_weighted_sum"})
ROUTE_TILE = 128


def corex_expert_task_recipe(op, attrs, parameters, activation, ids, result):
    """Recognize the complete, unfused W4A16 route slot."""
    if (op not in COREX_EXPERT_OPS or attrs.get("weight_encoding") != "Q4_0"
            or attrs.get("activation_quantization") != "none"
            or (parameters.get("block_n"), parameters.get("block_k")) != (8, 128)):
        return None
    owner = Placement((1,), "x", "b")
    if any(not isinstance(value, DistributedType) or value.placement != owner or not is_fully_replicated(value)
           for value in (activation, ids, result)):
        return None
    activation, ids, result = (value.tensor for value in (activation, ids, result))
    up = op == "nn.sparse_experts_gate_up"
    k, n = (2048, 512) if up else (512, 2048)
    if (activation.rank != 3 or ids.rank != 2 or result.rank != 3
            or activation.dtype != DType.BFLOAT16 or ids.dtype != DType.INT64
            or result.dtype != (DType.BFLOAT16 if up else DType.FLOAT32)):
        return None
    tokens, routes, features = activation.shape
    if (routes.value not in (1, 8) or features.value != k or result.shape[:2] != (tokens, routes)
            or result.shape[2].value != n or ids.shape != (tokens, routes)
            or tokens.minimum is None or tokens.maximum is None or not 1 <= tokens.minimum <= tokens.maximum <= 2048):
        return None
    work = (tokens.fixed_value if tokens.is_fixed else tokens) * routes.fixed_value * n
    return TaskLaunchRecipe(work, COREX_EXPERT_OUTPUT_TILE, "ordinary")


def corex_route_task_recipe(op, attrs, source, routing, result):
    """Recognize full route transport and count output scalar lanes."""
    if op not in COREX_ROUTE_OPS or not all(corex_complete_view(value) for value in (source, routing, result)):
        return None
    source, routing, result = (value.tensor for value in (source, routing, result))
    if routing.rank != 2 or any(value.layout != TensorLayout() for value in (source, routing, result)):
        return None
    tokens, routes = routing.shape
    if not corex_token_rows(tokens) or routes.value not in (1, 8):
        return None
    if op == "nn.sparse_experts_dispatch":
        if (source.dtype != DType.BFLOAT16 or routing.dtype != DType.INT64 or result.dtype != DType.BFLOAT16
                or source.rank != 2 or source.shape[0] != tokens or source.shape[1].value != 2048
                or result.rank != 3 or result.shape[:2] != (tokens, routes) or result.shape[2].value != 2048):
            return None
        scalars_per_row = routes.fixed_value * 2048
    else:
        if (attrs.get("round_weighted_output", False) is not False
                or source.dtype != DType.FLOAT32 or routing.dtype != DType.FLOAT32
                or source.rank != 3 or source.shape[:2] != (tokens, routes) or source.shape[2].value != 2048
                or result.rank != 2 or result.shape[0] != tokens):
            return None
        if not ((result.dtype == DType.BFLOAT16 and result.shape[1].value == 2048)
                or (result.dtype == VectorType(DType.BFLOAT16, (8,)) and result.shape[1].value == 256)):
            return None
        scalars_per_row = 2048
    rows = tokens.fixed_value if tokens.is_fixed else tokens
    return TaskLaunchRecipe(rows * scalars_per_row, ROUTE_TILE, "ordinary")


def last_axis_offset(abi, prefix, scalar):
    lane_count = int(abi["scalar_lane_count"])
    coordinate = scalar if lane_count == 1 else f"(({scalar}) // {lane_count})"
    lane = None if lane_count == 1 else f"(({scalar}) % {lane_count})"
    return emit_local_scalar_offset(abi, (*prefix, coordinate), lane_coordinate=lane)


def _axis_capacity_is_active(value_type, axis, capacity):
    if isinstance(value_type, DistributedType):
        coordinates = tuple(f"owner_{index}" for index in range(value_type.placement.rank))
        extent = local_shard_descriptor(value_type, coordinates).active_shape[axis]
    else:
        extent = value_type.shape[axis]
    return extent.is_fixed and extent.fixed_value == capacity


def _corex_expert_launch(raw, activation_type, routes, activation, output, operands, full_routes):
    from flagmega.codegen.triton.renderers.common import dense_token_abi

    if "task_mapping" not in raw["parameters"]:
        return {}
    recipe = corex_expert_task_recipe(
        raw["semantic_op"], raw["semantic_attrs"], raw["parameters"], activation_type,
        _tensor_type(routes), _tensor_type(output),
    )
    if raw.get("platform") != "iluvatar" or raw["variant"] != "simt" or recipe is None or not full_routes:
        raise CodegenError("CoreX expert output tiles require complete independent Q4_0 route slots.")
    weights = (binding["abi"] for name, binding in operands.items() if name.endswith("_weight"))
    for abi in (activation, routes, output, *weights):
        dense_token_abi(abi, abi["scalar_dtype"])
    return {
        "independent_output_tile": COREX_EXPERT_OUTPUT_TILE,
        "task_launch_recipe": recipe.to_data(),
        "requires_task_launch": True,
    }


def stage_context(raw, definition, weight_parameter, *, partitioned=False):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    operands = {parameter.name: _buffer(raw, "inputs", parameter.name) for parameter in definition.input_parameters}
    inputs = tuple(
        Node(parameter.name, "builtin.var", (), _tensor_type(operands[parameter.name]["abi"]))
        for parameter in definition.input_parameters)
    result = _buffer(raw, "outputs", "result")
    attrs = raw["semantic_attrs"]
    if definition.prepare(inputs, attrs).result_type != _tensor_type(result["abi"]):
        raise CodegenError("Sparse expert result ABI disagrees with its typed sharding and rounding contract.")
    if raw.get("variant") in {"wgmma", "cooperative_wgmma", "complete_k_wgmma"}:
        from flagmega.codegen.triton.renderers.moe.mma import supports_block_fp8_wgmma
        if (not supports_block_fp8_wgmma(raw["semantic_op"], {
                parameter.name: value.type
                for parameter, value in zip(definition.input_parameters, inputs, strict=True)
        }, attrs) or raw["parameters"]["block_n"] != 64 or raw["parameters"]["block_k"] != 128):
            raise CodegenError("Expert WGMMA requires BF16/FP8, complete K, UE8M0 and 128x128 block scales.")
    activation = operands[definition.input_parameters[0].name]["abi"]
    weight = operands[weight_parameter]["abi"]
    output = result["abi"]
    token_axis = 1 if partitioned else 0
    weight_n_axis = 2 if partitioned else 1
    weight_k_axis = 3 if partitioned else 2
    scalar_n = int(output["local_capacity_shape"][-1]) * int(output["scalar_lane_count"])
    scalar_k = int(activation["local_capacity_shape"][-1]) * int(activation["scalar_lane_count"])
    encoding = attrs.get("weight_encoding")
    weight_k = scalar_k
    if encoding is not None:
        elements = block_elements(encoding)
        if (partitioned or raw["variant"] != "simt" or scalar_k % elements
                or any(tuple(binding["abi"]["scalar_storage_strides"])[-1] != 1
                       for name, binding in operands.items() if name.endswith("_weight"))):
            raise CodegenError("Native sparse experts require SIMT, complete rows and contiguous packed bytes.")
        weight_k = scalar_k // elements * BLOCK_BYTES[encoding]
    if tuple(weight["local_capacity_shape"][-2:]) != (scalar_n, weight_k):
        raise CodegenError("Sparse expert local scalar N/K extents disagree with the weight ABI.")
    block_n, block_k = (int(raw["parameters"][name]) for name in ("block_n", "block_k"))
    weight_block_n = int(attrs["weight_block_n"])
    weight_block_k = int(attrs["weight_block_k"])
    if any(value <= 0 or value & (value - 1) for value in (block_n, block_k, weight_block_n, weight_block_k)):
        raise CodegenError("Sparse expert tiles must be positive powers of two.")
    routes_abi = operands["router_expert_ids"]["abi"]
    routes = int(routes_abi["local_capacity_shape"][1])
    # The loop already bounds capacity. Repeating that bound in its loads
    # retains redundant predicates through software-pipeline prologues.
    full_routes = _axis_capacity_is_active(_tensor_type(routes_abi), 1, routes)
    # A weight block scale is a per-K-group contract, and the K tile is an
    # independent tuning parameter. One scalar group index per tile is only
    # equivalent while a tile stays inside a single group; once a tile spans
    # several groups every K lane needs its own group, both for the weight
    # scale and for the activation quantization the scale was computed against.
    groups_per_tile = block_k // weight_block_k if block_k > weight_block_k else 1
    scale_offsets = {}
    block_scale_loads = {}
    for name, binding in operands.items():
        if not name.endswith("_scale"):
            continue
        scale_rank = len(binding["abi"]["local_capacity_shape"])
        if scale_rank == 2:
            scale_offsets[name] = emit_local_scalar_offset(binding["abi"], ("_fm_expert", "0"))
        elif scale_rank == 3 or (partitioned and scale_rank == 4):
            # Weights are compact owner slices; their scales are broadcast
            # global tables. Recover the logical weight coordinates before
            # selecting a scale block, including split-N and split-K owners.
            coordinates = (("_fm_expert", "_fm_n[:, None]", "_fm_k[None, :]")
                           if groups_per_tile > 1 else
                           ("_fm_expert", "_fm_n", "_fm_k_start"))
            if partitioned:
                coordinates = (coordinates[0], "_fm_partition", *coordinates[1:])
            logical_row = emit_logical_coordinate(weight, weight_n_axis, coordinates)
            logical_column = emit_logical_coordinate(weight, weight_k_axis, coordinates)
            row = f"({logical_row} // {weight_block_n})"
            column = f"({logical_column} // {weight_block_k})"
            scale_coordinates = ("_fm_expert", row, column)
            if partitioned:
                logical_partition = emit_logical_coordinate(weight, 1, coordinates)
                scale_coordinates = ("_fm_expert", logical_partition, row, column)
            scale_offset = emit_local_scalar_offset(binding["abi"], scale_coordinates)
            # Either form multiplies an (N, K) weight tile, so the per-tile
            # column keeps the trailing broadcast the per-lane form has already.
            block_scale_loads[name] = (
                f"tl.load({_pointer(binding)} + ({scale_offset}), mask={{group_mask}}, other=1)"
                if groups_per_tile > 1
                else f"tl.load({_pointer(binding)} + ({scale_offset}), mask={{slot_active}}, other=1)[:, None]"
            )
        else:
            raise CodegenError(f"Sparse expert scale {name!r} must have rank 2 or 3.")
    if raw.get("platform") == "ascend" and (block_scale_loads or weight["scalar_dtype"] == "float8_e4m3fn"):
        raise CodegenError(
            "Ascend sparse expert SIMT projections require materialized floating-point weights and scales."
        )
    context = {
        "pointers": {name: _pointer(binding)
                     for name, binding in operands.items()},
        "result": _pointer(result),
        "attrs": attrs,
        "output_dtype": emit_triton_scalar_type(output["scalar_dtype"]),
        "activation_dtype": emit_triton_scalar_type(activation["scalar_dtype"]),
        "block_n": block_n,
        "block_k": block_k,
        "tokens": (emit_active_extent(output, token_axis)
                   if raw.get("corex_dynamic") and not partitioned and attrs.get("weight_encoding") == "Q4_0"
                   else int(output["local_capacity_shape"][token_axis])),
        "routes": routes,
        "scalar_n": scalar_n,
        "scalar_k": scalar_k,
        "token_active": f"(_fm_token < ({emit_active_extent(output, token_axis)}))",
        "route_active": "True" if full_routes else f"(_fm_route < ({emit_active_extent(routes_abi, 1)}))",
        "n_active": f"(_fm_n < (({emit_active_extent(output, len(output['local_capacity_shape']) - 1)}) * "
        f"{output['scalar_lane_count']}))",
        "k_active": f"(_fm_k < (({emit_active_extent(activation, len(activation['local_capacity_shape']) - 1)}) * "
        f"{activation['scalar_lane_count']}))",
        "writer_active": _canonical_writer_active(output),
        "expert_offset": emit_local_scalar_offset(operands["router_expert_ids"]["abi"], ("_fm_token", "_fm_route")),
        "scale_offsets": scale_offsets,
        "block_scale_loads": block_scale_loads,
        "weight_encoding": encoding,
        "weight_block_k": weight_block_k,
        "groups_per_tile": groups_per_tile,
    }
    context.update(_corex_expert_launch(raw, inputs[0].type, routes_abi, activation, output, operands, full_routes))
    if partitioned:
        context["partitions"] = int(output["local_capacity_shape"][0])
        context["token_active"] += f" & (_fm_partition < ({emit_active_extent(output, 0)}))"
    context["slot_active"] = (context["token_active"] if full_routes else
                              f"({context['token_active']}) & ({context['route_active']})")
    context["scale_loads"] = {
        name: (f"tl.full((), {binding['float32_splat']!r}, tl.float32)" if "float32_splat" in binding else
               (f"tl.load({_pointer(binding)} + ({context['scale_offsets'][name]}), "
                f"mask={context['slot_active']}, other=1)" if name in context["scale_offsets"] else
                "tl.full((), 1.0, tl.float32)"))
        for name, binding in operands.items()
        if name.endswith("_scale")
    }
    # A per-lane group index reads one scale per (N, K) weight element, so its
    # predicate is the weight tile's, not the scalar slot's.
    group_mask = "_fm_n_mask[:, None] & _fm_k_mask[None, :]" if groups_per_tile > 1 else context["slot_active"]
    context["block_scale_loads"] = {
        name: expression.replace(
            "{slot_active}",
            "_fm_n_mask"
            if raw.get("variant") in {"wgmma", "cooperative_wgmma", "complete_k_wgmma"}
            else context["slot_active"],
        ).replace("{group_mask}", group_mask)
        for name, expression in context["block_scale_loads"].items()
    }
    # div_rn is lowered as an explicit correctly-rounded operation, so even
    # a literal one can retain expensive device division. This identity is
    # exact (including signed zero); other constants keep the original divide.
    context["unit_scales"] = {
        name: binding.get("float32_splat") == 1.0
        for name, binding in operands.items()
        if name.endswith("_scale")
    }
    if raw.get("variant") == "ordered_mma" and any(
            not context["unit_scales"][name] for name in context["unit_scales"] if name.endswith("input_scale")):
        raise CodegenError("Ordered BF16 expert MMA requires constant unit input scales.")
    return context, operands, result
