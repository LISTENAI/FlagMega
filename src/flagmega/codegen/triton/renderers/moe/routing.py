# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-tile staged routing over one complete local reduction axis."""

from collections.abc import Mapping

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.codegen.triton.layout.single_owner import corex_staged_routing_recipe
from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import Node, NoneType, TupleType
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def routing_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _parameter, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    fused = raw["variant"] == "router_topk"
    values = _buffer(raw, "outputs", "result_0")
    indices = _buffer(raw, "outputs", "result_1")
    result_type = TupleType((_tensor_type(values["abi"]), _tensor_type(indices["abi"])))
    router = {}
    if fused:
        value = _buffer(raw, "inputs", "value")
        weight = _buffer(raw, "inputs", "weight")
        source = _buffer(raw, "workspaces", "router_logits")
        flags = _buffer(raw, "workspaces", "router_flags")
        args = tuple(Node(name, "builtin.var", (), _tensor_type(binding["abi"]))
                     for name, binding in (("value", value), ("weight", weight)))
        fused_attrs = RouterStagedTopK.normalize_attrs(raw["semantic_attrs"])
        attrs = StagedRouting.normalize_attrs(fused_attrs["routing"])
        inferred = RouterStagedTopK.infer_type(args, fused_attrs)
        bias = None
        width, hidden = weight["abi"]["local_capacity_shape"]
        tile_n = int(raw["parameters"]["router_tile_n"])
        block_k = int(raw["parameters"]["router_block_k"])
        stream_ordered = raw["parameters"].get("router_stream_ordered", False)
        if (width != raw["parameters"]["elements_per_program"]
                or hidden != raw["parameters"].get("router_k", hidden)
                or min(tile_n, block_k) < 1 or tile_n & (tile_n - 1) or block_k & (block_k - 1)
                or width % (tile_n * (2 if stream_ordered else 1)) or hidden % block_k
                or tuple(source["abi"]["local_capacity_shape"]) != (1, width)
                or tuple(flags["abi"]["local_capacity_shape"]) != (width,)):
            raise CodegenError("Fused router workspaces or projection tile differ from the validated schedule.")
        if stream_ordered:
            # Widen the output tile without changing the FP32 reduction tree.
            tile_n *= 2
        router = {
            "activation": _pointer(value), "weight": _pointer(weight), "flags": _pointer(flags),
            "activation_offset": emit_local_scalar_offset(value["abi"], ("0", "_fm_router_cols")),
            "activation_row_offset": emit_local_scalar_offset(value["abi"], ("0", "_fm_router_lanes")),
            "weight_offset": emit_local_scalar_offset(
                weight["abi"], ("_fm_router_rows[:, None]", "_fm_router_cols[None, :]")
            ),
            "flags_offset": emit_local_scalar_offset(flags["abi"], ("_fm_offsets",)),
            "epoch_offset": emit_local_scalar_offset(flags["abi"], (f"_fm_router_pid * {tile_n}",)),
            "block_flags_offset": emit_local_scalar_offset(flags["abi"], ("_fm_router_rows",)),
            "logits_tile_offset": emit_local_scalar_offset(source["abi"], ("0", "_fm_router_rows")),
            "router_tile_n": tile_n, "router_block_k": block_k, "router_k": hidden,
            **({
                "phased_whole_head": True,
                "phase_launches": (("project", width // tile_n, 4), ("core", 1, 4)),
            } if stream_ordered else {}),
        }
    else:
        source = _buffer(raw, "inputs", "value")
        bias = _buffer(raw, "inputs", "bias") if _parameter(raw, "inputs", "bias").get("buffers") else None
        attrs = StagedRouting.normalize_attrs(raw["semantic_attrs"])
        source_type = _tensor_type(source["abi"])
        bias_node = (Node("bias", "builtin.none", (), NoneType()) if bias is None
                     else Node("bias", "builtin.var", (), _tensor_type(bias["abi"])))
        inferred = StagedRouting.infer_type((Node("source", "builtin.var", (), source_type), bias_node), attrs)
    if inferred != result_type:
        raise CodegenError("Routing tuple buffers disagree with the inferred materialized-axis contract.")
    axis = len(source["abi"]["local_capacity_shape"]) - 1
    domain = local_reduction_domain(source["abi"], (axis, ), int(raw["parameters"]["elements_per_program"]),
                                    dynamic_rows=raw.get("corex_dynamic", False))
    if not 0 < domain["capacity"] <= domain["tile"]:
        raise CodegenError("Staged routing implementation requires one complete local reduction tile.")
    if raw["variant"] == "warp" and (domain["rows"] != 1 or attrs["arithmetic"] != "standard"):
        raise CodegenError("Warp routing requires one local row and standard routing arithmetic.")
    if raw["variant"] in ("vector_topk", "router_topk") and (
            domain["rows"] != 1 or domain["capacity"] != domain["tile"] or bias is not None
            or attrs["scoring"] != "softmax" or attrs["arithmetic"] != "standard" or attrs["k"] > 8):
        raise CodegenError("Ascend vector TopK requires one complete, unbiased softmax row and k <= 8.")
    corex_fields = (
        _validate_corex_staged_routing_tiles(raw, source, bias, values, indices, result_type, attrs)
        if "corex_staged_routing_tiles" in raw["parameters"]
        else {}
    )
    coordinates = list(domain["coordinates"])
    coordinates[axis] = "_fm_selected_offsets"
    return {
        **domain, **router,
        "reuse_unbiased_score": raw["parameters"].get("reuse_unbiased_score", False),
        **({"row_task": True} if "task_mapping" in raw["parameters"]
           and raw["variant"] == "local" and (
               source["abi"].get("active_shape_data") or raw["parameters"].get("verify_row_task")
           ) else {}),
        **corex_fields,
        "k": attrs["k"], "scoring": attrs["scoring"], "normalize": attrs["normalize"],
        "scaling": repr(float(attrs["scaling"])),
        "arithmetic": attrs["arithmetic"],
        "score_groups": domain["tile"] // 8,
        "score_group_steps": (domain["tile"] // 8).bit_length() - 1,
        "has_bias": bias is not None,
        "selected_tile": 1 << (attrs["k"] - 1).bit_length(),
        "source": _pointer(source), "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
        "bias": _pointer(bias) if bias is not None else None,
        # The bias is one entry per expert: address it by the reduction-axis
        # coordinate alone, independent of the row loop.
        "bias_offset": None if bias is None else emit_local_scalar_offset(
            bias["abi"], (domain["coordinates"][axis], )),
        "values_pointer": _pointer(values), "indices_pointer": _pointer(indices),
        "values_offset": emit_local_scalar_offset(values["abi"], coordinates),
        "indices_offset": emit_local_scalar_offset(indices["abi"], coordinates),
        "values_active": _canonical_writer_active(values["abi"]),
        "indices_active": _canonical_writer_active(indices["abi"]),
    }


def _validate_corex_staged_routing_tiles(raw, source, bias, values, indices, result_type, attrs):
    task_mapping = raw["parameters"].get("task_mapping")
    source_abi = source["abi"]
    values_abi = values["abi"]
    indices_abi = indices["abi"]
    abis = [source_abi, values_abi, indices_abi]
    if bias is not None:
        abis.append(bias["abi"])
    source_physical = source_abi.get("physical_buffer")
    values_physical = values_abi.get("physical_buffer")
    indices_physical = indices_abi.get("physical_buffer")
    bias_physical = None if bias is None else bias["abi"].get("physical_buffer")
    if (
        raw.get("platform") != "iluvatar"
        or raw.get("variant") != "local"
        or raw["parameters"].get("corex_staged_routing_tiles") is not True
        or not source_abi.get("active_shape_data")
        or not values_abi.get("active_shape_data")
        or not indices_abi.get("active_shape_data")
        or any(
            abi.get("owner_count") != 1
            or int(abi.get("pool_scope_stride_bytes", 0)) != 0
            or not isinstance(abi.get("physical_buffer"), str)
            or not abi.get("physical_buffer")
            for abi in abis
        )
        or values_physical == indices_physical
        or values_physical in (source_physical, bias_physical)
        or indices_physical in (source_physical, bias_physical)
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX staged_routing tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX staged_routing tiles require a complete ordinary task mapping.") from error
    source_type = _tensor_type(source_abi)
    bias_type = NoneType() if bias is None else _tensor_type(bias["abi"])
    expected = corex_staged_routing_recipe(source_type, bias_type, result_type, attrs)
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != 1
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX staged_routing tiles require a complete ordinary task mapping.")
    return {
        "row_task": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }
