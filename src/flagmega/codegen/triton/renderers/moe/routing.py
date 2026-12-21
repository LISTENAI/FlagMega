# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-tile staged routing over one complete local reduction axis."""

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir import Node, NoneType, TupleType
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting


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
    domain = local_reduction_domain(source["abi"], (axis, ), int(raw["parameters"]["elements_per_program"]))
    if not 0 < domain["capacity"] <= domain["tile"]:
        raise CodegenError("Staged routing implementation requires one complete local reduction tile.")
    if raw["variant"] == "warp" and (domain["rows"] != 1 or attrs["arithmetic"] != "standard"):
        raise CodegenError("Warp routing requires one local row and standard routing arithmetic.")
    if raw["variant"] in ("vector_topk", "router_topk") and (
            domain["rows"] != 1 or domain["capacity"] != domain["tile"] or bias is not None
            or attrs["scoring"] != "softmax" or attrs["arithmetic"] != "standard" or attrs["k"] > 8):
        raise CodegenError("Ascend vector TopK requires one complete, unbiased softmax row and k <= 8.")
    coordinates = list(domain["coordinates"])
    coordinates[axis] = "_fm_selected_offsets"
    return {
        **domain, **router,
        **({"row_task": True} if "task_mapping" in raw["parameters"]
           and raw["variant"] == "local" and source["abi"].get("active_shape_data") else {}),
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
