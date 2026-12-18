# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage private projection input normalization in the QKV consumer."""

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import DistributedType, VectorType, boxing_crossing_chip_axes, local_tensor_type, sharded_view_error
from flagmega.ir.ops.core import get_definition

RMSPackedQKVParallelLinear = get_definition("ftt.rms_packed_qkv_parallel_linear")
from flagmega.passes.core.constants import ConstantPhase, constant_phase, freeze_constant_islands, thaw_constant_islands
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.passes.tir.analysis.norm_consumer import _constant_splat_value
from flagmega.rules.core import RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import _users


def fuse_rms_packed_qkv(module, *, local_k_tiles):
    if not any(node.op == "ftt.packed_qkv_parallel_linear" for node in module.nodes):
        return module
    rule = RewriteRule("FuseRMSPackedQKV", lambda node, _: node.op == "ftt.packed_qkv_parallel_linear",
                       lambda node, ir: _rewrite(node, ir, local_k_tiles), root_ops=("ftt.packed_qkv_parallel_linear",))
    frozen = constant_phase(module) == ConstantPhase.FROZEN
    open_module = thaw_constant_islands(module) if frozen else module
    rewritten = DataflowPass("FuseRMSPackedQKV", (rule,), rewrite_constants=False).run(open_module)
    if rewritten == open_module:
        return module
    uses = _users(rewritten)
    views = {}
    for consumer in rewritten.nodes:
        if consumer.op != RMSPackedQKVParallelLinear.op_name:
            continue
        source = rewritten.node_map[consumer.inputs[0]]
        if source.op != "distributed.boxing" or uses[source.id] != (consumer.id,):
            continue
        backing = rewritten.node_map[source.inputs[0]]
        if (isinstance(backing.type, DistributedType) and isinstance(source.type, DistributedType)
                and backing.type.exclusive is None and source.type.exclusive is None
                and not boxing_crossing_chip_axes(backing.type, source.type)
                and sharded_view_error(backing.type, source.type) is None):
            # Bufferize can preserve a canonical same-chip backing. It also
            # carries the producer's publication requirement through this view.
            metadata = dict(source.metadata)
            metadata.pop("bufferization.memory_space", None)
            views[source.id] = replace(source, op="distributed.sharded_view",
                                       metadata={**metadata, "realization": "sharded_view"})
    if views:
        rewritten = replace(rewritten, nodes=tuple(views.get(node.id, node) for node in rewritten.nodes))
    return freeze_constant_islands(rewritten) if frozen else rewritten


def _rewrite(node, module, local_k_tiles):
    users = _users(module)
    norm = module.node_map[node.inputs[0]]
    removed = []
    if norm.op == "tensors.bitcast" and users[norm.id] == (node.id,):
        removed.append(norm.id)
        norm = module.node_map[norm.inputs[0]]
    if (norm.op not in {"nn.norm_apply", "ftt.gather_reduce_norm_apply"}
            or users[norm.id] != (removed[-1] if removed else node.id,)
            or norm.attrs.get("use_mean") or int(norm.attrs["axis"]) % 2 != 1
            or norm.attrs.get("input_dtype") not in (None, "bfloat16")
            or norm.attrs.get("output_dtype") not in (None, "bfloat16")
            or norm.attrs.get("math_mode", "fast") != "fast"
            or norm.attrs.get("compute_profile", "default") != "default"):
        return node
    raw, stats, scale, bias = norm.inputs
    if norm.op == "ftt.gather_reduce_norm_apply":
        stats, raw = raw, stats
    raw_type = module.node_map[raw].type
    if not isinstance(raw_type, DistributedType):
        return node
    tile = local_tensor_type(raw_type)
    lanes = tile.dtype.lane_count if isinstance(tile.dtype, VectorType) else 1
    if tile.rank != 2 or not tile.shape[-1].is_fixed or tile.shape[-1].fixed_value * lanes not in local_k_tiles:
        return node
    if _constant_splat_value(module.node_map[bias], module) != 0.0:
        return node
    if len(users[node.id]) != 1 or module.node_map.get(users[node.id][0], node).op != "ftt.packed_qkv_cache_front":
        return node
    inputs = tuple(module.node_map[key] for key in (raw, *node.inputs[1:], scale, stats))
    attrs = {**node.attrs, "epsilon": norm.attrs["epsilon"], "round_before_scale": norm.attrs["round_before_scale"]}
    try:
        prepared = RMSPackedQKVParallelLinear.prepare(inputs, attrs)
    except (IRSchemaError, TypeError, ValueError):
        return node
    if prepared.result_type != node.type:
        return node
    return RewriteResult(
        replace(node, op=RMSPackedQKVParallelLinear.op_name, inputs=tuple(v.id for v in inputs), attrs=prepared.attrs),
        removed_ids=(*removed, norm.id),
    )
