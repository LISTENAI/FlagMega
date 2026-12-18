# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A closed, typed distributed RMS chain into complete-row GLU staging."""
from collections import Counter
from dataclasses import dataclass, replace
from math import prod

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import SBP, DistributedType, Node, TensorLayout, VectorType, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import ReduceOp, SBPSplit, local_tensor_type

PartialRmsPackedDenseMatMulGlu = get_definition("ftt.partial_rms_packed_dense_matmul_glu")
from flagmega.ir.ops.core import get_definition

RmsPackedDenseMatMulGlu = get_definition("ftt.rms_packed_dense_matmul_glu")
from flagmega.ir.ops.tensors.bitcast import Bitcast


@dataclass(frozen=True)
class CompleteRmsGluMatch:
    glu: str
    raw: str
    scale: str
    bias: str
    norm: str
    stats: str
    partial: bool
    tree_group_size: int
    removed: tuple[str, ...]


def _scalar_geometry(value_type):
    tensor = tensor_of(value_type)
    if tensor.layout != TensorLayout() or not tensor.shape:
        return None
    dtype = tensor.dtype
    scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    lanes = dtype.lane_count if isinstance(dtype, VectorType) else 1
    return scalar, (*tensor.shape[:-1], tensor.shape[-1] * lanes)


def _view(node, nodes):
    if (node.op not in {'distributed.sharded_view', 'distributed.boxing', 'tensors.bitcast'}
            or len(node.inputs) != 1 or has_ops(node.attrs) or not node.effect.is_pure):
        return False
    source = nodes[node.inputs[0]]
    if _scalar_geometry(node.type) != _scalar_geometry(source.type):
        return False
    if node.op in {'distributed.sharded_view', 'distributed.boxing'}:
        return tensor_of(node.type) == tensor_of(source.type)
    if node.op == 'tensors.bitcast':
        return (Bitcast.zero_copy_input_index((source,), node.attrs, node.type) == 0
                and Bitcast.infer_type((source,), node.attrs) == node.type)
    return False


def find_complete_rms_glu_matches(module, *, retain_partial=False):
    nodes = module.node_map
    uses = Counter(key for node in module.nodes for key in node.inputs)
    # Returns/parameter escapes are uses too, including reusable callees.
    uses.update(key for function in module.functions for key in (*function.parameters, *function.outputs))
    matches = []
    for glu in module.nodes:
        if glu.op != 'nn.packed_dense_matmul_glu' or has_ops(glu.attrs):
            continue
        value, removed = nodes[glu.inputs[0]], []
        while _view(value, nodes) and uses[value.id] == 1:
            removed.append(value.id)
            value = nodes[value.inputs[0]]
        norm = value
        if (norm.op not in {'nn.norm_apply', 'ftt.gather_reduce_norm_apply'}
                or len(norm.inputs) != 4 or uses[norm.id] != 1 or has_ops(norm.attrs)
                or norm.attrs['use_mean'] or norm.attrs.get('compute_profile', 'default') != 'default'
                or int(norm.attrs['axis']) not in (-1, 1)):
            continue
        dependencies = list(removed)
        dependencies.append(norm.id)
        match = _resolve_rms_stats_operands(norm, nodes, uses, dependencies)
        if match is None:
            continue
        raw, stats, scale, bias, materialized_type = match

        raw_geometry = _scalar_geometry(raw.type)
        if raw_geometry is None:
            continue
        dtype, shape = raw_geometry
        if (len(shape) != 2 or not all(dim.is_fixed for dim in shape)
                or dtype.value not in {'float32', 'bfloat16'}
                or norm.attrs.get('input_dtype', dtype.value) != dtype.value
                or norm.attrs.get('output_dtype', dtype.value) != 'bfloat16'):
            continue
        raw_base = raw
        while _view(raw_base, nodes):
            raw_base = nodes[raw_base.inputs[0]]
        raw_type = raw_base.type
        if (not isinstance(raw_type, DistributedType) or raw_type.partial is not None
                or raw_type.exclusive is not None):
            continue

        partial = getattr(stats.type, 'partial', None)
        if not _is_rms_statistic(stats, raw_base, nodes, retain_partial):
            continue
        if uses[stats.id] != 1:
            continue
        global_k = shape[-1].fixed_value
        local = local_tensor_type(raw_type)
        if not all(dim.is_fixed for dim in local.shape):
            continue
        group = local.shape[-1].fixed_value
        if isinstance(local.dtype, VectorType):
            group *= local.dtype.lane_count
        owners = 1
        if partial is not None:
            policy = raw_type.axis_policies[-1]
            if (partial.reduce_op is not ReduceOp.SUM or not isinstance(policy, SBPSplit)
                    or not policy.is_contiguous or set(partial.axes) != set(policy.hierarchy_axes)
                    or materialized_type != replace(stats.type, partial=None)):
                continue
            owners = prod(stats.type.placement.hierarchy[axis] for axis in partial.axes)
        if (group <= 0 or group & (group - 1) or owners & (owners - 1)
                or global_k != group * owners):
            continue
        if not (retain_partial and partial is not None):
            dependencies.append(stats.id)
        matches.append(CompleteRmsGluMatch(
            glu.id, raw.id, scale.id, bias.id, norm.id, stats.id, partial is not None, group,
            tuple(dependencies),
        ))
    return tuple(matches)


def _resolve_rms_stats_operands(norm, nodes, uses, dependencies):
    if norm.op == 'nn.norm_apply':
        raw, stats, scale, bias = (nodes[key] for key in norm.inputs)
        materialized_type = stats.type
        if stats.op == 'distributed.boxing':
            if len(stats.inputs) != 1 or uses[stats.id] != 1 or has_ops(stats.attrs):
                return
            dependencies.append(stats.id)
            stats = nodes[stats.inputs[0]]
    else:
        stats, raw, scale, bias = (nodes[key] for key in norm.inputs)
        materialized_type = norm.attrs['materialized_stats_type']
    return raw, stats, scale, bias, materialized_type


def _is_rms_statistic(stats, raw, nodes, retain_partial):
    if has_ops(stats.attrs):
        return False
    if stats.op == 'nn.norm_stats':
        source = nodes[stats.inputs[0]]
        while _view(source, nodes):
            source = nodes[source.inputs[0]]
        return (source.id == raw.id and not stats.attrs['use_mean']
                and stats.attrs['axis'] in (-1, 1)
                and stats.attrs.get('compute_profile', 'default') == 'default'
                and all(stats.attrs.get(name, default) == default for name, default in (
                    ('reduction_order', 'unspecified'), ('reduction_group_size', 1),
                    ('reduction_block_size', None), ('reduction_tree_group_size', None),
                    ('reduction_group_seed_index', 0))))
    if (retain_partial and stats.op == 'builtin.get_item' and stats.attrs['index'] == 1
            and raw.op == 'builtin.get_item' and raw.attrs['index'] == 0
            and stats.inputs == raw.inputs):
        producer = nodes[stats.inputs[0]]
        return (producer.op == 'ftt.matmul_norm_stats' and not has_ops(producer.attrs)
                and not producer.attrs['use_mean'] and producer.attrs['axis'] in (-1, 1))
    return False


def fuse_rms_packed_dense_glu(module, *, partial_group_size=None, retain_partial=False, admit=None):
    """Run after vector-contract lowering, before TIR/physical planning."""
    if partial_group_size is not None and (
        type(partial_group_size) is not int or partial_group_size <= 0
        or partial_group_size & (partial_group_size - 1)
    ):
        raise IRSchemaError('RMS/GLU fusion requires a positive power-of-two partial group contract.')
    verify_module(module)
    if module.dialect == "semantic_tir" or any(
        key in module.metadata for key in ("buffer_plan", "function_memory_placement")
    ):
        raise IRVerificationError("RMS/GLU fusion must resume before TIR and PlanFunctionMemory.", stage=module.stage)
    matches = find_complete_rms_glu_matches(module, retain_partial=retain_partial)
    if not matches:
        return module
    if any('bufferization.memory_space' in node.metadata for node in module.nodes):
        raise IRVerificationError('RMS/GLU fusion cannot retain late memory placement metadata.', stage=module.stage)
    nodes = module.node_map
    replacements, insertions, removed = {}, {}, set()
    occupied = set(nodes)

    def create(op, arguments, attrs, stem):
        name, ordinal = stem, 0
        while name in occupied:
            ordinal += 1
            name = f'{stem}.{ordinal}'
        prepared = get_definition(op).prepare(arguments, attrs)
        value = Node(name, op, tuple(arg.id for arg in arguments), prepared.result_type,
                     effect=prepared.effect, attrs=prepared.attrs,
                     metadata={'introduced_by': 'FuseRmsPackedDenseGlu'})
        occupied.add(name)
        return value

    for match in matches:
        glu, norm = nodes[match.glu], nodes[match.norm]
        partial = nodes[match.stats] if retain_partial and match.partial else None
        if admit is not None and not admit(glu, norm, partial):
            continue
        added, operands = [], []
        _adapt_rms_glu_inputs(match, nodes, create, glu, added, operands)
        if len(operands) != 3:
            continue
        operands.extend(nodes[key] for key in glu.inputs[1:])
        definition = RmsPackedDenseMatMulGlu
        if partial is not None:
            definition = PartialRmsPackedDenseMatMulGlu
            operands.append(partial)
        k = tensor_of(operands[0].type).shape[-1].fixed_value
        attrs = {**glu.attrs, 'epsilon': norm.attrs['epsilon'],
                 'norm_tree_group_size': match.tree_group_size,
                 'norm_partial_group_size': partial_group_size or min(32, k // match.tree_group_size),
                 'norm_math_mode': norm.attrs.get('math_mode', 'fast'),
                 'round_before_scale': (norm.attrs.get('round_before_scale', False)
                                        and tensor_of(operands[0].type).dtype.value == 'bfloat16')}
        try:
            prepared = definition.prepare(operands, attrs)
        except IRSchemaError:
            continue
        if prepared.result_type != glu.type:
            continue
        replacements[glu.id] = replace(glu, op=definition.op_name,
            inputs=tuple(v.id for v in operands), attrs=prepared.attrs, effect=prepared.effect,
            metadata={**glu.metadata, 'introduced_by':
                      'FuseRmsPackedDenseGlu' if partial is None else 'FusePartialRmsPackedDenseMatMulGlu'})
        insertions[glu.id] = added
        removed.update(match.removed)
    if not replacements:
        return module
    invalid = {p.id for p in module.selection_points if p.owner in removed or p.owner in replacements}
    rewritten = []
    for node in module.nodes:
        if node.id in removed:
            continue
        rewritten.extend(insertions.get(node.id, ()))
        rewritten.append(replacements.get(node.id, node))
    return verify_module(replace(module, nodes=tuple(rewritten),
        selection_points=tuple(p for p in module.selection_points if p.id not in invalid),
        selections=tuple(s for s in module.selections if s.point_id not in invalid)))


def _adapt_rms_glu_inputs(match, nodes, create, glu, added, operands):
    for role, key in (('raw', match.raw), ('scale', match.scale), ('bias', match.bias)):
        value = nodes[key]
        if (
            not isinstance(value.type, DistributedType)
            or value.type.partial is not None
            or value.type.exclusive is not None
        ):
            break
        broad = replace(value.type, axis_policies=(SBP.broadcast(),) * tensor_of(value.type).rank)
        if broad != value.type:
            value = create(
                "distributed.sharded_view", (value,), {"new_type": broad}, f"{glu.id}.rms_{role}.broadcast"
            )
            added.append(value)
        dtype = tensor_of(value.type).dtype
        if isinstance(dtype, VectorType):
            value = create('tensors.bitcast', (value,), {'dtype': dtype.elem_type}, f'{glu.id}.rms_{role}.scalar')
            added.append(value)
        operands.append(value)


__all__ = ['CompleteRmsGluMatch', 'find_complete_rms_glu_matches', 'fuse_rms_packed_dense_glu']
