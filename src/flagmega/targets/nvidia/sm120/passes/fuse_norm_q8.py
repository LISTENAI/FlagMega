# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse single-owner BF16 RMS normalization into Q8_1 preparation."""

from dataclasses import replace
from math import copysign

from flagmega.dialects.quantized.iq4_xs_q8_1.ops.norm_q8_types import activation_geometry, complete_operands, stats_type
from flagmega.errors import IRSchemaError
from flagmega.ir import verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.pack import Pack
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.rules.neutral.helpers.utility import _SPLAT_PRESERVING_VIEWS, _is_zero_splat, _users, make_node
from flagmega.rules.rewriter import _remove_unused

ADD_NORM_STATS = frozenset({"ftt.add_norm_stats"})
GET_ITEM = frozenset({"builtin.get_item", "tensors.get_item"})


SM120_TUNED_WIDTH = 5120
WIDTH = SM120_TUNED_WIDTH
SUPPORTED_ROWS = range(1, 7)


def activation_rows(ir_type):
    geometry = activation_geometry(ir_type)
    if geometry is None or geometry[1] != SM120_TUNED_WIDTH or geometry[0] not in SUPPORTED_ROWS:
        return None
    return geometry[0]


def _positive_zero_bias(node, module):
    if not _is_zero_splat(node, module):
        return False
    nodes = module.node_map
    while node.op in _SPLAT_PRESERVING_VIEWS:
        node = nodes[node.inputs[0]]
    if node.op == "builtin.const_asset":
        recipe = next(recipe for recipe in module.constant_recipes if recipe.id == node.attrs["recipe"])
        node = recipe.node_map[node.attrs["output"]]
        while node.op in _SPLAT_PRESERVING_VIEWS:
            node = recipe.node_map[node.inputs[0]]
    return copysign(1.0, float(node.attrs["value"])) > 0


def _residual_combine(value, stats, users, nodes, positions, norm):
    if (value.op not in GET_ITEM or stats.op not in GET_ITEM
            or value.attrs["index"] != 0 or stats.attrs["index"] != 1
            or value.inputs != stats.inputs or users[stats.id] != (norm.id,)):
        return None
    combine = nodes[value.inputs[0]]
    if (combine.op not in ADD_NORM_STATS or set(users[combine.id]) != {value.id, stats.id}
            or has_ops(combine.attrs) or combine.attrs.get("use_mean")
            or combine.attrs["axis"] not in (1, -1)
            or any(positions.get(user, len(positions)) < positions[norm.id] for user in users[value.id])):
        return None
    return combine


def _replace_nodes(module, replacements, removed=frozenset()):
    changed = removed | replacements.keys()
    invalid = {point.id for point in module.selection_points if point.owner in changed}
    return replace(
        module,
        nodes=tuple(new for node in module.nodes if node.id not in removed
                    for new in replacements.get(node.id, (node,))),
        selection_points=tuple(point for point in module.selection_points if point.id not in invalid),
        selections=tuple(selection for selection in module.selections if selection.point_id not in invalid),
    )


def _combine_residual_norm_stats(module):
    nodes = module.node_map
    combine_op = "ftt.add_norm_stats"
    occupied = set(nodes)
    replacements, combines = {}, {}

    def fresh(stem):
        name = stem
        index = 0
        while name in occupied:
            index += 1
            name = f"{stem}.{index}"
        occupied.add(name)
        return name

    for stats in module.nodes:
        if stats.op != "nn.norm_stats" or not stats.effect.is_pure:
            continue
        attrs = stats.attrs
        if (has_ops(attrs) or attrs["axis"] not in (1, -1) or attrs["use_mean"]
                or attrs.get("compute_profile", "default") != "default"
                or attrs.get("reduction_group_size", 1) != 1
                or attrs.get("reduction_order", "unspecified") != "unspecified"):
            continue
        add = nodes[stats.inputs[0]]
        if (not add.effect.is_pure or has_ops(add.attrs) or add.op not in {"math.add", "math.vectorized_binary"}
                or (add.op == "math.vectorized_binary"
                    and (add.attrs["binary_op"] != "add" or add.attrs.get("result_unpack") is not None))):
            continue
        rows = activation_rows(add.type)
        sources = tuple(nodes[key] for key in add.inputs)
        if (rows is None or tensor_of(stats.type) != stats_type(rows)
                or not complete_operands(add.type, stats.type, *(source.type for source in sources))):
            continue
        packs = (add.attrs.get("lhs_pack"), add.attrs.get("rhs_pack"))
        if any(pack is not None and "padding" in pack for pack in packs):
            continue
        try:
            combine = combines.get(add.id)
            if combine is None:
                dtype = tensor_of(add.type).dtype
                operands = tuple(
                    make_node("tensors.bitcast", fresh(f"{add.id}.operand_pack{i}"), (source,), {"dtype": dtype}, {})
                    if pack is not None else source
                    for i, (source, pack) in enumerate(zip(sources, packs, strict=True))
                )
                # The supported BF16x8 representation has one lane axis. Only
                # packing the last dimension preserves the scalar storage order.
                if any(operand.type != add.type or (pack is not None and (
                        tuple(pack.get("axes", (pack.get("axis"),))) not in {(1,), (-1,)}
                        or Pack.infer_type((source,), pack) != operand.type))
                       for source, pack, operand in zip(sources, packs, operands, strict=True)):
                    continue
                combine = make_node(combine_op, fresh(f"{add.id}.norm_stats_combine"), operands,
                                    {"axis": 1, "use_mean": False}, add.metadata)
                if combine.type.fields != (add.type, stats.type):
                    continue
                value = make_node("builtin.get_item", add.id, (combine,), {"index": 0}, add.metadata)
                views = tuple(
                    operand for source, operand in zip(sources, operands, strict=True) if operand is not source
                )
                replacements[add.id] = (*views, combine, value)
                combines[add.id] = combine
            item = make_node("builtin.get_item", stats.id, (combine,), {"index": 1}, stats.metadata)
            replacements[stats.id] = (item,)
        except IRSchemaError:
            continue

    return verify_module(_replace_nodes(module, replacements)) if replacements else module


def _single_bitcast(node, consumer, users, nodes):
    if node.op == "tensors.bitcast" and not has_ops(node.attrs) and users[node.id] == (consumer.id,):
        return nodes[node.inputs[0]]
    return node


def _dual_norm_branch(branch, concat, module, users):
    nodes = module.node_map
    norm = _single_bitcast(branch, concat, users, nodes)
    if norm.op != "nn.norm_apply" or users[norm.id] != ((concat.id if norm is branch else branch.id),):
        return None
    attrs = norm.attrs
    value, stats, scale, bias = (nodes[key] for key in norm.inputs)
    if (has_ops(attrs) or activation_rows(norm.type) is None
            or attrs["axis"] not in (1, -1) or attrs["use_mean"] or attrs.get("round_before_scale")
            or attrs.get("input_dtype") not in (None, "bfloat16")
            or attrs.get("output_dtype") not in (None, "bfloat16")
            or attrs.get("math_mode", "fast") != "fast" or attrs.get("compute_profile", "default") != "default"
            or not _positive_zero_bias(bias, module) or stats.op != "nn.norm_stats"
            or users[stats.id] != (norm.id,)):
        return None
    stat_attrs = stats.attrs
    if (stats.inputs != (value.id,) or has_ops(stat_attrs) or stat_attrs["axis"] not in (1, -1)
            or stat_attrs["use_mean"] or stat_attrs.get("compute_profile", "default") != "default"
            or stat_attrs.get("reduction_group_size", 1) != 1
            or stat_attrs.get("reduction_order", "unspecified") != "unspecified"):
        return None
    return value, scale, norm, stats, attrs["epsilon"]


def _fuse_dual_rms_norm_q8(module):
    nodes = module.node_map
    users = _users(module)
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    replacements = {}
    for prepare in module.nodes:
        if (prepare.op != "math.q8_1_prepare" or prepare.attrs["logical_k"] != 2 * WIDTH
                or prepare.attrs["source_dtype"] != "bfloat16" or has_ops(prepare.attrs)):
            continue
        ready = nodes[prepare.inputs[0]]
        concat = _single_bitcast(ready, prepare, users, nodes)
        if (concat.op != "tensors.concat" or concat.attrs["axis"] not in (1, -1)
                or len(concat.inputs) != 2 or has_ops(concat.attrs)
                or users[concat.id] != ((prepare.id if concat is ready else ready.id),)):
            continue
        left, right = (_dual_norm_branch(nodes[key], concat, module, users) for key in concat.inputs)
        if left is None or right is None or left[-1] != right[-1]:
            continue
        first = min(positions[branch.id] for branch in (left[2], left[3], right[2], right[3]))
        if any(not node.effect.is_pure for node in module.nodes[first:positions[prepare.id]]):
            continue
        try:
            fused = make_node("nn.dual_rms_norm_q8_prepare", prepare.id, (*left[:2], *right[:2]),
                              {**prepare.attrs, "epsilon": left[-1]}, prepare.metadata)
        except IRSchemaError:
            continue
        if fused.type == prepare.type:
            replacements[prepare.id] = (fused,)
    return _prune_norm_fusion(_replace_nodes(module, replacements)) if replacements else module


def fuse_sm120_norm_q8(module):
    module = _combine_residual_norm_stats(_fuse_dual_rms_norm_q8(module))
    nodes = module.node_map
    users = _users(module)
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    protected = {value for function in module.functions for value in function.parameters}
    replacements, removed = {}, set()

    for prepare in module.nodes:
        if (prepare.op != "math.q8_1_prepare" or prepare.attrs["logical_k"] != WIDTH
                or prepare.attrs["source_dtype"] != "bfloat16" or has_ops(prepare.attrs)):
            continue
        ready = nodes[prepare.inputs[0]]
        norm = nodes[ready.inputs[0]] if ready.op == "tensors.bitcast" and not has_ops(ready.attrs) else ready
        view = ready if ready is not norm else None
        if norm.op != "nn.norm_apply" or norm.id in replacements or norm.id in removed:
            continue
        attrs = norm.attrs
        if (has_ops(attrs) or activation_rows(norm.type) is None or attrs["axis"] not in (1, -1)
                or attrs["use_mean"] or attrs.get("round_before_scale")
                or attrs.get("input_dtype", "bfloat16") != "bfloat16"
                or attrs.get("output_dtype", "bfloat16") != "bfloat16"
                or attrs.get("math_mode", "fast") != "fast"
                or attrs.get("compute_profile", "default") != "default"
                or not _positive_zero_bias(nodes[norm.inputs[3]], module)):
            continue
        if any(not node.effect.is_pure for node in module.nodes[positions[norm.id] + 1:positions[prepare.id]]):
            continue

        shared_view = view is not None and (users[view.id] != (prepare.id,) or view.id in protected)
        dual = shared_view or users[norm.id] != (view.id if view else prepare.id,) or norm.id in protected
        value, stats, scale = (nodes[value_id] for value_id in norm.inputs[:3])
        combine = None if dual else _residual_combine(value, stats, users, nodes, positions, norm)
        fused_attrs = {**prepare.attrs, "epsilon": attrs["epsilon"]}
        # Build the new kernel where scale and statistics are already available.
        # Preserve the old SSA names for all externally visible fields.
        fused_id = f"{prepare.id}.norm_q8" if dual or combine else prepare.id
        if fused_id in nodes and fused_id != prepare.id:
            continue
        metadata = {**prepare.metadata, "fused_norm": norm.id}
        try:
            if combine:
                fused = make_node("nn.add_rms_norm_q8_prepare", fused_id,
                                  (*[nodes[i] for i in combine.inputs], scale), fused_attrs, metadata)
            else:
                fused = make_node("nn.norm_apply_q8_prepare", fused_id, (value, stats, scale),
                                  {**fused_attrs, "dual_output": dual}, metadata)
        except IRSchemaError:
            continue
        if combine or dual:
            retained = value if combine else norm
            output = make_node("builtin.get_item", retained.id, (fused,), {"index": 0}, retained.metadata)
            packed = make_node("builtin.get_item", prepare.id, (fused,), {"index": 1}, prepare.metadata)
            if output.type != retained.type or packed.type != prepare.type:
                continue
            replacements[norm.id] = (fused, output)
            replacements[prepare.id] = (packed,)
            if combine:
                removed.update((combine.id, value.id, stats.id))
        elif fused.type == prepare.type:
            replacements[norm.id] = (fused,)
            removed.add(prepare.id)
        else:
            continue
        if view and not shared_view:
            removed.add(view.id)

    if not replacements:
        return module
    return _prune_norm_fusion(_replace_nodes(module, replacements, removed))


def _prune_norm_fusion(module):
    rewritten = _remove_unused(module)
    # The zero bias can be the last user of a frozen constant island.
    # Remove dead exports while preserving the bodies of surviving recipes.
    assets = {(node.attrs["recipe"], node.attrs["output"]) for node in rewritten.nodes
              if node.op == "builtin.const_asset"}
    recipes = []
    for recipe in rewritten.constant_recipes:
        outputs = tuple(output for output in recipe.outputs if (recipe.id, output) in assets)
        if outputs:
            recipes.append(recipe if outputs == recipe.outputs else replace(recipe, outputs=outputs))
    return verify_module(replace(rewritten, constant_recipes=tuple(recipes)))
