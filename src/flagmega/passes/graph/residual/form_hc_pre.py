# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form grouped stream pre-mixing from its FP32 dataflow."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir import DimVar, DType, ExecutionMesh, NoneType, TensorType, TupleType, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.hc_pre import (
    _HC_COUNT,
    _HC_DOWN_TILE,
    _HC_PACKED,
    _HC_RANK,
    _HC_UP_TILE,
    _HC_WIDTH,
    _TILED_LAYOUTS,
    _TILED_U8,
)
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.passes.functions.lift_constant_expressions import lift_constant_parameter_expressions
from flagmega.passes.graph.residual.form_token_rows import form_token_rows
from flagmega.passes.tir.lowering.canonicalize_planar_q4_weights import (
    _claim_id,
    _make_planar_weights,
    planar_q4_0_weight_layout,
)
from flagmega.rules.neutral.helpers.utility import make_node


def _shape(node):
    if not isinstance(node.type, TensorType):
        return ()
    shape = node.type.shape
    if all(dim.is_fixed for dim in shape):
        return tuple(dim.fixed_value for dim in shape)
    if (isinstance(shape[0], DimVar) and shape[0].minimum is not None and shape[0].minimum >= 1
            and all(dim.is_fixed for dim in shape[1:])):
        return (shape[0], *(dim.fixed_value for dim in shape[1:]))
    return ()


def _f32(node):
    return isinstance(node.type, TensorType) and node.type.dtype == DType.FLOAT32


def _constant(node, nodes):
    if node.op == "tensors.broadcast_to" and not has_ops(node.attrs):
        node = nodes[node.inputs[0]]
    if node.op in {"builtin.scalar_const", "builtin.splat_const"}:
        return node.attrs.get("value")
    return None


def _with_constant(node, nodes, op):
    if node.op == op:
        lhs, rhs = (nodes[value] for value in node.inputs)
        for source, coefficient in ((lhs, rhs), (rhs, lhs)):
            value = _constant(coefficient, nodes)
            if type(value) in (float, int):
                return source, value
    return None


def _without_f32_cast(node, nodes):
    if node.op == "tensors.cast" and _f32(node):
        source = nodes[node.inputs[0]]
        if _f32(source):
            return source
    return node


def _slice_range(node, nodes):
    if node.op != "tensors.slice":
        return None
    source = nodes[node.inputs[0]]
    if len(_shape(source)) != 2:
        return None
    ranges = Slice.ranges(source.type, node.attrs)
    if len(ranges) == 1 and ranges[0][0] == 1 and ranges[0][1].step == 1:
        return ranges[0][1]
    return None


def _normalization(flat, grouped, nodes):
    if flat.op != "tensors.reshape" or not _f32(flat):
        return None
    product = _without_f32_cast(nodes[flat.inputs[0]], nodes)
    if product.id != grouped.id or product.op != "math.mul":
        return None
    norm, affine = (nodes[value] for value in product.inputs)
    if affine.op == "nn.norm_apply":
        norm, affine = affine, norm
    if norm.op != "nn.norm_apply" or not _f32(norm):
        return None
    view, stats, scale, bias = (nodes[value] for value in norm.inputs)
    if (view.op != "tensors.reshape" or not _f32(view) or len(_shape(view)) != 3
            or stats.op != "nn.norm_stats" or stats.inputs != (view.id,)
            or any(op.attrs["axis"] not in (-1, 2) or op.attrs["use_mean"] for op in (norm, stats))
            or norm.attrs.get("input_dtype", "float32") != "float32"
            or norm.attrs.get("round_before_scale", False)
            or norm.attrs.get("compute_profile", "default") != "default"
            or any(key not in ("axis", "use_mean") for key in stats.attrs)
            or _constant(scale, nodes) != 1.0 or _constant(bias, nodes) != 0.0):
        return None
    tokens, count, width = _shape(view)
    streams = nodes[view.inputs[0]]
    if streams.op == "tensors.cast" and not has_ops(streams.attrs):
        source = nodes[streams.inputs[0]]
        if isinstance(source.type, TensorType) and source.type.dtype == DType.BFLOAT16:
            streams = source
    if _shape(streams) != (tokens, count * width) or _shape(flat) != _shape(streams):
        return None
    affine_shape = _shape(view)
    if affine.op == "tensors.broadcast_to":
        if _shape(affine) != affine_shape or has_ops(affine.attrs):
            return None
        affine = nodes[affine.inputs[0]]
        affine_shape = (1, count, width)
    bias_pair = _with_constant(affine, nodes, "math.add")
    weight, bias = bias_pair if bias_pair else (affine, 0.0)
    if weight.op == "tensors.cast" and _f32(weight):
        weight = nodes[weight.inputs[0]]
    if any(not isinstance(dim, int) for dim in affine_shape) or _shape(weight) != affine_shape:
        return None
    elements = prod(affine_shape)
    if weight.op == "tensors.broadcast_to" and _shape(nodes[weight.inputs[0]]) in ((1, count, width), (count, width)):
        weight, elements = nodes[weight.inputs[0]], count * width
    if weight.op == "tensors.reshape":
        weight = nodes[weight.inputs[0]]
    weight_shape = _shape(weight)
    if (not weight_shape or any(not isinstance(dim, int) for dim in weight_shape)
            or prod(weight_shape) != elements
            or weight.type.dtype not in (DType.FLOAT32, DType.BFLOAT16)):
        return None
    return streams, weight, count, norm.attrs["epsilon"], bias


def _projection_operand(projection, nodes):
    """The value a projection multiplies; an FP16-operand projection casts it itself and keeps that cast."""
    value = nodes[projection.inputs[0]]
    if (projection.attrs.get("activation_quantization") == "fp16_operands" and value.op == "tensors.cast"
            and value.type.dtype == DType.FLOAT16):
        return nodes[value.inputs[0]]
    return value


def _match_collapse(anchor, nodes, *, allow_dense_matmul: bool = False):
    if not _f32(anchor):
        return None
    scaled = _with_constant(_without_f32_cast(anchor, nodes), nodes, "math.mul")
    if not scaled:
        return None
    reduction, stream_scale = scaled
    if (reduction.op != "math.reduce_sum" or reduction.attrs["axes"] not in ((1,), (-2,))
            or reduction.attrs["keep_dims"]):
        return None
    product = _without_f32_cast(nodes[reduction.inputs[0]], nodes)
    if product.op != "math.mul" or not _f32(product):
        return None
    left, right = (nodes[value] for value in product.inputs)
    allowed_matmuls = ("math.block_scaled_matmul", "math.matmul") if allow_dense_matmul else (
        "math.block_scaled_matmul",
    )
    for norm, gate in ((left, right), (right, left)):
        if gate.op != "tensors.reshape":
            continue
        sigmoid = nodes[gate.inputs[0]]
        if sigmoid.op != "math.sigmoid":
            continue
        up = nodes[sigmoid.inputs[0]]
        if up.op not in allowed_matmuls or not _f32(up):
            continue
        silu = _projection_operand(up, nodes)
        if silu.op != "math.silu" or not _f32(silu):
            continue
        scaled_down = _with_constant(nodes[silu.inputs[0]], nodes, "math.mul")
        if not scaled_down:
            continue
        start, down_scale = scaled_down
        down = nodes[start.inputs[0]] if start.op == "tensors.slice" else start
        if down.op not in allowed_matmuls or not _f32(down):
            continue
        if len(_shape(down)) != 2 or len(_shape(silu)) != 2:
            continue
        up_rank, rank = _shape(silu)[1], _shape(down)[1]
        if start is not down and _slice_range(start, nodes) != range(up_rank):
            continue
        flat = _projection_operand(down, nodes)
        normalization = _normalization(flat, _without_f32_cast(norm, nodes), nodes)
        if normalization is None or _shape(flat) != _shape(up) or _shape(norm) != _shape(gate):
            continue
        tokens, count, width = _shape(_without_f32_cast(norm, nodes))
        if (_shape(anchor) != (tokens, width) or _shape(down)[0] != tokens or _shape(silu)[0] != tokens
                or _shape(up) != (tokens, count * width)):
            continue
        return flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization
    return None


def _injection_outputs(down, up_rank, rank, inject_scale, nodes, uses, returns):
    """Check every consumer of each trailing slice before replacing its output."""
    outputs = []
    for tail in uses[down.id]:
        if _slice_range(tail, nodes) != range(up_rank, rank):
            continue
        if tail.id in returns or not uses[tail.id]:
            return ()
        for scaled in uses[tail.id]:
            if (_with_constant(scaled, nodes, "math.mul") != (tail, inject_scale)
                    or scaled.id in returns or not uses[scaled.id]):
                return ()
            for sigmoid in uses[scaled.id]:
                if sigmoid.op != "math.sigmoid" or sigmoid.id in returns or not uses[sigmoid.id]:
                    return ()
                for output in uses[sigmoid.id]:
                    if _with_constant(output, nodes, "math.mul") != (sigmoid, 2.0):
                        return ()
                    outputs.append(output)
    return outputs


def form_hc_pre(module, *, cofusion=False, amd_prefill_fusions=False, verify_m8=False, narrow_query_norm=False):
    if module.stage not in {
        "decomposed", "dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed",
        "dsa_attention_formed", "interleaved_projection_formed", "dense_linear_formed",
        "routed_expert_banks_fused",
    }:
        return module
    nodes = module.node_map
    uses = defaultdict(list)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for operand in set(node.inputs):
            uses[operand].append(node)
    parameters = {value for fn in module.functions for value in fn.parameters}
    returns = {value for fn in module.functions for value in fn.outputs}
    replacements, insert_after, updated_from = {}, defaultdict(list), {}
    possibly_dead = set()
    claimed = set(nodes)

    def fresh(base):
        name = base
        index = 1
        while name in claimed:
            name = f"{base}.{index}"
            index += 1
        claimed.add(name)
        return name

    def item(value, index, name, metadata):
        return make_node("builtin.get_item", name, (value,), {"index": index}, metadata)

    _match_hc_pre_anchors(
        module, replacements, nodes, fresh, item, updated_from, positions, insert_after, uses, returns, verify_m8,
        allow_dense_matmul=amd_prefill_fusions,
    )

    if not replacements:
        from flagmega.passes.graph.residual.rewrite_prefill_projections import narrow_prefill_attention_projections

        return narrow_prefill_attention_projections(module, narrow_query_norm=narrow_query_norm)
    pending = [value for name in replacements for value in nodes[name].inputs]
    while pending:
        value = pending.pop()
        if value not in possibly_dead and nodes[value].effect.is_pure:
            possibly_dead.add(value)
            pending.extend(nodes[value].inputs)

    rewritten = []
    for i, node in enumerate(module.nodes):
        for current in (*replacements.get(node.id, (node,)), *insert_after[node.id]):
            inputs = tuple(updated_from[value][1] if value in updated_from and updated_from[value][0] < i
                           else value for value in current.inputs)
            rewritten.append(current if current.inputs == inputs else replace(current, inputs=inputs))
    functions = tuple(replace(fn, outputs=tuple(updated_from[value][1] if value in updated_from else value
                                                for value in fn.outputs)) for fn in module.functions)
    live = parameters | {value for fn in functions for value in fn.outputs}
    new_ids = set(replacements) | {n.id for ns in insert_after.values() for n in ns}
    result = []
    for node in reversed(rewritten):
        if node.id in live or node.id in new_ids or node.id not in possibly_dead:
            result.append(node)
            live.update(node.inputs)
    formed = verify_module(replace(module, nodes=tuple(reversed(result)), functions=functions))
    if amd_prefill_fusions:
        formed = form_token_rows(_fuse_routed_tail(_fuse_collapse_rows(formed)))
    from flagmega.passes.graph.residual.rewrite_prefill_projections import narrow_prefill_attention_projections

    formed = narrow_prefill_attention_projections(formed, narrow_query_norm=narrow_query_norm)
    if cofusion is True:
        fused = _cofuse_q4_prologue(formed)
        if fused is not formed:
            return lift_constant_parameter_expressions(fused)
    return formed


def _match_hc_pre_anchors(
    module, replacements, nodes, fresh, item, updated_from, positions, insert_after, uses, returns, verify_m8,
    *, allow_dense_matmul: bool = False,
):
    sb = module.metadata.get("shape_bucket", {})
    binding = module.metadata.get("shape_bucket_binding", {})
    symbolic_only = (
        str(sb.get("bucket") or "").startswith("prefill")
        or binding.get("is_static_point") is False
    )
    verify = is_transactional_verify(module.metadata)
    for anchor in reversed(module.nodes):
        if (anchor.id in replacements
                or symbolic_only and not any(isinstance(dim, DimVar) for dim in _shape(anchor))):
            continue
        match = _match_collapse(anchor, nodes, allow_dense_matmul=allow_dense_matmul)
        if match is None:
            continue
        flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization = match
        if flat.id in replacements or silu.id in replacements:
            continue
        streams, weight, count, epsilon, bias = normalization
        residual = streams.op == "math.add" and all(nodes[i].type == streams.type for i in streams.inputs)
        hyper_inject = (
            (symbolic_only or verify) and streams.op == "nn.hyper_inject"
            and len(streams.inputs) == 3
            and streams.id not in updated_from
            and all(_f32(nodes[i]) for i in streams.inputs[1:])
        )
        round_output = hyper_inject and streams.attrs.get("round_output_bf16", False)
        rounding = {"round_residual_product": True} if (
            hyper_inject and streams.metadata.get("round_residual_product")
        ) else {}
        hc8_down = (
            (symbolic_only or verify) and down.op == "math.block_scaled_matmul"
            and down.attrs.get("weight_encoding") is None
            and down.attrs.get("activation_quantization") == "none"
            and down.attrs.get("weight_block_n") == 1 and down.attrs.get("weight_block_k") == 32
            and not down.attrs.get("paired_swiglu") and not down.attrs.get("int8_plane_screen")
            and not has_ops(down.attrs)
            and nodes[down.inputs[1]].type.dtype == DType.UINT8
            and nodes[down.inputs[2]].type.dtype == DType.FLOAT16
        )
        hc8_up = (
            (symbolic_only or verify) and up.op == "math.block_scaled_matmul"
            and up.attrs.get("weight_encoding") is None
            and up.attrs.get("activation_quantization") == "none"
            and up.attrs.get("weight_block_n") == 1 and up.attrs.get("weight_block_k") == 32
            and not up.attrs.get("paired_swiglu") and not up.attrs.get("int8_plane_screen")
            and not has_ops(up.attrs)
            and up.id not in returns and len(uses[up.id]) == 1
            and up.inputs[0] == silu.id
            and nodes[up.inputs[1]].type.dtype == DType.UINT8
            and nodes[up.inputs[2]].type.dtype == DType.FLOAT16
            and _shape(up)[1] == _shape(flat)[1] and _shape(silu)[1] % 32 == 0
        )
        tap = next((use for use in uses[anchor.id] if use.op == "tensors.cast"
                    and use.metadata.get("dflash_tap") and use.type.dtype == DType.BFLOAT16), None)
        if (verify_m8 and verify and hc8_down and hc8_up and not residual
                and _f32(streams) and not round_output and _shape(streams)[1:] == (_HC_PACKED,)
                and is_bounded_rows(streams.type.shape[0], max_rows=MAX_SMALL_T) and count == _HC_COUNT
                and up_rank == _HC_RANK and rank in (_HC_RANK, _HC_RANK + _HC_COUNT)
                and down_scale == 0.25 and prod(_shape(weight)) == _HC_PACKED):
            gates = _injection_outputs(down, up_rank, rank, 0.25, nodes, uses, returns) if rank > up_rank else ()
            if all(positions[user.id] > positions[anchor.id] for gate in gates for user in uses[gate.id]):
                none = make_node("builtin.none", fresh(anchor.id + ".none"), (), {}, {})
                base, delta, inject = ((nodes[name] for name in streams.inputs) if hyper_inject
                                       else (streams, none, none))
                mix = make_node(
                    "nn.hc8_pre_mix", fresh(anchor.id + ".hc8"),
                    (base, delta, inject, weight, *(nodes[name] for name in (*down.inputs[1:], *up.inputs[1:]))),
                    {"epsilon": epsilon, "weight_bias": bias, "stream_scale": stream_scale,
                     "capture_tap": tap is not None, **rounding},
                    {**anchor.metadata, "execution_mesh": ExecutionMesh.dynamic().to_data(),
                     "kernel_program_kind": "ordinary"},
                )
                result = ([] if hyper_inject else [none]) + [mix, item(mix, 0, anchor.id, anchor.metadata)]
                index = 1
                if tap is not None:
                    replacements[tap.id] = (item(mix, index, tap.id, tap.metadata),)
                    index += 1
                for gate in gates:
                    result.append(item(mix, index, gate.id, gate.metadata))
                    replacements[gate.id] = ()
                if hyper_inject:
                    updated = item(mix, index + (rank > up_rank), fresh(streams.id + ".updated"), streams.metadata)
                    updated_from[streams.id] = (positions[anchor.id], updated.id)
                    result.append(updated)
                replacements[anchor.id] = tuple(result)
                continue
        attrs = {"hc_count": count, "epsilon": epsilon, "weight_bias": bias, **rounding}
        attrs.update({"round_output_bf16": True} if round_output else {})
        if hc8_down and hc8_up:
            attrs["output_dtype"] = "bfloat16"
        if residual or hyper_inject:
            if hyper_inject:
                base_s, sub_out, inj = (nodes[value] for value in streams.inputs)
                norm_inputs = (base_s, sub_out, weight, inj)
            else:
                norm_inputs = (*(nodes[value] for value in streams.inputs), weight)
            norm = make_node("nn.hc_pre_norm", fresh(flat.id + ".norm"), norm_inputs, attrs, flat.metadata)
            updated = item(norm, 0, fresh(streams.id + ".updated"), streams.metadata)
            actual_flat = item(norm, 1, flat.id, flat.metadata)
            updated_from[streams.id] = (positions[flat.id], updated.id)
            replacements[flat.id] = (norm, updated, actual_flat)
        else:
            none = make_node("builtin.none", fresh(flat.id + ".none"), (), {}, {})
            actual_flat = make_node("nn.hc_pre_norm", flat.id, (streams, none, weight), attrs, flat.metadata)
            replacements[flat.id] = (none, actual_flat)
        if hc8_down and hc8_up:
            down_inputs = (actual_flat, *(nodes[value] for value in down.inputs[1:]))
            down_node = make_node(
                down.op, down.id, down_inputs,
                {**down.attrs, "output_data_type": "float32"}, down.metadata,
            )
            replacements[down.id] = (down_node,)
        else:
            down_node = down

        gate_id = fresh(silu.id + ".gate") if rank > up_rank else silu.id
        inject_scale = down_scale if isinstance(_shape(down)[0], DimVar) else 0.25
        gate = make_node("nn.hc_pre_down_gate", gate_id, (down_node,), {
            "up_rank": up_rank, "down_scale": down_scale, "inject_in_scale": inject_scale,
        }, silu.metadata)
        insert_after[down.id].append(gate)
        replacements[silu.id] = ()
        head_node = gate
        if isinstance(gate.type, TupleType):
            head_node = item(gate, 0, silu.id, silu.metadata)
            insert_after[down.id].append(head_node)
            for output in _injection_outputs(down, up_rank, rank, inject_scale, nodes, uses, returns):
                insert_after[down.id].append(item(gate, 1, output.id, output.metadata))
                replacements[output.id] = ()
        if hc8_up:
            replacements[up.id] = ()
            collapse = make_node(
                "nn.hc8_up_collapse", anchor.id if tap is None else fresh(anchor.id + ".tap"),
                (actual_flat, head_node, nodes[up.inputs[1]], nodes[up.inputs[2]]),
                {"hc_count": count, "stream_scale": stream_scale, "capture_tap": tap is not None}, anchor.metadata,
            )
            if tap is None:
                replacements[anchor.id] = (collapse,)
            else:
                replacements[anchor.id] = (collapse, item(collapse, 0, anchor.id, anchor.metadata))
                replacements[tap.id] = (item(collapse, 1, tap.id, tap.metadata),)
        else:
            replacements[anchor.id] = (make_node("nn.hc_pre_collapse", anchor.id, (actual_flat, up), {
                "hc_count": count, "stream_scale": stream_scale,
            }, anchor.metadata),)


# The selected kernels share this decode geometry with their packed weight ABI.
def _q4_projection(node, shape):
    return (node.op == "math.block_scaled_matmul" and _f32(node) and _shape(node) == shape
            and node.attrs["weight_encoding"] == "Q4_0" and node.attrs["weight_block_k"] == 32
            and node.attrs.get("weight_dequant_dtype") is None and not has_ops(node.attrs))


def _hc_weight_helpers(weight, suffix, occupied):
    helpers = []

    def emit(op, label, inputs, **attrs):
        name = _claim_id(f"{weight.id}.{suffix}.{label}", occupied)
        node = make_node(op, name, inputs, attrs, {})
        helpers.append(node)
        return node

    return helpers, emit


def _pack_down_weight(weight, layout, occupied):
    if layout == "legacy":
        return _make_planar_weights(weight, "matrix", None, occupied)
    rows, _ = _shape(weight)
    if rows == _HC_RANK:
        return _make_planar_weights(weight, layout, _HC_DOWN_TILE, occupied)

    helpers, emit = _hc_weight_helpers(weight, "down_gate", occupied)
    head = emit("tensors.slice", "head", (weight,), starts=(0,), ends=(_HC_RANK,), axes=(0,))
    gates = emit("tensors.slice", "gates", (weight,), starts=(_HC_RANK,), ends=(rows,), axes=(0,))
    packed_head, head_nodes = _make_planar_weights(head, layout, _HC_DOWN_TILE, occupied)
    packed_gates, gate_nodes = _make_planar_weights(gates, layout, _HC_COUNT, occupied)
    helpers.extend((*head_nodes, *gate_nodes))
    return emit("tensors.concat", "packed", (packed_head, packed_gates), axis=0), helpers


def _pack_collapse_weight(weight, layout, occupied):
    """Group corresponding columns across streams in each physical Q4_0 tile."""
    rows, row_bytes = _shape(weight)
    cols = _HC_UP_TILE
    helpers, emit = _hc_weight_helpers(weight, "collapse", occupied)
    tiles = emit("tensors.reshape", "tiles", (weight,),
                 shape=(_HC_COUNT, _HC_WIDTH // cols, cols, row_bytes))
    by_column = emit("tensors.permute", "columns", (tiles,), axes=(1, 0, 2, 3))
    matrix = emit("tensors.reshape", "matrix", (by_column,), shape=(rows, row_bytes))
    packed, packing = _make_planar_weights(matrix, layout, _HC_COUNT * cols, occupied)
    return packed, [*helpers, *packing]


def _cofuse_q4_prologue(module):
    tuned_layout = module.metadata.get("hc_prologue_weight_layout")
    up_layout = _TILED_U8 if tuned_layout is None else tuned_layout
    down_layout = "legacy" if tuned_layout is None else tuned_layout
    if up_layout not in _TILED_LAYOUTS:
        raise IRSchemaError("Unsupported tiled HC Q4_0 weight layout.")
    nodes = module.node_map
    uses = defaultdict(set)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    occupied = set(nodes)
    replacements = {}

    _plan_q4_prologue_cofusion(module, nodes, uses, returns, replacements, positions, down_layout, occupied, up_layout)

    if not replacements:
        from flagmega.passes.graph.residual.rewrite_prefill_projections import narrow_prefill_attention_projections

        return narrow_prefill_attention_projections(module)
    result = replace(module, nodes=tuple(updated for node in module.nodes
                                         for updated in replacements.get(node.id, (node,))))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))


def _plan_q4_prologue_cofusion(module, nodes, uses, returns, replacements, positions, down_layout, occupied, up_layout):
    for collapse in module.nodes:
        if (collapse.op != "nn.hc_pre_collapse" or collapse.attrs["hc_count"] != _HC_COUNT
                or has_ops(collapse.attrs)):
            continue
        norm, up = (nodes[i] for i in collapse.inputs)
        if (not _q4_projection(up, (1, _HC_PACKED)) or uses[up.id] != {collapse.id}
                or up.id in returns or _shape(norm) != (1, _HC_PACKED)):
            continue
        head = nodes[up.inputs[0]]
        gate = nodes[head.inputs[0]] if head.op == "builtin.get_item" and head.attrs["index"] == 0 else head
        if gate.op != "nn.hc_pre_down_gate" or gate.attrs["up_rank"] != _HC_RANK or has_ops(gate.attrs):
            continue
        down = nodes[gate.inputs[0]]
        down_shape = _shape(down)
        if len(down_shape) != 2:
            continue
        rows = down_shape[1]
        if (rows not in (_HC_RANK, _HC_RANK + _HC_COUNT) or not _q4_projection(down, (1, rows))
                or down.inputs[0] != norm.id or uses[down.id] != {gate.id} or down.id in returns):
            continue
        norm_op = nodes[norm.inputs[0]] if norm.op == "builtin.get_item" and norm.attrs["index"] == 1 else norm
        if (norm_op.op != "nn.hc_pre_norm" or norm_op.attrs["hc_count"] != _HC_COUNT or has_ops(norm_op.attrs)
                or len(norm_op.inputs) != 3 or not _f32(nodes[norm_op.inputs[0]])):
            continue
        residual = not isinstance(nodes[norm_op.inputs[1]].type, NoneType)
        if norm_op.id in replacements or any(positions[use] < positions[down.id] for use in uses[norm.id]):
            continue
        updated = ()
        if residual:
            items = tuple(nodes[use] for use in uses[norm_op.id] - {norm.id})
            if (norm_op.id in returns or any(item.op != "builtin.get_item" or item.attrs["index"] != 0
                    or any(positions[use] < positions[down.id] for use in uses[item.id]) for item in items)):
                continue
            updated = items
        injection = ()
        if rows > _HC_RANK:
            items = tuple(nodes[use] for use in uses[gate.id] - {head.id})
            if (gate.id in returns or head is gate or gate.attrs["inject_in_scale"] != 0.25
                    or gate.attrs["inject_out_scale"] != 2.0
                    or any(item.op != "builtin.get_item" or item.attrs["index"] != 1 for item in items)):
                continue
            injection = items

        down_weight, up_weight = (nodes[projection.inputs[1]] for projection in (down, up))
        if any(planar_q4_0_weight_layout(module, weight.id, "matrix") != "matrix"
               for weight in (down_weight, up_weight)):
            continue
        down_planar, down_nodes = _pack_down_weight(down_weight, down_layout, occupied)
        up_planar, up_nodes = _pack_collapse_weight(up_weight, up_layout, occupied)
        task = {"execution_mesh": ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary",
                "kernel_num_warps": 4}
        fused = make_node("nn.hc_norm_down_gate", _claim_id(f"{norm_op.id}.down_gate", occupied),
                          (*[nodes[value] for value in norm_op.inputs], down_planar), {
                              "epsilon": norm_op.attrs["epsilon"], "weight_bias": norm_op.attrs["weight_bias"],
                              "down_scale": gate.attrs["down_scale"], "weight_layout": down_layout,
                          }, {**norm_op.metadata, **task})
        replaced = [(norm, 0), (head, 1), *((item, 2) for item in injection),
                    *((item, 2 + (rows > _HC_RANK)) for item in updated)]
        outputs = tuple(make_node("builtin.get_item", item.id, (fused,), {"index": index}, item.metadata)
                        for item, index in sorted(replaced, key=lambda pair: positions[pair[0].id]))
        for item in (norm_op, gate, up, *(item for item, _ in replaced)):
            replacements[item.id] = ()
        replacements[down.id] = (*down_nodes, fused, *outputs)
        replacements[collapse.id] = (*up_nodes, make_node(
            "nn.hc_up_collapse", collapse.id, (norm, head, up_planar),
            {"stream_scale": collapse.attrs["stream_scale"], "weight_layout": up_layout}, {**collapse.metadata, **task},
        ))


def _fuse_routed_tail(module):
    """Join the route sum, the gated shared expert and the injection that follow a prefill chunk's routed rows."""
    nodes = module.node_map
    uses = defaultdict(set)
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    fused = {}

    def private(node, op):
        return node.op == op and len(uses[node.id]) == 1 and node.id not in returns and not has_ops(node.attrs)

    for inject in module.nodes:
        if (inject.op != "nn.hyper_inject" or inject.attrs.get("round_output_bf16") or has_ops(inject.attrs)
                or _shape(nodes[inject.inputs[2]])[1] != _HC_COUNT or not private(nodes[inject.inputs[1]], "math.add")):
            continue
        routed, shared = (nodes[value] for value in nodes[inject.inputs[1]].inputs)
        if (not private(routed, "math.reduce_sum") or tuple(routed.attrs["axes"]) != (1,) or routed.attrs["keep_dims"]
                or not private(shared, "math.mul")):
            continue
        stacked, down, spread = (nodes[value] for value in (routed.inputs[0], *shared.inputs))
        if not private(stacked, "tensors.reshape") or not private(spread, "tensors.broadcast_to"):
            continue
        rows, gate = nodes[stacked.inputs[0]], nodes[spread.inputs[0]]
        inject_shape = _shape(inject)
        if (
            rows.op != "nn.routed_bank_down"
            or not rows.attrs.get("per_route")
            or len(inject_shape) != 2
            or not isinstance(inject_shape[0], int)
            or not isinstance(inject_shape[1], int)
            or inject_shape[0] < 16
            or inject_shape[1] % (_HC_COUNT * 256)
            or not _f32(down)
            or not _f32(gate)
            or _shape(gate) != (inject_shape[0], 1)
        ):
            continue
        routed_source = rows
        if (
            module.metadata.get("floating_point_contract") != "strict"
            and rows.attrs.get("activation_quantization") == "fp16_operands"
            and rows.attrs.get("weight_encoding") == "Q4_0X8"
            and _shape(inject)[0] >= 64
            and uses[rows.id] == {stacked.id}
            and rows.id not in returns
            and rows.attrs.get("output_dtype", "float32") != "float16"
        ):
            routed_source = make_node(
                "nn.routed_bank_down",
                rows.id,
                tuple(nodes[value] for value in rows.inputs),
                {**rows.attrs, "output_dtype": "float16"},
                rows.metadata,
            )
            fused[rows.id] = routed_source
        fused[inject.id] = make_node("nn.hc_inject_routed_rows", inject.id, (
            nodes[inject.inputs[0]], routed_source, down, gate, nodes[inject.inputs[2]]), {}, inject.metadata)
        for node in (nodes[inject.inputs[1]], routed, shared, stacked, spread):
            fused[node.id] = None
    if not fused:
        return module
    metadata = dict(module.metadata)
    if any(
        node is not None and node.op == "nn.routed_bank_down" and node.attrs.get("output_dtype") == "float16"
        for node in fused.values()
    ):
        contract = str(metadata.get("numerical_contract") or "default")
        if "fp16-routed-moe" not in contract:
            metadata["numerical_contract"] = f"{contract}+fp16-routed-moe"
    return verify_module(replace(
        module,
        nodes=tuple(new for node in module.nodes if (new := fused.get(node.id, node)) is not None),
        metadata=metadata,
    ))


def _fuse_collapse_rows(module):
    """Join a collapse with the FP16-operand up projection that only feeds it, and the norm with its injection."""
    nodes = module.node_map
    uses = defaultdict(set)
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    occupied, fused = set(nodes), {}
    for collapse in module.nodes:
        if (collapse.op != "nn.hc_pre_collapse" or has_ops(collapse.attrs)
                or collapse.attrs["hc_count"] != _HC_COUNT):
            continue
        up = nodes[collapse.inputs[1]]
        up_shape = _shape(up)
        if (up.op != "math.block_scaled_matmul" or not _f32(up) or uses[up.id] != {collapse.id} or up.id in returns
                or up.attrs.get("activation_quantization") != "fp16_operands" or up.attrs["weight_encoding"] != "Q4_0X8"
                or up.attrs.get("weight_dequant_dtype") is not None or has_ops(up.attrs)
                or len(up_shape) != 2 or not isinstance(up_shape[0], int) or not isinstance(up_shape[1], int)
                or up_shape[0] < 16 or up_shape[1] % (_HC_COUNT * 256)):
            continue
        norm = nodes[collapse.inputs[0]]
        if (norm.op != "nn.hc_pre_norm" or not isinstance(nodes[norm.inputs[1]].type, NoneType) or not _f32(norm)
                or norm.id in returns or norm.id in fused or has_ops(norm.attrs)):
            continue
        streams, _, affine = (nodes[value] for value in norm.inputs)
        downs = [nodes[value] for value in uses[norm.id] - {collapse.id}]
        if (prod(_shape(affine)) != _shape(norm)[1]
                or any(down.op != "math.block_scaled_matmul" or down.inputs[0] != norm.id
                       or down.attrs.get("activation_quantization") != "fp16_operands" for down in downs)):
            continue
        # The injection joins when every other reader of the updated streams comes later.
        inject = (streams.op == "nn.hyper_inject" and not streams.attrs.get("round_output_bf16")
                  and streams.id not in fused
                  and not has_ops(streams.attrs) and _shape(nodes[streams.inputs[2]])[1] == _HC_COUNT
                  and all(positions[value] >= positions[norm.id] for value in uses[streams.id]))
        none = make_node("builtin.none", _claim_id(f"{norm.id}.none", occupied), (), {}, {})
        sources = tuple(nodes[value] for value in streams.inputs) if inject else (streams, none, none)
        joined = make_node("nn.hc_inject_norm_rows", _claim_id(f"{norm.id}.rows", occupied), (*sources, affine), {
            "hc_count": _HC_COUNT, "epsilon": norm.attrs["epsilon"], "weight_bias": norm.attrs["weight_bias"],
        }, norm.metadata)
        half, inverse = (make_node("builtin.get_item", _claim_id(f"{norm.id}.{label}", occupied), (joined,),
                                   {"index": index + inject}, {}) for index, label in enumerate(("half", "inverse")))
        updated = (
            make_node("builtin.get_item", streams.id, (joined,), {"index": 0}, streams.metadata)
            if inject
            else streams
        )
        fused[norm.id] = (*(() if inject else (none,)), joined, *((updated,) if inject else ()), half, inverse)
        if inject:
            fused[streams.id] = ()
        for down in downs:
            down_attrs = (
                dict(down.attrs)
                if "output_data_type" in down.attrs
                else {**down.attrs, "output_data_type": "float32"}
            )
            fused[down.id] = (replace(down, inputs=(half.id, *down.inputs[1:]), attrs=down_attrs),)
        fused[collapse.id] = (make_node("nn.hc_up_collapse_rows", collapse.id, (
            updated, inverse, affine, *(nodes[value] for value in up.inputs[:2])), {
            "hc_count": _HC_COUNT, "stream_scale": collapse.attrs["stream_scale"],
            "weight_bias": norm.attrs["weight_bias"],
        }, collapse.metadata),)
        fused[up.id] = ()
    if not fused:
        return module
    result = replace(module, nodes=tuple(new for node in module.nodes for new in fused.get(node.id, (node,))))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))
