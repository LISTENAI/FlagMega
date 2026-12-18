# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from flagmega.ir import DistributedType, Node, TupleType
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of
from flagmega.passes.functions.lift_constant_expressions import _constant_values

PRODUCER_AMAX_PARTIALS = 1024


def _is_broadcast(value_type):
    if isinstance(value_type, TupleType):
        return all(_is_broadcast(field) for field in value_type.fields)
    return not isinstance(value_type, DistributedType) or all_broadcast(value_type)


def _without_candidate(node):
    return {key: value for key, value in node.metadata.items() if key != "distributed_candidate"}


def lower_sm120_nvfp4(module, target):
    """Pack static weights and share one dynamic quantization per SSA value."""
    if (getattr(target, "codegen_architecture", None) != "sm120"
            or getattr(target, "codegen_backend", None) not in (None, "triton")
            or not any(node.op == "nn.block_scaled_fp4_matmul" for node in module.nodes)):
        return module
    from flagmega.dialects.quantized.nvfp4.ops.layout import SM120_PROJECTION_TILES, nvfp4_tile_bucket

    static = _constant_values(module)
    nodes = module.node_map
    occupied = set(nodes)
    result = []
    activations = {}
    calibrated_scales = {}
    rewritten = set()

    def fresh_id(prefix):
        identity = prefix
        index = 0
        while identity in occupied:
            index += 1
            identity = f"{prefix}.{index}"
        occupied.add(identity)
        return identity

    def make_node(identity, op, inputs, attrs, metadata=None):
        definition = get_definition(op)
        attrs = definition.normalize_attrs(attrs)
        return Node(identity, op, tuple(v.id for v in inputs), definition.infer_call_type(inputs, attrs),
                    attrs=definition.ir_attrs(attrs), metadata=metadata or {})

    def add(op, inputs, prefix, **attrs):
        node = make_node(fresh_id(prefix), op, inputs, attrs)
        result.append(node)
        return node

    projections = {}
    for node in module.nodes:
        if node.op != "nn.block_scaled_fp4_matmul":
            continue
        x, weight, scale, global_scale = (nodes[arg] for arg in node.inputs)
        xtype = tensor_of(x.type)
        if (not all(_is_broadcast(value.type) for value in (x, weight, scale, global_scale, node))
                or xtype.dtype != DType.BFLOAT16 or xtype.rank != 2
                or any(not dim.is_fixed for dim in xtype.shape) or xtype.shape[1].fixed_value % 128
                or any(value.id not in static for value in (weight, scale, global_scale))):
            continue
        projections[node.id] = (x, weight, scale, global_scale)

    # Changing a tuple's arity is safe only when its entire interface consists of field reads.
    exposed_tuples = {output for function in module.functions for output in function.outputs}
    exposed_tuples.update(arg for node in module.nodes if node.op != "builtin.get_item"
                          for arg in node.inputs)
    producers = {}
    _plan_nvfp4_activation_quantization(projections, nodes, exposed_tuples, producers)

    precomputed_partials = {}
    for node in module.nodes:
        if node.id in producers:
            act_id, partials = producers[node.id]
            gated = node.op == "nn.gated_residual_norm_scale"
            identity = node.id if gated else fresh_id(f"{node.id}.amax_producer")
            fused = make_node(identity, node.op, tuple(nodes[arg] for arg in node.inputs),
                              {**node.attrs, "amax_partials": partials}, _without_candidate(node))
            result.append(fused)
            if not gated:
                original = make_node(node.id, "builtin.get_item", (fused,), {"index": 0},
                                     _without_candidate(node))
                assert original.type == node.type
                result.append(original)
            precomputed_partials[act_id] = add("builtin.get_item", (fused,), f"{act_id}.nvfp4_amax",
                                               index=2 if gated else 1)
            rewritten.add(node.id)
            continue
        if node.id not in projections:
            result.append(node)
            continue
        x, weight, scale, global_scale = projections[node.id]
        m, k = (dim.fixed_value for dim in tensor_of(x.type).shape)
        n = tensor_of(weight.type).shape[0].fixed_value
        if x.id not in activations:
            partial = precomputed_partials.get(x.id)
            if partial is None:
                partial = add("nn.nvfp4_amax_partials", (x,), f"{x.id}.nvfp4_amax",
                              partials=256 if m * k >= 2**22 else 128)
            quant = add("nn.nvfp4_quantize_activation", (x, partial), f"{x.id}.nvfp4_quantized",
                        store_multiplier=True)
            activations[x.id] = tuple(add("builtin.get_item", (quant,), f"{quant.id}.{i}", index=i)
                                      for i in range(3))
        packed = add("tensors.swap_nibbles", (weight,), f"{weight.id}.native_nibbles")
        bucket = nvfp4_tile_bucket(m, n, k)
        swizzled = node.attrs["swizzled"] and bucket in SM120_PROJECTION_TILES["swizzled_scales"]
        if node.attrs["swizzled"] and not swizzled:
            scales = add("tensors.unswizzle_block_scale", (scale,), f"{scale.id}.linear_scales", rows=n, groups=k // 16)
        else:
            scales = add("tensors.bitcast", (scale,), f"{scale.id}.scale_bytes", dtype=DType.UINT8)
        # The resident CUDA loader stores reciprocal FP32 scales. CUTLASS
        # consumes their reciprocals, which can differ by one ULP from the checkpoint.
        if global_scale.id not in calibrated_scales:
            one = add("builtin.splat_const", (), f"{global_scale.id}.unit",
                      result_type=global_scale.type, value=1.0)
            reciprocal = add("math.div", (one, global_scale), f"{global_scale.id}.reciprocal")
            calibrated_scales[global_scale.id] = add(
                "math.div", (one, reciprocal), f"{global_scale.id}.calibrated")
        calibrated = calibrated_scales[global_scale.id]
        replacement = replace(node, op="nn.nvfp4_dot_scaled_matmul",
                              inputs=tuple(v.id for v in (*activations[x.id], packed, scales, calibrated)),
                              attrs={"swizzled": swizzled, "activation_scale_is_multiplier": True},
                              metadata=_without_candidate(node))
        rewritten.add(node.id)
        result.append(replacement)

    points = tuple(p for p in module.selection_points if p.owner not in rewritten)
    point_ids = {p.id for p in points}
    return replace(module, nodes=tuple(result), selection_points=points,
                   selections=tuple(s for s in module.selections if s.point_id in point_ids))


def _plan_nvfp4_activation_quantization(projections, nodes, exposed_tuples, producers):
    for x, *_ in projections.values():
        m, k = (dim.fixed_value for dim in tensor_of(x.type).shape)
        partials = PRODUCER_AMAX_PARTIALS if m * k >= 2**22 else 128
        if x.op in ("nn.row_norm_scale", "nn.strided_swiglu"):
            producer = x
        elif x.op == "builtin.get_item" and x.attrs["index"] == 1:
            producer = nodes[x.inputs[0]]
            if producer.op != "nn.gated_residual_norm_scale" or producer.id in exposed_tuples:
                continue
        else:
            continue
        if (producer.id in producers or producer.attrs.get("amax_partials", 0)
                or not _is_broadcast(producer.type)
                or not all(_is_broadcast(nodes[arg].type) for arg in producer.inputs)):
            continue
        producers[producer.id] = (x.id, partials)
