# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IR op sets and legality predicates for kernel fusion."""

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import DistributedType, DType, NoneType, TensorType, TupleType, VectorType, type_from_data
from flagmega.ir.fusion.model import Fusion, iter_fusions
from flagmega.ir.fusion.op_fusion import has_ops, has_partial_type, semantic_inputs
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types.distributed_inference import tensor_of

ELEMENTWISE_OP_NAMES = frozenset({
    "math.add", "math.mul", "math.div", "math.exp", "math.sigmoid", "math.silu", "nn.elu",
    "math.vectorized_binary", "math.vectorized_unary", "tensors.cast", 'ftt.vectorized_cast'})

POINTWISE_OPS = frozenset(
    {
        "math.add",
        "math.mul",
        "math.div",
        "math.sigmoid",
        "math.silu",
        "math.vectorized_binary",
        "math.vectorized_unary",
        "tensors.cast",
        "ftt.vectorized_cast",
    }
)
FUSION_FAMILIES = {
    **{op: "elementwise" for op in POINTWISE_OPS},
    "nn.softmax": "softmax",
    "tensors.broadcast_to": "broadcast_to",
    "math.reduce_sum": "reduce_sum",
    "distributed.boxing": "distributed_boxing",
    "distributed.force_boxing": "distributed_boxing",
    "ftt.vectorized_add_norm_stats": "vectorized_add_norm_stats",
}
_EXPRESSIONS = POINTWISE_OPS | {"builtin.splat_const", "builtin.scalar_const"}


def decode_fusion_attrs(attrs):

    def decode(value):
        if isinstance(value, Mapping):
            if set(value) == {"$fusion"}:
                return Fusion.from_data(value["$fusion"])
            if set(value) == {"$ir_type"}:
                return type_from_data(value["$ir_type"])
            return {key: type_from_data(item) if key == "new_type" and isinstance(item, Mapping)
                    and item.get("kind") in {"tensor", "distributed", "tuple", "ref", "none"}
                    else decode(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(decode(item) for item in value)
        return value

    return decode(attrs)


def vector_axes(attrs, rank=None):
    from flagmega.ir.ops.tensors.pack import normalize_axes

    def normalized(value):
        return tuple(value) if rank is None else normalize_axes(tuple(value), rank)

    axes = set()
    if "vectorize_axes" in attrs:
        axes.add(normalized(attrs["vectorize_axes"]))
    for body in iter_fusions(attrs):
        for node in body.nodes[1:]:
            if node.op == 'ftt.vectorized_cast':
                axes.add(normalized(node.attrs["vectorize_axes"]))
    if len(axes) > 1:
        raise CodegenError("Fusion vectorized casts require one coherent logical axis mapping.")
    return next(iter(axes), ())


def require_fusion(node, inputs, *, family=None):
    if not has_ops(node.attrs):
        return
    expected = FUSION_FAMILIES.get(node.op)
    if expected is None and _producer_widening_cast(node, inputs):
        expected = "embedding" if node.op == "nn.embedding" else "dense_matmul"
    if expected is None and _packed_accumulator_cast(node, inputs):
        # Dense kernels accumulate in FP32 and round at the final store.
        # Keep this explicit boundary separate from automatic generic fusion:
        # no arbitrary MatMul PreOps/PostOps emitter is implied here.
        expected = "dense_matmul"
    if expected is None or (family is not None and family != expected):
        raise CodegenError(f"No PreOps/PostOps boundary emitter for {node.op} / {family}.")
    if expected == "distributed_boxing":
        target = node.attrs["new_type"]
        if (node.attrs.get("pre_ops") or len(inputs) != 1 or inputs[0].type == target
                or any(not isinstance(kind, (TensorType, DistributedType))
                       or getattr(kind, "partial", None) is not None or getattr(kind, "exclusive", None) is not None
                       for kind in (inputs[0].type, target))):
            raise CodegenError("Numeric Boxing fusion requires a materialized tensor ownership copy with PostOps only.")
    raw_type = node.type
    if expected == "vectorized_add_norm_stats":
        definition = get_definition(node.op)
        operands = semantic_inputs(definition, inputs, node.attrs)
        if (
            node.attrs.get("post_ops")
            or not isinstance(node.type, TupleType)
            or len(node.type.fields) != 2
            or any(has_partial_type(value.type) for value in (*inputs, *operands))
        ):
            raise CodegenError(
                "VectorizedAddNormStats supports materialized input PreOps and two explicit outputs only."
            )
        raw_type = node.type.fields[0]
    types = [value.type for value in inputs] + [raw_type]
    for value_type in types:
        if isinstance(value_type, DistributedType) and value_type.partial is not None:
            raise CodegenError("PreOps/PostOps require materialized values, not partial reductions.")
    _verify_register_fusion_bodies(node, expected)
    if node.op == "math.vectorized_binary" and any(
            key in node.attrs for key in ("lhs_pack", "rhs_pack", "result_unpack")):
        # Packed operand reads use the binary result's lane geometry. A
        # regrouping cast must keep its own traversal and result buffer.
        for body in node.attrs.get("post_ops", ()):
            if body is not None and _coordinate_geometry(body.input_type) != _coordinate_geometry(body.output_type):
                raise CodegenError("Packed binary PostOps must preserve result lane geometry.")
    vector_axes(node.attrs, tensor_of(raw_type).rank)
    definition = get_definition(node.op)
    inferred = definition.infer_call_type(inputs, node.attrs)
    if inferred != node.type:
        raise CodegenError("Fused call type disagrees with its semantic boundaries.")


def _verify_register_fusion_bodies(node, expected):
    for body in iter_fusions(node.attrs):
        if expected in {"broadcast_to", "reduce_sum", "distributed_boxing"} and not _coordinate_preserving_casts(body):
            raise CodegenError("Broadcast/reduction/Boxing fusion requires coordinate-preserving numeric casts.")
        for value in body.nodes[1:]:
            if value.op not in _EXPRESSIONS or has_ops(value.attrs):
                raise CodegenError(f"Fusion expression {value.op!r} has no register emitter.")
        # Softmax has a scalar-axis load/store contract. Typed-vector repacking
        # is supported by elementwise's coordinate mapper, not by this kernel.
        if expected == "softmax" and any(isinstance(tensor_of(value.type).dtype, VectorType) for value in body.nodes):
            raise CodegenError("Softmax fusion requires scalar element types.")


def _coordinate_geometry(kind):
    tensor = tensor_of(kind)
    dtype = VectorType(DType.FLOAT32, tensor.dtype.lanes) if isinstance(tensor.dtype, VectorType) else DType.FLOAT32
    tensor = replace(tensor, dtype=dtype)
    return replace(kind, tensor=tensor) if isinstance(kind, DistributedType) else tensor


def _coordinate_preserving_casts(body):
    return all(
        value.op in {"tensors.cast", "ftt.vectorized_cast"}
        and _coordinate_geometry(value.type) == _coordinate_geometry(body.input_type)
        for value in body.nodes[1:]
    )


def _packed_accumulator_cast(node, inputs):
    post = node.attrs.get("post_ops", ())
    if (node.op != 'ftt.packed_matmul' or node.attrs.get("pre_ops") or len(post) != 1 or post[0] is None
            or node.attrs.get("fused_reduce", False) or DType(node.attrs.get("output_data_type")) is not DType.FLOAT32
            or len(inputs) != 4 or any(not isinstance(value.type, NoneType) for value in inputs[2:])):
        return False
    body = post[0]
    if (len(body.nodes) != 2 or body.nodes[-1].op not in {"tensors.cast", 'ftt.vectorized_cast'}
            or body.nodes[-1].inputs != (body.parameter.id,)):
        return False
    if body.nodes[-1].op == 'ftt.vectorized_cast':
        rank = tensor_of(body.input_type).rank
        if any(axis % rank != rank - 1 for axis in body.nodes[-1].attrs["vectorize_axes"]):
            return False

    def scalar(kind):
        dtype = tensor_of(kind).dtype
        return dtype.elem_type if isinstance(dtype, VectorType) else dtype

    return (scalar(inputs[0].type) is DType.BFLOAT16 and scalar(inputs[1].type) is DType.BFLOAT16
            and scalar(body.input_type) is DType.FLOAT32 and scalar(body.output_type) is DType.BFLOAT16)


def _producer_widening_cast(node, inputs):
    post = node.attrs.get("post_ops", ())
    if (node.op not in {"nn.embedding", 'ftt.packed_matmul'} or node.attrs.get("pre_ops")
            or len(post) != 1 or post[0] is None):
        return False
    body = post[0]
    if (len(body.nodes) != 2 or body.nodes[-1].op not in {"tensors.cast", 'ftt.vectorized_cast'}
            or scalar_type(body.input_type) is not DType.BFLOAT16
            or scalar_type(body.output_type) is not DType.FLOAT32
            or not _coordinate_preserving_casts(body)):
        return False
    if node.op == "nn.embedding":
        return len(inputs) == 2 and (node.attrs.get("weight_encoding") is not None
                                     or scalar_type(inputs[1].type) is DType.BFLOAT16)
    return (len(inputs) == 4 and all(isinstance(value.type, NoneType) for value in inputs[2:])
            and not node.attrs.get("fused_reduce", False)
            and node.attrs.get("output_data_type") == DType.BFLOAT16.value
            and all(scalar_type(value.type) is DType.BFLOAT16 for value in inputs[:2]))


def _can_fuse_producer_widening(node, module):
    return (_producer_widening_cast(node, tuple(module.node_map[name] for name in node.inputs))
            and can_fuse(node, module))


def can_fuse(node, module):
    try:
        require_fusion(node, tuple(module.node_map[value] for value in node.inputs))
    except (CodegenError, IRSchemaError, ValueError):
        return False
    return True


def scalar_type(value_type):
    dtype = tensor_of(value_type).dtype
    return dtype.elem_type if isinstance(dtype, VectorType) else dtype
