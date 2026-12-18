# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lossless projection promotion with exact packed-coordinate preservation."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import Node
from flagmega.ir.ops.core import get_definition
from flagmega.ir.ops.tensors.cast import Cast
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def promoted_projection_type(source_type, result_type):
    """Return the promoted type, preserving split units and any partial axes.

    This is a type/layout proof, not permission to commute a cast through a
    collective. A local epilogue must additionally prove full type equality.
    The projection's declared output dtype determines rounding before residual
    addition. Equal element dtypes may regroup contiguous final-axis lanes.
    """
    if source_type == result_type:
        return source_type
    source, result = tensor_of(source_type), tensor_of(result_type)
    if source == result:
        return source_type
    source_dtype = source.dtype.elem_type if isinstance(source.dtype, VectorType) else source.dtype
    result_dtype = result.dtype.elem_type if isinstance(result.dtype, VectorType) else result.dtype
    if ((source_dtype, result_dtype) not in {(DType.BFLOAT16, DType.FLOAT32), (DType.FLOAT32, DType.FLOAT32),
                                             (DType.BFLOAT16, DType.BFLOAT16)} or source.rank != result.rank):
        return None
    operand = Node("<projection>", "builtin.var", (), source_type, attrs={"name": "<projection>"})
    try:
        if isinstance(source.dtype, VectorType) and isinstance(result.dtype, VectorType):
            vectorized_cast = get_definition("ftt.vectorized_cast")
            attrs = vectorized_cast.normalize_attrs({"new_type": result.dtype, "vectorize_axes": (-1, )})
            promoted = vectorized_cast.infer_type((operand, ), attrs)
        elif not isinstance(source.dtype, VectorType) and not isinstance(result.dtype, VectorType):
            promoted = Cast.infer_type((operand, ), Cast.normalize_attrs({"dtype": result.dtype}))
        else:
            return None
    except IRSchemaError:
        return None
    return promoted if tensor_of(promoted) == result else None


def is_projection_promotion(node, nodes):
    return (node.op in {"tensors.cast", "ftt.vectorized_cast", "tensors.bitcast"}
            and promoted_projection_type(nodes[node.inputs[0]].type, node.type) == node.type)
