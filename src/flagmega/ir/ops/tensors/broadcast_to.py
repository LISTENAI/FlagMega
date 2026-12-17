# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit broadcasting keeps elementwise operand ABIs unambiguous."""

from flagmega.errors import IRSchemaError, NumpyMaterializationUnsupported
from flagmega.ir.dim_expr import Dimension
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DistributedType, SBP, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import DType, VectorType


@op_definition("tensors.broadcast_to", namespace="tensors", functional_name="broadcast_to",
               display_name="Tensors.BroadcastTo")
class BroadcastTo(OpDefinition):
    const_evaluable = True
    numpy_materializable = True
    value = input_parameter(is_tensor())
    shape = attribute_parameter()
    output_lanes = attribute_parameter(default=None)
    output_dtype = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        shape = attrs["shape"]
        if not isinstance(shape, (tuple, list)) or any(
                not (type(extent) is int and extent >= 0
                     or isinstance(extent, Dimension) and extent.minimum is not None and extent.minimum >= 0)
                for extent in shape):
            raise IRSchemaError("BroadcastTo shape must contain nonnegative dimensions.")
        shape = tuple(extent.fixed_value if isinstance(extent, Dimension) and extent.is_fixed else extent
                      for extent in shape)
        lanes = attrs["output_lanes"]
        if lanes is not None:
            if not isinstance(lanes, (tuple, list)) or any(
                    isinstance(lane, bool) or not isinstance(lane, int) or lane <= 0 for lane in lanes):
                raise IRSchemaError("BroadcastTo output_lanes must contain positive integers.")
            lanes = tuple(lanes)
        dtype = attrs["output_dtype"]
        if dtype is not None:
            try:
                dtype = DType(dtype).value
            except (TypeError, ValueError) as error:
                raise IRSchemaError("BroadcastTo output_dtype must be a scalar dtype.") from error
        return {"shape": shape, "output_lanes": lanes, "output_dtype": dtype}

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items() if value is not None}

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        value = tensor_of(source)
        input_lanes = getattr(value.dtype, "lanes", ())
        lanes = input_lanes if attrs.get("output_lanes") is None else tuple(attrs["output_lanes"])
        if len(lanes) < len(input_lanes) or any(old not in (1, new)
                                                for old, new in zip(reversed(input_lanes), reversed(lanes))):
            raise IRSchemaError("BroadcastTo vector element lanes are not broadcastable to output_lanes.")
        element_type = DType(attrs["output_dtype"]) if attrs.get("output_dtype") else (
            value.dtype.elem_type if isinstance(value.dtype, VectorType) else value.dtype)
        output = tensor_type(VectorType(element_type, lanes) if lanes else element_type, attrs["shape"])
        offset = output.rank - value.rank
        if offset < 0 or any(old != new and old != tensor_type(value.dtype, (1, )).shape[0]
                             for old, new in zip(value.shape, output.shape[offset:])):
            raise IRSchemaError("BroadcastTo source is not broadcastable to the requested shape.")
        if not isinstance(source, DistributedType):
            return output
        if any(old != new and policy != SBP.broadcast()
               for old, new, policy in zip(value.shape, output.shape[offset:], source.axis_policies)):
            raise IRSchemaError("Expanding a split BroadcastTo axis requires explicit Boxing.")
        return DistributedType(output, (SBP.broadcast(), ) * offset + source.axis_policies, source.placement,
                               source.partial, source.exclusive)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.value.read(arguments)
        tensor = tensor_of(node.type)
        lanes = getattr(tensor.dtype, "lanes", ())
        source = tensor_of(context.types[cls.value.read(node.inputs)])
        shape = tuple(dim.fixed_value if dim.is_fixed else dim.evaluate(context.dimension_bindings)
                      for dim in tensor.shape)
        dtype = tensor.dtype.elem_type if lanes else tensor.dtype
        return (value.to(context.torch_dtype(dtype))
                .reshape(_input_physical_shape(value.shape, source, tensor)).expand((*shape, *lanes)).contiguous())

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        import numpy as np
        tensor = tensor_of(node.type)
        source = tensor_of(context.types[cls.value.read(node.inputs)])
        value = cls.value.read(arguments)
        shape = tuple(dim.fixed_value for dim in tensor.shape)
        if node.attrs.get("output_dtype"):
            src_dtype = source.dtype.elem_type if isinstance(source.dtype, VectorType) else source.dtype
            dst_dtype = tensor.dtype.elem_type if isinstance(tensor.dtype, VectorType) else tensor.dtype
            if src_dtype == DType.BFLOAT16 and dst_dtype == DType.FLOAT32:
                value = (value.astype(np.uint32) << 16).view(np.float32)
            elif src_dtype != dst_dtype:
                raise NumpyMaterializationUnsupported("BroadcastTo NumPy casting requires BF16 to FP32.")
        return context.as_contiguous(
            np.broadcast_to(value.reshape(_input_physical_shape(value.shape, source, tensor)),
                            (*shape, *getattr(tensor.dtype, "lanes", ()))))

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(tensor_of(node.type)), notes=("broadcast", ))


def _input_physical_shape(shape, source, result):
    """Broadcast outer tensor axes and element lanes independently."""
    old_lanes, new_lanes = getattr(source.dtype, "lanes", ()), getattr(result.dtype, "lanes", ())
    return ((1, ) * (result.rank - source.rank) + tuple(shape[:source.rank]) + (1, ) *
            (len(new_lanes) - len(old_lanes)) + old_lanes)
