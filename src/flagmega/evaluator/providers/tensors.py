# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for tensors operators."""

from __future__ import annotations

from flagmega.ir.ops.tensors.broadcast_to import _input_physical_shape
from flagmega.ir.ops.tensors.pack import _pack_axes
from flagmega.ir.ops.tensors.unpack import _unpack_axes
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.tensor_geometry import pack_physical as pack_physical
from flagmega.ir.types.tensor_geometry import unpack_physical as unpack_physical


def evaluate_bitcast(cls, node, arguments, context):
    value = cls.value.read(arguments).contiguous()
    source = tensor_of(context.types[cls.value.read(node.inputs)])
    target = tensor_of(node.type)
    target_dtype = context.torch_dtype(target.dtype)
    reinterpreted = value.view(target_dtype)

    source_outer = tuple(int(value.shape[index]) for index in range(source.rank))
    if source.rank == 0:
        target_outer = () if target.rank == 0 else (
            source.dtype.itemsize // target.dtype.itemsize,
        )
    else:
        target_outer = list(source_outer)
        target_outer[-1] = (
            target_outer[-1]
            * source.dtype.itemsize
            // target.dtype.itemsize
        )
        target_outer = tuple(target_outer)
    lanes = target.dtype.lanes if isinstance(target.dtype, VectorType) else ()
    return reinterpreted.reshape((*target_outer, *lanes))


def evaluate_broadcast_to(cls, node, arguments, context):
    value = cls.value.read(arguments)
    tensor = tensor_of(node.type)
    lanes = getattr(tensor.dtype, "lanes", ())
    source = tensor_of(context.types[cls.value.read(node.inputs)])
    shape = tuple(dim.fixed_value if dim.is_fixed else dim.evaluate(context.dimension_bindings)
                  for dim in tensor.shape)
    dtype = tensor.dtype.elem_type if lanes else tensor.dtype
    return (value.to(context.torch_dtype(dtype))
            .reshape(_input_physical_shape(value.shape, source, tensor)).expand((*shape, *lanes)).contiguous())


def evaluate_cast(cls, node, arguments, context):
    return cls.value.read(arguments).to(
        dtype=context.torch_dtype(tensor_of(node.type).dtype)
    )


def evaluate_concat(cls, node, arguments, context):
    axis = normalize_axis(node.attrs["axis"], tensor_of(node.type).rank)
    return context.torch.cat(tuple(arguments), dim=axis).contiguous()


def evaluate_encode_u8_as_f16(cls, node, arguments, context):
    return cls.value.read(arguments).to(context.torch_dtype(DType.FLOAT16)).add_(256)


def evaluate_gather(cls, node, arguments, context):
    value = cls.value.read(arguments)
    indices = cls.indices.read(arguments)
    axis = int(node.attrs["axis"])
    if indices.dtype in (context.torch_dtype(DType.INT32), ):
        indices = indices.to(context.torch_dtype(DType.INT64))
    if axis in (0, -value.ndim) and indices.ndim == 1 and value.ndim > 1:
        return value.index_select(0, indices)
    return value.gather(axis, indices)


def evaluate_pack(cls, node, arguments, context):
    value = cls.value.read(arguments)
    input_type = tensor_of(context.types[cls.value.read(node.inputs)])
    lanes = tuple(int(item) for item in node.attrs["lanes"])
    axes = _pack_axes(node.attrs, len(lanes), input_type.rank)
    old_lanes = input_type.dtype.lanes if isinstance(input_type.dtype, VectorType) else ()
    return pack_physical(value, input_type.rank, lanes, axes, old_lanes)


def evaluate_pad(cls, node, arguments, context):
    value = cls.value.read(arguments)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    pads = tuple(int(item) for item in node.attrs["pad_end"])
    output_shape = list(value.shape)
    for axis, pad in enumerate(pads):
        output_shape[axis] += pad
    output = value.new_full(tuple(output_shape), node.attrs["pad_value"])
    slices = tuple(slice(0, int(value.shape[axis])) for axis in range(value_type.rank))
    output[slices] = value
    return output


def evaluate_permute(cls, node, arguments, context):
    value = cls.value.read(arguments)
    outer_axes = tuple(int(axis) for axis in node.attrs["axes"])
    # VectorType lanes are physical trailing dimensions, not logical
    # tensor axes named by this op.  Preserve them after permuting only the
    # outer tensor rank.
    lane_axes = tuple(range(len(outer_axes), value.ndim))
    return value.permute(*outer_axes, *lane_axes).contiguous()


def evaluate_reshape(cls, node, arguments, context):
    value = cls.value.read(arguments)
    input_type = tensor_of(context.types[cls.value.read(node.inputs)])
    output_type = tensor_of(node.type)
    shape = tuple(dimension.evaluate(context.dimension_bindings) for dimension in output_type.shape)
    lane_shape = (
        tuple(int(lane) for lane in input_type.dtype.lanes)
        if hasattr(input_type.dtype, "lanes")
        else ()
    )
    return value.reshape((*shape, *lane_shape)).contiguous()


def evaluate_slice(cls, node, arguments, context):
    value = cls.value.read(arguments)
    tensor = tensor_of(context.types[cls.value.read(node.inputs)])
    for axis in cls.dynamic_last_axes(tensor, node.attrs):
        value = value.narrow(axis, value.shape[axis] - 1, 1)
    for axis, indices in cls.ranges(tensor, node.attrs):
        index = context.torch.tensor(list(indices), dtype=context.torch.int64, device=value.device)
        value = value.index_select(axis, index)
    return value.contiguous()


def evaluate_slice_to_shape(cls, node, arguments, context):
    value = cls.value.read(arguments)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    shape = tuple(int(item) for item in node.attrs["shape"])
    slices = tuple(slice(0, extent) for extent in shape)
    slices += tuple(slice(None) for _ in range(value.ndim - value_type.rank))
    return value[slices].contiguous()


def evaluate_top_k(cls, node, arguments, context):
    value = cls.value.read(arguments)
    axis = int(node.attrs["axis"])
    # A sorted result also satisfies sorted=False's unspecified ordering.
    # Stable sort implements ONNX/nncase's lower-index tie rule explicitly;
    # torch.topk alone does not guarantee it.
    order = context.torch.argsort(value, dim=axis, descending=node.attrs["largest"], stable=True)
    indices = order.narrow(axis, 0, node.attrs["k"])
    if axis in (0, -value.ndim) and indices.ndim == 1 and value.ndim > 1:
        return value.index_select(0, indices)
    return value.gather(axis, indices), indices.to(context.torch_dtype(DType(node.attrs["index_dtype"])))


def evaluate_unpack(cls, node, arguments, context):
    value = cls.value.read(arguments)
    input_type = tensor_of(context.types[cls.value.read(node.inputs)])
    assert isinstance(input_type.dtype, VectorType)
    axes = _unpack_axes(node.attrs, input_type)
    return unpack_physical(value, input_type.rank, input_type.dtype.lanes, axes)


HANDLERS = {
    "tensors.bitcast": evaluate_bitcast,
    "tensors.broadcast_to": evaluate_broadcast_to,
    "tensors.cast": evaluate_cast,
    "tensors.concat": evaluate_concat,
    "tensors.encode_u8_as_f16": evaluate_encode_u8_as_f16,
    "tensors.gather": evaluate_gather,
    "tensors.pack": evaluate_pack,
    "tensors.pad": evaluate_pad,
    "tensors.permute": evaluate_permute,
    "tensors.reshape": evaluate_reshape,
    "tensors.slice": evaluate_slice,
    "tensors.slice_to_shape": evaluate_slice_to_shape,
    "tensors.top_k": evaluate_top_k,
    "tensors.unpack": evaluate_unpack,
}
