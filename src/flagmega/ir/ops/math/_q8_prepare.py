# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner maps and local costs for quantizing complete Q8 groups."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DistributedType, SBP
from flagmega.ir.distributed_type import SBPSplit
from flagmega.ir.distributed_type import scale_split_units
from flagmega.ir.ops.core import OpCostFactors, _local_cost_type, tensor_elements, tensor_nbytes
from flagmega.ir.ops.math._quantized import aligned_quantized_split


def q8_prepare_output(source, output, numerator, denominator, alignment):
    if not isinstance(source, DistributedType):
        return output
    if source.partial is not None or source.exclusive is not None:
        raise IRSchemaError("Q8 preparation requires complete input shards.")
    rows, k = source.axis_policies
    if isinstance(k, SBPSplit):
        if not aligned_quantized_split(source, 1, alignment):
            raise IRSchemaError("Q8 preparation split must preserve each quantization group.")
        k = scale_split_units(k, numerator, denominator)
        if k is None:
            raise IRSchemaError("Q8 preparation split cannot be expressed in record units.")
    return DistributedType(output, (rows, k) + (SBP.broadcast(),) * (output.rank - 2), source.placement)


def q8_prepare_inputs(output, source, numerator, denominator):
    if (not isinstance(output, DistributedType) or output.partial is not None or output.exclusive is not None
            or any(policy != SBP.broadcast() for policy in output.axis_policies[2:])):
        return ()
    rows, k = output.axis_policies[:2]
    if isinstance(k, SBPSplit):
        k = scale_split_units(k, denominator, numerator)
        if k is None:
            return ()
    try:
        return ((DistributedType(tensor_of(source), (rows, k), output.placement),),)
    except IRSchemaError:
        return ()


def q8_prepare_cost(inputs, return_type):
    source = _local_cost_type(inputs[0].type)
    output = _local_cost_type(return_type)
    elements = tensor_elements(source)
    read, written = tensor_nbytes(source), tensor_nbytes(output)
    if None in (elements, read, written):
        return None
    return OpCostFactors(
        elementwise_operations=6 * elements,
        chip_global_memory_load_bytes=read,
        chip_global_memory_store_bytes=written,
    )
