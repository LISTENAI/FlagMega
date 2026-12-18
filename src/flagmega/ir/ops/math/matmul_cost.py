# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent work and traffic for local matrix projections."""

from collections.abc import Sequence

from flagmega.ir.core.model import IRType
from flagmega.ir.ops.core import OpCostFactors, _local_cost_type, tensor_nbytes
from flagmega.ir.ops.distributed.boxing import chip_local_bytes


def matmul_cost_factors(
    *,
    lhs_type: IRType,
    weight_types: Sequence[IRType],
    scale_types: Sequence[IRType],
    output_type: IRType,
    m: int,
    n: int,
    k: int,
    projections: int = 1,
    extra_elementwise_ops: int = 0,
    is_dp4a: bool = False,
    is_fp8: bool = False,
    is_fp32_strict: bool = False,
    extra_read_types: Sequence[IRType] = (),
) -> OpCostFactors | None:
    activation_bytes = tuple(chip_local_bytes(value) for value in (lhs_type, *extra_read_types))
    weight_bytes = tuple(tensor_nbytes(_local_cost_type(value)) for value in (*weight_types, *scale_types))
    output_bytes = tensor_nbytes(_local_cost_type(output_type))
    if None in (*activation_bytes, *weight_bytes, output_bytes):
        return None
    macs = projections * m * n * k
    tensor_core = not is_dp4a and m > 1 and not is_fp32_strict
    return OpCostFactors(
        elementwise_operations=extra_elementwise_ops,
        dp4a_mac_operations=macs if is_dp4a else 0,
        tensor_core_mac_operations=((macs + 1) // 2 if is_fp8 else macs) if tensor_core else 0,
        simt_fma_operations=macs if not (is_dp4a or tensor_core) else 0,
        chip_aggregate_memory_load_bytes=sum(activation_bytes),
        chip_global_memory_load_bytes=sum(weight_bytes),
        chip_global_memory_store_bytes=output_bytes,
    )


def projection_cost_factors(inputs, output_type, *, k_axis=1, weight_indexes=(1,),
                            scale_indexes=(), projections=1, epilogue_ops=0,
                            is_dp4a=False, is_fp8=False, is_fp32_strict=False,
                            packed_k=False, extra_read_indexes=()):
    lhs = _local_cost_type(inputs[0].type)
    output = _local_cost_type(output_type)
    weight = _local_cost_type(inputs[weight_indexes[0]].type)
    m, n = (dimension.value for dimension in output.shape)
    k = (weight if packed_k else lhs).shape[k_axis].value
    if None in (m, n, k):
        return None
    n *= getattr(output.dtype, "lane_count", 1)
    if packed_k:
        k *= weight.dtype.lane_count
    return matmul_cost_factors(
        lhs_type=inputs[0].type,
        weight_types=tuple(inputs[index].type for index in weight_indexes),
        scale_types=tuple(inputs[index].type for index in scale_indexes),
        output_type=output_type, m=m, n=n, k=k, projections=projections,
        extra_elementwise_ops=epilogue_ops * m * n,
        is_dp4a=is_dp4a, is_fp8=is_fp8, is_fp32_strict=is_fp32_strict,
        extra_read_types=tuple(inputs[index].type for index in extra_read_indexes),
    )
