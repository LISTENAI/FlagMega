# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP32 router projection for decode and batched prefill."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, logical_type, tensor_type
from flagmega.ir.ops.core import OpDefinition, input_parameter, op_definition
from flagmega.ir.ops.math.matmul_cost import projection_cost_factors
from flagmega.ir.schemas.router_layout import INPUT_ALIGNMENT as INPUT_ALIGNMENT
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, placement_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("nn.fp32_router_logits", namespace="nn", functional_name="fp32_router_logits")
class Fp32RouterLogits(OpDefinition):
    """Project contiguous activations into independent FP32 logits."""

    activation = input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)
    weights = input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return projection_cost_factors(inputs, return_type, is_fp32_strict=True)

    @classmethod
    def infer_type(cls, inputs, attrs):
        activation = cls.activation.type_of(inputs)
        weights = cls.weights.type_of(inputs)
        source, weight = map(logical_type, (activation, weights))
        if (source.dtype not in (DType.FLOAT32, DType.BFLOAT16) or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or source.rank != 2 or weight.rank != 2
                or not all(dim.is_fixed for dim in (*source.shape[1:], *weight.shape))):
            raise IRSchemaError("FP32 router logits require fixed feature dimensions and FP32 or BF16 operands.")
        rows, hidden_dim = source.shape
        hidden = hidden_dim.fixed_value
        experts, weight_hidden = (dim.fixed_value for dim in weight.shape)
        if (rows.minimum is None or rows.minimum < 1 or rows.maximum is None
                or (rows.value != 1 and (source.dtype != DType.FLOAT32 or weight.dtype != DType.BFLOAT16))
                or hidden < 2 or hidden % 2 or experts < 1 or weight_hidden != hidden
                or source != tensor_type(source.dtype, (rows, hidden))
                or weight != tensor_type(weight.dtype, (experts, hidden))):
            raise IRSchemaError("FP32 router logits require contiguous rows and aligned weights.")
        result = tensor_type(DType.FLOAT32, (rows, experts))
        placement = placement_of(activation, weights)
        if placement is None:
            return result
        if any(count != 1 for count in placement.hierarchy) or not all(
            all_broadcast(value) for value in (activation, weights)
        ):
            raise IRSchemaError("FP32 router logits require one complete buffer owner.")
        return broadcast_ir_type(result, placement)
