# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline Q6_K storage for BF16 projection weights."""

from flagmega.errors import EvaluationError, IRSchemaError, IRVerificationError
from flagmega.ir import DType, TensorType, tensor_type
from flagmega.ir.ops.core import OpDefinition, get_definition, input_parameter, op_definition
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from flagmega.ir.type_pattern import is_tensor


Q6_K_ELEMENTS = block_elements("Q6_K")
Q6_K_BYTES = BLOCK_BYTES["Q6_K"]


def _least_squares_group_scales(values, torch):
    """Fit a signed scale to the six-bit grid for each group of 16 weights."""
    peaks = values.abs().argmax(dim=-1, keepdim=True)
    extreme = values.gather(-1, peaks)
    inverse = torch.where(extreme != 0, -32 / extreme, 0)
    codes = (values * inverse).round().clamp_(-32, 31)
    products = (values * codes).sum(dim=-1, dtype=torch.float64)
    squares = codes.square().sum(dim=-1).clamp_min_(1)
    return products / squares


def q6_k_weight_type(weight):
    if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)
            or weight.shape[-1].fixed_value % Q6_K_ELEMENTS):
        raise IRSchemaError("PackQ6KWeight requires a fixed BF16 matrix with complete groups of 256.")
    n, k = (dim.fixed_value for dim in weight.shape)
    return tensor_type(DType.UINT8, (n, k // Q6_K_ELEMENTS * Q6_K_BYTES))


@op_definition("nn.pack_q6_k_weight", namespace="nn", functional_name="pack_q6_k_weight",
               display_name="NN.PackQ6KWeight")
class PackQ6KWeight(OpDefinition):
    const_evaluable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        return q6_k_weight_type(cls.weight.type_of(inputs))

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError("PackQ6KWeight requires a constant weight source.", node_id=node.id)

    @classmethod
    def evaluate(cls, node, arguments, context):
        torch = context.torch
        weight = cls.weight.read(arguments)
        n, k = weight.shape
        groups = k // Q6_K_ELEMENTS
        packed = torch.empty((n, groups, Q6_K_BYTES), dtype=torch.uint8, device=weight.device)
        rows = max(1, (1 << 20) // k)
        for first in range(0, n, rows):
            last = min(first + rows, n)
            values = weight[first:last].float().reshape(last - first, groups, 16, 16)
            steps = _least_squares_group_scales(values, torch)
            extreme = steps.gather(-1, steps.abs().argmax(dim=-1, keepdim=True))
            block_scale = extreme / 127
            factor = block_scale.to(torch.float16)
            if not torch.isfinite(factor).all():
                raise EvaluationError("PackQ6KWeight requires finite FP16 block scales.")
            multiplier = (steps / torch.where(block_scale != 0, block_scale, 1)).round().clamp(-128, 127)
            effective_scale = (factor.float() * multiplier)[..., None]
            divisor = torch.where(effective_scale != 0, effective_scale, 1)
            codes = (torch.where(effective_scale != 0, values / divisor, 0).round()
                     .clamp(-32, 31).add(32).to(torch.uint8))
            # Each half-block stores four 32-code lanes. Two lanes share a
            # low-nibble byte and all four share a high-bit byte.
            a, b, c, d = codes.reshape(last - first, groups, 2, 4, 32).unbind(-2)
            low = torch.stack(((a & 15) | ((c & 15) << 4), (b & 15) | ((d & 15) << 4)), dim=-2)
            high = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6)
            packed[first:last, :, :128] = low.reshape(last - first, groups, 128)
            packed[first:last, :, 128:192] = high.reshape(last - first, groups, 64)
            packed[first:last, :, 192:208] = multiplier.to(torch.int8).view(torch.uint8)
            packed[first:last, :, 208:] = factor.contiguous().view(torch.uint8)
        return packed.reshape(n, groups * Q6_K_BYTES)
