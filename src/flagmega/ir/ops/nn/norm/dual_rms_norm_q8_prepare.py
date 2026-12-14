# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independently normalize the two NextN inputs and pack them in Q8_1 order."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import broadcast_ir_type
from flagmega.ir.model import DistributedType
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._iq4_q8 import Q8Contract, bind_q8_attributes
from flagmega.ir.ops.nn.norm.add_rms_norm_q8_prepare import (
    WIDTH, activation_geometry, complete_operands, normalize_rms_q8_attrs, normalized_bf16,
    q8_effect, q8_type, scale_matches_width,
)
from flagmega.ir.type_pattern import is_tensor


def dual_q8_type(rows, width=WIDTH):
    return q8_type(rows, 2 * width)


@op_definition("nn.dual_rms_norm_q8_prepare", namespace="nn", functional_name="dual_rms_norm_q8_prepare",
               display_name="NN.DualRMSNormQ8Prepare")
@bind_q8_attributes
class DualRMSNormQ8Prepare(Q8Contract):
    supports_broadcast_lifting = False
    left = input_parameter(is_tensor())
    left_scale = input_parameter(is_tensor())
    right = input_parameter(is_tensor())
    right_scale = input_parameter(is_tensor())
    epsilon = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        return normalize_rms_q8_attrs(super().normalize_attrs(attributes))

    @classmethod
    def infer_type(cls, inputs, attrs):
        left, left_scale, right, right_scale = (node.type for node in inputs)
        geometry = activation_geometry(left)
        width = attrs["logical_k"] // 2
        if (geometry is None or activation_geometry(right) != geometry or geometry[1] * 2 != attrs["logical_k"]
                or not scale_matches_width(left_scale, width) or not scale_matches_width(right_scale, width)
                or not complete_operands(left, left_scale, right, right_scale)):
            raise IRSchemaError("Dual RMSNorm Q8 requires matching BF16 rows and complete FP32 scales.")
        packed = dual_q8_type(geometry[0], width)
        return broadcast_ir_type(packed, left.placement) if isinstance(left, DistributedType) else packed

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return q8_effect(attrs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        import torch

        from flagmega.evaluator.iq4_q8 import evaluate_prepare

        left, left_scale, right, right_scale = arguments
        epsilon = node.attrs["epsilon"]
        width = node.attrs["logical_k"] // 2

        def normalize(value, scale):
            stats = value.reshape(-1, width).float().square().sum(dim=1)
            return normalized_bf16(value, stats, scale, epsilon)

        return evaluate_prepare(node, torch.cat((normalize(left, left_scale), normalize(right, right_scale)), dim=1),
                                context)
