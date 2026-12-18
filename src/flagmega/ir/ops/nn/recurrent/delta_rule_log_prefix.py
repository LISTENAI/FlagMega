# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Block-local log decay scan with explicit rounding topology.

Each block restarts the prefix. Each scan group uses a Hillis--Steele tree;
group totals are then propagated in order. Padding has alpha=1 and therefore
retains the last valid prefix. The CPU evaluator is an arithmetic reference,
not a bitwise oracle for a target's approximate log2 instruction.
"""

import math

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_tensor


@op_definition("nn.delta_rule_log_prefix", namespace="nn", functional_name="delta_rule_log_prefix",
               display_name="NN.DeltaRuleLogPrefix")
class DeltaRuleLogPrefix(OpDefinition):
    supports_broadcast_lifting = False
    alpha = input_parameter(is_tensor() & has_rank(2))
    block_size = attribute_parameter(default=64)
    scan_group_size = attribute_parameter(default=32)
    epsilon = attribute_parameter(default=1e-10)
    log2_mode = attribute_parameter(default="fast")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("block_size", "scan_group_size"):
            size = attrs[name]
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size & (size - 1):
                raise IRSchemaError(f"DeltaRuleLogPrefix {name} must be a positive power of two.")
        if attrs["scan_group_size"] > attrs["block_size"]:
            raise IRSchemaError("DeltaRuleLogPrefix scan_group_size must not exceed block_size.")
        epsilon = attrs["epsilon"]
        if isinstance(epsilon, bool) or not isinstance(epsilon,
                                                       (int, float)) or not math.isfinite(epsilon) or epsilon < 0:
            raise IRSchemaError("DeltaRuleLogPrefix epsilon must be finite and nonnegative.")
        attrs["epsilon"] = float(epsilon)
        if attrs["log2_mode"] not in ("fast", "accurate"):
            raise IRSchemaError("DeltaRuleLogPrefix log2_mode must be fast or accurate.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.alpha.type_of(inputs)
        alpha = tensor_of(source)
        if alpha.dtype != DType.FLOAT32:
            raise IRSchemaError("DeltaRuleLogPrefix alpha must have FP32 scalar elements.")
        if alpha.shape[1].is_fixed and alpha.shape[1].fixed_value <= 0:
            raise IRSchemaError("DeltaRuleLogPrefix requires positive heads.")
        block = attrs["block_size"]
        result = tensor_type("float32", ((alpha.shape[0] + block - 1) // block, alpha.shape[1], block))
        if isinstance(source, DistributedType):
            broadcast = SBP.broadcast()
            if source.partial is not None or source.axis_policies[0] != broadcast:
                raise IRSchemaError("DeltaRuleLogPrefix requires a materialized token axis, without partials.")
            return DistributedType(result, (broadcast, source.axis_policies[1], broadcast), source.placement)
        return result

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(tensor_of(node.type)),
                      notes=("block-local-grouped-log2-scan", "fp32-addition-tree"))


def delta_rule_log_prefix(alpha, *, block_size=64, scan_group_size=32, epsilon=1e-10, log2_mode='fast', torch):
    from flagmega.ir.ops.core import get_evaluation_helper

    return get_evaluation_helper("delta_rule_log_prefix")(
        alpha,
        block_size=block_size,
        scan_group_size=scan_group_size,
        epsilon=epsilon,
        log2_mode=log2_mode,
        torch=torch,
    )


__all__ = ["DeltaRuleLogPrefix"]
