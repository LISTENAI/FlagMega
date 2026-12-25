# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful dilated depthwise convolution of PLE normalized values."""

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import Effect, IRType, Node, TensorType, TupleType, effect
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.schemas.states.ple import PLE_STATE_REF_KIND
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_ref, is_tensor


@op_definition(
    "nn.ple_convolution",
    namespace="nn",
    functional_name="ple_convolution",
    display_name="NN.PleConvolution",
)
class PleConvolution(OpDefinition):
    """Dilated depthwise convolution over the PLE history state, SiLU-activated."""

    normalized = input_parameter(is_tensor() & has_rank(2))
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(history=MemoryEffect.READ_WRITE))
    # Checkpoints store depthwise Conv1D weights as [channels, 1, kernel].
    conv_weight = input_parameter(is_tensor())
    conv_kernel_size = attribute_parameter()
    dilation = attribute_parameter(default=1)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        kernel = int(attrs["conv_kernel_size"])
        dilation = int(attrs.get("dilation", 1))
        if kernel < 2:
            raise IRSchemaError("PleConvolution conv_kernel_size must be at least two.")
        if dilation < 1:
            raise IRSchemaError("PleConvolution dilation must be at least one.")
        return {**attrs, "conv_kernel_size": kernel, "dilation": dilation}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        normalized_type = cls.normalized.type_of(inputs)
        state_type = cls.state.type_of(inputs)
        conv_weight_type = cls.conv_weight.type_of(inputs)
        normalized = tensor_of(normalized_type)
        conv_weight = tensor_of(conv_weight_type)
        kernel = int(attrs["conv_kernel_size"])
        dilation = int(attrs.get("dilation", 1))
        if conv_weight.rank not in (2, 3):
            raise IRSchemaError("PleConvolution weight must be rank 2 or checkpoint rank 3.")
        if normalized.shape[1] != conv_weight.shape[0] or conv_weight.shape[-1].fixed_value != kernel:
            raise IRSchemaError("PleConvolution channels and convolution weight shape do not match.")
        if state_type.name != PLE_STATE_REF_KIND:
            raise IRSchemaError("PleConvolution requires a configured PLE state reference.")
        history = dict(state_type.fields)["history"]
        if (not isinstance(history, TensorType) or history.rank != 3
                or int(history.shape[1].fixed_value) != (kernel - 1) * dilation):
            raise IRSchemaError("PleConvolution history must hold (kernel - 1) * dilation rows.")
        if int(history.shape[0].fixed_value) != 1:
            raise IRSchemaError("PleConvolution requires the one-layer state view.")
        return TupleType((normalized_type, state_type))

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        del inputs, attrs
        return effect("read_write", "ple_state")

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        del node
        return OpCost(
            flops=None,
            bytes_read=None,
            bytes_written=None,
            notes=("stateful-dilated-depthwise-convolution",),
        )


__all__ = ["PleConvolution"]
