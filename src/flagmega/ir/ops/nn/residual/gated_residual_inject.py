# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate a shared contribution and inject the merged residual into streams."""

from dataclasses import replace
from math import isfinite

from flagmega.ir.ops.core import OpCostFactors, _local_cost_type, tensor_elements, tensor_nbytes
from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.ops.core import (
    OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter,
)
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.math.matmul import matmul_value
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import PROJECTION_MODES, project_q4_0_numpy
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType


def _down_attrs(mode):
    return {
        "weight_encoding": "Q4_0", "weight_block_n": 1, "weight_block_k": 32,
        "activation_quantization": mode, "output_data_type": "float32",
    }


@op_definition("nn.gated_residual_inject", namespace="nn", functional_name="gated_residual_inject",
               display_name="NN.GatedResidualInject")
class GatedResidualInject(OpDefinition):
    streams = input_parameter(is_tensor() & has_rank(2))
    activation = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(2))
    shared_down = input_parameter(is_tensor() & has_rank(2))
    routed_out = input_parameter(is_tensor() & has_rank(2))
    inject_gate = input_parameter(is_tensor() & has_rank(2))
    down_projection = variadic_input_parameter(is_tensor() & has_rank(2))
    down_activation_quantization = attribute_parameter(default=None)
    inject_offset = attribute_parameter(default=0)
    apply_inject_scale = attribute_parameter(default=False)
    inject_pre_scale = attribute_parameter(default=0.25)
    inject_post_scale = attribute_parameter(default=2.0)
    gate_reduction = attribute_parameter(default="sum")
    supports_broadcast_lifting = False
    const_evaluable = False
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if (type(attrs["inject_offset"]) is not int or attrs["inject_offset"] < 0
                or type(attrs["apply_inject_scale"]) is not bool or attrs["gate_reduction"] not in ("sum", "matmul")):
            raise IRSchemaError("Invalid gated residual injection offset, scaling flag or gate reduction.")
        for name in ("inject_pre_scale", "inject_post_scale"):
            value = attrs[name]
            if type(value) not in (float, int) or not isfinite(value):
                raise IRSchemaError(f"GatedResidualInject {name} must be finite.")
            attrs[name] = float(value)
        if attrs["down_activation_quantization"] not in (None, *PROJECTION_MODES["Q4_0"][1]):
            raise IRSchemaError("Invalid Q4_0 down projection activation mode.")
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {name: value for name, value in attrs.items()
                if name != "down_activation_quantization" or value is not None}

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        if placement_of(*types) is not None and not all(map(all_broadcast, types)):
            raise IRSchemaError("GatedResidualInject requires replicated operands.")
        tensors = tuple(map(tensor_of, types[:6]))
        mode = attrs.get("down_activation_quantization")
        if len(inputs) != (8 if mode else 6):
            raise IRSchemaError("GatedResidualInject requires both Q4_0 down projection operands when enabled.")
        if any(t.dtype != DType.FLOAT32 or not all(dim.is_fixed for dim in t.shape)
               or t.shape[0].fixed_value != 1 or t.shape[1].fixed_value < 1 for t in tensors):
            raise IRSchemaError("GatedResidualInject requires nonempty, static FP32 rows.")
        streams, activation, weight, shared, routed, injection = (t.shape[1].fixed_value for t in tensors)
        if mode:
            projection = (inputs[3], *inputs[6:])
            shared = tensor_of(BlockScaledMatMul.infer_type(projection, _down_attrs(mode))).shape[1].fixed_value
        gates, leftover = divmod(streams, shared)
        if activation != weight or shared != routed or leftover or attrs["inject_offset"] + gates > injection:
            raise IRSchemaError("GatedResidualInject requires matching projection widths and one gate per stream.")
        return types[0]

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        tensors = tuple(_local_cost_type(node.type) for node in inputs)
        reads = tuple(tensor_nbytes(tensor) for tensor in tensors)
        output = _local_cost_type(return_type)
        elements, written = tensor_elements(output), tensor_nbytes(output)
        width, projection = tensors[3].shape[1].value, tensors[1].shape[1].value
        if None in (*reads, elements, written, width, projection) or not width:
            return None
        gates = elements // width
        gate_ops = 5 * gates if attrs.get("apply_inject_scale", False) else 0
        return OpCostFactors(
            simt_fma_operations=projection,
            elementwise_operations=2 * elements + 2 * width + gate_ops + 4,
            chip_global_memory_load_bytes=sum(reads),
            chip_global_memory_store_bytes=written,
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        streams, activation, weight, shared, routed, injection, *down = arguments
        if down:
            projection = replace(node, attrs=_down_attrs(node.attrs["down_activation_quantization"]))
            shared = BlockScaledMatMul.evaluate(projection, (shared, *down), context)
        if node.attrs["gate_reduction"] == "matmul":
            logit = matmul_value(activation, weight.transpose(-2, -1), None, context)
        else:
            logit = (activation * weight).sum(dim=-1, keepdim=True)
        count = streams.shape[1] // shared.shape[1]
        start = node.attrs["inject_offset"]
        gate = injection[:, start:start + count]
        if node.attrs["apply_inject_scale"]:
            gate = (gate * node.attrs["inject_pre_scale"]).sigmoid() * node.attrs["inject_post_scale"]
        merged = routed + shared * logit.sigmoid()
        return streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        streams, activation, weight, shared, routed, injection, *down = arguments
        if down:
            shared = project_q4_0_numpy(shared, down[0], np)
        logit = (activation @ weight.T if node.attrs["gate_reduction"] == "matmul"
                 else np.sum(activation * weight, axis=-1, keepdims=True))
        count = streams.shape[1] // shared.shape[1]
        start = node.attrs["inject_offset"]
        gate = injection[:, start:start + count]
        if node.attrs["apply_inject_scale"]:
            gate = node.attrs["inject_post_scale"] / (1.0 + np.exp(-gate * node.attrs["inject_pre_scale"]))
        merged = routed + shared * (1.0 / (1.0 + np.exp(-logit)))
        return streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)
