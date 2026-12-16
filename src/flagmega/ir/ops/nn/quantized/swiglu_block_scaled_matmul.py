# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Two packed projections sharing one activation row."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.model import SBP, DistributedType
from flagmega.ir.distributed_type import SBPSplit
from flagmega.ir.ops.core import _local_cost_type
from flagmega.ir.ops.math._matmul_cost import projection_cost_factors
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.nn.quantized.gated_block_scaled_matmul import project_iq4_xs_q8_1_numpy
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType


PROJECTION_MODES = {
    "IQ4_XS": (256, ("ggml_q8_1_fp32",)),
    "Q4_0": (32, ("none", "dynamic_fp8")),
}


def project_q4_0_numpy(activation, weight, np):
    rows, k = weight.shape[0], activation.shape[1]
    blocks = weight.reshape(rows, k // 32, 18)
    scales = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(np.float32)
    packed = blocks[..., 2:]
    codes = np.concatenate((packed & 15, packed >> 4), axis=-1).astype(np.float32) - 8
    return activation @ (codes * scales).reshape(rows, k).T


@op_definition("nn.swiglu_block_scaled_matmul", namespace="nn", functional_name="swiglu_block_scaled_matmul",
               display_name="NN.SwigluBlockScaledMatMul")
class SwigluBlockScaledMatMul(OpDefinition):
    activation = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(2))
    gate_scale = input_parameter(is_tensor() & has_rank(2))
    up_weight = input_parameter(is_tensor() & has_rank(2))
    up_scale = input_parameter(is_tensor() & has_rank(2))
    weight_encoding = attribute_parameter(default="IQ4_XS")
    weight_block_n = attribute_parameter(default=1)
    weight_block_k = attribute_parameter(default=256)
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    output_data_type = attribute_parameter(default="float32")
    explicit_sigmoid = attribute_parameter(default=False)
    supports_broadcast_lifting = False
    const_evaluable = False
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        mode = PROJECTION_MODES.get(attrs["weight_encoding"])
        if (mode is None or attrs["weight_block_n"] != 1 or attrs["weight_block_k"] != mode[0]
                or attrs["activation_quantization"] not in mode[1] or attrs["output_data_type"] != "float32"):
            raise IRSchemaError("SwiGLU requires matching IQ4_XS or Q4_0 projection attributes and FP32 output.")
        if type(attrs["explicit_sigmoid"]) is not bool:
            raise IRSchemaError("SwiGLU explicit_sigmoid must be boolean.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        gate = BlockScaledMatMul.infer_type(inputs[:3], attrs)
        up = BlockScaledMatMul.infer_type((inputs[0], *inputs[3:]), attrs)
        activation = tensor_of(types[0])
        rows, k = activation.shape
        _, n = tensor_of(gate).shape
        if (gate != up or activation.dtype != DType.FLOAT32
                or not all(dim.is_fixed for dim in (rows, n, k))
                or rows.fixed_value != 1 or n.fixed_value < 4 or n.fixed_value % 4
                or k.fixed_value < attrs["weight_block_k"] or k.fixed_value % attrs["weight_block_k"]):
            raise IRSchemaError("SwiGLU requires one FP32 activation row, K aligned to the weight block and N divisible by four.")
        if isinstance(gate, DistributedType) and not all(map(all_broadcast, types)):
            gate_weight, up_weight = types[1], types[3]
            n_policy = gate.axis_policies[1]
            local_n = _local_cost_type(gate).shape[1].value
            if (not isinstance(n_policy, SBPSplit)
                    or not all(isinstance(weight, DistributedType) and weight.partial is None
                               and weight.exclusive is None and weight.axis_policies == (n_policy, SBP.broadcast())
                               for weight in (gate_weight, up_weight))
                    or not all(all_broadcast(types[index]) for index in (0, 2, 4))
                    or local_n is None or local_n < 4 or local_n % 4):
                raise IRSchemaError("SwiGLU requires matching, four-row-aligned weight and output shards.")
        return gate

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return projection_cost_factors(
            inputs, return_type, weight_indexes=(1, 3), scale_indexes=(2, 4),
            projections=2, epilogue_ops=5, is_dp4a=True,
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        gate = BlockScaledMatMul.evaluate(node, arguments[:3], context)
        up = BlockScaledMatMul.evaluate(node, (arguments[0], *arguments[3:]), context)
        activated = (gate * gate.sigmoid() if node.attrs["explicit_sigmoid"]
                     else context.torch.nn.functional.silu(gate))
        return activated * up

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        activation, gate_weight, _, up_weight, _ = arguments
        if node.attrs["weight_encoding"] == "IQ4_XS":
            gate = project_iq4_xs_q8_1_numpy(activation, gate_weight, np)
            up = project_iq4_xs_q8_1_numpy(activation, up_weight, np)
        else:
            gate = project_q4_0_numpy(activation, gate_weight, np)
            up = project_q4_0_numpy(activation, up_weight, np)
        return (gate * (1.0 / (1.0 + np.exp(-gate)))) * up
