# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Token-wise SwiGLU over selected native expert rows."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import SBP, DistributedType, DType, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.ops.core import (
    OpCostFactors,
    OpDefinition,
    _local_cost_type,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.ops.nn.moe.group_routes import grouped_routes
from flagmega.ir.ops.nn.moe.sparse_experts_common import role_axes
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_tensor

ACTIVATION_QUANTIZATION = {"IQ4_XS": "ggml_q8_1_fp32", "Q4_0": "none", "Q4_K": "ggml_q8_1", "Q4_0X8": "ggml_q8_1"}
_ALLOWED_ACTIVATION_QUANTIZATIONS = {
    **dict.fromkeys(("Q6_K", "Q8_0"), frozenset({"ggml_q8_1", "none"})),
    "Q4_K": frozenset({"ggml_q8_1", "q8_1_rne_hp", "none"}),
    "Q5_K": frozenset({"ggml_q8_1", "ggml_q8_1_ds4", "none"}),
    "IQ4_XS": frozenset({"ggml_q8_1_fp32", "none"}),
    "Q4_0X8": frozenset({"ggml_q8_1", "fp16_operands"}),
    "Q4_0": frozenset({"none"}),
}


@op_definition("nn.routed_bank_gate_up", namespace="nn", functional_name="routed_bank_gate_up")
class RoutedBankGateUp(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    gate_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    up_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    activation = attribute_parameter(default="silu")
    output_dtype = attribute_parameter(default="float32")
    # Routes of several tokens: route r reads activation row r // (routes / tokens).
    tokens = attribute_parameter(default=1)
    # Prefill: router_expert_ids is nn.group_routes' index with tiles of this many routes; 0 means plain IDs.
    group_rows = attribute_parameter(default=0)
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        modes = _ALLOWED_ACTIVATION_QUANTIZATIONS.get(attrs["weight_encoding"], ())
        mode = attrs["activation_quantization"]
        if (
            attrs["activation_quantization"] not in modes
            or attrs["activation"] != "silu"
            or attrs["output_dtype"] != "float32"
        ):
            raise IRSchemaError(
                "Routed gate/up requires a supported native encoding, its activation mode, SiLU and FP32 output."
            )
        raw_group_rows = attrs["group_rows"]
        if type(raw_group_rows) is not int or raw_group_rows not in (0, 64, 128):
            raise IRSchemaError("Routed gate/up group_rows must be 0, 64, or 128.")
        if raw_group_rows and mode != "fp16_operands":
            raise IRSchemaError("Grouped routes need FP16 operands.")
        if not raw_group_rows:
            attrs = {key: value for key, value in attrs.items() if key != "group_rows"}
        raw_tokens = attrs["tokens"]
        if type(raw_tokens) is not int or raw_tokens < 1:
            raise IRSchemaError("Routed gate/up needs at least one token.")
        if raw_tokens == 1:
            attrs = {key: value for key, value in attrs.items() if key != "tokens"}
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value, ids, gate, up = map(tensor_of, types)
        token, width_dim = value.shape
        index_token, route_dim = ids.shape
        if (token.minimum is None or token.minimum < 1 or token.maximum is None
                or not all(dim.is_fixed and dim.fixed_value > 0
                           for dim in (width_dim, route_dim, *gate.shape, *up.shape))):
            raise IRSchemaError("Routed gate/up requires bounded positive tokens and positive static bank extents.")
        width, routes = width_dim.fixed_value, route_dim.fixed_value
        experts, rows, row_bytes = (dim.fixed_value for dim in gate.shape)
        if attrs.get("group_rows"):
            routes = grouped_routes(routes, experts, attrs["group_rows"]) or 0
        encoding = attrs["weight_encoding"]
        block = block_elements(encoding)
        flat_tokens = attrs.get("tokens")
        if flat_tokens is not None or attrs.get("group_rows"):
            flat_tokens = int(flat_tokens or 1)
            route_shape_valid = (
                token.value == flat_tokens and index_token.value == 1 and routes >= flat_tokens
                and routes % flat_tokens == 0 and routes // flat_tokens <= experts
            )
            output_routes = routes
        else:
            route_shape_valid = token == index_token and routes <= experts
            output_routes = token * routes
        fp16 = attrs["activation_quantization"] == "fp16_operands"
        if (not route_shape_valid
                or value.dtype not in ({DType.FLOAT32, DType.FLOAT16} if fp16 else {DType.FLOAT32})
                or ids.dtype not in {DType.INT32, DType.INT64}
                or gate.dtype != DType.UINT8 or gate != up
                or width % block or row_bytes != width // block * BLOCK_BYTES[encoding]):
            raise IRSchemaError("Routed gate/up requires FP32 tokens, integer route IDs and matching native banks.")
        result = tensor_type("float32", (output_routes, rows))
        placement = placement_of(*types)
        if placement is None:
            return result
        value_type, ids_type, gate_type, up_type = types
        if not all(isinstance(value, DistributedType) and value.partial is None and value.exclusive is None
                   for value in types):
            raise IRSchemaError("Routed gate/up requires complete colocated input shards.")
        broad = SBP.broadcast()
        route, feature = ids_type.axis_policies[1], gate_type.axis_policies[1]
        role_axes(route, feature)
        if (not all_broadcast(value_type) or ids_type.axis_policies[0] != broad
                or (token.value != 1 and route != broad)
                or gate_type.axis_policies != (broad, feature, broad)
                or up_type.axis_policies != gate_type.axis_policies):
            raise IRSchemaError("Routed gate/up requires matching intermediate feature and route owners.")
        return DistributedType(result, (route, feature), placement)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        value, ids, gate, _ = (_local_cost_type(node.type) for node in inputs)
        routes, features = (dim.value for dim in _local_cost_type(return_type).shape)
        k, row_bytes = value.shape[1].value, gate.shape[2].value
        activation, indices = tensor_nbytes(value), tensor_nbytes(ids)
        output = tensor_nbytes(_local_cost_type(return_type))
        if None in (routes, features, k, row_bytes, activation, indices, output):
            return None
        return OpCostFactors(
            dp4a_mac_operations=2 * routes * features * k,
            elementwise_operations=5 * routes * features,
            chip_global_memory_load_bytes=2 * routes * features * row_bytes + activation + indices,
            chip_global_memory_store_bytes=output,
        )
