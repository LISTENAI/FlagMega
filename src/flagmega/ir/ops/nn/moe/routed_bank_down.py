# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected native expert down projections followed by ordered weighted reduction."""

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
from flagmega.ir.ops.nn.moe.group_routes import group_layout
from flagmega.ir.types.distributed_inference import placement_of, tensor_of
from flagmega.ir.types.distributed_type import SBPSplit
from flagmega.ir.types.type_pattern import has_rank, is_tensor

ACTIVATION_QUANTIZATION = {
    "IQ4_XS": "ggml_q8_1_fp32",
    "Q5_K": "ggml_q8_1_ds4",
    "Q4_0": "none",
    "Q4_0X8": "ggml_q8_1",
    "Q4_K": "ggml_q8_1",
    "Q6_K": "ggml_q8_1",
}
_ALLOWED_ACTIVATION_QUANTIZATIONS = {
    **dict.fromkeys(("Q6_K", "Q8_0"), frozenset({"ggml_q8_1", "none"})),
    "Q4_K": frozenset({"ggml_q8_1", "q8_1_rne_hp", "none"}),
    "Q5_K": frozenset({"ggml_q8_1", "ggml_q8_1_ds4", "none"}),
    "IQ4_XS": frozenset({"ggml_q8_1_fp32", "none"}),
    "Q4_0X8": frozenset({"ggml_q8_1", "fp16_operands"}),
    "Q4_0": frozenset({"none"}),
}


@op_definition("nn.routed_bank_down", namespace="nn", functional_name="routed_bank_down")
class RoutedBankDown(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    down_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_weights = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    output_dtype = attribute_parameter(default="float32")
    # Routes of several tokens: token t sums routes t * routes / tokens onwards into result row t.
    tokens = attribute_parameter(default=1)
    # Prefill: one weighted row per route, [routes, rows]; a following ordered sum adds each token's routes.
    per_route = attribute_parameter(default=False)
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
        if not attrs["per_route"]:
            attrs = {key: value for key, value in attrs.items() if key != "per_route"}
        allowed_output = ("float32", "float16") if attrs.get("per_route") and mode == "fp16_operands" else ("float32",)
        if mode not in modes or attrs["output_dtype"] not in allowed_output:
            raise IRSchemaError(
                "Routed down requires a supported native encoding, its activation mode and valid output dtype."
            )
        raw_group_rows = attrs["group_rows"]
        if type(raw_group_rows) is not int or raw_group_rows not in (0, 64, 128):
            raise IRSchemaError("Routed down group_rows must be 0, 64, or 128.")
        if raw_group_rows and mode != "fp16_operands":
            raise IRSchemaError("Grouped routes need FP16 operands.")
        if not raw_group_rows:
            attrs = {key: value for key, value in attrs.items() if key != "group_rows"}
        raw_tokens = attrs["tokens"]
        if type(raw_tokens) is not int or raw_tokens < 1:
            raise IRSchemaError("Routed down needs at least one token.")
        if raw_tokens == 1:
            attrs = {key: value for key, value in attrs.items() if key != "tokens"}
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value, ids, bank, scores = map(tensor_of, types)
        tokens, route_dim = ids.shape
        flattened, width_dim = value.shape
        if (tokens.minimum is None or tokens.minimum < 1 or tokens.maximum is None
                or not all(dim.is_fixed and dim.fixed_value > 0 for dim in (route_dim, width_dim, *bank.shape))):
            raise IRSchemaError("Routed down requires bounded positive tokens and positive static bank extents.")
        routes, width = route_dim.fixed_value, width_dim.fixed_value
        experts, rows, row_bytes = (dim.fixed_value for dim in bank.shape)
        encoding = attrs["weight_encoding"]
        block = block_elements(encoding)
        fp16 = attrs["activation_quantization"] == "fp16_operands"
        grouped = attrs.get("group_rows")
        score_tokens, score_routes = scores.shape
        if (not score_routes.is_fixed or score_routes.fixed_value <= 0):
            raise IRSchemaError("Routed down requires a positive static route count.")
        flat_tokens = attrs.get("tokens")
        if flat_tokens is not None or grouped:
            flat_tokens = int(flat_tokens or 1)
            routes = score_routes.fixed_value
            if routes % flat_tokens or (grouped and routes % grouped):
                raise IRSchemaError("Routed down needs complete token rows and route groups.")
            indices = group_layout(routes, experts, grouped)[2] if grouped else routes
            expected_ids = tensor_type(ids.dtype, (1, indices)).shape
            expected_flattened, output_tokens = routes, flat_tokens
            routes_per_token = routes // flat_tokens
        else:
            expected_ids = scores.shape
            expected_flattened, output_tokens = score_tokens * score_routes.fixed_value, score_tokens
            routes_per_token = score_routes.fixed_value
        if (
            value.dtype not in ({DType.FLOAT32, DType.FLOAT16} if fp16 else {DType.FLOAT32})
            or ids.dtype not in {DType.INT32, DType.INT64}
            or ids.shape != expected_ids
            or not flattened.equivalent(expected_flattened)
            or scores.dtype != DType.FLOAT32
            or (flat_tokens is not None and score_tokens.value != 1)
            or bank.dtype != DType.UINT8
            or routes_per_token > experts
            or width % block
            or row_bytes != width // block * BLOCK_BYTES[encoding]
        ):
            raise IRSchemaError(
                "Routed down requires FP32 activations and scores, integer route IDs, and a matching byte bank."
            )
        result = tensor_type(attrs["output_dtype"], (flattened if attrs.get("per_route") else output_tokens, rows))
        placement = placement_of(*types)
        if placement is None:
            return result
        value_type, ids_type, bank_type, scores_type = types
        if not all(isinstance(value, DistributedType) and value.partial is None and value.exclusive is None
                   for value in types):
            raise IRSchemaError("Routed down requires complete colocated input shards.")
        broad = SBP.broadcast()
        # Complete each K projection before weighting it, then add routes in order.
        feature = bank_type.axis_policies[1]
        if ((feature != broad and not isinstance(feature, SBPSplit))
                or value_type.axis_policies != (broad, broad) or ids_type.axis_policies != (broad, broad)
                or scores_type.axis_policies != (broad, broad)
                or bank_type.axis_policies != (broad, feature, broad)):
            raise IRSchemaError("Routed down requires replicated routes and K for its ordered weighted reduction.")
        return DistributedType(result, (broad, feature), placement)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        value, ids, bank, scores = (_local_cost_type(node.type) for node in inputs)
        selected, k = (dim.value for dim in value.shape)
        tokens, routes = (dim.value for dim in ids.shape)
        features, row_bytes = (dim.value for dim in bank.shape[1:])
        reads = tuple(tensor_nbytes(tensor) for tensor in (value, ids, scores))
        output = tensor_nbytes(_local_cost_type(return_type))
        if None in (selected, tokens, routes, k, features, row_bytes, *reads, output):
            return None
        return OpCostFactors(
            dp4a_mac_operations=selected * features * k,
            elementwise_operations=tokens * (2 * routes - 1) * features,
            chip_global_memory_load_bytes=selected * features * row_bytes + sum(reads),
            chip_global_memory_store_bytes=output,
        )
