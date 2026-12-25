# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Block-scaled FP8 matmul definition and its local behaviors."""

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType, IRType, Node, SBPPartial, tensor_type
from flagmega.ir.formats.block_scaled import (
    normalize_block_scaled_precision,
    normalize_output_lanes,
    verify_block_scaled_precision_inputs,
)
from flagmega.ir.formats.quantized import matrix_width, verify_native_scale_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.ops.math.matmul_cost import projection_cost_factors
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.dim_expr import try_div_exactly
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, split_policy, tensor_of
from flagmega.ir.types.distributed_type import scale_split_units
from flagmega.ir.types.type_pattern import has_rank, is_tensor


@op_definition(
    "math.block_scaled_matmul",
    namespace="math",
    functional_name="block_scaled_matmul",
    display_name="Math.BlockScaledMatMul",
)
class BlockScaledMatMul(OpDefinition):
    """Project from FP8 storage with explicit operand quantization/rounding.

    ``activation_quantization='none'`` preserves the original activation.
    Packed GGUF weights support ``activation_quantization='ggml_q8_1'`` for Q8_1 with FP16
    scales, ``'ggml_q8_1_fp32'`` for FP32 activation scales and group sums, and
    ``'ggml_q8_1_ds4'`` for independently rounded FP16 scales and sums in Q4_K/Q5_K.
    ``weight_dequant_dtype`` optionally rounds FP32(code * block_scale) to
    F16/BF16 before multiplication, independently of the stored FP8 dtype.
    Defaults retain dynamic activation quantization and unrounded weights.
    """

    const_evaluable = True
    value = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(2))
    weight_scale = input_parameter(is_tensor() & has_rank(2))
    prefill_weight = variadic_input_parameter(is_tensor() & has_rank(2))
    weight_block_n = attribute_parameter()
    weight_block_k = attribute_parameter()
    weight_encoding = attribute_parameter(default=None)
    output_data_type = attribute_parameter(default=None)
    output_lanes = attribute_parameter(default=())
    activation_quantization = attribute_parameter(default="dynamic_fp8")
    weight_dequant_dtype = attribute_parameter(default=None)
    native_compute_profile = attribute_parameter(default="f32")
    paired_swiglu = attribute_parameter(default=False)
    int8_plane_screen = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        block_n = int(attrs["weight_block_n"])
        block_k = int(attrs["weight_block_k"])
        if block_n <= 0 or block_k <= 0:
            raise IRSchemaError("BlockScaledMatMul block sizes must be positive.")
        result = {"weight_block_n": block_n, "weight_block_k": block_k,
                  "output_lanes": normalize_output_lanes(attrs["output_lanes"], "BlockScaledMatMul")}
        encoding = attrs.get("weight_encoding")
        if encoding is not None:
            if not isinstance(encoding, str):
                raise IRSchemaError("BlockScaledMatMul weight_encoding must be a string or None.")
            result["weight_encoding"] = encoding
        if attrs.get("output_data_type") is not None:
            result["output_data_type"] = DType(attrs["output_data_type"]).value
        result.update(normalize_block_scaled_precision(attrs, "BlockScaledMatMul"))
        profile = attrs["native_compute_profile"]
        if not isinstance(profile, str) or profile != "f32":
            raise IRSchemaError("BlockScaledMatMul native_compute_profile supports only f32 on this branch.")
        if type(attrs["paired_swiglu"]) is not bool:
            raise IRSchemaError("BlockScaledMatMul paired_swiglu must be boolean.")
        if attrs["paired_swiglu"]:
            result["paired_swiglu"] = True
        screen = attrs["int8_plane_screen"]
        if type(screen) is not bool and screen != "dp4a_3_3_2":
            raise IRSchemaError("BlockScaledMatMul int8_plane_screen must be boolean or 'dp4a_3_3_2'.")
        if screen:
            result["int8_plane_screen"] = screen
        if attrs["paired_swiglu"] and screen:
            raise IRSchemaError("Paired SwiGLU and INT8 head screening are mutually exclusive.")
        return result

    @classmethod
    def ir_attrs(cls, attrs: Mapping[str, object]) -> Mapping[str, object]:
        return {key: value for key, value in attrs.items() if key != "output_lanes" or value}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value_type = cls.value.type_of(inputs)
        weight_type = cls.weight.type_of(inputs)
        scale_type = cls.weight_scale.type_of(inputs)
        value = tensor_of(value_type)
        weight = tensor_of(weight_type)
        packed = cls.prefill_weight.type_of(inputs)
        if packed and (len(packed) != 1 or tensor_of(packed[0]) != tensor_type("uint8", (weight.shape[0], 8208))
                       or weight.shape[1].value != 8192 or weight.dtype != DType.UINT8
                       or tensor_of(scale_type) != tensor_type("float16", (weight.shape[0], 256))):
            raise IRSchemaError("The prefill weight must match its four-stream block-32 source.")
        if isinstance(value.dtype, VectorType) or isinstance(weight.dtype, VectorType):
            raise IRSchemaError("BlockScaledMatMul value/weight must use scalar element types.")
        verify_block_scaled_precision_inputs(value, weight, tensor_of(scale_type), attrs, "BlockScaledMatMul")
        if value.shape[1] != matrix_width(weight, attrs.get("weight_encoding")):
            raise IRSchemaError("BlockScaledMatMul value/weight K dimensions must match.")
        verify_native_scale_type(
            value,
            weight,
            tensor_of(scale_type),
            encoding=attrs.get("weight_encoding"),
            block_n=attrs["weight_block_n"],
            block_k=attrs["weight_block_k"],
            opname="BlockScaledMatMul",
        )
        lanes = tuple(attrs.get("output_lanes", ()))
        paired = attrs.get("paired_swiglu", False)
        screen = attrs.get("int8_plane_screen", False)
        output_n = try_div_exactly(weight.shape[0], prod(lanes) * (2 if paired else 1))
        if output_n is None:
            raise IRSchemaError("BlockScaledMatMul N must be divisible by output_lanes.")
        scalar_dtype = DType(attrs["output_data_type"]) if attrs.get("output_data_type") else value.dtype
        encoding = attrs.get("weight_encoding")
        q6_swiglu = paired and encoding == "Q6_K"
        bf16_q6_prefill = (q6_swiglu and value.dtype == DType.BFLOAT16
                           and not value.shape[0].is_fixed and (value.shape[0].maximum or 0) >= 256)
        if (paired or screen) and (
            (value.dtype != DType.FLOAT32 and not bf16_q6_prefill)
            or scalar_dtype != DType.FLOAT32 or weight.dtype != DType.UINT8
            or attrs["weight_block_n"] != 1
            or (q6_swiglu and (attrs["weight_block_k"] != 256
                              or attrs.get("activation_quantization") != "ggml_q8_1"
                              or not value.shape[1].is_fixed or value.shape[1].fixed_value % 512))
            or (not q6_swiglu and (encoding is not None or attrs.get("activation_quantization") != "none"
                or attrs["weight_block_k"] not in ((32, 128) if screen else (128,))))
        ):
            raise IRSchemaError("The projection epilogue requires supported activations and weights with FP32 output.")
        if screen and (lanes or tensor_of(scale_type).dtype != DType.FLOAT16
                       or tuple(dim.value for dim in weight.shape) != (248320, 2048)
                       or value.shape[0].value != 1):
            raise IRSchemaError("INT8 head screening requires one complete FP32 row and FP16 K32 or K128 scales.")
        output = tensor_type(VectorType(scalar_dtype, lanes) if lanes else scalar_dtype, (value.shape[0], output_n))
        placement = placement_of(value_type, weight_type, scale_type)
        if placement is None:
            return output
        distributed_inputs = (value_type, weight_type, scale_type)
        if not all(isinstance(item, DistributedType) for item in distributed_inputs):
            raise IRSchemaError("Distributed BlockScaledMatMul requires every tensor operand to name a placement.")
        if all(all_broadcast(item) for item in distributed_inputs):
            return DistributedType(output, (SBP.broadcast(), SBP.broadcast()), placement)
        if paired or screen:
            raise IRSchemaError("The INT8 epilogue requires complete projection rows on each owner.")
        output_split = split_policy(weight_type, 0)
        if output_split is not None and all_broadcast(value_type) and all_broadcast(scale_type):
            packed_split = scale_split_units(output_split, 1, prod(lanes))
            if packed_split is None:
                raise IRSchemaError("BlockScaledMatMul N split must align with output_lanes.")
            return DistributedType(output, (SBP.broadcast(), packed_split), placement)
        reduction_split = split_policy(weight_type, 1)
        if (attrs.get("weight_encoding") is None and reduction_split is not None
                and reduction_split == split_policy(value_type, 1) and all_broadcast(scale_type)):
            return DistributedType(
                output,
                (SBP.broadcast(), SBP.broadcast()),
                placement,
                partial=SBPPartial(reduction_split.hierarchy_axes),
            )
        raise IRSchemaError("BlockScaledMatMul distributed inputs do not describe replicated, output-, or K-sharding.")


    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        encoding = attrs.get("weight_encoding")
        return projection_cost_factors(
            inputs, return_type, scale_indexes=(2,), is_dp4a=encoding is not None,
            is_fp8=encoding is None and tensor_of(inputs[1].type).dtype in ("float8_e4m3fn", "float8_e5m2"),
            projections=2 if attrs.get("paired_swiglu") else 1,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        output_size = tensor_nbytes(node.type) if hasattr(node.type, "shape") else None
        return OpCost(flops=None, bytes_read=None, bytes_written=output_size, notes=("block-fp8-matmul",))


def is_batched_hc8_projection(node, module):
    if (node.op != "math.block_scaled_matmul" or node.attrs.get("weight_encoding") is not None
            or node.attrs.get("activation_quantization") != "none" or node.attrs["weight_block_n"] != 1
            or node.attrs["weight_block_k"] != 32 or node.attrs.get("paired_swiglu")
            or node.attrs.get("int8_plane_screen")):
        return False
    value, codes, scales = (tensor_of(module.node_map[name].type) for name in node.inputs[:3])
    rows, hidden = value.shape
    result_dtype = tensor_of(node.type).dtype
    if isinstance(result_dtype, VectorType):
        result_dtype = result_dtype.elem_type
    return (rows.minimum is not None and rows.minimum >= 2 and rows.maximum is not None
            and hidden.is_fixed and codes.shape[0].is_fixed and codes.shape[0].fixed_value >= 16
            and value.dtype in (DType.FLOAT32, DType.BFLOAT16) and result_dtype == DType.FLOAT32
            and codes.dtype == DType.UINT8 and scales.dtype == DType.FLOAT16)
