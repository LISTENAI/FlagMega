# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate a shared contribution and optionally inject the merged delta into streams."""

from dataclasses import replace
from math import isfinite

from flagmega.errors import IRSchemaError, NumpyMaterializationUnsupported
from flagmega.ir.core.model import DistributedType, NoneType
from flagmega.ir.ops.core import (
    OpCostFactors,
    OpDefinition,
    _local_cost_type,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE, ordered_combine, routed_parts_shape
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import PROJECTION_MODES, project_q4_0_numpy
from flagmega.ir.types import DType
from flagmega.ir.types.dim_expr import DimConst, is_bounded_rows
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_none, is_tensor


def _down_attrs(mode):
    return {
        "weight_encoding": "Q4_0", "weight_block_n": 1, "weight_block_k": 32,
        "activation_quantization": mode, "output_data_type": "float32",
    }


@op_definition("nn.gated_residual_inject", namespace="nn", functional_name="gated_residual_inject",
               display_name="NN.GatedResidualInject")
class GatedResidualInject(OpDefinition):
    streams = input_parameter((is_tensor() & has_rank(2)) | is_none())
    activation = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter((is_tensor() & has_rank(2)) | is_none())
    shared_down = input_parameter(is_tensor() & has_rank(2))
    routed_out = input_parameter(is_tensor() & (has_rank(2) | has_rank(3)))
    inject_gate = input_parameter((is_tensor() & has_rank(2)) | is_none())
    down_projection = variadic_input_parameter(is_tensor() & has_rank(2))
    down_activation_quantization = attribute_parameter(default=None)
    inject_offset = attribute_parameter(default=0)
    apply_inject_scale = attribute_parameter(default=False)
    inject_pre_scale = attribute_parameter(default=0.25)
    inject_post_scale = attribute_parameter(default=2.0)
    gate_reduction = attribute_parameter(default="sum")
    round_output_bf16 = attribute_parameter(default=False)
    preweighted_parts = attribute_parameter(default=False)
    supports_broadcast_lifting = False
    const_evaluable = False
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if (type(attrs["inject_offset"]) is not int or attrs["inject_offset"] < 0
                or type(attrs["apply_inject_scale"]) is not bool
                or attrs["gate_reduction"] not in ("sum", "matmul", "precomputed")):
            raise IRSchemaError("Invalid gated residual injection offset, scaling flag or gate reduction.")
        for name in ("inject_pre_scale", "inject_post_scale"):
            value = attrs[name]
            if type(value) not in (float, int) or not isfinite(value):
                raise IRSchemaError(f"GatedResidualInject {name} must be finite.")
            attrs[name] = float(value)
        if type(attrs["round_output_bf16"]) is not bool:
            raise IRSchemaError("GatedResidualInject round_output_bf16 must be boolean.")
        if not attrs["round_output_bf16"]:
            del attrs["round_output_bf16"]
        if type(attrs["preweighted_parts"]) is not bool:
            raise IRSchemaError("GatedResidualInject preweighted_parts must be boolean.")
        if attrs["preweighted_parts"]:
            if attrs["gate_reduction"] != "precomputed":
                raise IRSchemaError("Preweighted parts require a precomputed gate.")
        else:
            del attrs["preweighted_parts"]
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
        if placement_of(*types) is not None and not all(
            all_broadcast(value) for value in types if not isinstance(value, NoneType)
        ):
            raise IRSchemaError("GatedResidualInject requires replicated operands.")
        mode = attrs.get("down_activation_quantization")
        if attrs["gate_reduction"] == "precomputed":
            return _precomputed_type(types, attrs)
        if any(isinstance(types[i], NoneType) for i in (0, 5)):
            raise IRSchemaError("An inline gate requires both residual streams and injection gates.")
        if isinstance(types[2], NoneType):
            raise IRSchemaError("GatedResidualInject requires a weight for a fused gate projection.")
        tensors = tuple(map(tensor_of, types))
        if len(tensors) not in ((8,) if mode else (6, 7)):
            raise IRSchemaError("GatedResidualInject requires one route score tensor or two Q4_0 projection operands.")
        if tensors[4].rank != 2:
            raise IRSchemaError("An inline gate requires rank-two routed parts.")
        rows = tensors[:6] if mode else tensors
        if any(
                (t.dtype != DType.FLOAT32 and (mode or i != 2 or t.dtype != DType.BFLOAT16))
                or not all(d.is_fixed and d.fixed_value >= 1 for d in t.shape)
                or i != 4 and t.shape[0].fixed_value != 1 for i, t in enumerate(rows)):
            raise IRSchemaError("GatedResidualInject requires static FP32 rows with FP32 or BF16 gate weights.")
        streams, activation, weight, shared, routed, injection = (t.shape[1].fixed_value for t in tensors[:6])
        routes = tensors[4].shape[0].fixed_value
        if routes != (tensors[6].shape[1].fixed_value if len(tensors) == 7 else 1):
            raise IRSchemaError("GatedResidualInject requires one score per routed expert.")
        if mode:
            projection = (inputs[3], *inputs[6:])
            shared = tensor_of(BlockScaledMatMul.infer_type(projection, _down_attrs(mode))).shape[1].fixed_value
        gates, leftover = divmod(streams, shared)
        if activation != weight or shared != routed or leftover or attrs["inject_offset"] + gates > injection:
            raise IRSchemaError("GatedResidualInject requires matching projection widths and one gate per stream.")
        return types[0]

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        precomputed = attrs["gate_reduction"] == "precomputed"
        tensors = tuple(_local_cost_type(node.type) for node in inputs if not isinstance(node.type, NoneType))
        reads = tuple(tensor_nbytes(tensor) for tensor in tensors)
        output = _local_cost_type(return_type)
        elements, written = tensor_elements(output), tensor_nbytes(output)
        width = _local_cost_type(inputs[3].type).shape[1].value
        projection = 0 if precomputed else tensors[1].shape[1].value
        if None in (*reads, elements, written, width, projection) or not width:
            return None
        rows = output.shape[0].value
        inject = not isinstance(inputs[0].type, NoneType)
        gates = elements // width
        gate_ops = 5 * gates if attrs.get("apply_inject_scale", False) else 0
        routes = tensors[-1].shape[1].value if len(inputs) == 7 else None
        if attrs.get("preweighted_parts"):
            routes = _local_cost_type(inputs[4].type).shape[1].fixed_value
            route_ops = (routes - 1) * rows * width
        else:
            route_ops = (2 * routes - 1) * rows * width if routes else 0
        return OpCostFactors(
            simt_fma_operations=projection,
            elementwise_operations=2 * elements * inject + rows * (2 * width + 4) + gate_ops + route_ops,
            chip_global_memory_load_bytes=sum(reads),
            chip_global_memory_store_bytes=written,
        )


    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        if node.attrs.get("round_output_bf16"):
            raise NumpyMaterializationUnsupported("BF16 residual rounding uses the PyTorch evaluator.")
        np = context.numpy
        streams, activation, weight, shared, routed, injection, *extra = arguments
        if weight is not None:
            weight = weight.astype(np.float32, copy=False)
        if node.attrs.get("down_activation_quantization"):
            shared = project_q4_0_numpy(shared, extra[0], np)
        elif node.attrs.get("preweighted_parts"):
            routed = ordered_combine(routed)
        elif extra:
            routed = ordered_combine(routed, extra[0], zero_start=node.attrs["gate_reduction"] == "precomputed"
                                       and tensor_of(context.types[node.inputs[4]]).dtype == DType.BFLOAT16)
        if node.attrs["gate_reduction"] == "precomputed":
            if routed.dtype == np.int32:
                routed = routed.astype(np.float32) * (1.0 / ROUTED_ACC_SCALE)
            logit = activation
        elif node.attrs["gate_reduction"] == "matmul":
            logit = activation @ weight.T
        else:
            logit = np.sum(activation * weight, axis=-1, keepdims=True)
        merged = routed + shared * (1.0 / (1.0 + np.exp(-logit)))
        if streams is None:
            return merged
        count = streams.shape[1] // shared.shape[1]
        start = node.attrs["inject_offset"]
        gate = injection[:, start:start + count]
        if node.attrs["apply_inject_scale"]:
            gate = node.attrs["inject_post_scale"] / (1.0 + np.exp(-gate * node.attrs["inject_pre_scale"]))
        return streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)


def _precomputed_type(types, attrs):
    if (len(types) not in (6, 7) or not isinstance(types[2], NoneType)
            or attrs.get("down_activation_quantization")):
        raise IRSchemaError("A precomputed gate requires materialized projections and no gate weight.")
    streams, logit, shared, routed, injection, *scores = (
        None if isinstance(value, NoneType) else tensor_of(value)
        for i, value in enumerate(types) if i != 2
    )
    tokens, hidden = shared.shape
    width = hidden.fixed_value
    delta = isinstance(types[0], NoneType)
    if (delta != isinstance(types[5], NoneType) or not width or not is_bounded_rows(tokens)
            or logit.shape != (tokens, DimConst(1))
            or any(t.dtype != DType.FLOAT32 for t in (logit, *scores))
            or shared.dtype not in (DType.FLOAT32, DType.BFLOAT16)):
        raise IRSchemaError("Invalid precomputed gate or projection dimensions.")
    if delta and (attrs.get("apply_inject_scale") or attrs.get("round_output_bf16") or attrs["inject_offset"]):
        raise IRSchemaError("Residual stream scaling and rounding require injection gates.")
    if not delta:
        rows, full = streams.shape
        inject_rows, inject_width = injection.shape
        if (streams.dtype != DType.FLOAT32 or injection.dtype != DType.FLOAT32
                or rows != tokens or inject_rows != tokens or not full.fixed_value or full.fixed_value % width
                or not inject_width.fixed_value
                or attrs["inject_offset"] + full.fixed_value // width > inject_width.fixed_value):
            raise IRSchemaError("Invalid residual stream or injection dimensions.")
    if attrs.get("preweighted_parts"):
        if (scores or routed.dtype != DType.FLOAT32 or routed.rank != 3
                or routed.shape[0] != tokens or not routed.shape[1].fixed_value or routed.shape[2] != hidden):
            raise IRSchemaError("Preweighted routed parts require dense FP32 [tokens, routes, width] and no scores.")
    elif scores:
        if (routed.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or routed_parts_shape(routed, scores[0], parts_dtype=routed.dtype) != shared.shape):
            raise IRSchemaError("Routed parts must match the shared projection dimensions.")
    elif routed.dtype not in (DType.FLOAT32, DType.INT32) or routed.shape != shared.shape:
        raise IRSchemaError("Routed and shared projection dimensions must match.")
    if not delta:
        return types[0]
    result = replace(shared, dtype=DType.FLOAT32)
    return replace(types[3], tensor=result) if isinstance(types[3], DistributedType) else result
