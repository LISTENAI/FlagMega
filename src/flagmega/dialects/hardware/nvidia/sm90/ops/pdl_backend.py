# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-row BF16 projections for independently launched CTA grids."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType, TupleType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.ops.math.matmul_cost import projection_cost_factors
from flagmega.ir.ops.nn.matmul.dense_matmul_glu import DenseMatMulGlu
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, split_policy, tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_tensor


def _check_projection(inputs, weight_indices, *, norm_index=None, residual_index=None, logits=False):
    types = tuple(node.type for node in inputs)
    tensors = tuple(tensor_of(value) for value in types)
    if any(tensor.dtype != DType.BFLOAT16 or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in tensor.shape)
           for tensor in tensors):
        raise IRSchemaError("PDL GEMV requires static BF16 operands with positive dimensions.")
    shape = tuple(tuple(dim.fixed_value for dim in tensor.shape) for tensor in tensors)
    n, k = shape[weight_indices[0]]
    if shape[0] != (1, k) or any(shape[i] != (n, k) for i in weight_indices):
        raise IRSchemaError("PDL GEMV requires a single input row and matching row-major matrices.")
    if norm_index is not None and shape[norm_index] != (k,):
        raise IRSchemaError("PDL GEMV RMS weight must match the reduction dimension.")
    if residual_index is not None and shape[residual_index] != (1, n):
        raise IRSchemaError("PDL GEMV residual must match the output row.")
    output = tensor_type(DType.FLOAT32 if logits else DType.BFLOAT16, (1, n))
    placement = placement_of(*types)
    policy = SBP.broadcast()
    if placement is not None:
        if not all(isinstance(value, DistributedType) and value.partial is None for value in types):
            raise IRSchemaError("PDL GEMV requires all operands to share a materialized placement.")
        if not all(all_broadcast(value) for value in types):
            first_weight = types[weight_indices[0]]
            policy = split_policy(first_weight, 0)
            if (logits or policy is None
                    or any(types[i].axis_policies != (policy, SBP.broadcast()) for i in weight_indices)
                    or not all_broadcast(types[0])
                    or (norm_index is not None and not all_broadcast(types[norm_index]))
                    or (residual_index is not None
                        and types[residual_index].axis_policies != (SBP.broadcast(), policy))):
                raise IRSchemaError("PDL GEMV requires replicated operands or a consistent output-axis split.")
        output = DistributedType(output, (SBP.broadcast(), policy), placement)
    if not logits:
        return output
    token = tensor_type(DType.INT32, (1,))
    if placement is not None:
        token = DistributedType(token, (SBP.broadcast(),), placement)
    return TupleType((output, token))


def _rms(value, weight, attrs):
    x = value.float()
    inverse = (x.square().mean(dim=-1, keepdim=True) + attrs["epsilon"]).rsqrt()
    scale = (weight + attrs["weight_bias"]).float()
    return ((x * inverse).to(value.dtype).float() * scale).to(value.dtype)


class _Projection(OpDefinition):
    @classmethod
    def cost(cls, node):
        result = node.type.fields if isinstance(node.type, TupleType) else (node.type,)
        reads = tuple(tensor_nbytes(tensor_of(value)) for value in result)
        return OpCost(flops=None, bytes_read=None,
                      bytes_written=None if None in reads else sum(reads))


class _RmsProjection(_Projection):
    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        epsilon, bias = float(attrs["epsilon"]), float(attrs["weight_bias"])
        if not isfinite(epsilon) or epsilon <= 0 or not isfinite(bias):
            raise IRSchemaError("PDL GEMV RMS epsilon must be finite and positive, and weight bias finite.")
        return {**attrs, "epsilon": epsilon, "weight_bias": bias}


@op_definition("nn.matmul_residual", namespace="nn", functional_name="matmul_residual",
               display_name="NN.MatMulResidual")
class MatMulResidual(_Projection):
    value = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(2))
    residual = input_parameter(is_tensor() & has_rank(2))
    prefetch_residual = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["prefetch_residual"]) is not bool:
            raise IRSchemaError("PDL GEMV prefetch_residual must be a boolean.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        return _check_projection(inputs, (1,), residual_index=2)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, weight, residual = arguments
        return ((value.float() @ weight.float().T) + residual.float()).to(value.dtype)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return projection_cost_factors(inputs, return_type, epilogue_ops=1, extra_read_indexes=(2,))


@op_definition("nn.rms_dense_matmul_glu", namespace="nn", functional_name="rms_dense_matmul_glu",
               display_name="NN.RmsDenseMatMulGlu")
class RmsDenseMatMulGlu(_RmsProjection):
    value = input_parameter(is_tensor() & has_rank(2))
    norm_weight = input_parameter(is_tensor() & has_rank(1))
    gate_weight = input_parameter(is_tensor() & has_rank(2))
    up_weight = input_parameter(is_tensor() & has_rank(2))
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    round_activation = attribute_parameter(default=True)
    gate_clamp_max = attribute_parameter(default=None)
    up_clamp = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        names = ("round_activation", "gate_clamp_max", "up_clamp")
        DenseMatMulGlu.normalize_attrs({name: attrs[name] for name in names})
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        return _check_projection(inputs, (2, 3), norm_index=1)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, norm_weight, gate_weight, up_weight = arguments
        normalized = _rms(value, norm_weight, node.attrs).float()
        gate, up = normalized @ gate_weight.float().T, normalized @ up_weight.float().T
        clamp_gate, clamp_up = node.attrs["gate_clamp_max"], node.attrs["up_clamp"]
        if clamp_gate is not None:
            gate = gate.clamp(max=clamp_gate)
        if clamp_up is not None:
            up = up.clamp(min=-clamp_up, max=clamp_up)
        activated = context.torch.nn.functional.silu(gate)
        if node.attrs["round_activation"]:
            activated = activated.to(value.dtype).float()
        return (activated * up).to(value.dtype)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return projection_cost_factors(inputs, return_type, weight_indexes=(2, 3), scale_indexes=(1,),
                                       projections=2, epilogue_ops=5)


@op_definition("nn.rms_lm_head_argmax", namespace="nn", functional_name="rms_lm_head_argmax",
               display_name="NN.RmsLmHeadArgmax")
class RmsLmHeadArgmax(_RmsProjection):
    value = input_parameter(is_tensor() & has_rank(2))
    norm_weight = input_parameter(is_tensor() & has_rank(1))
    weight = input_parameter(is_tensor() & has_rank(2))
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)

    @classmethod
    def infer_type(cls, inputs, attrs):
        return _check_projection(inputs, (2,), norm_index=1, logits=True)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, norm_weight, weight = arguments
        logits = _rms(value, norm_weight, node.attrs).float() @ weight.float().T
        return logits, logits.argmax(dim=-1).to(context.torch.int32)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return projection_cost_factors(inputs, return_type.fields[0], weight_indexes=(2,), scale_indexes=(1,),
                                       epilogue_ops=2)


__all__ = ["MatMulResidual", "RmsDenseMatMulGlu", "RmsLmHeadArgmax"]
