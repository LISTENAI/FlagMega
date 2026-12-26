# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful convolution stage of decomposed Gated DeltaNet."""

from collections.abc import Mapping, Sequence
from inspect import signature
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import SBP, DistributedType, Effect, IRType, Node, TupleType, effect
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    _local_cost_type,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.ops.distributed.boxing import Boxing
from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type, is_ragged_gdn_type
from flagmega.ir.types.distributed_inference import placement_of, tensor_of
from flagmega.ir.types.distributed_type import SBPBroadCast, SBPSplit, boxing_crossing_chip_axes
from flagmega.ir.types.type_pattern import has_rank, is_ref, is_tensor


def _check_token_states(output_types, state_type, tokens, attrs, name):
    """With token_states, the T - 1 state_out refs receive the state after tokens 0..T-2."""
    if not attrs.get("token_states"):
        if output_types not in ((), (state_type,)):
            raise IRSchemaError(f"{name} accepts at most one state_out with the same type as state.")
        return
    if tokens is None or tokens < 2 or len(output_types) != tokens - 1 or any(t != state_type for t in output_types):
        raise IRSchemaError(f"{name} token_states needs one state_out of the state type per token but the last.")


@op_definition(
    "nn.gdn_convolution",
    namespace="nn",
    functional_name="gated_delta_net_convolution",
    display_name="NN.GatedDeltaNetConvolution",
)
class GatedDeltaNetConvolution(OpDefinition):
    """Apply depthwise state convolution to an already projected QKV."""
    functional_optional_operand = "state_out"


    qkv = input_parameter(is_tensor() & has_rank(2))
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(convolution=MemoryEffect.READ_WRITE))
    # Checkpoints store depthwise Conv1D weights as [channels, 1, kernel].
    # Keep the operand tensor-generic here because packing may move channel or
    # kernel factors into VectorType lanes without changing the operation.
    conv_weight = input_parameter(is_tensor())
    state_out = variadic_input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        convolution=MemoryEffect.WRITE))
    conv_kernel_size = attribute_parameter()
    # A materialized low-precision product and a materialized convolution
    # result introduce independent rounding boundaries around the FP32 sum.
    round_products = attribute_parameter(default=True)
    round_before_activation = attribute_parameter(default=True)
    accumulation_order = attribute_parameter(default="current_first")
    # Verify steps: state_out[t] receives the state after token t, for every token but the last.
    token_states = attribute_parameter(default=False)

    @classmethod
    def construct_functional(
        cls,
        qkv: Node,
        state: Node,
        conv_weight: Node,
        state_out: Node | None = None,
        *,
        conv_kernel_size: int,
        round_products: bool = True,
        round_before_activation: bool = True,
        accumulation_order: str = "current_first",
        token_states: "Sequence[Node]" = (),
        name: str | None = None,
        metadata=None,
    ) -> Node:
        if state_out is not None and token_states:
            raise IRSchemaError("GatedDeltaNetConvolution cannot combine state_out with token_states.")
        return cls.construct(
            qkv,
            state,
            conv_weight,
            *((state_out,) if state_out is not None else tuple(token_states)),
            conv_kernel_size=conv_kernel_size,
            round_products=round_products,
            round_before_activation=round_before_activation,
            accumulation_order=accumulation_order,
            **({"token_states": True} if token_states else {}),
            name=name,
            metadata=metadata,
        )

    functional_signature = signature(construct_functional.__func__)
    functional_signature = functional_signature.replace(parameters=tuple(functional_signature.parameters.values())[1:])

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        kernel = int(attrs["conv_kernel_size"])
        if kernel < 2:
            raise IRSchemaError("GatedDeltaNetConvolution conv_kernel_size must be at least two.")
        for name in ("round_products", "round_before_activation"):
            if not isinstance(attrs[name], bool):
                raise IRSchemaError(f"GatedDeltaNetConvolution {name} must be boolean.")
        if attrs["accumulation_order"] not in ("current_first", "chronological"):
            raise IRSchemaError("GatedDeltaNetConvolution accumulation_order must be current_first or chronological.")
        if not isinstance(attrs.get("token_states", False), bool):
            raise IRSchemaError("GatedDeltaNetConvolution token_states must be boolean.")
        values = {**attrs, "conv_kernel_size": kernel}
        if not values.get("token_states"):
            values.pop("token_states", None)
        return values

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        qkv_type = cls.qkv.type_of(inputs)
        state_type = cls.state.type_of(inputs)
        output_types = cls.state_out.type_of(inputs)
        rows = tensor_of(qkv_type).shape[0]
        _check_token_states(output_types, state_type, rows.fixed_value if rows.is_fixed else None, attrs,
                            "GatedDeltaNetConvolution")
        conv_weight_type = cls.conv_weight.type_of(inputs)
        qkv = tensor_of(qkv_type)
        conv_weight = tensor_of(conv_weight_type)
        kernel = int(attrs["conv_kernel_size"])
        if conv_weight.rank not in (2, 3):
            raise IRSchemaError("GatedDeltaNetConvolution weight must be rank 2 or checkpoint rank 3.")
        if qkv.shape[1] != conv_weight.shape[0] or conv_weight.shape[-1].fixed_value != kernel:
            raise IRSchemaError("GatedDeltaNetConvolution QKV channels and convolution weight shape do not match.")
        if is_ragged_gdn_type(state_type):
            config = gdn_state_config_from_type(state_type)
            if qkv.shape[1].fixed_value != config.conv_dim or kernel != config.conv_kernel_size:
                raise IRSchemaError("Ragged GDN convolution channels and kernel must match the state pool.")
            if conv_weight.rank == 3 and conv_weight.shape[1].fixed_value != 1:
                raise IRSchemaError("Ragged GDN convolution weights require one depthwise group per channel.")
        placement = placement_of(qkv_type, conv_weight_type)
        if placement is None:
            return TupleType((qkv_type, state_type))
        if not isinstance(qkv_type, DistributedType) or not isinstance(conv_weight_type, DistributedType):
            raise IRSchemaError("Distributed GatedDeltaNetConvolution requires QKV and convolution weight "
                                "to name the same placement.")
        channel_axes = _materialized_or_partial_axes(qkv_type, 1)
        if qkv_type.partial is None:
            expected_qkv = qkv_type
            weight_policies = [SBP.broadcast() for _ in conv_weight.shape]
            weight_policies[0] = qkv_type.axis_policies[1]
            expected_weight = DistributedType(conv_weight, tuple(weight_policies), placement)
        else:
            expected_qkv = _split_on(qkv, 1, placement, channel_axes)
            expected_weight = _split_on(conv_weight, 0, placement, channel_axes)
        if conv_weight_type != expected_weight:
            raise IRSchemaError("GatedDeltaNetConvolution weight channel ownership must match QKV channels.")
        return TupleType((expected_qkv, state_type))

    @classmethod
    def input_memory_effect(cls, parameter, value_type):
        if parameter is cls.state and "gdn_conv_qkv" in dict(value_type.fields):
            return MemoryEffect.for_fields(convolution=MemoryEffect.READ_WRITE, gdn_conv_qkv=MemoryEffect.WRITE)
        if parameter is cls.state and is_ragged_gdn_type(value_type):
            return MemoryEffect.for_fields(
                convolution=MemoryEffect.READ_WRITE, query_start_loc=MemoryEffect.READ, state_slots=MemoryEffect.READ,
            )
        return super().input_memory_effect(parameter, value_type)

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        del inputs, attrs
        return effect("read_write", "gated_delta_net_state")

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        source = inputs[0].type
        output_type = return_type.fields[0]
        output = _local_cost_type(output_type)
        qkv = _local_cost_type(source)
        weight = _local_cost_type(inputs[2].type)
        tokens, channels = (dim.value for dim in output.shape)
        kernel = attrs.get("conv_kernel_size", weight.shape[-1].value)
        reads = tensor_nbytes(qkv)
        weight_bytes = tensor_nbytes(weight)
        output_bytes = tensor_nbytes(output)
        if None in (tokens, channels, kernel, reads, weight_bytes, output_bytes):
            return None
        state = dict(inputs[1].type.fields).get("convolution")
        dtype = tensor_of(state).dtype if state is not None else output.dtype
        state_bytes = channels * (kernel - 1) * dtype.itemsize
        fan_in, remote = gdn_partial_work(source, output_type)
        return OpCostFactors(
            simt_fma_operations=tokens * channels * kernel,
            elementwise_operations=tokens * channels * (4 + fan_in - 1),
            chip_global_memory_load_bytes=reads * fan_in + weight_bytes + state_bytes,
            chip_global_memory_store_bytes=output_bytes + state_bytes,
            grid_synchronizations=int(fan_in > 1 or _has_replicated_physical_blocks(output_type)),
            **remote,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        del node
        return OpCost(
            flops=None,
            bytes_read=None,
            bytes_written=None,
            notes=("stateful-depthwise-convolution",),
        )


def _has_replicated_physical_blocks(output_type: IRType) -> bool:
    if not isinstance(output_type, DistributedType):
        return False
    partitioned_axes = {
        axis for policy in output_type.axis_policies if isinstance(policy, SBPSplit) for axis in policy.hierarchy_axes
    }
    exclusive_axes = () if output_type.exclusive is None else output_type.exclusive.axes
    return any(
        extent > 1 and output_type.placement.is_physical_block_axis(axis)
        and axis not in partitioned_axes and axis not in exclusive_axes
        for axis, extent in enumerate(output_type.placement.hierarchy)
    )


def gdn_partial_work(source, target):
    if not isinstance(source, DistributedType) or source.partial is None:
        return 1, {}
    fan_in = prod(source.placement.hierarchy[axis] for axis in source.partial.axes)
    if not boxing_crossing_chip_axes(source, target):
        return fan_in, {}
    factors = Boxing.cost_factors((Node("<gdn-partial>", "builtin.var", (), source),), {}, target)
    if factors is None:
        return fan_in, {}
    return fan_in, {
        "inter_chip_load_bytes": factors.inter_chip_load_bytes,
        "inter_chip_store_bytes": factors.inter_chip_store_bytes,
        "inter_chip_synchronizations": factors.inter_chip_synchronizations,
    }


def gated_delta_net_convolution(
    *,
    qkv,
    state,
    conv_weight,
    conv_kernel_size: int,
    round_products: bool = True,
    round_before_activation: bool = True,
    accumulation_order: str = "current_first",
    torch=None,
    state_out=None,
    token_states=(),
):
    from flagmega.ir.ops.core import get_evaluation_helper

    return get_evaluation_helper("gated_delta_net_convolution")(
        qkv=qkv,
        state=state,
        conv_weight=conv_weight,
        conv_kernel_size=conv_kernel_size,
        round_products=round_products,
        round_before_activation=round_before_activation,
        accumulation_order=accumulation_order,
        torch=torch,
        state_out=state_out,
        token_states=token_states,
    )




def _materialized_or_partial_axes(value: DistributedType, tensor_axis: int) -> tuple[int, ...]:
    placement_axes = set(range(value.placement.rank))
    split = value.axis_policies[tensor_axis]
    split_axes = set(split.hierarchy_axes) if isinstance(split, SBPSplit) else set()
    if any(
        not isinstance(policy, SBPBroadCast)
        for index, policy in enumerate(value.axis_policies)
        if index != tensor_axis
    ):
        raise IRSchemaError("GatedDeltaNetConvolution supports only channel distribution.")
    if value.partial is None:
        if not isinstance(split, SBPSplit) or split_axes != placement_axes:
            raise IRSchemaError(
                "GatedDeltaNetConvolution materialized QKV channels must cover the placement."
            )
        return tuple(sorted(split_axes))
    partial_axes = set(value.partial.axes)
    if split_axes & partial_axes or split_axes | partial_axes != placement_axes:
        raise IRSchemaError(
            "GatedDeltaNetConvolution partial QKV must partition all placement axes."
        )
    return tuple(range(value.placement.rank))


def _split_on(tensor, tensor_axis: int, placement, axes: tuple[int, ...]) -> DistributedType:
    policies = [SBP.broadcast() for _ in tensor.shape]
    policies[tensor_axis] = SBP.split_contiguous(axes)
    return DistributedType(tensor, tuple(policies), placement)


__all__ = ["GatedDeltaNetConvolution", "gated_delta_net_convolution"]
