# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A one-layer, non-owning view of persistent Gated DeltaNet state.

The dynamic layer operand is part of the reusable decoder ABI. Both result
fields alias the corresponding input field: field byte offset equals layer_id
times the field's single-layer byte size. Lowering must preserve these views,
not allocate or copy new state. This op itself does not read/write field data.
"""


from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, RefType, TensorType, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, ParameterKind, input_parameter, op_definition
from flagmega.ir.schemas.states.gdn import (
    GDN_ACTIVATION_DTYPES,
    GDN_STATE_REF_KIND,
    GDN_UPDATES_REF,
    gdn_state_config_from_type,
    is_ragged_gdn_type,
)
from flagmega.ir.schemas.states.speculative_verify import GDN_TRACE_LAYOUT, split_verify_trace
from flagmega.ir.types import VectorType
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition("nn.gdn_state_slice", namespace="nn", functional_name="gated_delta_net_state_slice",
               display_name="NN.GatedDeltaNetStateSlice")
class GatedDeltaNetStateSlice(OpDefinition):
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE, memory_effect=MemoryEffect.NONE)
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    reference_view_input_parameters = (state,)

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.state.type_of(inputs)
        if source.name == GDN_UPDATES_REF:
            fields = dict(source.fields)
            recurrent = fields.get("recurrent")
            if set(fields) != {"recurrent"} or not isinstance(recurrent, TensorType) or recurrent.rank < 1:
                raise IRSchemaError("GatedDeltaNetStateSlice updates ref requires a rank>=1 recurrent field.")
            return RefType(source.name, (("recurrent", tensor_type(recurrent.dtype, (1, *recurrent.shape[1:]))),))
        if source.name != GDN_STATE_REF_KIND:
            raise IRSchemaError("GatedDeltaNetStateSlice requires a configured GDN state reference.")
        if is_ragged_gdn_type(source):
            config = gdn_state_config_from_type(source)
            layer = cls.layer_id.read(inputs)
            if (layer.op in {"builtin.scalar_const", "tir.scalar_const"}
                    and not 0 <= layer.attrs["value"] < config.num_layers):
                raise IRSchemaError("GatedDeltaNetStateSlice layer is outside the state pool.")
            return replace(config, num_layers=1).ref_type
        base, _ = split_verify_trace(source, GDN_TRACE_LAYOUT)
        fields = dict(base.fields)
        if set(fields) != {"convolution", "recurrent"}:
            raise IRSchemaError("GatedDeltaNetStateSlice requires convolution/recurrent fields.")
        result = []
        for name, rank, dtype in (
            ("convolution", 3, GDN_ACTIVATION_DTYPES),
            ("recurrent", 4, {DType.FLOAT32}),
        ):
            field = fields[name]
            if (not isinstance(field, TensorType) or field.rank != rank or not isinstance(field.dtype, VectorType)
                    or field.dtype.elem_type not in dtype
                    or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in field.shape)):
                raise IRSchemaError(f"GatedDeltaNetStateSlice {name} requires the static packed state ABI.")
            result.append((name, tensor_type(field.dtype, (1, *field.shape[1:]), layout=field.layout)))
        if fields["convolution"].shape[0] != fields["recurrent"].shape[0]:
            raise IRSchemaError("GatedDeltaNetStateSlice fields must have the same layer extent.")
        traces = ((name, tensor_type(field.dtype, (1, *field.shape[1:]), layout=field.layout))
                  for name, field in source.fields[len(base.fields):])
        return RefType(source.name, (*result, *traces))

    @classmethod
    def cost(cls, node):
        return OpCost(flops=0, bytes_read=0, bytes_written=0, notes=("non-owning-state-layer-view", ))
