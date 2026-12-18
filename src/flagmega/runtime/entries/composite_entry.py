# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Composite decode invocation and state validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from flagmega.errors import ArtifactError, EvaluationError, RuntimeContractError
from flagmega.ir import DistributedType, DType, RefType, TensorType, logical_type, tensor_type
from flagmega.ir.schemas.states.kda import KdaStateConfig
from flagmega.runtime.entries.paged_entries import _serialize_paged_cli_state
from flagmega.runtime.entries.tensor_abi import (
    _allocate_tensor,
    _bind_ref_buffers,
    _runtime_chip_index,
    _torch,
    _validate_ir_tensor,
)
from flagmega.runtime.memory.state_storage import tensor_state_storage_type
from flagmega.runtime.states.composite import (
    CompositeModelState,
    _dsa_state_config_from_entry,
    _dsa_state_values,
    _materialized_state_type,
    _paged_state_values,
)
from flagmega.runtime.states.dsa_indexer import create_dsa_indexer_state
from flagmega.runtime.states.entry_configs import (
    _paged_state_config_from_entry,
)
from flagmega.runtime.states.kda import create_kda_state
from flagmega.runtime.states.paged_attention import create_paged_attention_state


class CompositeModelEntry:
    """Runtime adapter for a model with several tensor states and one page cache.

    Some full-model graphs intentionally keep each KDA layer's state as plain
    tensors so the KDA operators can remain functional, while MLA layers use
    the structured paged-attention reference.  The flattened call-graph ABI
    contains both contracts; this adapter owns the state carry without
    encoding a fixed layer count or model-specific compiler assumptions.
    """

    result_kind = "composite_logits_token_state"

    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs) -> None:
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        function = ir_module.function_map[ir_module.entry]
        abi = ir_module.metadata.get("composite_abi")
        if not isinstance(abi, Mapping) or abi.get("schema") != "flagmega.composite-abi/v1":
            raise ArtifactError(
                "Composite model runtime requires an explicit composite_abi metadata contract."
            )
        by_name = {str(value): value for value in function.parameters}
        output_by_name = {str(value): value for value in function.outputs}
        try:
            self._input_id = by_name[str(abi["input_id"])]
            self._logits_id = output_by_name[str(abi["logits_output"])]
            self._token_id = output_by_name[str(abi["token_output"])]
        except KeyError as error:
            raise ArtifactError(f"Composite ABI references an unknown entry value: {error}") from error
        self._input_type = logical_type(ir_module.node_map[self._input_id].type)
        self._prefill_id = None
        if "prefill_input" in abi:
            try:
                self._prefill_id = by_name[str(abi["prefill_input"])]
            except KeyError as error:
                raise ArtifactError("Composite ABI references an unknown prefill input.") from error
            phase_type = ir_module.node_map[self._prefill_id].type
            if (logical_type(phase_type) != tensor_type(DType.BOOL, ())
                    or isinstance(phase_type, DistributedType)
                    and (phase_type.partial is not None or phase_type.exclusive is not None)):
                raise ArtifactError("Composite prefill input must be a replicated rank-zero bool tensor.")
        self._bind_tensor_states(ir_module, abi, by_name, output_by_name)
        paged_binding = abi.get("paged_state")
        if not isinstance(paged_binding, Mapping):
            raise ArtifactError("Composite ABI requires a paged_state binding.")
        try:
            self._paged_param = by_name[str(paged_binding["input"])]
            self._paged_output = output_by_name[str(paged_binding["output"])]
        except KeyError as error:
            raise ArtifactError(f"Composite ABI references an unknown paged state: {error}") from error
        if not isinstance(ir_module.node_map[self._paged_param].type, RefType) or not isinstance(
            ir_module.node_map[self._paged_output].type, RefType
        ):
            raise ArtifactError("Composite paged_state binding must connect RefType values.")
        dsa_binding = abi.get("dsa_state")
        self._dsa_param = self._dsa_output = None
        if dsa_binding is not None:
            if not isinstance(dsa_binding, Mapping):
                raise ArtifactError("Composite dsa_state binding must be a mapping.")
            try:
                self._dsa_param = by_name[str(dsa_binding["input"])]
                dsa_output_name = dsa_binding.get("output")
                self._dsa_output = (output_by_name[str(dsa_output_name)]
                                    if dsa_output_name is not None else None)
            except KeyError as error:
                raise ArtifactError(f"Composite ABI references an unknown DSA state: {error}") from error
            if (not isinstance(ir_module.node_map[self._dsa_param].type, RefType)
                    or (self._dsa_output is not None
                        and not isinstance(ir_module.node_map[self._dsa_output].type, RefType))):
                raise ArtifactError("Composite dsa_state binding must connect RefType values.")
        state_types = tuple(self._state_specs.values())
        if any(pair != state_types[0] for pair in state_types[1:]):
            raise ArtifactError("Composite KDA state bindings must use one homogeneous state contract.")
        logical_state_types = tuple(self._state_logical_specs.values())
        if any(pair != logical_state_types[0] for pair in logical_state_types[1:]):
            raise ArtifactError("Composite KDA state bindings must use one homogeneous ownership contract.")
        logical_pair = logical_state_types[0]
        self._kda_config = KdaStateConfig(
            layer_ids=tuple(self._state_specs),
            convolution_type=state_types[0][0],
            recurrent_type=state_types[0][1],
            logical_types=logical_pair if any(isinstance(value, DistributedType) for value in logical_pair) else None,
        )
        self._paged_config = _paged_state_config_from_entry(ir_module)
        self._dsa_config = (_dsa_state_config_from_entry(ir_module, self._dsa_param)
                            if self._dsa_param is not None else None)

    def _bind_tensor_states(self, ir_module, abi, by_name, output_by_name):
        self._state_specs: dict[object, tuple[TensorType, TensorType]] = {}
        self._state_logical_specs = {}
        self._state_inputs: dict[object, tuple[object, object]] = {}
        self._state_outputs: dict[object, tuple[object, object]] = {}
        state_buffers = dict((*self.buffer_plan.function_map[ir_module.entry].parameters,
                              *self.buffer_plan.function_map[ir_module.entry].outputs))
        bindings = abi.get("tensor_states")
        if not isinstance(bindings, (tuple, list)) or not bindings:
            raise ArtifactError("Composite ABI requires non-empty tensor_states bindings.")
        for binding in bindings:
            if not isinstance(binding, Mapping):
                raise ArtifactError("Composite tensor state binding must be a mapping.")
            state_id = binding.get("state_id")
            input_names = tuple(str(value) for value in binding.get("input", ()))
            output_names = tuple(str(value) for value in binding.get("output", ()))
            if len(input_names) != 2 or len(output_names) != 2:
                raise ArtifactError("Composite tensor state bindings require two inputs and outputs.")
            try:
                input_values = tuple(by_name[name] for name in input_names)
                output_values = tuple(output_by_name[name] for name in output_names)
            except KeyError as error:
                raise ArtifactError(f"Composite ABI references an unknown tensor state: {error}") from error
            input_logical = tuple(_materialized_state_type(ir_module.node_map[value].type) for value in input_values)
            output_logical = tuple(_materialized_state_type(ir_module.node_map[value].type) for value in output_values)
            if not all(isinstance(logical_type(value), TensorType) for value in (*input_logical, *output_logical)):
                raise ArtifactError(f"Composite tensor state {state_id!r} must use tensor values.")
            if input_logical != output_logical:
                raise ArtifactError(
                    f"Composite tensor state {state_id!r} changes shape, dtype or ownership across carry."
                )
            physical = []
            for values in (input_values, output_values):
                tensors = []
                for value in values:
                    buffers = state_buffers[value]
                    if len(buffers) != 1:
                        raise ArtifactError(f"Composite tensor state {state_id!r} must bind one buffer per tensor.")
                    tensors.append(tensor_state_storage_type(self.buffer_plan.buffer_map[buffers[0]]))
                physical.append(tuple(tensors))
            input_types, output_types = physical
            if input_types != output_types:
                raise ArtifactError(f"Composite tensor state {state_id!r} changes physical layout across carry.")
            self._state_specs[state_id] = input_types
            self._state_logical_specs[state_id] = input_logical
            self._state_inputs[state_id] = input_values
            self._state_outputs[state_id] = output_values

    def load(self, device: str = "cuda:0", *, shared_rdata=None) -> CompositeModelEntry:
        super().load(device, shared_rdata=shared_rdata)
        logical = self._kda_config.logical_types
        if logical is not None:
            from flagmega.ir.types.distributed_type import SBPSplit
            sharded = [kind for kind in logical if isinstance(kind, DistributedType) and any(
                isinstance(policy, SBPSplit) and any(kind.placement.hierarchy_levels[axis] in {"c", "d"}
                    for stage in policy.stages for axis in stage.hierarchy_axes)
                for policy in kind.axis_policies)]
            if sharded:
                chips = {kind.placement.physical_level_size("c") * kind.placement.physical_level_size("d")
                         for kind in sharded}
                if len(chips) != 1:
                    raise ArtifactError("Composite tensor states require one chip ownership contract.")
                self._kda_config = replace(self._kda_config, chip_index=_runtime_chip_index(chips.pop()))
        return self

    def create_state(self) -> CompositeModelState:
        self._require_loaded()
        return CompositeModelState(
            kda=create_kda_state(self._kda_config, device=self._device),
            paged=create_paged_attention_state(self._paged_config, device=self._device),
            next_kda=create_kda_state(self._kda_config, device=self._device),
            dsa=(create_dsa_indexer_state(self._dsa_config, device=self._device)
                 if self._dsa_config is not None else None),
        )

    def run_cli_steps(self, step_inputs: Sequence[Any]) -> dict[str, Any]:
        state = self.create_state()
        logits, next_token = self.create_outputs()
        self.prepare(step_inputs[0], state, logits=logits, next_token=next_token)
        for step_input in step_inputs:
            self.run_into(logits, next_token, step_input, state)
        self._synchronize_device(_torch())
        return {
            "logits": logits.detach().cpu(),
            "next_token": next_token.detach().cpu(),
            "kda_states": {
                layer: (conv.detach().cpu(), rec.detach().cpu())
                for layer, (conv, rec) in state.tensor_states.items()
            },
            **_serialize_paged_cli_state(state.paged),
        }

    def create_outputs(self):
        torch = _torch()
        self._require_loaded()
        return (
            _allocate_tensor(torch, logical_type(self.ir_module.node_map[self._logits_id].type), self._device),
            _allocate_tensor(torch, logical_type(self.ir_module.node_map[self._token_id].type), self._device),
        )

    def prepare(self, input_ids, state: CompositeModelState, *, logits=None, next_token=None, prefill=False):
        self._require_loaded()
        self._validate_state(input_ids, state, dynamic_values=True)
        logits_type = logical_type(self.ir_module.node_map[self._logits_id].type)
        token_type = logical_type(self.ir_module.node_map[self._token_id].type)
        torch = _torch()
        if logits is None:
            logits = _allocate_tensor(torch, logits_type, self._device)
        if next_token is None:
            next_token = _allocate_tensor(torch, token_type, self._device)
        _validate_ir_tensor("logits", logits, logits_type, self._device)
        _validate_ir_tensor("next_token", next_token, token_type, self._device)
        self._prepare_bound(self._entry_buffer_values(input_ids, state, logits, next_token, prefill=prefill))
        return self

    def run_into(self, logits, next_token, input_ids, state: CompositeModelState, *, stream=None, prefill=False):
        self._run_into(logits, next_token, input_ids, state, stream=stream, prefill=prefill, capture_graph=True)

    def _run_into(self, logits, next_token, input_ids, state, *, stream, prefill, capture_graph):
        # As with the paged-only adapters, prepare validates cache contents;
        # launches retain the structural ABI checks while device kernels own
        # state updates. Re-reading device scalars here synchronizes every
        # decode step and makes an otherwise prepared launch uncapturable.
        self._validate_state(input_ids, state, dynamic_values=False)
        logits_type = logical_type(self.ir_module.node_map[self._logits_id].type)
        token_type = logical_type(self.ir_module.node_map[self._token_id].type)
        _validate_ir_tensor("logits", logits, logits_type, self._device)
        _validate_ir_tensor("next_token", next_token, token_type, self._device)
        launch = self._launch_bound if capture_graph else self._launch_bound_eager
        launch(
            self._entry_buffer_values(input_ids, state, logits, next_token, prefill=prefill),
            stream=stream,
        )
        # The generated KDA outputs are separate buffers. Carry the complete
        # state object after the launch, just like the GDN state adapter does.
        state.kda.convolution.copy_(state.next_kda.convolution)
        state.kda.recurrent.copy_(state.next_kda.recurrent)

    def run(self, input_ids, state: CompositeModelState, *, stream=None, prefill=False):
        logits, next_token = self.create_outputs()
        self._run_into(logits, next_token, input_ids, state, stream=stream, prefill=prefill, capture_graph=False)
        return logits, next_token, state

    def _entry_buffer_values(self, input_ids, state, logits, next_token, *, prefill=False):
        if type(prefill) is not bool:
            raise RuntimeContractError("Composite prefill must be a Python bool, supplied explicitly by the caller.")
        if prefill and self._prefill_id is None:
            raise RuntimeContractError("This composite artifact has no request-phase input.")
        plan = self.buffer_plan.function_map[self.ir_module.entry]
        values: dict[str, object] = {}
        self._bind_entry_inputs(plan, values, state, input_ids, prefill)
        self._bind_entry_outputs(plan, values, state, logits, next_token)
        return values

    def _bind_entry_inputs(self, plan, values, state, input_ids, prefill):
        for value, buffers in plan.parameters:
            value_type = self.ir_module.node_map[value].type
            if isinstance(value_type, RefType):
                if value == self._paged_param:
                    values.update(_bind_ref_buffers(value_type, buffers, _paged_state_values(state.paged)))
                elif value == self._dsa_param and state.dsa is not None:
                    values.update(_bind_ref_buffers(value_type, buffers, _dsa_state_values(state.dsa)))
                else:
                    raise RuntimeContractError(f"Composite ABI has an unexpected RefType parameter {value!r}.")
                continue
            if value == self._input_id:
                if len(buffers) != 1:
                    raise RuntimeContractError("Composite input binding must contain one buffer.")
                values[buffers[0]] = input_ids
                continue
            if value == self._prefill_id:
                if len(buffers) != 1:
                    raise RuntimeContractError("Composite prefill input must contain one buffer.")
                values[buffers[0]] = prefill
                continue
            matched = False
            for state_id, input_values in self._state_inputs.items():
                for slot, input_value in enumerate(input_values):
                    if value == input_value:
                        if len(buffers) != 1:
                            raise RuntimeContractError(f"Composite state {state_id!r} has a non-scalar buffer tuple.")
                        values[buffers[0]] = (
                            state.kda.convolution_layer(state_id)
                            if slot == 0 else state.kda.recurrent_layer(state_id)
                        )
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                raise RuntimeContractError(f"Composite ABI does not bind entry parameter {value!r}.")

    def _bind_entry_outputs(self, plan, values, state, logits, next_token):
        for value, buffers in plan.outputs:
            value_type = self.ir_module.node_map[value].type
            if isinstance(value_type, RefType):
                if value == self._paged_output:
                    values.update(_bind_ref_buffers(value_type, buffers, _paged_state_values(state.paged)))
                elif value == self._dsa_output and state.dsa is not None:
                    values.update(_bind_ref_buffers(value_type, buffers, _dsa_state_values(state.dsa)))
                else:
                    raise RuntimeContractError(f"Composite ABI has an unexpected RefType output {value!r}.")
                continue
            if value == self._logits_id:
                values[buffers[0]] = logits
            elif value == self._token_id:
                values[buffers[0]] = next_token
            else:
                matched = False
                for state_id, output_values in self._state_outputs.items():
                    for slot, output_value in enumerate(output_values):
                        if value == output_value:
                            if len(buffers) != 1:
                                raise RuntimeContractError(
                                    f"Composite state {state_id!r} has a non-scalar output tuple."
                                )
                            values[buffers[0]] = (
                                state.next_kda.convolution_layer(state_id)
                                if slot == 0 else state.next_kda.recurrent_layer(state_id)
                            )
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    raise RuntimeContractError(f"Composite ABI does not bind entry output {value!r}.")

    def _validate_state(self, input_ids, state, *, dynamic_values=True):
        if not isinstance(state, CompositeModelState):
            raise RuntimeContractError("State must be CompositeModelState.")
        _validate_ir_tensor("input_ids", input_ids, self._input_type, self._device)
        state.paged.validate(dynamic_values=dynamic_values)
        if self._dsa_config is not None:
            if state.dsa is None or state.dsa.config != self._dsa_config:
                raise RuntimeContractError("DSA state does not match the final IR ABI.")
            try:
                state.dsa.validate(dynamic_values=dynamic_values)
            except EvaluationError as error:
                raise RuntimeContractError(f"DSA state does not match the final IR ABI: {error}") from error
        elif state.dsa is not None:
            raise RuntimeContractError("Unexpected DSA state for an artifact without DSA ABI.")
        if state.kda.config != self._kda_config or state.next_kda.config != self._kda_config:
            raise RuntimeContractError("KDA state does not match the final IR ABI.")
        try:
            state.kda.validate()
            state.next_kda.validate()
        except EvaluationError as error:
            raise RuntimeContractError(f"KDA state does not match the final IR ABI: {error}") from error
        for state_id, (first_type, second_type) in self._state_specs.items():
            index = state.kda.config.layer_ids.index(state_id)
            _validate_ir_tensor(f"state_{state_id}_0", state.kda.convolution[index], first_type, self._device)
            _validate_ir_tensor(f"state_{state_id}_1", state.kda.recurrent[index], second_type, self._device)
            _validate_ir_tensor(f"next_state_{state_id}_0", state.next_kda.convolution[index], first_type, self._device)
            _validate_ir_tensor(f"next_state_{state_id}_1", state.next_kda.recurrent[index], second_type, self._device)


def _is_composite_model_entry(ir_module) -> bool:
    abi = ir_module.metadata.get("composite_abi")
    function = ir_module.function_map[ir_module.entry]
    ref_count = sum(
        isinstance(ir_module.node_map[value].type, RefType)
        for value in function.parameters
    )
    return (
        isinstance(abi, Mapping)
        and abi.get("schema") == "flagmega.composite-abi/v1"
        and isinstance(abi.get("tensor_states"), (tuple, list))
        and isinstance(abi.get("paged_state"), Mapping)
        and ref_count in (1, 2)
        and (ref_count == 1 or isinstance(abi.get("dsa_state"), Mapping))
    )
