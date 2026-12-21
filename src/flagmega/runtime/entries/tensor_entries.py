# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Friendly tensor and recurrent invocation signatures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.ir import RefType, TensorType, logical_type
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateKind
from flagmega.runtime.entries.tensor_abi import _allocate_tensor, _single_tensor_output, _torch, _validate_ir_tensor
from flagmega.runtime.states.entry_configs import (
    _gdn_state_config_from_entry,
)
from flagmega.runtime.states.recurrent import (
    GatedDeltaNetState,
    create_gdn_state,
)


class SingleTensorEntry:
    """Convenience adapter for any tensor-only entry with one tensor result.

    Bufferized TIR keeps result buffers explicit and may own rdata/workspace
    pools even for a one-op graph.  This adapter preserves that physical ABI
    while exposing the ordinary ``prepare(inputs)``/``run(inputs)`` interface.
    Selection is purely structural and has no model or operation allow-list.
    """

    result_kind = "tensor"

    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs) -> None:
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        function = ir_module.function_map[ir_module.entry]
        input_types = tuple(
            logical_type(ir_module.node_map[value].type)
            for value in function.parameters
        )
        if not all(isinstance(value, TensorType) for value in input_types):
            raise ArtifactError(
                "Single-tensor runtime requires tensor-only entry parameters."
            )
        self._input_types = input_types
        self._output_name, self._output_type = _single_tensor_output(ir_module)

    @property
    def prepare_arguments(self) -> tuple[Mapping[str, object], ...]:
        """One slot per entry tensor parameter; the adapter owns the output."""
        function = self.buffer_plan.function_map[self.ir_module.entry]
        return tuple(
            {
                "name": str(value),
                "buffer": str(buffers[0]) if len(buffers) == 1 else str(value),
            }
            for value, buffers in function.parameters
        )

    def create_outputs(self, *inputs):
        self._require_loaded()
        if self._runtime_dim_names:
            self._validate_inputs(inputs)
            values = self._entry_buffer_values(inputs, None)
            dims = self._resolve_runtime_dims({
                arg["name"]: values[arg["buffer"]] for arg in self.external_arguments
                if arg["role"] == "parameter"
            })
            edge = next(edge for edge, _ in self._external_shapes if edge["role"] == "result")
            return self._allocate_runtime_output(edge["name"], dims)
        return _allocate_tensor(_torch(), self._output_type, self._device)

    def prepare(self, *inputs, output=None):
        self._validate_inputs(inputs)
        if output is None:
            output = self.create_outputs(*inputs) if self._runtime_dim_names else self.create_outputs()
        if not self._runtime_dim_names:
            _validate_ir_tensor("output", output, self._output_type, self._device)
        self._prepare_bound(self._entry_buffer_values(inputs, output))
        return self

    def run_into(self, output, *inputs, stream=None) -> None:
        self._run_into(output, inputs, stream=stream, capture_graph=True)

    def _run_into(self, output, inputs, *, stream, capture_graph):
        self._validate_inputs(inputs)
        if self._runtime_dim_names:
            super().run_into(*self._external_values(self._entry_buffer_values(inputs, output)), stream=stream)
            return
        _validate_ir_tensor("output", output, self._output_type, self._device)
        launch = self._launch_bound if capture_graph else self._launch_bound_eager
        launch(self._entry_buffer_values(inputs, output), stream=stream)

    def run(self, *inputs, stream=None):
        output = self.create_outputs(*inputs) if self._runtime_dim_names else self.create_outputs()
        self._run_into(output, inputs, stream=stream, capture_graph=False)
        return output

    def _validate_inputs(self, inputs) -> None:
        self._require_loaded()
        if len(inputs) != len(self._input_types):
            raise RuntimeContractError(
                f"Entry expects {len(self._input_types)} tensor inputs, "
                f"got {len(inputs)}."
            )
        if self._runtime_dim_names:
            return
        for index, (value, value_type) in enumerate(
            zip(inputs, self._input_types, strict=True)
        ):
            _validate_ir_tensor(
                f"input {index}", value, value_type, self._device
            )

    def _entry_buffer_values(self, inputs, output) -> dict[str, object]:
        function = self.buffer_plan.function_map[self.ir_module.entry]
        values: dict[str, object] = {}
        for (value, buffers), actual in zip(
            function.parameters, inputs, strict=True
        ):
            if len(buffers) != 1:
                raise RuntimeContractError(
                    f"Entry parameter {value!r} has a non-scalar buffer tuple."
                )
            values[buffers[0]] = actual
        output_bindings = dict(function.outputs)[self._output_name]
        if len(output_bindings) != 1:
            raise RuntimeContractError(
                f"Entry output {self._output_name!r} has a non-scalar buffer tuple."
            )
        values[output_bindings[0]] = output
        return values


class GatedDeltaNetEntry:
    """State-friendly runtime adapter; generated code remains model-neutral."""

    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs) -> None:
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        self._state_config = _gdn_state_config_from_entry(ir_module)

    result_kind = "tensor_state"

    def run_cli_steps(self, step_inputs: Sequence[Any]) -> dict[str, Any]:
        state = self.create_state()
        output = self.create_outputs()
        self.prepare(step_inputs[0], state, output=output)
        for step_input in step_inputs:
            self.run_into(output, step_input, state)
        self._synchronize_device(_torch())
        return {
            "hidden": output.detach().cpu(),
            "convolution_state": state.convolution.detach().cpu(),
            "recurrent_state": state.recurrent.detach().cpu(),
        }

    def create_outputs(self):
        torch = _torch()
        self._require_loaded()
        _, output_type = _single_tensor_output(self.ir_module)
        return _allocate_tensor(torch, output_type, self._device)

    def create_state(self) -> GatedDeltaNetState:
        torch = _torch()
        self._require_loaded()
        config = self._state_config
        state = create_gdn_state(config, device=self._device)
        if config.is_ragged:
            state = state.bind_batch(
                state_slots=torch.zeros(1, dtype=torch.int32, device=self._device),
                query_start_loc=torch.arange(2, dtype=torch.int32, device=self._device),
            )
        return state

    def prepare(self, input_ids, state: GatedDeltaNetState, *, output=None):
        torch = _torch()
        self._require_loaded()
        self._validate_state(input_ids, state)
        _, output_type = _single_tensor_output(self.ir_module)
        if output is None:
            output = _allocate_tensor(torch, output_type, self._device)
        _validate_ir_tensor("output", output, output_type, self._device)
        values = self._entry_buffer_values(
            input_ids, state, output=output
        )
        self._prepare_bound(values)
        return self

    def run_into(self, output, input_ids, state: GatedDeltaNetState, *, stream=None):
        self._run_into(output, input_ids, state, stream=stream, capture_graph=True)

    def _run_into(self, output, input_ids, state, *, stream, capture_graph):
        self._validate_state(input_ids, state)
        _, output_type = _single_tensor_output(self.ir_module)
        _validate_ir_tensor("output", output, output_type, self._device)
        launch = self._launch_bound if capture_graph else self._launch_bound_eager
        launch(
            self._entry_buffer_values(input_ids, state, output=output),
            stream=stream,
        )

    def run(self, input_ids, state: GatedDeltaNetState, *, stream=None):
        torch = _torch()
        _, output_type = _single_tensor_output(self.ir_module)
        output = _allocate_tensor(torch, output_type, self._device)
        self._run_into(output, input_ids, state, stream=stream, capture_graph=False)
        return output, state

    def _entry_buffer_values(self, input_ids, state, *, output):
        function = self.buffer_plan.function_map[self.ir_module.entry]
        values: dict[str, object] = {}
        tensor_parameters = [
            (value, buffers)
            for value, buffers in function.parameters
            if not isinstance(self.ir_module.node_map[value].type, RefType)
        ]
        if len(tensor_parameters) != 1 or len(tensor_parameters[0][1]) != 1:
            raise RuntimeContractError(
                "GDN runtime requires one tensor entry parameter."
            )
        values[tensor_parameters[0][1][0]] = input_ids
        state_buffers = next(
            buffers for value, buffers in function.parameters
            if isinstance(self.ir_module.node_map[value].type, RefType)
        )
        state_values = tuple(state.tensor_fields().values())
        values.update(dict(zip(
            state_buffers,
            state_values,
            strict=True,
        )))
        for value, buffers in function.outputs:
            value_type = self.ir_module.node_map[value].type
            if isinstance(value_type, RefType):
                values.update(dict(zip(
                    buffers,
                    state_values,
                    strict=True,
                )))
            else:
                if len(buffers) != 1:
                    raise RuntimeContractError(
                        f"GDN output {value!r} has a non-scalar buffer tuple."
                    )
                values[buffers[0]] = output
        return values

    def _validate_state(self, input_ids, state) -> None:
        torch = _torch()
        if (
            not isinstance(input_ids, torch.Tensor)
            or tuple(input_ids.shape) != (1,)
            or input_ids.dtype != torch.int32
        ):
            raise RuntimeContractError("input_ids must be int32[1].")
        if not isinstance(state, GatedDeltaNetState):
            raise RuntimeContractError("state must be GatedDeltaNetState.")
        config = self._state_config
        expected = (
            config.storage_shape(GatedDeltaNetStateKind.CONVOLUTION),
            config.storage_shape(GatedDeltaNetStateKind.RECURRENT),
        )
        if (
            tuple(state.convolution.shape) != expected[0]
            or state.convolution.dtype != torch.bfloat16
            or tuple(state.recurrent.shape) != expected[1]
            or state.recurrent.dtype != torch.float32
        ):
            raise RuntimeContractError("GDN state does not match the final IR ABI.")
