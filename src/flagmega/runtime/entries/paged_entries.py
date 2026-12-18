# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged-attention layer and model invocation signatures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.errors import RuntimeContractError
from flagmega.ir import DType, RefType
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.runtime.entries.tensor_abi import (
    _allocate_tensor,
    _bind_ref_buffers,
    _named_tensor_outputs,
    _output_by_dtype,
    _single_tensor_output,
    _torch,
    _validate_ir_tensor,
)
from flagmega.runtime.states.entry_configs import (
    _paged_state_config_from_entry,
)
from flagmega.runtime.states.paged_attention import PagedAttentionState, create_paged_attention_state


class PagedAttentionEntry:
    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs) -> None:
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        self._state_config = _paged_state_config_from_entry(ir_module)

    @property
    def state_config(self) -> PagedAttentionStateConfig:
        return self._state_config

    def create_state(self) -> PagedAttentionState:
        self._require_loaded()
        return create_paged_attention_state(
            self._state_config, device=self._device
        )

    def _validate_inputs(
        self,
        input_ids,
        state: PagedAttentionState,
        *,
        dynamic_values: bool = True,
    ) -> None:
        torch = _torch()
        if (
            not isinstance(input_ids, torch.Tensor)
            or tuple(input_ids.shape) != (1,)
            or input_ids.dtype != torch.int32
        ):
            raise RuntimeContractError("input_ids must be int32[1].")
        if not isinstance(state, PagedAttentionState):
            raise RuntimeContractError("state must be PagedAttentionState.")
        if state.config != self._state_config:
            raise RuntimeContractError(
                "Paged-attention state does not match the final IR ABI."
            )
        state.validate(dynamic_values=dynamic_values)

    def _entry_buffer_values(
        self,
        input_ids,
        state: PagedAttentionState,
        outputs_by_value: Mapping[str, object],
    ) -> dict[str, object]:
        function = self.buffer_plan.function_map[self.ir_module.entry]
        values: dict[str, object] = {}
        state_values = {
            "kv_caches": state.kv_caches,
            "query_start_loc": state.query_start_loc,
            "seq_lens": state.seq_lens,
            "slot_mapping": state.slot_mapping,
            "block_table": state.block_table,
        }
        for value, buffers in function.parameters:
            value_type = self.ir_module.node_map[value].type
            if isinstance(value_type, RefType):
                values.update(_bind_ref_buffers(value_type, buffers, state_values))
            else:
                if len(buffers) != 1:
                    raise RuntimeContractError(
                        f"Entry parameter {value!r} has a non-scalar buffer tuple."
                    )
                values[buffers[0]] = input_ids
        for value, buffers in function.outputs:
            value_type = self.ir_module.node_map[value].type
            if isinstance(value_type, RefType):
                values.update(_bind_ref_buffers(value_type, buffers, state_values))
                continue
            try:
                output = outputs_by_value[value]
            except KeyError as error:
                raise RuntimeContractError(
                    f"Runtime adapter did not bind entry output {value!r}."
                ) from error
            if len(buffers) != 1:
                raise RuntimeContractError(
                    f"Entry output {value!r} has a non-scalar buffer tuple."
                )
            values[buffers[0]] = output
        return values


def _serialize_paged_cli_state(state: PagedAttentionState) -> dict[str, Any]:
    return {
        "kv_caches": state.kv_caches.detach().cpu(),
        "query_start_loc": state.query_start_loc.detach().cpu(),
        "seq_lens": state.seq_lens.detach().cpu(),
        "slot_mapping": state.slot_mapping.detach().cpu(),
        "block_table": state.block_table.detach().cpu(),
    }


class PagedAttentionLayerEntry(PagedAttentionEntry):
    """Friendly adapter for an entry returning one tensor and updated state."""

    result_kind = "tensor_state"

    def run_cli_steps(self, step_inputs: Sequence[Any]) -> dict[str, Any]:
        state = self.create_state()
        output = self.create_outputs()
        self.prepare(step_inputs[0], state, output=output)
        for step_input in step_inputs:
            self.run_into(output, step_input, state)
        self._synchronize_device(_torch())
        return {"hidden": output.detach().cpu(), **_serialize_paged_cli_state(state)}

    def create_outputs(self):
        torch = _torch()
        self._require_loaded()
        _, output_type = _single_tensor_output(self.ir_module)
        return _allocate_tensor(torch, output_type, self._device)

    def prepare(self, input_ids, state: PagedAttentionState, *, output=None):
        torch = _torch()
        self._require_loaded()
        self._validate_inputs(input_ids, state, dynamic_values=True)
        output_name, output_type = _single_tensor_output(self.ir_module)
        if output is None:
            output = _allocate_tensor(torch, output_type, self._device)
        _validate_ir_tensor("output", output, output_type, self._device)
        self._prepare_bound(self._entry_buffer_values(
            input_ids, state, {output_name: output}
        ))
        return self

    def run_into(self, output, input_ids, state: PagedAttentionState, *, stream=None):
        self._run_into(output, input_ids, state, stream=stream, capture_graph=True)

    def _run_into(self, output, input_ids, state, *, stream, capture_graph):
        # prepare() proves content-dependent invariants such as cache capacity
        # and the physical page table.  A prepared launch may update cache
        # contents but not its structural ABI; re-running CUDA reductions to
        # prove the same invariant on every token would put validation kernels
        # on the decode critical path.
        self._validate_inputs(input_ids, state, dynamic_values=False)
        output_name, output_type = _single_tensor_output(self.ir_module)
        _validate_ir_tensor("output", output, output_type, self._device)
        launch = self._launch_bound if capture_graph else self._launch_bound_eager
        launch(
            self._entry_buffer_values(input_ids, state, {output_name: output}),
            stream=stream,
        )

    def run(self, input_ids, state: PagedAttentionState, *, stream=None):
        torch = _torch()
        output_name, output_type = _single_tensor_output(self.ir_module)
        output = _allocate_tensor(torch, output_type, self._device)
        self._run_into(output, input_ids, state, stream=stream, capture_graph=False)
        return output, state


class PagedAttentionModelEntry(PagedAttentionEntry):
    """Friendly adapter for logits/token outputs and an updated cache state."""

    result_kind = "logits_token_state"

    def _hidden_output(self, outputs):
        """Return (name, type) for the optional bfloat16 hidden output, or None."""
        items = [(n, t) for n, t in outputs.items() if t.dtype == DType.BFLOAT16]
        if len(items) == 1:
            return items[0]
        return None

    def run_cli_steps(self, step_inputs: Sequence[Any]) -> dict[str, Any]:
        state = self.create_state()
        outputs = self.create_outputs()
        logits, next_token = outputs[:2]
        hidden_args = {"hidden": outputs[2]} if len(outputs) > 2 else {}
        self.prepare(step_inputs[0], state, logits=logits, next_token=next_token, **hidden_args)
        for step_input in step_inputs:
            self.run_into(logits, next_token, step_input, state, **hidden_args)
        self._synchronize_device(_torch())
        result = {
            "logits": logits.detach().cpu(),
            "next_token": next_token.detach().cpu(),
            **_serialize_paged_cli_state(state),
        }
        if hidden_args:
            result["hidden"] = outputs[2].detach().cpu()
        return result

    def create_outputs(self):
        torch = _torch()
        self._require_loaded()
        outputs = _named_tensor_outputs(self.ir_module)
        _, logits_type = _output_by_dtype(outputs, DType.FLOAT32)
        _, token_type = _output_by_dtype(outputs, DType.INT32)
        result = [
            _allocate_tensor(torch, logits_type, self._device),
            _allocate_tensor(torch, token_type, self._device),
        ]
        h = self._hidden_output(outputs)
        if h is not None:
            result.append(_allocate_tensor(torch, h[1], self._device))
        return tuple(result)

    def prepare(
        self,
        input_ids,
        state: PagedAttentionState,
        *,
        logits=None,
        next_token=None,
        hidden=None,
    ):
        torch = _torch()
        self._require_loaded()
        self._validate_inputs(input_ids, state, dynamic_values=True)
        outputs = _named_tensor_outputs(self.ir_module)
        logits_name, logits_type = _output_by_dtype(outputs, DType.FLOAT32)
        token_name, token_type = _output_by_dtype(outputs, DType.INT32)
        if logits is None:
            logits = _allocate_tensor(torch, logits_type, self._device)
        if next_token is None:
            next_token = _allocate_tensor(torch, token_type, self._device)
        _validate_ir_tensor("logits", logits, logits_type, self._device)
        _validate_ir_tensor("next_token", next_token, token_type, self._device)
        output_bindings = {logits_name: logits, token_name: next_token}
        h = self._hidden_output(outputs)
        if h is not None:
            if hidden is None:
                hidden = _allocate_tensor(torch, h[1], self._device)
            output_bindings[h[0]] = hidden
        self._prepare_bound(self._entry_buffer_values(
            input_ids,
            state,
            output_bindings,
        ))
        return self

    def run_into(
        self,
        logits,
        next_token,
        input_ids,
        state: PagedAttentionState,
        *,
        hidden=None,
        stream=None,
    ) -> None:
        self._run_into(logits, next_token, input_ids, state, hidden=hidden, stream=stream, capture_graph=True)

    def _run_into(self, logits, next_token, input_ids, state, *, hidden, stream, capture_graph):
        self._validate_inputs(input_ids, state, dynamic_values=False)
        outputs = _named_tensor_outputs(self.ir_module)
        logits_name, logits_type = _output_by_dtype(outputs, DType.FLOAT32)
        token_name, token_type = _output_by_dtype(outputs, DType.INT32)
        _validate_ir_tensor("logits", logits, logits_type, self._device)
        _validate_ir_tensor("next_token", next_token, token_type, self._device)
        output_bindings = {logits_name: logits, token_name: next_token}
        h = self._hidden_output(outputs)
        if h is not None:
            if hidden is None:
                hidden = _allocate_tensor(_torch(), h[1], self._device)
                capture_graph = False
            output_bindings[h[0]] = hidden
        launch = self._launch_bound if capture_graph else self._launch_bound_eager
        launch(
            self._entry_buffer_values(
                input_ids,
                state,
                output_bindings,
            ),
            stream=stream,
        )

    def run(self, input_ids, state: PagedAttentionState, *, hidden=None, stream=None):
        torch = _torch()
        outputs = _named_tensor_outputs(self.ir_module)
        _, logits_type = _output_by_dtype(outputs, DType.FLOAT32)
        _, token_type = _output_by_dtype(outputs, DType.INT32)
        logits = _allocate_tensor(torch, logits_type, self._device)
        next_token = _allocate_tensor(torch, token_type, self._device)
        self._run_into(logits, next_token, input_ids, state, hidden=hidden, stream=stream, capture_graph=False)
        return (logits, next_token, hidden, state) if hidden is not None else (logits, next_token, state)
