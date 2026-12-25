# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged-attention layer and model invocation signatures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from flagmega.errors import EvaluationError, RuntimeContractError
from flagmega.ir import DType, RefType, logical_type
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.runtime.entries.tensor_abi import (
    _allocate_tensor,
    _bind_ref_buffers,
    _fixed_shape,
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


@dataclass
class _RaggedDecodeState(PagedAttentionState):
    positions: Any
    logits_indices: Any

    def advance(self):
        block_size = self.config.block_size
        self.positions.copy_(self.seq_lens)
        safe_position = self.positions.to(dtype=_torch().int64).clamp(max=self.config.max_sequence_length - 1)
        page = self.block_table[0].index_select(0, safe_position // block_size)
        self.slot_mapping.copy_(page.to(dtype=_torch().int64) * block_size + safe_position % block_size)
        self.seq_lens.add_(1)


class PagedAttentionEntry:
    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs) -> None:
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        self._state_config = _paged_state_config_from_entry(ir_module)

    @property
    def state_config(self) -> PagedAttentionStateConfig:
        return self._state_config

    def create_state(self) -> PagedAttentionState:
        self._require_loaded()
        config = self._state_config
        state = create_paged_attention_state(config, device=self._device)
        if not config.is_ragged:
            return state
        torch = _torch()
        return _RaggedDecodeState(
            state.kv_caches, torch.tensor([0, 1], dtype=torch.int32, device=self._device),
            torch.zeros(1, dtype=torch.int32, device=self._device),
            torch.zeros(1, dtype=torch.int64, device=self._device),
            torch.arange(config.max_blocks_per_seq, dtype=torch.int32, device=self._device).reshape(1, -1),
            config, torch.zeros(1, dtype=torch.int32, device=self._device),
            torch.zeros(1, dtype=torch.int32, device=self._device),
        )

    def _validate_inputs(
        self,
        input_ids,
        state: PagedAttentionState,
        *,
        dynamic_values: bool = True,
        additional_tokens: int = 0,
        expected_tokens: int = 1,
    ) -> None:
        torch = _torch()
        if (
            not isinstance(input_ids, torch.Tensor)
            or tuple(input_ids.shape) != (expected_tokens,)
            or input_ids.dtype != torch.int32
        ):
            raise RuntimeContractError(f"input_ids must be int32[{expected_tokens}].")
        if not isinstance(state, PagedAttentionState):
            raise RuntimeContractError("state must be PagedAttentionState.")
        if state.config != self._state_config:
            raise RuntimeContractError(
                "Paged-attention state does not match the final IR ABI."
            )
        if isinstance(state, _RaggedDecodeState):
            state.validate(dynamic_values=False)
            if dynamic_values:
                position = state.sequence_length
                if not 0 <= position < state.config.max_sequence_length:
                    raise RuntimeContractError("Ragged single-token entry has exhausted its page table.")
                state._validate_page_table(position + 1)
        else:
            try:
                state.validate(
                    dynamic_values=dynamic_values,
                    additional_tokens=additional_tokens,
                )
            except EvaluationError as error:
                raise RuntimeContractError(str(error)) from error

    @staticmethod
    def _advance_ragged(state, stream):
        if isinstance(state, _RaggedDecodeState):
            with nullcontext() if stream is None else _torch().cuda.stream(stream):
                state.advance()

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
                name = self.ir_module.node_map[value].attrs.get("name")
                values[buffers[0]] = (getattr(state, name) if isinstance(state, _RaggedDecodeState)
                                      and name in {"positions", "logits_indices"} else input_ids)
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
        if isinstance(state, _RaggedDecodeState) and len(step_inputs) > state.config.max_sequence_length:
            raise RuntimeContractError("Decode steps exceed the cache capacity.")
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
        self._validate_inputs(
            input_ids, state, dynamic_values=True, additional_tokens=1
        )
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
        # CPU eager launches revalidate the pending cache write so a repeated
        # run cannot advance beyond capacity or activate an aliased page.
        # CUDA graphs retain their prepared structural ABI validation path.
        is_cpu = _torch().device(self._device).type == "cpu"
        self._validate_inputs(
            input_ids,
            state,
            dynamic_values=is_cpu,
            additional_tokens=1 if is_cpu else 0,
        )
        output_name, output_type = _single_tensor_output(self.ir_module)
        _validate_ir_tensor("output", output, output_type, self._device)
        self._advance_ragged(state, stream)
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
        if isinstance(state, _RaggedDecodeState) and len(step_inputs) > state.config.max_sequence_length:
            raise RuntimeContractError("Decode steps exceed the cache capacity.")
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
        self._validate_inputs(
            input_ids, state, dynamic_values=True, additional_tokens=1
        )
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
        is_cpu = _torch().device(self._device).type == "cpu"
        self._validate_inputs(
            input_ids,
            state,
            dynamic_values=is_cpu,
            additional_tokens=1 if is_cpu else 0,
        )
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
        self._advance_ragged(state, stream)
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


class PagedAttentionPrefillEntry(PagedAttentionEntry):
    """Friendly adapter for a fixed-size token chunk returning last-token logits.

    One ``run_into`` appends the whole chunk to the cache and advances the
    sequence by ``num_tokens``; the logits describe the chunk's final token.
    """

    result_kind = "logits_state"

    @property
    def num_tokens(self) -> int:
        function = self.ir_module.function_map[self.ir_module.entry]
        parameter = next(
            self.ir_module.node_map[value].type for value in function.parameters
            if not isinstance(self.ir_module.node_map[value].type, RefType))
        return _fixed_shape(logical_type(parameter), "Prefill input_ids")[0]

    def create_outputs(self):
        torch = _torch()
        self._require_loaded()
        return _allocate_tensor(torch, _single_tensor_output(self.ir_module)[1], self._device)

    def _check(self, input_ids, state, logits, *, dynamic_values: bool):
        self._validate_inputs(
            input_ids, state, dynamic_values=dynamic_values,
            additional_tokens=self.num_tokens, expected_tokens=self.num_tokens,
        )
        _validate_ir_tensor("logits", logits, _single_tensor_output(self.ir_module)[1], self._device)

    def prepare(self, input_ids, state: PagedAttentionState, *, logits=None):
        torch = _torch()
        self._require_loaded()
        logits_name, logits_type = _single_tensor_output(self.ir_module)
        if logits is None:
            logits = _allocate_tensor(torch, logits_type, self._device)
        self._check(input_ids, state, logits, dynamic_values=True)
        self._prepare_bound(self._entry_buffer_values(
            input_ids, state, {logits_name: logits}
        ))
        return self

    def run_into(self, logits, input_ids, state: PagedAttentionState, *, stream=None):
        self._check(input_ids, state, logits, dynamic_values=_torch().device(self._device).type == "cpu")
        logits_name, _ = _single_tensor_output(self.ir_module)
        self._launch_bound(
            self._entry_buffer_values(input_ids, state, {logits_name: logits}),
            stream=stream,
        )

    def run(self, input_ids, state: PagedAttentionState, *, stream=None):
        logits = self.create_outputs()
        self.run_into(logits, input_ids, state, stream=stream)
        return logits, state
