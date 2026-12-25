# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-program C++ serve runtime sharing leading weights via MappedReadonlyPool."""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.core.device_backend import synchronize_device
from flagmega.runtime.entries.tensor_abi import _torch


class HostStagedCppBundleRuntime:
    """Coordinate a T=1 C++ decode runtime and fixed-T C++ prefill chunk runtimes."""

    result_kind = "host_staged_logits_token_state"

    def __init__(
        self,
        artifact: Path,
        manifest: Mapping[str, Any],
        decode_module: Any,
        programs: Sequence[tuple[int, Any]],
        *,
        leading_nbytes: int,
    ) -> None:
        self.artifact = Path(artifact)
        self.manifest = dict(manifest)
        self.ir_module = decode_module
        self._leading_nbytes = int(leading_nbytes)
        self._programs = tuple(sorted(programs, key=lambda item: item[0]))
        decode_entries = [rt for tokens, rt in self._programs if tokens == 1]
        if len(decode_entries) != 1:
            raise ArtifactError("C++ serve bundle requires exactly one T=1 decode program.")
        self._decode = decode_entries[0]
        self._prefill = tuple(sorted(((t, rt) for t, rt in self._programs if t > 1), key=lambda item: -item[0]))
        self.prefill_chunk_sizes = tuple(t for t, _ in self._prefill)
        self._mapped_pool = None
        self._device: str | None = None
        self._trust_verified = False
        self._prefill_prepared: dict[int, tuple[weakref.ref[Any], dict[int, tuple[Any, Any, Any, Any]]]] = {}
        self._decode_history_base: dict[int, tuple[weakref.ref[Any], tuple[tuple[Any, ...], tuple[Any, ...]]]] = {}
        self._decode_input = None

    def _register_history_base(self, state: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        key = id(state)
        entry = self._decode_history_base.get(key)
        if entry is not None and entry[0]() is state:
            return entry[1]
        base = (state.history, state.next_history)
        ref = weakref.ref(state)
        self._decode_history_base[key] = (ref, base)
        self._prefill_prepared.pop(key, None)

        def _cleanup(
            k: int = key,
            expected_ref: weakref.ref[Any] = ref,
            hist_map=self._decode_history_base,
            prep_map=self._prefill_prepared,
        ) -> None:
            if hist_map.get(k, (None,))[0] is expected_ref:
                hist_map.pop(k, None)
            if prep_map.get(k, (None,))[0] is expected_ref:
                prep_map.pop(k, None)

        weakref.finalize(state, _cleanup)
        return base

    def _history_base_for(self, state: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        entry = self._decode_history_base.get(id(state))
        if entry is not None and entry[0]() is state:
            return entry[1]
        return (state.history, state.next_history)

    @property
    def device(self):
        return self._decode.device

    @property
    def _capacity(self) -> int:
        return self._decode._capacity

    @property
    def resource_report(self):
        return self._decode.resource_report

    @property
    def captured_graph_count(self) -> int:
        return len(getattr(self._decode, "_cuda_graphs", ()))

    def _share_device_ngram_tables(self, device: str) -> None:
        cached_tables = self._decode._device_tables()
        if not cached_tables:
            return
        for _, prefill_rt in self._prefill:
            p_rows = getattr(prefill_rt, "_staged_rows", ())
            if len(p_rows) == len(cached_tables):
                for (p_table, _), cached in zip(p_rows, cached_tables, strict=True):
                    p_table._device_table = cached

    def load(self, device: str):
        torch = _torch()
        self._device = str(device)
        use_hip_vm = (
            torch.device(device).type == "cuda"
            and bool(getattr(torch.version, "hip", None))
        )
        shared_pool = None
        if use_hip_vm:
            from flagmega.runtime.memory.mapped_readonly import MappedReadonlyPool

            shared_pool = MappedReadonlyPool.from_split_serve(self._leading_nbytes, device=device)
            self._mapped_pool = shared_pool
        try:
            for _, rt in self._programs:
                rt._trust_verified = self._trust_verified
                if shared_pool is not None:
                    rt.load_with_shared_rdata(device, shared_pool)
                else:
                    rt.load(device)
            self._share_device_ngram_tables(device)
        except BaseException:
            self.close()
            raise
        self._decode_input = torch.zeros((1,), dtype=torch.int32, device=device)
        return self

    def create_state(self):
        state = self._decode.create_state()
        self._register_history_base(state)
        return state

    def create_outputs(self):
        return self._decode.create_outputs()

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
        self._register_history_base(state)
        return self

    def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True, token_value=None):
        self._decode.run_into(
            logits, next_token, input_ids, state,
            stream=stream, capture_graph=capture_graph, token_value=token_value,
        )

    def read_next_token(self, token, state):
        return self._decode.read_next_token(token, state)

    def _get_prefill_binding(self, chunk_size: int, prefill_rt: Any, state: Any):
        key = id(state)
        base_a, base_b = self._register_history_base(state)
        entry = self._prefill_prepared.get(key)
        if entry is None or entry[0]() is not state:
            by_chunk: dict[int, tuple[Any, Any, Any, Any]] = {}
            self._prefill_prepared[key] = (weakref.ref(state), by_chunk)
        else:
            by_chunk = entry[1]
        cached = by_chunk.get(chunk_size)
        if cached is not None:
            return cached
        torch = _torch()
        p_state = prefill_rt.create_state(shared_state=state)
        p_state.history = base_a
        p_state.next_history = base_b
        p_state.reference_values = ()
        p_state.binding_template = None
        p_logits, p_next = prefill_rt.create_outputs()
        p_input = torch.zeros((chunk_size,), dtype=torch.int32, device=self._device)
        prefill_rt.prepare(p_input, p_state, logits=p_logits, next_token=p_next)
        binding = (p_state, p_logits, p_next, p_input)
        by_chunk[chunk_size] = binding
        return binding

    def prefill_into(
        self,
        logits,
        next_token,
        tokens: Sequence[int],
        state,
        *,
        capture_graph: bool = True,
    ) -> None:
        token_list = list(tokens)
        total = len(token_list)
        if total == 0:
            return
        vocab_size = self._decode._config["vocab_size"]
        if any(type(token) is not int or not 0 <= token < vocab_size for token in token_list):
            raise RuntimeContractError("Host prefill requires valid token IDs.")
        if state.length + total > self._capacity:
            raise RuntimeContractError("Host prefill exceeds artifact cache capacity.")
        torch = _torch()
        base_a, base_b = self._history_base_for(state)
        smallest = self._prefill[-1][0] if self._prefill else 0

        # Run the body tokens[:-1] through compiled prefill chunks (with optional keep_tokens
        # padding for the final chunk), then finish the final token through s1 decode so logits
        # and next_token always come from the exact compiled decode step.
        body = token_list[:-1] if self._prefill and total > 1 else []
        pos = 0
        while pos < len(body):
            rest = len(body) - pos
            # Pick the largest chunk program whose padding is shorter than one smallest chunk,
            # fits within context capacity, and satisfies its minimum kept_rows threshold.
            chosen = None
            for chunk_size, prefill_rt in self._prefill:
                kept_rows = int(getattr(prefill_rt, "_kept_rows", 0) or 0)
                can_pad = kept_rows > 0
                if state.length + chunk_size > self._capacity:
                    continue
                if can_pad:
                    if chunk_size < rest + smallest and min(rest, chunk_size) >= kept_rows:
                        chosen = (chunk_size, prefill_rt)
                        break
                elif chunk_size <= rest:
                    chosen = (chunk_size, prefill_rt)
                    break
            if chosen is None:
                break
            chunk_size, prefill_rt = chosen
            chunk = body[pos:pos + chunk_size]
            count = len(chunk)
            if state.history is not base_a:
                for dst, src in zip(base_a, state.history, strict=True):
                    dst.copy_(src)
                state.history, state.next_history = base_a, base_b
            p_state, p_logits, p_next, p_input = self._get_prefill_binding(chunk_size, prefill_rt, state)
            p_state.history = base_a
            p_state.next_history = base_b
            p_state.context[:] = state.context
            p_state.length = state.length
            p_state.kv_mapped_tokens = state.kv_mapped_tokens
            if count < chunk_size:
                padded = [*chunk, *[chunk[-1]] * (chunk_size - count)]
                p_input.copy_(torch.tensor(padded, dtype=torch.int32))
            else:
                p_input.copy_(torch.tensor(chunk, dtype=torch.int32))
            if int(getattr(prefill_rt, "_kept_rows", 0) or 0):
                prefill_rt.keep_tokens(p_state, count)
            prefill_rt.run_into(p_logits, p_next, p_input, p_state, capture_graph=False)
            if count < chunk_size:
                prefill_rt.rollback(p_state, count)
            # Prefill wrote updated PLE history into base_b and swapped p_state.history -> base_b.
            # Copy the small (~200 KB) history back to base_a so neither prefill nor decode
            # ever needs to re-bind or re-capture graphs across chunks.
            for dst, src in zip(base_a, base_b, strict=True):
                dst.copy_(src)
            p_state.history, p_state.next_history = base_a, base_b
            state.history, state.next_history = base_a, base_b
            state.context[:] = p_state.context
            state.length = p_state.length
            state.kv_mapped_tokens = p_state.kv_mapped_tokens
            pos += count

        for tok in token_list[pos:]:
            self._decode_input.fill_(tok)
            self._decode.run_into(
                logits, next_token, self._decode_input, state,
                capture_graph=capture_graph, token_value=tok,
            )

    def reset_state(self, state, *, preserve_graphs: bool = False) -> None:
        self._decode.reset_state(state, preserve_graphs=preserve_graphs)
        base_a, base_b = self._history_base_for(state)
        if state.history is not base_a:
            for h in base_a:
                h.zero_()
            state.history, state.next_history = base_a, base_b

    def close(self) -> None:
        torch = _torch()
        if self._device is not None and torch.device(self._device).type == "cuda":
            synchronize_device(torch, self._device)
        self._prefill_prepared.clear()
        self._decode_history_base.clear()
        for _, rt in self._programs:
            with contextlib.suppress(Exception):
                rt.close()
        if self._mapped_pool is not None:
            try:
                self._mapped_pool.close()
            finally:
                self._mapped_pool = None
        self._decode_input = None


__all__ = ["HostStagedCppBundleRuntime"]
