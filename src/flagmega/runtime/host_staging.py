# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful batch-one decode with artifact-backed host lookup tables."""

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
import mmap
import os
from typing import Any

from flagmega.runtime._device_backend import (
    device_graph_cls, device_graph_ctx, device_namespace, is_capturing, make_event, stream_handle,
)
from flagmega.artifacts.host_staging import (
    resolve_legacy_host_staging,
    verify_host_staging_abi,
    verify_host_staging_payload,
)
from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, IRSchemaError, RuntimeContractError
from flagmega.ir import logical_type
from flagmega.ir.ops.nn.attention._paged_attention_state import (
    create_paged_attention_state,
    paged_attention_state_config_from_type,
)
from flagmega.runtime.lifecycle import RuntimeState
from flagmega.runtime.module import (
    GeneratedTirCallGraphModule, GatedDeltaNetState, _allocate_tensor,
    _bind_ref_buffers, _is_host_staged_decode_entry, _paged_state_values, _runtime_tensor_shape, _torch, _torch_dtype,
)


from flagmega.runtime.prepared import PreparedKernel, _BASE_PREPARED_LAUNCH


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    sign_bit = 1 << 63
    mask = (1 << 64) - 1
    mixed = token * multipliers[0]
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= (eos if boundary else previous) * multipliers[position]
        # Truncating after XOR preserves the low 64 bits of each product.
        signed = ((mixed + sign_bit) & mask) - sign_bit
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend([signed % sizes[i] + offsets[i] for i in range(begin, end)])
    return rows


class ArtifactHostLookupTable:
    """Gather packed rows into a reusable CPU tensor."""

    def __init__(self, sources, descriptor, *, eos, heads_per_ngram):
        torch = _torch()
        self._descriptor = descriptor
        self._eos = eos
        self._heads_per_ngram = heads_per_ngram
        shards = descriptor["shards"]
        self._shard_ends = tuple(shard["row_end"] for shard in shards)
        self._row_bytes = descriptor["row_bytes"]
        self._shards = tuple(
            (sources[shard["source"]], shard["offset"] - start * self._row_bytes)
            for shard, start in zip(shards, (0, *self._shard_ends)[:-1], strict=True)
        )
        self._host = torch.empty(descriptor["host_shape"], dtype=getattr(torch, descriptor["host_dtype"]), device="cpu")
        self._host_bytes = memoryview(self._host.view(torch.uint8).numpy()).cast("B")
        self._files = {}
        for path in dict.fromkeys(path for path, _ in self._shards):
            try:
                self._map_source(path)
            except (OSError, ValueError):
                # Keep source I/O errors at the gather boundary and retry there.
                pass

    def _map_source(self, path):
        with open(path, "rb") as source:
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM") and len(mapping) >= 1 << 20:
            try:
                # A decode step touches hash-selected rows far apart in the file.
                mapping.madvise(mmap.MADV_RANDOM)
            except OSError:
                pass
        view = memoryview(mapping)
        self._files[path] = mapping, view
        return mapping, view

    def gather(self, token, context):
        self.gather_into(token, context, self._host_bytes)
        return self._host

    def gather_into(self, token, context, out_bytes):
        """Copy mapped rows into an existing writable byte buffer."""
        table = self._descriptor
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=table["multipliers"], sizes=table["sizes"],
            offsets=table["offsets"], heads_per_ngram=self._heads_per_ngram,
        )
        ends, shards, row_bytes = self._shard_ends, self._shards, self._row_bytes
        files = self._files
        for head, row in enumerate(rows):
            index = bisect_right(ends, row)
            path, base = shards[index]
            mapped = files.get(path)
            if mapped is None:
                try:
                    mapped = self._map_source(path)
                except (OSError, ValueError) as error:
                    raise RuntimeContractError(f"Cannot read host staging row from {path}: {error}.") from error
            _, source = mapped
            offset = base + row * row_bytes
            end = offset + row_bytes
            if end > len(source):
                raise RuntimeContractError(f"Short host staging row read from {path}.")
            start = head * row_bytes
            out_bytes[start:start + row_bytes] = source[offset:end]

    def close(self):
        self._host_bytes.release()
        for mapping, view in self._files.values():
            view.release()
            mapping.close()
        self._files.clear()


@dataclass
class HostStagedDecodeState:
    gdn: GatedDeltaNetState
    paged: object
    index: object
    history: tuple
    next_history: tuple
    context: list[int]
    length: int = 0
    rows: tuple = ()
    pinned_rows: tuple = ()
    pinned_bytes: tuple = ()
    graph_input_ids: object = None
    graph_next_token: object = None
    staging_complete: object = None
    binding_template: dict = field(default_factory=dict, repr=False)
    reference_values: tuple = field(default=(), repr=False)
    alternate_staging: tuple | None = field(default=None, repr=False)
    use_alternate_staging: bool = False


class GeneratedHostStagedDecodeModule(GeneratedTirCallGraphModule):
    result_kind = "host_staged_logits_token_state"

    def __init__(self, artifact, manifest, ir_module, kernel):
        if not _is_host_staged_decode_entry(ir_module):
            raise RuntimeContractError("Host-staged decode has an incompatible entry ABI.")
        super().__init__(artifact, manifest, ir_module, kernel)
        self._tables = ()
        self._cuda_graphs = OrderedDict()
        self._seen_cuda_graph_keys = OrderedDict()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        self._function = self.buffer_plan.function_map[ir_module.entry]
        self._parameter_types = tuple(ir_module.node_map[node].type for node, _ in self._function.parameters)
        self._output_types = tuple(ir_module.node_map[node].type for node, _ in self._function.outputs)
        try:
            self._paged_config = paged_attention_state_config_from_type(self._parameter_types[2])
            self._index_config = paged_attention_state_config_from_type(self._parameter_types[3])
        except IRSchemaError as error:
            raise RuntimeContractError(f"Host-staged decode has an invalid cache ABI: {error}") from error

    def load(self, device="cuda:0", *, shared_rdata=None):
        if self.runtime_state is not RuntimeState.CREATED:
            raise RuntimeContractError("Host-staged decode load requires a fresh runtime context.")
        descriptor = self.manifest.get("host_staging")
        if "host_staging" not in self.manifest:
            descriptor = resolve_legacy_host_staging(self.ir_module)
            sources = tuple(source["external_path"] for source in descriptor["sources"])
        else:
            if descriptor is None:
                raise ArtifactError("Host-staged decode requires a host staging descriptor.")
            verify_host_staging_payload(self.artifact, descriptor["sources"])
            sources = tuple(resolve_artifact_path(self.artifact, source["path"]) for source in descriptor["sources"])
        verify_host_staging_abi(self.ir_module, descriptor)
        tables = tuple(ArtifactHostLookupTable(
            sources, table, eos=descriptor["eos_token_id"], heads_per_ngram=descriptor["heads_per_ngram"],
        ) for table in descriptor["tables"])
        self._tables = tuple(zip(tables, descriptor["tables"], strict=True))
        try:
            super().load(device, shared_rdata=shared_rdata)
        except BaseException:
            self._release_resources()
            raise
        self._config = descriptor
        torch = _torch()
        self._staging_device = device_namespace(torch, self._device) is not None
        self._io_device = torch.device(self._device)
        self._io_contracts = tuple(
            (name, torch.Tensor, _runtime_tensor_shape(value, name), _torch_dtype(torch, value.dtype))
            for name, value in (
                ("input_ids", logical_type(self._parameter_types[0])),
                ("logits", logical_type(self._output_types[0])),
                ("next_token", logical_type(self._output_types[1])),
            )
        )
        self._capacity = min(self._paged_config.max_sequence_length, self._index_config.max_sequence_length)
        return self

    def create_state(self):
        self._require_loaded()
        torch = _torch()
        gdn = GatedDeltaNetState(**{
            name: _allocate_tensor(torch, value, self._device, zero=True)
            for name, value in self._parameter_types[1].fields
        })
        histories = tuple(logical_type(value) for value in self._parameter_types[5::2])
        pinned_rows = tuple(torch.empty(
            tuple(table["host_shape"]), dtype=getattr(torch, table["host_dtype"]),
            device="cpu", pin_memory=self._staging_device,
        ) for _, table in self._tables)
        rows = tuple(torch.empty_like(row, device=self._device) for row in pinned_rows) if self._staging_device else pinned_rows

        def writable_bytes(cpu_rows):
            return tuple(memoryview(row.view(torch.uint8).numpy()).cast("B") for row in cpu_rows)

        alternate_staging = None
        if self._staging_device:
            alternate_rows = tuple(torch.empty_like(row, pin_memory=True) for row in pinned_rows)
            alternate_staging = alternate_rows, writable_bytes(alternate_rows), make_event(torch, self._device)
        state = HostStagedDecodeState(
            gdn, create_paged_attention_state(self._paged_config, device=self._device),
            create_paged_attention_state(self._index_config, device=self._device),
            tuple(_allocate_tensor(torch, value, self._device, zero=True) for value in histories),
            tuple(_allocate_tensor(torch, value, self._device) for value in histories),
            [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1),
            rows=rows, pinned_rows=pinned_rows,
            pinned_bytes=writable_bytes(pinned_rows),
            graph_input_ids=_allocate_tensor(torch, logical_type(self._parameter_types[0]), self._device),
            graph_next_token=_allocate_tensor(torch, logical_type(self._output_types[1]), self._device),
            staging_complete=make_event(torch, self._device) if self._staging_device else None,
            alternate_staging=alternate_staging,
        )
        return state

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
            "convolution_state": state.gdn.convolution.detach().cpu(),
            "recurrent_state": state.gdn.recurrent.detach().cpu(),
            "kv_caches": state.paged.kv_caches.detach().cpu(),
            "index_caches": state.index.kv_caches.detach().cpu(),
            "ple_history": tuple(value.detach().cpu() for value in state.history),
            "seq_lens": state.paged.seq_lens.detach().cpu(),
        }

    def create_outputs(self):
        self._require_loaded()
        torch = _torch()
        return tuple(_allocate_tensor(torch, logical_type(value), self._device)
                     for value in self._output_types[:2])

    def _validate_step(self, input_ids, state, logits, next_token):
        if self._io_guard is None or not self._io_guard(input_ids, logits, next_token):
            for (name, tensor, shape, dtype), value in zip(self._io_contracts, (input_ids, logits, next_token)):
                if (not isinstance(value, tensor) or value.shape != shape or value.dtype != dtype
                        or value.device != self._io_device or not value.is_contiguous()):
                    raise RuntimeContractError(
                        f"{name} must be contiguous with shape {shape} and dtype {dtype} on {self._device}."
                    )
        if state.length >= self._capacity:
            raise RuntimeContractError("Host-staged decode exceeds artifact cache capacity.")
        token = int(input_ids.item())
        if (len(state.context) != self._config["ngram_size"] - 1
                or any(type(value) is not int or not 0 <= value < self._config["vocab_size"]
                       for value in (*state.context, token))):
            raise RuntimeContractError("Host-staged decode requires a valid token and complete n-gram context.")
        return token

    def _prepare_io_guard(self, input_ids, logits, next_token):
        # The optional Torch guard checks all tensor metadata in one native call.
        # The Python ABI check remains authoritative for unsupported tensor kinds.
        try:
            guard = _torch()._C._dynamo.guards.TensorGuards(
                input_ids, logits, next_token, dynamic_dims_sizes=None, dynamic_dims_strides=None,
            )
        except (AttributeError, TypeError, RuntimeError, SystemError):
            self._io_guard = None
        else:
            self._io_guard = guard.check

    def _reference_tensors(self, state):
        paged, index = state.paged, state.index
        return (
            state.gdn.convolution, state.gdn.recurrent,
            paged.kv_caches, paged.query_start_loc, paged.seq_lens, paged.slot_mapping, paged.block_table,
            index.kv_caches, index.query_start_loc, index.seq_lens, index.slot_mapping, index.block_table,
            *state.rows,
        )

    def _binding_values(self, input_ids, state, logits, next_token):
        params, outputs = self._function.parameters, self._function.outputs
        reference_values = self._reference_tensors(state)
        if len(reference_values) != len(state.reference_values) or any(
                a is not b for a, b in zip(reference_values, state.reference_values)):
            references = (
                {"convolution": state.gdn.convolution, "recurrent": state.gdn.recurrent},
                _paged_state_values(state.paged), _paged_state_values(state.index),
            )
            template = {}
            for i, values in enumerate(references):
                template.update(_bind_ref_buffers(self._parameter_types[i + 1], params[i + 1][1], values))
                template.update(_bind_ref_buffers(self._output_types[i + 2], outputs[i + 2][1], values))
            for row, (_, descriptor) in zip(state.rows, self._tables, strict=True):
                template[params[descriptor["rows_parameter_index"]][1][0]] = row
            state.binding_template = template
            state.reference_values = reference_values
        bindings = dict(state.binding_template)
        bindings.update({params[0][1][0]: input_ids, outputs[0][1][0]: logits, outputs[1][1][0]: next_token})
        for i, (_, descriptor) in enumerate(self._tables):
            bindings[params[descriptor["history_parameter_index"]][1][0]] = state.history[i]
            bindings[outputs[descriptor["next_history_output_index"]][1][0]] = state.next_history[i]
        return bindings

    def _stage_rows(self, token, state):
        alternate = getattr(state, "alternate_staging", None)
        if alternate is not None and state.use_alternate_staging:
            pinned_rows, pinned_bytes, complete = alternate
        else:
            pinned_rows, pinned_bytes, complete = state.pinned_rows, state.pinned_bytes, state.staging_complete
        if complete is not None:
            # Wait for the DMA using this slot. The previous step has its own slot.
            complete.synchronize()
        for i, (table, _) in enumerate(self._tables):
            table.gather_into(token, state.context, pinned_bytes[i])
        if alternate is not None:
            state.use_alternate_staging = not state.use_alternate_staging
        return pinned_rows, complete

    def _copy_rows(self, state, staging):
        if self._staging_device:
            pinned_rows, complete = staging
            try:
                for row, pinned in zip(state.rows, pinned_rows, strict=True):
                    row.copy_(pinned, non_blocking=True)
            finally:
                complete.record()

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        self._clear_cuda_graphs()
        self._graph_compatible = False
        if logits is None or next_token is None:
            allocated = self.create_outputs()
            logits, next_token = (logits if logits is not None else allocated[0],
                                  next_token if next_token is not None else allocated[1])
        token = self._validate_step(input_ids, state, logits, next_token)
        self._copy_rows(state, self._stage_rows(token, state))
        self._prepare_bound(self._binding_values(input_ids, state, logits, next_token))
        self._prepare_io_guard(input_ids, logits, next_token)
        self._graph_compatible = (
            self._staging_device
            and all(not kernel.contract.requires_grid_wide_sync
                    and not getattr(kernel.compiled_kernel.metadata, "launch_cooperative_grid", False)
                    and kernel._global_scratch is None for kernel in self._prepared)
        )
        return self

    def _can_use_cuda_graph(self):
        return (
            self._graph_compatible and os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") != "1"
            and os.environ.get("FLAGMEGA_DISABLE_DEVICE_GRAPH") != "1"
            and PreparedKernel.launch is _BASE_PREPARED_LAUNCH
            and self._program_dag is None and not self._needs_device_dptr
            and getattr(self, "_expert_bank", None) is None
            and device_graph_cls(_torch(), self._device) is not None
            and device_graph_ctx(_torch(), self._device) is not None
            and not is_capturing(_torch(), self._device)
        )

    def _clear_cuda_graphs(self):
        if self._cuda_graphs:
            self._graph_stream.synchronize()
            self._cuda_graphs.clear()
        self._seen_cuda_graph_keys.clear()

    def _replay_step(self, input_ids, state, logits, next_token, staging) -> bool:
        key = (logits.data_ptr(), tuple(history.data_ptr() for history in state.history))
        cached = self._cuda_graphs.get(key)
        owners = (*self._reference_tensors(state), *state.next_history,
                  state.graph_input_ids, state.graph_next_token)
        pointers = tuple(tensor.data_ptr() for tensor in owners)
        if cached is not None:
            _, _, previous_state, previous_pointers = cached
            if previous_state is not state or previous_pointers != pointers:
                self._graph_stream.synchronize()
                del self._cuda_graphs[key]
                cached = None
        seen_key = (key, pointers)
        if cached is None and seen_key not in self._seen_cuda_graph_keys:
            self._seen_cuda_graph_keys[seen_key] = None
            if len(self._seen_cuda_graph_keys) > 8:
                self._seen_cuda_graph_keys.popitem(last=False)
            return False
        torch = _torch()
        namespace = device_namespace(torch, self._device)
        if self._graph_stream is None:
            self._graph_stream = namespace.Stream(device=self._device)
        stream = self._graph_stream
        caller = namespace.current_stream(device=self._device)
        stream.wait_stream(caller)
        with namespace.stream(stream):
            self._copy_rows(state, staging)
            state.graph_input_ids.copy_(input_ids, non_blocking=True)
        if cached is None:
            values = self._binding_values(state.graph_input_ids, state, logits, state.graph_next_token)
            graph_type = device_graph_cls(torch, self._device)
            capture = device_graph_ctx(torch, self._device)
            try:
                # Keep the stream selected even if the capture context raises
                # during entry or cleanup.
                with namespace.stream(stream):
                    graph = graph_type()
                    with capture(graph, stream=stream):
                        self._launch_bound_eager(values, stream=stream_handle(stream))
            except RuntimeError as error:
                if str(self._device).partition(":")[0] != "npu" or "capture" not in str(error).lower():
                    raise
                # A failed capture has not replayed the step. Fall back only
                # after confirming that the capture stream can be used again.
                with namespace.stream(stream):
                    if namespace.is_current_stream_capturing():
                        raise
                    stream.synchronize()
                self._graph_compatible = False
                self._clear_cuda_graphs()
                return False
            self._cuda_graphs[key] = (graph, values, state, pointers)
            del self._seen_cuda_graph_keys[seen_key]
        else:
            graph = cached[0]
        self._cuda_graphs.move_to_end(key)
        if len(self._cuda_graphs) > 8:
            stream.synchronize()
            self._cuda_graphs.popitem(last=False)
        with namespace.stream(stream):
            graph.replay()
            if next_token.data_ptr() != state.graph_next_token.data_ptr():
                next_token.copy_(state.graph_next_token, non_blocking=True)
        caller.wait_stream(stream)
        return True

    def run_into(self, logits, next_token, input_ids, state, *, stream=None):
        self._run_into(logits, next_token, input_ids, state, stream=stream, capture_graph=True)

    def _run_into(self, logits, next_token, input_ids, state, *, stream, capture_graph):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        self._require_prepared()
        token = self._validate_step(input_ids, state, logits, next_token)
        staging = self._stage_rows(token, state)
        if not (capture_graph and self._can_use_cuda_graph()
                and self._replay_step(input_ids, state, logits, next_token, staging)):
            self._copy_rows(state, staging)
            self._launch_bound_eager(self._binding_values(input_ids, state, logits, next_token))
        state.history, state.next_history = state.next_history, state.history
        state.context[:] = (*state.context[1:], token)
        state.length += 1

    def run(self, input_ids, state):
        logits, token = self.create_outputs()
        self._run_into(logits, token, input_ids, state, stream=None, capture_graph=False)
        return logits, token, state

    def _release_resources(self):
        self._clear_cuda_graphs()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        for table, _ in self._tables:
            table.close()
        self._tables = ()
        super()._release_resources()
