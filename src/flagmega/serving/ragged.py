# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Binding for compact serving batches with stable device addresses."""

from collections import Counter
from dataclasses import replace

from flagmega.ir import DType, RefType, TensorType, logical_type
from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type, is_ragged_gdn_type
from flagmega.ir.schemas.states.kda import kda_state_config_from_type
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.runtime import (
    BaseCallGraphRuntime,
    MultiBucketCallGraphRuntime,
    create_gdn_state,
    create_kda_state,
    create_paged_attention_state,
)


def _entry_signature(runtime):
    module = runtime.ir_module
    entry = module.function_map[module.entry]
    return {module.node_map[value].attrs.get("name", value): logical_type(module.node_map[value].type)
            for value in entry.parameters}


def is_ragged_runtime(runtime):
    if hasattr(runtime, "result_kind"):
        return False
    if isinstance(runtime, MultiBucketCallGraphRuntime):
        return True
    return (isinstance(runtime, BaseCallGraphRuntime)
            and any(is_ragged_paged_type(kind) for kind in _entry_signature(runtime).values()))


class RaggedExecutor:
    def __init__(self, runtime, *, cuda_graph=True):
        import torch

        if not is_ragged_runtime(runtime) or runtime.device is None:
            raise ValueError("Serving requires a loaded Ragged call graph")
        self.runtime = runtime
        self.device = torch.device(runtime.device)
        self.cuda_graph = cuda_graph
        self.buckets_used = Counter()
        multi = isinstance(runtime, MultiBucketCallGraphRuntime)
        self.binding = runtime.bucket_runtime(runtime.manifest["anchor_bucket_id"]) if multi else runtime
        signature = _entry_signature(self.binding)
        tensor_names = {"input_ids", "positions", "logits_indices"}
        if set(signature) - tensor_names != {name for name, kind in signature.items() if isinstance(kind, RefType)}:
            raise ValueError("Serving requires token IDs, positions, selected logits and Ragged state")
        if not tensor_names <= signature.keys():
            raise ValueError("Serving requires explicit positions and logits_indices")
        self._paged_name, paged = self._create_states(signature)
        self.state_config = paged.config
        self.paged = paged
        self.max_state_slots = min((state.config.max_state_slots for state in self.recurrent.values()), default=None)
        self.vocab_size = runtime.ir_module.metadata.get("vocab_size")
        self._output_types = self._read_outputs()
        self.max_batched_tokens, self.max_num_seqs, self.max_logits_rows = self._batch_limits(multi, signature)
        self._buffers = self._create_buffers(torch, signature)
        self._last_stream = None
        self._staging_event = None
        if self.device.type == "cuda":
            self._staging = {name: torch.empty_like(buffer, device="cpu", pin_memory=True)
                             for name, buffer in self._buffers.items()}
            self._staging_event = torch.cuda.Event()

    def _create_states(self, signature):
        self.recurrent = {}
        paged = {}
        for name, kind in signature.items():
            if not isinstance(kind, RefType):
                continue
            if is_ragged_paged_type(kind):
                paged[name] = create_paged_attention_state(paged_attention_state_config_from_type(kind),
                                                          device=self.device)
            elif is_ragged_gdn_type(kind):
                self.recurrent[name] = create_gdn_state(gdn_state_config_from_type(kind), device=self.device)
            elif kind.name == "kda_state" and "state_slots" in dict(kind.fields):
                self.recurrent[name] = create_kda_state(kda_state_config_from_type(kind), device=self.device)
            else:
                raise ValueError(f"Unsupported Ragged serving state {kind.name!r}")
        if len(paged) != 1:
            raise ValueError("Serving requires one Ragged paged-attention state")
        return next(iter(paged.items()))

    def _read_outputs(self):
        module = self.binding.ir_module
        outputs = tuple(logical_type(module.node_map[edge["value"]].type)
                        for edge in self.binding.external_arguments if edge["role"] == "result")
        heads = [kind for kind in outputs if isinstance(kind, TensorType) and kind.rank == 2
                 and kind.shape[1].value == self.vocab_size and kind.dtype == DType.FLOAT32]
        if len(heads) != 1 or len(outputs) not in (1, 2) or (
            len(outputs) == 2 and not any(isinstance(kind, TensorType) and kind.rank == 1
                                          and kind.dtype == DType.INT32 for kind in outputs)
        ):
            raise ValueError("Artifact must return full vocabulary logits and optional greedy token IDs")
        return outputs

    def _batch_limits(self, multi, signature):
        config = self.state_config
        if not multi:
            if config.tokens.minimum != 1 or config.num_seqs.minimum != 1:
                raise ValueError("Serving requires a singleton token and sequence shape")
            return config.tokens.maximum, config.num_seqs.maximum, signature["logits_indices"].shape[0].maximum

        ranges = [bucket["ranges"] for bucket in self.runtime.manifest["buckets"]]
        ranges.sort(key=lambda axes: axes["tokens"])
        max_tokens = max(axes["tokens"][1] for axes in ranges)
        limits = []
        for axis in ("num_seqs", "logits_rows"):
            intervals = [(axes["tokens"], axes.get(axis, (1, 1))) for axes in ranges]
            # A single scheduler bound must fit every interval. T itself
            # already bounds S and L, including the [1, 1] decode bucket.
            cap = min((high for (_, token_high), (_, high) in intervals if token_high > high), default=max_tokens)
            last = 0
            for (low, high), (axis_low, _) in intervals:
                if axis_low != 1 or low > last + 1:
                    raise ValueError("Serving requires bucket coverage from one token with singleton state and logits")
                last = max(last, high)
            limits.append(cap)
        return max_tokens, *limits

    def _create_buffers(self, torch, signature):
        t, s, rows = self.max_batched_tokens, self.max_num_seqs, self.max_logits_rows
        specs = {
            "input_ids": ((t,), getattr(torch, signature["input_ids"].dtype.value)),
            "positions": ((t,), torch.int32),
            "logits_indices": ((rows,), torch.int32),
            "query_start_loc": ((s + 1,), torch.int32),
            "seq_lens": ((s,), torch.int32),
            "slot_mapping": ((t,), torch.int64),
            "block_table": ((s, self.state_config.max_blocks_per_seq), torch.int32),
        }
        if self.recurrent:
            specs["state_slots"] = ((s,), torch.int32)
        self.outputs = tuple(torch.empty((rows, *[axis.fixed_value for axis in kind.shape[1:]]),
                                         dtype=getattr(torch, kind.dtype.value), device=self.device)
                             for kind in self._output_types)
        return {name: torch.empty(shape, dtype=dtype, device=self.device)
                for name, (shape, dtype) in specs.items()}

    def run_batch(self, plan):
        return self._run({name: getattr(plan, name) for name in self._buffers}, plan.new_state_slots)

    def run_single(self, tokens, start):
        end = start + len(tokens)
        config = self.state_config
        active_pages = (end + config.block_size - 1) // config.block_size
        fields = {
            "input_ids": tokens, "positions": range(start, end), "logits_indices": (len(tokens) - 1,),
            "query_start_loc": (0, len(tokens)), "seq_lens": (end,), "slot_mapping": range(start, end),
            "block_table": (tuple(range(active_pages)) + (-1,) * (config.max_blocks_per_seq - active_pages),),
        }
        if self.recurrent:
            fields["state_slots"] = (0,)
        return self._run(fields, (0,) if self.recurrent and start == 0 else ())

    def _stage(self, fields):
        import torch

        views = {name: buffer[:len(fields[name])] for name, buffer in self._buffers.items()}
        if self._staging_event is None:
            for name, view in views.items():
                view.copy_(torch.tensor(fields[name], dtype=view.dtype, device="cpu"))
            return views

        stream = torch.cuda.current_stream(self.device)
        if self._last_stream is not None and stream != self._last_stream:
            stream.wait_stream(self._last_stream)
        self._last_stream = stream
        self._staging_event.synchronize()
        staged = {name: self._staging[name][:len(view)] for name, view in views.items()}
        for name, host_view in staged.items():
            host_view.copy_(torch.tensor(fields[name], dtype=host_view.dtype, device="cpu"))
        try:
            for name, view in views.items():
                view.copy_(staged[name], non_blocking=True)
        finally:
            self._staging_event.record(stream)
        return views

    def _run(self, fields, new_slots):
        views = self._stage(fields)
        for state in self.recurrent.values():
            for slot in new_slots:
                state.convolution[:, slot].zero_()
                state.recurrent[:, slot].zero_()

        # The allocator owns metadata validity. Child RefTypes describe one
        # interval, so bind their fields without imposing the anchor's bounds.
        inputs = {name: views[name] for name in ("input_ids", "positions", "logits_indices")}
        inputs[self._paged_name] = replace(self.paged, **{name: views[name]
                                          for name in ("query_start_loc", "seq_lens", "slot_mapping", "block_table")})
        inputs.update({name: replace(state, state_slots=views["state_slots"], query_start_loc=views["query_start_loc"])
                       for name, state in self.recurrent.items()})
        flat_inputs = self.binding.bind_inputs(inputs)
        outputs = tuple(buffer[:len(fields["logits_indices"])] for buffer in self.outputs)
        arguments = (*flat_inputs, *outputs)
        if isinstance(self.runtime, MultiBucketCallGraphRuntime):
            self.runtime.run_into(*arguments, cuda_graph=self.cuda_graph)
            self.buckets_used[self.runtime.last_bucket_id] += 1
        else:
            if not self.runtime.prepared:
                self.runtime.prepare(*arguments)
            self.runtime.run_into(*arguments)
            binding = self.runtime.ir_module.metadata.get("shape_bucket_binding", {})
            self.buckets_used[binding.get("bucket_id", "dynamic")] += 1
        logits = next(value for value in outputs if value.ndim == 2)
        token = next((value for value in outputs if value.ndim == 1), None)
        return logits, token

    def synchronize(self):
        if self._last_stream is not None:
            self._last_stream.synchronize()
