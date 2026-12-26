# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable launch buffers and events for one verification width."""

import os

from flagmega.ir.schemas.states.speculative_verify import LEGACY_VERIFY_TOKENS
from flagmega.runtime.entries.tensor_abi import _torch
from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit


class VerifyTransaction:
    """Hold stable graph addresses and order the verify and commit streams."""

    def __init__(
        self, outputs, logits, packed_q8_bytes, *, external_head, tokens=LEGACY_VERIFY_TOKENS, graph_pool=None,
    ):
        torch = _torch()
        self.outputs = outputs
        self.logits = None if external_head else torch.empty_like(logits)
        self.last_token = None if external_head else torch.empty((1,), dtype=torch.int32, device=logits.device)
        self.packed_q8_staging = torch.empty(packed_q8_bytes, dtype=torch.uint8, device=logits.device)
        self.seeds = torch.full((tokens, 1), -1, dtype=torch.int32, device=logits.device)
        self._graphs = {}
        self._graph_pool = graph_pool
        self.next_tokens_8 = torch.empty(tokens, dtype=torch.int32, device=logits.device)
        self.input_ids = torch.empty(tokens, dtype=torch.int64, device="cpu")
        self.input_ids_array = self.input_ids.numpy()
        self.single_token = self.next_tokens_8[:1]
        self._seed_buffers = {1: self.seeds}
        self.taps_ready = torch.cuda.Event()
        self.committed = torch.cuda.Event()
        self.commit_stream = torch.cuda.Stream(device=logits.device)
        self.prefill_staging = None
        self.packed_verify_rows = None
        self.unpacked_verify_rows = None
        self.prebound_graph = None
        self._staging_slot = 0
        self.pending = None
        self.pending_gdn_keep = 0
        self.commit_in_flight = False

    def next_staging_slot(self):
        slot = self._staging_slot
        self._staging_slot ^= 1
        return slot

    def cached_graph(self, phase, bindings, stream, *, mode=None):
        if os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1":
            return None
        cached = self._graphs.get(phase)
        if cached is None or cached[0][0] != stream or cached[0][1] != mode:
            return None
        if bindings is cached[1] or (
            len(bindings) == len(cached[1])
            and all(saved is offered for saved, offered in zip(cached[1], bindings, strict=True))
        ):
            return cached[2]
        return None

    def replay(self, phase, bindings, launch, *, mode=None, stable_bindings=False):
        if self.seeds.device.type != "cuda" or os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1":
            launch()
            return
        torch = _torch()
        handle = torch._C._cuda_getCurrentRawStream(self.seeds.get_device())
        cached = self._graphs.get(phase)
        if (stable_bindings and cached is not None and cached[0][0] == handle and cached[0][1] == mode
                and cached[2] is not None and len(cached[1]) == len(bindings)
                and all(saved is offered for saved, offered in zip(cached[1], bindings, strict=True))):
            cached[2].launch(handle)
            return
        key = (handle, mode, tuple(
            (value.data_ptr(), value.shape, value.dtype, value.stride()) for value in bindings
        ))
        if cached is None or cached[0] != key:
            launch()
            self._graphs[phase] = key, bindings, None
            return
        _, bindings, graph = cached
        if graph is None:
            stream = torch.cuda.current_stream(self.seeds.device)
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            capture_options = {} if self._graph_pool is None else {"pool": self._graph_pool}
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local", **capture_options):
                launch()
            graph = cuda_async_submit().instantiate(graph)
            self._graphs[phase] = key, bindings, graph
        graph.launch(handle)

    def seed_buffer(self, width):
        buffer = self._seed_buffers.get(width)
        if buffer is None:
            buffer = self.seeds.new_empty((self.seeds.shape[0], width))
            self._seed_buffers[width] = buffer
        return buffer

    def wait_for_commit(self, stream):
        if self.commit_in_flight:
            stream.wait_event(self.committed)
            self.commit_in_flight = False
