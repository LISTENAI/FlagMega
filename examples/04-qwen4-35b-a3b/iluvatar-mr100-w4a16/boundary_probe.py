# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Probe the 2048-token seam of the verified real14 MR100 artifact.

Run with one CoreX device visible:
    python boundary_probe.py --artifact real14 --ids-file 4096-1.ids

All routes consume the recorded prompt IDs. JSON progress and per-layer counts
are written to stdout. Exit 1 means a numerical comparison or a probe check failed.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from diagnose import ATOL, RTOL, artifact_contract, check_metadata, difference, emit, layer_contract, layers_for, require

PREFIX = 2048
END = 2056
IDS_SHA256 = "7de2ad660d4e5acda911e97875a9311d8feec603f55b197407f564ce9897145a"
CACHE_FIELDS = ("kv_caches", "seq_lens", "query_start_loc", "slot_mapping", "block_table")
GIB = 1024 ** 3
CHECK_BYTES = 32 * 1024 ** 2


def read_ids(path):
    raw = path.read_bytes()
    require("recorded 4096-1.ids SHA256", hashlib.sha256(raw).hexdigest(), IDS_SHA256)
    ids = tuple(map(int, raw.split()))
    require("recorded prompt length", len(ids), 4096)
    return ids[:END]


def byte_view(torch, tensor):
    return tensor.reshape(-1).view(torch.uint8)


def same_bytes(torch, actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return False
    return all(torch.equal(a, b) for a, b in zip(byte_view(torch, actual).split(CHECK_BYTES),
                                                 byte_view(torch, reference).split(CHECK_BYTES), strict=True))


def persistent_tensors(backend):
    state = backend.state
    tensors = {"gdn.convolution": state.gdn.convolution, "gdn.recurrent": state.gdn.recurrent,
               "logits": backend.logits, "token": backend.token}
    for name in ("paged", "index"):
        cache = getattr(state, name)
        for field in CACHE_FIELDS:
            tensors[f"{name}.{field}"] = getattr(cache, field)
    for name in ("history", "next_history"):
        tensors.update({f"{name}.{i}": value for i, value in enumerate(getattr(state, name))})
    return tensors


def restore_tensors(backend):
    state = backend.state
    tensors = persistent_tensors(backend)
    for owner, fields in (
        (backend, ("input_ids", "_alt_token")),
        (state, ("row_slab", "pinned_row_slab", "graph_input_ids", "graph_next_token")),
        (backend.model, ("_workspace", "_prefill_workspace")),
    ):
        for field in fields:
            value = getattr(owner, field)
            if value is not None:
                tensors[field] = value
    if state.row_slab is None:
        tensors.update({f"rows.{i}": value for i, value in enumerate(state.rows)})
    if state.pinned_row_slab is None:
        tensors.update({f"pinned_rows.{i}": value for i, value in enumerate(state.pinned_rows)})
    if state.pinned_next_token is not None:
        tensors["pinned_next_token"] = state.pinned_next_token
    for i, (host, device, _) in enumerate(state.prefill_staging):
        tensors[f"prefill_staging.{i}.host"] = host
        if device is not host:
            tensors[f"prefill_staging.{i}.device"] = device
    # A prepared cooperative kernel can keep barrier phase in private scratch.
    for bucket in backend.model.bucket_ids:
        runtime = backend.model.bucket_runtime(bucket)
        for i, kernel in enumerate(runtime._prepared):
            scratch = kernel._global_scratch
            if scratch is not None:
                tensors[f"{bucket}.kernel_scratch.{i}"] = scratch.buffer
    return tensors


def host_state(backend):
    state = backend.state
    return {
        "length": backend.length, "state_length": state.length, "history": tuple(backend._history),
        "context": tuple(state.context), "has_logits": backend._has_logits,
        "token_value_on_device": backend._token_value_on_device, "last_bucket": backend.model.last_bucket_id,
        "staged_token": state.staged_token, "staged_token_value": state.staged_token_value,
        "alternate": state.use_alternate_staging,
    }


def binding_identity(backend):
    state = backend.state
    return (id(state), id(state.context), id(backend._history), id(state.history), id(state.next_history),
            id(state.prefill_staging), id(state.staging_complete),
            tuple(id(event) for _, _, event in state.prefill_staging),
            tuple(map(id, state.rows)), tuple(map(id, state.pinned_rows)))


class RestoreMismatch(RuntimeError):
    """A checkpoint could not be reinstated in the original buffers."""


class Checkpoint:
    """Keep graph-captured state at its original addresses after quiescing all streams.

    Completed events, compiled graphs and memoized reads of immutable weights
    remain runtime resources. The checkpoint includes both staging slots and
    both PLE buffers, even when their current contents are inactive.
    """

    def __init__(self, torch, backend):
        self.torch = torch
        self.backend = backend
        self.saved = None
        self.replay_reference = None
        torch.cuda.synchronize(backend.device)
        self.host = host_state(backend)
        self.identity = binding_identity(backend)
        self.canonical_history = (backend.state.next_history if backend.state.length % 2
                                  else backend.state.history)
        self.bindings = backend.state.binding_template, backend.state.reference_values
        self.last_stream = backend.model._last_stream
        self.original = restore_tensors(backend)
        self.pointers = {key: (id(tensor), tensor.data_ptr()) for key, tensor in self.original.items()}
        size = sum(t.numel() * t.element_size() for t in self.original.values() if t.is_cuda)
        free, _ = torch.cuda.mem_get_info(backend.device)
        allocator_slack = torch.cuda.memory_reserved(backend.device) - torch.cuda.memory_allocated(backend.device)
        budget = max(0, min(free + allocator_slack, 9 * GIB) - 2 * GIB)
        emit("checkpoint_start", length=backend.length, device_bytes=size,
             free_bytes=free, allocator_slack_bytes=allocator_slack, snapshot_budget_bytes=budget)
        if size <= budget:
            try:
                self.saved = {key: value.clone() for key, value in self.original.items()}
                torch.cuda.synchronize(backend.device)
            except torch.cuda.OutOfMemoryError:
                self.saved = None
        if self.saved is None:
            self.use_replay("device checkpoint exceeds available snapshot memory")
        emit("checkpoint_done", length=backend.length, mode="restore" if self.saved else "prefix_replay")

    def use_replay(self, reason):
        keys = persistent_tensors(self.backend)
        # A restoration failure can leave live state partially restored. Use the
        # original checkpoint's bytes as the replay reference in that case.
        source = self.saved if self.saved is not None else self.original
        self.replay_reference = {key: source[key].to(device="cpu", copy=True) for key in keys}
        self.saved = None
        emit("prefix_replay_enabled", length=self.host["length"], reason=reason)

    def restore(self):
        backend = self.backend
        state = backend.state
        # Reset canonicalizes the history tuple order and retains the warmed
        # graphs. Both checkpoint lengths use prefill from the empty state.
        self.torch.cuda.synchronize(backend.device)
        backend.reset()
        if self.host["state_length"] % 2:
            state.history, state.next_history = state.next_history, state.history
        current = restore_tensors(backend)
        pointers = {key: (id(tensor), tensor.data_ptr()) for key, tensor in current.items()}
        if pointers != self.pointers or binding_identity(backend) != self.identity:
            raise RestoreMismatch("state layout or graph-bound addresses changed")
        for key, tensor in current.items():
            tensor.copy_(self.saved[key])
        backend.length = self.host["length"]
        state.length = self.host["state_length"]
        backend._history[:] = self.host["history"]
        state.context[:] = self.host["context"]
        backend._has_logits = self.host["has_logits"]
        backend._token_value_on_device = self.host["token_value_on_device"]
        backend.model.last_bucket_id = self.host["last_bucket"]
        backend.model._last_stream = self.last_stream
        state.staged_token = self.host["staged_token"]
        state.staged_token_value = self.host["staged_token_value"]
        state.use_alternate_staging = self.host["alternate"]
        state.binding_template, state.reference_values = self.bindings
        self.torch.cuda.synchronize(backend.device)
        if host_state(backend) != self.host:
            raise RestoreMismatch("host conversation state changed")
        for key, tensor in current.items():
            if not same_bytes(self.torch, tensor, self.saved[key]):
                raise RestoreMismatch(f"restored bytes differ in {key}")
        emit("restore_validated", length=backend.length, parity=state.length % 2, tensors=len(current))

    def restart(self, replay):
        if self.saved is not None:
            try:
                self.restore()
                return
            except RestoreMismatch as error:
                self.use_replay(str(error))
        # If a failed restore had already reset or reoriented the state, restore
        # the orientation that reset expects for the current length.
        state = self.backend.state
        canonical_is_active = state.history is self.canonical_history
        if canonical_is_active != (state.length % 2 == 0):
            state.history, state.next_history = state.next_history, state.history
        self.backend.reset()
        require("canonical history after reset", state.history is self.canonical_history, True)
        replay()
        backend = self.backend
        require("prefix replay host state", host_state(backend), self.host)
        for key, tensor in persistent_tensors(backend).items():
            require(f"prefix replay exact {key}", same_bytes(self.torch, tensor.cpu(), self.replay_reference[key]), True)
        emit("prefix_replay_validated", length=backend.length, parity=state.length % 2,
             tensors=len(self.replay_reference))


def snapshot(backend, layers):
    """Copy only live cache rows and active histories for numerical comparisons."""
    state = backend.state
    gdn, attention, ple = layers
    tensors = {}
    for kind in ("convolution", "recurrent"):
        for layer, value in zip(gdn, getattr(state.gdn, kind).cpu(), strict=True):
            tensors[layer, f"gdn.{kind}"] = value
    for layer, value in zip(ple, state.history, strict=True):
        tensors[layer, "ple.history"] = value.cpu()
    for name in ("paged", "index"):
        cache = getattr(state, name)
        pages, tail = divmod(state.length, cache.config.block_size)
        prefix = cache.kv_caches[:pages].cpu()
        suffix = cache.kv_caches[pages, :, :, :tail].cpu()
        for index, layer in enumerate(attention):
            for plane, kind in enumerate(("key", "value")):
                tensors[layer, f"{name}.{kind}.prefix"] = prefix[:, index, plane]
                tensors[layer, f"{name}.{kind}.suffix"] = suffix[index, plane]
    return tensors, backend.logits.cpu(), int(backend.token.item())


def counts(torch, actual, reference):
    require("compared tensor shape", actual.shape, reference.shape)
    require("compared tensor dtype", actual.dtype, reference.dtype)
    elements = actual.numel()
    delta = difference(torch, actual, reference) if elements else None
    bitwise_matches = int(
        (byte_view(torch, actual.contiguous()) == byte_view(torch, reference.contiguous()))
        .reshape(elements, actual.element_size()).all(dim=1).count_nonzero()
    )
    outside = delta["mismatched"] if delta else 0
    return dict(elements=elements, exact_matches=bitwise_matches, exact_differences=elements - bitwise_matches,
                within_tolerance=elements - outside, outside_tolerance=outside, tolerance_difference=delta)


def compare(torch, label, actual, reference):
    a, a_logits, a_token = actual
    b, b_logits, b_token = reference
    require("compared layer tensors", set(a), set(b))
    order = {"ple.history": 0, "gdn.convolution": 1, "gdn.recurrent": 2}
    rows = [dict(layer=layer, tensor=name, **counts(torch, a[layer, name], b[layer, name]))
            for layer, name in sorted(a, key=lambda key: (key[0], order.get(key[1], 3), key[1]))]
    first_exact = next((row for row in rows if row["exact_differences"]), None)
    first_outside = next((row for row in rows if row["outside_tolerance"]), None)
    logits = counts(torch, a_logits, b_logits)
    passed = first_outside is None and not logits["outside_tolerance"] and a_token == b_token
    emit("comparison", route=label, first_exact=first_exact, first_outside_tolerance=first_outside,
         logits=logits, next_ids=[a_token, b_token], passed=passed, tensors=rows)
    return passed


def probe(torch, backend, ids, layers, empty_context):
    model = backend.model
    decode = model.bucket_runtime("decode")
    require("prefill capacity", model.max_prefill_tokens, PREFIX)
    require("greedy temperature", backend.sampling.temperature, 0)
    require("CUDA graph availability", decode._can_use_cuda_graph(), True)
    require("borrowed prefill workspace", model._borrowed_prefill_workspace, False)
    require("alternate staging", backend.state.alternate_staging, None)
    for name in ("paged", "index"):
        cache = getattr(backend.state, name)
        require(f"{name} page size", cache.config.block_size, 256)
        require(f"{name} allocated pages", cache.kv_caches.shape[0], backend.capacity // 256)

    replays = []
    original_replay = decode._replay_step

    def trace(input_ids, state, logits, next_token, staging):
        prior = state.length
        key = (logits.data_ptr(), tuple(history.data_ptr() for history in state.history))
        cached = decode._cuda_graphs.get(key)
        replayed = original_replay(input_ids, state, logits, next_token, staging)
        replays.append((prior, prior % 2, bool(replayed), cached is not None and decode._cuda_graphs.get(key) is cached))
        return replayed

    def step(label, size, *, graph=False):
        start = backend.length
        stop = start + size
        tokens = ids[start:stop]
        require("step input count", len(tokens), size)
        replays.clear()
        emit("step_start", route=label, start=start, end=stop, chunk=size, graph=graph)
        if size == 1:
            with patch.object(backend, "_use_cuda_graph", graph):
                backend.append(tokens[0])
        else:
            backend.prefill(tokens)
        torch.cuda.synchronize(backend.device)
        require("decode replay and warmed graph", replays, [(start, start % 2, True, True)] if graph else [])
        require("consumed prompt IDs", tuple(backend._history), ids[:stop])
        require("bucket", model.last_bucket_id, "decode" if size == 1 else "prefill")
        meta = {"state_length": backend.state.length, "context": backend.state.context}
        for name in ("paged", "index"):
            cache = getattr(backend.state, name)
            for field in CACHE_FIELDS[1:]:
                meta[f"{name}.{field}"] = getattr(cache, field).flatten().tolist()
        require("step metadata", check_metadata(label, meta, ids[:stop], size, empty_context, backend.length), True)
        logits = backend.logits.cpu()
        next_id = int(backend.token.item())
        require("finite logits", bool(torch.isfinite(logits).all()), True)
        require("device next ID", next_id, int(logits.argmax()))
        emit("step_done", route=label, end=stop, next_id=next_id, replays=replays)

    def prefix():
        step("prefix", PREFIX)

    def prefix_plus_seven():
        prefix()
        step("prefill_7", 7)

    checks = []
    with patch.object(decode, "_replay_step", trace):
        prefix()
        seam = Checkpoint(torch, backend)
        step("prefill_3", 3)
        prefill3 = snapshot(backend, layers)

        seam.restart(prefix)
        step("prefill_4_then_4", 4)
        prefill4 = snapshot(backend, layers)
        step("prefill_4_then_4", 4)
        split = snapshot(backend, layers)

        seam.restart(prefix)
        step("prefill_8", 8)
        full = snapshot(backend, layers)
        checks.append(compare(torch, "prefill_4_then_4_vs_prefill_8_at_2056", split, full))
        del split

        for graph in (False, True):
            mode = "graph" if graph else "eager"
            seam.restart(prefix)
            for i in range(1, 5):
                step(f"{mode}_appends", 1, graph=graph)
                if i in (3, 4):
                    endpoint = snapshot(backend, layers)
                    reference = prefill3 if i == 3 else prefill4
                    checks.append(compare(torch, f"{mode}_{i}_appends_vs_prefill_{i}_at_{PREFIX + i}",
                                          endpoint, reference))
                    del endpoint
            step(f"{mode}_4_appends_then_prefill_4", 4)
            checks.append(compare(torch, f"{mode}_4_appends_then_prefill_4_vs_prefill_8_at_2056",
                                  snapshot(backend, layers), full))

        seam.restart(prefix)
        del seam, full, prefill3, prefill4, reference
        step("prefill_7", 7)
        final = Checkpoint(torch, backend)
        step("final_eager", 1)
        eager = snapshot(backend, layers)
        final.restart(prefix_plus_seven)
        step("final_graph", 1, graph=True)
        checks.append(compare(torch, "final_graph_vs_eager_at_2056", snapshot(backend, layers), eager))
    return all(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Local real14 artifact directory")
    parser.add_argument("--ids-file", type=Path, required=True, help="Recorded 4096-1.ids")
    args = parser.parse_args()
    try:
        ids = read_ids(args.ids_file)
        manifest_bytes = (args.artifact / "artifact.json").read_bytes()
        buckets, _ = artifact_contract(json.loads(manifest_bytes))
        for bucket in buckets.values():
            layer_contract(bucket["metadata"])
        command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(args.artifact), "--json"]
        emit("verify_start", command=command)
        verification = subprocess.run(command, check=False)
        if verification.returncode:
            emit("summary", passed=False, verification_exit=verification.returncode)
            return verification.returncode if verification.returncode > 0 else 1

        import torch

        from flagmega.serving.backend import ArtifactBackend

        if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
            raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
        torch.set_num_threads(1)
        emit("load_start", artifact=str(args.artifact), ids_file=str(args.ids_file), ids_sha256=IDS_SHA256,
             manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), target="iluvatar-mr100",
             device=torch.cuda.get_device_name(0), torch_version=torch.__version__, rtol=RTOL, atol=ATOL,
             prompt_tail=ids[PREFIX:],
             coverage="Layer-ordered live state and logits. Rank slots and DSA intermediates are not traced.")
        with torch.inference_mode():
            backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True, warmups=0)
            try:
                layers, empty_context = layers_for(backend)
                require("prompt vocabulary", 0 <= min(ids) <= max(ids) < backend.vocab_size, True)
                emit("load_done", layers=backend.num_layers, capacity=backend.capacity)
                passed = probe(torch, backend, ids, layers, empty_context)
            finally:
                backend.close()
    except Exception as error:
        emit("failure", error_type=type(error).__name__, error=str(error))
        emit("summary", passed=False)
        return 1
    emit("summary", passed=passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
