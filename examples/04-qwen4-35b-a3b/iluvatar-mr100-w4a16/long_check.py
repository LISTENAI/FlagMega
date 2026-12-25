# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a verified 40-layer MR100 Qwen4 W4A16 artifact on 4096 supplied IDs.

Run on the MR100 with one device visible:
    python long_check.py --artifact real12 --ids-file 4096-1.ids

Pass A prefills 2048 + 2048. Pass B prefills 2048, appends the next four
prompt IDs with graph replay, and prefills the remaining 2044. Four greedy
continuation IDs from A are then teacher-forced through eager decode on B.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from diagnose import ATOL, RTOL, artifact_contract, difference, emit, layer_contract, layers_for, require

PROMPT_LENGTH = 4096
CHUNK = 2048
RANK_TRANSITION = 2052
CONTINUATION = 4
PAGE_SIZE = 256
CACHE_NAMES = ("paged", "index")
UNCOVERED = (
    "QSA selected groups, ordering, ties and tail indices are not compared directly.",
    "2047 is inside the first prefill chunk; no standalone 2047 logits or state are returned.",
    "No full intermediate state comparison at 2049–2052 or page-19 boundary traversal.",
    "Cache guards and prefix preservation are sampled; inactive PLE history and scratch are excluded.",
    "Continuation shares consumed IDs across two prefill splits, so numerical differences can "
    "include prefill drift as well as graph/eager drift.",
    "Separate synchronized prefill calls omit the multi-chunk staging overlap of one 4096-ID call.",
    "One prompt and one artifact; no independent model reference, EOS handling or timing.",
)


def read_ids(path):
    raw = path.read_bytes()
    ids = tuple(map(int, raw.split()))
    require("ID count", len(ids), PROMPT_LENGTH)
    if min(ids) < 0 or len(set(ids)) < 2:
        raise ValueError("Supply the real 4096-ID input with nonnegative, nonconstant IDs")
    return ids, hashlib.sha256(raw).hexdigest()


def memory(torch, device):
    free, total = torch.cuda.mem_get_info(device)
    return dict(free=free, total=total, allocated=torch.cuda.memory_allocated(device),
                reserved=torch.cuda.memory_reserved(device),
                peak_allocated=torch.cuda.max_memory_allocated(device))


def cache_metadata(backend, length):
    result = {}
    for name in CACHE_NAMES:
        cache = getattr(backend.state, name)
        table = cache.block_table.flatten().tolist()
        allocated = cache.kv_caches.shape[0]
        require(f"{name} page size", cache.config.block_size, PAGE_SIZE)
        require(f"{name} allocated pages", allocated, backend.capacity // PAGE_SIZE)
        require(f"{name} page table", table, list(range(allocated)))
        result[name] = dict(
            seq_lens=cache.seq_lens.tolist(), query_start_loc=cache.query_start_loc.tolist(),
            slot_mapping=cache.slot_mapping.tolist(), block_table=table,
            allocated_pages=allocated, used_pages=(length + PAGE_SIZE - 1) // PAGE_SIZE,
            page_size=PAGE_SIZE,
            last_position_page=(length - 1) // PAGE_SIZE if length else None,
        )
    return result


def cache_rows(state, positions):
    for name in CACHE_NAMES:
        values = getattr(state, name).kv_caches
        # The identity page table is checked at each observation.
        for position in positions:
            page, offset = divmod(position, PAGE_SIZE)
            yield (name, position), values[page, :, :, offset]


def state_blocks(backend, layers):
    """Transfer one cache page at a time and yield CPU views for comparison."""
    state = backend.state
    gdn, attention, ple = layers
    for name in ("convolution", "recurrent"):
        for layer, value in zip(gdn, getattr(state.gdn, name).cpu(), strict=True):
            yield (layer, f"gdn.{name}"), value
    for layer, value in zip(ple, state.history, strict=True):
        yield (layer, "ple.history"), value.cpu()
    for name in CACHE_NAMES:
        values = getattr(state, name).kv_caches
        for page in range(PROMPT_LENGTH // PAGE_SIZE):
            rows = values[page].cpu()
            for index, layer in enumerate(attention):
                for plane, kind in enumerate(("key", "value")):
                    yield (layer, f"{name}.{kind}", page), rows[index, plane]


def check_logits(torch, length, actual, reference):
    delta = difference(torch, actual, reference)
    ids = [int(actual.argmax()), int(reference.argmax())]
    passed = delta is None and ids[0] == ids[1]
    emit("logits_comparison", length=length, shifted_id=ids[0], baseline_id=ids[1],
         difference=delta, passed=passed)
    return passed


def check_boundary(torch, backend, ids, layers, empty_context):
    decode = backend.model.bucket_runtime("decode")
    require("max prefill tokens", backend.model.max_prefill_tokens, CHUNK)
    require("ranked attention layers", len(layers[1]), 10)
    require("greedy temperature", backend.sampling.temperature, 0)
    if not decode._can_use_cuda_graph():
        raise RuntimeError("Decode CUDA graphs are unavailable")

    replays = []
    original_replay = decode._replay_step
    checks = []

    def trace(input_ids, state, logits, next_token, staging):
        prior = state.length
        replayed = original_replay(input_ids, state, logits, next_token, staging)
        replays.append(dict(prior_length=prior, parity=prior % 2, replayed=bool(replayed)))
        return replayed

    def observe(label, consumed, size, replay):
        torch.cuda.synchronize(backend.device)
        length = len(consumed)
        metadata = cache_metadata(backend, length)
        values = backend.logits.detach().cpu().float()
        device_id = int(backend.token.item())
        argmax_id = int(values.argmax())
        finite = bool(torch.isfinite(values).all())
        bucket = backend.model.last_bucket_id
        emit("step_done", phase=label, start=length - size, length=backend.length,
             state_length=backend.state.length, chunk=size, last_input_id=consumed[-1],
             bucket=bucket, logits_shape=list(values.shape), finite=finite, device_id=device_id,
             argmax_id=argmax_id, context=backend.state.context, cache=metadata, replay=replay,
             memory_bytes=memory(torch, backend.device))
        require("backend length", backend.length, length)
        require("state length", backend.state.length, length)
        expected_context = (empty_context + list(consumed))[-len(empty_context):] if empty_context else []
        require("host n-gram context", backend.state.context, expected_context)
        require("bucket", bucket, "decode" if size == 1 else "prefill")
        for name, observed in metadata.items():
            require(f"{name} seq_lens", observed["seq_lens"], [length])
            require(f"{name} query bounds", observed["query_start_loc"], [0, size])
            require(f"{name} slot base", observed["slot_mapping"], [length - size])
        if not finite:
            raise ValueError(f"{label}: nonfinite logits at consumed length {length}")
        require("device token vs argmax", device_id, argmax_id)
        return values

    def step(label, consumed, size, *, graph=False, eager=False):
        prior = len(consumed) - size
        require("input prefix length", backend.length, prior)
        replay_start = len(replays)
        emit("step_start", phase=label, start=prior, end=len(consumed), chunk=size,
             graph_requested=graph)
        if eager:
            # Use a forced host input with the same public append path.
            with patch.object(backend, "_use_cuda_graph", False):
                backend.append(consumed[-1])
        elif size == 1:
            backend.append(consumed[-1])
        else:
            backend.prefill(consumed[-size:])
        attempted = replays[replay_start:]
        values = observe(label, consumed, size, attempted)
        expected = [dict(prior_length=prior, parity=prior % 2, replayed=True)] if graph else []
        require(f"{label} graph replay", attempted, expected)
        return values

    def guard(label, *positions):
        failures = [key for key, row in cache_rows(backend.state, positions)
                    if row.count_nonzero().item()]
        emit("cache_guard", phase=label, positions=positions, nonzero=failures)
        checks.append(not failures)

    def edge_snapshot(*positions):
        return {key: row.cpu() for key, row in cache_rows(backend.state, positions)}

    def check_edges(label, reference):
        positions = sorted({position for _, position in reference})
        failures = [key for key, row in cache_rows(backend.state, positions)
                    if not torch.equal(row.cpu(), reference[key])]
        emit("cache_prefix_preservation", phase=label, positions=positions, changed=failures)
        checks.append(not failures)

    with patch.object(decode, "_replay_step", trace):
        baseline_seam = step("baseline_prefill", ids[:CHUNK], CHUNK)
        guard("baseline_prefill", CHUNK, PROMPT_LENGTH, backend.capacity - 1)
        edges = edge_snapshot(0, 254, 255, 256, 257, CHUNK - 1)
        baseline_logits = step("baseline_prefill", ids, CHUNK)
        check_edges("baseline_prefill", edges)
        guard("baseline_prefill", PROMPT_LENGTH, backend.capacity - 1)

        emit("state_snapshot_start", length=PROMPT_LENGTH)
        baseline_state = dict(state_blocks(backend, layers))
        block_count = len(baseline_state)
        emit("state_snapshot_done", length=PROMPT_LENGTH, blocks=block_count,
             host_bytes=sum(t.numel() * t.element_size() for t in baseline_state.values()))

        forced = []
        graph_logits = []
        edges = edge_snapshot(0, 255, 256, CHUNK - 1, CHUNK, PROMPT_LENGTH - 1)
        for _ in range(CONTINUATION):
            token = backend.sample()  # Enables the serving ping-pong path in append().
            previous = graph_logits[-1] if graph_logits else baseline_logits
            require("greedy sample", token, int(previous.argmax()))
            forced.append(token)
            graph_logits.append(step("greedy_graph", ids + tuple(forced), 1, graph=True))
        emit("greedy_continuation", input_ids=forced, next_id=int(graph_logits[-1].argmax()))
        check_edges("greedy_graph", edges)
        guard("greedy_graph", PROMPT_LENGTH + CONTINUATION, backend.capacity - 1)

        emit("reset_start")
        backend.reset()
        torch.cuda.synchronize(backend.device)
        require("reset backend length", backend.length, 0)
        require("reset state length", backend.state.length, 0)
        require("reset context", backend.state.context, empty_context)
        for name, observed in cache_metadata(backend, 0).items():
            require(f"{name} reset seq_lens", observed["seq_lens"], [0])
            require(f"{name} reset query bounds", observed["query_start_loc"], [0, 1])
            require(f"{name} reset slot base", observed["slot_mapping"], [0])
        guard("reset", 0, 255, 256, CHUNK, PROMPT_LENGTH, backend.capacity - 1)

        shifted_seam = step("shifted_prefill", ids[:CHUNK], CHUNK)
        checks.append(check_logits(torch, CHUNK, shifted_seam, baseline_seam))
        edges = edge_snapshot(0, 255, 256, CHUNK - 1)
        for length in range(CHUNK + 1, RANK_TRANSITION + 1):
            step("shifted_forced_graph", ids[:length], 1, graph=True)
        emit("qsa_transition", consumed_length=RANK_TRANSITION, compression_ratio=4,
             token_budget=2048, rank_decision="expected from configured length",
             internal_rankings_compared=False)
        guard("shifted_forced_graph", RANK_TRANSITION, PROMPT_LENGTH)
        shifted_logits = step("shifted_prefill", ids, PROMPT_LENGTH - RANK_TRANSITION)
        check_edges("shifted_prefill", edges)
        guard("shifted_prefill", PROMPT_LENGTH, backend.capacity - 1)
        checks.append(check_logits(torch, PROMPT_LENGTH, shifted_logits, baseline_logits))

        emit("state_comparison_start", length=PROMPT_LENGTH)
        first = None
        mismatches = 0
        for key, value in state_blocks(backend, layers):
            delta = difference(torch, value, baseline_state.pop(key))
            if delta is not None:
                mismatches += 1
                if first is None:
                    first = dict(scope=key, **delta)
        require("uncompared state blocks", len(baseline_state), 0)
        emit("state_comparison_done", length=PROMPT_LENGTH, blocks=block_count, mismatching_blocks=mismatches,
             first_mismatch=first, passed=not mismatches)
        checks.append(not mismatches)

        edges = edge_snapshot(0, 255, 256, CHUNK - 1, CHUNK, PROMPT_LENGTH - 1)
        eager_ids = [int(shifted_logits.argmax())]
        for i, graph_values in enumerate(graph_logits, 1):
            consumed = ids + tuple(forced[:i])
            eager_values = step("forced_eager", consumed, 1, eager=True)
            checks.append(check_logits(torch, len(consumed), eager_values, graph_values))
            eager_ids.append(int(eager_values.argmax()))
        emit("continuation_comparison", forced_input_ids=forced, eager_greedy_ids=eager_ids[:-1],
             eager_next_id=eager_ids[-1], replay_parities=sorted({r["parity"] for r in replays}))
        checks.append(eager_ids[:-1] == forced)
        check_edges("forced_eager", edges)
        guard("forced_eager", PROMPT_LENGTH + CONTINUATION, backend.capacity - 1)
    return all(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Local dual-bucket artifact")
    parser.add_argument("--ids-file", type=Path, required=True, help="4096 whitespace-separated prompt IDs")
    args = parser.parse_args()
    emit("coverage_limits", uncovered=UNCOVERED)
    try:
        ids, ids_hash = read_ids(args.ids_file)
        emit("verify_start", artifact=str(args.artifact))
        verification = subprocess.run(
            [sys.executable, "-m", "flagmega", "artifact", "verify", str(args.artifact), "--json"],
            check=False,
        )
        if verification.returncode:
            emit("summary", passed=False, verification_exit=verification.returncode, uncovered=UNCOVERED)
            return verification.returncode if verification.returncode > 0 else 1

        import torch

        from flagmega.serving.backend import ArtifactBackend

        if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
            raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
        torch.set_num_threads(1)
        manifest_bytes = (args.artifact / "artifact.json").read_bytes()
        buckets, _ = artifact_contract(json.loads(manifest_bytes))
        for bucket in buckets.values():
            layer_contract(bucket["metadata"])
        emit("load_start", target="iluvatar-mr100", artifact=str(args.artifact),
             manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), ids_sha256=ids_hash,
             ids_file=str(args.ids_file), num_ids=len(ids), torch_version=torch.__version__,
             device=torch.cuda.get_device_name(0), rtol=RTOL, atol=ATOL)
        with torch.inference_mode():
            # Keep the normal runtime graph warmup and skip its optional toy prefill.
            backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True, warmups=0)
            try:
                layers, empty_context = layers_for(backend)
                require("maximum prompt ID below vocabulary size", max(ids) < backend.vocab_size, True)
                torch.cuda.synchronize(backend.device)
                emit("load_done", layers=backend.num_layers, capacity=backend.capacity,
                     memory_bytes=memory(torch, backend.device))
                passed = check_boundary(torch, backend, ids, layers, empty_context)
            finally:
                backend.close()
    except Exception as error:
        emit("failure", error_type=type(error).__name__, error=str(error))
        emit("summary", passed=False, uncovered=UNCOVERED)
        raise
    emit("summary", passed=passed, uncovered=UNCOVERED)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
