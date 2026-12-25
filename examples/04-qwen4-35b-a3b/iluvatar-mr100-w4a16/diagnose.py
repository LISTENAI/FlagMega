# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare MR100 prefill and forced decode on the recorded 34-token Chinese prompt."""

import argparse
import hashlib
import inspect
import json
import signal
import time
from pathlib import Path
from unittest.mock import patch

# Verbatim prompt_tokens from .local/enable-mr31/chat07.txt, including internal EOS.
PROMPT_IDS = (
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046,
    198, 248045, 846, 198, 96328, 102357, 96878, 99549, 10992, 96220,
    96227, 97913, 97035, 98436, 1710, 248046, 198, 248045, 74455, 198,
    248068, 248069,
)
RTOL, ATOL = 0.01, 0.003
BUDGET_SECONDS = 110


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def timeout(_signum, _frame):
    raise TimeoutError(f"MR100 diagnostic exceeded {BUDGET_SECONDS}s after startup")


def require(field, actual, expected):
    if actual != expected:
        raise ValueError(f"{field}: expected {expected!r}, got {actual!r}")


def artifact_contract(manifest):
    require("target", manifest.get("target"), "iluvatar-mr100")
    require("artifact.status", manifest.get("status"), "executable")
    require("artifact.expert_bank", manifest.get("expert_bank"), None)
    require("bucket count", len(manifest["buckets"]), 2)
    buckets = {bucket["id"]: bucket for bucket in manifest["buckets"]}
    require("bucket IDs", set(buckets), {"decode", "prefill"})
    for name, bounds, mode in (("decode", (1, 1), "cuda_graph"),
                               ("prefill", (2, 2048), "eager_dynamic")):
        bucket = buckets[name]
        require(f"{name}.ranges.tokens", tuple(bucket["ranges"]["tokens"]), bounds)
        require(f"{name}.execution_mode", bucket["execution_mode"], mode)
    staging = manifest["host_staging"]
    return buckets, [staging["eos_token_id"]] * (staging["ngram_size"] - 1)


def layer_contract(metadata):
    require("numerical_contract", metadata.get("numerical_contract"), "qwen4-gguf-w4a16-g32")
    layers = tuple(metadata["imported_layer_indices"])
    kinds = tuple(metadata["layer_types"])
    require("imported_layer_indices", layers, tuple(range(40)))
    require("layer_types count", len(kinds), len(layers))
    if set(kinds) - {"linear_attention", "full_attention", "indexed_attention"}:
        raise ValueError(f"Unexpected layer_types: {kinds!r}")
    gdn = tuple(layer for layer, kind in zip(layers, kinds, strict=True) if kind == "linear_attention")
    attention = tuple(layer for layer in layers if layer not in gdn)
    ple = tuple(layer_id - 1 for layer_id in metadata["ple_layer_ids"])
    if ple != tuple(sorted(set(ple))) or any(layer not in layers for layer in ple):
        raise ValueError(f"Invalid PLE layer IDs: {metadata['ple_layer_ids']!r}")
    return gdn, attention, ple


def layers_for(backend):
    model = backend.model
    require("runtime.result_kind", model.result_kind, "host_staged_logits_token_state")
    buckets, empty_context = artifact_contract(model.manifest)
    require("runtime.bucket_ids", set(model.bucket_ids), set(buckets))
    require("backend.num_layers", backend.num_layers, 40)
    require("backend.capacity", backend.capacity, 5120)
    for name in buckets:
        runtime = model.bucket_runtime(name)
        require(f"{name}.runtime.ranges", runtime.manifest["ranges"], buckets[name]["ranges"])
        require(f"{name}.runtime.expert_bank", getattr(runtime, "_expert_bank", None), None)
        require(f"{name}.runtime.bank_stream", getattr(runtime, "_bank_stream", None), None)
    decode = model.bucket_runtime("decode")
    gdn, attention, ple = layer_contract(model.ir_module.metadata)
    state = backend.state
    require("gdn.convolution layers", state.gdn.convolution.shape[0], len(gdn))
    require("gdn.recurrent layers", state.gdn.recurrent.shape[0], len(gdn))
    require("PLE history count", len(state.history), len(ple))
    require("backend.logits.shape", tuple(backend.logits.shape), (1, backend.vocab_size))
    require("backend.token.numel", backend.token.numel(), 1)
    for name in ("paged", "index"):
        cache = getattr(state, name)
        require(f"{name}.layers", cache.kv_caches.shape[1], len(attention))
        require(f"{name}.cache planes", cache.kv_caches.shape[2], 2)
        require(f"{name}.query_start_loc.shape", tuple(cache.query_start_loc.shape), (2,))
        require(f"{name}.seq_lens.shape", tuple(cache.seq_lens.shape), (1,))
        require(f"{name}.slot_mapping.shape", tuple(cache.slot_mapping.shape), (1,))
    for hook in ("_replay_step", "_can_use_cuda_graph"):
        if not callable(getattr(decode, hook, None)):
            raise RuntimeError(f"{type(decode).__name__}.{hook} is required to verify graph replay")
    return (gdn, attention, ple), empty_context


def snapshot(torch, backend, layers):
    """Copy live state before reusing buffers, also probing the reset prompt-sized cache region."""
    state = backend.state
    gdn, attention, ple = layers
    tensors = {}
    for name in ("convolution", "recurrent"):
        values = getattr(state.gdn, name).cpu()
        for layer, value in zip(gdn, values, strict=True):
            tensors[layer, f"gdn.{name}"] = value
    for layer, history in zip(ple, state.history, strict=True):
        tensors[layer, "ple.history"] = history.cpu()
    metadata = {"state_length": state.length, "context": list(state.context)}
    for name in ("paged", "index"):
        cache = getattr(state, name)
        for field in ("seq_lens", "query_start_loc", "slot_mapping", "block_table"):
            metadata[f"{name}.{field}"] = getattr(cache, field).flatten().tolist()
        length = max(state.length, len(PROMPT_IDS))
        block_size = cache.config.block_size
        used_blocks = (length + block_size - 1) // block_size
        block_table = metadata[f"{name}.block_table"]
        if used_blocks > len(block_table):
            raise ValueError(f"{name}.block_table has {len(block_table)} entries for {used_blocks} used blocks")
        for logical, physical in enumerate(block_table[:used_blocks]):
            if not 0 <= physical < cache.kv_caches.shape[0]:
                raise ValueError(f"{name}.block_table[{logical}]={physical} outside "
                                 f"allocated cache pages [0, {cache.kv_caches.shape[0]})")
        positions = torch.arange(length, device=backend.device)
        pages = cache.block_table[0, positions // block_size].long()
        rows = cache.kv_caches[pages, :, :, positions % block_size].cpu()
        for layer, values in zip(attention, rows.unbind(dim=1), strict=True):
            tensors[layer, f"{name}.key"] = values[:, 0]
            tensors[layer, f"{name}.value"] = values[:, 1]
    return metadata, tensors


def difference(torch, actual, reference, *, exact=False):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return {"actual_shape": list(actual.shape), "reference_shape": list(reference.shape),
                "actual_dtype": str(actual.dtype), "reference_dtype": str(reference.dtype)}
    actual, reference = actual.float(), reference.float()
    finite = torch.isfinite(actual) & torch.isfinite(reference)
    if exact:
        failed = (actual != reference) | ~finite
    else:
        failed = ~torch.isclose(actual, reference, rtol=RTOL, atol=ATOL) | ~finite
    count = int(failed.count_nonzero())
    if not count:
        return None
    delta = torch.where(finite, (actual - reference).abs(), 0)
    flat = int(failed.flatten().to(torch.uint8).argmax())
    coordinate = tuple(int(axis) for axis in torch.unravel_index(torch.tensor(flat), actual.shape))
    return {
        "mismatched": count, "elements": actual.numel(), "nonfinite": int((~finite).count_nonzero()),
        "first_coordinate": coordinate,
        "actual": float(actual[coordinate]) if torch.isfinite(actual[coordinate]) else str(float(actual[coordinate])),
        "reference": float(reference[coordinate]) if torch.isfinite(reference[coordinate]) else str(float(reference[coordinate])),
        "max_abs": float(delta.max()),
    }


def compare_states(torch, name, actual, reference, *, exact=False):
    actual_meta, actual_tensors = actual
    reference_meta, reference_tensors = reference
    metadata = {}
    schedule_fields = {"query_start_loc", "slot_mapping"}
    for key, value in actual_meta.items():
        if (exact or key.rsplit(".", 1)[-1] not in schedule_fields) and value != reference_meta[key]:
            metadata[key] = {"actual": value, "reference": reference_meta[key]}
    mismatches = []
    # The importer inserts PLE before the decoder at the same layer index.
    order = {"ple.history": 0, "gdn.convolution": 1, "gdn.recurrent": 2}
    for layer, tensor in sorted(actual_tensors, key=lambda key: (key[0], order.get(key[1], 3), key[1])):
        key = layer, tensor
        delta = difference(torch, actual_tensors[key], reference_tensors[key], exact=exact)
        if delta is not None:
            mismatches.append(dict(layer=layer, tensor=tensor, **delta))
    emit(name, metadata_mismatches=metadata, checked_tensors=len(actual_tensors),
         earliest_layer_mismatch=mismatches[0] if mismatches else None, tensor_mismatches=mismatches)
    return not metadata and not mismatches


def check_metadata(label, metadata, consumed, chunk, empty_context, backend_length=None):
    context = (empty_context + list(consumed))[-len(empty_context):] if empty_context else []
    expected = {"state_length": len(consumed), "context": context}
    if backend_length is not None:
        metadata = {**metadata, "backend_length": backend_length}
        expected["backend_length"] = len(consumed)
    for cache in ("paged", "index"):
        expected[f"{cache}.seq_lens"] = [len(consumed)]
        expected[f"{cache}.query_start_loc"] = [0, max(1, chunk)]
        expected[f"{cache}.slot_mapping"] = [len(consumed) - chunk]
        block_table = metadata[f"{cache}.block_table"]
        expected[f"{cache}.block_table"] = list(range(len(block_table)))
    mismatches = {key: {"actual": metadata[key], "expected": value} for key, value in expected.items()
                  if metadata[key] != value}
    emit(label, length=metadata["state_length"], context=metadata["context"],
         cache_metadata={key: metadata[key] for key in expected if "." in key}, mismatches=mismatches)
    return not mismatches


def observe(torch, backend, sampled=None):
    # Sample has already returned in the engine callback. A fence here can expose a stale read.
    torch.cuda.synchronize(backend.device)
    logits = backend.logits.detach().cpu().float()
    return {"length": backend.state.length, "sampled": sampled, "device_id": int(backend.token.item()),
            "argmax_id": int(logits.argmax()), "finite": bool(torch.isfinite(logits).all())}, logits


def serial(torch, backend, layers, *, graph):
    observations, logits = [], []
    run_into = backend.model.run_into
    supports_token_value = "token_value" in inspect.signature(run_into).parameters
    for step, token in enumerate(PROMPT_IDS, 1):
        try:
            backend.input_ids.fill_(token)
            kwargs = {"token_value": token} if supports_token_value else {}
            run_into(backend.logits, backend.token, backend.input_ids, backend.state,
                     capture_graph=graph, **kwargs)
            row, values = observe(torch, backend)
        except Exception as error:
            emit("serial_step_failed", graph_requested=graph, step=step, input_id=token,
                 error_type=type(error).__name__, error=str(error))
            raise
        observations.append(dict(input_id=token, **row))
        logits.append(values)
    return observations, logits, snapshot(torch, backend, layers)


def compare_logits(torch, name, actual, reference, *, first_step):
    failures = []
    for step, (a, b) in enumerate(zip(actual, reference, strict=True), first_step):
        delta = difference(torch, a, b)
        if delta is not None or int(a.argmax()) != int(b.argmax()):
            failures.append(dict(step=step, actual_id=int(a.argmax()), reference_id=int(b.argmax()), delta=delta))
    emit(name, compared_steps=len(actual), first_mismatch=failures[0] if failures else None,
         mismatching_steps=[row["step"] for row in failures])
    return not failures


def first_invalid_step(observations):
    return next((dict(step=step, **row) for step, row in enumerate(observations, 1)
                 if row["length"] != step or not row["finite"] or row["device_id"] != row["argmax_id"]), None)


def diagnose(torch, backend, args, layers, empty_context, tokenizer, eos, sources):
    from flagmega.serving.engine import TextGenerationEngine

    started = time.perf_counter()
    decode = backend.model.bucket_runtime("decode")
    original_replay = decode._replay_step
    graph_attempts = []

    def trace_replay(input_ids, state, logits, next_token, staging):
        replayed = original_replay(input_ids, state, logits, next_token, staging)
        graph_attempts.append({"step": state.length + 1, "input_length_parity": state.length % 2,
                               "replayed": bool(replayed)})
        return replayed

    emit("configuration", target=backend.model.manifest["target"], gpu=torch.cuda.get_device_name(backend.device),
         torch=torch.__version__, artifact=str(args.artifact), sources=sources, layers=backend.num_layers,
         capacity=backend.capacity, tolerances={"rtol": RTOL, "atol": ATOL},
         prompt_ids=PROMPT_IDS, eos_ids=eos, graph_requested=True, elapsed_budget_s=BUDGET_SECONDS)

    def graph_report():
        return dict(attempts=list(graph_attempts), available=bool(decode._can_use_cuda_graph()))

    def reset():
        backend.reset()
        torch.cuda.synchronize(backend.device)

    checks = []
    with patch.object(decode, "_replay_step", trace_replay), torch.cuda.stream(torch.cuda.Stream(device=backend.device)):
        torch.cuda.synchronize(backend.device)
        fresh = snapshot(torch, backend, layers)
        checks.append(check_metadata("fresh_metadata", fresh[0], (), 0, empty_context, backend.length))
        nonzero = [dict(layer=layer, tensor=name) for (layer, name), values in sorted(fresh[1].items())
                   if values.count_nonzero()]
        emit("fresh_state", nonzero_tensors=nonzero)
        checks.append(not nonzero)
        engine = TextGenerationEngine(backend, eos_token_ids=eos)
        generation_rows = []
        prefill = None

        def on_token(token):
            nonlocal prefill
            row, logits = observe(torch, backend, sampled=token)
            generation_rows.append(row)
            if prefill is None:
                prefill = logits, snapshot(torch, backend, layers), backend.length

        result = engine.generate(PROMPT_IDS, max_new_tokens=4, on_token=on_token)
        consumed = list(PROMPT_IDS) + list(result.token_ids[:-1])
        generation_ok = (list(engine.cached_tokens) == consumed and backend.length == len(consumed)
                         and all(row["length"] == len(PROMPT_IDS) + i and row["finite"]
                                 and row["sampled"] == row["device_id"] == row["argmax_id"]
                                 for i, row in enumerate(generation_rows)))
        emit("engine", result=result.to_dict(), text=tokenizer.decode(result.token_ids, skip_special_tokens=True),
             observations=generation_rows, consumed_ids=list(engine.cached_tokens), graph=graph_report(),
             timings_include_diagnostic_callback=True, passed=generation_ok)
        checks.append(generation_ok)
        if prefill is None:
            raise RuntimeError("Engine produced no prefill observation")
        batched_logits, batched_state, batched_length = prefill
        checks.append(check_metadata("prefill_metadata", batched_state[0], PROMPT_IDS, len(PROMPT_IDS),
                                     empty_context, batched_length))

        # Decode may already have overwritten the prefill query bounds. Restore
        # the observed bounds to exercise reset on the real prefill metadata.
        query_pointers = {}
        for name in ("paged", "index"):
            query = getattr(backend.state, name).query_start_loc
            query_pointers[name] = query.data_ptr()
            query.copy_(query.new_tensor(batched_state[0][f"{name}.query_start_loc"]))
        reset()
        reset_state = snapshot(torch, backend, layers)
        preserved = {name: getattr(backend.state, name).query_start_loc.data_ptr() == pointer
                     for name, pointer in query_pointers.items()}
        emit("reset_query_buffers", preserved=preserved)
        checks.append(all(preserved.values()))
        checks.append(check_metadata("reset_metadata", reset_state[0], (), 0, empty_context, backend.length))
        checks.append(compare_states(torch, "reset_vs_fresh", reset_state, fresh, exact=True))
        del reset_state, fresh
        graph_attempts.clear()
        eager_rows, eager_logits, eager_state = serial(torch, backend, layers, graph=False)
        eager_failure = first_invalid_step(eager_rows)
        emit("serial_eager", ordered=eager_rows, graph=graph_report(), first_invalid_step=eager_failure)
        checks.append(eager_failure is None and not graph_attempts)
        checks.append(check_metadata("eager_metadata", eager_state[0], PROMPT_IDS, 1, empty_context))
        checks.append(compare_logits(torch, "prefill_vs_eager_logits", [batched_logits], eager_logits[-1:],
                                     first_step=len(PROMPT_IDS)))
        checks.append(compare_states(torch, "prefill_vs_eager_state", batched_state, eager_state))
        del batched_state

        graph_attempts.clear()
        if not decode._can_use_cuda_graph():
            emit("serial_graph_failed", reason="Decode runtime reports graph replay unavailable")
            checks.append(False)
        else:
            reset()
            graph_rows, graph_logits, graph_state = serial(torch, backend, layers, graph=True)
            replayed_steps = {row["step"] for row in graph_attempts if row["replayed"]}
            replayed_parities = {row["input_length_parity"] for row in graph_attempts if row["replayed"]}
            missing_steps = sorted(set(range(1, len(PROMPT_IDS) + 1)) - replayed_steps)
            graph_failure = first_invalid_step(graph_rows)
            emit("serial_graph", ordered=graph_rows, graph=graph_report(), non_replay_steps=missing_steps,
                 first_invalid_step=graph_failure)
            if replayed_parities != {0, 1}:
                emit("serial_graph_failed", reason="Expected real graph replay for both input-length parities",
                     replayed_parities=sorted(replayed_parities))
                checks.append(False)
            checks.append(graph_failure is None)
            checks.append(check_metadata("graph_metadata", graph_state[0], PROMPT_IDS, 1, empty_context))
            checks.append(compare_logits(torch, "graph_vs_eager_logits", graph_logits, eager_logits, first_step=1))
            checks.append(compare_states(torch, "graph_vs_eager_state", graph_state, eager_state))

    emit("summary", passed=all(checks), elapsed_s=time.perf_counter() - started)
    return 0 if all(checks) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Verified dual-bucket artifact directory")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Matching local tokenizer and config")
    parser.add_argument("--compare-graph", action="store_true", help="Compatibility flag (graph comparison always runs)")
    args = parser.parse_args()

    import torch

    from flagmega.serving.backend import ArtifactBackend
    from flagmega.serving.chat import load_tokenizer

    if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
        raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    from flagmega.artifacts.program_sources import program_source_records
    from flagmega.io.artifact_paths import resolve_artifact_path

    started = time.perf_counter()
    manifest_bytes = (args.artifact / "artifact.json").read_bytes()
    buckets, _ = artifact_contract(json.loads(manifest_bytes))
    sources = {"manifest": hashlib.sha256(manifest_bytes).hexdigest()}
    hashes = {}
    for name, bucket in buckets.items():
        layer_contract(bucket["metadata"])
        codegen = bucket["codegen"]
        paths = {codegen["source"], *(program["source"] for program in program_source_records(codegen))}
        for path in sorted(paths):
            if path not in hashes:
                source = resolve_artifact_path(args.artifact, path)
                hashes[path] = hashlib.sha256(source.read_bytes()).hexdigest()
        sources[name] = {path: hashes[path] for path in sorted(paths)}

    with torch.inference_mode():
        backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=True)
        phase = "loaded_runtime_contract"
        old_handler = signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, BUDGET_SECONDS)
        try:
            layers, empty_context = layers_for(backend)
            phase = "local_tokenizer"
            tokenizer, eos = load_tokenizer(args.tokenizer, backend)
            emit("ready", startup_s=time.perf_counter() - started)
            phase = "diagnostic"
            return diagnose(torch, backend, args, layers, empty_context, tokenizer, eos, sources)
        except Exception as error:
            emit("failure", phase=phase, error_type=type(error).__name__, error=str(error))
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
