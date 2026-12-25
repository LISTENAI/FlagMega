# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import redirect_stderr, redirect_stdout
import io
import json

import pytest
import torch
from safetensors.torch import save_file

from flagmega import cli as flagmega_cli
from flagmega import ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.runtime import MultiBucketCallGraphRuntime, PagedAttentionState, create_paged_attention_state, load
from flagmega.serving import ContinuousBatchEngine, TextGenerationEngine
from flagmega.serving.backend import ArtifactBackend
from tests.importer.llama3.test_llama3_importer import _checkpoint, _config


def _cli(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())
    output = json.loads(out.getvalue())
    assert output["ok"], output
    return output


@pytest.fixture(scope="module")
def llama_artifact(tmp_path_factory):
    work = tmp_path_factory.mktemp("continuous_llama")
    root = work / "model"
    root.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = _config(max_position_embeddings=512)
        checkpoint = _checkpoint(config)
    weights = {key: checkpoint.load_tensor(key) for key in checkpoint.keys}
    (root / "config.json").write_text(json.dumps(config))
    save_file(weights, root / "model.safetensors")
    args = ("--model", root, "--full-model", "--buckets", "1,2-16,17-64", "--max-num-seqs", 8)
    imported = work / "imported.py"
    artifact = work / "artifact"
    _cli("import", *args, "--output", imported)
    _cli("verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
    _cli("compile", *args, "--target", "nvidia-sm120", "--emit-executable", "--output", artifact)
    verified = _cli("artifact", "verify", artifact)
    assert verified["artifact"]["schema"] == "flagmega.artifact/v3"
    assert verified["artifact"]["target"] == "nvidia-sm120"
    return artifact, ir.load_module(imported), weights


@pytest.fixture(scope="module", autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def acceptance_gpu():
    if not torch.cuda.is_available():
        pytest.skip("Requires NVIDIA GeForce RTX 5060 Ti on cuda:0")
    if torch.cuda.get_device_capability(0) != (12, 0) or "RTX 5060 Ti" not in torch.cuda.get_device_name(0):
        pytest.skip("Acceptance hardware is the RTX 5060 Ti on cuda:0")
    return "cuda:0"


def _cpu_token_scan(module, weights, prompt, count):
    evaluator = TorchEvaluator(DictWeightResolver(weights))
    config = paged_attention_state_config_from_type(module.node_map["paged_attention_kv_cache"].type)
    state = create_paged_attention_state(config)
    starts = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(1, dtype=torch.int32)
    pages = torch.arange(config.max_blocks_per_seq, dtype=torch.int32).reshape(1, -1)

    def feed(token, position):
        nonlocal state
        state = state.bind_batch(query_start_loc=starts, seq_lens=torch.tensor([position + 1], dtype=torch.int32),
                                 slot_mapping=torch.tensor([position], dtype=torch.int64), block_table=pages)
        logits, greedy, state = evaluator.run(module, {
            "input_ids": torch.tensor([token], dtype=torch.int32),
            "positions": torch.tensor([position], dtype=torch.int32),
            "logits_indices": indices,
            "paged_attention_kv_cache": state,
        })
        assert torch.isfinite(logits).all()
        return greedy.item()

    for position, token in enumerate(prompt):
        token = feed(token, position)
    generated = [token]
    for position in range(len(prompt), len(prompt) + count - 1):
        generated.append(feed(generated[-1], position))
    return tuple(generated)


def test_verified_artifact_dispatch_on_cpu(llama_artifact):
    artifact, module, _ = llama_artifact
    with load(artifact) as runtime:
        assert isinstance(runtime, MultiBucketCallGraphRuntime)
        assert runtime.bucket_ids == ("decode", "2-16", "17-64")
        state = create_paged_attention_state(paged_attention_state_config_from_type(
            module.node_map["paged_attention_kv_cache"].type))
        for t, s, rows, bucket in ((1, 1, 1, "decode"), (16, 4, 2, "2-16"), (17, 3, 1, "17-64")):
            inputs = (
                torch.zeros(t, dtype=torch.int32), torch.zeros(t, dtype=torch.int32),
                torch.zeros(rows, dtype=torch.int32), state.kv_caches,
                torch.zeros(s + 1, dtype=torch.int32), torch.zeros(s, dtype=torch.int32),
                torch.zeros(t, dtype=torch.int64), torch.zeros((s, state.config.max_blocks_per_seq), dtype=torch.int32),
            )
            assert runtime.bucket_for_inputs(*inputs) == bucket


def test_cpu_evaluator_serving_through_artifact_abi(llama_artifact, monkeypatch):
    artifact, module, weights = llama_artifact
    evaluator = TorchEvaluator(DictWeightResolver(weights))
    config = paged_attention_state_config_from_type(module.node_map["paged_attention_kv_cache"].type)
    prompts = (tuple(range(5)), tuple(range(10, 27)))
    reference = [_cpu_token_scan(module, weights, prompt, 3) for prompt in prompts]
    with load(artifact) as runtime:
        # L5 has no CPU device target. Exercise the real artifact's ABI with a CPU evaluator.
        runtime._mark_loaded("cpu")

        def evaluate(*arguments, cuda_graph=False):
            ids, positions, indices, cache, starts, lengths, slots, pages, logits, next_token = arguments
            runtime.last_bucket_id = runtime.bucket_for_inputs(*arguments[:-2])
            state = PagedAttentionState(cache, starts, lengths, slots, pages, config)
            expected_logits, expected_token, _ = evaluator.run(module, {
                "input_ids": ids, "positions": positions, "logits_indices": indices,
                "paged_attention_kv_cache": state,
            })
            logits.copy_(expected_logits)
            next_token.copy_(expected_token)

        monkeypatch.setattr(runtime, "run_into", evaluate)
        engine = ContinuousBatchEngine(runtime, chunk_size=6, cuda_graph=False)
        with pytest.raises(ValueError, match="valid integer"):
            engine.generate_batch((prompts[0], (-1,)), max_new_tokens=3)
        assert engine.run_until_complete() == {}
        results = engine.generate_batch(prompts, max_new_tokens=3)
        assert [result.token_ids for result in results] == reference
        assert all(result.metrics.prefill_tokens == len(prompt) for result, prompt in zip(results, prompts, strict=True))
        assert engine.num_free_blocks == engine.total_blocks


@pytest.mark.gpu
def test_artifact_v3_chunked_prefill_decode_and_rewind(acceptance_gpu, llama_artifact):
    artifact, module, weights = llama_artifact
    prompt = tuple(range(20))
    # Share five tokens, so the uncached suffix must hit the medium interval as well.
    second = prompt[:5] + tuple(range(60, 77))
    expected = _cpu_token_scan(module, weights, prompt, 7)
    expected_second = _cpu_token_scan(module, weights, second, 3)
    backend = ArtifactBackend.load(artifact, device=acceptance_gpu, warmups=0)
    try:
        engine = TextGenerationEngine(backend)
        result = engine.generate(prompt, max_new_tokens=7)
        assert result.token_ids == expected
        first_logits = backend.logits.clone()
        assert torch.isfinite(first_logits).all()
        assert backend.buckets_used == {"17-64": 1, "decode": 6}
        decode = backend.model.bucket_runtime("decode")
        assert decode.captured_graph_count == 1
        assert decode.graph_replay_count == 5
        assert backend.info()["prefill"] == "chunked_prefill"
        assert backend.info()["cuda_graph"]
        result = engine.generate(second, max_new_tokens=3)
        assert result.token_ids == expected_second
        assert result.metrics.cached_tokens == 5
        assert result.metrics.prefill_tokens == 17
        assert backend.buckets_used == {"17-64": 2, "decode": 8}
        engine.reset()
        assert engine.generate(prompt, max_new_tokens=7).token_ids == expected
        torch.testing.assert_close(backend.logits, first_logits, atol=0, rtol=0)
    finally:
        backend.close()


def _memory_envelope(runtime):
    readonly = [runtime.bucket_runtime(bucket).memory_pool("rdata") for bucket in runtime.bucket_ids]
    workspace = [runtime.bucket_runtime(bucket["id"]).memory_pool(pool)
                 for bucket in runtime.manifest["buckets"] for pool in bucket["workspace_pools"]]
    result = []
    for tensors, nbytes in ((readonly, runtime.shared_rdata_nbytes), (workspace, runtime.shared_workspace_nbytes)):
        storages = {(tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes()) for tensor in tensors}
        assert len(storages) == 1
        location, actual = storages.pop()
        assert actual == nbytes
        result.append((location, actual))
    return tuple(result)


@pytest.mark.gpu
@pytest.mark.parametrize("chunk_size", [64, 12])
def test_artifact_v3_multi_user_batch(acceptance_gpu, llama_artifact, chunk_size, monkeypatch):
    artifact, module, weights = llama_artifact
    config = paged_attention_state_config_from_type(module.node_map["paged_attention_kv_cache"].type)
    shared = tuple((index * 41) % 256 for index in range(config.block_size))
    prompts = (tuple(range(5)), shared + tuple(range(19)), tuple(range(11)), shared + tuple(range(25, 50)))
    limits = (4, 6, 3, 5)
    reference = [_cpu_token_scan(module, weights, prompt, limit)
                 for prompt, limit in zip(prompts, limits, strict=True)]
    # Separate runs have dedicated KV storage and no scheduler or prefix cache.
    isolated = ArtifactBackend.load(artifact, device=acceptance_gpu, warmups=0, cuda_graph=False)
    try:
        single_user = TextGenerationEngine(isolated)
        expected = []
        for prompt, limit in zip(prompts, limits, strict=True):
            single_user.reset()
            expected.append(single_user.generate(prompt, max_new_tokens=limit).token_ids)
        assert expected == reference
        assert isolated.model.bucket_runtime("decode").captured_graph_count == 0
    finally:
        isolated.close()

    with load(artifact, device=acceptance_gpu) as runtime:
        engine = ContinuousBatchEngine(runtime, max_batched_tokens=64, chunk_size=chunk_size)
        envelope = _memory_envelope(runtime)
        # Populate one immutable full page, leaving the last prompt token for logits.
        engine.generate((*shared, 255), max_new_tokens=1)
        assert _memory_envelope(runtime) == envelope
        assert engine.num_cached_blocks == 1
        engine.buckets_used.clear()
        callbacks = [[] for _ in prompts]
        requests = [engine.submit(prompt, max_new_tokens=limit, on_token=callback.append)
                    for prompt, limit, callback in zip(prompts, limits, callbacks, strict=True)]
        schedule_step = engine.scheduler.schedule_step
        mixed = []
        actual_shapes = []

        def inspect_step():
            plan = schedule_step()
            if plan:
                qlens = tuple(b - a for a, b in zip(plan.query_start_loc, plan.query_start_loc[1:]))
                decode = any(engine.scheduler.running[request].generated_tokens for request in plan.request_ids)
                mixed.append(decode and any(q > 1 for q in qlens))
                actual_shapes.append((len(plan.input_ids), len(qlens), len(plan.logits_indices)))
            return plan

        run_into = runtime.run_into

        def inspect_tensors(*arguments, **kwargs):
            t, s, rows = actual_shapes[-1]
            ids, positions, indices, _, starts, lengths, slots, tables, logits, greedy = arguments
            assert ids.device == logits.device == torch.device("cuda:0")
            assert ids.shape == positions.shape == slots.shape == (t,)
            assert starts.shape == (s + 1,) and lengths.shape == (s,)
            assert tables.shape == (s, config.max_blocks_per_seq)
            assert indices.shape == greedy.shape == (rows,)
            assert logits.shape == (rows, module.metadata["vocab_size"])
            run_into(*arguments, **kwargs)
            assert _memory_envelope(runtime) == envelope

        monkeypatch.setattr(engine.scheduler, "schedule_step", inspect_step)
        monkeypatch.setattr(runtime, "run_into", inspect_tensors)
        results = engine.run_until_complete()
        assert [results[request].token_ids for request in requests] == expected
        assert [tuple(tokens) for tokens in callbacks] == expected
        assert results[requests[1]].metrics.cached_tokens == config.block_size
        assert results[requests[3]].metrics.cached_tokens == config.block_size
        assert engine.prefix_cache_hits >= 2
        assert engine.num_free_blocks + engine.num_cached_blocks == engine.total_blocks
        assert all(t <= chunk_size and 1 <= rows <= s <= t for t, s, rows in actual_shapes)
        assert {"decode", "2-16"} <= engine.buckets_used.keys()
        if chunk_size == 64:
            assert "17-64" in engine.buckets_used
        else:
            assert any(mixed)
            assert "17-64" not in engine.buckets_used
        engine.reset()
        assert engine.num_free_blocks == engine.total_blocks
        assert engine.num_cached_blocks == 0
