# SPDX-License-Identifier: Apache-2.0
"""R38-compatible GGUF. Run FlagMega directly without a ggml runtime."""
from pathlib import Path

import pytest

pytest.importorskip("gguf")
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.ir import verify_module
from flagmega.passes.core.shape_bucket import refine_shape_bucket
from tests.integration.qwen4.gguf_fixture import build_split_checkpoint


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    import sys

    example = str(Path(__file__).parents[2] / "examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16")
    added = example not in sys.path
    if added:
        sys.path.insert(0, example)
    try:
        shards, _, _ = build_split_checkpoint(
            tmp_path_factory.mktemp("qwen4_w4a16"), random_seed=21, w4a16=True, stem="Qwen4-W4A16",
        )
        yield Qwen4MoeImporter(shards[0], enable_prefill=True)
    finally:
        if added and example in sys.path:
            sys.path.remove(example)


def test_native_buckets(native):
    module = native.import_module()
    for name in ("decode", "prefill"):
        graph = verify_module(refine_shape_bucket(module, bucket=name))
        assert graph.node_map["input_ids"].type.shape[0].is_fixed == (name == "decode")
        assert graph.node_map["ple_rows_0"].type.shape[0] == graph.node_map["input_ids"].type.shape[0]
        assert graph.node_map["logits"].type.shape[0].fixed_value == 1
        assert any(n.op == "nn.sparse_experts_gate_up" and n.attrs["weight_encoding"] == "Q4_0" for n in graph.nodes)


@pytest.mark.parametrize("chunk", [2, 4, 6, 9])
def test_prefill_then_decode(native, chunk):
    torch = pytest.importorskip("torch")
    from flagmega.serving.engine import TextGenerationEngine
    from qwen4_w4a16 import Qwen4W4Backend

    b = Qwen4W4Backend(native.checkpoint.path, device="cpu", chunk=chunk, capacity=64)
    tokens = [13, 2, 0, 33, 42, 7, 16, 17, 8]
    try:
        reference = []
        for t in tokens:
            b.append(t)
            reference.append(b.logits.clone())
        greedy = []
        for _ in range(4):
            greedy.append(b.sample())
            b.append(greedy[-1])
        keys = {key: id(weight) for key, weight in b.weights.bank.items()}
        b.reset()
        for start in range(0, len(tokens), chunk):
            b.prefill(tokens[start:start + chunk])
            assert b.length == min(start + chunk, len(tokens))
            assert [s.sequence_length for s in b.states[1:]] == [b.length, b.length]
            assert b.history == tokens[b.length - 2:b.length]
            torch.testing.assert_close(b.logits, reference[b.length - 1], rtol=0.01, atol=.003)
        engine = TextGenerationEngine(b)
        engine.reset()
        result = engine.generate(tokens, max_new_tokens=4, ignore_eos=True)
        assert list(result.token_ids) == greedy
        assert b.chunk_lengths == [len(tokens[i:i + chunk]) for i in range(0, len(tokens), chunk)]
        assert b.length == len(tokens) + 3
        assert keys == {key: id(weight) for key, weight in b.weights.bank.items()}
        assert engine.generate(tokens, max_new_tokens=4, ignore_eos=True).token_ids == result.token_ids
        engine.reset()
        early = TextGenerationEngine(b, eos_token_ids=[greedy[0]]).generate(tokens, max_new_tokens=4)
        assert early.finish_reason == "eos" and early.token_ids == (greedy[0],)
    finally:
        b.close()


def test_bounds_and_reset(native):
    from qwen4_w4a16 import Qwen4W4Backend

    b = Qwen4W4Backend(native.checkpoint.path, device="cpu", chunk=4, capacity=5)
    try:
        for bad in ([], [False], [-1], [b.vocab_size], [0] * 6):
            with pytest.raises(ValueError):
                b.prefill(bad)
            assert b.length == 0
        b.prefill([1, 2, 3, 4, 5])
        with pytest.raises(ValueError):
            b.append(6)
        assert b.length == 5 and b.history == [4, 5]
        b.reset()
        assert b.history == [0, 0] and b.logits is None
        assert not any(s.sequence_length for s in b.states[1:])
    finally:
        b.close()


def test_reject_incompatible_banks(tmp_path):
    from flagmega.errors import ImporterError

    shards, _, _ = build_split_checkpoint(tmp_path, random_seed=21, mixed_k32=True)
    with pytest.raises(ImporterError, match="BF16 token embeddings"):
        Qwen4MoeImporter(shards[0], enable_prefill=True)


def test_artifact_ngram_rows(native, tmp_path):
    torch = pytest.importorskip("torch")
    from flagmega.artifacts.host_staging import pack_host_staging
    from flagmega.importer.models.qwen4_moe.ple_staging import PleHostTable
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    descriptor, _ = pack_host_staging(native.import_module(), native.checkpoint, tmp_path)
    sources = [tmp_path / s["path"] for s in descriptor["sources"]]
    table = ArtifactHostLookupTable(sources, descriptor["tables"][0], eos=0, heads_per_ngram=1)
    raw = PleHostTable(native.checkpoint, native.config, native.model_prefix, 0)
    try:
        tokens = [2, 5, 7, 9, 0, 13, 9, 4, 2, 11]
        history = [0, 0]
        batch = torch.empty(len(tokens), native.config.ple_embed_dim, dtype=torch.bfloat16)
        table.gather_batch_into(torch.tensor(tokens), history, batch)
        for token, actual in zip(tokens, batch, strict=True):
            assert torch.equal(actual, raw.gather(token, history).flatten())
            history = [history[1], token]
        assert batch.count_nonzero() > 0
    finally:
        table.close()
        raw.close()


@pytest.mark.parametrize(("length", "limits"), [(257, (64, 127)), (513, (512, 127))])
def test_cross_page_and_single_token_tail(native, length, limits):
    torch = pytest.importorskip("torch")
    from qwen4_w4a16 import Qwen4W4Backend

    from flagmega.serving.engine import TextGenerationEngine

    tokens = [(i * 31 + 1) % 256 for i in range(length)]
    runs = []
    for chunk in limits:
        b = Qwen4W4Backend(native.checkpoint.path, device="cpu", chunk=chunk, capacity=length + 4)
        try:
            result = TextGenerationEngine(b).generate(tokens, max_new_tokens=4, ignore_eos=True)
            assert all(state.sequence_length == length + 3 for state in b.states[1:])
            assert b.chunk_lengths[-1] == length % chunk
            runs.append((result.token_ids, b.logits.clone()))
        finally:
            b.close()
    assert runs[0][0] == runs[1][0]
    torch.testing.assert_close(runs[0][1], runs[1][1], rtol=.01, atol=.003)


@pytest.mark.full_model
def test_dual_bucket_gguf_public_cli(native, tmp_path, monkeypatch):
    import io
    import json
    from contextlib import redirect_stderr, redirect_stdout

    from flagmega import cli as flagmega_cli

    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "0")
    monkeypatch.setenv("FLAGMEGA_QWEN4_MAX_CONTEXT", "5120")
    checkpoint = native.checkpoint.path
    output = tmp_path / "imported.py"
    artifact = tmp_path / "artifact"

    def cli(*args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = flagmega_cli.main([*map(str, args), "--json"])
        assert rc == 0, out.getvalue() + err.getvalue()
        payload = json.loads(out.getvalue())
        assert payload["ok"] and payload["schema"] == "flagmega.cli/v1"
        return payload

    imported = cli("import", "--model", checkpoint, "--full-model", "--buckets", "1,2-2048", "--output", output)
    verified = cli("verify", output, "--expect-stage", "imported", "--expect-dialect", "high_level")
    assert verified["input_semantic_hash"] == imported["output_semantic_hash"]
    cli(
        "compile", "--input", output, "--checkpoint", checkpoint, "--target", "iluvatar-mr100",
        "--placement", "x=1/b", "--codegen-backend", "triton", "--emit-executable", "--no-rdata-cache",
        "--output", artifact,
    )
    verified_artifact = cli("artifact", "verify", artifact)["artifact"]
    assert verified_artifact["target"] == "iluvatar-mr100"
    for bucket in ("decode", "prefill"):
        cli("verify", artifact / "buckets" / bucket / "ir" / "final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
