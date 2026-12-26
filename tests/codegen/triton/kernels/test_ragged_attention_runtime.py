# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import redirect_stderr, redirect_stdout
import io
import json

import pytest

from flagmega import cli as flagmega_cli
from flagmega import ir
from tests.ir.ops.nn.test_ragged_gdn_dynamic import GDN_BATCH, SLOTS, RaggedGdn, gdn_batch, gdn_independent
from tests.ir.ops.nn.test_ragged_paged_attention_dynamic import (
    MIXED_BATCH,
    RaggedAttention,
    attention_batch,
    attention_independent,
)


def cli(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())
    return json.loads(out.getvalue())


@pytest.fixture(scope="module", params=[RaggedAttention, RaggedGdn], ids=["attention", "gdn"])
def ragged_artifact(request, tmp_path_factory):
    model = request.param
    work = tmp_path_factory.mktemp(model.__name__)
    module = model(dialect="high_level", stage="imported", entry="main").build()
    checkpoint = ir.emit_module(module, work / "imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = work / "artifact"
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    return model, module, artifact


def test_ragged_artifact_dynamic_abi(ragged_artifact):
    model, _, artifact = ragged_artifact
    manifest = json.loads((artifact / "artifact.json").read_text())
    source = (artifact / "generated_kernels.py").read_text()
    symbols = ("tokens", "num_seqs", "logits_rows") if model is RaggedAttention else ("tokens", "num_seqs")
    for symbol in symbols:
        assert f"dim_{symbol}" in source
        assert f"dim_{symbol}: tl.constexpr" not in source
    codegen = manifest["codegen"]
    assert any(kernel.get("dynamic_grid_expressions") for kernel in codegen["kernels"])


@pytest.mark.gpu
def test_ragged_runtime_shapes(ragged_artifact):
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires cuda:0 with compute capability 12.0")
    model, module, artifact = ragged_artifact
    evaluator = TorchEvaluator(DictWeightResolver({}))
    runtime = load(artifact, device="cuda:0")
    compiled = None
    try:
        for batch in range(2):
            if model is RaggedAttention:
                lengths, selected = (MIXED_BATCH, [0, 1, 3]) if batch == 0 else (((1, 9), (5, 3)), [0, 1])
                reference = attention_batch(lengths, selected)
                actual = attention_batch(lengths, selected, device="cuda:0")
                cache_before = actual["state"].kv_caches.cpu()
                slots = actual["state"].slot_mapping.cpu()
                blocks = slots[slots >= 0] // actual["state"].config.block_size
                untouched = sorted(set(range(actual["state"].config.num_blocks)) - set(blocks.tolist()))
                independent = attention_independent(module, reference, evaluator)
                expected = evaluator.run(module, reference)
                torch.testing.assert_close(expected[1], independent, atol=0, rtol=0)
                pools = ("kv_caches", "seq_lens", "slot_mapping", "query_start_loc", "block_table")
            else:
                lengths, slots = (GDN_BATCH, SLOTS) if batch == 0 else ((1, 5), (6, 3))
                reference = gdn_batch(lengths, slots)
                actual = gdn_batch(lengths, slots, device="cuda:0")
                recurrent_before = actual["state"].recurrent.cpu()
                inactive = sorted(set(range(actual["state"].config.max_state_slots)) - set(slots))
                independent, independent_state = gdn_independent(module, reference, evaluator)
                expected = evaluator.run(module, reference)
                torch.testing.assert_close(expected, independent, atol=0, rtol=0)
                torch.testing.assert_close(reference["state"].recurrent, independent_state.recurrent, atol=0, rtol=0)
                pools = ("convolution", "recurrent", "state_slots", "query_start_loc")
            outputs = runtime.run(*runtime.bind_inputs(actual))
            torch.cuda.synchronize()
            for value, target in zip(outputs, expected, strict=True):
                assert value.shape == target.shape
                assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
                torch.testing.assert_close(value.cpu(), target)
            for pool in pools:
                value = getattr(actual["state"], pool).cpu()
                target = getattr(reference["state"], pool)
                if pool == "recurrent":
                    torch.testing.assert_close(value, target, atol=2e-6, rtol=2e-5)
                else:
                    torch.testing.assert_close(value, target, atol=0, rtol=0)
            if model is RaggedAttention:
                assert torch.equal(actual["state"].kv_caches[untouched].cpu(), cache_before[untouched])
            else:
                recurrent = actual["state"].recurrent.cpu()
                assert torch.equal(recurrent[:, inactive], recurrent_before[:, inactive])
                assert torch.equal(recurrent[0], recurrent_before[0])
            caches = tuple(tuple(kernel.device_caches[0][0].values()) for kernel in runtime.kernels)
            assert all(len(entries) == 1 for entries in caches)
            if compiled is None:
                compiled = caches
            else:
                assert all(after[0] is before[0] for after, before in zip(caches, compiled, strict=True))
            assert runtime.prepare_count == 1
    finally:
        runtime.close()


def test_singleton_constant_gather_folds(tmp_path):
    class SingletonGather(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("bfloat16", (1, 16)))
            index = ir.F.builtin.splat_const(ir.tensor_type("int32", (1,)), 0)
            result = ir.F.tensors.gather(value, index, axis=0)
            self.function("main", (value,), (result,))

    source = SingletonGather(dialect="high_level", stage="imported", entry="main").build()
    checkpoint = ir.emit_module(source, tmp_path / "imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    decomposed = tmp_path / "decomposed"
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120",
        "--stop-after", "decompose-gdn", "--output", decomposed)
    final = decomposed / "ir" / "final.py"
    cli("verify", final, "--expect-stage", "decomposed", "--expect-dialect", "high_level")
    module = ir.load_module(final)
    assert not any(node.op == "tensors.gather" for node in module.nodes)
    function = module.function_map[module.entry]
    assert function.parameters == function.outputs
