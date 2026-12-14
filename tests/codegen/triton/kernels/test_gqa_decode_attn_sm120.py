# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega import ir as fm
from flagmega.targets.nvidia_sm120 import NvidiaSm120Machine

BENCHMARK = (
    Path(__file__).resolve().parents[4]
    / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/benchmark/kernels/bench_gqa_decode_attn.py"
)


def test_sm120_implementation_catalog():
    from flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata import SM120_GQA_DECODE_IMPLEMENTATION

    model = NvidiaSm120Machine().triton_implementation_model()
    impl = SM120_GQA_DECODE_IMPLEMENTATION
    assert model.implementation(impl.id) is impl
    assert impl.contract["architecture"] == "sm120"
    assert impl.facts["required_codegen_backend"] == "triton"
    assert impl.facts["internal_grid_barriers"] == 0
    assert impl.facts["program_kind"] == "ordinary"
    assert 256 % impl.parameters["block_n"] == 0


@pytest.mark.parametrize("rows", range(1, 7))
def test_gqa_type_and_causal_evaluation(rows):
    torch = pytest.importorskip("torch")
    from flagmega.ir import tensor_type
    from flagmega.ir.ops.nn.attention._paged_attention_state import PagedAttentionState, PagedAttentionStateConfig
    from flagmega.ir.ops.nn.attention.gqa_decode_attn import GqaDecodeAttention, operands_for_rows

    config = PagedAttentionStateConfig(1, 4, 256, block_size=256, num_blocks=2)
    state = PagedAttentionState(
        torch.zeros(config.storage_shape, dtype=torch.bfloat16),
        torch.zeros(2, dtype=torch.int32), torch.tensor([254], dtype=torch.int32),
        torch.tensor([-1], dtype=torch.int64), torch.tensor([[1, 0]], dtype=torch.int32), config,
    )
    operands = [SimpleNamespace(type=tensor_type(dtype, shape)) for dtype, shape in operands_for_rows(rows).values()]
    operands.append(SimpleNamespace(type=config.ref_type))
    assert GqaDecodeAttention.infer_type(operands, {}).fields[0] == operands[0].type

    query = torch.zeros((rows, 24, 256), dtype=torch.bfloat16)
    key = torch.zeros((rows, 4, 256), dtype=torch.bfloat16)
    value = torch.arange(1, rows + 1).to(torch.bfloat16)[:, None, None].expand_as(key)
    weight = torch.ones(256)
    rope = torch.ones((rows, 1, 64))
    output, updated = GqaDecodeAttention.evaluate(
        SimpleNamespace(attrs={}), (query, query, key, value, weight, weight, rope, rope, state, 0, True),
        SimpleNamespace(torch=torch),
    )
    tokens = torch.arange(1, rows + 1, dtype=torch.float32)
    expected = ((tokens.cumsum(0) / (254 + tokens)).to(torch.bfloat16) * 0.5)
    torch.testing.assert_close(output, expected[:, None, None].expand_as(query), rtol=0, atol=0)
    torch.testing.assert_close(updated.gather(layer_id=0, length=254 + rows)[1][-rows:], value)
    assert updated.seq_lens.tolist() == [254 + rows]
    assert updated.slot_mapping.tolist() == [254]
    assert updated.query_start_loc.tolist() == [0, rows]


def _attention_graph(rows, *, q=24, kv=4, d=256, rotary=64, block_size=256, probability_rounding="normalized"):
    from flagmega.ir.ops.nn.attention._paged_attention_state import PagedAttentionStateConfig
    from flagmega.ir.ops.nn.attention.gqa_decode_attn import operands_for_rows

    class Graph(fm.Module):
        def forward(self):
            query, gate, key, value, qw, kw, cos, sin = operands = tuple(
                self.input(name, fm.tensor_type(dtype, shape))
                for name, (dtype, shape) in operands_for_rows(
                    rows, num_q_heads=q, num_kv_heads=kv, head_dim=d, rotary_dim=rotary,
                ).items()
            )
            config = PagedAttentionStateConfig(1, kv, d, block_size=block_size, num_blocks=4)
            state = self.input("state", config.ref_type)
            layer = self.input("layer_id", fm.tensor_type("int32", ()))
            bool_type = fm.tensor_type("bool", ())
            advance = self.input("advance", bool_type)
            no_advance = fm.F.builtin.scalar_const(bool_type, False)
            bias = fm.F.builtin.splat_const(fm.tensor_type("float32", (d,)), 0.0)
            layout = ("seq", "head", "dim")

            def prepare(x, weight):
                stats = fm.F.nn.norm_stats(x, axis=-1, use_mean=False)
                norm = fm.F.nn.norm_apply(
                    x, stats, weight, bias, axis=-1, epsilon=9.999999974752427e-07,
                    use_mean=False, round_before_scale=False, output_dtype="bfloat16",
                )
                rope = fm.F.nn.rope(norm, cos, sin, rotary_dim=rotary)
                return fm.F.tensors.pack(rope, lanes=(8,), axis=-1)

            q_pack, k_pack = prepare(query, qw), prepare(key, kw)
            v_pack = fm.F.tensors.pack(value, lanes=(8,), axis=-1)
            state_k = fm.F.nn.update_paged_attention_kv_cache(
                k_pack, state, layer, no_advance, cache_kind="key", layout=layout,
            )
            state_kv = fm.F.nn.update_paged_attention_kv_cache(
                v_pack, state_k, layer, advance, cache_kind="value", layout=layout,
            )
            attended = fm.F.nn.paged_attention(
                q_pack, state_kv, layer, scale=d ** -0.5, layout=layout, hidden_size=q * d,
                probability_rounding=probability_rounding,
            )
            output = fm.F.math.mul(fm.F.tensors.unpack(attended, axis=-1), fm.F.math.sigmoid(gate), name="gated")
            self.function("main", (*operands, state, layer, advance), (output, state_kv))

    return Graph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"model_type": "qwen3_5", "scope": "text-decoder", "mode": "decode-1",
                  "hidden_size": 5120, "tokens_per_call": rows},
    ).build()


@pytest.mark.parametrize(("rows", "rounding"), [
    (4, "normalized"),
    (1, "normalized"),
    (4, "online_bf16"),
])
def test_generalized_gqa_fusion_respects_probability_rounding(rows, rounding):
    from flagmega.passes.graph.attention.fuse_sm120_gqa_decode import fuse_sm120_gqa_decode

    original = _attention_graph(rows, q=16, kv=2, d=64, rotary=32, probability_rounding=rounding)
    module = fuse_sm120_gqa_decode(original)
    fm.verify_module(module)
    assert module == original


@pytest.mark.parametrize("rows", [1, 2])
def test_gqa_fusion_preserves_rounding_with_nonlegacy_page_size(rows):
    from flagmega.passes.graph.attention.fuse_sm120_gqa_decode import fuse_sm120_gqa_decode

    original = _attention_graph(rows, block_size=128, probability_rounding="normalized")
    module = fuse_sm120_gqa_decode(original)
    fm.verify_module(module)
    assert module == original


@pytest.mark.parametrize("rows", range(1, 7))
def test_sm120_gqa_fusion_and_selection(rows):
    from flagmega.codegen.triton.candidates.core import TritonCandidateContext
    from flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata import (
        MULTIROW_CONFIGS,
        GqaDecodeCandidateProvider,
    )
    from flagmega.passes.graph.attention.fuse_sm120_gqa_decode import fuse_sm120_gqa_decode

    module = fuse_sm120_gqa_decode(_attention_graph(rows))
    fm.verify_module(module)
    fused = module.node_map["gated.gqa"]
    assert fused.op == "nn.gqa_decode_attn"
    assert not any(node.op.startswith("nn.update_paged_attention_kv_cache") for node in module.nodes)
    model = NvidiaSm120Machine().triton_implementation_model()
    context = TritonCandidateContext(module, None, {}, {}, {}, frozenset(), False, model)
    proposal = GqaDecodeCandidateProvider().propose(fused, context)
    base = "tir.gqa_decode_attn.sm120_fused"
    assert proposal.default_candidate == (base if rows == 1 else base + "_m")
    if rows > 1:
        candidate, = proposal.candidates
        assert candidate.parameters["block_n"] == MULTIROW_CONFIGS[rows].block_n


@pytest.fixture(scope="module")
def benchmark():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 GPU")
    spec = importlib.util.spec_from_file_location("bench_gqa_decode_attn", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.gpu
def test_fused_parity_paging_and_spills(benchmark):
    benchmark.numerical_gates(benchmark.DEFAULT_CONFIG, layers=2)


@pytest.mark.gpu
def test_two_launch_parity_paging_and_spills(benchmark):
    from dataclasses import replace

    config = replace(benchmark.DEFAULT_CONFIG, variant="2launch")
    benchmark.numerical_gates(config, layers=2)


@pytest.fixture(scope="module")
def multirow_benchmark(benchmark):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(BENCHMARK.parent))
        import bench_gqa_decode_attn_m6

    return bench_gqa_decode_attn_m6


@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(2, 7))
def test_multirow_parity_paging_and_resources(multirow_benchmark, rows):
    bench = multirow_benchmark
    config = bench.MULTIROW_DEFAULT_CONFIGS[rows]
    bench.gate_rows(rows, config, positions=(0, 96, 254, 300))
