# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared sparse-attention selection of a block of prefill rows (opt-in, not exact)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flagmega.codegen.cpp.platforms.amd.package import configure_amd_entry
from flagmega.errors import CodegenError, ImporterError, IRSchemaError
from flagmega.evaluator.providers.nn import attention as attention_eval
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer

ATTRS = dict(compress_ratio=4, token_budget=2048, rotary_dim=64, theta=10000.0, epsilon=1e-6)


def test_query_block_defaults_to_per_row_selection_and_stays_out_of_the_ir():
    attrs = QsaIndexer.normalize_attrs(dict(ATTRS))
    assert attrs["query_block"] == 1
    assert "query_block" not in QsaIndexer.ir_attrs(attrs)
    shared = QsaIndexer.normalize_attrs(dict(ATTRS, query_block=32))
    assert QsaIndexer.ir_attrs(shared)["query_block"] == 32


@pytest.mark.parametrize("value", [0, -4, 2.0, "32"])
def test_query_block_must_be_a_positive_integer(value):
    with pytest.raises(IRSchemaError, match="query_block"):
        QsaIndexer.normalize_attrs(dict(ATTRS, query_block=value))


def _rows(monkeypatch, block, rows, base):
    calls = []

    def select(torch_module, query, state, layer, norm, attrs, length, *, rank_length=None):
        calls.append((query.clone(), length, rank_length))
        return torch.zeros((1, 4), dtype=torch.int32)

    monkeypatch.setattr(attention_eval, "_evaluate_qsa_row", select)
    node = SimpleNamespace(attrs=dict(ATTRS, query_block=block))
    state = SimpleNamespace(slot_mapping=torch.tensor([base]))
    query = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
    attention_eval.evaluate_qsa_indexer(QsaIndexer, node, (query, state, None, None), SimpleNamespace(torch=torch))
    return query, calls


def test_rows_of_a_block_rank_their_mean_query_against_the_last_rows_groups(monkeypatch):
    query, calls = _rows(monkeypatch, block=4, rows=8, base=100)
    assert len(calls) == 8
    for row, (pooled, length, rank_length) in enumerate(calls):
        first = row // 4 * 4
        mean = query[first].clone()
        for other in range(first + 1, first + 4):
            mean = mean + query[other]
        assert torch.equal(pooled, mean * 0.25)
        assert length == 100 + row + 1
        assert rank_length == 100 + first + 4


def test_per_row_selection_is_unchanged_by_default(monkeypatch):
    query, calls = _rows(monkeypatch, block=1, rows=3, base=7)
    assert [(length, rank) for _, length, rank in calls] == [(8, None), (9, None), (10, None)]
    assert all(torch.equal(pooled, query[row]) for row, (pooled, _, _) in enumerate(calls))


@pytest.mark.parametrize("block, tokens", [(0, 4096), (3, 4096), (32, 40), ("32", 4096)])
def test_importer_needs_a_block_that_divides_the_chunk(block, tokens):
    with pytest.raises(ImporterError, match="qsa_query_block"):
        Qwen4MoeImporter(None, num_tokens=tokens, qsa_query_block=block)


@pytest.mark.parametrize("selection_order", ["score", "index"])
def test_shared_select_masks_groups_past_each_rows_own_complete_groups_and_keeps_tail(selection_order):
    ratio, budget, dim = 4, 8, 8
    attrs = dict(compress_ratio=ratio, token_budget=budget, rotary_dim=4, theta=10000.0, epsilon=1e-6,
                 selection_order=selection_order, query_block=4)
    node = SimpleNamespace(attrs=attrs)
    keys = torch.zeros((16, 1, dim), dtype=torch.bfloat16)
    keys[0:4, 0, 4] = 1.0
    keys[4:8, 0, 5] = 1.0
    keys[8:12, 0, 6] = 1.0
    keys[12:16, 0, 7] = 1.0

    class _FakeState:
        slot_mapping = torch.tensor([12], dtype=torch.int32)

        def gather(self, *, layer_id, length):
            assert layer_id == 0
            return keys[:length, 0, :], None

    query = torch.zeros((4, 1, dim), dtype=torch.bfloat16)
    query[:, 0, 4] = 1.0
    query[:, 0, 5] = 2.0
    query[:, 0, 7] = 4.0
    norm = torch.zeros((dim,), dtype=torch.bfloat16)

    out = attention_eval.evaluate_qsa_indexer(
        QsaIndexer, node, (query, _FakeState(), torch.tensor(0, dtype=torch.int32), norm),
        SimpleNamespace(torch=torch),
    )
    assert out.shape == (4, budget + ratio - 1)
    expected_full = [4, 5, 6, 7, 12, 13, 14, 15] if selection_order == "index" else [12, 13, 14, 15, 4, 5, 6, 7]
    expected_masked = [4, 5, 6, 7, -1, -1, -1, -1] if selection_order == "index" else [-1, -1, -1, -1, 4, 5, 6, 7]
    assert out[0, :budget].tolist() == expected_masked
    assert out[0, budget:].tolist() == [12, -1, -1]
    assert out[1, :budget].tolist() == expected_masked
    assert out[1, budget:].tolist() == [12, 13, -1]
    assert out[2, :budget].tolist() == expected_masked
    assert out[2, budget:].tolist() == [12, 13, 14]
    assert out[3, :budget].tolist() == expected_full
    assert out[3, budget:].tolist() == [-1, -1, -1]


def _amd_qsa_descriptor(*, tokens: int, blocks: int, query_block: int = 1) -> dict[str, object]:
    call = {
        "symbol": "qsa_call", "family": "qsa_indexer", "variant": "decode",
        "dim": 128, "rotary_half": 32, "page_size": 16, "ratio": 4,
        "budget": 2048, "can_rank": True, "tokens": tokens, "group_tile": 4096,
    }
    if query_block != 1:
        call["query_block"] = query_block
    return {
        "grid_total_blocks": blocks,
        "warps": 4,
        "block_threads": 128,
        "launch_scratch": {"nbytes": 256},
        "render_calls": [call],
        "device_functions": [],
    }


def test_amd_entry_accepts_whole_block_chunk_and_rejects_invalid_shared_selection():
    valid = _amd_qsa_descriptor(tokens=64, blocks=16, query_block=32)
    configure_amd_entry(valid)
    assert "cpp_prepared_offset" in valid["render_calls"][0]
    assert "cpp_row_keys_offset" in valid["render_calls"][0]

    default_decode = _amd_qsa_descriptor(tokens=1, blocks=16, query_block=1)
    configure_amd_entry(default_decode)
    assert "cpp_prepared_offset" not in default_decode["render_calls"][0]

    for kwargs in (
        dict(tokens=8, blocks=16, query_block=4),
        dict(tokens=64, blocks=1, query_block=32),
        dict(tokens=64, blocks=16, query_block=12),
    ):
        with pytest.raises(CodegenError, match="shared QSA"):
            configure_amd_entry(_amd_qsa_descriptor(**kwargs))


def test_gdn_deferred_updates_memory_effect_and_op_verifier_guards():
    from flagmega.ir.core.memory_effect import MemoryEffect
    from flagmega.ir.core.model import RefType, tensor_type
    from flagmega.ir.ops.nn.moe.routed_bank_down import RoutedBankDown
    from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import GatedDeltaNetRecurrentCore
    from flagmega.ir.schemas.states.gdn import GDN_UPDATES_REF

    updates_ref = RefType(GDN_UPDATES_REF, (("recurrent", tensor_type("float32", (1, 4, 32, 260))),))
    eff = GatedDeltaNetRecurrentCore.input_memory_effect(GatedDeltaNetRecurrentCore.state_out, updates_ref)
    assert eff == MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE)

    with pytest.raises(IRSchemaError, match="group_rows"):
        RoutedBankDown.normalize_attrs({
            "weight_encoding": "Q4_0X8",
            "activation_quantization": "fp16_operands",
            "output_dtype": "float32",
            "group_rows": -1,
        })


def test_non_amd_qsa_indexer_rejects_multi_token_decode_and_query_block():
    from flagmega.codegen.triton.renderers.attention.indexer import _qsa_indexer_call

    def _raw(variant: str, tokens: int, query_block: int = 1):
        abi = lambda shape: {
            "logical_shape": shape,
            "local_capacity_shape": shape,
            "scalar_storage_strides": [1] * len(shape),
            "scalar_lane_count": 1,
            "storage": "workspace",
            "byte_offset": 0,
            "scalar_dtype": "float32",
            "scalar_itemsize": 4,
            "address_cast": False,
        }
        return {
            "variant": variant,
            "platform": "nvidia",
            "parameters": {"groups_per_tile": 64},
            "semantic_attrs": {
                "compress_ratio": 4,
                "token_budget": 128,
                "rotary_dim": 64,
                "theta": 10000.0,
                "query_block": query_block,
            },
            "inputs": [
                {"formal": "query", "buffers": [{"runtime_argument": "q", "abi": abi([tokens, 4, 128])}]},
                {"formal": "key_norm", "buffers": [{"runtime_argument": "kn", "abi": abi([128])}]},
                {"formal": "state", "buffers": [
                    {"runtime_argument": "st0", "abi": abi([8, 1, 2, 64, 1, 128])},
                    {"runtime_argument": "st1", "abi": abi([1])},
                    {"runtime_argument": "st2", "abi": abi([1])},
                    {"runtime_argument": "st3", "abi": abi([1])},
                    {"runtime_argument": "st4", "abi": abi([8])},
                ]},
                {"formal": "layer_id", "buffers": [{"runtime_argument": "lid", "abi": abi([])}], "scalar_value": 0},
            ],
            "outputs": [{"formal": "result", "buffers": [{"runtime_argument": "out", "abi": abi([tokens, 131])}]}],
            "workspaces": [{"name": "rank_keys", "abi": abi([512])}],
        }

    with pytest.raises(CodegenError, match="single-token decode"):
        _qsa_indexer_call(_raw("decode", tokens=4, query_block=1))
    with pytest.raises(CodegenError, match="query_block > 1"):
        _qsa_indexer_call(_raw("sm120_prefill", tokens=64, query_block=16))
