# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir
from flagmega.ir.schemas.states.paged_attention import (
    PagedAttentionStateConfig,
    paged_attention_state_config_from_type,
)


def test_dynamic_paged_state_round_trip():
    tokens = ir.DimVar("tokens", 2, 64)
    seqs = ir.DimVar("num_seqs", 1, 8)
    config = PagedAttentionStateConfig(
        2, 1, 16, block_size=8, num_blocks=24,
        max_batched_tokens=64, max_num_seqs=8, max_blocks_per_seq=10,
        tokens=tokens, num_seqs=seqs,
    )
    assert dict(config.ref_type.fields)["query_start_loc"].shape == (seqs + 1,)
    assert dict(config.ref_type.fields)["slot_mapping"].shape == (tokens,)
    assert paged_attention_state_config_from_type(config.ref_type) == config


def test_dsa_pool_round_trip(tmp_path):
    import torch

    from flagmega.abi.states.dsa_indexer import create_dsa_indexer_state
    from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig, dsa_indexer_state_config_from_type

    config = DsaIndexerStateConfig((1, 4), 8, 4, 3, paged=True, num_blocks=4, block_size=4,
                                   max_batched_tokens=6, max_num_seqs=3, max_blocks_per_seq=2)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    param = builder.var("state", config.ref_type)
    builder.function("main", (param,), (param,))
    module = ir.load_module(ir.emit_module(builder.build(entry="main"), tmp_path / "dsa.py"))
    ir.verify_module(module)
    assert dsa_indexer_state_config_from_type(module.node_map[param.id].type) == config

    def make(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype)

    state = create_dsa_indexer_state(config).bind_batch(
        query_start_loc=make([0, 1, 3]), seq_lens=make([2, 2]), slot_mapping=make([9, 4, -1], torch.int64),
        block_table=make([[2, -1], [1, -1]]),
    )
    data = torch.arange(27).reshape(3, 9).to(torch.bfloat16)
    state.append(data, layer_id=4, advance_sequence=True)
    torch.testing.assert_close(state.history(layer_id=4, sequence=0)[1], data[0])
    torch.testing.assert_close(state.history(layer_id=4, sequence=1)[0], data[1])
    assert torch.count_nonzero(state.history(layer_id=4, sequence=1)[1]) == 0
    assert state.seq_lens.tolist() == [2, 2]


ATTENTION_CONFIG = PagedAttentionStateConfig(
    2, 2, 16, block_size=8, num_blocks=24, max_num_seqs=8, max_batched_tokens=64, max_blocks_per_seq=10,
    tokens=ir.DimVar("tokens", 2, 64),
)
LOGITS_ROWS = ir.DimVar("logits_rows", 1, 8)
MIXED_BATCH = ((1, 12), (19, 0), (1, 64), (4, 5))
LAYOUT = ("seq", "head", "dim")


class RaggedAttention(ir.Module):
    config = ATTENTION_CONFIG

    def forward(self):
        config = self.config
        q = self.input("q", ir.tensor_type("bfloat16", (config.tokens, 4, config.head_dim)))
        kv = self.input("kv", ir.tensor_type("bfloat16", (config.tokens, 2, config.head_dim * 2)))
        positions = self.input("positions", ir.tensor_type("int32", (config.tokens,)))
        indices = self.input("indices", ir.tensor_type("int32", (LOGITS_ROWS,)))
        state_in = self.input("state", config.ref_type)
        layer0 = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
        layer1 = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 1)
        advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True)
        tables = ir.F.nn.rotary_embedding(positions=positions, head_dim=config.head_dim, theta=10000.0)
        cosine = ir.F.tensors.get_item(tables, index=0)
        sine = ir.F.tensors.get_item(tables, index=1)
        rotated = ir.F.nn.rope(q, cosine, sine)
        state = ir.F.nn.update_paged_attention_kv_cache_pair(kv, state_in, layer1, advance, layout=LAYOUT)
        # Exercise the single-field scatter on a different pool layer.
        key = ir.F.tensors.slice(kv, starts=(0,), ends=(config.head_dim,), axes=(2,))
        state = ir.F.nn.update_paged_attention_kv_cache(key, state, layer0, cache_kind="key", layout=LAYOUT)
        result = ir.F.nn.paged_attention(rotated, state, layer_id=layer1, layout=LAYOUT, scale=0.25, hidden_size=64)
        hidden = ir.F.tensors.reshape(result, (-1, 64))
        selected = ir.F.tensors.gather(hidden, indices, axis=0)
        self.function("main", (q, kv, positions, indices, state_in), (selected, result, cosine, sine))


def attention_batch(lengths, selected, *, device="cpu", seed=71):
    import torch

    from flagmega.abi.states.paged_attention import create_paged_attention_state

    config = ATTENTION_CONFIG
    def make(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device=device)

    generator = torch.Generator().manual_seed(seed)
    pool = create_paged_attention_state(config, device=device)
    pool.kv_caches.copy_(torch.randn(config.storage_shape, generator=generator).to(device=device, dtype=torch.bfloat16))
    starts, position, mapping, table, lengths_after = [0], [], [], [], []
    next_page = 0
    for chunk, past in lengths:
        total = chunk + past
        pages = (total + config.block_size - 1) // config.block_size
        row = list(range(next_page, next_page + pages))[::-1]
        next_page += pages
        # Exercise read-only slots in the multi-token chunks.
        mapping.extend(row[idx // config.block_size] * config.block_size + idx % config.block_size
                       if chunk == 1 or idx != total - 1 else -1 for idx in range(past, total))
        table.append(row + [-1] * (config.max_blocks_per_seq - pages))
        position.extend(range(past, total))
        lengths_after.append(total)
        starts.append(starts[-1] + chunk)
    tokens = starts[-1]
    q = torch.randn(tokens, 4, 16, generator=generator).to(device=device, dtype=torch.bfloat16)
    kv = torch.randn(tokens, 2, 32, generator=generator).to(device=device, dtype=torch.bfloat16)
    return dict(q=q, kv=kv, positions=make(position), indices=make([starts[s + 1] - 1 for s in selected]),
                state=pool.bind_batch(
                    query_start_loc=make(starts), seq_lens=make(lengths_after), slot_mapping=make(mapping, torch.int64),
                    block_table=make(table),
                ))


def attention_independent(module, arguments, evaluator):
    import torch

    from dataclasses import replace

    reference = RaggedAttention(dialect=module.dialect, stage=module.stage, entry=module.entry)
    reference.config = replace(ATTENTION_CONFIG, tokens=ir.DimVar("tokens", 1, 64))
    module = reference.build()
    state = arguments["state"]
    starts = state.query_start_loc.tolist()
    pieces = []
    for seq, (begin, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        single = replace(state.clone(), config=reference.config).bind_batch(
            query_start_loc=state.query_start_loc.new_tensor([0, end - begin]),
            seq_lens=state.seq_lens[seq:seq + 1], slot_mapping=state.slot_mapping[begin:end],
            block_table=state.block_table[seq:seq + 1],
        )
        inputs = {name: arguments[name][begin:end] for name in ("q", "kv", "positions")}
        inputs.update(state=single, indices=arguments["indices"].new_tensor([end - begin - 1]))
        # The evaluator executes the semantic graph at exact extents, including one-token chunks.
        pieces.append(evaluator.run(module, inputs)[1])
    return torch.cat(pieces)


def test_mixed_attention_evaluator(tmp_path):
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    module = RaggedAttention(dialect="high_level", stage="imported", entry="main").build()
    checkpoint = ir.emit_module(module, tmp_path / "imported.py")
    recovered = ir.load_module(checkpoint)
    ir.verify_module(recovered)
    assert recovered.semantic_hash == module.semantic_hash
    assert next(node for node in module.nodes if node.op == "nn.rotary_embedding").effect.is_pure
    evaluator = TorchEvaluator(DictWeightResolver({}))
    arguments = attention_batch(MIXED_BATCH, [0, 1, 3])
    untouched = arguments["state"].kv_caches.clone()
    independent = attention_independent(recovered, arguments, evaluator)
    selected, result, cosine, sine = evaluator.run(recovered, arguments)
    torch.testing.assert_close(result, independent, atol=0, rtol=0)
    torch.testing.assert_close(selected, independent.flatten(1)[arguments["indices"]], atol=0, rtol=0)
    assert cosine.shape == sine.shape == (25, 16)
    assert arguments["state"].seq_lens.tolist() == [13, 19, 65, 9]
    live = arguments["state"].slot_mapping
    touched = live[live >= 0] // ATTENTION_CONFIG.block_size
    unused = sorted(set(range(ATTENTION_CONFIG.num_blocks)) - set(touched.tolist()))
    pool = arguments["state"].kv_caches
    assert torch.equal(pool[unused], untouched[unused])
    assert torch.equal(pool[:, 0, 1], untouched[:, 0, 1])
    assert not torch.equal(pool[:, 0, 0], untouched[:, 0, 0])


def test_paged_batch_rejects_inconsistent_scheduler_metadata():
    import pytest

    from flagmega.errors import EvaluationError

    state = attention_batch(MIXED_BATCH, [0, 1, 3])["state"]
    fields = state.tensor_fields()
    del fields["kv_caches"]
    with pytest.raises(EvaluationError, match="cover the token batch"):
        state.bind_batch(**{**fields, "query_start_loc": state.query_start_loc.new_tensor([0, 1, 20, 21, 24])})
    duplicate = state.slot_mapping.clone()
    duplicate[0] = duplicate[1]
    with pytest.raises(EvaluationError, match="write slots must be distinct"):
        state.bind_batch(**{**fields, "slot_mapping": duplicate})
