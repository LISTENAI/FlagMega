# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.evaluator import PagedAttentionStateConfig
from flagmega.passes.tir.fusion.fuse_distributed_ops import fuse_distributed_ops


class CacheFront(ir.Module):
    def __init__(self, *, observe_key=False, expose_partial=False, advance_key=False):
        super().__init__(dialect="high_level", stage="frozen_constants", entry="main")
        self.observe_key = observe_key
        self.expose_partial = expose_partial
        self.advance_key = advance_key

    def forward(self):
        f = ir.F
        mesh = ir.Placement((2, 2), "yx", "bb")
        broadcast = ir.SBP.broadcast()
        split = ir.SBP.split_contiguous((0,), granularity=4)
        bfloat16 = ir.vector_type("bfloat16", (4,))
        float32 = ir.vector_type("float32", (4,))
        logical = ir.TupleType(tuple(
            ir.DistributedType(ir.tensor_type(bfloat16, (1, width)), (broadcast, split), mesh)
            for width in (16, 8, 8)
        ))
        partial = ir.TupleType(tuple(
            ir.DistributedType(
                ir.tensor_type(float32, (1, width)), (broadcast, ir.SBP.split_contiguous((1,), granularity=4)),
                mesh, partial=ir.SBP.partial((0,)),
            )
            for width in (16, 8, 8)
        ))
        packed = self.input("partials", partial, id="partials")
        table_type = ir.DistributedType(ir.tensor_type(ir.vector_type("float32", (2, 4)), (1, 1, 2)),
                                        (broadcast,) * 3, mesh)
        cos = self.input("cos", table_type, id="cos")
        sin = self.input("sin", table_type, id="sin")
        state = self.input("state", PagedAttentionStateConfig(1, 2, 16, lanes=4).ref_type, id="state")
        layer = f.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
        no_advance = f.builtin.scalar_const(ir.tensor_type("bool", ()), self.advance_key)
        complete = f.ftt.packed_qkv_parallel_linear_combine(packed, logical, name="combine")
        q, k, v = (f.tensors.reshape(f.tensors.get_item(complete, i), shape=(1, heads, 4))
                   for i, heads in enumerate((4, 2, 2)))
        q = f.ftt.vectorized_rope(q, cos, sin, name="query")
        k = f.ftt.vectorized_rope(k, cos, sin, name="key")
        key_state = f.nn.update_paged_attention_kv_cache(
            k, state, layer, no_advance, cache_kind="key", layout=("seq", "head", "dim"),
        )
        result = f.nn.update_paged_attention_kv_cache(
            v, key_state, layer, no_advance, cache_kind="value", layout=("seq", "head", "dim"),
        )
        exports = (q, result)
        if self.observe_key:
            exports += (key_state,)
        if self.expose_partial:
            exports += (complete,)
        self.function("main", (packed, cos, sin, state), exports)


def test_fuses_fp32_partials_with_rope_and_both_cache_writes():
    before = CacheFront().build()
    after = fuse_distributed_ops(before, fuse_qkv_cache_front=True)
    front, = [node for node in after.nodes if node.op == "ftt.packed_qkv_cache_front"]
    assert front.inputs[:4] == ("partials", "cos", "sin", "state")
    assert front.attrs["materialized_qkv_type"] == before.node_map["combine"].type
    assert after.node_map["query"].inputs == (front.id,)
    assert after.node_map["query"].type == before.node_map["query"].type
    assert not any(node.op == "nn.update_paged_attention_kv_cache" for node in after.nodes)


@pytest.mark.parametrize("option", ("observe_key", "expose_partial", "advance_key"))
def test_preserves_independently_observable_boundaries(option):
    module = CacheFront(**{option: True}).build()
    after = fuse_distributed_ops(module, fuse_qkv_cache_front=True)
    assert not any(node.op == "ftt.packed_qkv_cache_front" for node in after.nodes)


def test_hopper_rms_qkv_uses_a_distinct_staged_activation_contract():
    from flagmega.targets import NvidiaSm90Target

    model = NvidiaSm90Target().triton_implementation_model
    direct = model.implementation("tir.qkv_parallel_linear.packed_partial_gemv_tma_bk128_c4")
    staged = model.implementation("tir.qkv_parallel_linear.rms_packed_gemv_tma_bk128_c4")
    assert direct.parameters["direct_lhs"] is True
    assert staged.parameters["direct_lhs"] is False
    assert staged.parameters["stage_rms"] is True
    assert staged.transfer_pipeline.capacity == 4
    rhs, lhs = staged.shared_workspaces
    assert rhs.name == "rhs_stage"
    assert lhs.name == "lhs_stage"
    assert lhs.type.shape[-1].fixed_value == staged.contract["required_local_reduction_extent"]
    assert staged.transfer_pipeline.consumer_shared_workspace_indices == (1,)


def test_cache_front_hoists_rotary_tables_and_guards_the_advance_barrier():
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    partial = dict(
        storage="partial", owner="qkv_member", owner_stride=64, offset="qkv_pair",
        member="qkv_member", member_count=8, tree_depth=3, materialized_dtype="tl.bfloat16",
    )
    piece = dict(
        load=partial, partner=partial, active="True", dimension="qkv_pair",
        destination="query", offset="qkv_pair", table_offsets=("qkv_pair", "qkv_pair"),
    )
    call = dict(
        family="packed_qkv_cache_front", variant="decode", symbol="front",
        signature="partial, cosine, sine, lengths, block_table, slot_mapping, starts, layer, advance, query",
        layer_id="layer", advance_sequence="advance", reuse_slot_mapping=True,
        head_dim=64, block_size=256, max_slices=4, ordinal_expr="shard_index",
        cosine="cosine", sine="sine", sequence_lengths="lengths", block_table="block_table",
        slot_mapping="slot_mapping", query_start_loc="starts",
        projections=(dict(pieces=(piece,), ordinal="shard_index", slices=4, tile=32,
                          tile_extent=32, capacity=128, rotary=True, paired=False),),
    )
    source = TritonTemplateRegistry().render(
        "kernels/attention/packed_qkv_cache_front/decode.py.jinja",
        {"render_calls": (call,), "distributed_entry": False, "mesh_hierarchy": (1,)},
    )
    compile(source, "cache_front.py", "exec")
    assert source.index("qkv_sin0 = tl.load") < source.index("qkv_part0_0 = tl.load")
    assert 'tl.load(slot_mapping, eviction_policy="evict_last")' in source
    assert "if (advance) & ((layer) == 0):" in source
    assert "if (shard_index < 4) | (shard_index == 0):" in source
