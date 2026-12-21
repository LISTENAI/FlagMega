# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.importer import import_qwen3_model
from flagmega.options import CompileOptions
from flagmega.dialects.ftt.rules.decompose_paged_attention import PagedAttentionWork, head_divisible_paged_attention_split_plan, paged_attention_split_plan

pytest.importorskip("torch")

from tests.integration.qwen3.helpers import full_checkpoint_wmma  # noqa: E402

MESH = (fm.Placement((8, 16), "yx", "bb"),)


@pytest.mark.parametrize("heads,expected", [
    ((24,), (1, 16)),  # y leaves 16 blocks, which do not divide 24; x leaves 8
    ((16,), (0, 8)),  # the smaller y split already leaves 16 | 16
    ((32,), (0, 8)),
    ((12,), None),  # neither axis divides: the caller keeps its workload plan
    ((24, 16), (1, 16)),
])
def test_head_divisible_split_plan(heads, expected):
    assert head_divisible_paged_attention_split_plan(MESH, heads) == expected


def test_head_divisible_split_plan_on_the_wide_mesh():
    wide = (fm.Placement((8, 24), "yx", "bb"),)
    assert head_divisible_paged_attention_split_plan(wide, (24,)) == (0, 8)
    # The workload plan alone would split 24 GQA heads on x instead.
    work = PagedAttentionWork(num_query_heads=24, num_kv_heads=4, max_context_length=4096, cache_block_size=16)
    assert paged_attention_split_plan(wide, work) == (1, 24)


def _partial_split(target, num_attention_heads, num_key_value_heads=4):
    checkpoint = full_checkpoint_wmma(
        num_hidden_layers=1, hidden=num_attention_heads * 8, intermediate=128,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads, head_dim=8, vocab=64,
    )
    module = import_qwen3_model(checkpoint)
    options = CompileOptions(target=target, shape_bucket_segment=0)
    module = Compiler(options).compile(module, stop_after="decompose-paged-attention").module
    partials = [node for node in module.nodes if node.op == "ftt.paged_attention_partial"]
    assert partials
    return {(node.attrs["split_hierarchy_axis"], node.attrs["split_count"]) for node in partials}


@pytest.mark.parametrize("kv_heads", [4, 24])
def test_rdna_decode_splits_context_on_the_axis_that_keeps_heads_sharded(kv_heads):
    # The y split leaves 16 blocks, which do not divide 24 heads.
    assert _partial_split("amd-gfx1201", 24, kv_heads) == {(1, 16)}
    assert _partial_split("amd-gfx1100", 24, kv_heads) == {(1, 16)}


def test_rdna_keeps_the_smallest_shardable_split():
    assert _partial_split("amd-gfx1201", 16, 16) == {(0, 8)}


def test_other_machines_keep_the_workload_plan():
    # 24 MHA heads on SM90's 8x16 mesh: the workload plan splits y even though
    # 16 blocks do not divide 24 heads.
    assert _partial_split("nvidia-sm90", 24, 24) == {(0, 8)}
