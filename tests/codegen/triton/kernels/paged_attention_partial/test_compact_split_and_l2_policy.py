# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from flagmega.codegen.triton.renderers.attention.attention import _paged_attention_partial_call
from flagmega.codegen.triton.templates import TritonTemplateRegistry
from test_grouped_local_query_heads import _mma_raw
from test_tma_data_proxy import calls, data_proxy_fences, render_attention


def test_compact_attention_uses_page_geometry_and_keeps_kv_in_l2():
    call = _paged_attention_partial_call(_mma_raw())
    assert call["single_pass_max_tokens"] == call["block_n"]
    assert call["compact_context_shards"] == 8

    source = render_attention(context_shards=16, compact_context_shards=4)
    producer, consumer = ast.parse(source).body[-2:]
    active = next(node for node in producer.body
                  if isinstance(node, ast.If) and ast.unparse(node.test) == "token_begin < token_end")
    loop = next(node for node in active.body if isinstance(node, ast.For))
    assert any(isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "first_physical_block"
               for node in active.body if node.lineno < loop.lineno)
    for copy in calls(active, "tle.gpu.copy"):
        assert next(kw.value.value for kw in copy.keywords if kw.arg == "eviction_policy") == "evict_last"
    epilogue = next(node for node in consumer.body
                    if isinstance(node, ast.If) and ast.unparse(node.test) == "shard_active")
    assert "tl.where(single_pass, -0.5" in ast.unparse(epilogue)
    assert "-running_sum" in ast.unparse(epilogue)


def test_historical_tiles_can_stage_before_acquiring_current_kv():
    source = render_attention(cache_read_split=True, cache_read_acquire="acquire_current_kv")
    producer = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "attention__producer")
    acquire, = calls(producer, "acquire_current_kv")
    _, current_fence = data_proxy_fences(producer)
    assert ast.unparse(acquire.args[0]) == "kv_head"
    assert acquire.lineno < current_fence.lineno < min(copy.lineno for copy in calls(producer, "tle.gpu.copy"))


def test_combine_fast_path_skips_statistics_and_keeps_full_fallback():
    call = dict(
        family="paged_attention_combine", variant="decode", symbol="combine",
        signature="maximum, total, accumulator, result", writer_active="True",
        active="True", local_capacity=256, tile=256, portable_tile=128, context_shards=16,
        compact_context_shards=4, partial_sum_mode_owner="0", partial_sum_mode_offset="0",
        partial_owner="attention_part", partial_sum_owner="attention_part",
        partial_accumulator_owner="attention_part", partial_max="maximum",
        partial_sum="total", partial_accumulator="accumulator", result="result",
        partial_max_owner_stride=4, partial_sum_owner_stride=4, partial_accumulator_owner_stride=256,
        partial_max_offset="attention_output_offsets // 64",
        partial_sum_offset="attention_output_offsets // 64",
        partial_accumulator_offset="attention_output_offsets",
        result_offset="attention_output_offsets", head="attention_output_offsets // 64",
        dimension="attention_output_offsets % 64",
    )
    registry = TritonTemplateRegistry()
    template = "kernels/attention/paged_attention_combine/decode.py.jinja"
    context = {"render_calls": (call,), "distributed_entry": False, "mesh_hierarchy": (1,)}
    source = registry.render(template, context)
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "combine")
    mode = next(node for node in function.body if isinstance(node, ast.If))
    assert ast.unparse(mode.test) == "attention_mode_sum == -0.5"
    assert [ast.unparse(load.args[0]).split(" + ")[0] for load in calls(mode.body[0], "tl.load")] == ["accumulator"]
    compact, = mode.orelse
    assert ast.unparse(compact.test) == "attention_mode_sum < 0.0"
    assert "tl.static_range(4)" in ast.unparse(compact.body[0])
    assert "tl.abs(attention_part_sum)" in ast.unparse(compact.body[0])
    assert "tl.static_range(16)" in ast.unparse(compact.orelse[0])

    portable = registry.render(template, {**context, "platform": "amd", "target_architecture": "gfx1100"})
    assert "attention_mode_sum" not in portable
    assert "tl.range(0, 256, 128)" in portable
    assert "tl.static_range(16)" in portable
