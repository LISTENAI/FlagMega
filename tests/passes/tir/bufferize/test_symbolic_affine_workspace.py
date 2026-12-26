# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for symbolic affine workspace allocation, codegen, and dynamic borrowing."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from flagmega.abi.memory.function_pool_abi import function_pool_aliases, plan_function_pool_abis
from flagmega.codegen.triton.layout.physical_access import emit_storage_pointer
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError
from flagmega.ir import (
    DType,
    DimVar,
    Function,
    IRModule,
    Node,
    ceil_div,
    effect,
    tensor_type,
    verify_buffer_plan,
)
from flagmega.ir.bufferization import (
    AffinePlacement,
    AffinePoolSize,
    BufferDescriptor,
    BufferPlan,
    MemSpan,
    PhysicalBuffer,
)
from flagmega.passes.tir.bufferize.allocation import BufferLifetime
from flagmega.passes.tir.bufferize.allocation_session import AllocationSession
from flagmega.passes.tir.bufferize.allocators.affine import (
    AffineSizeSpec,
    allocate_affine_pool,
    descriptor_affine_size,
)
from flagmega.passes.tir.bufferize.plan_builder import BufferizationOptions, plan_buffers
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
from flagmega.runtime.programs.function_offsets import (
    materialize_function_offset_affine,
    materialize_function_offset_tables,
    validate_function_offset_tables,
)
from flagmega.runtime.programs.multi_bucket_runtime import MultiBucketCallGraphRuntime


def _make_descriptor(buf_id: str, dtype: DType, shape) -> BufferDescriptor:
    t = tensor_type(dtype, shape)
    cap = tuple(axis.fixed_value if axis.is_fixed else axis.maximum for axis in t.shape)
    strides = []
    acc = 1
    for extent in reversed(cap):
        strides.append(acc)
        acc *= extent
    strides_tuple = tuple(reversed(strides))
    nbytes = acc * dtype.itemsize
    phys = PhysicalBuffer(f"workspace:{buf_id}", "workspace", nbytes, 256, 0, "main", 0, 1)
    return BufferDescriptor(
        id=buf_id,
        dtype=dtype,
        shape=cap,
        logical_shape=t.shape,
        strides=strides_tuple,
        storage="workspace",
        alignment=256,
        mem_span=MemSpan(phys, 0, nbytes),
        source_node=buf_id,
        function="main",
        live_start=0,
        live_end=1,
    )


def test_descriptor_affine_size_handles_linear_ceil_div_and_fallbacks():
    tok = DimVar("tokens", 257, 8192)
    lin = descriptor_affine_size(_make_descriptor("act", DType.BFLOAT16, (tok, 2048)))
    assert (lin.symbol, lin.lower_bound, lin.upper_bound, lin.fixed_bytes, lin.linear_bytes) == (
        "tokens", 257, 8192, 0, 4096,
    )

    wy = descriptor_affine_size(_make_descriptor("wy", DType.FLOAT16, (ceil_div(tok, 32), 32, 32, 336)))
    assert wy.symbol == "tokens"
    assert wy.fixed_bytes == 31 * 32 * 336 * 2
    assert wy.linear_bytes == 32 * 336 * 2
    for t_val in (257, 397, 512, 1024, 8192):
        actual = ((t_val + 31) // 32) * 32 * 32 * 336 * 2
        assert actual <= wy.fixed_bytes + wy.linear_bytes * t_val

    union = descriptor_affine_size(_make_descriptor("ub", DType.INT32, (ceil_div(tok, 4), 2048)))
    assert union.fixed_bytes == 3 * 2048
    assert union.linear_bytes == 2048
    for t_val in (257, 397, 8192):
        assert ((t_val + 3) // 4) * 2048 * 4 <= union.fixed_bytes + union.linear_bytes * t_val

    # Inner dynamic axis falls back safely to fixed capacity.
    inner_dyn = descriptor_affine_size(_make_descriptor("bad", DType.FLOAT16, (32, tok, 336)))
    assert inner_dyn.symbol is None and inner_dyn.linear_bytes == 0
    assert inner_dyn.fixed_bytes == 32 * 8192 * 336 * 2


def test_allocate_affine_pool_proves_2d_dominance_and_sequential_frame_reuse():
    options = BufferizationOptions.generic()
    space = options.memory_space_map["workspace"]
    allocator = AllocationSession(replace(options, optimization_level="fast"))

    lifetimes = (
        BufferLifetime("w_fixed", 50 * 1024 * 1024, 256, 0, 5),
        BufferLifetime("res_h", 8192 * 4096, 256, 0, 10),
        BufferLifetime("tmp_a", 8192 * 8192, 256, 0, 1),
        BufferLifetime("tmp_b", 8192 * 8192, 256, 4, 5),
        BufferLifetime("frame_0", 512 * 1024 + 8192 * 16384, 256, 2, 3, "call_memory_pool"),
        BufferLifetime("frame_1", 512 * 1024 + 8192 * 16384, 256, 6, 7, "call_memory_pool"),
    )
    specs = {
        "w_fixed": AffineSizeSpec(None, None, None, 50 * 1024 * 1024, 0),
        "res_h": AffineSizeSpec("tokens", 257, 8192, 0, 4096),
        "tmp_a": AffineSizeSpec("tokens", 257, 8192, 0, 8192),
        "tmp_b": AffineSizeSpec("tokens", 257, 8192, 0, 8192),
        "frame_0": AffineSizeSpec("tokens", 257, 8192, 512 * 1024, 16384),
        "frame_1": AffineSizeSpec("tokens", 257, 8192, 512 * 1024, 16384),
    }

    outcome = allocate_affine_pool(lifetimes, specs, space, allocator)
    assert outcome is not None
    pool_affine, placements, result = outcome
    assert pool_affine.symbol == "tokens"
    # Sequential mixed frames should reuse the exact same (start_base, start_stride).
    assert placements["frame_0"].start_base == placements["frame_1"].start_base
    assert placements["frame_0"].start_stride == placements["frame_1"].start_stride
    # Non-overlapping pure-linear buffers should reuse the same linear stride.
    assert placements["tmp_a"].start_stride == placements["tmp_b"].start_stride
    assert result.pool_bytes == pool_affine.nbytes_for(8192)
    assert pool_affine.nbytes_for(397) < pool_affine.nbytes_for(8192) // 2

    # Exhaustively verify zero overlap and pool containment across sample T values.
    by_id = {item.id: item for item in lifetimes}
    for t_val in (0, 1, 257, 397, 512, 1024, 8192):
        limit = pool_affine.nbytes_for(t_val)
        for item in lifetimes:
            p = placements[item.id]
            start = p.start_at(t_val)
            end = start + p.size_at(t_val)
            assert start % item.alignment == 0
            assert 0 <= start <= end <= limit
        for idx, lhs in enumerate(lifetimes):
            for rhs in lifetimes[idx + 1:]:
                if lhs.live_start <= rhs.live_end and rhs.live_start <= lhs.live_end:
                    lp, rp = placements[lhs.id], placements[rhs.id]
                    l_start, l_end = lp.start_at(t_val), lp.start_at(t_val) + lp.size_at(t_val)
                    r_start, r_end = rp.start_at(t_val), rp.start_at(t_val) + rp.size_at(t_val)
                    assert l_end <= r_start or r_end <= l_start, f"Overlap {by_id[lhs.id]} vs {by_id[rhs.id]} at T={t_val}"


def test_affine_pool_reuses_fixed_storage_for_disjoint_dynamic_lifetime():
    options = replace(BufferizationOptions.generic(), optimization_level="fast")
    space = options.memory_space_map["workspace"]
    lifetimes = (
        BufferLifetime("fixed", 4096, 256, 0, 2),
        BufferLifetime("overlapping", 32 * 256, 256, 2, 3),
        BufferLifetime("disjoint", 32 * 512, 256, 4, 5),
    )
    specs = {
        "overlapping": AffineSizeSpec("tokens", 2, 32, 0, 256),
        "disjoint": AffineSizeSpec("tokens", 2, 32, 0, 512),
    }
    outcome = allocate_affine_pool(lifetimes, specs, space, AllocationSession(options))
    assert outcome is not None
    pool, placements, result = outcome
    assert placements["fixed"].start_base == placements["disjoint"].start_base == 0
    assert placements["overlapping"].start_base >= 4096
    assert result.pool_bytes == 32 * 512
    assert AffinePoolSize.from_data(pool.to_data()) == pool
    base, slope = pool.fixed_bytes, pool.linear_bytes
    for tokens in range(2, 33):
        ends = {name: p.start_at(tokens) + p.size_at(tokens) for name, p in placements.items()}
        assert pool.nbytes_for(tokens) >= max(ends.values())
        assert ends["fixed"] <= placements["overlapping"].start_at(tokens)
        assert pool.nbytes_for(tokens) <= base + slope * tokens <= result.pool_bytes

    disjoint_only = allocate_affine_pool(lifetimes[::2], specs, space, AllocationSession(options))
    assert disjoint_only is not None
    for tokens in range(2, 33):
        assert disjoint_only[0].nbytes_for(tokens) == max(4096, 512 * tokens)


def test_verify_buffer_plan_checks_and_roundtrips_affine_workspace():
    tok = DimVar("tokens", 2, 64)
    x_ty = tensor_type(DType.FLOAT32, (tok, 64))
    nodes = (
        Node("x", "builtin.var", (), x_ty, attrs={"name": "x"}),
        Node("t1", "tir.kernel", ("x",), x_ty, attrs={"semantic_op": "nn.silu"}, effect=effect("pure")),
        Node("t2", "tir.kernel", ("t1",), x_ty, attrs={"semantic_op": "nn.silu"}, effect=effect("pure")),
        Node("out", "tir.kernel", ("t1", "t2"), x_ty, attrs={"semantic_op": "nn.add"}, effect=effect("pure")),
    )
    module = IRModule(
        stage="tir_bufferized",
        dialect="tir",
        entry="main",
        functions=(Function("main", ("x",), ("out",)),),
        nodes=nodes,
    )
    plan = plan_buffers(module, options=replace(BufferizationOptions.generic(), optimization_level="fast"))
    ws_pool = plan.function_map["main"].memory_pool_map["workspace"]
    assert ws_pool.affine is not None
    assert ws_pool.affine.symbol == "tokens"
    assert ws_pool.affine.nbytes_for(2) < ws_pool.scope_bytes

    # Round-trip through JSON dict serialization and verify.
    roundtripped = BufferPlan.from_data(plan.to_data())
    assert roundtripped == plan
    verified = verify_buffer_plan(replace(module, metadata={"buffer_plan": plan.to_data()}))
    assert verified.function_map["main"].memory_pool_map["workspace"].affine == ws_pool.affine

    # Corrupting one affine placement to collide with its live sibling must fail verification.
    ws_allocs = [pb for pb in plan.physical_buffers if pb.memory_space == "workspace"]
    assert len(ws_allocs) >= 2
    bad_alloc = replace(
        ws_allocs[1],
        start=ws_allocs[0].start,
        affine=replace(
            ws_allocs[1].affine,
            start_base=ws_allocs[0].affine.start_base,
            start_stride=ws_allocs[0].affine.start_stride,
        ),
    )
    corrupted = replace(
        plan,
        physical_buffers=tuple(bad_alloc if pb.id == bad_alloc.id else pb for pb in plan.physical_buffers),
    )
    with pytest.raises(IRVerificationError, match="overlap|canonical"):
        verify_buffer_plan(replace(module, metadata={"buffer_plan": corrupted.to_data()}))


def test_emit_storage_pointer_and_function_pool_abi_emit_symbolic_offsets():
    abi = {
        "storage": "workspace",
        "pooled": True,
        "scalar_dtype": "bfloat16",
        "scalar_itemsize": 2,
        "pool_byte_offset": 512,
        "pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": 4096},
    }
    ptr = emit_storage_pointer(abi, "workspace")
    assert "256 + tl.cast(dim_tokens, tl.int64) * 2048" in ptr

    bad_abi = {**abi, "pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": 3}}
    with pytest.raises(CodegenError, match="aligned"):
        emit_storage_pointer(bad_abi, "workspace")

    # Test function_pool_abi folding with varying and uniform affine offsets.
    callee_binding = {
        "function": "layer",
        "arguments": [
            {"name": "x", "buffer": "f_x", "runtime_value_kind": "pointer"},
            {"name": "y", "buffer": "f_y", "runtime_value_kind": "pointer"},
        ],
        "pools": [{"name": "workspace", "storage": "workspace", "scope_count": 1}],
        "call_abi": {"events": []},
    }
    def _edge(formal, buf, base, stride):
        return {
            "formal": formal,
            "actual": buf,
            "actual_runtime_value_kind": "pointer",
            "actual_runtime_argument": "workspace",
            "actual_abi": {
                "buffer": buf,
                "physical_buffer": buf,
                "storage": "workspace",
                "pooled": True,
                "scalar_dtype": "bfloat16",
                "scalar_itemsize": 2,
                "pool_byte_offset": base,
                "pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": stride},
                "alignment_bytes": 256,
            },
        }
    main_binding = {
        "function": "main",
        "arguments": [],
        "pools": [{"name": "workspace", "storage": "workspace", "scope_count": 1}],
        "call_abi": {
            "events": [
                {
                    "kind": "function_call",
                    "call": "c0",
                    "callee": "layer",
                    "arguments": [_edge("f_x", "b0", 1024, 4096)],
                    "results": [_edge("f_y", "b1", 1024, 8192)],
                    "memory_pools": [{
                        "memory_space": "workspace",
                        "offset": 1024,
                        "offset_linear": {"symbol": "tokens", "stride_bytes": 16384},
                        "alignment_bytes": 256,
                    }],
                },
                {
                    "kind": "function_call",
                    "call": "c1",
                    "callee": "layer",
                    "arguments": [_edge("f_x", "b1", 1024, 8192)],
                    "results": [_edge("f_y", "b0", 1024, 4096)],
                    "memory_pools": [{
                        "memory_space": "workspace",
                        "offset": 1024,
                        "offset_linear": {"symbol": "tokens", "stride_bytes": 16384},
                        "alignment_bytes": 256,
                    }],
                },
            ],
        },
    }
    plans, tables = plan_function_pool_abis({"main": main_binding, "layer": callee_binding}, entry="main")
    assert "layer" in plans
    assert len(tables) == 1
    assert tables[0]["linear_symbol"] == "tokens"
    assert len(tables[0]["linear_strides"]) == len(tables[0]["values"])
    aliases = function_pool_aliases(plans["layer"])
    # Uniform frame offset uses inline dim_tokens multiply; varying x/y use the dynamic table.
    assert "tl.cast(dim_tokens, tl.int64) * 16384" in aliases["workspace"]
    assert "_flagmega_function_offsets" in aliases["x"]


def test_affine_function_offset_table_validation_and_inplace_sync():
    specs = validate_function_offset_tables(
        [{"name": "_flagmega_function_offsets", "dtype": "int64", "values": [256, 512],
          "linear_symbol": "tokens", "linear_strides": [4096, 8192]}],
        existing_names=("workspace",),
    )
    with pytest.raises(ArtifactError):
        validate_function_offset_tables(
            [{"name": "_flagmega_function_offsets", "dtype": "int64", "values": [256, 512],
              "linear_symbol": "tokens", "linear_strides": [4096]}],
            existing_names=("workspace",),
        )

    runtime = BaseCallGraphRuntime.__new__(BaseCallGraphRuntime)
    runtime._function_offset_values = materialize_function_offset_tables(torch, specs, device="cpu")
    runtime._function_offset_affine = materialize_function_offset_affine(torch, specs, device="cpu")
    runtime._function_offset_last_dims = [None]
    ptr_before = runtime._function_offset_values[0].data_ptr()

    runtime._sync_function_offset_tables({"tokens": 397})
    assert runtime._function_offset_values[0].data_ptr() == ptr_before
    assert runtime._function_offset_values[0].tolist() == [256 + 4096 * 397, 512 + 8192 * 397]

    runtime._sync_function_offset_tables({"tokens": 1024})
    assert runtime._function_offset_values[0].data_ptr() == ptr_before
    assert runtime._function_offset_values[0].tolist() == [256 + 4096 * 1024, 512 + 8192 * 1024]


def test_dynamic_prefill_borrow_plan_scales_workspace_cold_and_staging():
    class _FakeNVFP4:
        slot_bytes = 1_773_568

    class _FakeBank:
        nvfp4 = _FakeNVFP4()
        cold_bytes = 100 * 1_773_568

    class _FakeDecode:
        _expert_bank = _FakeBank()

    rt = MultiBucketCallGraphRuntime.__new__(MultiBucketCallGraphRuntime)
    rt.manifest = {
        "host_staging": {
            "tables": [{"host_shape": [100, 1024], "host_dtype": "uint8"}],
            "token_embedding": {"host_shape": [100, 2048], "width": 2048},
        },
    }
    rt._small_t_bucket_id = "decode"
    rt._runtimes = {"decode": _FakeDecode()}
    ws_fixed = 55 * 1024 * 1024
    ws_linear = 100 * 1024
    ws_max = ws_fixed + ws_linear * 8192
    qsa_bytes = 32 * 1024 * 1024
    rt._descriptors = {
        "prefill": {
            "workspace_nbytes": qsa_bytes + ws_max,
            "workspace_pools": {
                "qsa_rank_workspace": {"offset": 0, "nbytes": qsa_bytes, "alignment": 256},
                "workspace": {
                    "offset": qsa_bytes,
                    "nbytes": ws_max,
                    "alignment": 256,
                    "affine": AffinePoolSize("tokens", 257, 8192, ws_fixed, ws_linear).to_data(),
                },
            },
        },
    }
    rt._prefill_borrow_plans = {
        "prefill": {"cold_banks": 4, "cold_slots": 32, "cold_nbytes": 4 * 32 * _FakeNVFP4.slot_bytes},
    }

    p397 = rt._dynamic_prefill_borrow_plan("prefill", 397)
    p1024 = rt._dynamic_prefill_borrow_plan("prefill", 1024)
    p2048 = rt._dynamic_prefill_borrow_plan("prefill", 2048)
    p4096 = rt._dynamic_prefill_borrow_plan("prefill", 4096)
    p8192 = rt._dynamic_prefill_borrow_plan("prefill", 8192)

    assert (p397["cold_banks"], p397["cold_slots"]) == (2, 8)
    assert (p1024["cold_banks"], p1024["cold_slots"]) == (2, 16)
    assert (p2048["cold_banks"], p2048["cold_slots"]) == (4, 16)
    assert (p4096["cold_banks"], p4096["cold_slots"]) == (4, 32)
    assert p397["total_bytes"] < p1024["total_bytes"] < p2048["total_bytes"] < p4096["total_bytes"] < p8192["total_bytes"]
    assert p8192["total_bytes"] - p397["total_bytes"] > 1_000_000_000


def test_tail_reclaim_plan_interleaves_coldest_experts_at_both_ends(tmp_path):
    import struct

    from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
    from flagmega.runtime.memory.expert_cache import repack_resident_for_kv_borrowing

    layout = NVFP4ExpertLayout(
        num_layers=1, num_experts=16, top_k=2, hidden_dim=64, intermediate_dim=64, resident_count=12,
    )
    slot = layout.slot_bytes
    layer_rec = struct.Struct("<18q")
    exp_rec = struct.Struct("<2q")
    layer_desc = layer_rec.pack(0, 0, 0, 12 * slot, 0, 4 * slot, *([0] * 12))
    pairs = [(i * slot, -1) if i < 12 else (-1, (i - 12) * slot) for i in range(16)]
    tables = {"layer_desc": layer_desc, "expert_offsets": b"".join(exp_rec.pack(*p) for p in pairs)}
    # Profile ranks expert 0 hottest ... expert 11 coldest among resident experts.
    prof = tmp_path / "exp.prof"
    prof.write_bytes(struct.pack("<5I", 1, 1, 16, 12, 12) + b"".join(struct.pack("<2H", 0, e) for e in range(12)))

    plan = repack_resident_for_kv_borrowing(
        layout, tables, cold_bytes=4 * slot, trim_slots=0, reclaim_slots=6,
        dynamic_slots=0, victim_layers=((),), profile_path=str(prof),
    )
    # Reclaimable experts are {6, 7, 8, 9, 10, 11}; coldest (11, 10) sit at the two outer ends
    # so both workspace borrows (low end) and KV borrows (high end) evict the coldest first.
    reclaim_experts = [entry[2] for entry in plan["reclaim_plan"]]
    assert reclaim_experts[0] == 11
    assert reclaim_experts[-1] == 10
    assert reclaim_experts[1] == 9
    assert reclaim_experts[-2] == 8
    assert set(reclaim_experts) == {6, 7, 8, 9, 10, 11}
