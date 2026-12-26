# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 3-bucket host staging, cold-expert auto-promotion, and DP4A 3+3+2 head planes."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest
import torch

from flagmega.errors import RuntimeContractError
from flagmega.evaluator.providers.math import evaluate_block_scaled_mat_mul
from flagmega.evaluator.providers.nn.quantized import evaluate_pack_int8_weight
from flagmega.ir import DType, Module, tensor_type
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.nn.quantized.pack_int8_weight import PackInt8Weight
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE, ShapeBucketSpec
from flagmega.runtime.memory.expert_cache import (
    cache_tables,
    repack_resident_for_kv_borrowing,
)
from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime


def test_pack_and_evaluate_dp4a_3_3_2_planes_exact_roundtrip():
    torch.manual_seed(0)
    n, k, block_k = 64, 256, 32
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16)
    x_f32 = torch.randn((1, k), dtype=torch.float32)

    pack_attrs_dense = PackInt8Weight.normalize_attrs(
        {"block_k": block_k, "scale_dtype": "float16", "rounding": "ggml_q8_0", "bit_planes": False}
    )
    pack_attrs_dp4a = PackInt8Weight.normalize_attrs(
        {"block_k": block_k, "scale_dtype": "float16", "rounding": "ggml_q8_0", "bit_planes": "dp4a_3_3_2"}
    )
    ctx = SimpleNamespace(torch=torch, torch_dtype=lambda dt: getattr(torch, dt.value))
    dense_codes, dense_scales = evaluate_pack_int8_weight(
        PackInt8Weight, SimpleNamespace(attrs=pack_attrs_dense), (w_bf16,), ctx,
    )
    dp4a_codes, dp4a_scales = evaluate_pack_int8_weight(
        PackInt8Weight, SimpleNamespace(attrs=pack_attrs_dp4a), (w_bf16,), ctx,
    )
    assert torch.equal(dense_scales, dp4a_scales)
    assert dp4a_codes.shape == (n, k) and dp4a_codes.dtype == torch.uint8

    mm_dense_attrs = BlockScaledMatMul.normalize_attrs({
        "weight_block_n": 1, "weight_block_k": block_k,
        "activation_quantization": "none", "output_data_type": "float32", "int8_plane_screen": False,
    })
    mm_dp4a_attrs = BlockScaledMatMul.normalize_attrs({
        "weight_block_n": 1, "weight_block_k": block_k,
        "activation_quantization": "none", "output_data_type": "float32", "int8_plane_screen": "dp4a_3_3_2",
    })
    out_type = tensor_type(DType.FLOAT32, (1, n))
    y_dense = evaluate_block_scaled_mat_mul(
        BlockScaledMatMul,
        SimpleNamespace(attrs=mm_dense_attrs, type=out_type),
        (x_f32, dense_codes, dense_scales),
        ctx,
    )
    y_dp4a = evaluate_block_scaled_mat_mul(
        BlockScaledMatMul,
        SimpleNamespace(attrs=mm_dp4a_attrs, type=out_type),
        (x_f32, dp4a_codes, dp4a_scales),
        ctx,
    )
    assert torch.equal(y_dense, y_dp4a)


def test_repack_resident_for_kv_borrowing_promotes_cold_experts_cleanly(tmp_path):
    slot_bytes = 256
    layout = SimpleNamespace(num_layers=2, num_experts=8, top_k=2, slot_bytes=slot_bytes)
    layer_rec = struct.Struct("<18q")
    exp_rec = struct.Struct("<2q")

    # 5 resident + 3 cold per layer (total 10 resident, 6 cold).
    descs = []
    pairs = []
    res_cursor = cold_cursor = 0
    for _layer in range(layout.num_layers):
        res_size = 5 * slot_bytes
        cold_size = 3 * slot_bytes
        fields = [0] * 18
        fields[2:6] = [res_cursor, res_size, cold_cursor, cold_size]
        descs.append(layer_rec.pack(*fields))
        for e in range(8):
            if e < 5:
                pairs.append(exp_rec.pack(e * slot_bytes, -1))
            else:
                pairs.append(exp_rec.pack(-1, (e - 5) * slot_bytes))
        res_cursor += res_size
        cold_cursor += cold_size

    # Write a v1 profile ranking cold expert (layer=1, exp=5) and (layer=0, exp=6) hottest among cold.
    prof_path = tmp_path / "profile.prof"
    order = (
        [(0, e) for e in range(5)]
        + [(1, e) for e in range(5)]
        + [(1, 5), (0, 6), (0, 5), (1, 6), (0, 7), (1, 7)]
    )
    raw = struct.pack("<5I", 1, 2, 8, 16, len(order)) + b"".join(struct.pack("<HH", l, e) for l, e in order)
    prof_path.write_bytes(raw)

    tables = {"layer_desc": b"".join(descs), "expert_offsets": b"".join(pairs)}
    plan = repack_resident_for_kv_borrowing(
        layout, tables,
        trim_slots=0, reclaim_slots=2, cold_bytes=cold_cursor,
        promote_slots=2, dynamic_slots=2,
        victim_layers=((3, 4), (3, 4)), profile_path=str(prof_path),
    )
    assert len(plan["promotions"]) == 2
    assert plan["resident_bytes"] == (10 + 2) * slot_bytes
    assert len(plan["reclaim_plan"]) == 2

    # Verify promoted experts are now resident with valid offsets and cache_tables validates cleanly.
    new_pairs = list(exp_rec.iter_unpack(plan["tables"]["expert_offsets"]))
    assert new_pairs[1 * 8 + 5][0] >= 0  # (layer=1, exp=5) promoted
    assert new_pairs[0 * 8 + 6][0] >= 0  # (layer=0, exp=6) promoted
    assert new_pairs[0 * 8 + 5][0] == -1  # still cold
    cache_data, _ = cache_tables(
        layout, plan["tables"]["expert_offsets"], 0x100000, cold_cursor,
        extended_descriptors=plan["tables"]["layer_desc"],
        dynamic_slots=2, victim_layers=((3, 4), (3, 4)),
        shadow_base=plan["next_shadow_offset"],
    )
    assert len(cache_data) > len(plan["tables"]["expert_offsets"])


def test_host_staged_multi_bucket_validates_tri_bucket_and_rejects_gaps():
    def _make_bucket(bid, idx, lo, hi, mode, ws_bytes):
        spec = SimpleNamespace(id=bid, index=idx, fix_var_map={}, role=None)
        desc = {
            "id": bid,
            "ranges": {"tokens": [lo, hi]},
            "runtime_dim_symbols": [] if lo == hi else ["tokens"],
            "execution_mode": mode,
            "workspace_nbytes": ws_bytes,
            "workspace_pools": {"workspace": {"offset": 0, "nbytes": ws_bytes, "alignment": 256}},
        }
        rt = SimpleNamespace(_expert_bank=None, buffer_plan=SimpleNamespace(buffers=()),
                             ir_module=SimpleNamespace(metadata={}))
        return spec, desc, rt

    b_dec = _make_bucket("decode", 0, 1, 1, "cuda_graph", 4096)
    b_short = _make_bucket("prefill_short", 1, 2, 256, "eager_dynamic", 1024 * 1024)
    b_long = _make_bucket("prefill", 2, 257, 8192, "eager_dynamic", 64 * 1024 * 1024)

    manifest = {
        "anchor_bucket_id": "decode",
        "target": "nvidia-sm120",
        "shared_readonly": {"segment_nbytes": 0},
        "max_workspace_nbytes": 64 * 1024 * 1024,
        "host_staging": {
            "tables": [{"host_shape": [1, 2048], "host_dtype": "bfloat16"}],
            "token_embedding": {"host_shape": [1, 2048], "width": 2048},
        },
        "buckets": [b_dec[1], b_short[1], b_long[1]],
    }
    abi = {"arguments": [], "dim_bounds": {"tokens": {"min": 1, "max": 8192}}}
    runtime = HostStagedMultiBucketRuntime(
        None, manifest, Module(dialect="high_level", stage="imported", entry="main"), abi,
        [(b_dec[0], b_dec[2]), (b_short[0], b_short[2]), (b_long[0], b_long[2])],
    )
    assert runtime._prefill_bucket_ids == ("prefill_short", "prefill")
    assert runtime.max_prefill_tokens == 8192
    plans = runtime._build_prefill_borrow_plans()
    assert plans["prefill_short"]["total_bytes"] < plans["prefill"]["total_bytes"]

    # Non-contiguous gap [2, 128] + [257, 8192] must be rejected.
    b_gap = _make_bucket("prefill_short", 1, 2, 128, "eager_dynamic", 1024 * 1024)
    bad_manifest = {**manifest, "buckets": [b_dec[1], b_gap[1], b_long[1]]}
    with pytest.raises(RuntimeContractError, match="contiguous prefill interval"):
        HostStagedMultiBucketRuntime(
            None, bad_manifest, Module(dialect="high_level", stage="imported", entry="main"), abi,
            [(b_dec[0], b_dec[2]), (b_gap[0], b_gap[2]), (b_long[0], b_long[2])],
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_transactional_host_staging_bucket_selection(legacy):
    intervals = (
        [("decode", 1, 1, None), ("verify", 8, 8, SPECULATIVE_VERIFY_ROLE), ("prefill", 2, 2048, None)]
        if legacy else [("small_t", 1, 16, SPECULATIVE_VERIFY_ROLE), ("prefill", 17, 2048, None)]
    )
    buckets, descriptors = [], []
    for index, (name, low, high, role) in enumerate(intervals):
        mode = "eager_dynamic" if name == "prefill" else "cuda_graph"
        spec = ShapeBucketSpec(index, name, {"tokens": (low, high)}, {}, mode, role)
        metadata = {"speculative_state_abi": 1, BINDING_KEY: {"role": role}}
        buckets.append((spec, SimpleNamespace(ir_module=SimpleNamespace(metadata=metadata))))
        descriptors.append({
            "id": name, "ranges": {"tokens": [low, high]}, "execution_mode": mode,
            "runtime_dim_symbols": [] if low == high else ["tokens"],
        })
    runtime = HostStagedMultiBucketRuntime(
        None, {"anchor_bucket_id": "prefill", "buckets": descriptors}, None,
        {"arguments": [], "dim_bounds": {"tokens": [1, 2048]}}, buckets,
    )
    assert runtime.has_dflash2_verify
    assert runtime._small_t_bucket_id == ("decode" if legacy else "small_t")
    assert runtime._verify_bucket_id == ("verify" if legacy else "small_t")
    assert runtime.select_bucket({"tokens": 1}) == runtime._small_t_bucket_id
    assert runtime.select_bucket({"tokens": 8}) == ("prefill" if legacy else "small_t")
    assert runtime.select_bucket({"tokens": 16}) == ("prefill" if legacy else "small_t")
    assert runtime.select_bucket({"tokens": 17}) == "prefill"


def test_sparse_prefill_d2d_admission_promotes_cold_and_skips_tail_shadows():
    import ctypes

    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager
    from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HAND, MAX_SLOTS, REFERENCES, SLOT_COUNT

    stager = object.__new__(ColdExpertPrefillStager)
    stager.experts = 8
    stager.slot_bytes = 256
    stager._original_cold_bytes = 768
    stager._reclaim_shadow_start = 1024
    stager._reclaim_shadow_end = 1280
    stager._resident_base_ptr = 0x100000
    stager._layer_res_bases = (0,)
    # Expert 5 was trimmed to the host, expert 6 is a tail shadow, and expert 7 is a CLOCK victim.
    stager.sources = ({5: 768, 6: 1024, 7: 1280},)
    offsets_arr = (ctypes.c_int32 * 9)(0, 2, 2, 2, 2, ~2, ~6, ~8, 8)
    stager._offsets = offsets_arr

    admit_offsets = (ctypes.c_int64 * 16)()
    for e in range(5):
        admit_offsets[2 * e] = e * 256
        admit_offsets[2 * e + 1] = -1
    admit_offsets[2 * 5] = -1
    admit_offsets[2 * 5 + 1] = 768
    admit_offsets[2 * 6] = -1
    admit_offsets[2 * 6 + 1] = 1024
    admit_offsets[2 * 7] = -1
    admit_offsets[2 * 7 + 1] = 1280
    stager._admit_offsets_c = admit_offsets

    cache_stride = CACHE_HEADER + MAX_SLOTS + 2
    admit_cache = (ctypes.c_int64 * cache_stride)()
    admit_cache[SLOT_COUNT] = 2
    admit_cache[HAND] = 0
    admit_cache[CACHE_HEADER + 0] = 3
    admit_cache[CACHE_HEADER + 1] = 4
    stager._admit_cache_c = admit_cache

    d2d_calls = []
    stager._copy_d2d = lambda dst, src, nbytes, stream: (d2d_calls.append((dst, src, nbytes, stream)) or 0)
    stager.staging = (SimpleNamespace(data_ptr=lambda: 0x200000),)

    state = stager._prepare_sparse_admit(0)
    assert state is not None
    # Only genuinely cold expert 5 should be targeted (tail shadow 6 must be skipped).
    assert state["targets"] == {5: 4}

    stager._admit_chunk_experts(0, 0, [5, 6], state, SimpleNamespace(cuda_stream=99))
    assert state["admitted"] == 1
    assert d2d_calls == [(0x100000 + 3 * 256, 0x200000, 256, 99)]
    assert admit_offsets[2 * 3] == -1
    assert admit_offsets[2 * 5] == 3 * 256
    assert admit_cache[CACHE_HEADER + 0] == 5
    assert (int(admit_cache[REFERENCES]) & 1) == 1

    # Single-hit prompt experts must not evict warm (ref=1) decode slots.
    admit_cache[REFERENCES] = 0b11
    state2 = {"targets": {3: 1}, "count": 2, "hand": 0, "prompt_active": set(), "admitted": 0}
    stager._admit_chunk_experts(0, 0, [3], state2, SimpleNamespace(cuda_stream=99))
    assert state2["admitted"] == 0
    assert admit_cache[CACHE_HEADER + 0] == 5
    assert admit_cache[CACHE_HEADER + 1] == 4

    offsets_arr[8] = 10
    admit_cache[HAND] = state["hand"]
    admit_cache[REFERENCES] = 0
    state3 = stager._prepare_sparse_admit(0)
    assert state3 is not None and state3["targets"] == {7: 2}
    stager._admit_chunk_experts(0, 0, [6, 7], state3, SimpleNamespace(cuda_stream=99))
    assert state3["admitted"] == 1
    assert admit_offsets[2 * 6] == -1
    assert admit_offsets[2 * 7] == 4 * 256
    assert admit_cache[CACHE_HEADER + 1] == 7

    # Sparse admission protects every resident expert used by the prompt.
    stager.sources[0][3] = 1536
    offsets_arr[:] = (0, 0, 0, ~0, 7, 7, 8, 8, 19)
    admit_cache[HAND] = 1
    admit_cache[REFERENCES] = 0
    final = stager._prepare_sparse_admit(0)
    assert final["targets"] == {3: 7}
    stager._admit_chunk_experts(0, 0, [3], final, SimpleNamespace(cuda_stream=99))
    assert final["admitted"] == 0
    assert admit_cache[CACHE_HEADER + 0] == 5
    assert admit_cache[CACHE_HEADER + 1] == 7


def test_ple_split_plan_defers_pure_pre_projection_past_layer0():
    from flagmega.runtime.memory.host_staging import (
        ArtifactHostLookupTable,
        ArtifactHostTokenEmbedding,
        HostStagedDecodeEntry,
    )

    nodes = [
        SimpleNamespace(id="ple_rows_1", op="tir.buffer", inputs=()),
        SimpleNamespace(id="w_key", op="tir.constant", inputs=()),
        SimpleNamespace(id="ple_view", op="distributed.sharded_view", inputs=("ple_rows_1",)),
        SimpleNamespace(id="layer0_attn", op="tir.call", inputs=("tok",)),
        SimpleNamespace(id="ple_key_proj", op="tir.call", inputs=("ple_view", "w_key")),
        SimpleNamespace(id="layer0_moe", op="tir.call", inputs=("layer0_attn",)),
        SimpleNamespace(id="ple_key_view", op="tir.buffer_view", inputs=("ple_key_proj",)),
        SimpleNamespace(id="layer1_ple_norm", op="tir.call", inputs=("ple_key_view", "layer0_moe")),
    ]
    ir_module = SimpleNamespace(nodes=nodes, node_map={n.id: n for n in nodes})
    specs = [
        {"calls": ["layer0_attn"]},
        {"calls": ["ple_key_proj"]},
        {"calls": ["layer0_moe"], "fork_gather": True},
        {"calls": ["layer0_moe"], "join_gather": True},
        {"calls": ["layer1_ple_norm"]},
    ]
    entry = object.__new__(HostStagedDecodeEntry)
    entry._staging_cuda = True
    entry._expert_bank = object()
    entry.ir_module = ir_module
    entry.codegen = {"kernels": specs}
    entry._prepared = [None] * len(specs)
    entry._function = SimpleNamespace(parameters=[("ple_rows_1", None), ("token_row", None)])
    entry._staged_rows = (
        (object.__new__(ArtifactHostLookupTable), {"rows_parameter_index": 0}),
        (object.__new__(ArtifactHostTokenEmbedding), {"rows_parameter_index": 1}),
    )
    entry._compute_ple_split_index()
    assert entry._bank_graph_split_plan == ((0, 2, 3), (1, 4))
    assert entry._fast_stage_indices == (1,)
    assert entry._slow_stage_indices == (0,)


def test_reuse_screened_candidates_matches_dp4a3_refine3():
    from flagmega.codegen.triton.programs.kernel_programs import _reuse_screened_candidates

    programs = [
        {
            "symbol": "head_refine3",
            "num_warps": 8,
            "entry_events": ["e0"],
            "device_functions": [],
            "pipeline_schedule": None,
            "render_calls": [{
                "screen_phase": "refine3",
                "result": "logits",
                "local_n_capacity": 128,
                "int8_plane_screen": {
                    "candidates": "cand1",
                    "count": "cnt1",
                    "final_candidates": "cand2",
                    "final_count": "cnt2",
                },
            }],
        },
        {
            "symbol": "sample_next",
            "num_warps": 4,
            "entry_events": ["e1"],
            "device_functions": [],
            "pipeline_schedule": None,
            "render_calls": [{
                "family": "greedy_sample",
                "variant": "distributed_argmax",
                "single_owner": True,
                "batch_capacity": 1,
                "result_capacity": 1,
                "logits": "logits",
                "vocab_size": 128,
            }],
        },
    ]
    launches = [
        {
            "entry_symbol": "head_refine3",
            "call_path": [],
            "invocation_kind": "program",
            "argument_bindings": ["a"],
            "requires_grid_wide_sync": False,
            "grid": [32, 1, 1],
            "num_warps": 8,
        },
        {
            "entry_symbol": "sample_next",
            "call_path": [],
            "invocation_kind": "program",
            "argument_bindings": ["a"],
            "requires_grid_wide_sync": False,
            "grid": [1, 1, 1],
            "num_warps": 4,
        },
    ]
    _reuse_screened_candidates(programs, launches)
    assert programs[1]["num_warps"] == 1
    assert launches[1]["num_warps"] == 1
    assert programs[1]["render_calls"][0]["screened_candidates"] == "cand2"
    assert programs[1]["render_calls"][0]["screened_count"] == "cnt2"


def test_adjust_victims_for_resident_orders_coldest_first(tmp_path):
    import struct
    from flagmega.runtime.memory.source_rdata import _adjust_victims_for_resident

    # Build a v1 frequency profile for 1 layer, 6 experts: rank 0 (hottest) -> 5 (coldest):
    # expert 0 (rank 0), 1 (rank 1), 2 (rank 2), 3 (rank 3), 4 (rank 4), 5 (rank 5)
    profile = tmp_path / "exp.prof"
    pairs = [(0, e) for e in range(6)]
    raw = struct.pack("<5I", 1, 1, 6, 6, 6) + b"".join(struct.pack("<HH", l, e) for l, e in pairs)
    profile.write_bytes(raw)

    layout = SimpleNamespace(num_layers=1, num_experts=6)
    # All 6 experts resident.
    offsets = b"".join(struct.pack("<2q", e * 64, -1) for e in range(6))
    # Importer emits hottest-first dynamic tail (e.g. [2, 3, 4, 5]); runtime must
    # sort coldest-first so CLOCK hand=0 evicts expert 5 before expert 2.
    adjusted = _adjust_victims_for_resident(layout, offsets, ((2, 3, 4, 5),), 4, str(profile))
    assert adjusted == ((5, 4, 3, 2),)


def test_sm120_int8_gemv_geometry_and_q6k_row4_contract():
    from flagmega.abi.platforms.nvidia.sm120.projection import int8_gemv_task_geometry
    from flagmega.codegen.triton.catalogs.quantized.block_fp8 import Q6_K_DP4A_Q8, Q6_K_DP4A_Q8_ROW4

    # Block-32 hc8 down projection (260x8192) uses 1-row tasks (grid=260, warps=4);
    # block-128 keeps 4-row tasks (grid=65, warps=4).
    assert int8_gemv_task_geometry(1, 260, 8192, reuse_rows=True, block_k=32) == (260, 4)
    assert int8_gemv_task_geometry(1, 256, 8192, reuse_rows=True, block_k=32) == (256, 4)
    assert int8_gemv_task_geometry(1, 260, 8192, reuse_rows=True, block_k=128) == (65, 4)
    assert Q6_K_DP4A_Q8.parameters["tile_n"] == 8
    assert Q6_K_DP4A_Q8_ROW4.parameters["tile_n"] == 4


def test_sm120_router_logits_four_row_threshold():
    from flagmega.codegen.triton.implementation import _plan_fp32_router_logits
    from flagmega.ir import DType, tensor_type

    def make_req(experts):
        act = tensor_type(DType.FLOAT32, (1, 2048))
        weights = tensor_type(DType.BFLOAT16, (experts, 2048))
        result = tensor_type(DType.FLOAT32, (1, experts))
        return SimpleNamespace(
            result_type=result,
            input_types=(act, weights),
            params={"tile_k": 256, "num_warps": 4},
        )

    # in_proj_ba (64x2048) uses 1 row/CTA (grid=64) instead of 4 rows/CTA (grid=16);
    # MoE router (256x2048) uses 4 rows/CTA (grid=64).
    assert _plan_fp32_router_logits(None, make_req(64)) == ((64, 4), "router_logits")
    assert _plan_fp32_router_logits(None, make_req(256)) == ((64, 4), "router_logits")


def test_vmm_kv_growth_keeps_fixed_va_and_zero_graph_recaptures():
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    class _FakeVmmBuffer:
        def __init__(self, max_bytes, granularity=64):
            self.max_bytes = max_bytes
            self.granularity = granularity
            self.tensor = torch.zeros(max_bytes, dtype=torch.uint8)
            self._pages = []
            self.mapped_bytes = 0
            self.zero_mapped_calls = 0

        @property
        def has_borrowed_pages(self):
            return any(page_idx is not None for _, _, page_idx in self._pages)

        def pages_needed_for(self, needed_bytes):
            target = ((min(self.max_bytes, max(0, needed_bytes)) + self.granularity - 1)
                      // self.granularity * self.granularity)
            return max(0, (target - self.mapped_bytes) // self.granularity)

        def grow_to(self, needed_bytes, *, borrow_pages=None, zero_new=True):
            count = self.pages_needed_for(needed_bytes)
            if count <= 0:
                return 0
            borrowed = borrow_pages(count) if borrow_pages is not None else None
            old = self.mapped_bytes
            for i in range(count):
                off = old + i * self.granularity
                page_idx, handle = borrowed[i] if borrowed is not None else (None, 100 + len(self._pages))
                self._pages.append((off, handle, page_idx))
            self.mapped_bytes = old + count * self.granularity
            if zero_new:
                self.tensor[old:min(self.mapped_bytes, self.max_bytes)].zero_()
            return count

        def shrink_to(self, target_bytes, *, return_page=None):
            target = ((min(self.max_bytes, max(0, target_bytes)) + self.granularity - 1)
                      // self.granularity * self.granularity)
            returned = 0
            while self._pages and self._pages[-1][0] >= target:
                _, handle, page_idx = self._pages.pop()
                if page_idx is not None:
                    if return_page is not None:
                        return_page(page_idx, handle)
                    returned += 1
            self.mapped_bytes = self._pages[-1][0] + self.granularity if self._pages else 0
            return returned

        def zero_mapped(self):
            self.zero_mapped_calls += 1
            self.tensor[:min(self.mapped_bytes, self.max_bytes)].zero_()

    class _FakeTailBorrow:
        has_vmm = True

        def __init__(self):
            self.lent = []
            self.returned = []
            self.finished = 0
            self._next_page = 500

        @property
        def kv_pages_lent(self):
            return len(self.lent) - len(self.returned)

        def borrow_kv_pages(self, count):
            out = []
            for _ in range(count):
                self._next_page -= 1
                item = (self._next_page, 9000 + self._next_page)
                self.lent.append(item)
                out.append(item)
            return out

        def return_kv_page(self, page_index, handle):
            self.returned.append((page_index, handle))

        def finish_kv_return(self):
            self.finished += 1

    entry = object.__new__(HostStagedDecodeEntry)
    entry._device = "cpu"
    entry._capacity = 262144
    entry._paged_config = SimpleNamespace(block_size=256, num_blocks=1024, storage_shape=(1024, 2, 4))
    entry._index_config = SimpleNamespace(block_size=256, num_blocks=1024, storage_shape=(1024, 1, 2))
    entry._config = {"eos_token_id": 0, "ngram_size": 2}
    entry._require_loaded = lambda: None
    entry._synchronize_device = lambda _torch: None
    entry._tail_borrow = _FakeTailBorrow()
    clears = []
    entry._clear_cuda_graphs = lambda: clears.append("graph")
    entry._clear_step_graphs = lambda: clears.append("step")

    vmm_paged = _FakeVmmBuffer(1024 * 8, granularity=64)
    vmm_index = _FakeVmmBuffer(1024 * 2, granularity=64)
    vmm_paged.grow_to(24 * 8)
    vmm_index.grow_to(24 * 2)
    paged_tensor = vmm_paged.tensor.view(torch.int8).view((1024, 2, 4))
    index_tensor = vmm_index.tensor.view(torch.int8).view((1024, 1, 2))
    orig_paged_ptr = paged_tensor.data_ptr()
    orig_index_ptr = index_tensor.data_ptr()

    state = SimpleNamespace(
        length=4096,
        gdn=SimpleNamespace(convolution=torch.zeros(4), recurrent=torch.zeros(4)),
        paged=SimpleNamespace(
            config=entry._paged_config, kv_caches=paged_tensor,
            seq_lens=torch.zeros(1, dtype=torch.int32), slot_mapping=torch.zeros(1, dtype=torch.int64),
        ),
        index=SimpleNamespace(
            config=entry._index_config, kv_caches=index_tensor,
            seq_lens=torch.zeros(1, dtype=torch.int32), slot_mapping=torch.zeros(1, dtype=torch.int64),
        ),
        history=(torch.zeros(2),),
        next_history=(torch.zeros(2),),
        history_swapped=False,
        context=[0],
        staged_token=None,
        staged_token_value=None,
        vmm_paged=vmm_paged,
        vmm_index=vmm_index,
        vmm_initial_bytes=(24 * 8, 24 * 2),
        kv_mapped_tokens=0,
    )
    state.kv_mapped_tokens = entry._compute_kv_mapped_tokens(state)
    assert state.kv_mapped_tokens >= 6144

    # 4K -> 1K (5120 tokens) fits in initial mapped pages with zero borrow and zero graph clears.
    entry.ensure_kv_capacity(state, 5120)
    assert state.paged.kv_caches.shape == (1024, 2, 4)
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert clears == []
    assert entry._tail_borrow.kv_pages_lent == 0

    # Growing to 64K and then 256K borrows tail pages into the exact same fixed VA with ZERO graph clears!
    entry.ensure_kv_capacity(state, 65536)
    assert state.kv_mapped_tokens >= 65536
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert entry._tail_borrow.kv_pages_lent > 0
    assert clears == []

    entry.ensure_kv_capacity(state, 262144)
    assert state.kv_mapped_tokens == 262144
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert clears == []

    # reset_state(preserve_graphs=True) returns all borrowed pages, keeps VA fixed, and keeps graphs intact!
    entry.reset_state(state, preserve_graphs=True)
    assert entry._tail_borrow.kv_pages_lent == 0
    assert entry._tail_borrow.finished == 1
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert vmm_paged.zero_mapped_calls == 1 and vmm_index.zero_mapped_calls == 1
    assert clears == []
