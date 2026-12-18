# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native SM90 PDL front-end selection and physical buffer bindings."""

from dataclasses import replace

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.common import (
    _buffer, _buffers, _checked_native_views, _parameter, _scalar_expression, _static_shape,
)
from flagmega.errors import CodegenError
from flagmega.ir import DType, VectorType, logical_type
from flagmega.ir.ops.nn.attention._paged_attention_state import paged_attention_state_config_from_type
from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider


def _implementation(family, **parameters):
    return TritonImplementation(
        f"tir.{family}.sm90_pdl", family, "sm90_pdl", parameters,
        {"architecture": "sm90"}, requires=("ptx", "pdl"),
        facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
               "program_kind": "ordinary"},
    )


SM90_PDL_RMS_QKV_IMPLEMENTATION = _implementation(
    'rms_qkv_proj',
    tile_n=4,
    num_warps=2,
    block_k=512,
    prefetch_k=2,
    unroll=1,
    ctas_per_sm=None,
    maxnreg=None,
    qkv_release_mode='mid_k',
    load_policy='no_alloc_ef_128b',
    chunk_norm=False,
    norm_in_registers=True,
    fuse_startup=True,
    startup_shared_norm=False,
    fold_norm_shards=True,
    single_round_qkv=False,
)
SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION = _implementation(
    'rope_kv_cache_gqa_decode',
    block_n=32,
    prefetch_n=256,
    chunk_n=16,
    softmax_mode='2d_1d_tail',
    num_warps=8,
    num_stages=1,
    issue_v_with_k=True,
    maxnreg=None,
    q_heads_per_cta=1,
    slice_n=128,
    split_kv=1,
    fuse_output_projection=False,
    oproj_release_mode='after_gqa',
    oproj_handoff_chunks=4,
    oproj_cache_mode='no_alloc_ef_256b',
    sequential_prefix=True,
    defer_prefix_values=False,
    release_before_wait=True,
    adaptive_prefix='three_tiles',
    adaptive_prefix_noinline=False,
    specialize_advance=True,
)


def _proposal(context, spec, **parameters):
    from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

    implementation = context.implementation_model.implementation(spec.id)
    if implementation is None or context.codegen_backend not in (None, "triton"):
        return None
    candidate = context.configure_implementation(implementation, semantic_parameters=parameters)
    return TritonCandidateProposal((candidate,), candidate.id)


class RmsQkvProjCandidateProvider:
    op_names = frozenset({"nn.rms_qkv_proj"})

    def propose(self, node, context):
        strict_fp = context.module.metadata.get("floating_point_contract") == "strict"
        return _proposal(context, SM90_PDL_RMS_QKV_IMPLEMENTATION, sm_count=context.target.machine.topology.sm_count,
                         **({"strict_fp": True} if strict_fp else {}))


class RopeKvCacheGqaDecodeCandidateProvider:
    op_names = frozenset({"nn.rope_kv_cache_gqa_decode"})

    def propose(self, node, context):
        state = logical_type(context.module.node_map[node.inputs[5]].type)
        cache = paged_attention_state_config_from_type(state)
        spec = SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION
        parameters = spec.parameters
        page_tile = cache.block_size & -cache.block_size
        warp_rows = (32 // min(32, max(1, cache.head_dim // 8))) * parameters["num_warps"]
        small_cache = cache.block_size < parameters["prefetch_n"] or min(parameters["block_n"], page_tile) < warp_rows
        return _proposal(context, spec, sm_count=context.target.machine.topology.sm_count,
                         **({"small_cache_fallback": True} if small_cache else {}))


class RopeKvCacheGqaDecodeDistribution(BroadcastCandidateProvider):
    def _enumerate_candidates(self, context):
        candidate, = super()._enumerate_candidates(context)
        layer, advance = (context.module.node_map[key].type for key in context.source_call.inputs[-2:])
        return (replace(candidate, input_types=(*candidate.input_types[:-2], layer, advance)),)


class RmsQkvProjDistribution(BroadcastCandidateProvider):
    def _enumerate_candidates(self, context):
        candidate, = super()._enumerate_candidates(context)
        if len(context.source_call.inputs) == 9:
            layer = context.module.node_map[context.source_call.inputs[-1]].type
            candidate = replace(candidate, input_types=(*candidate.input_types[:-1], layer))
        return (candidate,)


def _shape(binding):
    return _static_shape(binding["abi"], "logical_shape")


def _cache_view(raw, views):
    cache, *fields = _buffers(raw, "inputs", "state")
    cache_shape = _shape(cache)
    pages, layers, _, block_size, kv_heads, _ = cache_shape
    views["cache"] = (cache, (VectorType(DType.BFLOAT16, (8,)), cache_shape))
    for name, binding, dtype in zip(("query_start_loc", "seq_lens", "slot_mapping", "block_table"), fields,
                                    (DType.INT32, DType.INT32, DType.INT64, DType.INT32), strict=True):
        views[name] = (binding, (dtype, _shape(binding)))
    return dict(num_pages=pages, num_layers=layers, block_size=block_size, num_kv_heads=kv_heads,
                layer_id=_scalar_expression(_buffer(raw, "inputs", "layer_id")))


def rms_qkv_proj_call(raw):
    parameters = raw["parameters"]
    single_round_qkv = parameters.get("single_round_qkv", False)
    if type(single_round_qkv) is not bool:
        raise CodegenError("PDL RMS QKV single_round_qkv must be a boolean.")
    if parameters.get("qkv_release_mode", "early") not in ("early", "mid_k"):
        raise CodegenError("Unsupported PDL RMS QKV release mode.")
    if parameters.get("load_policy", "tl") not in (
        "tl", "no_alloc_l2_128b", "no_alloc_ef_128b", "no_alloc_ef_256b", "no_alloc_l2_256b", "evict_first_l2_256b",
    ):
        raise CodegenError("Unsupported PDL RMS QKV weight load policy.")
    names = ("hidden", "norm_weight", "q_weight", "k_weight", "v_weight")
    inputs = {name: _buffer(raw, "inputs", name) for name in names}
    fused = any(parameter["formal"] == "state" for parameter in raw["inputs"])
    output_names = ("q",) if fused else ("q", "k", "v")
    outputs = {name: _buffer(raw, "outputs", f"result_{index}") for index, name in enumerate(output_names)}
    views = {name: (binding, (DType.BFLOAT16, _shape(binding))) for name, binding in {**inputs, **outputs}.items()}
    rows, width = _shape(inputs["hidden"])
    q, k, v = (_shape(inputs[name])[0] for name in names[2:])
    tile = raw["parameters"]["tile_n"]
    if rows != 1 or any(n % tile for n in (q, k, v)) or fused and tile % 2:
        raise CodegenError("RMS QKV projection requires whole output tiles and one activation row.")
    writable = output_names
    geometry = {}
    if fused:
        _, heads, head_dim = _shape(outputs["q"])
        geometry = _cache_view(raw, views)
        for name in ("cosine", "sine"):
            binding = _buffer(raw, "inputs", name)
            views[name] = (binding, (DType.FLOAT32, _shape(binding)))
        geometry.update(head_dim=head_dim, num_q_heads=heads, rotary_dim=views["cosine"][1][1][-1])
        writable += ("cache",)
    pointers = _checked_native_views(raw, views, writable=writable, label="RMS QKV",
                                     alignment=1, layer_slices=names[1:], state_aliases=fused)
    prefetch = all(inputs[name]["abi"]["storage"] in ("rdata", "parameter") for name in names[1:])
    stream_weights = prefetch and all(inputs[name]["abi"]["pool_byte_offset"] % 16 == 0 for name in names[2:])
    return {**pointers, **geometry, "fused_rope_kv": fused, "pdl_prefetch_weights": prefetch,
            "stream_weights": stream_weights,
            "single_round_qkv": single_round_qkv and not bool(parameters.get("strict_fp", False)),
            "width": width, "n_q": q, "n_k": k, "n_total": q + k + v,
            "epsilon": raw["semantic_attrs"]["epsilon"],
            "round_before_scale": raw["semantic_attrs"]["round_before_scale"]}


def rope_kv_cache_gqa_decode_call(raw):
    names = ("key", "value", "cosine", "sine")
    present = tuple(bool(_parameter(raw, "inputs", name).get("buffers")) for name in names)
    if any(present) != all(present):
        raise CodegenError("PDL GQA requires all four RoPE operands or an appended cache state.")
    pre_rotated = not any(present)
    names = ("query",) if pre_rotated else ("query", *names)
    inputs = {name: _buffer(raw, "inputs", name) for name in names}
    views = {name: (binding, (DType.FLOAT32 if name in {"cosine", "sine"} else DType.BFLOAT16, _shape(binding)))
             for name, binding in inputs.items()}
    geometry = _cache_view(raw, views)
    block_size = geometry["block_size"]
    _, heads, width = _shape(inputs["query"])
    head_group = heads // geometry["num_kv_heads"]
    parameters = raw["parameters"]
    adaptive_prefix = parameters.get("adaptive_prefix", False)
    if adaptive_prefix is not False and adaptive_prefix not in ("two_tiles", "three_tiles", "four_tiles"):
        raise CodegenError("Unsupported PDL GQA adaptive prefix.")
    if type(parameters.get("adaptive_prefix_noinline", False)) is not bool:
        raise CodegenError("PDL GQA adaptive prefix noinline must be a bool.")
    small_cache = parameters.get("small_cache_fallback", False)
    release_mode = parameters.get("oproj_release_mode", "early")
    handoff_chunks = parameters.get("oproj_handoff_chunks", 4)
    cache_mode = parameters.get("oproj_cache_mode")
    if release_mode not in ("early", "mid_handoff", "after_gqa"):
        raise CodegenError("Unsupported PDL GQA output projection release mode.")
    if type(handoff_chunks) is not int or handoff_chunks not in (1, 4):
        raise CodegenError("PDL GQA output projection requires one or four handoff chunks.")
    if cache_mode not in (None, "evict_first", "l2_256b", "no_alloc_256b", "no_alloc_ef_256b", "ef_hint_256b"):
        raise CodegenError("Unsupported PDL GQA output projection cache mode.")
    group_gqa = "q_heads_per_cta" not in parameters and parameters.get("group_gqa", False) and 1 < head_group <= 8
    requested = parameters.get("q_heads_per_cta", 1)
    if requested not in (1, 2, 4, 8):
        raise CodegenError("PDL GQA requires 1, 2, 4 or 8 query heads per CTA.")
    q_heads_per_cta = head_group if group_gqa else min(requested, head_group & -head_group)
    rotary = 0 if pre_rotated else _shape(inputs["cosine"])[-1]
    # A tile must divide the page and have a power-of-two length for tl.arange.
    block_n = min(parameters["block_n"], block_size & -block_size)
    requested_prefetch = parameters.get("prefetch_n", block_n)
    prefetch_n = min(requested_prefetch, block_size & -block_size)
    legacy_2d = parameters.get("use_2d_softmax", False) and block_n == prefetch_n
    softmax_mode = "1d" if small_cache else parameters.get("softmax_mode", "2d" if legacy_2d else "1d")
    sliced = softmax_mode in ("quad_2d_1d_tail", "tri_2d_1d_tail")
    if sliced:
        prefetch_n = requested_prefetch
    elif prefetch_n < 1 or prefetch_n & (prefetch_n - 1):
        raise CodegenError("PDL GQA requires a power-of-two history prefetch.")
    if width & (width - 1) or not 16 <= width <= 256 or block_n < 1 or block_n & (block_n - 1):
        raise CodegenError("PDL GQA requires complete page tiles and power-of-two head widths.")
    requested_chunk = parameters.get("chunk_n", block_n)
    if type(requested_chunk) is not int:
        raise CodegenError("PDL GQA requires a power-of-two history chunk.")
    chunk_n = min(requested_chunk, prefetch_n, block_n)
    if chunk_n < 1 or chunk_n & (chunk_n - 1):
        raise CodegenError("PDL GQA requires a power-of-two history chunk.")
    if not sliced and softmax_mode not in ("local_chunked", "1d_chunked", "1d", "2d", "2d_1d_tail"):
        raise CodegenError(f"Unsupported PDL GQA softmax mode {softmax_mode!r}.")
    slice_n = parameters.get("slice_n", 64)
    split_kv = 1 if small_cache else parameters.get("split_kv", 1)
    if type(split_kv) is not int or split_kv not in (1, 2, 4) or (
        split_kv > 1 and (not sliced or requested not in (1, 4) or q_heads_per_cta != requested
                          or q_heads_per_cta > 1 and parameters.get("fuse_output_projection", False))
    ):
        raise CodegenError("PDL Split-KV requires sliced softmax and one or four heads per CTA without grouped output fusion.")
    if type(slice_n) is not int or (slice_n not in (16, 32, 64, 128) and not (split_kv > 1 and slice_n == 8)):
        raise CodegenError("PDL GQA requires a supported power-of-two history slice.")
    if sliced:
        warp_rows = (32 // min(32, width // 8)) * parameters.get("num_warps", 4)
        if (q_heads_per_cta not in (1, 2, 4) or requested not in (1, 2, 4)
            or block_n not in (32, 64) or block_n < warp_rows or slice_n < warp_rows
            or not 1 <= prefetch_n <= block_size or prefetch_n % block_n
            or prefetch_n % (split_kv * slice_n)
        ):
            raise CodegenError("PDL GQA sliced softmax requires whole slice and tail tiles with a row per warp lane.")
    if softmax_mode == "2d" and block_n != prefetch_n:
        raise CodegenError("PDL GQA 2D softmax requires matching history and overflow tiles.")
    if softmax_mode == "2d_1d_tail" and (
        prefetch_n not in (64, 128, 256)
        or block_n not in (32, 64)
        or q_heads_per_cta not in (1, 2, 4)
    ):
        raise CodegenError("PDL GQA 2D prefix requires 64, 128 or 256 history rows, a 32- or 64-row tail, and one, two or four heads per CTA.")
    result = _buffer(raw, "outputs", "result_0")
    views["result"] = (result, (DType.BFLOAT16, _shape(result)))
    writable = ("result", "query_start_loc", "seq_lens", "slot_mapping")
    if not pre_rotated:
        writable += ("cache",)
    inline = any(parameter["formal"] == "gqa_arrival_counter" for parameter in raw.get("workspaces", ()))
    if inline:
        binding = _buffer(raw, "workspaces", "gqa_arrival_counter")
        views["gqa_arrival_counter"] = (binding, (DType.INT32, (1,)))
        writable += ("gqa_arrival_counter",)
    if split_kv > 1:
        for name, dtype, shape in (
            ("gqa_split_partials", DType.FLOAT32, (heads, split_kv, width + 4)),
            ("gqa_split_arrival", DType.INT32, (heads,)),
        ):
            views[name] = (_buffer(raw, "workspaces", name), (dtype, shape))
            writable += (name,)
    workspaces = {parameter["formal"] for parameter in raw.get("workspaces", ())}
    if {"pdl_layer_epoch", "gqa_oproj_ready"} <= workspaces:
        for name, size in (("pdl_layer_epoch", 1), ("gqa_oproj_ready", 4)):
            views[name] = (_buffer(raw, "workspaces", name), (DType.INT64, (size,)))
            writable += (name,)
    pointers = _checked_native_views(raw, views, writable=writable,
                                     label="RoPE PDL GQA", alignment=1)
    return {**pointers, **geometry, "group_gqa": group_gqa, "pre_rotated": pre_rotated,
            "fuse_output_projection": parameters.get("fuse_output_projection", False) and not small_cache,
            "oproj_release_mode": release_mode, "oproj_handoff_chunks": handoff_chunks,
            "oproj_cache_mode": cache_mode, "sm_count": parameters.get("sm_count"),
            "q_heads_per_cta": q_heads_per_cta, "inline_advance_seq": inline,
            "chunk_n": chunk_n, "slice_n": slice_n, "split_kv": split_kv,
            "softmax_mode": softmax_mode, "use_2d_softmax": softmax_mode == "2d",
            "block_n": block_n, "prefetch_n": prefetch_n, "num_q_heads": heads, "head_dim": width, "rotary_dim": rotary,
            "scale": raw["semantic_attrs"]["scale"] or width ** -0.5,
            "advance": _scalar_expression(_buffer(raw, "inputs", "advance_sequence"))}
