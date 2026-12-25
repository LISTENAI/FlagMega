# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Call fusions and launch flags of the Hexagon C++ backend.

A Hexagon program is one sequential call list, so a call can hand its result
to the next one in a cheaper form than a DDR round trip: packed HMX tiles in
VTCM, FP16 rows, or an epilogue that the projection runs while it stores. The
passes here only read the call list (families, shapes, buffer expressions and
their last reader) and set flags on the calls; the kernels check the pointers
and the shapes again at run time and otherwise take the unfused path.

The renderer calls ``apply_hexagon_fusions`` once per entry descriptor, for
decode and prefill programs alike.
"""

from __future__ import annotations

import re

from flagmega.codegen.cpp.hexagon_kernel_plan import STEP_ROWS, plan_hexagon_kernels, plan_layout

# Kernels of a Hexagon program that keep a prefill call's rows independent of
# each other (padded rows cannot reach a prompt row), and the stateful ones
# whose Hexagon templates honor valid_rows (state advanced by the prompt rows only,
# padded rows kept finite). A program claims valid-rows/v1 only when every
# kernel is one of these: any other stateful kernel would advance by all rows.
_ROW_LOCAL_FAMILIES = frozenset({
    "block_fp8", "broadcast_to", "dense_matmul", "elementwise", "embedding", "greedy_sample", "interleaved_projection",
    "matmul_glu", "norm_apply", "norm_stats", "pad", "paged_attention_combine", "paged_attention_partial", "reduce_sum",
    "rotary_embedding", "routed_experts", "slice", "tensor_transform",
})
_VALID_ROWS_KERNELS = frozenset({
    ("qkv_rope_with_cache", "decode"), ("gdn_convolution", "persistent"), ("gdn_recurrent", "persistent"),
})


def _embedding_panels(descriptor) -> bool:
    """A program whose embeddings all read Q8_0 / Q6_K matrices honors embedding-panels/v1 (launch flag bit 2: the
    matrix is another session's LM head in its panel layout, kquant_hvx.h)."""
    embeddings = [call for call in descriptor.get("render_calls", ()) if call["family"] == "embedding"]
    return bool(embeddings) and all(call.get("weight_encoding") in ("Q8_0", "Q6_K") for call in embeddings)


def _valid_rows(descriptor) -> bool:
    calls = descriptor.get("render_calls", ())
    return bool(calls) and all(
        call["family"] in _ROW_LOCAL_FAMILIES
        or (call["family"], call.get("variant")) in _VALID_ROWS_KERNELS for call in calls)


def _call_owner(call) -> str | None:
    """The device function a call belongs to, from its symbol; None for a call without an ordinal."""
    ordinal = call.get("ordinal")
    symbol = str(call.get("symbol", ""))
    marker = f"_call_{ordinal}_"
    return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None


# Rows of one program (2048) times the four hyper-connection streams; stream_rows_max in math_hvx.h.
HEXAGON_STREAM_ROWS = 8192


def _pair_add_row_stats(descriptor) -> None:
    """Hexagon: an FP32 add whose result the next call of the same function
    reduces to per-row square sums (norm_stats/local, RMS) computes those sums
    itself while it writes the rows; the norm_stats call then copies them.

    The pair is recognized from the call list alone: consecutive ordinals of
    one device function, the add's result expression is the statistics'
    source, and the shapes agree (rows x columns, columns a multiple of 32).
    Both kernels still check density at run time; the statistics kernel
    computes its own sums whenever the published ones do not match.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    for index, add in enumerate(calls):
        if (add.get("family") != "elementwise" or add.get("variant") != "add" or add.get("fusion_lines")
                or _call_owner(add) is None):
            continue
        following = by_position.get((_call_owner(add), int(add["ordinal"]) + 1))
        if following is None:
            continue
        stats = calls[following]
        rows, columns = stats.get("outer_capacity"), stats.get("reduction_capacity")
        if (stats.get("family") != "norm_stats" or stats.get("variant") != "local" or stats.get("use_mean")
                or stats.get("source") != add.get("result") or not isinstance(rows, int)
                or not isinstance(columns, int) or columns % 32 or rows > HEXAGON_STREAM_ROWS
                or rows * columns != add.get("local_capacity")):
            continue
        add["row_stats_rows"], add["row_stats_columns"] = rows, columns
        stats["row_stats_from_add"] = True
        calls[index], calls[following] = add, stats
    descriptor["render_calls"] = calls


def _call_input_refs(call: dict) -> list[str]:
    """Return exact buffer-expression strings read by a Hexagon kernel call."""
    refs: list[str] = []
    for key in (
        "source", "lhs", "rhs", "input", "value", "value_row", "stats", "query", "key", "qkv", "qkv_raw",
        "projection_input", "projection_raw", "z", "x", "shared", "hidden", "slots", "weight", "indices",
        "logits", "partial_accumulator", "partial_sum", "partial_max", "gate",
    ):
        val = call.get(key)
        if isinstance(val, str) and val:
            refs.append(val)
    ptrs = call.get("pointers")
    if isinstance(ptrs, dict):
        for val in ptrs.values():
            if isinstance(val, str) and val:
                refs.append(val)
    for sub_key in ("q", "k", "v"):
        sub = call.get(sub_key)
        if isinstance(sub, dict):
            for key in ("input", "stats", "scale", "bias", "cosine", "sine"):
                val = sub.get(key)
                if isinstance(val, str) and val:
                    refs.append(val)
    return refs


def _buffer_dead_after(fn_list: list[tuple[int, dict]], after_pos: int, buf_expr: object) -> bool:
    """True iff `buf_expr` is a scratch buffer (block_local_data / workspace) never read after `after_pos`."""
    if not isinstance(buf_expr, str) or ("block_local_data" not in buf_expr and "workspace" not in buf_expr):
        return False
    for _, later in fn_list[after_pos + 1:]:
        if buf_expr in _call_input_refs(later):
            return False
        if later.get("result") == buf_expr or later.get("output") == buf_expr:
            return True
        if later.get("family") == "paged_attention_partial":
            for out_k in ("partial_max", "partial_sum", "partial_accumulator"):
                v = later.get(out_k)
                if isinstance(v, str) and buf_expr in v:
                    return True
    return True


def _w8a8_consumer_fwht(call: dict) -> bool | None:
    """If `call` is guaranteed to take the v81 W8A8 HMX path (with single-group K <= 4096),
    return its `use_fwht` flag (`True` for Q6_K/Q8_0, `False` for Q4_K/Q5_K); else `None`."""
    if call.get("family") not in ("block_fp8", "matmul_glu") or call.get("variant") != "simt":
        return None
    if call.get("activation_quantization") != "fp16_hmx":
        return None
    enc = call.get("weight_encoding")
    if enc not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
        return None
    rows = call.get("local_m", 1)
    k = call.get("k")
    n = call.get("local_n_capacity")
    unit_k = 64 if enc == "Q8_0" else (512 if enc == "Q6_K" else 256)
    if (not isinstance(rows, int) or rows < 128 or rows % 64
            or not isinstance(k, int) or k < 64 or k > 4096 or k % unit_k
            or not isinstance(n, int) or n < 64 or n % 64):
        return None
    return enc in ("Q6_K", "Q8_0")


def _pair_qkv_norm_stats(descriptor) -> None:
    """Hexagon: Q/K head-RMS norm_stats immediately preceding qkv_rope_with_cache
    may defer their square-sum computation into qkv_rope_with_cache's UDMA pass
    (eliminating 6-12 MB DDR re-reads per layer). Runtime pointer/shape checks
    keep fallback 100% safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for index, call in enumerate(calls):
        own = _call_owner(call)
        if own is not None and call.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((index, call))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
        for pos, (_idx_qkv, qkv) in enumerate(fn_list):
            if qkv.get("family") != "qkv_rope_with_cache" or qkv.get("variant") != "decode":
                continue
            qkv_ord = int(qkv["ordinal"])
            heads = [qkv.get("q"), qkv.get("k")]
            for back in (1, 2):
                if pos < back:
                    continue
                idx_st, st = fn_list[pos - back]
                if (int(st["ordinal"]) != qkv_ord - back
                        or st.get("family") != "norm_stats" or st.get("variant") != "local"
                        or st.get("use_mean") or st.get("row_stats_from_add")
                        or st.get("hc_defer_norm_stats")):
                    continue
                st_res = st.get("result")
                if not st_res:
                    continue
                # Verify st_res is never read by any call after qkv in this owner.
                if not _buffer_dead_after(fn_list, pos, st_res):
                    used_after = False
                    for _, later in fn_list[pos + 1:]:
                        if st_res in _call_input_refs(later):
                            used_after = True
                            break
                        if later.get("result") == st_res or later.get("output") == st_res:
                            break
                    if used_after:
                        continue
                for head in heads:
                    if not isinstance(head, dict):
                        continue
                    oc = head.get("outer_capacity")
                    hd = head.get("head_dim")
                    if (not head.get("use_mean") and not head.get("round_before_scale")
                            and isinstance(oc, int) and oc >= 1024
                            and isinstance(hd, int) and hd % 32 == 0 and head.get("apply_capacity") == hd
                            and st.get("source") == head.get("input")
                            and st_res == head.get("stats")
                            and st.get("outer_capacity") == oc
                            and st.get("reduction_capacity") == hd):
                        calls[idx_st]["qkv_defer_norm_stats"] = True
                        break
    descriptor["render_calls"] = calls


def _pair_glu_handoff(descriptor) -> None:
    """Hexagon: a matmul_glu call followed (next ordinal, same device function)
    by a block_fp8 projection may hand its output over as packed FP16
    activation tiles in VTCM. Flags only; the kernels check the pointers and
    shapes at run time and otherwise pack as before.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    for index, glu in enumerate(calls):
        if glu.get("family") != "matmul_glu" or _call_owner(glu) is None:
            continue
        after = by_position.get((_call_owner(glu), int(glu["ordinal"]) + 1))
        if after is None or calls[after].get("family") != "block_fp8":
            continue
        calls[index]["act_handoff_out"] = True
        calls[after]["act_handoff_in"] = True
    descriptor["render_calls"] = calls


def _pair_norm_handoff(descriptor) -> None:
    """Hexagon: a norm_apply call may hand its rows to the block_fp8 /
    matmul_glu calls after it in the same device function (until a
    gdn_recurrent, a paged_attention_partial or the next norm_apply) as
    packed FP16 activation tiles in VTCM. Flags only; the kernels check every
    row pointer at run time and otherwise pack as before.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = _call_owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    stops = {"gdn_recurrent", "paged_attention_partial", "norm_apply"}
    for index, norm in enumerate(calls):
        if norm.get("family") != "norm_apply" or _call_owner(norm) is None:
            continue
        own = _call_owner(norm)
        norm_ord = int(norm["ordinal"])
        ordinal, takers = norm_ord + 1, []
        while (own, ordinal) in by_position:
            after = calls[by_position[(own, ordinal)]]
            if after.get("family") in stops:
                break
            if after.get("family") in ("block_fp8", "matmul_glu", "interleaved_projection"):
                takers.append(by_position[(own, ordinal)])
            ordinal += 1
        if takers:
            calls[index]["act_handoff_out"] = True
            for taker in takers:
                calls[taker]["act_handoff_in"] = True
            norm_res = norm.get("result")
            fn_list = by_owner[own]
            real_takers = [t for t in takers if isinstance(norm_res, str) and norm_res in _call_input_refs(calls[t])]
            contiguous_takers = bool(real_takers) and all(
                int(calls[t]["ordinal"]) == norm_ord + 1 + i for i, t in enumerate(real_takers)
            )
            fwhts = [_w8a8_consumer_fwht(calls[t]) for t in real_takers]
            if (contiguous_takers and all(f is not None for f in fwhts) and len(set(fwhts)) == 1
                    and isinstance(norm_res, str) and ("block_local_data" in norm_res or "workspace" in norm_res)):
                last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == real_takers[-1]), None)
                if last_pos is not None and _buffer_dead_after(fn_list, last_pos, norm_res):
                    calls[index]["w8a8_skip_ddr_write"] = True
                    calls[index]["w8a8_handoff_fwht"] = bool(fwhts[0])
    descriptor["render_calls"] = calls


def _pair_gdn_handoff(descriptor) -> None:
    """Hexagon: a gdn_recurrent call followed (next ordinal, same device
    function) by a block_fp8 projection may hand its normalized rows over as
    packed FP16 activation tiles in VTCM. Flags only (checked at run time).
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = _call_owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    stops = {"gdn_recurrent", "paged_attention_partial", "norm_apply", "routed_experts"}
    for index, rec in enumerate(calls):
        if rec.get("family") != "gdn_recurrent" or _call_owner(rec) is None:
            continue
        own = _call_owner(rec)
        rec_ord = int(rec["ordinal"])
        ordinal, takers = rec_ord + 1, []
        while (own, ordinal) in by_position:
            after_idx = by_position[(own, ordinal)]
            after = calls[after_idx]
            if after.get("family") in stops:
                break
            if after.get("family") == "block_fp8":
                takers.append(after_idx)
            ordinal += 1
        if takers:
            calls[index]["act_handoff_out"] = True
            for taker in takers:
                calls[taker]["act_handoff_in"] = True
            rec_res = rec.get("result")
            if len(takers) == 1 and int(calls[takers[0]]["ordinal"]) == rec_ord + 1:
                fw = _w8a8_consumer_fwht(calls[takers[0]])
                if (fw is not None and isinstance(rec_res, str)
                        and ("block_local_data" in rec_res or "workspace" in rec_res)):
                    fn_list = by_owner[own]
                    last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == takers[0]), None)
                    if last_pos is not None and _buffer_dead_after(fn_list, last_pos, rec_res):
                        calls[index]["w8a8_skip_ddr_write"] = True
                        calls[index]["w8a8_handoff_fwht"] = bool(fw)
    descriptor["render_calls"] = calls


def _is_w8a8_mm(call: dict, rows: int, cols: int, *, min_bytes: int = 0) -> bool:
    if call.get("family") != "block_fp8" or call.get("variant") != "simt":
        return False
    if call.get("activation_quantization") != "fp16_hmx":
        return False
    enc = call.get("weight_encoding")
    if enc not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
        return False
    unit_k = 64 if enc == "Q8_0" else (512 if enc == "Q6_K" else 256)
    k = call.get("k")
    return (call.get("local_m", 1) == rows and call.get("local_n_capacity") == cols
            and isinstance(k, int) and k >= 64 and k % unit_k == 0
            and rows >= 128 and rows % 64 == 0 and cols >= 64 and cols % 64 == 0
            and rows * cols * 2 >= min_bytes)


def _group_calls_by_owner(calls: list[dict]) -> dict[str, list[tuple[int, dict]]]:
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = _call_owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    return by_owner


def _mark_w8a8_producer_fp16(
    calls: list[dict],
    fn_list: list[tuple[int, dict]],
    pos: int,
    buf: object,
    rows: int,
    cols: int,
    *,
    min_bytes: int = 0,
    skip_deferred_qkv_stats: bool = False,
) -> None:
    if not isinstance(buf, str) or not _buffer_dead_after(fn_list, pos, buf):
        return
    for back in range(pos - 1, -1, -1):
        idx_p, p = fn_list[back]
        if p.get("result") == buf:
            if _is_w8a8_mm(p, rows, cols, min_bytes=min_bytes):
                calls[idx_p]["w8a8_fp16_out"] = True
            return
        if (skip_deferred_qkv_stats and p.get("family") == "norm_stats" and p.get("source") == buf
                and p.get("qkv_defer_norm_stats")
                and isinstance(p.get("outer_capacity"), int) and p["outer_capacity"] >= 1024):
            continue
        if buf in _call_input_refs(p):
            return


def _pair_gdn_conv_fp16(calls: list[dict], fn_list: list[tuple[int, dict]], pos: int, idx_c: int, c: dict) -> None:
    tokens = c.get("tokens", 1)
    ch = c.get("local_capacity", 0)
    if (not isinstance(tokens, int) or tokens < 128 or tokens % 64 != 0
            or not isinstance(ch, int) or ch < 512 or ch % 512 != 0
            or ch * 4 > 0xffff or c.get("history", 0) <= 0
            or tokens * ch * 2 < 2 * 1024 * 1024):
        return
    _mark_w8a8_producer_fp16(calls, fn_list, pos, c.get("qkv"), tokens, ch)
    conv_res = c.get("result")
    if not isinstance(conv_res, str):
        return
    for fwd in range(pos + 1, len(fn_list)):
        _idx_r, r = fn_list[fwd]
        if r.get("result") == conv_res or r.get("output") == conv_res:
            return
        if conv_res in _call_input_refs(r):
            rec_qkv = r.get("qkv_raw") or r.get("qkv")
            if (r.get("family") == "gdn_recurrent" and r.get("variant") == "persistent"
                    and rec_qkv == conv_res and r.get("tokens") == tokens
                    and r.get("key_dim") == 128 and r.get("value_dim") == 128
                    and isinstance(r.get("value_heads"), int) and 0 < r["value_heads"] <= 32
                    and _buffer_dead_after(fn_list, fwd, conv_res)):
                calls[idx_c]["w8a8_fp16_out"] = True
            return


def _pair_gdn_rec_fp16(calls: list[dict], fn_list: list[tuple[int, dict]], pos: int, idx_c: int, c: dict) -> None:
    tokens = c.get("tokens", 1)
    vd = c.get("value_dim", 0)
    vh = c.get("value_heads", 0)
    if (not isinstance(tokens, int) or tokens < 128 or tokens % 64 != 0
            or not isinstance(vd, int) or vd <= 0 or vd % 64 != 0
            or not isinstance(vh, int) or vh <= 0 or vh > 32):
        return
    nv = vh * vd
    if nv % 64 != 0 or nv > 4096 or tokens * nv * 2 < 2 * 1024 * 1024:
        return
    if not calls[idx_c].get("act_handoff_out"):
        return
    if c.get("key_dim") == 128 and vd == 128 and nv * 4 <= 0xffff:
        calls[idx_c]["w8a8_core_fp16_out"] = True
    _mark_w8a8_producer_fp16(calls, fn_list, pos, c.get("z"), tokens, nv)


def _pair_gdn_fp16_io(descriptor) -> None:
    """Hexagon v81 W8A8: pair GDN prefill intermediates (in_proj_qkv -> gdn_conv ->
    gdn_recurrent and in_proj_z -> gdn_recurrent, plus gdn_recurrent core -> norm)
    for compact FP16 UDMA handoff, halving ~1.15 GiB/pass of LPDDR5X traffic on 4B.
    Runtime full-chunk (valid_rows == tokens) and pointer/shape checks keep fallback 100% safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    for fn_list in _group_calls_by_owner(calls).values():
        for pos, (idx_c, c) in enumerate(fn_list):
            fam = c.get("family")
            if fam == "gdn_convolution" and c.get("variant") == "persistent":
                _pair_gdn_conv_fp16(calls, fn_list, pos, idx_c, c)
            elif fam == "gdn_recurrent" and c.get("variant") == "persistent":
                _pair_gdn_rec_fp16(calls, fn_list, pos, idx_c, c)
    descriptor["render_calls"] = calls


def _pair_gate_handoff(descriptor) -> None:
    """Hexagon: an elementwise mul call (the attention output gate) followed
    (next ordinal, same device function) by a block_fp8 projection may hand
    its rows over as packed FP16 activation tiles in VTCM; it gets the
    projection's K as its row width. Flags only (checked at run time).
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = _call_owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    for index, gate in enumerate(calls):
        if gate.get("family") != "elementwise" or gate.get("variant") != "mul" or _call_owner(gate) is None:
            continue
        own = _call_owner(gate)
        after = by_position.get((own, int(gate["ordinal"]) + 1))
        if after is None or calls[after].get("family") != "block_fp8" or not isinstance(calls[after].get("k"), int):
            continue
        calls[index]["handoff_width"] = calls[after]["k"]
        calls[after]["act_handoff_in"] = True
        fw = _w8a8_consumer_fwht(calls[after])
        gate_res = gate.get("result")
        if fw is not None and isinstance(gate_res, str) and "block_local_data" in gate_res:
            fn_list = by_owner[own]
            last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == after), None)
            if last_pos is not None and _buffer_dead_after(fn_list, last_pos, gate_res):
                calls[index]["w8a8_skip_ddr_write"] = True
                calls[index]["w8a8_handoff_fwht"] = bool(fw)
    descriptor["render_calls"] = calls


def _wire_paired_epilogues(descriptor: dict, paired_symbols: dict[str, tuple[str, str]]) -> None:
    if not paired_symbols:
        return

    def wire_events(events):
        events = [dict(ev) for ev in events]
        for i, ev in enumerate(events):
            sym = str(ev.get("symbol", ""))
            if sym not in paired_symbols:
                continue
            target_sym, arm_sym = paired_symbols[sym]
            for j in range(i + 1, len(events)):
                if events[j].get("kind") == "barrier":
                    continue
                if str(events[j].get("symbol", "")) == target_sym:
                    ev["arm_epilogue_symbol"] = arm_sym
                    ev["arm_epilogue_arguments"] = events[j].get("arguments", "")
                    events[i] = ev
                break
        return events

    if "entry_events" in descriptor:
        descriptor["entry_events"] = wire_events(descriptor["entry_events"])
    if "device_functions" in descriptor:
        dev_fns = []
        for fn in descriptor["device_functions"]:
            fn = dict(fn)
            sched = dict(fn.get("schedule", {}))
            if "consumer_events" in sched:
                sched["consumer_events"] = wire_events(sched["consumer_events"])
            fn["schedule"] = sched
            dev_fns.append(fn)
        descriptor["device_functions"] = dev_fns


def _pair_combine_into_gate(calls, by_position, by_owner, index, comb, after, mm) -> None:
    k = mm.get("handoff_width")
    cap = comb.get("local_capacity")
    if not (isinstance(k, int) and k >= 64 and k % 64 == 0 and k % comb["head_dim"] == 0
            and comb["head_dim"] % 64 == 0 and isinstance(cap, int) and cap % k == 0):
        return
    own = _call_owner(comb)
    rows = cap // k
    comb_res = comb.get("result")
    fn_list = by_owner[own]
    last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == after), None)
    before = by_position.get((own, int(comb["ordinal"]) - 1))
    if (rows >= 128 and rows % 64 == 0 and isinstance(comb_res, str)
            and mm.get("lhs") == comb_res and mm.get("rhs") != comb_res
            and last_pos is not None and _buffer_dead_after(fn_list, last_pos, comb_res)
            and before is not None and calls[before].get("family") == "paged_attention_partial"
            and calls[before].get("context_shards") == 1):
        calls[index]["handoff_rows"] = rows
        calls[index]["handoff_width"] = k
        calls[index]["fuse_into_partial_fp16_ddr"] = True


def _pair_combine_handoff(descriptor) -> None:
    """Hexagon: a single-shard paged_attention_combine followed (next ordinal,
    same device function) by a block_fp8 projection (o_proj) may hand its
    rows over as packed FP16 activation tiles in VTCM."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner = _group_calls_by_owner(calls)
    for index, comb in enumerate(calls):
        if (comb.get("family") != "paged_attention_combine" or comb.get("context_shards") != 1
                or not isinstance(comb.get("head_dim"), int) or comb["head_dim"] % 32
                or _call_owner(comb) is None):
            continue
        own = _call_owner(comb)
        after = by_position.get((own, int(comb["ordinal"]) + 1))
        if after is None:
            continue
        mm = calls[after]
        if mm.get("family") == "elementwise" and mm.get("variant") == "mul" and mm.get("w8a8_skip_ddr_write"):
            _pair_combine_into_gate(calls, by_position, by_owner, index, comb, after, mm)
            continue
        rows, k = mm.get("local_m", 1), mm.get("k")
        if (mm.get("family") != "block_fp8" or not isinstance(rows, int) or rows <= 64 or rows % 32
                or not isinstance(k, int) or k % comb["head_dim"] or rows * k != comb.get("local_capacity")):
            continue
        calls[index]["act_handoff_out"] = True
        calls[index]["handoff_rows"] = rows
        calls[index]["handoff_width"] = k
        calls[after]["act_handoff_in"] = True
        fw = _w8a8_consumer_fwht(mm)
        comb_res = comb.get("result")
        if fw is not None and isinstance(comb_res, str) and "block_local_data" in comb_res:
            fn_list = by_owner[own]
            last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == after), None)
            if last_pos is not None and _buffer_dead_after(fn_list, last_pos, comb_res):
                calls[index]["w8a8_skip_ddr_write"] = True
                calls[index]["w8a8_handoff_fwht"] = bool(fw)
                before = by_position.get((own, int(comb["ordinal"]) - 1))
                if (not fw and rows >= 128 and rows % 64 == 0 and k >= 64 and k % 64 == 0
                        and k <= 4096 and comb["head_dim"] % 64 == 0
                        and before is not None and calls[before].get("family") == "paged_attention_partial"
                        and calls[before].get("context_shards") == 1):
                    calls[index]["fuse_into_partial"] = True
    descriptor["render_calls"] = calls

    paired_combine = {}
    for comb in calls:
        if not (comb.get("fuse_into_partial") or comb.get("fuse_into_partial_fp16_ddr")):
            continue
        before = by_position.get((_call_owner(comb), int(comb["ordinal"]) - 1))
        if before is not None:
            paired_combine[str(calls[before]["symbol"])] = (str(comb["symbol"]), f"{comb['symbol']}__arm_combine")
    _wire_paired_epilogues(descriptor, paired_combine)


def _substr_dead_after(fn_list: list[tuple[int, dict]], start_pos: int, buf_expr: str) -> bool:
    for _, later in fn_list[start_pos:]:
        if any(buf_expr in ref for ref in _call_input_refs(later)):
            return False
        if later.get("result") == buf_expr or later.get("output") == buf_expr:
            return True
    return True


def _pair_standalone_rope_fp16(calls: list[dict], fn_list: list[tuple[int, dict]], pos: int, idx_c: int, c: dict):
    # Standalone RoPE (no-QK-Norm models like MiniCPM5-15B): pair Q_proj -> rope -> paged_attention_partial
    # for compact FP16 UDMA IO + g_q_max_board (eliminating L2 flushes, scan_q, and half of Q DDR traffic).
    hd = c.get("head_dim", 0)
    rot = c.get("rotary_dim", hd)
    cap = c.get("local_capacity", 0)
    q_out = c.get("result")
    if (not isinstance(hd, int) or hd <= 0 or hd % 64 != 0
            or not isinstance(rot, int) or rot <= 0 or rot % 64 != 0 or rot > hd
            or not isinstance(cap, int) or cap * 4 < 2 * 1024 * 1024
            or not isinstance(q_out, str) or ("block_local_data" not in q_out and "workspace" not in q_out)
            or pos + 1 >= len(fn_list)):
        return
    _idx_r, r = fn_list[pos + 1]
    if (int(r["ordinal"]) != int(c["ordinal"]) + 1
            or r.get("family") != "paged_attention_partial"
            or r.get("context_shards") != 1
            or r.get("head_dim") != hd
            or q_out not in str(r.get("query", ""))):
        return
    qh = r.get("num_query_heads", 0)
    if not isinstance(qh, int) or qh <= 0 or cap % (qh * hd) != 0:
        return
    tokens = cap // (qh * hd)
    if tokens < 128 or tokens % 64 != 0 or r.get("local_capacity") != tokens * qh:
        return
    if _substr_dead_after(fn_list, pos + 2, q_out):
        calls[idx_c]["w8a8_q_fp16_out"] = True
    _mark_w8a8_producer_fp16(calls, fn_list, pos, c.get("source"), tokens, qh * hd, min_bytes=1024 * 1024)


def _pair_qkv_rope_fp16(calls: list[dict], fn_list: list[tuple[int, dict]], pos: int, idx_c: int, c: dict):
    q, k, v = c.get("q"), c.get("k"), c.get("v")
    if not (isinstance(q, dict) and isinstance(k, dict) and isinstance(v, dict)):
        return
    tokens = c.get("num_tokens", 1)
    hd = q.get("head_dim", 0)
    kvh = c.get("num_kv_heads", 0)
    q_rot = q.get("rotary_dim", hd)
    k_rot = k.get("rotary_dim", k.get("head_dim", 0))
    if (q.get("use_mean") or k.get("use_mean") or q.get("round_before_scale") or k.get("round_before_scale")
            or not isinstance(tokens, int) or tokens < 128 or tokens % 64 != 0
            or not isinstance(hd, int) or hd <= 0 or hd % 64 != 0
            or k.get("head_dim") != hd or c.get("v_head_dim") != hd
            or q.get("apply_capacity") != hd or k.get("apply_capacity") != hd
            or q_rot != k_rot or not isinstance(q_rot, int) or q_rot % 64 != 0 or q_rot > hd
            or not isinstance(kvh, int) or kvh <= 0
            or not isinstance(q.get("outer_capacity"), int) or q["outer_capacity"] % tokens != 0
            or k.get("outer_capacity") != tokens * kvh
            or v.get("capacity") != tokens * kvh * hd):
        return
    qh = q["outer_capacity"] // tokens
    if qh <= 0 or qh > 256 or tokens * qh * hd * 4 < 1024 * 1024:
        return
    for buf, cols in ((q.get("input"), qh * hd), (k.get("input"), kvh * hd), (v.get("input"), kvh * hd)):
        _mark_w8a8_producer_fp16(
            calls, fn_list, pos, buf, tokens, cols, min_bytes=1024 * 1024, skip_deferred_qkv_stats=True
        )
    q_out = q.get("output")
    if isinstance(q_out, str) and ("block_local_data" in q_out or "workspace" in q_out) and pos + 1 < len(fn_list):
        _idx_r, r = fn_list[pos + 1]
        if (int(r["ordinal"]) == int(c["ordinal"]) + 1
                and r.get("family") == "paged_attention_partial"
                and r.get("context_shards") == 1
                and r.get("head_dim") == hd
                and r.get("num_query_heads") == qh
                and r.get("local_capacity") == tokens * qh
                and q_out in str(r.get("query", ""))
                and _substr_dead_after(fn_list, pos + 2, q_out)):
            calls[idx_c]["w8a8_q_fp16_out"] = True


def _pair_attn_fp16_io(descriptor) -> None:
    """Hexagon v81 W8A8: pair attention prefill intermediates (q/k/v_proj ->
    qkv_rope_with_cache -> paged_attention_partial) for compact FP16 UDMA handoff,
    halving up to 336 MB/pass of Q/K/V/Q_rot LPDDR5X traffic on 1.7B and 144 MB on 4B.
    Runtime full-chunk (valid_rows == tokens) and pointer/shape checks keep fallback 100% safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    for fn_list in _group_calls_by_owner(calls).values():
        for pos, (idx_c, c) in enumerate(fn_list):
            if c.get("family") == "rope" and c.get("variant") == "decode":
                _pair_standalone_rope_fp16(calls, fn_list, pos, idx_c, c)
            elif c.get("family") == "qkv_rope_with_cache" and c.get("variant") == "decode":
                _pair_qkv_rope_fp16(calls, fn_list, pos, idx_c, c)
    descriptor["render_calls"] = calls


def _hc_expr_refs(call: dict) -> list[str]:
    refs = []
    for k in ("source", "lhs", "rhs", "input", "query", "key", "value", "x", "shared", "hidden"):
        v = call.get(k)
        if isinstance(v, str) and v:
            refs.append(v)
    return refs


def _hc_is_dead_after(fn_list: list[tuple[int, dict]], after_pos: int, buf_expr: object) -> bool:
    if not isinstance(buf_expr, str) or "block_local_data" not in buf_expr:
        return False
    for _, c in fn_list[after_pos + 1:]:
        if buf_expr in _hc_expr_refs(c):
            return False
        if c.get("result") == buf_expr or c.get("output") == buf_expr:
            return True
    return True


def _bld_offset(expr: object) -> int | None:
    if not isinstance(expr, str) or "block_local_data" not in expr:
        return None
    m_off = re.search(r"\+\s*(\d+)", expr)
    return int(m_off.group(1)) if m_off else 0


def _find_hc_pack0(fn_list: list[tuple[int, dict]], pos: int, other_op: object, cap: int, claimed: set[int]):
    for back in range(pos - 1, -1, -1):
        ib, cb = fn_list[back]
        if cb.get("result") == other_op:
            if (ib not in claimed and cb.get("family") == "broadcast_to" and cb.get("variant") == "local"
                    and cb.get("source") is not None and cb.get("capacity") == cap):
                return back
            return None
        if other_op in _hc_expr_refs(cb):
            return None
    return None


def _pair_hc_pattern3(fn_list: list[tuple[int, dict]], claimed: set[int]) -> None:
    # Pattern 3: pack0(broadcast) ... pack1(broadcast) -> mul -> add
    for pos in range(len(fn_list) - 2):
        i1, c1 = fn_list[pos]
        i2, c2 = fn_list[pos + 1]
        i3, c3 = fn_list[pos + 2]
        if i1 in claimed or i2 in claimed or i3 in claimed:
            continue
        if int(c2["ordinal"]) != int(c1["ordinal"]) + 1 or int(c3["ordinal"]) != int(c2["ordinal"]) + 1:
            continue
        cap = c1.get("capacity")
        if (c1.get("family") != "broadcast_to" or c1.get("variant") != "local" or c1.get("source") is None
                or not isinstance(cap, int) or cap < 4096 or cap % 32 != 0):
            continue
        if (c2.get("family") != "elementwise" or c2.get("variant") != "mul" or c2.get("fusion_lines")
                or c2.get("local_capacity") != cap):
            continue
        if (c3.get("family") != "elementwise" or c3.get("variant") != "add" or c3.get("fusion_lines")
                or c3.get("local_capacity") != cap or c3.get("epilogue_mm_side") is not None):
            continue
        b1_res = c1.get("result")
        if c2.get("lhs") == b1_res:
            other_op = c2.get("rhs")
        elif c2.get("rhs") == b1_res:
            other_op = c2.get("lhs")
        else:
            continue
        c2_res = c2.get("result")
        if c2_res not in (c3.get("lhs"), c3.get("rhs")) or c3.get("result") == c2_res:
            continue
        if c3.get("result") == c1.get("source"):
            streams_op = c3.get("lhs") if c3.get("rhs") == c2_res else c3.get("rhs")
            if streams_op == c2_res or (isinstance(streams_op, str) and "block_local_data" in streams_op):
                continue
            o2, o3 = _bld_offset(c2_res), _bld_offset(c3.get("result"))
            if o2 is None or o3 is None or abs(o2 - o3) < cap:
                continue
        if not _hc_is_dead_after(fn_list, pos + 1, b1_res) or not _hc_is_dead_after(fn_list, pos + 2, c2_res):
            continue
        p0_pos = _find_hc_pack0(fn_list, pos, other_op, cap, claimed)
        if p0_pos is None or not _hc_is_dead_after(fn_list, pos + 1, other_op):
            continue
        i0, c0 = fn_list[p0_pos]
        c0["hc_defer_inj_m1"] = True
        c1["hc_defer_inj_m2"] = True
        c2["hc_defer_inj_mul"] = True
        c3["hc_consume_inj_add"] = True
        claimed.update((i0, i1, i2, i3))


def _pair_hc_pattern2(calls: list[dict], fn_list: list[tuple[int, dict]], claimed: set[int]) -> None:
    # Pattern 2: sigmoid(up) -> mul(norm, gate) -> reduce_sum -> scale
    for pos in range(len(fn_list) - 3):
        i0, c0 = fn_list[pos]
        i1, c1 = fn_list[pos + 1]
        i2, c2 = fn_list[pos + 2]
        i3, c3 = fn_list[pos + 3]
        if i0 in claimed or i1 in claimed or i2 in claimed or i3 in claimed:
            continue
        if (int(c1["ordinal"]) != int(c0["ordinal"]) + 1
                or int(c2["ordinal"]) != int(c1["ordinal"]) + 1
                or int(c3["ordinal"]) != int(c2["ordinal"]) + 1):
            continue
        cap = c0.get("local_capacity")
        if (c0.get("family") != "elementwise" or c0.get("variant") != "sigmoid" or c0.get("fusion_lines")
                or not isinstance(cap, int) or cap < 4096 or cap % 32 != 0):
            continue
        if (c1.get("family") != "elementwise" or c1.get("variant") != "mul" or c1.get("fusion_lines")
                or c1.get("local_capacity") != cap):
            continue
        if (c2.get("family") != "reduce_sum" or c2.get("variant") != "local" or c2.get("identity")
                or not isinstance(c2.get("rows"), int) or not isinstance(c2.get("capacity"), int)
                or c2["capacity"] < 2 or c2["rows"] * c2["capacity"] != cap):
            continue
        if (c3.get("family") != "elementwise" or c3.get("variant") != "scale" or c3.get("fusion_lines")
                or c3.get("local_capacity") != c2["rows"]):
            continue
        if (c0.get("result") not in (c1.get("lhs"), c1.get("rhs"))
                or c1.get("result") != c2.get("source")
                or c2.get("result") != c3.get("lhs")):
            continue
        if (not _hc_is_dead_after(fn_list, pos + 1, c0.get("result"))
                or not _hc_is_dead_after(fn_list, pos + 2, c1.get("result"))
                or not _hc_is_dead_after(fn_list, pos + 3, c2.get("result"))):
            continue
        c0["hc_defer_mix_sig"] = True
        c1["hc_defer_mix_mul"] = True
        c2["hc_defer_mix_red"] = True
        c3["hc_consume_mix_scale"] = True
        claimed.update((i0, i1, i2, i3))
        if pos >= 1:
            i_up, c_up = fn_list[pos - 1]
            up_buf = c0.get("lhs")
            up_rows, up_cols = c_up.get("local_m", 1), c_up.get("local_n_capacity")
            if (int(c0["ordinal"]) == int(c_up["ordinal"]) + 1
                    and c_up.get("result") == up_buf
                    and _hc_is_dead_after(fn_list, pos + 3, up_buf)
                    and isinstance(up_rows, int) and isinstance(up_cols, int)
                    and up_rows * up_cols == cap
                    and _is_w8a8_mm(c_up, up_rows, up_cols, min_bytes=1024 * 1024)):
                calls[i_up]["w8a8_fp16_out"] = True


def _pair_hc_pattern4_and_5(fn_list: list[tuple[int, dict]], pos: int, c0: dict, c1: dict, b_res, cap: int, claimed):
    if pos < 1:
        return
    inorm, c_norm = fn_list[pos - 1]
    other_op = c1.get("lhs") if c1.get("rhs") == b_res else c1.get("rhs")
    if not (inorm not in claimed
            and int(c0["ordinal"]) == int(c_norm["ordinal"]) + 1
            and c_norm.get("family") == "norm_apply" and c_norm.get("variant") == "local"
            and not c_norm.get("use_mean") and not c_norm.get("round_before_scale")
            and c_norm.get("local_capacity") == cap
            and isinstance(c_norm.get("normalization_size"), int)
            and c_norm["normalization_size"] >= 32
            and c_norm["normalization_size"] % 32 == 0
            and cap % c_norm["normalization_size"] == 0
            and c_norm.get("result") == other_op
            and _hc_is_dead_after(fn_list, pos + 1, other_op)):
        return
    # Verify c1.result does not overlap c_norm.source (exact same pointer is safe per-row; partial overlap is not).
    o_src, o_res = _bld_offset(c_norm.get("source")), _bld_offset(c1.get("result"))
    if not (c1.get("result") == c_norm.get("source") or o_src is None or o_res is None or abs(o_res - o_src) >= cap):
        return
    c_norm["act_handoff_out"] = False
    c_norm["hc_defer_norm_to_tile_mul"] = True
    claimed.add(inorm)
    if pos < 2:
        return
    istats, c_st = fn_list[pos - 2]
    norm_cols = c_norm["normalization_size"]
    norm_rows = cap // norm_cols
    shared_ok = (
        int(c_norm["ordinal"]) == int(c_st["ordinal"]) + 1
        and c_st.get("outer_capacity") == norm_rows
        and c_st.get("reduction_capacity") == norm_cols
        and c_st.get("source") == c_norm.get("source")
        and c_st.get("result") == c_norm.get("stats")
        and _hc_is_dead_after(fn_list, pos - 1, c_st.get("result"))
    )
    if not shared_ok:
        return
    if (istats not in claimed and c_st.get("family") == "norm_stats" and c_st.get("variant") == "local"
            and not c_st.get("use_mean") and not c_st.get("row_stats_from_add")):
        c_st["hc_defer_norm_stats"] = True
        claimed.add(istats)
    elif (pos >= 3 and c_st.get("row_stats_from_add")
            and fn_list[pos - 3][1].get("hc_consume_inj_add")
            and int(c_st["ordinal"]) == int(fn_list[pos - 3][1]["ordinal"]) + 1
            and c_st.get("source") == fn_list[pos - 3][1].get("result")):
        fn_list[pos - 3][1]["hc_defer_inj_add"] = True
        c_st["hc_defer_pending_stats"] = True


def _pair_hc_pattern1(fn_list: list[tuple[int, dict]], claimed: set[int]) -> None:
    # Pattern 1: broadcast_to(tile) -> elementwise/mul (+ Patterns 4 & 5)
    for pos in range(len(fn_list) - 1):
        i0, c0 = fn_list[pos]
        i1, c1 = fn_list[pos + 1]
        if i0 in claimed or i1 in claimed or int(c1["ordinal"]) != int(c0["ordinal"]) + 1:
            continue
        cap = c0.get("capacity")
        if (c0.get("family") != "broadcast_to" or c0.get("variant") != "local" or c0.get("source") is None
                or not isinstance(cap, int) or cap < 4096 or cap % 32 != 0):
            continue
        if (c1.get("family") != "elementwise" or c1.get("variant") != "mul" or c1.get("fusion_lines")
                or c1.get("local_capacity") != cap):
            continue
        b_res = c0.get("result")
        if b_res not in (c1.get("lhs"), c1.get("rhs")) or not _hc_is_dead_after(fn_list, pos + 1, b_res):
            continue
        tile = plan_layout(c0)[0]
        if tile is None or tile["mode"] != 2 or tile["stride"]:
            continue  # the fused kernel repeats one tile for every token
        c0["hc_defer_to_mul"] = True
        c1["hc_consume_tile_mul"] = True
        claimed.update((i0, i1))
        _pair_hc_pattern4_and_5(fn_list, pos, c0, c1, b_res, cap, claimed)


def _pair_hc_fusions(descriptor) -> None:
    """Hexagon: pair Hyper-Connections (HC=4) broadcast/sigmoid/mul/reduce/add chains
    into single-pass HVX kernels via runtime pointer boards (hc_fusion.h):
      1. broadcast_to(tile) + elementwise/mul
      2. sigmoid(up) + mul(norm, gate) + reduce_sum + scale
      3. broadcast_to(inj) + broadcast_to(blk) + mul + add (+ optional RMS row_stats)
      4. (norm_stats +) norm_apply + pattern 1
      5. pattern 3 + pattern 4
    Only defers dead block_local_data intermediates; kernels verify pointers at runtime."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    claimed: set[int] = set()
    for fn_list in _group_calls_by_owner(calls).values():
        _pair_hc_pattern3(fn_list, claimed)
        _pair_hc_pattern2(calls, fn_list, claimed)
        _pair_hc_pattern1(fn_list, claimed)
    descriptor["render_calls"] = calls


# The weights a Q8_0 product streams, as weights_next<K>(weight, rows) names them: the fields of one matrix.
def _next_load(call) -> dict | None:
    """What the product before ``call`` loads ahead for it; None when its kernel cannot take a stash."""
    family, variant = call.get("family"), call.get("variant")
    if family == "block_fp8" and variant == "simt" and call.get("weight_encoding") == "Q8_0":
        rows = call.get("local_n_capacity")
        if isinstance(rows, int) and rows >= 32 and rows % 32 == 0 and call["k"] % 64 == 0:
            return {"kind": "q8_0", "weight": call["weight"], "rows": rows, "columns": call["k"]}
    elif family == "matmul_glu" and variant == "simt" and call.get("weight_encoding") == "Q8_0":
        rows = call.get("local_n_capacity")
        if isinstance(rows, int) and rows >= 32 and rows % 32 == 0 and call["k"] % 64 == 0:
            return {"kind": "q8_0", "weight": call["gate_weight"], "rows": rows, "columns": call["k"]}
    elif family == "routed_experts" and variant == "hvx" and call.get("has_shared_gate"):
        return {"kind": "rows", "weight": call["pointers"]["router_weight"], "rows": call["experts"],
                "columns": call["hidden"]}
    elif family == "gdn_recurrent" and call.get("b_weight_encoding") is None and call.get("a_weight_encoding") is None:
        return {"kind": "rows", "weight": call["b_weight"], "rows": call["value_heads"],
                "columns": call["projection_dim"], "second": call["a_weight"]}
    return None


def _streams_weights(call) -> bool:
    """Whether ``call`` starts the loads of weights_next behind its own."""
    return call.get("family") == "gdn_recurrent" or (
        call.get("family") in ("block_fp8", "matmul_glu") and _next_load(call) is not None)


def _weightless(call) -> bool:
    """Vector work between two products that leaves the stash and the DMA queue alone."""
    return call.get("family") in ("elementwise", "broadcast_to", "gdn_convolution", "qkv_rope_with_cache")


def _hc_mix(calls, start):
    """The operators of one hyper-connection mix from its RMS statistics at ``start``, or None.

    norm_stats, norm_apply, tile, mul | down, scale, silu | up, sigmoid, mul, sum, scale | and, anywhere later,
    inject, scale, pad, sigmoid, (slice,) scale, broadcast. Returns (mix positions, inject positions, tokens).
    """
    def shape(position, family, variant=None, **fields):
        if position >= len(calls):
            return False
        call = calls[position]
        return (call.get("family") == family and (variant is None or call.get("variant") == variant)
                and not call.get("fusion_lines") and all(call.get(key) == value for key, value in fields.items()))

    tokens = {4: 1, 8: 2}.get(calls[start].get("outer_capacity"))
    if tokens is None or not (
            shape(start, "norm_stats", "local", reduction_capacity=2048)
            and shape(start + 1, "norm_apply", "local", local_capacity=8192 * tokens, normalization_size=2048)
            and shape(start + 2, "broadcast_to", "local", capacity=8192 * tokens)
            and shape(start + 3, "elementwise", "mul", local_capacity=8192 * tokens)):
        return None
    normed = calls[start + 3]["result"]

    def product(position, rows, columns, source):
        call = calls[position] if position < len(calls) else {}
        return (shape(position, "block_fp8", "simt", weight_encoding="Q8_0", local_n_capacity=rows, k=columns)
                and call.get("local_m", 1) == tokens
                and call.get("activation_quantization") == "int16_block32"
                and source in str(call.get("value")))

    sliced = int(tokens > 1)  # the padding of several rows is cut out of the middle
    inject_calls = 6 + sliced

    def injects(position):
        return (product(position, 4, 8192, normed)
                and shape(position + 1, "elementwise", "scale", scale=0.25) and shape(position + 2, "pad")
                and shape(position + 3, "elementwise", "sigmoid")
                and (not sliced or shape(position + 4, "slice", "local", capacity=4 * tokens))
                and shape(position + 4 + sliced, "elementwise", "scale", scale=2.0)
                and shape(position + 5 + sliced, "broadcast_to", "local", capacity=8192 * tokens))

    down = start + 4
    inject = None
    if injects(down):  # the block-inject product may run before the mix
        inject, down = down, down + inject_calls
    if not (product(down, 256, 8192, normed)
            and shape(down + 1, "elementwise", "scale", scale=0.25) and shape(down + 2, "elementwise", "silu")
            and product(down + 3, 8192, 256, str(calls[down + 2].get("result")))
            and shape(down + 4, "elementwise", "sigmoid") and shape(down + 5, "elementwise", "mul")
            and shape(down + 6, "reduce_sum", "local", rows=2048 * tokens)
            and shape(down + 7, "elementwise", "scale", scale=0.25)):
        return None
    end = down + 8
    if inject is None:
        inject = next((position for position in range(end, len(calls)) if injects(position)), None)
        if inject is None:
            return None
        # Nothing between may replace the normed streams the late product reads.
        if any(call.get("result") == normed for call in calls[end:inject]):
            return None
    mix = [position for position in range(start, end) if not inject <= position < inject + inject_calls]
    return mix, list(range(inject, inject + inject_calls)), tokens


def _block_is_closed(body, covered, outputs) -> bool:
    """No call outside ``covered`` reads an intermediate of it (a result that is not one of ``outputs``)."""
    inside = set(covered)
    for position in covered:
        result = body[position].get("result")
        if result in outputs:
            continue
        for later in range(position + 1, len(body)):
            if later in inside:
                continue
            if result in _call_input_refs(body[later]):
                return False
            if body[later].get("result") == result:
                break
    return all(str(body[position].get("participation_active", "True")) == "True" for position in covered)


def _fuse_hc_decode(descriptor) -> None:
    """Hexagon decode: a hyper-connection mix (4 streams x 2048, one or two tokens) runs as one pool job (hc_decode.h).

    The calls stay as the fallback of a program whose VTCM lease or weights the job cannot take; hc_decode writes
    their final results only, so every intermediate must die inside the block.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    functions: dict[str, list[int]] = {}
    for index, call in enumerate(calls):
        owner = _call_owner(call)
        if owner is not None:
            functions.setdefault(owner, []).append(index)
    for order in functions.values():
        order.sort(key=lambda index: int(calls[index].get("ordinal", 0)))
        body = [calls[index] for index in order]
        previous = None
        for start in range(len(body)):
            found = _hc_mix(body, start)
            if found is None:
                continue
            mix, inject, tokens = found
            stats, norm, tile, _ = (body[position] for position in mix[:4])
            down, up, last = body[mix[4]], body[mix[7]], body[mix[-1]]
            name = f"ftt_hcd_{start}"
            block = {"name": name, "streams": norm["source"], "scale": norm["scale"], "bias": norm["bias"],
                     "tile": tile["source"], "epsilon": norm["epsilon"], "inject": body[inject[0]]["weight"],
                     "down": down["weight"], "up": up["weight"], "mixed": last["result"],
                     "gates": body[inject[-1]]["result"], "tokens": tokens}
            covered = sorted(mix + inject)
            # The residual of the block before (broadcast, gates x block, streams + it) joins the phase over the rows.
            if previous is not None and start >= 3:
                spread, scaled, added = body[start - 3:start]
                operands = {added.get("lhs"), added.get("rhs")}
                if (previous["gates"] in (scaled.get("lhs"), scaled.get("rhs"))
                        and spread.get("family") == "broadcast_to"
                        and spread.get("result") in (scaled.get("lhs"), scaled.get("rhs"))
                        and scaled.get("variant") == "mul" and added.get("variant") == "add"
                        and scaled.get("result") in operands and added.get("result") == norm["source"]
                        and added.get("local_capacity") == 8192 * tokens and previous["tokens"] == tokens):
                    block.update(streams=(operands - {scaled["result"]}).pop(), block=spread["source"],
                                 after=added["result"], previous=previous["name"])
                    covered = [start - 3, start - 2, start - 1] + covered
            if previous is not None and "previous" not in block:
                continue
            if not _block_is_closed(body, covered, {block["mixed"], block["gates"], block.get("after")}):
                continue
            body[covered[0]]["hc_decode"] = block
            for position in covered:
                body[position]["hc_decode_covers"] = name
            body[inject[-1]]["hc_decode_gates"] = block
            previous = block
    descriptor["render_calls"] = calls


def _chain_weight_loads(descriptor) -> None:
    """Hexagon decode: each product starts loading the weights of the product after it (weights_next).

    A hyper-connection job neither hosts nor takes such loads: its own two matrices keep the DMA busy.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    functions: dict[str, list[dict]] = {}
    for call in calls:
        owner = _call_owner(call)
        if owner is not None:
            functions.setdefault(owner, []).append(call)
    for body in functions.values():
        body.sort(key=lambda call: int(call.get("ordinal", 0)))
        host = None
        for call in body:
            if call.get("hc_decode_covers"):
                if call.get("hc_decode"):
                    host = None
                continue
            step = int(call.get("local_m", call.get("tokens", 1)) or 1) <= STEP_ROWS
            load = _next_load(call) if step else None
            if host is not None and load is not None:
                host["weights_next"] = load
                if call["family"] == "gdn_recurrent":
                    call["gate_rows_ahead"] = True
            if step and _streams_weights(call):
                host = call
            elif not _weightless(call):
                host = None
    descriptor["render_calls"] = calls


def _pair_matmul_residual(descriptor) -> None:
    """Hexagon: a multi-row HMX block_fp8/simt projection (o_proj, mlp_down,
    gdn_out_proj) immediately followed by an FP32 elementwise/add (residual)
    may fuse the residual add (and optional RMS row square sums) directly into
    hmx2_store's epilogue, eliminating intermediate DDR/L2 write+read and the
    entire add kernel launch. Exact IEEE FP32 addition, 100% fallback-safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    by_position = {(_call_owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    paired_symbols = {}  # mm_symbol -> (add_symbol, arm_symbol)
    for mm in calls:
        if (mm.get("family") != "block_fp8" or mm.get("variant") != "simt"
                or mm.get("activation_quantization") != "fp16_hmx"
                or mm.get("weight_encoding") not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0")
                or _call_owner(mm) is None):
            continue
        rows, cols = mm.get("local_m", 1), mm.get("local_n_capacity")
        if not isinstance(rows, int) or rows <= 1 or not isinstance(cols, int) or cols % 32:
            continue
        after = by_position.get((_call_owner(mm), int(mm["ordinal"]) + 1))
        if after is None:
            continue
        add = calls[after]
        if (add.get("family") != "elementwise" or add.get("variant") != "add" or add.get("fusion_lines")
                or add.get("local_capacity") != rows * cols):
            continue
        mm_res = mm.get("result")
        if not mm_res or mm_res == add.get("result"):
            continue
        if add.get("lhs") == mm_res and add.get("rhs") != mm_res:
            mm_side = "lhs"
        elif add.get("rhs") == mm_res and add.get("lhs") != mm_res:
            mm_side = "rhs"
        else:
            continue
        add["epilogue_mm_side"] = mm_side
        add["epilogue_rows"] = rows
        add["epilogue_cols"] = cols
        calls[after] = add
        paired_symbols[str(mm["symbol"])] = (str(add["symbol"]), f"{add['symbol']}__arm_epilogue")
    descriptor["render_calls"] = calls
    _wire_paired_epilogues(descriptor, paired_symbols)


# Order matters: a later pass reads the flags of the earlier ones.
_PASSES = (
    _pair_add_row_stats,
    _pair_qkv_norm_stats,
    _pair_glu_handoff,
    _pair_norm_handoff,
    _pair_gdn_handoff,
    _pair_gdn_fp16_io,
    _pair_attn_fp16_io,
    _pair_gate_handoff,
    _pair_combine_handoff,
    _pair_matmul_residual,
    _pair_hc_fusions,
    _fuse_hc_decode,
    _chain_weight_loads,
)


_SCHEDULE_FIELDS = ("hc_decode", "hc_decode_covers", "hc_decode_gates", "weights_next")
_HEAD_OUTPUT_ARGUMENTS = frozenset({"logits", "next_token"})
_FUSION_PLAN_KEYS = (
    "row_stats_rows", "row_stats_columns", "row_stats_from_add",
    "qkv_defer_norm_stats",
    "act_handoff_out", "act_handoff_in", "handoff_rows", "handoff_width",
    "w8a8_skip_ddr_write", "w8a8_handoff_fwht", "w8a8_fp16_out", "w8a8_core_fp16_out", "w8a8_q_fp16_out",
    "fuse_into_partial", "fuse_into_partial_fp16_ddr",
    "epilogue_mm_side", "epilogue_rows", "epilogue_cols",
    "hc_defer_inj_m1", "hc_defer_inj_m2", "hc_defer_inj_mul", "hc_consume_inj_add", "hc_defer_inj_add",
    "hc_defer_mix_sig", "hc_defer_mix_mul", "hc_defer_mix_red", "hc_consume_mix_scale",
    "hc_defer_to_mul", "hc_consume_tile_mul", "hc_defer_norm_to_tile_mul",
    "hc_defer_norm_stats", "hc_defer_pending_stats",
    "hc_decode", "hc_decode_covers", "hc_decode_gates",
    "gate_rows_ahead",
)


def _entry_head_outputs(descriptor: dict) -> frozenset[str]:
    binding = descriptor.get("runtime_binding")
    if isinstance(binding, dict):
        values = binding.get("values")
        if isinstance(values, (list, tuple)) and values:
            entry_outputs = {
                str(item.get("runtime_argument"))
                for item in values
                if isinstance(item, dict)
                and item.get("role") == "result"
                and item.get("runtime_argument")
                and (
                    item.get("runtime_argument") in _HEAD_OUTPUT_ARGUMENTS
                    or item.get("value") in _HEAD_OUTPUT_ARGUMENTS
                )
            }
            return frozenset(entry_outputs)
    return _HEAD_OUTPUT_ARGUMENTS


def _call_output_arguments(call: dict) -> set[str]:
    names: set[str] = set()
    for group in call.get("outputs", ()):
        if not isinstance(group, dict):
            continue
        for buf in group.get("buffers", ()):
            if isinstance(buf, dict) and isinstance(buf.get("runtime_argument"), str):
                names.add(buf["runtime_argument"])
    result = call.get("result")
    if isinstance(result, str) and result in _HEAD_OUTPUT_ARGUMENTS:
        names.add(result)
    return names


def _mark_skip_head_events(descriptor: dict) -> list[dict[str, object]]:
    """Mark head-skippable calls from structured IR outputs and kernel family (never generated symbol names)."""
    head_outputs = _entry_head_outputs(descriptor)
    calls = [dict(call) for call in descriptor.get("render_calls", ())]
    skip_symbols: set[str] = set()
    for call in calls:
        is_head = call.get("family") == "greedy_sample" or bool(_call_output_arguments(call) & head_outputs)
        if is_head:
            call["hexagon_skip_head"] = True
            if isinstance(call.get("symbol"), str):
                skip_symbols.add(call["symbol"])
    descriptor["render_calls"] = calls

    skip_head_events: list[dict[str, object]] = []
    head_only_functions: set[str] = set()
    if "device_functions" in descriptor:
        updated_fns = []
        for fn in descriptor["device_functions"]:
            fn_copy = dict(fn)
            sched = dict(fn_copy.get("schedule", {}))
            events = [dict(ev) for ev in sched.get("consumer_events", ())]
            non_barrier = 0
            skipped_in_fn = 0
            for ev in events:
                if ev.get("kind") in ("barrier", "loop_copy"):
                    continue
                non_barrier += 1
                if ev.get("symbol") in skip_symbols:
                    ev["hexagon_skip_head"] = True
                    skipped_in_fn += 1
                    skip_head_events.append({
                        "scope": str(fn_copy.get("function", "")),
                        "kind": str(ev.get("kind", "")),
                        "call": ev.get("call"),
                        "symbol": ev.get("symbol"),
                    })
            if non_barrier > 0 and skipped_in_fn == non_barrier:
                head_only_functions.add(str(fn_copy.get("function", "")))
            sched["consumer_events"] = events
            fn_copy["schedule"] = sched
            updated_fns.append(fn_copy)
        descriptor["device_functions"] = updated_fns

    if "entry_events" in descriptor:
        updated_entry = []
        for ev in descriptor["entry_events"]:
            ev_copy = dict(ev)
            kind = ev_copy.get("kind")
            if kind == "function_call" and str(ev_copy.get("callee", "")) in head_only_functions:
                ev_copy["hexagon_skip_head"] = True
                skip_head_events.append({
                    "scope": "entry",
                    "kind": "function_call",
                    "call": ev_copy.get("call"),
                    "callee": ev_copy.get("callee"),
                })
            elif kind not in ("barrier", "loop_copy", "function_call") and ev_copy.get("symbol") in skip_symbols:
                ev_copy["hexagon_skip_head"] = True
                skip_head_events.append({
                    "scope": "entry",
                    "kind": str(kind or ""),
                    "call": ev_copy.get("call"),
                    "symbol": ev_copy.get("symbol"),
                })
            updated_entry.append(ev_copy)
        descriptor["entry_events"] = updated_entry

    return skip_head_events


def _build_hexagon_execution_plan(descriptor: dict, skip_head_events: list[dict[str, object]]) -> dict[str, object]:
    call_fusions: list[dict[str, object]] = []
    weight_prefetches: list[dict[str, object]] = []
    for call in descriptor.get("render_calls", ()):
        flags = {key: call[key] for key in _FUSION_PLAN_KEYS if key in call and call[key] is not False}
        if flags:
            call_fusions.append({
                "symbol": call.get("symbol"),
                "call": call.get("call"),
                "family": call.get("family"),
                "flags": flags,
            })
        if "weights_next" in call:
            weight_prefetches.append({
                "symbol": call.get("symbol"),
                "call": call.get("call"),
                "load": dict(call["weights_next"]),
            })
    paired_epilogues: list[dict[str, object]] = []
    for ev in descriptor.get("entry_events", ()):
        if ev.get("arm_epilogue_symbol"):
            paired_epilogues.append({
                "scope": "entry",
                "symbol": ev.get("symbol"),
                "arm_epilogue_symbol": ev.get("arm_epilogue_symbol"),
            })
    for fn in descriptor.get("device_functions", ()):
        scope = str(fn.get("function", ""))
        for ev in fn.get("schedule", {}).get("consumer_events", ()):
            if ev.get("arm_epilogue_symbol"):
                paired_epilogues.append({
                    "scope": scope,
                    "symbol": ev.get("symbol"),
                    "arm_epilogue_symbol": ev.get("arm_epilogue_symbol"),
                })
    return {
        "schema": "hexagon-execution-plan/v1",
        "launch_flags": hexagon_launch_flags(descriptor),
        "skip_head_events": skip_head_events,
        "call_fusions": call_fusions,
        "weight_prefetches": weight_prefetches,
        "paired_epilogues": paired_epilogues,
        "hc_inject_matrices": descriptor["hexagon_hc_matrices"],
        "moe_rows": [list(row) for row in descriptor["hexagon_moe_rows"]],
    }


def _hc_inject_matrices(descriptor) -> int:
    """The block-inject matrices of one launch: hc_decode's calls, once for every layer that runs their function."""
    blocks = {symbol for symbol, call in descriptor["hexagon_calls"].items() if "hc_decode" in call}
    functions = {function["function"]: function for function in descriptor.get("device_functions", ())}

    def count(events) -> int:
        return sum(count(functions[event["callee"]]["schedule"]["consumer_events"])
                   if event.get("kind") == "function_call" else event.get("symbol") in blocks for event in events)

    return count(descriptor.get("entry_events", ())) if blocks else 0


def apply_hexagon_fusions(descriptor: dict) -> None:
    """Run every fusion pass on one entry descriptor, in place."""
    for fusion in _PASSES:
        fusion(descriptor)
    skip_head_events = _mark_skip_head_events(descriptor)
    plan_hexagon_kernels(descriptor)
    # What the schedule emits around a call, by symbol (entrypoints/call_graph.cpp.jinja).
    descriptor["hexagon_calls"] = {
        call["symbol"]: {key: call[key] for key in _SCHEDULE_FIELDS if key in call}
        for call in descriptor.get("render_calls", ()) if any(key in call for key in _SCHEDULE_FIELDS)}
    descriptor["hexagon_hc_matrices"] = _hc_inject_matrices(descriptor)
    # The row memory of its routed experts, which a program of several rows reserves at its entry (moe_rows_reserve).
    descriptor["hexagon_moe_rows"] = sorted({
        tuple(call[key] for key in ("tokens", "hidden", "intermediate", "top_k", "experts"))
        for call in descriptor.get("render_calls", ())
        if (call.get("family") == "routed_experts" and call.get("variant") == "hvx"
            and call.get("tokens", 1) > STEP_ROWS)
    })
    descriptor["hexagon_execution_plan"] = _build_hexagon_execution_plan(descriptor, skip_head_events)


def hexagon_launch_flags(descriptor) -> list[str]:
    """The launch flags a Hexagon program honors (the program word's high 16 bits).

    Bit 0 skips the next-token head, bit 2 says the embedding's matrix is
    another session's LM head panels, bits 4-13 are a prefill call's valid rows
    (its rows after them are padding).
    """
    return (["skip-head/v1"]
            + (["embedding-panels/v1"] if _embedding_panels(descriptor) else [])
            + (["valid-rows/v1"] if _valid_rows(descriptor) else []))


__all__ = ["apply_hexagon_fusions", "hexagon_launch_flags"]
