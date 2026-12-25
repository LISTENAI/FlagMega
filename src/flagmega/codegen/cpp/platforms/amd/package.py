# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""RDNA facts of the C++ backend: workgroup shape, LDS arena and launch scratch."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping

from flagmega.errors import CodegenError

# Eight wave32 per workgroup: a 64-workgroup resident grid keeps about six
# waves on every SIMD, enough to hide LPDDR latency without spilling VGPRs.
AMD_BLOCK_THREADS = 256

# Every device function is co-resident in one kernel, so kernels share one
# arena instead of summing their private __shared__ arrays. A kernel brackets
# its use with workgroup barriers.
LDS_ARENA_BYTES = 20 * 1024
# Activation rows from which one grid barrier is cheaper than every CTA quantizing all of them.
SPLIT_QUANTIZATION_ROWS = 4
# Weight bytes one CTA reads ahead; all CTAs together must stay well inside the 2 MB L2 cache.
PREFETCH_BYTES = 8 * 1024
LDS_ARENA_DECLARATION = (
    f"static __shared__ __attribute__((aligned(16))) unsigned char _ftt_lds_arena[{LDS_ARENA_BYTES}];"
)

_SCRATCH_ALIGNMENT = 128


_LAYER_CALL = re.compile(r"^ *(_flagmega_function_\w+)\((.*)\);$")
_BARE_POINTER = re.compile(r"(?:reinterpret_cast<[^<>]+ \*>\(workspace\)|workspace)")


def _layer_arguments(text: str) -> tuple[str, tuple[int, ...]]:
    # Split the rendered call into its shape and its integer literals.
    arguments, depth, start = [], 0, 0
    for position, character in enumerate(text):
        depth += character in "("
        depth -= character in ")"
        if character == "," and depth == 0:
            arguments.append(text[start:position].strip())
            start = position + 1
    arguments.append(text[start:].strip())
    literals: list[int] = []

    def hole(match):
        literals.append(int(match[1]))
        return f"ftt_row[{len(literals) - 1}]"

    def flag(match):
        literals.append(int(match[0] == "true"))
        return f"(ftt_row[{len(literals) - 1}] != 0)"

    arguments = [re.sub(r"^(?:true|false)$", flag, argument) for argument in arguments]
    shape = [re.sub(r"\b(\d+)LL\b", hole, f"({argument} + 0LL)" if _BARE_POINTER.fullmatch(argument) else argument)
             for argument in arguments]
    return ", ".join(shape), tuple(literals)


def fold_layer_calls(body: str) -> str:
    """Run a chain of layer calls as one loop over a constant argument table.

    Each device function then has a single call site and is inlined there. An
    outlined call saves every callee-saved VGPR of every lane to memory, which
    costs more than the barriers of the whole layer.
    """
    lines = body.split("\n")
    calls = [index for index, line in enumerate(lines) if _LAYER_CALL.match(line)]
    if len(calls) < 4:
        return body
    between = [
        "\n".join(line for line in lines[left + 1:right] if line.strip() and not line.lstrip().startswith("//"))
        for left, right in zip(calls, calls[1:], strict=False)
    ]
    # One barrier between layers, possibly after its code prefetch; reject unbalanced braces.
    statements = between[0].count(";") - between[0].count("ftt::arch::prefetch_code(")
    if len(set(between)) != 1 or statements != 1 or "{" in between[0] or "}" in between[0]:
        return body
    shapes: dict[tuple[str, str], int] = {}
    rows = []
    for index in calls:
        name, text = _LAYER_CALL.match(lines[index]).groups()
        shape, literals = _layer_arguments(text)
        rows.append((shapes.setdefault((name, shape), len(shapes)), literals))
    if len(shapes) * 2 > len(calls):
        return body
    # Most pointers of a layer move by the same amount from one layer to the
    # next, so a row only stores the distinct displacements from the first
    # layer of its kind: one cache line instead of several.
    table = [[kind] for kind, _ in rows]
    cases = []
    for (name, shape), kind in shapes.items():
        members = [index for index, row in enumerate(rows) if row[0] == kind]
        base = rows[members[0]][1]
        columns: dict[tuple[int, ...], int] = {}
        values = []
        for position, first in enumerate(base):
            moved = tuple(rows[index][1][position] - first for index in members)
            if not any(moved):
                values.append(f"{first}LL")
                continue
            if moved not in columns:
                columns[moved] = len(columns)
                for index, displacement in zip(members, moved, strict=True):
                    table[index].append(displacement)
            values.append(f"(ftt_row[{columns[moved]}] + {first}LL)")
        cases.append((kind, name, re.sub(r"ftt_row\[(\d+)\]", lambda match, vals=values: vals[int(match[1])], shape)))
    width = max(map(len, table))
    text = ",\n".join(
        "        {" + ", ".join(f"{value}LL" for value in (*row, *([0] * (width - len(row))))) + "}"
        for row in table
    )
    loop = [
        f"    static constexpr long long ftt_layers[{len(rows)}][{width}] __attribute__((aligned(64))) = {{\n{text}}};",
        f"    for (int ftt_layer = 0; ftt_layer < {len(rows)}; ++ftt_layer) {{",
        "        const long long *const ftt_row = ftt_layers[ftt_layer] + 1;",
        "        switch (static_cast<int>(ftt_row[-1])) {",
    ]
    for kind, name, arguments in cases:
        loop += [f"        case {kind}:", f"    {name}({arguments});", "            break;"]
    loop += [
        "        default: break;",
        "        }",
        f"        if (ftt_layer + 1 < {len(rows)}) {{",
        between[0],
        "        }",
        "    }",
    ]
    return "\n".join((*lines[:calls[0]], *loop, *lines[calls[-1] + 1:]))


def amd_compute_capability(architecture: str) -> list[int]:
    """(major, minor) as the HIP device properties report them: gfx1151 is 11.5."""
    if not architecture.startswith("gfx"):
        raise CodegenError(f"Unsupported AMD architecture {architecture!r}.")
    digits = architecture.removeprefix("gfx")
    if len(digits) < 3 or not digits[:-1].isdigit() or digits[-1] not in "0123456789abcdefABCDEF":
        raise CodegenError(f"Unsupported AMD architecture {architecture!r}.")
    return [int(digits[:-2]), int(digits[-2])]


def _arena_bytes(call: Mapping[str, object], descriptor: Mapping[str, object]) -> int:
    family = call.get("family")
    if family == "block_fp8":
        tokens = int(call.get("local_m") or 1)
        if "cpp_gate" in call:
            gate = call["cpp_gate"]
            blocks = int(descriptor["grid_total_blocks"])
            return 4 * tokens * (int(gate["up_rank"]) // blocks + 1) * (int(call["k"]) // 2048)
        if "cpp_collapse" in call:
            collapse = call["cpp_collapse"]
            columns = int(collapse["width"]) // int(descriptor["grid_total_blocks"])
            return tokens * (int(call["k"]) * 5 // 4 + 4 * int(collapse["hc_count"]) * columns)
        return int(call["k"]) * 5 // 4 if call.get("activation_quantization") == "ggml_q8_1" else 0
    if family == "gdn_recurrent" and call.get("variant") == "persistent" and int(call.get("local_m") or 1) > 1:
        tokens = int(call["local_m"])
        return 8 * tokens * (int(call["key_dim"]) + 1)
    if family == "reduce_sum" and "cpp_shared_gate_reduce" in call:
        return 4 * int(descriptor["warps"])
    if family == "greedy_sample" and call.get("variant") == "distributed_argmax":
        return 16 * int(descriptor["warps"])
    if family == "routed_bank_gate_up" and "cpp_q8_source" in call:
        share = int(call["routes"]) * int(call["expert_rows"]) // int(descriptor["grid_total_blocks"])
        return 4 * share if "cpp_q8_target" in call else 0
    if family == "routed_bank_down" and "cpp_q8_source" in call:
        return 0  # The template reads the INT8 activations from scratch, not from LDS.
    if family == "routed_bank_gate_up":
        return int(call["hidden_size"]) * 5 // 4
    if family == "routed_bank_down":
        return int(call["hidden_size"]) * int(call["routes"]) * 5 // 4
    if family == "dsa_paged_attention" and call.get("variant") == "prefill_rows":
        return 0
    if family == "dsa_paged_attention":
        heads, split = int(call["num_query_heads"]), int(descriptor["mesh_hierarchy"][call["cpp_split_axis"]])
        return 4 * heads * (int(descriptor["warps"]) * int(call["head_dim"]) + -(-int(call["topk_width"]) // split))
    if family == "qsa_indexer":
        return 8 * int(descriptor["block_threads"])
    return 0


def _quantize_rows_once(descriptor: dict[str, object], region) -> None:
    """Split the quantization of several activation rows over the CTAs when no producer published them."""
    for call in descriptor["render_calls"]:
        if (call["family"] != "block_fp8" or call.get("variant") != "simt"
                or {"cpp_gate", "cpp_collapse", "cpp_q8_source"} & call.keys()
                or call.get("activation_quantization") != "ggml_q8_1"):
            continue
        tokens, width = _q8_rows(call), int(call["k"])
        if tokens >= SPLIT_QUANTIZATION_ROWS:
            call["cpp_q8_private"] = region(f"q8_{call['symbol']}", tokens * width * 5 // 4)


def _validate_attention(call, descriptor) -> None:
    if call.get("variant") == "prefill_rows":
        return
    coordinates = call.get("global_head") or ""
    axes = [axis for axis, name in enumerate(("shard_y", "shard_x")) if name in coordinates]
    hierarchy = tuple(descriptor.get("mesh_hierarchy", ()))
    if (len(hierarchy) != 2 or len(axes) != 1 or not call.get("head_sharded") or int(call["head_dim"]) % 256
            or int(call["topk_stride"]) != 1 or int(call["query_dim_stride"]) != 8
            or int(call["result_dim_stride"]) != 8
            or int(call["query_head_stride"]) != int(call["head_dim"]) or call.get("query_value_type") != "tl.float32"
            or (int(call["global_query_heads"]) // int(call["num_kv_heads"])) % int(call["num_query_heads"])):
        raise CodegenError("AMD sparse attention needs whole query heads sharded over exactly one mesh axis.")
    # Tokens are split over the mesh axis that replicates the query heads.
    call["cpp_split_axis"] = 1 - axes[0]


def _actual(call, group: str, index: int = 0):
    items = call.get(group) or ()
    buffers = items[index].get("buffers") or () if index < len(items) else ()
    return buffers[0].get("actual") if buffers else None


def _q8_width(call) -> int | None:
    """Elements a producer can publish in INT8 form, when its CTAs own whole groups."""
    family = call["family"]
    if family == "hc_pre_norm":
        return int(call["packed"])
    if family == "hc_pre_collapse":
        return int(call["width"])
    if family == "hc_pre_down_gate" and int(call["up_rank"]) % 32 == 0:
        return int(call["up_rank"])
    if family == "gdn_recurrent":
        return int(call["local_capacity"]) * int(call["cpp_blocks"])
    if family == "routed_bank_gate_up":
        return int(call["routes"]) * int(call["expert_rows"])
    return None


def _q8_rows(call) -> int:
    """Token rows a producer publishes, or a consumer reads, one after another."""
    if call["family"] == "routed_bank_down":
        return 1
    return int(call.get("tokens") or call.get("local_m") or 1)


def _q8_published_rows(call) -> int:
    """Rows a producer publishes: routed gate/up writes one row of every route's features."""
    return 1 if call["family"] == "routed_bank_gate_up" else _q8_rows(call)


def _q8_operand(call) -> int | None:
    family = call["family"]
    if family == "block_fp8":
        return int(call["k"]) if call.get("activation_quantization") == "ggml_q8_1" else None
    if family == "routed_bank_gate_up":
        return int(call["hidden_size"])
    if family == "routed_bank_down":
        return int(call["hidden_size"]) * int(call["routes"])
    return None


_KERNEL = re.compile(r"static FTT_DEVICE void (_flagmega_\w+)\(([^;{]*?)\) \{\n(.*?)\n\}\n", re.S)
_DECLARATION = re.compile(r"^    auto \*const (\w+) = ", re.M)
_OUTLINED = "static __device__ __attribute__((noinline)) void"
_SHARED_BODY = "// ftt-shared-body\n"


def share_kernel_bodies(text: str) -> str:
    """Emit one copy of every kernel body in a program.

    A WGP has a 32 KB instruction cache and a layer is longer than that when
    each call site is inlined, so every layer would fetch its code again. A
    template marks where its pointer declarations end; kernels that only
    differ in those pointers then call the same function.
    """
    emitted: set[str] = set()

    def rewrite(match):
        symbol, signature, body = match.groups()
        if "_call_" not in symbol or symbol.startswith("_flagmega_function_"):
            return match[0]
        if _SHARED_BODY not in body:
            return match[0].replace("static FTT_DEVICE void", _OUTLINED, 1)
        head, shared = body.split(_SHARED_BODY, 1)
        names = _DECLARATION.findall(head)
        name = "ftt_shared_" + hashlib.sha256(("|".join(names) + shared).encode()).hexdigest()[:16]
        definition = ""
        if name not in emitted:
            emitted.add(name)
            types = ", ".join(f"class T{index}" for index in range(len(names)))
            parameters = ", ".join(f"T{index} *const {pointer}" for index, pointer in enumerate(names))
            definition = (
                f"template <{types}>\n{_OUTLINED} {name}({parameters}, unsigned int *ftt_grid_barrier) "
                f"{{\n{shared}\n}}\n\n"
            )
        barrier_arg = "ftt_grid_barrier" if "ftt_grid_barrier" in signature else "nullptr"
        call = f"    {name}({', '.join(names)}, {barrier_arg});"
        if "block_index" in head:
            head = "\n    const ftt::dim_t block_index = ftt::arch::block_id();" + head
        return f"{definition}static FTT_DEVICE void {symbol}({signature}) {{\n{head}{call}\n}}\n"

    return _KERNEL.sub(rewrite, text)


def _extent(buffer) -> tuple[str, int, int]:
    size = int(buffer.get("scalar_itemsize") or 1) * int(buffer.get("scalar_lane_count") or 1)
    for extent in buffer["logical_shape"]:
        size *= int(extent)
    return str(buffer["storage"]), int(buffer["pool_byte_offset"]), int(buffer["pool_byte_offset"]) + size


def _storage(call, *, writes: bool) -> list[dict]:
    items = [*(call.get("outputs") or ())] if writes else [*(call.get("inputs") or ()), *(call.get("outputs") or ())]
    return [buffer["abi"] for item in items for buffer in item.get("buffers") or () if buffer.get("abi")]


def _actual_location(call):
    return _extent(_storage(call, writes=True)[0])


def _first_input(calls, stage, ready):
    """The value that the stages from `ready` on, or their local broadcast, take from the scalar gate."""
    consumer = calls[stage[ready]["symbol"]]
    wanted = _extent(_storage(consumer, writes=False)[1])
    for event in reversed(stage[:ready]):
        if event["kind"] != "barrier" and _actual_location(calls[event["symbol"]])[:2] == wanted[:2]:
            call = calls[event["symbol"]]
            return _extent(_storage(call, writes=False)[0]) if call["family"] == "broadcast_to" else wanted
    return wanted


def _overlap_shared_expert(descriptor, region) -> None:
    """Start the shared expert while the router and the routed experts run.

    It only depends on the layer input, which stays live until its last stage.
    The schedule places its three stages after the routed gate/up projection;
    moving each one or two epochs earlier fills the epochs in which one CTA
    ranks the experts. Its hidden activation then needs private storage, and
    nothing else in the moved range may use block-local data.
    """
    calls = {call["symbol"]: call for call in descriptor.get("render_calls", ())}
    for function in descriptor.get("device_functions", ()):
        events = list(function["schedule"]["consumer_events"])
        epochs: list[list[dict]] = [[]]
        for event in events:
            if event["kind"] == "barrier" and event["scope"] == "grid":
                epochs.append([event])
            epochs[-1].append(event) if not (event["kind"] == "barrier" and event["scope"] == "grid") else None
        members = [
            [calls.get(event.get("symbol")) for event in epoch if event["kind"] != "barrier"]
            for epoch in epochs
        ]
        for index in range(1, len(epochs) - 3):
            router, routing, gate_up, down, tail = members[index - 1:index + 4]
            if (None in (*router, *routing, *gate_up, *down, *tail)
                    or len(router) != 1 or _q8_operand(router[0]) is not None
                    or router[0]["family"] not in {"dense_matmul", "block_fp8"}
                    or [call["family"] for call in routing] != ["staged_routing"]
                    or [call["family"] for call in gate_up] != ["routed_bank_gate_up"]
                    or [call["family"] for call in down] != [
                        "routed_bank_down", "block_fp8", "block_fp8", "elementwise"]
                    or len(tail) < 3 or tail[0]["family"] != "block_fp8" or tail[-1]["family"] != "elementwise"):
                continue
            hidden, product, merge = _actual(gate_up[0], "inputs"), down[3], tail[-1]
            produced = _extent(_storage(product, writes=True)[0])
            reads = {
                buffer["buffer"]: buffer
                for call in (*down[1:], *tail[:-1])
                for buffer in _storage(call, writes=False)
            }
            hidden_abi = next(
                (buffer for buffer in _storage(gate_up[0], writes=False) if buffer["buffer"] == hidden), None,
            )
            foreign = [
                buffer for buffer in reads.values()
                if buffer["storage"] == "workspace" and _extent(buffer) != produced
                and (hidden_abi is None or buffer["pool_byte_offset"] != hidden_abi["pool_byte_offset"])
            ]
            fixed = [
                buffer for call in (*router, *routing, *gate_up, down[0])
                for buffer in _storage(call, writes=False)
            ]
            if (foreign or any(buffer["storage"] == "block_local_data" for buffer in fixed)
                    or any(
                        buffer["storage"] == "workspace"
                        for call in tail[:-1] for buffer in _storage(call, writes=True)
                    )
                    or _extent(_storage(tail[0], writes=False)[0]) != produced
                    or product["result"] not in tail[0]["value"]):
                continue
            sync = next(
                (e for e in epochs[index + 2] if e["kind"] == "barrier" and e["scope"] == "block"), None,
            )
            split = next(
                (pos for pos, e in enumerate(epochs[index + 2]) if e.get("symbol") == down[1]["symbol"]), None,
            )
            last = next(
                (pos for pos, e in enumerate(epochs[index + 3]) if e.get("symbol") == merge["symbol"]), None,
            )
            if sync is None or split is None or last is None:
                continue
            sync = {**sync}
            first = 1 + (epochs[index + 3][1]["kind"] == "barrier")
            while epochs[index + 3][last - 1]["kind"] == "barrier" and last - 1 > first:
                last -= 1
            stage = epochs[index + 3][1:last]
            # The scalar gate depends on the layer input alone; find where the projection is first read.
            projected = _extent(_storage(tail[0], writes=True)[0])
            ready = next(
                (pos for pos, e in enumerate(stage) if pos and e["kind"] != "barrier"
                 and projected in [_extent(buf) for buf in _storage(calls[e["symbol"]], writes=False)]),
                None,
            )
            if ready is None:
                continue
            # One row per token, as the product it replaces.
            offset = region("shared_expert", max(4 * int(tail[0]["k"]), produced[2] - produced[1]))
            private = f"(ftt_grid_barrier.to(tl.pointer_type(tl.uint8)) + {offset}).to(tl.pointer_type(tl.float32))"
            tail[0]["value"] = tail[0]["value"].replace(product["result"], private)
            product["result"] = private
            scalar_end = max(
                pos for pos in range(1, ready) if stage[pos]["kind"] != "barrier"
                and _actual_location(calls[stage[pos]["symbol"]]) == _first_input(calls, stage, ready)
            )
            begin = next(position for position in range(1, ready) if stage[position]["kind"] != "barrier")
            epochs[index - 1] += [sync, *epochs[index + 2][split:], sync, *stage[begin:scalar_end + 1]]
            epochs[index + 1] += [sync, stage[0], sync, *stage[scalar_end + 1:]]
            del epochs[index + 2][split:]
            del epochs[index + 3][1:last]
        function["schedule"]["consumer_events"] = [event for epoch in epochs for event in epoch]


def _redirect(call, old: str, new: str) -> None:
    """Point every operand expression of ``call`` that names ``old`` at ``new``."""
    for key, value in call.items():
        if isinstance(value, str) and old in value:
            call[key] = value.replace(old, new)


def _overlap_multi_token_shared_expert(descriptor, region) -> None:
    """`_overlap_shared_expert` for a step of several tokens.

    There the scalar gate's products take a grid barrier of their own before each row is summed:

        router | routing | gate_up | down, G, U, G*U | D, gate products | gate sum .. G*U*D | merge

    The shared expert moves beside the router and the routed gate/up projection, so one epoch
    disappears and the routed down projection runs alone. Both products need private storage.
    """
    calls = {call["symbol"]: call for call in descriptor.get("render_calls", ())}
    for function in descriptor.get("device_functions", ()):
        epochs: list[list[dict]] = [[]]
        for event in function["schedule"]["consumer_events"]:
            if event["kind"] == "barrier" and event["scope"] == "grid":
                epochs.append([])
            epochs[-1].append(event)
        members = [
            [calls.get(event.get("symbol")) for event in epoch if event["kind"] != "barrier"]
            for epoch in epochs
        ]
        removed = []
        for index in range(1, len(epochs) - 4):
            group = members[index - 1:index + 5]
            if any(call is None for epoch in group for call in epoch):
                continue
            router, routing, gate_up, down, projection, tail = group
            families = [[call["family"] for call in epoch] for epoch in group]
            if (len(router) != 1 or families[0][0] not in {"dense_matmul", "block_fp8"}
                    or _q8_operand(router[0]) is not None
                    or families[1] != ["staged_routing"] or families[2] != ["routed_bank_gate_up"]
                    or families[3] != ["routed_bank_down", "block_fp8", "block_fp8", "elementwise"]
                    or families[4] != ["block_fp8", "broadcast_to", "elementwise"]
                    or families[5][0] != "reduce_sum" or families[5][-1] != "elementwise" or len(tail) < 3):
                continue
            product, weighted, merge = down[3], projection[2], tail[-1]
            produced, scaled = (_extent(_storage(call, writes=True)[0]) for call in (product, weighted))
            hidden = _extent(_storage(projection[1], writes=False)[0])
            moved = [*down[1:], *projection, *tail[:-1]]
            fixed = [*router, *routing, *gate_up, down[0]]
            if (any(buffer["storage"] == "workspace" and _extent(buffer) not in (produced, scaled, hidden)
                    for call in moved for buffer in _storage(call, writes=False))
                    or any(buffer["storage"] == "workspace" for call in (*tail[:-1], *down[1:3], *projection[:2])
                           for buffer in _storage(call, writes=True))
                    or any(
                        buffer["storage"] == "block_local_data"
                        for call in fixed for buffer in _storage(call, writes=False)
                    )
                    or hidden not in [_extent(buffer) for buffer in _storage(gate_up[0], writes=False)]
                    or _extent(_storage(projection[0], writes=False)[0]) != produced
                    or _extent(_storage(tail[0], writes=False)[0]) != scaled
                    or product["result"] not in projection[0]["value"]
                    or not any(isinstance(value, str) and weighted["result"] in value for value in tail[0].values())):
                continue
            sync = next(
                (e for e in epochs[index + 2] if e["kind"] == "barrier" and e["scope"] == "block"), None,
            )
            split = next(
                pos for pos, e in enumerate(epochs[index + 2]) if e.get("symbol") == down[1]["symbol"]
            )
            last = next(
                pos for pos, e in enumerate(epochs[index + 4]) if e.get("symbol") == merge["symbol"]
            )
            if sync is None:
                continue
            offsets = {}
            for name, writer, reader, (_, begin, end) in (
                ("shared_expert", product, projection[0], produced),
                ("shared_expert_gate", weighted, tail[0], scaled),
            ):
                offset = region(name, end - begin)
                offsets[name] = offset
                private = f"(ftt_grid_barrier.to(tl.pointer_type(tl.uint8)) + {offset}).to(tl.pointer_type(tl.float32))"
                _redirect(reader, writer["result"], private)
                writer["result"] = private
            gate = epochs[index + 3]
            project = next(pos for pos, e in enumerate(gate) if e.get("symbol") == projection[0]["symbol"])
            epochs[index - 1] += [sync, *epochs[index + 2][split:], sync, *gate[project + 1:]]
            # Fuse the shared-expert scalar gate: compute sigmoid(reduce_sum(scaled)) on idle CTAs
            # [rows..2*rows-1] in parallel with staged_routing (CTAs [0..rows-1]), writing each token's
            # scalar in-place into scaled[row, 0] (zero extra scratch), then multiply shared_down's output.
            fuse_gate = (
                len(tail) == 7
                and [call["family"] for call in tail[:-1]] == [
                    "reduce_sum", "pad", "elementwise", "slice", "broadcast_to", "elementwise",
                ]
                and tail[2].get("variant") == "sigmoid" and tail[5].get("variant") == "mul"
                and tail[5].get("lhs") == projection[0]["result"]
                and tail[5].get("lhs_offset") == "local_offsets" and tail[5].get("result_offset") == "local_offsets"
                and int(projection[0]["k"]) < 2048
                and int(tail[5]["local_capacity"]) % int(tail[0]["rows"]) == 0
                and 2 * int(tail[0]["rows"]) <= int(descriptor["grid_total_blocks"])
                and set(_names(tail[5]["result"])) <= set(_names(projection[0]["signature"]))
            )
            if fuse_gate:
                rows = int(tail[0]["rows"])
                stride_floats = int(tail[0]["capacity"])
                gate_offset = offsets["shared_expert_gate"]
                tail[0]["cpp_shared_gate_reduce"] = {"offset": gate_offset, "stride": stride_floats, "cta_base": rows}
                projection[0]["cpp_shared_gate_mul"] = {"offset": gate_offset, "stride": stride_floats}
                projection[0]["result"] = tail[5]["result"]
                reduce_pos = next(
                    pos for pos, ev in enumerate(epochs[index + 4]) if ev.get("symbol") == tail[0]["symbol"]
                )
                epochs[index].append(epochs[index + 4][reduce_pos])
                epochs[index + 1] += [sync, gate[project]]
            else:
                # The merge keeps the block barrier before it: the shared rows stay in block-local storage.
                epochs[index + 1] += [sync, gate[project], *epochs[index + 4][1:last]]
            del epochs[index + 2][split:]
            del epochs[index + 4][1:last]
            removed.append(index + 3)
        function["schedule"]["consumer_events"] = [
            event for position, epoch in enumerate(epochs) if position not in removed for event in epoch]


def _prefetch_weights(descriptor) -> None:
    """Read the first weights of the next projection while a CTA waits at the barrier before it."""
    calls = {call["symbol"]: call for call in descriptor.get("render_calls", ())}
    blocks, threads = int(descriptor["grid_total_blocks"]), int(descriptor["block_threads"])
    for function in descriptor.get("device_functions", ()):
        events = list(function["schedule"]["consumer_events"])
        for index, (barrier, event) in enumerate(zip(events, events[1:], strict=False)):
            call = calls.get(event.get("symbol"))
            if (
                (barrier["kind"], barrier.get("scope")) != ("barrier", "grid")
                or barrier.get("barrier_axis_group_key") is not None
                or call is None
                or call["family"] != "block_fp8"
            ):
                continue
            encoding = call.get("weight_encoding")
            if encoding not in ("Q4_0X8", "IQ4_XS"):
                continue
            block_bytes = 136 if encoding == "IQ4_XS" else 144
            row_bytes = int(call["k"]) // 256 * block_bytes
            segments, stride = 1, 0
            if "cpp_gate" in call:
                up_rank = int(call["cpp_gate"]["up_rank"])
                if up_rank % blocks != 0:
                    continue
                rows = up_rank // blocks
                offset = f"block_index * {rows * row_bytes}"
            elif "cpp_collapse" in call:
                width, segments = int(call["cpp_collapse"]["width"]), int(call["cpp_collapse"]["hc_count"])
                if width % blocks != 0:
                    continue
                rows, stride = width // blocks, width * row_bytes
                offset = f"block_index * {rows * row_bytes}"
            else:
                active_n = call.get("active_n")
                if active_n is not None:
                    try:
                        rows = int(active_n)
                    except (TypeError, ValueError):
                        continue
                else:
                    rows = int(call["local_n_capacity"])
                n_offsets_name = str((call.get("local_names") or {}).get("local_n_offsets", "local_n_offsets"))
                offset = re.sub(rf"\b{re.escape(n_offsets_name)}\b", "0", call["weight_row_offset"])
            nbytes = min(rows * row_bytes, PREFETCH_BYTES // segments, (threads - 32) * 128 // segments) // 128 * 128
            if nbytes:
                events[index] = {**barrier, "cpp_prefetch": {
                    "base": f"{call['weight']} + ({offset})", "segments": segments, "stride": stride, "bytes": nbytes}}
        function["schedule"]["consumer_events"] = events


_POINTER_NAME = re.compile(r"\b[A-Za-z_]\w*\b")


def _fuse_hyper_connections(descriptor, region) -> None:
    """Run the gate with its down projection and the collapse with its up projection.

    The scheduled sequence is norm, down, gate, up, collapse with a grid barrier
    between neighbours. The gate is elementwise on the down rows. The collapse
    reads one column of every stream, so a CTA that owns whole columns needs no
    grid barrier either. Nothing else may read the two skipped intermediates.
    """
    calls = {call["symbol"]: call for call in descriptor.get("render_calls", ())}
    blocks = int(descriptor["grid_total_blocks"])
    warps = int(descriptor["warps"])
    for function in descriptor.get("device_functions", ()):
        events = list(function["schedule"]["consumer_events"])
        dropped: set[int] = set()
        stages = [
            (index, calls.get(event.get("symbol")))
            for index, event in enumerate(events)
            if event["kind"] != "barrier"
        ]
        for window in zip(*(stages[offset:] for offset in range(5)), strict=False):
            positions, (norm, down, gate, up, collapse) = zip(*window, strict=True)
            if None in (norm, down, gate, up, collapse):
                continue
            if [call["family"] for call in (norm, down, gate, up, collapse)] != [
                    "hc_pre_norm", "block_fp8", "hc_pre_down_gate", "block_fp8", "hc_pre_collapse"]:
                continue
            between = [
                events[index]
                for left, right in zip(positions, positions[1:], strict=False)
                for index in range(left + 1, right)
            ]
            if len(between) != 4 or any(event["kind"] != "barrier" or event["scope"] != "grid" for event in between):
                continue
            rank, up_rank, width = int(gate["rank"]), int(gate["up_rank"]), int(collapse["width"])
            columns = width // blocks
            tokens = int(norm["tokens"])
            if (not gate.get("inject") or any(int(call["tokens"]) != tokens for call in (gate, collapse))
                    or any(int(call.get("local_m") or 1) != tokens for call in (down, up))
                    or down["result"] != gate["down"]
                    or up["result"] != collapse["up"]
                    or norm["result"] != collapse["norm"]
                    or gate["result"] not in up["value"] or norm["result"] not in down["value"]
                    or up_rank % blocks or not 0 < rank - up_rank <= blocks or columns != 32 or width % blocks
                    or int(down["k"]) // 2048 not in {2, 4} or int(up["k"]) not in {256, 512}
                    or down.get("activation_quantization") != "ggml_q8_1"
                    or up_rank // blocks % (warps // (int(down["k"]) // 2048))
                    or int(collapse["hc_count"]) * columns % (warps * (2048 // int(up["k"])))
                    or not set(_names(gate["inject"])) <= set(_names(down["signature"]))
                    or not set(_names(collapse["norm"], collapse["result"])) <= set(_names(up["signature"]))):
                continue
            # The collapse output may reuse the storage of the gate output, which the
            # up projection of a slower CTA can still be reading: keep the latter private.
            # It holds one row per token.
            gate_off = region("hyper_connection_gate", 4 * up_rank * tokens)
            private = f"(ftt_grid_barrier.to(tl.pointer_type(tl.uint8)) + {gate_off}).to(tl.pointer_type(tl.float32))"
            up["value"], gate["result"] = up["value"].replace(gate["result"], private), private
            down["cpp_gate"], up["cpp_collapse"] = gate, collapse
            dropped |= {positions[2], positions[2] - 1, positions[4], positions[4] - 1}
        if dropped:
            function["schedule"]["consumer_events"] = [
                event for index, event in enumerate(events) if index not in dropped
            ]


def _names(*expressions) -> list[str]:
    return [
        name
        for text in expressions
        for name in _POINTER_NAME.findall(str(text))
        if name not in {"to", "tl", "pointer_type", "float32"}
    ]


def _published_row(read, width, rows, producer) -> int | None:
    """The first published row that `read` covers, when it reads whole rows of the producer's result."""
    if not producer or producer[0] is None:
        return None
    storage, start, stop = producer[0]
    row = 4 * width
    if (read[0] != storage or read[1] < start or read[2] > stop or (read[1] - start) % row
            or read[2] - read[1] != rows * row):
        return None
    return (read[1] - start) // row


def _share_quantized(descriptor, region) -> None:
    """Quantize an activation once, in its producer, instead of in all CTAs.

    Purely a reading of the scheduled call graph: producer and consumers belong
    to one device function, a grid barrier separates them, and a later producer
    of the same width may only reuse the region after another grid barrier.
    """
    calls = {call["symbol"]: call for call in descriptor.get("render_calls", ())}
    blocks = int(descriptor["grid_total_blocks"])
    for function in descriptor.get("device_functions", ()):
        epoch, live, last_read = 0, {}, {}
        for event in function["schedule"]["consumer_events"]:
            if event["kind"] == "barrier":
                epoch += event["scope"] == "grid"
                continue
            call = calls.get(event.get("symbol"))
            if call is None:
                continue
            width = None if "cpp_collapse" in call else _q8_operand(call)
            producer = live.get(width)
            row = _published_row(_extent(_storage(call, writes=False)[0]), width, _q8_rows(call), producer)
            q8_consumed_owner = None
            if producer and producer[2] < epoch and row is not None:
                owner = producer[1]
                if "cpp_q8_target" not in owner:
                    rows = _q8_published_rows(owner)
                    owner["cpp_q8_target"] = region(f"q8_{width}x{rows}", rows * (width + width // 4))
                call["cpp_q8_source"] = owner["cpp_q8_target"] + row * (width + width // 4)
                call["cpp_q8_owner"] = owner["call"]
                last_read[width] = epoch
                q8_consumed_owner = owner
            # Mark any live producer whose workspace output is read as float (non-Q8 consumer).
            for buf in _storage(call, writes=False):
                ext = _extent(buf)
                for entry in live.values():
                    if entry is None or entry[1] is q8_consumed_owner:
                        continue
                    if ext[0] == entry[0][0] and ext[1] < entry[0][2] and entry[0][1] < ext[2]:
                        entry[1]["cpp_q8_has_float_reader"] = True
            call = call.get("cpp_collapse", call)
            written = [_extent(buffer) for buffer in _storage(call, writes=True) if buffer["storage"] == "workspace"]
            for key, entry in list(live.items()):
                if entry and any(entry[0][1] < stop and start < entry[0][2] for _, start, stop in written):
                    live[key] = None
            width = _q8_width(call)
            if width is None or (call["family"] == "routed_bank_gate_up" and width // blocks % 32):
                continue
            result = next(
                (ext for ext in written if ext[2] - ext[1] == 4 * width * _q8_published_rows(call)), None,
            )
            # One region per width: an unfinished reader keeps the next producer private.
            live[width] = (result, call, epoch) if result and last_read.get(width, -1) < epoch else None
        # Any producer still live at function exit may be read outside this device function.
        for entry in live.values():
            if entry is not None:
                entry[1]["cpp_q8_has_float_reader"] = True
        # Any routed_bank_gate_up that published Q8 and had no float reader can skip its dead workspace float write.
        for call in calls.values():
            if (
                call.get("family") == "routed_bank_gate_up"
                and "cpp_q8_target" in call
                and not call.get("cpp_q8_has_float_reader")
            ):
                call["cpp_q8_only"] = True


def _validate_amd_dense_or_routing(call: dict[str, object], descriptor: dict[str, object], warps: int) -> bool:
    family = call.get("family")
    if family == "dense_matmul" and call.get("variant") == "gemv":
        rows = int(call["local_n_capacity"])
        row_warps = max(1, warps // rows)
        if int(call["local_k_capacity"]) % (128 * row_warps) != 0:
            raise CodegenError(
                f"AMD dense GEMV requires K divisible by {128 * row_warps}, got {call['local_k_capacity']}."
            )
        return True
    if family == "staged_routing" and call.get("variant") == "local":
        block_threads = int(descriptor["block_threads"])
        if int(call["capacity"]) != block_threads or int(call.get("k", 0)) > 32:
            raise CodegenError("AMD staged_routing/local requires capacity == block_threads and k <= 32.")
        return True
    return False


def _validate_amd_call(call: dict[str, object], descriptor: dict[str, object], warps: int, blocks: int, region) -> None:
    family = call.get("family")
    if call.get("variant") in ("q4_wmma", "sequence"):
        return  # prefill tiles and heads: ordinary CTAs with their own preconditions
    if family == "block_fp8":
        pairs = int(call["k"]) // 64
        if (int(call["k"]) % 256 or pairs & (pairs - 1) or pairs // 32 > warps
                or call.get("activation_quantization") not in {"ggml_q8_1", "none"}):
            raise CodegenError(f"AMD INT4 projection does not support K={call['k']}.")
        if "cpp_gate" in call and "cpp_q8_source" not in call:
            raise CodegenError("AMD fused HC gate projection requires a shared Q8 activation source.")
    elif _validate_amd_dense_or_routing(call, descriptor, warps):
        pass
    elif family in {"routed_bank_gate_up", "routed_bank_down"}:
        if int(call["expert_rows"]) * int(call["routes"]) % blocks or int(call["expert_rows"]) % blocks:
            raise CodegenError("AMD routed banks need a grid that divides the expert rows.")
        if family == "routed_bank_gate_up" and int(call["hidden_size"]) != 2048:
            raise CodegenError("AMD routed gate/up needs 2048 input features.")
        if family == "routed_bank_down" and (int(call["hidden_size"]) not in {256, 512, 1024, 2048}
                                             or int(call["routes"]) % (2048 // int(call["hidden_size"]))):
            raise CodegenError("AMD routed down needs whole warps of routes.")
    elif family == "gdn_recurrent":
        if (call.get("a_weight_encoding") or call.get("b_weight_encoding") or not call.get("qk_norm_add")
                or call.get("round_normalized_qk") or call.get("round_beta") or call.get("round_core")
                or int(call["local_m"]) > 8 or int(call["key_dim"]) % 128 or int(call["value_dim"]) % 32
                or int(call["value_dim"]) % int(call["local_capacity"])
                or str(call["active_values"]) != str(call["local_capacity"])):
            raise CodegenError("AMD GDN update needs dense gate projections and value rows of one head per CTA.")
        if int(call["local_m"]) > 1:
            # The tokens' core outputs all wait for one barrier; the IR scratch holds one token.
            call["cpp_core_offset"] = region(
                "gdn_core", 4 * int(call["local_m"]) * int(call["value_heads"]) * int(call["value_dim"]))
    elif family == "qsa_indexer":
        _configure_qsa_indexer_call(call, blocks, region)
    elif family == "dsa_paged_attention":
        _validate_attention(call, descriptor)
        if call.get("variant") != "prefill_rows":
            call["cpp_scratch_offset"] = region(
                "attention_partials",
                4 * int(call.get("tokens", 1)) * blocks * int(call["num_query_heads"]) * (int(call["head_dim"]) + 2))
    if _arena_bytes(call, descriptor) > LDS_ARENA_BYTES:
        raise CodegenError(f"{call.get('call')} exceeds the shared LDS arena.")


def _configure_qsa_indexer_call(call: dict[str, object], blocks: int, region) -> None:
    if (int(call["dim"]) != 128 or int(call["rotary_half"]) != 32 or int(call["page_size"]) % int(call["ratio"])
            or not call.get("can_rank") or int(call["budget"]) % int(call["ratio"])):
        raise CodegenError("AMD sparse index needs 128 key features with a 64-feature rotary prefix.")
    # A decode step of several tokens ranks its query rows side by side.
    toks = int(call.get("tokens", 1))
    rows = toks if 1 < toks <= blocks and toks < 16 else 1
    # A prefill chunk prepares the keys once and ranks four rows per CTA at a time.
    chunk = toks >= 16 and int(call["tokens"]) % 4 == 0 and blocks > 1
    winner_rows = blocks if chunk else rows
    block = int(call.get("query_block", 1))
    if block > 1 and (not chunk or int(call["tokens"]) % block):
        raise CodegenError("AMD shared QSA selection needs a prefill chunk of whole query blocks.")
    call["cpp_scratch_offset"] = region(
        "qsa_winners", 4 * winner_rows * int(call["budget"]) // int(call["ratio"]),
    )
    if chunk:
        call["cpp_prepared_offset"] = region("qsa_prepared", 2 * int(call["group_tile"]) * int(call["dim"]))
        call["cpp_row_keys_offset"] = region("qsa_row_keys", 4 * 4 * blocks * int(call["group_tile"]))
    if rows > 1:
        call["cpp_keys_offset"] = region("qsa_keys", 4 * rows * int(call["group_tile"]))


def configure_amd_entry(descriptor: dict[str, object]) -> None:
    """Validate the RDNA templates' preconditions and lay out launch scratch."""
    descriptor["amd_lds_arena"] = LDS_ARENA_DECLARATION
    warps, blocks = int(descriptor["warps"]), int(descriptor["grid_total_blocks"])
    scratch = descriptor.get("launch_scratch")
    cursor = int(scratch["nbytes"]) if scratch else 0
    regions: dict[str, tuple[int, int]] = {}

    def region(name: str, nbytes: int) -> int:
        # Calls of one family run in distinct barrier epochs and share a region.
        nonlocal cursor
        if scratch is None:
            raise CodegenError(f"{name} needs the resident-grid launch scratch.")
        if name not in regions or regions[name][1] < nbytes:
            cursor = -(-cursor // _SCRATCH_ALIGNMENT) * _SCRATCH_ALIGNMENT
            regions[name] = (cursor, nbytes)
            cursor += nbytes
        return regions[name][0]

    for call in descriptor.get("render_calls", ()):
        if call.get("family") == "gdn_recurrent":
            call["cpp_blocks"] = blocks
    if scratch is not None:
        _fuse_hyper_connections(descriptor, region)
        _overlap_shared_expert(descriptor, region)
        _overlap_multi_token_shared_expert(descriptor, region)
        _share_quantized(descriptor, region)
        _quantize_rows_once(descriptor, region)
        _prefetch_weights(descriptor)
        # Only the resident grid runs long enough to lose its own instructions from L2.
        descriptor["cpp_prefetch_code"] = blocks > 1 and warps >= 4
    for call in descriptor.get("render_calls", ()):
        _validate_amd_call(call, descriptor, warps, blocks, region)
    if scratch:
        descriptor["launch_scratch"] = {**scratch, "counter_nbytes": int(scratch["nbytes"]), "nbytes": cursor}
    render_calls = descriptor.get("render_calls", ())
    descriptor["amd_plan"] = {
        "lds_arena_bytes": LDS_ARENA_BYTES,
        "prefetch_code": bool(descriptor.get("cpp_prefetch_code", False)),
        "hc_fused_calls": sum(1 for c in render_calls if "cpp_gate" in c or "cpp_collapse" in c),
        "q8_shared_producers": sum(1 for c in render_calls if "cpp_q8_target" in c),
        "q8_shared_consumers": sum(1 for c in render_calls if "cpp_q8_source" in c),
        "q8_only_producers": sum(1 for c in render_calls if c.get("cpp_q8_only")),
        "q8_private_calls": sum(1 for c in render_calls if "cpp_q8_private" in c),
        "weight_prefetch_sites": sum(
            1
            for fn in descriptor.get("device_functions", ())
            for event in fn["schedule"]["consumer_events"]
            if "cpp_prefetch" in event
        ),
        "scratch_regions": sorted(regions.keys()),
    }


def _overlaps(a: tuple[str, int, int], b: tuple[str, int, int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _entry_rw_extents(ctx: Mapping[str, object]) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    reads, writes = [], []
    for call in ctx.get("render_calls", ()):
        for item in call.get("inputs") or ():
            for buf in item.get("buffers") or ():
                if buf.get("abi"):
                    reads.append(_extent(buf["abi"]))
        for item in call.get("outputs") or ():
            for buf in item.get("buffers") or ():
                if buf.get("abi"):
                    writes.append(_extent(buf["abi"]))
    return reads, writes


def _single_call(contexts: list[dict[str, object]], eid: int, family: str, variant: str):
    calls = contexts[eid].get("render_calls") or ()
    if len(calls) != 1:
        return None
    call = calls[0]
    return call if call.get("family") == family and call.get("variant") == variant else None


def _sole_workspace_consumer(
    contexts: list[dict[str, object]],
    rw_cache: dict[int, tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]],
    seq: list[int],
    prod_idx: int,
    ext: tuple[str, int, int],
    consumer_family: str,
    consumer_variant: str,
) -> int | None:
    if ext[0] != "workspace":
        return None
    consumer_pos = None
    for pos in range(prod_idx + 1, len(seq)):
        eid = seq[pos]
        reads, writes = rw_cache[eid]
        if any(_overlaps(ext, r) for r in reads):
            if consumer_pos is not None or _single_call(contexts, eid, consumer_family, consumer_variant) is None:
                return None
            consumer_pos = pos
        if any(_overlaps(ext, w) for w in writes):
            if consumer_pos is None:
                return None
            # Overwritten cleanly after the sole consumer; if exact/superset overwrite, live range ends.
            if any(w[0] == ext[0] and w[1] <= ext[1] and w[2] >= ext[2] for w in writes):
                break
    return consumer_pos


def _collect_prefill_fp16_pairs(
    contexts: list[dict[str, object]],
    rw_cache: dict[int, tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]],
    func_seqs: list[list[int]],
) -> tuple[list[tuple[int, int]], set[int]]:
    gate_down_pairs: list[tuple[int, int]] = []
    bad_eids: set[int] = set()
    for seq in func_seqs:
        for idx, eid in enumerate(seq):
            if _single_call(contexts, eid, "routed_bank_gate_up", "q4_wmma") is not None:
                _, writes = rw_cache[eid]
                if len(writes) == 1:
                    cpos = _sole_workspace_consumer(
                        contexts, rw_cache, seq, idx, writes[0], "routed_bank_down", "q4_wmma",
                    )
                    if cpos is not None:
                        ceid = seq[cpos]
                        dcall = _single_call(contexts, ceid, "routed_bank_down", "q4_wmma")
                        creads, _ = rw_cache[ceid]
                        if (
                            dcall is not None
                            and dcall.get("activation_quantization") == "fp16_operands"
                            and creads
                            and creads[0] == writes[0]
                        ):
                            gate_down_pairs.append((eid, ceid))
                        else:
                            bad_eids.update((eid, ceid))
                    else:
                        bad_eids.add(eid)
    return gate_down_pairs, bad_eids


def configure_amd_package(package: dict[str, object]) -> dict[str, object]:
    """Apply lossless cross-entry AMD prefill workspace contracts and return their attested plan summary.

    routed_bank_gate_up/q4_wmma -> routed_bank_down/q4_wmma: store the private intermediate in FP16
    (value-preserving because routed_bank_down already declares activation_quantization='fp16_operands',
    halving workspace DRAM traffic). Per-route FP16 output rounding is declared directly in the typed IR
    (nn.routed_bank_down output_dtype='float16' -> nn.hc_inject_routed_rows) and numerical_contract.
    """
    contexts: list[dict[str, object]] = package.get("native_program_contexts") or []
    manifest = package.get("cpp_programs") or {}
    invocations = manifest.get("invocations") or []
    if not contexts or not invocations:
        return {}
    # Build per-function unique chronological entry step sequences from program_execution when available.
    exec_info = manifest.get("program_execution") or {}
    sym_to_eid = {str(c["symbol"]): int(c["entry_id"]) for c in contexts}
    func_seqs: list[list[int]] = []
    if exec_info.get("functions"):
        if not all(
            all(s.get("kind") == "program" for s in fn_item.get("steps", ()))
            for fn_item in exec_info["functions"]
        ):
            return {}
        for fn_item in exec_info["functions"]:
            steps = [sym_to_eid[s["symbol"]] for s in fn_item.get("steps", ())
                     if s.get("symbol") in sym_to_eid]
            if steps:
                func_seqs.append(steps)
    else:
        func_seqs = [[int(inv["entry_id"]) for inv in invocations]]

    rw_cache = {int(c["entry_id"]): _entry_rw_extents(c) for c in contexts}
    gate_down_pairs, bad_eids = _collect_prefill_fp16_pairs(contexts, rw_cache, func_seqs)

    applied_mid: list[list[int]] = []
    for geid, deid in gate_down_pairs:
        if geid in bad_eids or deid in bad_eids:
            continue
        contexts[geid]["render_calls"][0]["cpp_fp16_mid"] = True
        contexts[deid]["render_calls"][0]["cpp_fp16_mid"] = True
        applied_mid.append([geid, deid])

    return {
        "fp16_mid_pairs": sorted(applied_mid),
    }
