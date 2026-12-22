# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve verified pool origins across reusable kernel-function boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from math import gcd

from flagmega.abi.package.dim_format import emit_triton_scalar_type
from flagmega.errors import CodegenError
from flagmega.ir import verify_buffer_plan

OFFSET_TABLE = "_flagmega_function_offsets"
CALL_RECORD = "_flagmega_call_offsets"
ROW_INDEX = "_flagmega_bank_row_index"
_POOLS = {"rdata", "workspace"}


def expert_bank_pointer_binding(pool, abi):
    """Project a typed root directly, including the CUDA mapped device alias."""
    root = pool.get("expert_bank")
    if root is None:
        return None
    if (abi["scalar_dtype"] != root["dtype"] or abi.get("pool_byte_offset") != 0
            or abi.get("pool_scope_stride_bytes", 0) or "view_byte_offset" in abi):
        raise CodegenError("Expert bank calls require whole typed roots at byte offset zero.")
    return {"kind": "argument", "source": pool["name"]}


def bank_row_strides(module, plan):
    """Dynamic bank rows have a stride; static grouped weights have none.

    ``rdata_group`` also describes ordinary unrolled checkpoint tensors.
    Their call records already hold absolute row addresses, so grouping
    alone must not introduce another runtime row displacement.
    """
    dynamic_rows = {
        row.id for row in module.nodes
        if row.op in {"control.bank_get", "tir.bank_get"}
        and module.node_map[row.inputs[1]].op not in {"builtin.scalar_const", "tir.scalar_const"}
    }
    if not dynamic_rows:
        return {}
    result = {}
    buffers = plan.buffer_map
    for buffer in plan.buffers:
        source = buffer
        seen = set()
        while source.id not in seen:
            seen.add(source.id)
            if source.source_node in dynamic_rows and source.role == "parameter_bank_row":
                # The logical row identity distinguishes a dynamic row-0 base
                # from a separately selected constant row sharing its storage.
                result["buffer:" + buffer.id] = source.nbytes
                break
            if source.alias_of is None:
                break
            source = buffers[source.alias_of]
    return result


def function_pool_origins(bindings, row_strides=None, *, entry=None):
    """Expose closed-call pool origins independently of signature savings.

    The same _origin proof drives pooled function arguments. A legal owned
    pointer stays owned when the argument-count heuristic keeps its explicit
    pointer ABI. No storage metadata or pointer expression is rewritten here.
    """
    calls = {}
    for caller, binding in bindings.items():
        for event in binding["call_abi"]["events"]:
            if event["kind"] == "function_call":
                calls.setdefault(str(event["callee"]), []).append((caller, event))
    result = {}
    for name, rows in calls.items():
        if name not in bindings or name == entry:
            continue
        origins_by_name = {}
        for argument in bindings[name]["arguments"]:
            if argument.get("runtime_value_kind", "pointer") != "pointer":
                continue
            origins = [_origin(bindings[caller], argument, event, row_strides)
                       for caller, event in rows]
            if any(origin is None for origin in origins):
                continue
            if len({(origin[0], origin[2]) for origin in origins}) != 1:
                continue
            alignment = gcd(*(gcd(origin[5], origin[4]) if origin[4] else origin[5]
                              for origin in origins))
            origins_by_name[argument["name"]] = {
                "schema": "flagmega.closed-function-pool-origin/v1",
                "storage": origins[0][0], "alignment_bytes": alignment,
                "calls": tuple((caller, str(event["call"])) for caller, event in rows),
            }
        result[name] = origins_by_name
    return result


def _pool_candidates(bindings, callee, rows, row_strides, table_linear_symbol):
    candidates = []
    for argument in (*callee["arguments"], *callee["pools"]):
        origins = [_origin(bindings[caller], argument, event, row_strides)
                   for caller, event in rows]
        if any(origin is None for origin in origins):
            continue
        if len({(origin[0], origin[2]) for origin in origins}) != 1:
            continue
        linear_symbols = {origin[6] for origin in origins if origin[6] is not None}
        if len(linear_symbols) > 1:
            continue
        linear_symbol = next(iter(linear_symbols), None)
        if linear_symbol is not None and table_linear_symbol not in (None, linear_symbol):
            continue
        candidates.append((str(argument["name"]), origins[0][0], origins[0][2],
                           [origin[3] for origin in origins],
                           [origin[7] for origin in origins],
                           linear_symbol,
                           origins[0][4], gcd(*(origin[5] for origin in origins)),
                           argument.get("runtime_value_kind", "pointer")))
    return candidates


def _attach_record_affines(fields, groups, start, width):
    for field in fields:
        if "record_column" not in field:
            continue
        _, offsets, group_linear, _ = groups[field["record_column"]]
        if any(group_linear):
            continue
        stride = offsets[1] - offsets[0]
        if all(value == offsets[0] + index * stride for index, value in enumerate(offsets)):
            field["record_affine"] = {
                "record_start": start, "record_width": width,
                "base": offsets[0], "stride": stride,
                "records": len(offsets),
            }


def plan_function_pool_abis(bindings: Mapping[str, Mapping],
                            row_strides: Mapping[str, int] | None = None,
                            entry: str | None = None) -> tuple[dict, list]:
    """Prove each physical argument's origin at every closed direct call.

    A function-relative pool frame is an address within its caller's pool,
    not a new allocation. Its frame displacement belongs in the same record
    as pooled tensor views. External allocations and dynamic views remain
    explicit arguments because these contracts do not prove their origins.

    The entry is the one caller whose pool parameters are the kernel's own
    arguments rather than addresses within an enclosing pool, so a callee it
    invokes directly cannot resolve a frame against them: folding the formal
    away there would emit pool arithmetic over a plain kernel argument.
    """
    calls: dict[str, list[tuple[str, Mapping]]] = {}
    for caller, binding in bindings.items():
        for event in binding["call_abi"]["events"]:
            if event["kind"] == "function_call":
                calls.setdefault(str(event["callee"]), []).append((caller, event))
    plans = {}
    values = []
    linear_values = []
    table_linear_symbol = None
    for name, rows in calls.items():
        if name not in bindings:
            continue
        candidates = _pool_candidates(bindings, bindings[name], rows, row_strides, table_linear_symbol)
        roots = sorted({candidate[1] for candidate in candidates})
        # A dynamic bank-row displacement is required address semantics,
        # including when pooling does not reduce the signature's size.
        dynamic_rows = any(candidate[6] for candidate in candidates)
        if len(candidates) < 2 and not dynamic_rows:
            continue
        fields, groups = _pool_binding_fields(candidates)
        if len(candidates) <= len(roots) + bool(groups) and not dynamic_rows:
            continue
        start = len(values)
        width = len(groups)
        _attach_record_affines(fields, groups, start, width)
        for _, _, group_linear, group_symbol in groups:
            if any(group_linear) and group_symbol is not None:
                table_linear_symbol = group_symbol
        for row in range(len(rows)):
            values.extend(anchor[row] for _, anchor, _, _ in groups)
            linear_values.extend(lin_anchor[row] for _, _, lin_anchor, _ in groups)
        plans[name] = {
            "schema": "flagmega.function-pool-abi/v2",
            "bindings": fields,
            "pools": [{"storage": storage, "parameter": pool_parameter(storage)} for storage in roots],
            "record_width": width,
            "calls": [{"caller": caller, "call": str(event["call"]),
                       "record_offset": start + row * width}
                      for row, (caller, event) in enumerate(rows)],
        }
    if values:
        table = {"name": OFFSET_TABLE, "dtype": "int64", "values": values}
        if any(linear_values) and table_linear_symbol is not None:
            table["linear_symbol"] = table_linear_symbol
            table["linear_strides"] = linear_values
        tables = [table]
    else:
        tables = []
    return plans, tables


def _pool_binding_fields(candidates):
    fields = []
    groups = []
    for formal, storage, dtype, offsets, linear_strides, linear_symbol, row_stride, alignment, value_kind in candidates:
        field = {"formal": formal, "storage": storage, "scalar_dtype": dtype,
                 "alignment_bytes": gcd(alignment, row_stride) if row_stride else alignment}
        if value_kind == "scalar":
            field["value_kind"] = "scalar"
        if row_stride:
            # A parameter-bank row: the callee is invoked once per
            # loop trip against one binding, so its address is the
            # group base plus the trip index times this stride.
            field["row_stride_bytes"] = int(row_stride)
        if len(set(zip(offsets, linear_strides, strict=True))) == 1:
            field["byte_offset"] = offsets[0]
            if linear_strides[0]:
                field["linear_symbol"] = linear_symbol
                field["linear_stride_bytes"] = linear_strides[0]
        else:
            match = None
            for column, (root, anchor, lin_anchor, group_symbol) in enumerate(groups):
                if root != storage or (linear_symbol is not None and group_symbol not in (None, linear_symbol)):
                    continue
                deltas = {a - b for a, b in zip(offsets, anchor, strict=True)}
                lin_deltas = {a - b for a, b in zip(linear_strides, lin_anchor, strict=True)}
                if len(deltas) == 1 and len(lin_deltas) == 1:
                    delta = deltas.pop()
                    lin_delta = lin_deltas.pop()
                    if -(2**63) <= delta < 2**63 and -(2**63) <= lin_delta < 2**63:
                        match = column, delta, lin_delta
                        break
            if match is None:
                match = len(groups), 0, 0
                groups.append((storage, offsets, linear_strides, linear_symbol))
            field.update(record_column=match[0], byte_offset=match[1])
            if match[2]:
                field["linear_symbol"] = linear_symbol
                field["linear_stride_bytes"] = match[2]
        fields.append(field)
    return fields, groups


def _origin(caller: Mapping, argument: Mapping, event: Mapping,
            row_strides: Mapping[str, int] | None = None):
    pools = {str(pool["storage"]): pool for pool in caller["pools"]}
    linear_symbol = None
    linear_stride = 0
    if "buffer" in argument:
        edge = next((edge for edge in (*event["arguments"], *event["results"])
                     if str(edge["formal"]) == str(argument["buffer"])), None)
        if edge is None or edge.get("actual_runtime_value_kind") != "pointer":
            return None
        abi = edge["actual_abi"]
        storage = str(abi.get("storage"))
        pool = pools.get(storage)
        if (storage not in _POOLS or pool is None or not abi.get("pooled", False)
                or str(edge["actual_runtime_argument"]) != str(pool["name"])
                or int(abi.get("pool_scope_stride_bytes", 0))
                or "view_byte_offset" in abi):
            return None
        dtype = str(abi["scalar_dtype"])
        offset = int(abi["pool_byte_offset"])
        linear = abi.get("pool_byte_offset_linear")
        if linear is not None:
            linear_symbol = str(linear["symbol"])
            linear_stride = int(linear["stride_bytes"])
        itemsize = int(abi["scalar_itemsize"])
        if itemsize <= 0 or offset % itemsize or linear_stride % itemsize:
            raise CodegenError("Function pool ABI requires scalar-aligned byte offsets.")
        stride = int((row_strides or {}).get("buffer:" + str(abi.get("buffer")),
                     (row_strides or {}).get(str(abi.get("physical_buffer")), 0)))
        alignment = abi.get("alignment_bytes", 1)
    else:
        storage = str(argument["storage"])
        pool = pools.get(storage)
        if storage not in _POOLS or pool is None or int(pool.get("scope_count", 1)) != 1:
            return None
        frame = next((frame for frame in event["memory_pools"]
                      if str(frame["memory_space"]) == storage), None)
        dtype = "uint8"
        offset = int(frame["offset"]) if frame is not None else 0
        linear = frame.get("offset_linear") if frame is not None else None
        if linear is not None:
            linear_symbol = str(linear["symbol"])
            linear_stride = int(linear["stride_bytes"])
        # A pool frame is not a bank row, so it has no per-row stride.
        stride = 0
        # Old records contain no frame-alignment proof. Do not infer one
        # from an offset or borrow it from a neighboring tensor.
        alignment = frame.get("alignment_bytes", 1) if frame is not None else 1
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise CodegenError("Function pool ABI alignment must be a positive power of two.")
    if not 0 <= offset < 2**63 or not 0 <= linear_stride < 2**63:
        raise CodegenError("Function pool ABI displacement does not fit signed i64.")
    return storage, str(pool["name"]), dtype, offset, stride, alignment, linear_symbol, linear_stride


def pool_parameter(storage: str) -> str:
    return f"_flagmega_call_pool_{storage}"


def function_pool_aliases(plan: Mapping | None) -> dict[str, str]:
    if plan is None:
        return {}
    aliases = {}
    for field in plan["bindings"]:
        offset = str(field["byte_offset"])
        if "record_column" in field:
            # The module owns an immutable offset table. Ordinary loads allow
            # reuse within an invocation while retaining its dynamic record index.
            affine = field.get("record_affine")
            if affine is None:
                offset = (f"tl.load({OFFSET_TABLE}.to(tl.pointer_type(tl.int64)) + "
                          f"{CALL_RECORD} + {field['record_column']})")
            else:
                if any(type(affine[name]) is not int for name in
                       ("record_start", "record_width", "base", "stride", "records")):
                    raise CodegenError("Affine record proof requires integer parameters")
                if affine["record_width"] != plan["record_width"] or affine["records"] != len(plan["calls"]):
                    raise CodegenError("Affine record proof must match its complete call domain")
                if any(call["record_offset"] != affine["record_start"] + index * affine["record_width"]
                       for index, call in enumerate(plan["calls"])):
                    raise CodegenError("Affine record proof requires contiguous scalar records")
                index = (f"((tl.cast({CALL_RECORD}, tl.int64) - "
                         f"{affine['record_start']}) // {affine['record_width']})")
                offset = f"({affine['base']} + {index} * {affine['stride']})"
            if field["byte_offset"]:
                offset = f"({offset} + {field['byte_offset']})"
        if field.get("linear_stride_bytes"):
            lstride = int(field["linear_stride_bytes"])
            lsym = str(field["linear_symbol"])
            displacement = f"tl.cast(dim_{lsym}, tl.int64) * {lstride}"
            offset = (displacement if offset == "0"
                      else f"({offset} + {displacement})")
        if field.get("row_stride_bytes"):
            # The planner binds a bank row to its group's index-0 member and
            # records the group identity so codegen can reach the other rows;
            # this is where the trip's row index becomes an address.
            stride = int(field["row_stride_bytes"])
            # Static calls may specialize the index to a Python integer.
            # tl.cast normalizes constants and runtime scalars alike before
            # multiplying the byte stride in signed 64-bit arithmetic.
            displacement = f"tl.cast({ROW_INDEX}, tl.int64) * {stride}"
            offset = (displacement if offset == "0"
                      else f"({offset} + {displacement})")
        base = f"{pool_parameter(field['storage'])}.to(tl.pointer_type(tl.uint8))"
        pointer = base if offset == "0" else f"({base} + {offset})"
        alignment = int(field.get("alignment_bytes", 1))
        if alignment > 1:
            pointer = f"tl.multiple_of({pointer}, {alignment})"
        alias = (
            f"{pointer}.to(tl.pointer_type({emit_triton_scalar_type(str(field['scalar_dtype']))}))"
        )
        # A pooled address can back a by-value scalar formal. Preserve that
        # formal's value ABI when folding its physical allocation into a pool.
        aliases[str(field["formal"])] = f"tl.load({alias})" if field.get("value_kind") == "scalar" else alias
    return aliases


def function_pool_signature(signature, plan: Mapping | None, *, has_tables: bool):
    removed = set(function_pool_aliases(plan))
    retained = [value for value in signature if value not in removed]
    if plan is not None and any(
            field.get("row_stride_bytes") for field in plan["bindings"]):
        retained.append(ROW_INDEX)
    if has_tables:
        retained.append(OFFSET_TABLE)
    if plan is not None:
        retained.extend(pool["parameter"] for pool in plan["pools"])
        if plan["record_width"]:
            retained.append(CALL_RECORD)
    return retained


def function_pool_actuals(caller, call, plan: Mapping | None, actuals: Mapping[str, str], *,
                          has_tables: bool, row_index: str | None = None):
    result = []
    if plan is not None and any(
            field.get("row_stride_bytes") for field in plan["bindings"]):
        # One call site serves every trip, so the row this invocation reads is
        # only known from the loop's induction variable. A non-loop call still
        # reads row zero, but the callee casts this with ``.to(tl.int64)``, so
        # it must arrive as a tl value rather than a bare Python ``int``.
        result.append(row_index if row_index is not None else "tl.full((), 0, tl.int64)")
    if has_tables:
        result.append(actuals.get(OFFSET_TABLE, OFFSET_TABLE))
    if plan is None:
        return result
    pools = {str(pool["storage"]): str(pool["name"]) for pool in caller["pools"]}
    result.extend(actuals[pools[str(pool["storage"])]] for pool in plan["pools"])
    if plan["record_width"]:
        row = next(row for row in plan["calls"]
                   if row["caller"] == caller["function"] and row["call"] == call.call_id)
        displacement = str(row["record_offset"])
        if row_index is not None:
            # A loop body has one call site but one record per iteration, so
            # stride the scalar record displacement by the runtime row index.
            displacement = f"{displacement} + ({row_index}) * {plan['record_width']}"
        # Pass a tensor scalar to avoid constexpr specialization for each
        # static call. A pointer here makes LLVM hoist every row's address
        # into the entry and keep it live across the whole persistent graph.
        result.append(f"tl.cast({displacement}, tl.int64)")
    return result


def constant_binding_value(module, buffer_id):
    plan = verify_buffer_plan(module)
    seen = set()
    while buffer_id not in seen:
        seen.add(buffer_id)
        buffer = plan.buffer_map[buffer_id]
        node = module.node_map.get(str(buffer.source_node or buffer_id))
        if node is not None and node.op in {"builtin.scalar_const", "tir.scalar_const"}:
            return node.attrs["value"]
        if buffer.alias_of is None:
            break
        buffer_id = buffer.alias_of
    raise CodegenError("A shared GPU entry requires a typed constant or root scalar argument.")


def pointer_binding(source, dtype, offset=0, stride=0, *, linear_source=None, linear_stride=0):
    binding = dict(kind="pointer", source=source, dtype=dtype, byte_offset=offset, scope_stride_bytes=stride)
    if linear_stride:
        binding["linear_source"] = linear_source
        binding["linear_stride_bytes"] = int(linear_stride)
    return binding


def typed_call_bindings(module, root, signature, callee, physical, pool_plan):
    """Use typed edges, pool frames and resource bindings, never emitted text."""
    edges = {e["formal"]: e for e in (*physical["arguments"], *physical["results"])}
    pools = {p["storage"]: p for p in root["pools"]}
    actuals = {}
    for argument in callee["arguments"]:
        if argument["name"] not in signature:
            continue
        edge = edges[argument["buffer"]]
        kind, abi = edge["actual_runtime_value_kind"], edge["actual_abi"]
        if kind == "immediate":
            value = dict(kind="immediate", dtype=edge["formal_abi"]["scalar_dtype"],
                         value=constant_binding_value(module, str(edge["actual"])))
        elif kind == "scalar":
            value = dict(kind="scalar_argument", source=edge["actual_runtime_argument"],
                         dtype=edge["formal_abi"]["scalar_dtype"], add=0)
        else:
            if "view_byte_offset" in abi:
                raise CodegenError("Shared GPU entries require a root-addressable view offset.")
            value = expert_bank_pointer_binding(pools.get(abi["storage"], {}), abi)
            if value is None:
                linear = abi.get("pool_byte_offset_linear")
                value = pointer_binding(
                    edge["actual_runtime_argument"], abi["scalar_dtype"],
                    int(abi.get("pool_byte_offset", 0)), int(abi.get("pool_scope_stride_bytes", 0)),
                    linear_source=(None if linear is None else f"dim_{linear['symbol']}"),
                    linear_stride=(0 if linear is None else int(linear["stride_bytes"])),
                )
        actuals[argument["name"]] = value
    frames = {f["memory_space"]: f for f in physical["memory_pools"]}
    for pool in callee["pools"]:
        if pool["name"] not in signature:
            continue
        storage = pool["storage"]
        parent = pools[storage]
        frame = frames.get(storage)
        linear = frame.get("offset_linear") if frame else None
        actuals[pool["name"]] = pointer_binding(
            parent["name"], "uint8", int(frame["offset"]) if frame else 0,
            int(parent.get("scope_nbytes", 0)) if frame and int(parent.get("scope_count", 1)) > 1 else 0,
            linear_source=(None if linear is None else f"dim_{linear['symbol']}"),
            linear_stride=(0 if linear is None else int(linear["stride_bytes"])),
        )
    plan = pool_plan
    if OFFSET_TABLE in signature:
        actuals[OFFSET_TABLE] = dict(kind="argument", source=OFFSET_TABLE)
    if plan is not None:
        for pool in plan["pools"]:
            actuals[pool_parameter(pool["storage"])] = dict(kind="argument", source=pools[pool["storage"]]["name"])
        if plan["record_width"]:
            call_id = physical.get("call", physical.get("call_id"))
            row = next(r for r in plan["calls"]
                       if r["caller"] == module.entry and r["call"] == call_id)
            actuals[CALL_RECORD] = dict(kind="immediate", dtype="int64", value=row["record_offset"])
    if ROW_INDEX in signature:
        raise CodegenError("A shared root GPU entry cannot invent a parameter-bank loop induction value.")
    return actuals
