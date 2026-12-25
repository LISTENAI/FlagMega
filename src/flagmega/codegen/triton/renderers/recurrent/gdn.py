# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gdn call rendering for bufferized Triton."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.grouped_coordinates import tiles_stay_within_groups
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.layout.single_owner import corex_gdn_recipe
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _buffer,
    _buffers,
    _checked_native_views,
    _next_power_of_two,
    _parameter,
    _pointer,
    _static_shape,
    _tensor_type,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.errors import CodegenError
from flagmega.ir import DType, VectorType, type_from_data
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type


def _gdn_state_pointer(raw, state):
    state_type = _parameter(raw, "inputs", "state").get("type")
    pointer = _pointer(state)
    if state_type is None or not is_ragged_gdn_type(type_from_data(state_type)):
        return pointer
    slots = _pointer(_buffer(raw, "inputs", "state", 2))
    slot_stride = state["abi"]["scalar_storage_strides"][1]
    return f"({pointer} + tl.load({slots}).to(tl.int64) * {slot_stride})"


def _gdn_sm120_views(raw, specs):
    return _checked_native_views(
        raw, specs, writable={"result", "state", "normalized_qkv", "beta", "gate", "core_scratch"},
        label="SM120 GDN", alignment=16, layer_slices={"state"})


def _has_corex_gdn_tiles(raw, family):
    return (raw["parameters"].get("corex_gdn_tiles")
            or raw.get("implementation") == f"tir.{family}.corex_tiles"
            or (raw.get("platform") == "iluvatar" and raw["variant"] == "persistent"
                and "task_mapping" in raw["parameters"]))


def _corex_gdn_tiles(raw, family, result, operand_views, writable):
    parameters = raw["parameters"]
    result_type = _tensor_type(result["abi"])
    state_type = type_from_data(_parameter(raw, "inputs", "state")["type"])
    recipe = corex_gdn_recipe(family, result_type, state_type, raw["semantic_attrs"])
    if (raw.get("platform") != "iluvatar" or raw["variant"] != "persistent"
            or not parameters.get("corex_gdn_tiles") or recipe is None
            or parameters.get("task_mapping") != recipe.to_data()
            or raw["facts"].get("requires") or raw["facts"].get("internal_grid_barriers") != 0):
        raise CodegenError("CoreX GDN requires its ordinary single-owner tile launch.")
    _checked_native_views(raw, {
        **operand_views,
        "convolution": (_buffer(raw, "inputs", "state", 0), (VectorType(DType.BFLOAT16, (8,)), (1, 1024, 3))),
        "recurrent": (_buffer(raw, "inputs", "state", 1), (VectorType(DType.FLOAT32, (4,)), (1, 32, 128, 32))),
    }, writable=writable, label="CoreX GDN", alignment=1, layer_slices={"convolution", "recurrent"})
    return {"corex_gdn_tiles": True, "task_launch_recipe": recipe.to_data(), "requires_task_launch": True}


def _token_state_pointers(raw, field: int) -> tuple[str, ...]:
    """Pointers to one field of the refs that receive the state after each token but the last."""
    if not raw.get("semantic_attrs", {}).get("token_states"):
        return ()
    buffers = [buffer for item in raw["inputs"]
               if item["formal"] == "state_out" or item["formal"].startswith("state_out_")
               for buffer in item["buffers"]]
    if not buffers or len(buffers) % 2:
        raise CodegenError("GDN token states need both state fields of every ref.")
    return tuple(_pointer(buffers[index + field]) for index in range(0, len(buffers), 2))


def _gdn_updates(raw) -> dict[str, object]:
    """The per-token updates a verify step applies first and then replaces with its own."""
    if not raw.get("semantic_attrs", {}).get("deferred_updates"):
        return {}
    updates = _buffer(raw, "inputs", "state_out")
    _, capacity, _, record = _static_shape(updates["abi"], "logical_shape")
    return {"updates": _pointer(updates), "update_capacity": capacity, "update_record": record}


def _gdn_convolution_call(raw) -> dict[str, object]:
    qkv = _buffer(raw, "inputs", "qkv")
    state = _buffer(raw, "inputs", "state", 0)
    weight = _buffer(raw, "inputs", "conv_weight")
    result = _buffer(raw, "outputs", "result_0")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 2:
        raise CodegenError("TIR GDN convolution requires a rank-two local output.")
    local_channel = "local_channels"
    global_channel = emit_logical_coordinate(
        result_abi, 1, ("0", local_channel)
    )
    attrs = raw.get("semantic_attrs", {})
    kernel = int(attrs["conv_kernel_size"])
    if raw["variant"] == "sm120_prefill":
        trace = {}
        if raw["parameters"].get("transactional_verify"):
            binding = _buffer(raw, "inputs", "state", 2)
            trace["verify_conv_trace"] = _pointer(binding)
            trace["trace_tokens"] = binding["abi"]["local_capacity_shape"][-2]
        if raw["parameters"].get("conv_inplace"):
            trace["conv_inplace"] = True
        if rows := raw["parameters"].get("conv_parallel_rows"):
            trace.update(conv_parallel_rows=rows, channel_tiles=local_shape[1] // raw["parameters"]["tile_channels"])
        return {
            **trace,
            "qkv": _pointer(qkv), "state": _pointer(state), "weight": _pointer(weight),
            "result": _pointer(result), "tokens": emit_active_extent(result_abi, 0),
            "source_strides": qkv["abi"]["scalar_storage_strides"],
            "result_strides": result_abi["scalar_storage_strides"],
            "weight_strides": weight["abi"]["scalar_storage_strides"],
            "history_stride": state["abi"]["scalar_storage_strides"][-1],
            "tile": int(raw["parameters"]["tile_channels"]),
            "round_products": bool(attrs.get("round_products", True)),
            "round_before_activation": bool(attrs.get("round_before_activation", True)),
            "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        }
    if raw["variant"] == "sm120_conv_l2":
        from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120 import gdn as contract
        weight_shape = _static_shape(weight["abi"], "logical_shape")
        weight_spec = next((spec for spec in contract.CONV_WEIGHTS if spec[1] == weight_shape), None)
        if kernel != 4 or weight_spec is None:
            raise CodegenError("SM120 GDN convolution requires four weights per channel.")
        return {
            **_gdn_sm120_views(raw, {
                "qkv": (qkv, contract.QKV), "state": (state, contract.HISTORY),
                "weight": (weight, weight_spec), "result": (result, contract.QKV),
            }),
            "round_products": bool(attrs.get("round_products", True)),
            "round_before_activation": bool(attrs.get("round_before_activation", True)),
            "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        }
    corex = {}
    if _has_corex_gdn_tiles(raw, "gdn_convolution"):
        tokens = _tensor_type(result_abi).tensor.shape[0]
        if int(raw["parameters"]["tile_channels"]) != 128:
            raise CodegenError("CoreX GDN convolution requires 128 channels per CTA.")
        corex = _corex_gdn_tiles(raw, "gdn_convolution", result, {
            "qkv": (qkv, (DType.BFLOAT16, (tokens, 8192))),
            "result": (result, (DType.BFLOAT16, (tokens, 8192))),
            "weight": (weight, (DType.BFLOAT16, (8192, 1, 4))),
        }, {"convolution", "result"})
    tiles = {}
    if raw["variant"] == "prefill_tiles":
        shape, warps = _static_shape(result_abi, "logical_shape"), int(raw["parameters"]["warps_per_cta"])
        tile_stride = int(raw["parameters"]["tile_channels"]) * warps
        if local_shape != shape or _token_state_pointers(raw, 0) or shape[0] < kernel or shape[1] % tile_stride != 0:
            raise CodegenError(
                "Prefill GDN convolution tiles need whole [tokens, channels] values with channels divisible by "
                f"{tile_stride}, tokens >= {kernel}, and no token states."
            )
        tiles = {"cpp_task_mapping": "independent-cta", "tile_tokens": int(raw["parameters"]["tile_tokens"]),
                 "channel_blocks": shape[1] // tile_stride, "total_channels": shape[1]}
    return {
        **corex,
        **tiles,
        "qkv": _pointer(qkv),
        "state": _gdn_state_pointer(raw, state),
        "token_states": _token_state_pointers(raw, 0),
        "weight": _pointer(weight),
        "result": _pointer(result),
        # Logical channel ownership and physical storage are independent:
        # inputs/weights may be owner-local while the result is a canonical
        # shared tensor (or vice versa). Resolve each operand's own ABI.
        "source_offset": emit_local_scalar_offset(qkv["abi"], ("token_index", local_channel)),
        "result_offset": emit_local_scalar_offset(result_abi, ("token_index", local_channel)),
        "weight_offset": emit_local_scalar_offset(
            weight["abi"], (local_channel, *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "source_base_offset": emit_local_scalar_offset(qkv["abi"], ("token_index", "channel_start")),
        "result_base_offset": emit_local_scalar_offset(result_abi, ("token_index", "channel_start")),
        "weight_base_offset": emit_local_scalar_offset(
            weight["abi"], ("channel_start", *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "source_channel_stride": int(qkv["abi"]["scalar_storage_strides"][1]),
        "result_channel_stride": int(result_abi["scalar_storage_strides"][1]),
        "weight_channel_stride": int(weight["abi"]["scalar_storage_strides"][0]),
        "global_channel_origin": emit_logical_coordinate(result_abi, 1, ("0", "0")),
        "weight_kernel_stride": int(weight["abi"]["scalar_storage_strides"][-1]),
        "round_products": bool(attrs.get("round_products", True)),
        "round_before_activation": bool(attrs.get("round_before_activation", True)),
        "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        "tokens": _active_prefix_size(result_abi, 1) if raw.get("corex_dynamic") else local_shape[0],
        "local_capacity": local_shape[-1],
        "active_channels": emit_active_extent(result_abi, 1),
        "global_channel": global_channel,
        "history": kernel - 1,
        "kernel": kernel,
        "tile": int(raw["parameters"]["tile_channels"]),
        # Mutable state is shared across broadcast replicas.  Elect one
        # representative for every distinct result shard so replicas do not
        # apply the recurrence repeatedly to the same state coordinates.
        "writer_active": _distributed_unique_writer_active(result_abi),
    }


def _gdn_recurrent_call(raw) -> dict[str, object]:
    if raw["variant"] in ("sm120_chunked_wy", "sm120_token_scan"):
        return _gdn_prefill_call(raw)
    return _gdn_recurrent_decode_call(raw)


def _gdn_prefill_call(raw):
    inputs = {name: _buffer(raw, "inputs", formal) for name, formal in (
        ("qkv", "qkv"), ("z", "z"), ("beta", "b_weight"), ("decay", "a_weight"),
        ("a_log", "a_log"), ("dt_bias", "dt_bias"), ("norm", "norm_weight"),
    )}
    inputs["state"] = _buffer(raw, "inputs", "state", 1)
    if raw["parameters"].get("transactional_verify"):
        inputs.update((name, _buffer(raw, "inputs", "state", part)) for part, name in
                      enumerate(("verify_trace_k", "verify_trace_delta", "verify_trace_decay"), 3))
    variant = raw["variant"]
    if variant == "sm120_chunked_wy":
        inputs["core"] = _buffer(raw, "workspaces", "core_scratch")
        inputs["wy"] = _buffer(raw, "workspaces", "wy_scratch")
        if raw["parameters"].get("wy_shared_qk"):
            inputs["wy_qk"] = _buffer(raw, "workspaces", "wy_qk")
    q8_index = raw["parameters"].get("verify_q8_output")
    output = _buffer(raw, "outputs", "result_0")
    q8 = {}
    if q8_index is not None:
        from flagmega.codegen.triton.renderers.common import verify_q8_planes

        q8 = verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_index}"), 4096)
    if q8_index != 0:
        inputs["result"] = output
    attrs = raw["semantic_attrs"]
    return {
        "result": "None", "result_strides": (4096, 1), **q8,
        **{name: _pointer(binding) for name, binding in inputs.items()},
        **{f"{name}_strides": binding["abi"]["scalar_storage_strides"] for name, binding in inputs.items()},
        "tokens": emit_active_extent(output["abi"], 0),
        **({"trace_tokens": inputs["verify_trace_decay"]["abi"]["local_capacity_shape"][-2]}
           if "verify_trace_decay" in inputs else {}),
        "value_tile": raw["parameters"]["tile_state"][1],
        "epsilon": repr(float(attrs["epsilon"])),
        "qk_epsilon": repr(float(attrs["qk_norm_epsilon"])),
        "round_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
    }


def _gdn_sequence_call(raw, **views) -> dict[str, object]:
    """A prefill chunk on one owner: every [token, channel] view is dense and row-major."""
    attrs = raw.get("semantic_attrs", {})
    result = views["result"]
    shape = _static_shape(result["abi"], "local_capacity_shape")
    tokens, values = shape[0], shape[-1]

    def rows(name):
        view = views[name]
        logical = _static_shape(view["abi"], "logical_shape")
        if (_static_shape(view["abi"], "local_capacity_shape") != logical or len(logical) != 2
                or logical[0] != tokens or tuple(view["abi"]["scalar_storage_strides"]) != (logical[1], 1)):
            raise CodegenError(f"Sequence GDN requires a dense [tokens, channels] {name} on one owner.")
        return logical[1]

    if (len(shape) != 2 or result["abi"]["scalar_dtype"] != "float32"
            or values != int(attrs["num_value_heads"]) * int(attrs["value_head_dim"])
            or attrs.get("b_weight_encoding") is not None or attrs.get("a_weight_encoding") is not None
            or not attrs.get("preprojected_gates") or attrs.get("deferred_updates")):
        raise CodegenError("Sequence GDN requires FP32 results of every value head, projected gates "
                           "and no deferred updates.")
    warps = int(raw["parameters"]["num_warps"])
    if warps != 4 or int(attrs["value_head_dim"]) != 128 or int(attrs["key_head_dim"]) != 128:
        raise CodegenError("Sequence GDN keeps one of 128 value rows of 128 keys per lane.")
    return {
        **{name: _pointer(view) for name, view in views.items()},
        "b_stride": rows("b_weight"), "a_stride": rows("a_weight"),
        "tokens": tokens, "sequence_warps": warps,
        "qkv_stride": rows("qkv"), "z_stride": rows("z"), "result_stride": rows("result"),
        "projection_stride": rows("projection_input"),
        "projection_dim": _static_shape(views["projection_input"]["abi"], "logical_shape")[-1],
        "value_heads": int(attrs["num_value_heads"]), "key_heads": int(attrs["num_key_heads"]),
        "key_dim": int(attrs["key_head_dim"]), "value_dim": int(attrs["value_head_dim"]),
        "repeats": int(attrs["num_value_heads"]) // int(attrs["num_key_heads"]),
        "epsilon": repr(float(attrs["epsilon"])),
        "query_scale": repr(1.0 / (int(attrs["key_head_dim"])**0.5)),
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "output_gate": attrs.get("output_gate", "silu"),
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
        "cpp_task_mapping": "independent-cta",
    }


def _gdn_sm120_split_call(raw, state, result) -> dict[str, object]:
    scratch = _buffer(raw, "workspaces", "core_scratch")
    from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120 import gdn as contract
    from flagmega.ir import DType
    views = {name: (_buffer(raw, "inputs", name), spec)
             for name, spec in contract.RECURRENT_INPUTS.items()}
    views.update(state=(state, contract.STATE), result=(result, contract.Z),
                 core_scratch=(scratch, (DType.FLOAT32, (48, 128))))
    for name, size in (("normalized_qkv", 10240), ("beta", 48), ("gate", 48)):
        views[name] = (_buffer(raw, "workspaces", name), (DType.FLOAT32, (size,)))
    attrs = raw["semantic_attrs"]
    key_tile, value_tile = raw["parameters"]["tile_state"]
    if (key_tile != 128 or value_tile not in (8, 16)
            or not contract.matches_recurrent_attrs(attrs)):
        raise CodegenError("Invalid SM120 split-V GDN arithmetic or tile contract.")
    return {
        **_gdn_sm120_views(raw, views),
        "value_tile": value_tile,
        "epsilon": repr(float(attrs["epsilon"])),
        "qk_norm_add": attrs.get("qk_norm_mode", "clamp") == "add",
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "round_normalized_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "sigmoid_only": attrs.get("output_gate", "silu") == "sigmoid",
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
    }


def _gdn_recurrent_decode_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.candidates.recurrent import gdn_head_cta

    state = _buffer(raw, "inputs", "state", 1)
    qkv = _buffer(raw, "inputs", "qkv")
    z = _buffer(raw, "inputs", "z")
    projection_input = _buffer(raw, "inputs", "projection_input")
    b_weight = _buffer(raw, "inputs", "b_weight")
    a_weight = _buffer(raw, "inputs", "a_weight")
    a_log = _buffer(raw, "inputs", "a_log")
    dt_bias = _buffer(raw, "inputs", "dt_bias")
    norm_weight = _buffer(raw, "inputs", "norm_weight")
    result = _buffer(raw, "outputs", "result_0")
    if raw["variant"] == "sm120_v4_split":
        return _gdn_sm120_split_call(raw, state, result)
    if raw["variant"] == "sequence":
        return _gdn_sequence_call(raw, state=state, qkv=qkv, z=z, projection_input=projection_input,
                                  b_weight=b_weight, a_weight=a_weight, a_log=a_log, dt_bias=dt_bias,
                                  norm_weight=norm_weight, result=result)
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    local_value = "local_values"
    # A bucketed call owns one owner-local row per token and must replay
    # decode-1's recurrence sequentially: token r's state update is token r+1's
    # input. Rows are therefore a kernel loop, never a wider reduction, and the
    # per-row qkv/z/result/projection addresses follow the row loop coordinate.
    local_m = prod(local_shape[:-1], start=1)
    if local_m != 1 and raw.get("variant") not in ("persistent", "contiguous"):
        raise CodegenError(
            f"TIR GDN recurrent {raw.get('variant')!r} variant requires exactly "
            f"one owner-local row; got {local_m}."
        )
    # Only the persistent single-sequence scan has dynamic token addressing
    # and a synchronization point between consecutive scratch reuses.
    scan = (raw.get("corex_dynamic") and raw["variant"] == "persistent"
            and len(local_shape) == 2 and local_m > 1
            and _static_shape(result_abi, "logical_shape")[0] == local_m
            and local_m <= 2048)
    # The structured CoreX launch binds decode's one row as a runtime scalar.
    decode_scan = local_m == 1 and _has_corex_gdn_tiles(raw, "gdn_recurrent")
    active_rows = _active_prefix_size(result_abi, 1) if scan else "dim_tokens" if decode_scan else local_m
    row_coordinate = "recurrent_token" if local_m != 1 or decode_scan else None
    rows = (
        tuple("0" for _ in local_shape[:-1]) if row_coordinate is None
        else _unflattened_coordinates(local_shape[:-1], row_coordinate)
    )
    qkv_base = _pointer(qkv)
    projection_base = _pointer(projection_input)
    if row_coordinate is not None:
        qkv_base = f"({qkv_base} + ({emit_local_scalar_offset(qkv['abi'], (*rows, '0'))}))"
        projection_base = (
            f"({projection_base} + "
            f"({emit_local_scalar_offset(projection_input['abi'], (*rows, '0'))}))"
        )
    global_value = emit_logical_coordinate(result_abi, 1, ("0", local_value))
    attrs = raw.get("semantic_attrs", {})
    b_encoding = attrs.get("b_weight_encoding")
    a_encoding = attrs.get("a_weight_encoding")
    preprojected_gates = attrs.get("preprojected_gates", False)
    for encoding in (b_encoding, a_encoding):
        if encoding is not None and encoding not in (
                BLOCK_BYTES if raw.get("platform") in {"cpu", "hexagon"} else {"IQ4_XS", "Q4_0", "Q4_K", "Q8_0"}):
            raise CodegenError(f"Unsupported native GGUF recurrent encoding {encoding!r}.")
    distributed_data = result_abi.get("distributed_type")
    uniform_projection_rows = distributed_data is not None and tiles_stay_within_groups(
        type_from_data(distributed_data),
        1,
        int(raw["parameters"]["tile_state"][1]),
        int(attrs["value_head_dim"]),
    )
    if raw.get("platform") == "ascend" and local_shape[-1] == attrs["num_value_heads"] * attrs["value_head_dim"]:
        uniform_projection_rows = (
            int(attrs["value_head_dim"]) % int(raw["parameters"]["tile_state"][1]) == 0
            and (uniform_projection_rows or (
                result_abi.get("owner_count", 1) == 1
                and local_shape == _static_shape(result_abi, "logical_shape")
            ))
        )
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_DIRECT32,
        SM90_PHASED_IMPLEMENTATIONS,
        SM90_PHASED_SCRATCH,
        SM90_WHOLE_HEAD_IMPLEMENTATIONS,
    )

    variant = raw.get("variant")
    implementation = next((impl for impl in SM90_WHOLE_HEAD_IMPLEMENTATIONS if impl.variant == variant), None)
    if implementation is not None:
        views = {
            "recurrent": state, "qkv": qkv, "z": z, "projection_input": projection_input,
            "b_weight": b_weight, "a_weight": a_weight, "a_log": a_log, "dt_bias": dt_bias,
            "norm_weight": norm_weight, "result": result,
        }
        if implementation in SM90_PHASED_IMPLEMENTATIONS:
            views.update({name: _buffer(raw, "workspaces", name) for name in SM90_PHASED_SCRATCH})
        elif implementation is not SM90_DIRECT32:
            views.update({name: _buffer(raw, "workspaces", name)
                          for name in ("core_scratch", "partial_ss", "head_arrival_counter")})
        return _bind_gdn_whole_head_sm90(raw, views, implementation)
    contiguous = variant == "contiguous"
    scratch = None if contiguous else _buffer(raw, "workspaces", "core_scratch")
    result_context = {
        "state": _gdn_state_pointer(raw, state),
        **_gdn_updates(raw),
        "qkv": qkv_base,
        "qkv_raw": _pointer(qkv),
        "z": _pointer(z),
        "projection_input": projection_base,
        "projection_raw": _pointer(projection_input),
        "b_weight": _pointer(b_weight),
        "a_weight": _pointer(a_weight),
        **({
            "b_gate_offset": emit_local_scalar_offset(b_weight["abi"], (*rows, "value_heads")),
            "a_gate_offset": emit_local_scalar_offset(a_weight["abi"], (*rows, "value_heads")),
        } if preprojected_gates else {}),
        "a_log": _pointer(a_log),
        "dt_bias": _pointer(dt_bias),
        "norm_weight": _pointer(norm_weight),
        "result": _pointer(result),
        "core_scratch": "None" if contiguous else _pointer(scratch),
        "local_m": local_m,
        **({"active_rows": active_rows} if scan or decode_scan else {}),
        "z_offset": emit_local_scalar_offset(z["abi"], (*rows, local_value)),
        "result_offset": emit_local_scalar_offset(result_abi, (*rows, local_value)),
        # cpu_worker token rows: the template walks a prefill chunk token after token (gdn_token) from the
        # unoffset buffers, so the state carries from one token to the next.
        "rows": local_shape[0],
        "qkv_buffer": _pointer(qkv),
        "projection_buffer": _pointer(projection_input),
        "qkv_row": emit_local_scalar_offset(qkv["abi"], ("gdn_token", "0")),
        "projection_row": emit_local_scalar_offset(projection_input["abi"], ("gdn_token", "0")),
        "token_z_offset": emit_local_scalar_offset(z["abi"], ("gdn_token", local_value)),
        "token_result_offset": emit_local_scalar_offset(result_abi, ("gdn_token", local_value)),
        "local_capacity": local_shape[-1],
        "active_values": emit_active_extent(result_abi, 1),
        "global_value": global_value,
        "global_projection_value": emit_logical_coordinate(result_abi, 1, ("0", "recurrent_start")),
        "value_heads": int(attrs["num_value_heads"]),
        "key_heads": int(attrs["num_key_heads"]),
        "key_dim": int(attrs["key_head_dim"]),
        "value_dim": int(attrs["value_head_dim"]),
        "projection_dim": _static_shape(projection_input["abi"], "logical_shape")[-1],
        "repeats": int(attrs["num_value_heads"]) // int(attrs["num_key_heads"]),
        "epsilon": repr(float(attrs["epsilon"])),
        "value_tile": int(raw["parameters"]["tile_state"][1]),
        "head_block": int(raw["parameters"]["tile_state"][0]),
        "projection_tile": int(raw["parameters"]["projection_tile"]),
        "uniform_projection_rows": uniform_projection_rows,
        "complete_local_head": local_shape[-1] == int(attrs["value_head_dim"]) and distributed_data is not None
        and tiles_stay_within_groups(type_from_data(distributed_data), 1,
                                    int(attrs["value_head_dim"]), int(attrs["value_head_dim"])),
        "query_scale": repr(1.0 / (int(attrs["key_head_dim"])**0.5)),
        "qk_norm_add": attrs.get("qk_norm_mode", "clamp") == "add",
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "round_normalized_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "gate_math_mode": attrs.get("gate_math_mode", "accurate"),
        "accurate_norm_silu": attrs.get("norm_math_mode", "fast") == "accurate",
        "output_gate": attrs.get("output_gate", "silu"),
        "writer_active": _distributed_unique_writer_active(result_abi),
        "b_weight_encoding": b_encoding,
        "a_weight_encoding": a_encoding,
        "packed_projection_q8_1": bool(attrs.get("packed_projection_q8_1", False)),
        "projection_activation_quantization": attrs.get("projection_activation_quantization"),
        **{f"{name}_weight_row_bytes": (
            _static_shape(projection_input["abi"], "logical_shape")[-1] // block_elements(encoding)
            * BLOCK_BYTES[encoding]) for name, encoding in (("b", b_encoding), ("a", a_encoding))
           if encoding is not None},
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
        "tokens": local_m,
    }
    result_context.update(_corex_recurrent_tiles(raw, result, scratch, result_context))
    if local_m > 1 and raw.get("platform") == "hexagon":
        # A prefill chunk: the recurrence runs token by token (gdn_token), each
        # token's rows located through the same local ABIs.
        token = ("gdn_token", "0")
        result_context.update({
            "qkv_token_offset": emit_local_scalar_offset(qkv["abi"], token),
            "projection_token_offset": emit_local_scalar_offset(projection_input["abi"], token),
            "result_token_offset": emit_local_scalar_offset(result_abi, token),
        })
    if contiguous:
        _bind_contiguous_gdn_state(raw, result_abi, local_shape, result_context, b_encoding, a_encoding, local_m)
    if raw.get("implementation") == gdn_head_cta.SM120_IMPLEMENTATION.id:
        inputs = dict(zip(gdn_head_cta.INPUT_VIEWS,
                          (qkv, z, projection_input, b_weight, a_weight, a_log, dt_bias, norm_weight), strict=True))
        result_context.update(_bind_gdn_head_cta(raw, result_context, {
            "recurrent": state, **inputs, "result": result, "core_scratch": scratch,
        }))
    if raw.get("implementation") == "tir.gdn_recurrent.persistent_scalar_head_gates_v1":
        from flagmega.codegen.gdn_head_gates import prepare_fields
        result_context.update(prepare_fields(raw, result_context))
        result_context["head_gate_first_value"] = emit_logical_coordinate(result_abi, 1, ("0", "0"))
    if raw.get("variant") == "state_smem_pipeline":
        from flagmega.ir.tir import tir_from_data
        partition = raw["transfer_pipeline"]["channels"][0].get("inplace_partition")
        partition = None if partition is None else tir_from_data(partition)
        if (partition is None or partition.source_field_path != ("recurrent", ) or partition.source_row_rank != 3
                or partition.output_index != 0 or partition.output_axis != 1
                or partition.tile_rows != result_context["value_tile"]):
            raise CodegenError("GDN state pipeline requires the verified recurrent row partition.")
        result_context.update({
            name: raw["parameters"][name]
            for name in ("num_stages", "producer_warps", "producer_registers", "consumer_warps")
        })
    return result_context


def _corex_recurrent_tiles(raw, result, scratch, context):
    if not _has_corex_gdn_tiles(raw, "gdn_recurrent"):
        return {}
    if (not context["uniform_projection_rows"] or (context["head_block"], context["value_tile"]) != (128, 4)
            or context["projection_tile"] != 128 or (context["local_m"] != 1 and "active_rows" not in context)):
        raise CodegenError("CoreX GDN recurrence requires one complete head of unchanged four-value tiles.")
    tokens = _tensor_type(result["abi"]).tensor.shape[0]
    inputs = {
        "qkv": (DType.BFLOAT16, (tokens, 8192)),
        "z": (DType.BFLOAT16, (tokens, 4096)),
        "projection_input": (DType.BFLOAT16, (tokens, 2048)),
        "b_weight": (DType.BFLOAT16, (32, 2048)),
        "a_weight": (DType.BFLOAT16, (32, 2048)),
        "a_log": (DType.FLOAT32, (32,)),
        "dt_bias": (DType.FLOAT32, (32,)),
        "norm_weight": (DType.FLOAT32, (128,)),
    }
    views = {name: (_buffer(raw, "inputs", name), spec) for name, spec in inputs.items()}
    views.update(result=(result, (DType.BFLOAT16, (tokens, 4096))),
                 core_scratch=(scratch, (DType.FLOAT32, (32, 128))))
    return _corex_gdn_tiles(raw, "gdn_recurrent", result, views, {"recurrent", "result", "core_scratch"})


def _bind_contiguous_gdn_state(raw, result_abi, local_shape, result_context, b_encoding, a_encoding, local_m):
    if (raw.get("platform") != "ascend" or result_abi.get("owner_count", 1) != 1
            or local_shape != _static_shape(result_abi, "logical_shape")):
        raise CodegenError("Contiguous GDN requires one owner with complete value heads.")
    key_dim, value_dim = result_context["key_dim"], result_context["value_dim"]
    value_block = _next_power_of_two(value_dim)
    blocks = max(1, result_context["projection_dim"] // 32)
    result_context.update(
        head_block=_next_power_of_two(key_dim),
        head_value_block=value_block,
        value_tile=min(result_context["value_tile"], value_block),
        projection_blocks=max(2, min(64, _next_power_of_two(blocks))),
        num_stages=int(raw["parameters"]["num_stages"]),
        paired_projection=b_encoding == a_encoding and b_encoding in (None, "Q4_0", "Q8_0"),
    )
    params = raw["parameters"]
    if params.get("gdn_q4_gates"):
        if local_m != 1 or b_encoding != "Q4_0" or a_encoding != "Q4_0" or blocks < 16:
            raise CodegenError("Ascend packed GDN gates require one token and complete Q4_0 tiles.")
        result_context["gdn_q4_gates"] = True
    if params.get("gdn_split_v"):
        from flagmega.codegen.triton.implementation import (
            ASCEND_GDN_CORE_ROWS_PER_LINE,
            ascend_gdn_v_split_geometry,
        )

        cores = params["gdn_vector_cores"]
        geometry = ascend_gdn_v_split_geometry(result_context["value_heads"], value_dim, cores)
        if (not result_context.get("gdn_q4_gates") or geometry is None
                or (params["gdn_v_splits"], params["gdn_split_tile"]) != (geometry[0], geometry[-1])):
            raise CodegenError("Invalid Ascend split-V GDN geometry or projection encoding.")
        splits, base_rows, extra_lines, tile = geometry
        prepare = params["gdn_prepare_heads"]
        result_context.update(
            gdn_split_v=True, gdn_prepare_heads=prepare, gdn_v_splits=splits,
            gdn_split_tile=tile, gdn_vector_cores=cores,
            split_line_rows=base_rows, split_extra_lines=extra_lines,
            split_rows_per_line=ASCEND_GDN_CORE_ROWS_PER_LINE,
            split_core=_pointer(_buffer(raw, "workspaces", "split_core")),
        )
        if prepare:
            result_context.update({
                name: _pointer(_buffer(raw, "workspaces", name))
                for name in ("head_gates", "head_qk")
            })


def _gdn_view_alignment(name, itemsize, direct_v3, phased, core_v5, phased_scratch):
    alignment = itemsize
    if (direct_v3 or phased) and name in {"core_scratch", "norm_weight", "z", "result"}:
        alignment = 16
    if core_v5 and name == "recurrent":
        alignment = 16
    if phased and name in phased_scratch:
        alignment = 128
    if phased and name in {"b_weight", "a_weight"}:
        alignment = 4
    return alignment


def _bind_gdn_whole_head_sm90(raw, views, implementation):
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_DIRECT_V3,
        SM90_PHASED_IMPLEMENTATIONS,
        SM90_PHASED_V5,
        matches_sm90_direct_arithmetic,
        sm90_direct_views_for,
        sm90_head_geometry,
        sm90_phased_scratch_for,
        sm90_value_tile,
    )
    from flagmega.ir import VectorType
    from flagmega.ir.types.dim_expr import Dimension, try_div_exactly

    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    preprojected = attrs.get("preprojected_gates", False)
    geometry = sm90_head_geometry(attrs)
    key_heads, value_heads, key_dim, value_dim = geometry.values()
    _, k = _static_shape(views["projection_input"]["abi"], "logical_shape")
    tile = sm90_value_tile(implementation, value_dim)
    if (key_heads < 1 or value_heads < 1 or value_heads % key_heads or value_dim % tile
            or k < 256 or k % 256 or implementation is SM90_PHASED_V5 and k % 512
            or any(dim < 32 or dim & (dim - 1) for dim in (key_dim, value_dim))):
        raise CodegenError("Invalid SM90 whole-head dimensions.")
    slices = value_dim // tile
    tasks = value_heads * slices
    prep_grid = (1 if preprojected else 2) * value_heads + 2 * key_heads
    partials = slices * params["num_warps"] if implementation is SM90_DIRECT_V3 else slices
    direct_views = sm90_direct_views_for(**geometry, k=k, partials=partials, preprojected=preprojected)
    phased_scratch = sm90_phased_scratch_for(**geometry)
    if (raw["semantic_op"] != "nn.gdn_recurrent_core"
            or raw["implementation"] != implementation.id
            or tuple(params["tile_state"]) != (key_dim, tile)
            or params["num_warps"] != implementation.parameters["num_warps"]
            or not matches_sm90_direct_arithmetic(raw["semantic_attrs"])):
        raise CodegenError("Invalid SM90 direct whole-head recurrence contract.")

    phased = implementation in SM90_PHASED_IMPLEMENTATIONS
    core_v5 = implementation is SM90_PHASED_V5
    q8 = params.get("q8_1_epilogue", False)
    result_spec = {}
    if q8:
        if not core_v5 or value_dim != 128:
            raise CodegenError("GDN Q8_1 output requires the 128-channel phased norm.")
        result_spec["result"] = (DType.UINT8, (1, value_heads * value_dim // 32 * 36))
    if phased and (params["prep_grid"] != prep_grid or any(
            params[key] != expected for key, expected in implementation.parameters.items()
    )):
        raise CodegenError("Invalid SM90 phased recurrence launch parameters.")
    ranges = {}
    for name, binding in views.items():
        dtype, shape = (phased_scratch | direct_views | result_spec)[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        alignment = _gdn_view_alignment(
            name, scalar.itemsize, implementation is SM90_DIRECT_V3, phased, core_v5, phased_scratch,
        )
        if (_static_shape(abi, "local_capacity_shape") != shape or _static_shape(abi, "logical_shape") != shape
                or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != identity
                or abi["coordinate_space"] != "canonical_global"
                or abi["scalar_dtype"] != scalar.value or tuple(abi["scalar_lane_shape"]) != lanes
                or abi["memory_sharing_scope"] != "chip" or abi["owner_count"] != 1
                or abi.get("placement_owner_count", 1) != 1 or abi["component_stride_scalar_elements"]
                or abi.get("pool_scope_stride_bytes", 0) or offset < 0 or offset % alignment):
            raise CodegenError(f"SM90 direct GDN requires a complete contiguous CHIP view for {name!r}.")
        nbytes = prod(shape) * dtype.itemsize
        start, end = offset, offset + nbytes
        if "view_byte_offset" in abi:
            # Decode passes the layer index into the reused function. Prove
            # that the external ref still selects an aligned full-state slab.
            view = Dimension.from_data(abi["view_byte_offset"])
            if (name != "recurrent" or abi["memory_space"] != "external"
                    or view.minimum is None or view.minimum < 0 or view.maximum is None
                    or try_div_exactly(view, nbytes) is None):
                raise CodegenError(f"SM90 direct GDN has an unsupported indexed view for {name!r}.")
            start += view.minimum
            end += view.maximum
        ranges[name] = (binding["runtime_argument"], start, end)

    for src, dst in zip(_buffers(raw, "inputs", "state"), _buffers(raw, "outputs", "result_1"), strict=True):
        if _pointer(src) != _pointer(dst) or src["abi"]["physical_buffer"] != dst["abi"]["physical_buffer"]:
            raise CodegenError("SM90 direct GDN requires the existing convolution and recurrent state aliases.")
    scratch_names = phased_scratch if phased else ("core_scratch", "partial_ss", "head_arrival_counter")
    for name in ("recurrent", "result", *scratch_names):
        if name not in ranges:
            continue
        base, start, end = ranges[name]
        if any(other != name and base == other_base and start < other_end and other_start < end
               for other, (other_base, other_start, other_end) in ranges.items()):
            raise CodegenError(f"SM90 direct GDN writable view {name!r} overlaps another live view.")

    return {
        **{name: _pointer(binding) for name, binding in views.items()},
        "whole_head_cta": True,
        "q8_1_epilogue": q8,
        "preprojected_gates": preprojected,
        "grouped_value_heads": attrs.get("value_head_order", "grouped") == "grouped",
        "direct_grid": tasks,
        **geometry, "projection_k": k,
        "direct_warps": params["num_warps"],
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "epsilon": repr(float(attrs["epsilon"])),
        **({"phased_whole_head": True,
            "state_eviction_policy": repr(params.get("state_eviction_policy", "")),
            "phase_launches": (
                ("prep", prep_grid, params["prep_warps"]),
                ("core", tasks, params["num_warps"]),
                ("norm", value_heads, 1),
            )} if phased else {}),
        **({"whole_head_core_operands": {
            name: _pointer(views[name])
            for name in ("recurrent", "qkv", "qk_norm_scratch", "gate_scratch", "core_scratch")
        },
            "state_load_modifier": repr(params["state_load_modifier"]),
            "state_store_modifier": repr(params["state_store_modifier"]),
        } if core_v5 else {}),
        "task_partition": {
            "tasks_per_owner": tasks,
            "owner_extent": value_heads * value_dim, "task_extent": params["tile_state"][1],
            "disjoint_writes": True,
        },
    }


def _bind_gdn_head_cta(raw, context, views):
    from flagmega.codegen.triton.candidates.recurrent import gdn_head_cta as contract
    from flagmega.ir import VectorType

    implementation = contract.SM120_IMPLEMENTATION
    if (raw["semantic_op"] != "nn.gdn_recurrent_core" or raw["variant"] != implementation.variant
            or tuple(raw["parameters"]["tile_state"]) != implementation.parameters["tile_state"]
            or any(raw["parameters"].get(key) != implementation.parameters[key]
                   for key in ("projection_tile", "num_warps"))
            or raw["facts"].get("internal_grid_barriers") != 0 or raw["facts"].get("requires")
            or not contract.matches_arithmetic(raw["semantic_attrs"]) or not context["uniform_projection_rows"]):
        raise CodegenError("Invalid SM120 whole-head recurrence call or projection row map.")

    attrs = raw["semantic_attrs"]
    expected_views = contract.views_for(attrs, context["projection_dim"])
    ranges = {}
    for name, binding in views.items():
        dtype, shape = expected_views[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        if (
            _static_shape(abi, "local_capacity_shape") != shape
            or _static_shape(abi, "logical_shape") != shape
            or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
            or tuple(abi["scalar_storage_strides"]) != strides
            or tuple(abi["storage_coordinate_expressions"]) != identity
            or tuple(abi["logical_coordinate_expressions"]) != identity
            or abi["scalar_dtype"] != scalar.value
            or abi["scalar_itemsize"] != scalar.itemsize
            or tuple(abi["scalar_lane_shape"]) != lanes
            or abi["scalar_lane_count"] != prod(lanes)
            or abi["memory_sharing_scope"] != "chip"
            or abi["owner_count"] != 1
            or abi.get("placement_owner_count", 1) != 1
            or abi["component_stride_scalar_elements"]
            or abi.get("pool_scope_stride_bytes", 0)
            or "view_byte_offset" in abi
            or binding.get("address_arguments")
            or offset < 0
            or offset % scalar.itemsize
        ):
            raise CodegenError(f"Whole-head GDN requires a complete contiguous CHIP view for {name!r}.")
        ranges[name] = (binding["runtime_argument"], offset, offset + prod(shape) * dtype.itemsize)

    if any(
        _pointer(source) != _pointer(destination)
        or source["abi"]["physical_buffer"] != destination["abi"]["physical_buffer"]
        for source, destination in zip(
            _buffers(raw, "inputs", "state"), _buffers(raw, "outputs", "result_1"), strict=True
        )
    ):
        raise CodegenError("Whole-head GDN requires the existing convolution and recurrent state aliases.")
    for name in ("recurrent", "core_scratch", "result"):
        base, start, end = ranges[name]
        if any(other != name and base == other_base and start < other_end and other_start < end
               for other, (other_base, other_start, other_end) in ranges.items()):
            raise CodegenError(f"Whole-head GDN writable view {name!r} overlaps another live view.")

    return {
        "whole_head_cta": True,
        "local_capacity": attrs["value_head_dim"],
        "global_projection_value": "recurrent_head_start + recurrent_start",
        "task_partition": {
            "tasks_per_owner": attrs["num_value_heads"],
            "owner_extent": attrs["num_value_heads"] * attrs["value_head_dim"],
            "task_extent": attrs["value_head_dim"],
            "disjoint_writes": True,
        },
    }


def _gdn_fused_q8_call(raw):
    from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import (
        conv_heads_per_cta,
        convolution_tasks,
        native_geometry_supported,
        workspaces_for,
    )
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.gdn_fused_q8 import BF16_F32, geometry_from_shapes
    from flagmega.errors import IRSchemaError

    def shape(binding):
        return _static_shape(binding["abi"], "logical_shape")

    weight = _buffer(raw, "inputs", "conv_weight")
    conv_state, rec_state = _buffers(raw, "inputs", "state")
    try:
        geometry = geometry_from_shapes(
            *(shape(_buffer(raw, "inputs", name)) for name in ("qkv", "z", "projection_input")),
            shape(conv_state), shape(rec_state),
            conv_state["abi"]["scalar_lane_count"], rec_state["abi"]["scalar_lane_count"],
        )
    except IRSchemaError as error:
        raise CodegenError("Invalid SM120 fused GDN geometry.") from error
    key_tile, value_tile = raw["parameters"]["tile_state"]
    if (not native_geometry_supported(geometry) or shape(weight) not in geometry.conv_weight_shapes
            or key_tile != geometry.key_dim or value_tile not in (8, 16) or geometry.value_dim % value_tile):
        raise CodegenError("Invalid SM120 fused GDN convolution or state tile.")
    rows = geometry.rows
    conv_heads = conv_heads_per_cta(geometry)
    prep_grid = geometry.num_value_heads + convolution_tasks(geometry)
    if raw["parameters"].get("prep_grid", prep_grid) != prep_grid:
        raise CodegenError("Invalid SM120 fused GDN prep grid.")
    workspaces = workspaces_for(rows, geometry.conv_channels, geometry.num_value_heads, geometry.value_dim)
    state_specs = geometry.state_views
    views = {name: (_buffer(raw, "inputs", name), spec) for name, spec in geometry.tensor_views.items()}
    views.update({name: (_buffer(raw, "workspaces", name), spec) for name, spec in workspaces.items()})
    views.update(conv_weight=(weight, (BF16_F32, shape(weight))),
                 conv_state=(conv_state, state_specs["convolution"]),
                 rec_state=(rec_state, state_specs["recurrent"]),
                 result=(_buffer(raw, "outputs", "result_0"), geometry.q8_view))
    state_out = any(parameter["formal"] == "state_out" for parameter in raw["inputs"])
    state_views = {"conv_state", "rec_state"}
    writable = {"result", *workspaces}
    if state_out:
        views.update(conv_state_out=(_buffer(raw, "inputs", "state_out", 0), state_specs["convolution"]),
                     rec_state_out=(_buffer(raw, "inputs", "state_out", 1), state_specs["recurrent"]))
        writable.update(("conv_state_out", "rec_state_out"))
        state_views.update(("conv_state_out", "rec_state_out"))
    else:
        writable.update(state_views)
    pointers = {"conv_state_out": "None", "rec_state_out": "None"}
    pointers.update(_checked_native_views(raw, views, writable=writable,
                                          label="SM120 GDN Fused Q8", alignment=16, layer_slices=state_views,
                                          state_alias_input="state_out" if state_out else "state"))
    attrs = raw["semantic_attrs"]
    return {
        **pointers, "value_tile": value_tile, "rows": rows,
        "prep_conv_heads_per_cta": conv_heads, "prep_grid": prep_grid,
        "conv_channels": geometry.conv_channels, "hidden_k": geometry.hidden_k,
        "num_key_heads": geometry.num_key_heads, "num_value_heads": geometry.num_value_heads,
        "key_dim": geometry.key_dim, "value_dim": geometry.value_dim,
        "conv_kernel_size": geometry.conv_kernel_size,
        "unroll_m": raw["parameters"].get("unroll_m", False),
        "head_contiguous": raw["parameters"].get("head_contiguous", False),
        "round_products": attrs["round_products"],
        "round_before_activation": attrs["round_before_activation"],
        "current_first": attrs["accumulation_order"] == "current_first",
        "qk_norm_add": attrs["qk_norm_mode"] == "add",
        "qk_norm_epsilon": repr(attrs["qk_norm_epsilon"]),
        "epsilon": repr(attrs["epsilon"]),
        "round_beta": attrs["round_beta"],
        "round_core": attrs["round_core"],
        "sigmoid_only": attrs["output_gate"] == "sigmoid",
        "tiled_value_heads": attrs["value_head_order"] == "tiled",
    }
