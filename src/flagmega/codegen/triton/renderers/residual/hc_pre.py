# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense one-owner ABI bindings for grouped stream mixing."""

from collections.abc import Mapping
from math import prod

from flagmega.abi.programs.prefill_projection import hc8_collapse_prefill_tile
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _logical_dimensions,
    _parameter,
    _pointer,
    _static_shape,
    dense_row_abi,
    dense_token_abi,
    verify_q8_planes,
)
from flagmega.errors import CodegenError
from flagmega.ir import ceil_div, tensor_type
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import dim_min, is_bounded_rows


def _is_dynamic_task(raw):
    mapping = raw.get("parameters", {}).get("task_mapping")
    return isinstance(mapping, Mapping) and "work_size" in mapping


def _task_loop(raw):
    return {"cpp_task_mapping": "independent-cta"} if _is_dynamic_task(raw) else {}


def _is_chip_shared(*bindings):
    return all(
        b["abi"].get("memory_sharing_scope") != "block"
        and str(b["abi"].get("storage_kind")) in {"canonical_global", "compact_per_chip"}
        for b in bindings
    )


def _norm_weight_stride(weight, tokens, packed):
    weight_abi = weight["abi"]
    weight_shape = _static_shape(weight_abi, "logical_shape")
    weight_elements = prod(weight_shape)
    strides = tuple(prod(weight_shape[i + 1:]) for i in range(len(weight_shape)))
    valid_weight_sizes = {packed}
    if isinstance(tokens, int):
        valid_weight_sizes.add(tokens * packed)
    if (weight_elements not in valid_weight_sizes
            or _static_shape(weight_abi, "local_capacity_shape") != weight_shape
            or tuple(weight_abi["scalar_storage_strides"]) != strides
            or weight_abi["scalar_dtype"] not in ("float32", "bfloat16")):
        raise CodegenError("HcPreNorm requires dense packed normalization weights.")
    return 0 if weight_elements == packed else packed


def hc_pre_norm_call(raw):
    if raw["variant"] == "norm_down_gate":
        return _hc_pre_norm_call(raw)
    if raw["variant"] == "inject_norm_rows":
        return _hc_inject_norm_rows_call(raw)
    attrs = raw["semantic_attrs"]
    streams = _buffer(raw, "inputs", "streams")
    weight = _buffer(raw, "inputs", "norm_weight")
    stream_dtype = streams["abi"]["scalar_dtype"]
    if stream_dtype not in ("float32", "bfloat16"):
        raise CodegenError("HcPreNorm requires FP32 or BF16 streams.")
    tokens, *features = dense_token_abi(streams["abi"], stream_dtype)
    packed = prod(features)
    width = packed // attrs["hc_count"]
    packed_index = raw["parameters"].get("hc8_packed_output")
    residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    name = f"result_{int(residual)}" if residual or packed_index is not None else "result"
    result = _buffer(raw, "outputs", name)
    inv_rms = attrs.get("emit_inv_rms", False)
    result_dtype = "float32" if inv_rms else attrs["output_dtype"]
    result_width = attrs["hc_count"] if inv_rms else packed
    if dense_token_abi(result["abi"], result_dtype) != (tokens, result_width):
        raise CodegenError("HcPreNorm result differs from its normalization output geometry.")
    optional = {}
    if residual:
        delta = _buffer(raw, "inputs", "residual")
        updated = _buffer(raw, "outputs", "result_0")
        injection = next((item["buffers"] for item in raw["inputs"] if item["formal"] == "injection"), ())
        if injection:
            inj = _buffer(raw, "inputs", "injection")
            # Materialization flattens variadic operands into numbered formals.
            injection_formals = {item["formal"] for item in raw["inputs"]}
            has_routed = bool(injection_formals & {"injection_1", "injection_2"})
            delta_dtype = delta["abi"]["scalar_dtype"] if has_routed else "float32"
            if (dense_token_abi(updated["abi"], stream_dtype) != (tokens, *features)
                    or dense_token_abi(delta["abi"], delta_dtype) != (tokens, width)
                    or dense_token_abi(inj["abi"], "float32") != (tokens, attrs["hc_count"])):
                raise CodegenError("HcPreNorm hyper-injection requires dense FP32 value and injection rows.")
            optional = {"residual": _pointer(delta), "updated": _pointer(updated), "injection": _pointer(inj)}
            if has_routed:
                logit = _buffer(raw, "inputs", "injection_1")
                routed = _buffer(raw, "inputs", "injection_2")
                if dense_token_abi(logit["abi"], "float32") != (tokens, 1):
                    raise CodegenError("HcPreNorm requires dense shared logits.")
                optional.update(shared_logit=_pointer(logit), routed=_pointer(routed))
                optional.update(_norm_routed_arguments(raw, routed, tokens, width, injection_formals))
        else:
            if any(dense_token_abi(binding["abi"], stream_dtype) != (tokens, *features)
                   for binding in (delta, updated)):
                raise CodegenError("HcPreNorm requires full residual and updated stream rows.")
            optional = {"residual": _pointer(delta), "updated": _pointer(updated)}
    chip_shared = _is_chip_shared(result, updated) if residual else _is_chip_shared(result)
    if packed_index is not None:
        quant = _buffer(raw, "outputs", f"result_{packed_index}")
        if (attrs["hc_count"] != 4 or width != 2048 or not _is_dynamic_task(raw)
                or dense_token_abi(quant["abi"], "uint8") != (tokens, packed + 16)):
            raise CodegenError("Packed HC normalization requires four dense streams of width 2048.")
        optional["packed_output"] = _pointer(quant)
    route_pair = raw["parameters"].get("hc_pre_route_pair", False)
    if route_pair and (stream_dtype != "bfloat16" or attrs["hc_count"] != 4 or width != 2048
                       or optional.get("routes") != 8 or not optional["routed_zero_start"]
                       or not _is_dynamic_task(raw)):
        raise CodegenError("Paired HC normalization requires dynamic BF16 streams and eight BF16 route parts.")
    return {
        **attrs, **optional, "streams": _pointer(streams), "weight": _pointer(weight), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width, "stream_bf16": stream_dtype == "bfloat16",
        "block_width": 1 << (width - 1).bit_length(), "dynamic_grid": _is_dynamic_task(raw),
        "chip_shared": chip_shared,
        "route_pair": route_pair,
        "weight_stride": _norm_weight_stride(weight, tokens, packed),
        "tile": raw["parameters"]["elements_per_program"],
        **_task_loop(raw),
    }


def hc_pre_down_gate_call(raw):
    attrs = raw["semantic_attrs"]
    down = _buffer(raw, "inputs", "down")
    tokens, rank = dense_token_abi(down["abi"], "float32")
    head = attrs["up_rank"]
    has_injection = rank > head
    packed_index = raw["parameters"].get("hc8_packed_output")
    up = _buffer(raw, "outputs", "result_0" if has_injection or packed_index is not None else "result")
    if dense_token_abi(up["abi"], "float32") != (tokens, head):
        raise CodegenError("HcPreDownGate requires a dense head output.")
    optional = {}
    if has_injection:
        inject = _buffer(raw, "outputs", "result_1")
        if dense_token_abi(inject["abi"], "float32") != (tokens, rank - head):
            raise CodegenError("HcPreDownGate requires a dense injection output.")
        optional["inject"] = _pointer(inject)
    chip_shared = _is_chip_shared(up, inject) if has_injection else _is_chip_shared(up)
    if packed_index is not None:
        quant = _buffer(raw, "outputs", f"result_{packed_index}")
        if (head != 256 or not _is_dynamic_task(raw)
                or dense_token_abi(quant["abi"], "uint8") != (tokens, head + head // 8)):
            raise CodegenError("Packed HC down gate requires contiguous 256-element head rows.")
        optional["packed_output"] = _pointer(quant)
    return {
        **attrs, **optional, "down": _pointer(down), "result": _pointer(up), "tokens": tokens, "rank": rank,
        "chip_shared": chip_shared,
        "tile": raw["parameters"]["elements_per_program"], "dynamic_grid": _is_dynamic_task(raw), **_task_loop(raw),
    }


def hc_pre_collapse_call(raw):
    if raw["variant"] == "up_collapse":
        return _hc_pre_collapse_call(raw)
    if raw["variant"] == "q4_wmma":
        return _hc_up_collapse_rows_call(raw)
    if raw["variant"] == "sm120_hc8_up_collapse":
        if raw["parameters"].get("hc8_pre_mix_rows"):
            return _sm120_hc8_pre_mix_call(raw)
        return _sm120_hc8_up_collapse_call(raw)
    attrs = raw["semantic_attrs"]
    norm = _buffer(raw, "inputs", "norm_x")
    up = _buffer(raw, "inputs", "up")
    q8 = raw["parameters"].get("q8_1_epilogue", False)
    result = _buffer(raw, "outputs", "result_0" if q8 else "result")
    norm_dtype = norm["abi"]["scalar_dtype"]
    if norm_dtype not in ("float32", "bfloat16"):
        raise CodegenError("HcPreCollapse requires FP32 or BF16 norm_x.")
    tokens, packed = dense_token_abi(norm["abi"], norm_dtype)
    width = packed // attrs["hc_count"]
    tile = raw["parameters"]["elements_per_program"]
    if (dense_token_abi(up["abi"], "float32") != (tokens, packed)
            or dense_token_abi(result["abi"], "float32") != (tokens, width)):
        raise CodegenError("HcPreCollapse requires matched dense stream and output rows.")
    optional = {}
    if q8:
        quant = _buffer(raw, "outputs", "result_1")
        if (width % tile or tile % 32
                or dense_token_abi(quant["abi"], "uint8") != (tokens, width // 32 * 36)
                or quant["abi"]["alignment_bytes"] % 4):
            raise CodegenError("HcPreCollapse Q8_1 requires whole tiles and a dense aligned packed result.")
        optional["q8_result"] = _pointer(quant)
    return {
        **attrs, **optional, "norm": _pointer(norm), "up": _pointer(up), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width, "tile": tile,
        "chip_shared": _is_chip_shared(result),
        "tiles_per_token": (width + tile - 1) // tile, "dynamic_grid": _is_dynamic_task(raw), **_task_loop(raw),
    }


def _dense_affine(abi, packed):
    """One packed row of normalization weights, in any shape that keeps it contiguous."""
    shape = _static_shape(abi, "logical_shape")
    return (prod(shape) == packed and _static_shape(abi, "local_capacity_shape") == shape
            and tuple(abi["scalar_storage_strides"]) == tuple(prod(shape[i + 1:]) for i in range(len(shape)))
            and abi["scalar_dtype"] in ("float32", "bfloat16"))


def _hc_inject_norm_rows_call(raw):
    """Whole dense rows of a prefill chunk; one ordinary CTA per (token, stream)."""
    attrs = raw["semantic_attrs"]
    inject = bool(_parameter(raw, "inputs", "value")["buffers"])
    names = [*(("updated",) if inject else ()), "half_norm", "inverse"]
    outputs = {name: _buffer(raw, "outputs", f"result_{index}") for index, name in enumerate(names)}
    inputs = {name: _buffer(raw, "inputs", name)
              for name in ("streams", "norm_weight", *(("value", "injection") if inject else ()))}
    tokens, packed = dense_row_abi(inputs["streams"]["abi"], "float32")
    width = packed // 4
    expected = {"updated": ("float32", packed), "half_norm": ("float16", packed), "inverse": ("float32", 4),
                "value": ("float32", width), "injection": ("float32", 4)}
    if (attrs["hc_count"] != 4 or width % 256 or not _is_dynamic_task(raw)
            or not _dense_affine(inputs["norm_weight"]["abi"], packed)
            or any(dense_row_abi(item["abi"], expected[name][0]) != (tokens, expected[name][1])
                   for name, item in (*inputs.items(), *outputs.items()) if name in expected)):
        raise CodegenError("HC injection and norm over rows needs dense chunk rows.")
    return {**{name: _pointer(item) for name, item in (*inputs.items(), *outputs.items())},
            "tokens": tokens, "packed": packed, "width": width, "epsilon": attrs["epsilon"],
            "weight_bias": attrs["weight_bias"], **_task_loop(raw)}


def _hc_up_collapse_rows_call(raw):
    """Whole dense rows of a prefill chunk; one ordinary CTA per 64 x 64 result tile."""
    attrs = raw["semantic_attrs"]
    streams, inverse, affine, head, weight = (
        _buffer(raw, "inputs", name) for name in ("streams", "inverse", "norm_weight", "head", "up_weight"))
    result = _buffer(raw, "outputs", "result")
    tokens, packed = dense_row_abi(streams["abi"], "float32")
    rank = _static_shape(head["abi"], "logical_shape")[1]
    width, row_bytes = packed // 4, rank // 256 * 144
    if (attrs["hc_count"] != 4 or width % 64 or rank % 256 or not _is_dynamic_task(raw)
            or dense_row_abi(head["abi"], head["abi"]["scalar_dtype"]) != (tokens, rank)
            or dense_row_abi(weight["abi"], "uint8") != (packed, row_bytes)
            or dense_row_abi(inverse["abi"], "float32") != (tokens, 4) or not _dense_affine(affine["abi"], packed)
            or dense_row_abi(result["abi"], "float32") != (tokens, width)):
        raise CodegenError("The fused HC up projection needs dense chunk rows and whole Q4_0X8 weight rows.")
    return {"streams": _pointer(streams), "inverse": _pointer(inverse), "norm_weight": _pointer(affine),
            "weight_bias": attrs["weight_bias"], "head": _pointer(head), "up_weight": _pointer(weight),
            "result": _pointer(result), "tokens": tokens, "packed": packed, "width": width, "rank": rank,
            "row_bytes": row_bytes, "stream_scale": attrs["stream_scale"], **_task_loop(raw)}


def _hc_pre_norm_call(raw):
    rows, row_bytes = dense_row_abi(_buffer(raw, "inputs", "down_weight")["abi"], "uint8")
    layout = raw["semantic_attrs"].get("weight_layout", "legacy")
    block_bytes = 34 if layout == "tiled_transposed_f16_codes" else 18
    if row_bytes != 8192 // 32 * block_bytes or rows not in (256, 260):
        raise CodegenError("HC down projection requires dense packed rows.")
    packed = 8192
    has_gates = rows > 256
    residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    result_names = ["norm", "head", *(("gates",) if has_gates else ()), *(("updated",) if residual else ())]
    result_widths = {"norm": packed, "head": 256, "gates": 4, "updated": packed}
    fields = {}
    for index, name in enumerate(result_names):
        binding = _buffer(raw, "outputs", f"result_{index}")
        if dense_row_abi(binding["abi"], "float32") != (1, result_widths[name]):
            raise CodegenError("HC normalization and down projection require dense result rows.")
        fields[name] = _pointer(binding)
    affine = _buffer(raw, "inputs", "norm_weight")["abi"]
    affine_shape = _static_shape(affine, "logical_shape")
    affine_strides = tuple(prod(affine_shape[i + 1:]) for i in range(len(affine_shape)))
    if (prod(affine_shape) != packed or affine["scalar_dtype"] not in ("float32", "bfloat16")
            or tuple(affine["scalar_storage_strides"]) != affine_strides
            or _static_shape(affine, "local_capacity_shape") != affine_shape):
        raise CodegenError("HC normalization requires dense packed affine weights.")
    for name in ("streams", "norm_weight", "down_weight", *(("residual",) if residual else ())):
        binding = _buffer(raw, "inputs", name)
        if name in ("streams", "residual") and dense_row_abi(binding["abi"], "float32") != (1, packed):
            raise CodegenError("HC normalization requires dense input streams.")
        fields[name] = _pointer(binding)
    return {**raw["semantic_attrs"], **fields, "rows": rows, "has_residual": residual,
            "legacy_layout": layout == "legacy", "f16_codes": block_bytes == 34}



def _norm_routed_arguments(raw, routed, tokens, width, injection_formals):
    dtype = routed["abi"]["scalar_dtype"]
    if "injection_3" in injection_formals:
        from flagmega.ir.ops.nn.moe.routed_experts import routed_parts_shape

        scores = _buffer(raw, "inputs", "injection_3")
        score_rows, routes = dense_token_abi(scores["abi"], "float32")
        if dtype not in ("float32", "bfloat16") or score_rows != tokens:
            raise CodegenError("HcPreNorm requires dense FP32 scores and FP32 or BF16 route parts.")
        dense_token_abi(routed["abi"], dtype)
        parts = tensor_type(dtype, _logical_dimensions(routed["abi"]))
        score_type = tensor_type("float32", _logical_dimensions(scores["abi"]))
        if routed_parts_shape(parts, score_type, parts_dtype=parts.dtype) != (score_type.shape[0], parts.shape[-1]):
            raise CodegenError("HcPreNorm route parts and scores must agree.")
        if parts.shape[-1].fixed_value != width:
            raise CodegenError("HcPreNorm route parts width must match its shared projection.")
        return {"routed_scores": _pointer(scores), "routes": routes, "routed_zero_start": dtype == "bfloat16"}
    if dtype not in ("float32", "int32") or dense_token_abi(routed["abi"], dtype) != (tokens, width):
        raise CodegenError("HcPreNorm requires dense routed rows.")
    return {"routed_acc_inverse": 1.0 / ROUTED_ACC_SCALE} if dtype == "int32" else {}



def _hc_pre_collapse_call(raw):
    layout = raw["semantic_attrs"].get("weight_layout", "legacy")
    block_bytes = 34 if layout == "tiled_transposed_f16_codes" else 18
    fields = {}
    for group, name, dtype, shape in (
        ("inputs", "norm_x", "float32", (1, 8192)),
        ("inputs", "head", "float32", (1, 256)),
        ("inputs", "up_weight", "uint8", (8192, 256 // 32 * block_bytes)),
        ("outputs", "result", "float32", (1, 2048)),
    ):
        binding = _buffer(raw, group, name)
        if dense_row_abi(binding["abi"], dtype) != shape:
            raise CodegenError("HC up projection and collapse require dense packed rows.")
        fields[name] = _pointer(binding)
    return {**raw["semantic_attrs"], **fields, "tile": raw["parameters"]["elements_per_program"],
            "vector_cores": raw["parameters"].get("vector_cores", 48), "legacy_layout": layout == "legacy",
            "f16_codes": block_bytes == 34}


def _sm120_hc8_up_collapse_call(raw):
    attrs = raw["semantic_attrs"]
    norm = _buffer(raw, "inputs", "norm_x")
    head = _buffer(raw, "inputs", "head")
    weight = _buffer(raw, "inputs", "up_weight")
    scale = _buffer(raw, "inputs", "up_scale")
    capture_tap = attrs.get("capture_tap", False)
    q8_index = raw["parameters"].get("verify_q8_output")
    result = _buffer(raw, "outputs", "result_0" if capture_tap or q8_index is not None else "result")
    norm_dtype = norm["abi"]["scalar_dtype"]
    if norm_dtype not in ("float32", "bfloat16"):
        raise CodegenError("SM120 HC8 up-collapse requires FP32 or BF16 norm_x.")
    tokens, *features = dense_token_abi(norm["abi"], norm_dtype)
    packed = prod(features)
    reconstruct = any(item["formal"] == "reconstruction" for item in raw["inputs"])
    packed_rank = raw["parameters"].get("hc8_packed_value_k")
    head_tokens, head_width = dense_token_abi(head["abi"], "uint8" if packed_rank else "float32")
    rank = packed_rank or head_width
    if packed_rank and head_width != rank + rank // 8:
        raise CodegenError("Packed HC head requires a scale for every 32 codes.")
    width = packed // attrs["hc_count"]
    if (head_tokens != tokens or rank % 32
            or dense_token_abi(result["abi"], attrs.get("output_dtype", "float32")) != (tokens, width)
            or dense_row_abi(weight["abi"], "uint8") != (packed, rank)
            or dense_row_abi(scale["abi"], "float16") != (packed, rank // 32)):
        raise CodegenError("SM120 HC8 up-collapse requires matched dense rows and block-32 INT8 up weights.")
    tile_m = int(raw["parameters"]["tile_m"])
    tile_n = int(raw["parameters"]["tile_n"])
    wide_prefill = raw["parameters"].get("hc8_wide_prefill", False)
    normalization = {}
    if reconstruct:
        inverse = _buffer(raw, "inputs", "reconstruction")
        affine = _buffer(raw, "inputs", "reconstruction_1")
        if (norm_dtype != "bfloat16" or not wide_prefill or raw["parameters"].get("hc8_verify_m8")
                or dense_token_abi(inverse["abi"], "float32") != (tokens, attrs["hc_count"])):
            raise CodegenError("HC8 reconstruction requires BF16 prefill streams and dense FP32 inverse RMS.")
        normalization = {
            "inv_rms": _pointer(inverse), "norm_weight": _pointer(affine),
            "norm_weight_stride": _norm_weight_stride(affine, tokens, packed),
            "weight_bias": attrs.get("weight_bias", 0.0),
        }
    elif len(features) != 1:
        raise CodegenError("SM120 HC8 up-collapse requires a norm_x matrix.")
    wide_reconstruction_tile = raw["parameters"].get("hc8_wide_reconstruction_tile", False)
    if wide_reconstruction_tile:
        if not (wide_prefill and reconstruct and packed_rank == 256 and width == 2048):
            raise CodegenError("SM120 wide HC8 reconstruction requires packed 256-element heads.")
        tile_m, tile_n = 64, 32
    elif wide_prefill:
        tile_m, tile_n = hc8_collapse_prefill_tile(reconstruct)
    block_k = 64 if rank % 64 == 0 else 32
    if capture_tap:
        tap = _buffer(raw, "outputs", "result_1")
        window = attrs.get("tap_window")
        dims = _logical_dimensions(norm["abi"])
        expected_rows = dim_min(dims[0], window) if window else dims[0]
        tap_dims = _logical_dimensions(tap["abi"])
        if (tap_dims[0] != expected_rows or dense_token_abi(tap["abi"], "bfloat16")[1:] != (width,)
                or (window and raw["parameters"].get("hc8_verify_m8"))):
            raise CodegenError("SM120 HC8 tap must match the mixed output width and requested row window.")
    verify = {}
    if raw["parameters"].get("hc8_verify_m8"):
        token_dim = _logical_dimensions(norm["abi"])[0]
        if ((width, rank, attrs["hc_count"]) != (2048, 256, 4)
                or not is_bounded_rows(token_dim, max_rows=MAX_SMALL_T)):
            raise CodegenError("SM120 HC8 verification requires bounded rows and four streams of width 2048.")
        # Retain the workspace bindings from existing bufferized checkpoints.
        tile_n = raw["parameters"].get("verify_hc8_tile_n", 32)
        token_tile = raw["parameters"].get("verify_hc8_token_tile", 8)
        verify = {
            "hc8_verify_m8": True, "hc8_token_tile": token_tile, "hc8_groups": -(-token_dim.maximum // 8),
            "hc8_up_tc": raw["parameters"].get("verify_hc8_up_tc", False),
            "prefill_recipe": TaskLaunchRecipe(
                ceil_div(token_dim, 8) * (width // tile_n * (8 // token_tile)), 1, "ordinary",
            ).to_data(),
        }
        if q8_index is not None:
            verify.update(verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_index}"), width))
    return {
        **attrs, "norm": _pointer(norm), "head": _pointer(head), "weight": _pointer(weight),
        "scale": _pointer(scale), "result": _pointer(result), "tokens": tokens, "packed": packed,
        "width": width, "rank": rank, "tile_m": tile_m, "tile_n": tile_n, "block_k": block_k,
        "tiles_n": (width + tile_n - 1) // tile_n, "hc8_wide_prefill": wide_prefill,
        "packed_head": bool(packed_rank),
        **normalization,
        **({"tap": _pointer(tap)} if capture_tap else {}),
        **verify,
    }


def _sm120_hc8_pre_mix_call(raw):
    attrs = raw["semantic_attrs"]
    rows = raw["parameters"]["hc8_pre_mix_rows"]
    has_residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    capture_tap = attrs["capture_tap"]
    streams = _buffer(raw, "inputs", "streams")
    active, _ = dense_token_abi(streams["abi"], "float32")
    token_dim = _logical_dimensions(streams["abi"])[0]
    capacity = token_dim.maximum
    groups = -(-capacity // 8)
    fields = [
        ("inputs", "streams", "float32", (active, 8192)),
        ("inputs", "down_weight", "uint8", (rows, 8192)),
        ("inputs", "down_scale", "float16", (rows, 256)),
        ("inputs", "up_weight", "uint8", (8192, 256)),
        ("inputs", "up_scale", "float16", (8192, 8)),
        ("workspaces", "mix_norm", "float32", (capacity, 8192)),
        ("workspaces", "mix_codes", "int32", (groups * 64, 256)),
        ("workspaces", "mix_scales", "float32", (groups * 256, 8)),
        ("workspaces", "mix_partials", "float32", (groups * 32, 260)),
        ("workspaces", "mix_head", "float32", (capacity, 256)),
    ]
    outputs = [("mixed", "float32", (active, 2048))]
    if capture_tap:
        outputs.append(("tap", "bfloat16", (active, 2048)))
    if rows == 260:
        outputs.append(("gates", "float32", (active, 4)))
    else:
        fields.append(("workspaces", "mix_gates", "float32", (capacity, 4)))
    if has_residual:
        fields.extend((("inputs", "residual", "float32", (active, 2048)),
                       ("inputs", "injection", "float32", (active, 4))))
        outputs.append(("updated", "float32", (active, 8192)))
    pointers = {}
    for group, name, dtype, shape in (
        *fields, *(("outputs", f"result_{i}", dtype, shape) for i, (_, dtype, shape) in enumerate(outputs)),
    ):
        binding = _buffer(raw, group, name)
        if dense_token_abi(binding["abi"], dtype) != shape:
            raise CodegenError("SM120 HC8 pre-mix requires dense projections, scratch and output rows.")
        pointers[name] = _pointer(binding)
    affine = _buffer(raw, "inputs", "norm_weight")
    abi = affine["abi"]
    shape = _static_shape(abi, "logical_shape")
    if (prod(shape) != 8192 or abi["scalar_dtype"] not in ("float32", "bfloat16")
            or _static_shape(abi, "local_capacity_shape") != shape
            or tuple(abi["scalar_storage_strides"]) != tuple(prod(shape[i + 1:]) for i in range(len(shape)))):
        raise CodegenError("SM120 HC8 pre-mix requires one dense normalization weight row.")
    for i, (name, _, _) in enumerate(outputs):
        pointers[name] = pointers.pop(f"result_{i}")
    pointers.setdefault("gates", pointers.get("mix_gates"))
    q8_index = raw["parameters"].get("verify_q8_output")
    if q8_index is not None:
        pointers.update(verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_index}"), 2048))
    return {**attrs, **pointers, "affine": _pointer(affine), "hc8_pre_mix_rows": rows,
            "tokens": active, "hc8_groups": groups, "hc8_token_dim": token_dim,
            "tile_n": raw["parameters"].get("verify_hc8_tile_n", 32),
            "hc8_token_tile": raw["parameters"].get("verify_hc8_token_tile", 8),
            "hc8_up_tc": raw["parameters"].get("verify_hc8_up_tc", False),
            "hc8_packed_schedule": raw["parameters"].get("verify_hc8_packed_schedule", False)}


def expand_hc8_pre_mix(program, launch):
    from flagmega.abi.programs.prefill_projection import hc8_pre_mix_phases, hc8_pre_mix_recipes

    calls = program["render_calls"]
    if not any(call.get("hc8_pre_mix_rows") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 HC8 pre-mix requires an isolated kernel.")
    call, = calls
    parent = program["symbol"]
    phases = hc8_pre_mix_phases(
        call["hc8_pre_mix_rows"], call["tile_n"], call["hc8_token_tile"],
        packed_schedule=call["hc8_packed_schedule"], groups=call["hc8_groups"],
    )
    norm_recipe, down_recipe, collapse_recipe = hc8_pre_mix_recipes(
        call["hc8_token_dim"], call["hc8_pre_mix_rows"], call["tile_n"], call["hc8_token_tile"],
    )
    if call["hc8_token_dim"].is_fixed:
        down_recipe = None
    recipes = norm_recipe, down_recipe, collapse_recipe
    for (suffix, grid, warps, options), recipe in zip(phases, recipes, strict=True):
        grid = recipe.grid_upper_bound if recipe else grid
        geometry = {"symbol": parent + suffix, "grid": list(grid), "num_warps": warps}
        phase_launch = {**launch, **geometry}
        if recipe is None:
            phase_launch.pop("launch_recipe")
        else:
            phase_launch["launch_recipe"] = recipe.to_data()
        if suffix:
            phase_launch.pop("task_owner_partition", None)
        if options:
            phase_launch["compile_options"] = options
        yield ({**program, **geometry, "phased_parent": parent,
                "render_calls": [{**call, "hc8_mix_phase": suffix or "collapse",
                                  "hc8_flat_grid": suffix == "_hc8_down" and recipe is not None}]}, phase_launch)
