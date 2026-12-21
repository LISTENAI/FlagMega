# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact operand encoding for static tensor tasks."""

from math import log, prod, sqrt

from flagmega.codegen.triton.families.static_tensor import (
    FUSED_TENSOR_FAMILIES,
    _ceil,
    _column_tile,
    _head_tile,
    _pow2,
    task_count,
)
from flagmega.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.errors import CodegenError


def compact_tensor(binding):
    from flagmega.codegen.triton.renderers.common import _logical_dimensions, _pointer, _static_shape

    abi = binding["abi"]
    dimensions = _logical_dimensions(abi)
    shape = tuple(dimension.maximum for dimension in dimensions)
    strides = _static_shape(abi, "scalar_storage_strides")
    if (shape != _static_shape(abi, "local_capacity_shape")
            or any(d > 1 and stride != prod(shape[i + 1:])
                   for i, (d, stride) in enumerate(zip(shape, strides, strict=True)))):
        raise CodegenError("Static tensor primitives require contiguous, fully replicated tensors.")
    return shape, _pointer(binding)


def _active_tensor_task_fields(family, inputs, output):
    from flagmega.codegen.triton.renderers.common import _active_prefix_size, _logical_dimensions

    abi = output["abi"]
    shape = _logical_dimensions(abi)
    dynamic_rows = bool(shape and not shape[0].is_fixed)
    fields = {}
    if family == "sequence_attention":
        for index, field in ((1, "k"), (3, "prefix_k_len")):
            if index < len(inputs) and not _logical_dimensions(inputs[index]["abi"])[0].is_fixed:
                fields[field] = emit_active_extent(inputs[index]["abi"], 0)
    if not dynamic_rows:
        return fields
    fields["size"] = _active_prefix_size(abi, None)
    if family in ("block_scaled_fp4_matmul", "dense_projection"):
        rows = emit_active_extent(abi, 0)
        columns = _ceil(shape[-1].fixed_value, 32)
        fields.update(m=rows, active_tasks=f"((({rows}) + 15) // 16) * {columns}")
    elif family in ("row_normalize", "sequence_attention"):
        rows = _active_prefix_size(abi, -1)
        fields.update(rows=rows, active_tasks=rows)
    return fields


def static_tensor_call(raw):
    from flagmega.codegen.triton.renderers.common import _flattened_buffers
    from flagmega.codegen.triton.renderers.distributed.boxing import _tensor_output_writer_active

    family = raw["family"]
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    output_shapes, results = zip(*(compact_tensor(value) for value in outputs), strict=True)
    shapes, pointers = zip(*(compact_tensor(value) for value in inputs), strict=True)
    writers = tuple(_tensor_output_writer_active(value["abi"]) for value in outputs)
    attrs = raw["semantic_attrs"]
    if family in FUSED_TENSOR_FAMILIES:
        # A contiguous view can start on an odd BF16 element. Such a view
        # cannot use a uint32 load or store even though all its rows are dense.
        pair_aligned = family != "qk_rms_norm_rope" or all(
            binding["abi"]["alignment_bytes"] % 4 == 0 for binding in (*inputs[:4], *outputs))
        return fused_tensor_fields(family, shapes, pointers, output_shapes, results, writers, attrs,
                                   pair_aligned=pair_aligned)

    out, = output_shapes
    output, = results
    writer, = writers
    params = raw["parameters"]
    fields = {
        "source": pointers[0], "result": output, "size": prod(out), "tasks": task_count(family, out, params=params),
        "writer": writer,
    }
    if family in ("block_scaled_fp4_matmul", "dense_projection"):
        m, n = out
        fields.update(m=m, n=n, k=shapes[0][1], tiles_n=_ceil(n, 32), weight=pointers[1])
        if family == "block_scaled_fp4_matmul":
            fields.update(scale=pointers[2], tensor_scale=pointers[3], scale_groups=shapes[2][1],
                          swizzled=attrs["swizzled"])
        else:
            fields["apply_silu"] = attrs.get("apply_silu", False)
    elif family == "row_normalize":
        width = out[-1]
        fields.update(width=width, tile=_pow2(width), rows=prod(out[:-1]),
                      rows_per_cta=params.get("rows_per_cta", 1), **attrs,
                      sqrt_width=sqrt(width), weight=pointers[1] if len(pointers) > 1 else None)
    elif family == "pointwise_activation":
        fields.update(mode=attrs["mode"])
    elif family == "rotary_pairs":
        _, heads, width = out
        fields.update(heads=heads, width=width, half=width // 2, table=pointers[1], **attrs)
    elif family == "sequence_attention":
        q, heads, width = out
        k, kv_heads, _ = shapes[1]
        prefix = len(pointers) == 5
        fields.update(q=q, k=k, heads=heads, kv_heads=kv_heads, grouped=heads // kv_heads,
                      width=width, width_tile=_pow2(width), key_tile=16 if width <= 256 else 8,
                      attention_scale=1 / sqrt(width), key=pointers[1], value=pointers[2],
                      has_prefix=prefix, prefix_k_len=shapes[3][0] if prefix else 0,
                      prefix_key=pointers[3] if prefix else None, prefix_value=pointers[4] if prefix else None,
                      **{**attrs, **params})
        if params.get("flash_sm120"):
            fields.update(cache_modifier=params.get("cache_modifier", ""),
                          early_k_prefetch=params.get("early_k_prefetch", True),
                          double_buffer=params.get("double_buffer", False),
                          hoist_acc_scale=params.get("hoist_acc_scale", False),
                          single_tile=not prefix and k <= params["block_n"],
                          reverse_k=not prefix and k <= 128 and heads != kv_heads and attrs["causal"],
                          use_exp2=params.get("use_exp2", True))
            return _partition(fields, width)
    elif family == "timestep_features":
        width = out[-1]
        fields.update(width=width, half=width // 2, tile=_pow2(width),
                      frequency_factor=-log(attrs["max_period"]) / (width // 2),
                      timestep_scale=attrs["timestep_scale"], reciprocal=1 / attrs["timestep_scale"])
    elif family == "causal_conv_frame":
        h, w, n = out
        packed = attrs.get("weight_layout") == "hwio"
        if packed:
            kh, kw, c, _ = shapes[1]
            kt = 1
        else:
            _, c, *kernel = shapes[1]
            kh, kw = kernel[-2:]
            kt = kernel[0] if len(kernel) == 3 else 1
        fields.update(h=h, w=w, m=h * w, n=n, c=c, kh=kh, kw=kw, kt=kt, packed=packed,
                      tiles_n=_ceil(n, params.get("bn", 32)), weight=pointers[1], bias=pointers[2],
                      residual=pointers[3] if len(pointers) == 4 else None)
        if "bm" in params:
            fields.update({key: params[key] for key in ("bm", "bn", "bk", "stages", "group_m", "wm", "wn")})
    elif family == "channels_first_image":
        h, w, channels = shapes[0]
        fields.update(pixels=h * w, channels=channels)
    elif family == "spatial_upsample":
        _, w, c = shapes[0]
        oh, ow, oc = out
        factor = attrs["factor"]
        temporal = attrs["temporal_factor"]
        fields.update(
            tile=params.get("elements_per_cta", 128),
            w=w,
            c=c,
            oh=oh,
            ow=ow,
            oc=oc,
            factor=factor,
            temporal=temporal,
            subpixel=attrs["channels"] is not None,
            repeats=oc * temporal * factor**2 // c,
        )
    if family in ("block_scaled_fp4_matmul", "dense_projection", "causal_conv_frame"):
        tile_elements = params.get("bm", 16) * params.get("bn", 32)
    elif family in ("row_normalize", "sequence_attention", "timestep_features"):
        tile_elements = (params["bm"] * params["bd_out"] if "bd_out" in params
                         else out[-1] * params.get("rows_per_cta", 1))
    else:
        tile_elements = params.get("elements_per_cta", 128)
    fields.update(_active_tensor_task_fields(family, inputs, outputs[0]))
    return _partition(fields, tile_elements)


def _partition(fields, tile_elements):
    fields["task_partition"] = {
        "tasks_per_owner": fields["tasks"], "disjoint_writes": True,
        "owner_extent": fields["tasks"] * tile_elements, "task_extent": tile_elements,
    }
    return fields


def fused_tensor_fields(family, input_shapes, pointers, output_shapes, results, writers, attrs, *, pair_aligned=True):
    """Render fields shared by artifact codegen and standalone kernel verification."""
    out = output_shapes[0]
    width = out[-1]
    fields = dict(attrs, source=pointers[0], width=width, tasks=task_count(family, *output_shapes),
                  round_intermediates=out[0] < 256)
    amax_partials = attrs.get("amax_partials", 0)
    if amax_partials:
        amax_out, amax_writer = results[-1], writers[-1]
        value_results, value_writers = results[:-1], writers[:-1]
    else:
        amax_out, amax_writer = None, "True"
        value_results, value_writers = results, writers
    fields.update(amax_partials=amax_partials, amax_out=amax_out, amax_writer=amax_writer, rows=out[0])
    if len(value_results) == 1:
        fields.update(result=value_results[0], writer=value_writers[0])
    else:
        result0, result1 = value_results
        writer0, writer1 = value_writers
        fields.update(result0=result0, result1=result1, writer0=writer0, writer1=writer1)

    tile_elements = width
    if family == "row_norm_scale":
        fields.update(scale=pointers[1], tile=_pow2(width))
    elif family == "qk_rms_norm_rope":
        tokens, hq, _ = out
        hk = output_shapes[1][1]
        split = tokens < 512
        if split:
            block_q = block_k = _head_tile(max(hq, hk))
        else:
            block_q, block_k = _head_tile(hq), _head_tile(hk)
        fields.update(
            key=pointers[1],
            q_weight=pointers[2],
            k_weight=pointers[3],
            table=pointers[4],
            paired=attrs["interleaved"] and pair_aligned,
            hq=hq,
            hk=hk,
            block_q=block_q,
            block_k=block_k,
            half=width // 2,
            half_tile=_pow2(width // 2),
            tiles_q=_ceil(hq, block_q),
            tiles_k=_ceil(hk, block_k),
            split=split,
        )
        tile_elements = width * (max(block_q, block_k) if split else hq + hk)
    elif family == "gated_residual_norm_scale":
        fields.update(update_ptr=pointers[1], gate=pointers[2], scale=pointers[3], tile=_pow2(width))
        tile_elements = 2 * width
    else:
        tile = _column_tile(family, width)
        fields.update(tile=tile, tiles_w=_ceil(width, tile))
        tile_elements = tile
        if family == "strided_swiglu":
            fields.update(source_width=input_shapes[0][-1], up=pointers[1] if len(pointers) == 2 else None,
                          total_tiles=out[0] * fields["tiles_w"])
        else:
            fields.update(update_ptr=pointers[1], gate=pointers[2])
    return _partition(fields, tile_elements)
