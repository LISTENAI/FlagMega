# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation catalog and geometry for static tensor tasks."""

from math import prod

from flagmega.dialects.quantized.nvfp4.ops import ops as nvfp4
from flagmega.ir import TupleType
from flagmega.ir.ops.nn.tensor import image_primitives
from flagmega.ir.types.distributed_inference import tensor_of

NVFP4_FAMILIES = tuple(sorted(name.removeprefix("nn.") for name in nvfp4.OP_NAMES))

FUSED_TENSOR_FAMILIES = (
    "row_norm_scale", "qk_rms_norm_rope", "gated_residual_norm_scale", "strided_swiglu", "gated_residual_add",
)

FAMILIES = tuple(sorted(name.removeprefix("nn.") for name in image_primitives.OP_NAMES))


def _ceil(n, d):
    return (n + d - 1) // d


def _pow2(n):
    return 1 << (n - 1).bit_length()


def _head_tile(heads):
    return min(8, _pow2(heads))


def _column_tile(family, width):
    return min(1024 if family == "strided_swiglu" else 2048, _pow2(width))


def conv_tile(c, n, kh, kw):
    bn = 16 if n <= 16 else 128 if n % 128 == 0 else 64 if n % 64 == 0 else 32
    bk = 32 if c % 32 == 0 else 16
    wm = 1 if bn == 128 else 4 if bn == 16 else 2
    return dict(bm=64, bn=bn, bk=bk, stages=2 if n <= 16 else 1, group_m=4, wm=wm, wn=4 // wm, num_warps=4)


def task_count(family, shape, *extra_shapes, params=None):
    params = params or {}
    if "bm" in params and family == "causal_conv_frame":
        h, w, n = shape
        return _ceil(h * w, params["bm"]) * _ceil(n, params["bn"])
    if family == "sequence_attention" and params.get("flash_sm120"):
        return _ceil(shape[0], params["block_m"]) * shape[1]
    if "bd_out" in params and family == "sequence_attention":
        q, heads, width = shape
        return _ceil(q, params["bm"]) * heads * _ceil(width, params["bd_out"])
    if family == "row_normalize":
        return _ceil(prod(shape[:-1]), params.get("rows_per_cta", 1))
    if family in ("block_scaled_fp4_matmul", "dense_projection"):
        m, n = shape
        return _ceil(m, 16) * _ceil(n, 32)
    if family == "causal_conv_frame":
        h, w, c = shape
        return _ceil(h * w, 16) * _ceil(c, 32)
    if family == "qk_rms_norm_rope":
        tokens, hq, _ = shape
        hk = extra_shapes[0][1]
        block = _head_tile(max(hq, hk))
        return tokens if tokens >= 512 else tokens * (_ceil(hq, block) + _ceil(hk, block))
    if family in ("row_norm_scale", "strided_swiglu") and len(extra_shapes) == 1:
        return extra_shapes[0][0]
    if family == "gated_residual_norm_scale" and len(extra_shapes) == 2:
        return extra_shapes[1][0]
    if family in ("strided_swiglu", "gated_residual_add"):
        rows, width = shape
        return rows * _ceil(width, _column_tile(family, width))
    if family in ("sequence_attention", "timestep_features",
                  "row_norm_scale", "gated_residual_norm_scale"):
        return prod(shape[:-1])
    return _ceil(prod(shape), params.get("elements_per_cta", 128))


def _result_shapes(result_type):
    fields = result_type.fields if isinstance(result_type, TupleType) else (result_type,)
    return tuple(tuple(dim.fixed_value for dim in tensor_of(field).shape) for field in fields)


def plan_task_geometry(family, result_type, default_warps, *, parameters=None):
    shapes = _result_shapes(result_type)
    if family in ("row_norm_scale", "gated_residual_norm_scale"):
        width = shapes[0][-1]
        default_warps = 8 if width >= 2048 else 4
    elif family in FUSED_TENSOR_FAMILIES:
        default_warps = 4
    elif family == "sequence_attention" and parameters is not None:
        default_warps = parameters.get("num_warps", default_warps)
    return task_count(family, *shapes, params=parameters), default_warps


def implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation

    return tuple(TritonImplementation(f"tir.{family}.local", family, "local",
                                      {"num_warps": 4}, {"indexing": "local"},
                                      facts={"portable_triton": True, "compact_tensor_tasks": True})
                 for family in FAMILIES)


def sm120_implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation

    return tuple(TritonImplementation(f"tir.{family}.{variant}", family, variant,
                                      params, {"indexing": "local"},
                                      facts={"compact_tensor_tasks": True})
                 for family, variant, params in (
                     ("causal_conv_frame", "sm120_implicit_gemm", {}),
                     ("row_normalize", "sm120_multirow", {"num_warps": 4}),
                     ("spatial_upsample", "sm120_vectorized", {"num_warps": 4, "elements_per_cta": 1024}),
                     ("sequence_attention", "sm120_chunked", {
                         "num_warps": 4, "bm": 32, "bn": 64, "bk": 64, "bd_out": 128,
                     }),
                 ))
