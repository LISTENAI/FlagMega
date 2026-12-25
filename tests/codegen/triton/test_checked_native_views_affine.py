# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for affine workspace bounds proofs in _checked_native_views."""

from math import prod

import pytest

from flagmega.codegen.triton.layout.platforms.iluvatar.sme_abi import _aligned_linear_offset
from flagmega.codegen.triton.renderers.common import _checked_native_views
from flagmega.errors import CodegenError
from flagmega.ir import DType
from flagmega.ir.types.dim_expr import DimVar, dim


def _binding(
    shape,
    dtype,
    *,
    offset=0,
    linear=None,
    storage="workspace",
    runtime_argument="workspace",
    pooled=True,
    view_byte_offset=None,
    offset_bindings=(),
    address_arguments=(),
):
    logical = tuple(map(dim, shape))
    static_shape = tuple(axis.maximum if not axis.is_fixed else axis.fixed_value for axis in logical)
    strides = tuple(prod(static_shape[axis + 1:]) for axis in range(len(static_shape)))
    identity = tuple(f"local_coord_{axis}" for axis in range(len(static_shape)))
    dynamic = any(not axis.is_fixed for axis in logical)
    abi = {
        "storage": storage,
        "pooled": pooled,
        "pool_byte_offset": offset,
        "local_capacity_shape": static_shape,
        "logical_shape": static_shape,
        "active_shape_expressions": tuple(
            f"dim_{axis.symbol}" if isinstance(axis, DimVar) else str(axis.fixed_value)
            for axis in logical
        ),
        "scalar_storage_strides": strides,
        "storage_coordinate_expressions": identity,
        "logical_coordinate_expressions": identity,
        "scalar_dtype": dtype.value,
        "scalar_itemsize": dtype.itemsize,
        "scalar_lane_shape": (),
        "scalar_lane_count": 1,
        "memory_sharing_scope": "chip",
        "owner_count": 1,
        "placement_owner_count": 1,
        "component_stride_scalar_elements": 0,
        "pool_scope_stride_bytes": 0,
    }
    if dynamic:
        logical_data = [axis.to_data() for axis in logical]
        abi["logical_shape_data"] = logical_data
        abi["active_shape_data"] = logical_data
    if linear is not None:
        abi["pool_byte_offset_linear"] = linear
    if view_byte_offset is not None:
        abi["view_byte_offset"] = view_byte_offset
        abi["offset_bindings"] = dict(offset_bindings)
        abi["view_byte_offset_expression"] = "0"
    binding = {"runtime_argument": runtime_argument, "abi": abi}
    if address_arguments:
        binding["address_arguments"] = address_arguments
    return binding


def test_checked_native_views_proves_disjoint_affine_corex_hc_views():
    tokens = DimVar("tokens", 2, 2048)
    source = _binding((tokens, 4, 2048), DType.BFLOAT16, offset=0)
    result = _binding(
        (tokens, 2048),
        DType.FLOAT32,
        offset=0,
        linear={"symbol": "tokens", "stride_bytes": 4 * 2048 * 2},
    )
    pointers = _checked_native_views(
        {},
        {
            "source": (source, (DType.BFLOAT16, (tokens, 4, 2048))),
            "result": (result, (DType.FLOAT32, (tokens, 2048))),
        },
        writable={"result"},
        label="CoreX HC",
        alignment=1,
        state_aliases=False,
    )
    assert "dim_tokens" in pointers["result"]
    assert "dim_tokens" not in pointers["source"]


def test_checked_native_views_proves_fixed_scratch_disjoint_from_affine_dynamic_views():
    tokens = DimVar("tokens", 2, 2048)
    scratch = _binding((32, 128), DType.FLOAT32, offset=0)
    qkv = _binding((tokens, 8192), DType.BFLOAT16, offset=16384)
    result = _binding(
        (tokens, 4096),
        DType.BFLOAT16,
        offset=16384,
        linear={"symbol": "tokens", "stride_bytes": 16384},
    )
    pointers = _checked_native_views(
        {},
        {
            "core_scratch": (scratch, (DType.FLOAT32, (32, 128))),
            "qkv": (qkv, (DType.BFLOAT16, (tokens, 8192))),
            "result": (result, (DType.BFLOAT16, (tokens, 4096))),
        },
        writable={"core_scratch", "result"},
        label="CoreX GDN",
        alignment=1,
        state_aliases=False,
    )
    assert set(pointers) == {"core_scratch", "qkv", "result"}


@pytest.mark.parametrize(
    ("source_offset", "source_linear", "result_offset", "result_linear"),
    [
        # Identical start offset with no linear separation overlaps for all token counts.
        (0, None, 0, None),
        # Linear stride smaller than source's 16384 bytes/token overlaps for all token counts.
        (0, None, 0, {"symbol": "tokens", "stride_bytes": 8192}),
        # Disjoint at tokens=2 (32768 <= 32768), but overlaps for tokens > 2.
        (0, None, 16384, {"symbol": "tokens", "stride_bytes": 8192}),
        # Overlaps at tokens=2 (49152 > 40960), even though disjoint at tokens=2048 (33570816 <= 41943040).
        (16384, None, 0, {"symbol": "tokens", "stride_bytes": 20480}),
    ],
)
def test_checked_native_views_rejects_overlapping_affine_views(
    source_offset, source_linear, result_offset, result_linear
):
    tokens = DimVar("tokens", 2, 2048)
    source = _binding((tokens, 4, 2048), DType.BFLOAT16, offset=source_offset, linear=source_linear)
    result = _binding((tokens, 2048), DType.FLOAT32, offset=result_offset, linear=result_linear)
    with pytest.raises(CodegenError, match="overlaps another live view"):
        _checked_native_views(
            {},
            {
                "source": (source, (DType.BFLOAT16, (tokens, 4, 2048))),
                "result": (result, (DType.FLOAT32, (tokens, 2048))),
            },
            writable={"result"},
            label="CoreX HC",
            alignment=1,
            state_aliases=False,
        )


def test_checked_native_views_rejects_invalid_or_unaligned_linear_offset():
    tokens = DimVar("tokens", 2, 2048)
    source = _binding((tokens, 4, 2048), DType.BFLOAT16, offset=0)
    unaligned = _binding(
        (tokens, 2048),
        DType.FLOAT32,
        offset=0,
        linear={"symbol": "tokens", "stride_bytes": 16386},
    )
    with pytest.raises(CodegenError, match="aligned non-negative linear byte offset"):
        _checked_native_views(
            {},
            {
                "source": (source, (DType.BFLOAT16, (tokens, 4, 2048))),
                "result": (unaligned, (DType.FLOAT32, (tokens, 2048))),
            },
            writable={"result"},
            label="CoreX HC",
            alignment=1,
            state_aliases=False,
        )

    mismatched_symbol = _binding(
        (tokens, 2048),
        DType.FLOAT32,
        offset=0,
        linear={"symbol": "other", "stride_bytes": 16384},
    )
    with pytest.raises(CodegenError, match="mismatched affine offset and token symbols"):
        _checked_native_views(
            {},
            {
                "source": (source, (DType.BFLOAT16, (tokens, 4, 2048))),
                "result": (mismatched_symbol, (DType.FLOAT32, (tokens, 2048))),
            },
            writable={"result"},
            label="CoreX HC",
            alignment=1,
            state_aliases=False,
        )

    non_pooled = _binding(
        (tokens, 2048),
        DType.FLOAT32,
        offset=0,
        storage="parameter",
        runtime_argument="result_buf",
        pooled=False,
        linear={"symbol": "tokens", "stride_bytes": 16384},
    )
    with pytest.raises(CodegenError, match="valid pooled affine byte offset"):
        _checked_native_views(
            {},
            {
                "source": (source, (DType.BFLOAT16, (tokens, 4, 2048))),
                "result": (non_pooled, (DType.FLOAT32, (tokens, 2048))),
            },
            writable={"result"},
            label="CoreX HC",
            alignment=1,
            state_aliases=False,
        )


def test_checked_native_views_fixed_views_with_linear_offset_require_dominance():
    first = _binding((32, 128), DType.FLOAT32, offset=0)
    second = _binding((32, 128), DType.FLOAT32, offset=16384, linear={"symbol": "tokens", "stride_bytes": 4096})
    pointers = _checked_native_views(
        {},
        {
            "first": (first, (DType.FLOAT32, (32, 128))),
            "second": (second, (DType.FLOAT32, (32, 128))),
        },
        writable={"second"},
        label="CoreX GDN",
        alignment=1,
        state_aliases=False,
    )
    assert set(pointers) == {"first", "second"}

    overlapping = _binding((32, 128), DType.FLOAT32, offset=0, linear={"symbol": "tokens", "stride_bytes": 4096})
    with pytest.raises(CodegenError, match="overlaps another live view"):
        _checked_native_views(
            {},
            {
                "first": (first, (DType.FLOAT32, (32, 128))),
                "second": (overlapping, (DType.FLOAT32, (32, 128))),
            },
            writable={"second"},
            label="CoreX GDN",
            alignment=1,
            state_aliases=False,
        )


def test_iluvatar_sme_aligned_linear_offset():
    assert _aligned_linear_offset({}, 64)
    assert _aligned_linear_offset({"pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": 128}}, 64)
    assert not _aligned_linear_offset({"pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": 32}}, 64)
    assert not _aligned_linear_offset({"pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": -64}}, 64)
    assert not _aligned_linear_offset({"pool_byte_offset_linear": {"symbol": "tokens", "stride_bytes": True}}, 64)
