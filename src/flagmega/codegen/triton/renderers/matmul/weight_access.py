# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Weight access."""

from __future__ import annotations

import itertools
from collections.abc import Mapping

from flagmega.abi.package.safe_expr import parse_arithmetic_expr
from flagmega.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _pointer,
    _static_shape,
)
from flagmega.errors import CodegenError


def _dense_weight_access(
    binding: Mapping[str, object],
    *,
    packed_layout: str | None,
    transpose_b: bool,
    local_n: str,
    local_k: str,
    global_n: str,
    global_k: str,
) -> tuple[str, str]:
    """Address a dense RHS in the coordinate space declared by its ABI.

    Canonical-global storage is indexed with logical N/K coordinates. A
    compact owner component is already boxed into a dense local tensor, so
    both the pointer and coordinates must remain owner-local. Mixing these
    conventions aliases K groups with N owners when both dimensions contain
    more than one physical group.
    """

    abi = binding["abi"]
    coordinate_space = str(abi.get("coordinate_space"))
    if coordinate_space == "canonical_global":
        pointer = emit_storage_pointer(abi, str(binding["runtime_argument"]))
        n_coordinate = global_n
        k_coordinate = global_k
        emit_offset = emit_global_scalar_offset
    elif coordinate_space == "local":
        pointer = _pointer(binding)
        n_coordinate = local_n
        k_coordinate = local_k
        emit_offset = emit_local_scalar_offset
    else:
        raise CodegenError(
            "TIR DenseMatMul RHS has an unsupported coordinate space "
            f"{coordinate_space!r}."
        )

    if packed_layout is None:
        lane_shape = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
        if lane_shape:
            if len(lane_shape) != 1:
                raise CodegenError(
                    "TIR DenseMatMul generic vector RHS must have one N-axis lane dimension."
                )
            lane_count = lane_shape[0]
            n_coordinate = f"(({n_coordinate}) // {lane_count})"
            lane_coordinate = f"(({global_n}) % {lane_count})"
        else:
            lane_coordinate = None
        coordinates = (
            (n_coordinate, k_coordinate)
            if transpose_b
            else (k_coordinate, n_coordinate)
        )
        return pointer, emit_offset(abi, coordinates, lane_coordinate=lane_coordinate)

    if packed_layout != "k_major_n8_k16":
        raise CodegenError(
            f"TIR DenseMatMul has unsupported packed layout {packed_layout!r}."
        )
    shape = _static_shape(abi, "logical_shape")
    lanes = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
    if lanes:
        if len(shape) != 2 or lanes != (8, 2, 8):
            raise CodegenError(
                "Typed k_major_n8_k16 RHS must be [K/16,N/8] of "
                "VectorType(N8,KPack2,KVector8)."
            )
        lane_coordinate = (
            f"(({n_coordinate}) % 8) * 16 + (({k_coordinate}) % 16)"
        )
        return pointer, emit_offset(
            abi,
            (f"({k_coordinate}) // 16", f"({n_coordinate}) // 8"),
            lane_coordinate=lane_coordinate,
        )

    if len(shape) != 4:
        raise CodegenError(
            "Scalar-physical k_major_n8_k16 RHS must have rank four."
        )
    payload_width = shape[3]
    payload = f"(({n_coordinate}) % 8) * 16 + (({k_coordinate}) % 16)"
    strides = tuple(int(value) for value in abi["scalar_storage_strides"])
    if len(strides) != 4:
        raise CodegenError(
            "Scalar-physical k_major_n8_k16 RHS stride rank disagrees with its "
            "logical shape."
        )
    if strides[2] == payload_width * strides[3]:
        # The two trailing axes only carry one 128-element payload slot, and
        # here they are contiguous, so splitting the slot across them is the
        # identity: `(p // w) * (w * s) + (p % w) * s == p * s` for
        # `0 <= p < 2 * w`. Emit the collapsed form. The split form is
        # value-identical but not code-identical: Triton cannot fold `//`/`%`
        # back through the stride multiply, so the weight load loses its
        # provable contiguity and stops being treated as a contiguous stream.
        # On BI-V150 the split form costs ~5 ms per token, dominated by the
        # GLU and QKV weight traffic.
        offset = emit_offset(
            abi,
            (
                f"({k_coordinate}) // 16",
                f"({n_coordinate}) // 8",
                "0",
                payload,
            ),
        )
        zero_term = f"(0) * {strides[2]} + "
        if zero_term not in offset:
            raise CodegenError(
                "Collapsed k_major_n8_k16 payload addressing did not emit the "
                "expected zero group term."
            )
        return pointer, offset.replace(zero_term, "", 1)
    return pointer, emit_offset(
        abi,
        (
            f"({k_coordinate}) // 16",
            f"({n_coordinate}) // 8",
            f"({payload}) // {payload_width}",
            f"({payload}) % {payload_width}",
        ),
    )


def _k_major_n8_k16_k_contiguity(
    weight_abi: Mapping[str, object],
    source_abi: Mapping[str, object],
    *,
    local_k_capacity: int,
    block_k: int,
) -> int:
    """Return 16 when every 16-aligned K run of a k_major_n8_k16 weight tile is
    provably one contiguous, 16-element-aligned run of storage, else 1.

    The K coordinate used to address canonical storage is checked by
    evaluating the source's local-to-logical mapping for every owner, so a
    template may only assert this to the compiler when it actually holds.
    """

    run = 16
    if local_k_capacity % run or block_k % run:
        return 1
    lanes = tuple(int(value) for value in weight_abi.get("scalar_lane_shape", ()))
    if lanes:
        if lanes != (8, 2, 8):
            return 1
    else:
        shape = _static_shape(weight_abi, "logical_shape")
        strides = tuple(int(value) for value in weight_abi.get("scalar_storage_strides", ()))
        if (len(shape) != 4 or len(strides) != 4 or strides[3] != 1
                or strides[2] != shape[3] or strides[0] % run or strides[1] % run):
            return 1
    coordinate_space = str(weight_abi.get("coordinate_space"))
    if coordinate_space == "local":
        return run
    if coordinate_space != "canonical_global":
        return 1
    if int(source_abi.get("scalar_lane_count", 1)) != 1:
        return 1
    rank = len(_static_shape(source_abi, "local_capacity_shape"))
    distributed = source_abi.get("distributed_type")
    placement = distributed.get("placement") if isinstance(distributed, Mapping) else None
    hierarchy = (
        tuple(int(value) for value in placement.get("hierarchy", ()))
        if isinstance(placement, Mapping) else ()
    )
    shard_names = tuple(f"__shard{axis}" for axis in range(len(hierarchy)))
    try:
        expression = emit_logical_coordinate(
            source_abi, rank - 1, (*("0",) * (rank - 1), "__k"),
            shard_coordinates=shard_names or None,
        )
        code = parse_arithmetic_expr(expression)
        for shard in itertools.product(*(range(extent) for extent in hierarchy)):
            names = dict(zip(shard_names, shard, strict=True))
            for start in range(0, local_k_capacity, run):
                first = code.evaluate({**names, "__k": start})
                if first % run:
                    return 1
                for offset in range(1, run):
                    if code.evaluate({**names, "__k": start + offset}) != first + offset:
                        return 1
    except Exception:
        return 1
    return run


def _verify_k_major_n8_k16_weight(
    abi: Mapping[str, object], global_n: int, global_k: int
) -> None:
    shape = _static_shape(abi, "logical_shape")
    lanes = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
    scalar_physical = (
        len(shape) == 4
        and shape[0] * 16 == global_k
        and shape[1] * 8 == global_n
        and shape[2] * shape[3] == 128
        and int(abi.get("scalar_lane_count", 1)) == 1
    )
    typed_vector = (
        len(shape) == 2
        and lanes == (8, 2, 8)
        and shape[0] * 16 == global_k
        and shape[1] * 8 == global_n
        and int(abi.get("scalar_lane_count", 1)) == 128
    )
    if not (scalar_physical or typed_vector):
        raise CodegenError(
            "TIR k_major_n8_k16 weight ABI disagrees with its logical N/K."
        )
