# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enflame GCU400 Triton implementation catalog."""

from __future__ import annotations

import os
from dataclasses import replace

from flagmega.errors import CodegenError

# GCU400 software cap. The hardware reports a larger per-block thread limit,
# but triton-gcu resets num_warps above four for gcu400/gcu410, so the catalog
# must not offer a kernel that cannot launch.
_ENFLAME_MAX_WARPS = 4


def _cap_enflame_warps(implementation):
    """Return ``implementation`` within the GCU400 warp budget, or ``None``.

    ``compute_num_warps`` is rewritten to the software cap. Warp-specialized
    kernels declare producer and consumer groups instead; their sum has to fit
    in the same four-warp budget, so such a kernel is dropped rather than
    silently resized.
    """
    params = dict(implementation.parameters)
    producer = params.get("producer_warps")
    consumer = params.get("consumer_warps")
    if (producer is not None or consumer is not None) and (
            (producer or 0) + (consumer or 0) > _ENFLAME_MAX_WARPS):
        return None
    warps = params.get("compute_num_warps")
    if warps is not None and warps > _ENFLAME_MAX_WARPS:
        params["compute_num_warps"] = _ENFLAME_MAX_WARPS
        return replace(implementation, parameters=params)
    return implementation


def _gcu_dense_mma_implementation():
    """Logical bf16/f16 tl.dot GEMM for the GCU400 SIMD 2D matrix unit.

    Hardware constraints (CAPS 9.13): a single ``matrix_t.dot`` takes the exact
    KxN pairs listed for its dtype (bf16 32x64; fp16 32x64 or 64x32; fp32
    16x32; i8/fp8 64x64); result M is a power of two in {8, 16, 32, 64, 128,
    256}; and the fp32 OACC accumulator has 128 columns (512 bytes). The
    compiler pads smaller accumulators to GEMM_MIN_M=32 rows and
    OACC_F32_LENGTH=128 columns (kurama TritonToGCU.cpp
    createOaccAllocaFromType), so its emitted DSM for the two staged operands
    is ``(max(block_m, 32) + tile_n) * block_k * input_bpe``.

    ``tile_m/tile_n/block_k`` are upper bounds.  At codegen the renderer caps
    each dimension by the owner-local input shape rounded up to a power of two
    (small power-of-two shapes are used directly), filters by the 9.13 dtype
    atom ladder, and picks the largest M*N output tile (then largest K) whose
    DSM fits ``dsm_budget_bytes`` (256 KiB: the official GCU matmul default
    256x256x256 bf16 tile is exactly 262144 bytes).  The logical RHS path
    lets OptimizeDotOperands fold ``tl.trans`` into the hardware column-major
    RHS layout (LD_COL) and BlockedToMMA marks operand loads ``tt.load.async``
    for DTE async copies.
    """
    from flagmega.codegen.triton.implementation import TritonImplementation

    return TritonImplementation(
        "tir.dense_matmul.gcu_mma",
        "dense_matmul",
        "mma",
        {
            "block_k": 256,
            "tile_n": 256,
            "tile_m": 256,
            "compute_num_warps": 4,
            "dsm_budget_bytes": 256 * 1024,
        },
        {
            "supports_local_row_loop": False,
            "supports_local_row_tile": True,
            "input_kind": "logical",
            "epilogue": "none",
            "vectorization_kind": "output_axis",
            "distribution_kind": "canonical",
        },
        requires=("gcu_gemm",),
        facts={"portable_triton": True},
    )


def enflame_triton_implementation_model(capability):
    """Return the portable catalog restricted to GCU400 templates and warps."""
    from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    model = portable_triton_implementation_model()
    registry = TritonTemplateRegistry()
    implementations = []
    for implementation in model.implementations:
        # Keep registry admission consistent with capability-based selection: a
        # generic template resolving does not make an unsupported instruction
        # available on this device.
        if not capability.supports(implementation.requires):
            continue
        # Tensor-map descriptors use the CUDA TMA ABI; GCU reads through its
        # own descriptors and must not emit that ABI.
        if implementation.facts.get("host_tensor_descriptor"):
            continue
        # Phase 1 (non-fused / no in-kernel grid barrier) opt-out. Cooperative
        # remains the default capability, but this lets the bring-up compile a
        # pure multi-kernel sequence without grid barriers.
        if (os.environ.get("FLAGMEGA_ENFLAME_NONCOOPERATIVE") == "1"
                and {"cooperative_grid", "grid_sync"} & set(implementation.requires)):
            continue
        try:
            registry.resolve(
                KernelTemplateSpec(
                    implementation.family,
                    implementation.variant,
                    "enflame",
                    "gcu400",
                )
            )
        except CodegenError:
            continue
        capped = _cap_enflame_warps(implementation)
        if capped is not None:
            implementations.append(capped)
    gcu_mma_id = "tir.dense_matmul.gcu_mma"
    if capability.supports(("gcu_gemm",)):
        try:
            registry.resolve(KernelTemplateSpec("dense_matmul", "mma", "enflame", "gcu400"))
        except CodegenError:
            pass
        else:
            implementations.append(_gcu_dense_mma_implementation())
    supported = {implementation.id for implementation in implementations}
    preferences = {
        family: tuple(candidate for candidate in candidates if candidate in supported)
        for family, candidates in model.preferences.items()
    }
    preferences = {family: candidates for family, candidates in preferences.items() if candidates}
    if gcu_mma_id in supported:
        dense = tuple(candidate for candidate in preferences.get("dense_matmul", ())
                      if candidate != gcu_mma_id)
        preferences["dense_matmul"] = (gcu_mma_id, *dense)
    return replace(
        model,
        implementations=tuple(implementations),
        preferences=preferences,
        name="enflame-gcu400/v1",
    )
