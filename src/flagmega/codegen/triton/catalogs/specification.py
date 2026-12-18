# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common construction rules for portable catalog entries."""

from flagmega.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
from flagmega.dialects.hardware.nvidia.sm90.ops.shared_layout import align_shared_workspaces


def _implementation(
    candidate_id: str,
    family: str,
    variant: str,
    parameters=None,
    *,
    contract=None,
    requires=(),
    facts=None,
    shared_workspaces=(),
    transfer_pipeline=None,
) -> TritonImplementation:
    facts = dict(facts or {})
    # The decode lookup addresses the table by (token_id, feature).  The
    # vocabulary axis is always broadcast -- a token id is a runtime value, so
    # an owner holding only some rows could not answer for the rest -- and the
    # feature axis is projected exactly onto the output's, so a chip-compact
    # table needs no Boxing: the renderer indexes it with the local feature
    # coordinate.  Pinning `weight` canonical here instead obliged every chip to
    # store the whole vocabulary.
    if (
        facts.get("host_tensor_descriptor")
        and (parameters or {}).get("descriptor_kind") != "table"
    ):
        # A single tensor map spans the canonical weight shape, so it needs a
        # canonical global base address. Make that requirement visible before
        # allocation. A descriptor table instead emits one map per resident
        # owner, so it addresses whatever storage the weight already has and
        # must not force every chip to hold the whole tensor.
        arguments = {
            "dense_matmul": ("rhs",),
            "dense_matmul_glu": ("gate_weight", "up_weight"),
        }.get(family)
        if arguments is not None:
            facts["canonical_global_arguments"] = arguments
    return TritonImplementation(
        candidate_id,
        family,
        variant,
        parameters or {},
        contract or {},
        requires,
        facts or {},
        align_shared_workspaces(shared_workspaces),
        transfer_pipeline,
    )


# Block-scaled FP8 MMA variants that have kernel templates only on some
# platforms (today NVIDIA SM90). Targets that report fp8_mma elsewhere would
# otherwise select them and fail when no template renders the call.
PLATFORM_TEMPLATED_FP8_MMA = (("block_fp8", "mma"), ("matmul_glu", "mma"))


def without_untemplated_fp8_mma(model: TritonImplementationModel, platform: str, architecture: str,
                                registry=None) -> TritonImplementationModel:
    """Drop the FP8 MMA variants no Triton template renders on this platform.

    Every selected TIR call renders kernels/<family>/<variant>, so such an
    implementation can never emit code here; dropping it lets selection fall
    back to the SIMT variant. Other implementations are left untouched: some
    families render through dedicated templates outside that naming scheme.

    ``registry`` defaults to the resolver Triton packaging uses
    (``tir_package.TritonTemplateRegistry``, which an extension may replace),
    so admission and rendering agree on which templates exist. Call this when
    candidates are proposed, not when a target is built: an extension may be
    installed after the target model exists.
    """
    from dataclasses import replace

    from flagmega.codegen.triton.templates import KernelTemplateSpec
    from flagmega.errors import CodegenError

    if registry is None:
        from flagmega.codegen.triton import tir_package

        registry = tir_package.TritonTemplateRegistry()
    dropped = set()
    for implementation in model.implementations:
        if (implementation.family, implementation.variant) not in PLATFORM_TEMPLATED_FP8_MMA:
            continue
        try:
            registry.resolve(KernelTemplateSpec(implementation.family, implementation.variant, platform, architecture))
        except CodegenError:
            dropped.add(implementation.id)
    if not dropped:
        return model
    # A family whose every preferred id was dropped loses its preference entry
    # rather than keeping an empty one, which the model rejects. Selection then
    # reports a missing default only when a graph uses that family.
    preferences = {family: tuple(value for value in ids if value not in dropped)
                   for family, ids in model.preferences.items()}
    return replace(
        model,
        implementations=tuple(value for value in model.implementations if value.id not in dropped),
        preferences={family: ids for family, ids in preferences.items() if ids},
        _cost_model_preferences=None,
    )
