# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""COREX Triton implementation catalog."""

from dataclasses import replace

from flagmega.errors import CodegenError


def iluvatar_triton_implementation_model(capability, config):
    """Return the SM90 catalog restricted to templates available on COREX."""
    from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    model = portable_triton_implementation_model()
    registry = TritonTemplateRegistry()
    from flagmega.codegen.triton.implementation import TritonImplementation
    from flagmega.ir import tensor_type
    from flagmega.ir.tir import TIRSharedWorkspaceDescriptor, TIRTransferPipelineChannel, TIRTransferPipelineContract
    qkv_pipeline_stages = config.qkv_pipeline_stages
    qkv_block_n = config.qkv_block_n
    pointer_pipeline_id = "tir.qkv_parallel_linear.packed_gemv_async_smem_pipeline"
    pointer_pipeline = TritonImplementation(
        pointer_pipeline_id, "qkv_parallel_linear", "packed_pointer_smem_pipeline",
        {"block_n": qkv_block_n, "block_k": 64, "num_stages": qkv_pipeline_stages,
         "producer_warps": 4, "producer_registers": 64,
         "consumer_warps": 16, "worker_width": 64, "compute_num_warps": 16,
         "descriptor_kind": "pointer",
         # This variant stages only the weight: its template reads the
         # activation with a plain `tl.load` inside the consumer rather than
         # through a pipeline slot, so it declares one shared workspace, not
         # two. Without this the renderer rejects it for missing an LHS stage.
         "direct_lhs": True,
         # The template walks `num_n_tiles`, so a block_n smaller than the
         # owner-local N extent is tiled rather than a mismatch. block_n is
         # tunable down to 16 against a 256-wide shard, so this is the normal
         # case here, not a tail.
         "n_tiling": True,
         # Two physical Shared slots let layer i+1 overlap layer i; the
         # source scheduler retains the lifetime drain before slot i is reused.
         "inter_stage_buffer_slots": 2},
        # Trial 80: the original contract over-specified one particular
        # site shape (reduction extent 2048, f32 outputs, lanes (4,2,8),
        # full placement ownership) and rejected every other legal
        # fused-RHS site, including the sharded decode tutorial. Keep only
        # structural requirements; _applicable's generic checks plus the
        # renderer ABI handle the rest.
        {"input_kind": "fused_rhs", "rhs_layout": "k_major",
         "required_input_dtype": "bfloat16", "required_weight_dtype": "bfloat16",
         "supported_output_dtypes": ("bfloat16", "float32"),
         "required_input_lanes": (),
         "required_weight_rank": 3,
         "required_local_rows": 1,
         "requires_matching_output_lanes": True,
         "requires_none_optional_inputs": True},
        ("async_copy", "warp_specialize"), {"transfer_pipeline": True},
        (TIRSharedWorkspaceDescriptor(
            "rhs_stage", tensor_type("bfloat16", (qkv_pipeline_stages, 4, qkv_block_n * 16)),
                                      128, matrix_compatible=False),),
        TIRTransferPipelineContract((TIRTransferPipelineChannel("weight", (1,), (0,), 16),),
                                     capacity=qkv_pipeline_stages))
    implementations = []
    for implementation in model.implementations:
        # A generic template can resolve even when its declared instructions
        # are unavailable on this device. Keep registry admission consistent
        # with normal capability-based implementation selection.
        if not capability.supports(implementation.requires):
            continue
        # Tensor-map descriptors and transfer pipelines use the CUDA TMA ABI;
        # COREX lowers these kernels through ordinary pointer loads instead.
        if implementation.facts.get("host_tensor_descriptor"):
            continue
        try:
            registry.resolve(KernelTemplateSpec(implementation.family, implementation.variant, "iluvatar", "bi_v150"))
        except CodegenError:
            continue
        implementations.append(implementation)
    if pointer_pipeline is not None:
        try:
            registry.resolve(KernelTemplateSpec(
                pointer_pipeline.family, pointer_pipeline.variant, "iluvatar", "bi_v150",
            ))
            implementations.append(pointer_pipeline)
        except CodegenError:
            pass
    supported = {value.id for value in implementations}
    preferences = {
        family: tuple(candidate for candidate in candidates if candidate in supported)
        for family, candidates in model.preferences.items()
    }
    # Keep the async pointer pipeline available for explicit experiments, but
    # do not select it by default until its full 28-layer resource contract is
    # feasible on ivcore11.  The primitive copy path is validated; the current
    # megakernel still reaches the 256-register/thread runtime boundary and
    # has not completed full 28-layer serving validation.
    # FLAGMEGA_QKV_PIPELINE=1 promotes it to the front of the qkv
    # preference order for producer/consumer experiments (Trial 80).
    if config.enable_qkv_pipeline and pointer_pipeline_id in supported:
        qkv_pref = preferences.get("qkv_parallel_linear", ())
        preferences["qkv_parallel_linear"] = (
            (pointer_pipeline_id,) + tuple(c for c in qkv_pref if c != pointer_pipeline_id))
    preferences = {family: candidates for family, candidates in preferences.items() if candidates}
    return replace(model, implementations=tuple(implementations), preferences=preferences, name="iluvatar-bi-v150/v1")
