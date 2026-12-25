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
    from flagmega.codegen.triton.candidates.recurrent.ple import ple_prefill_implementations

    prefill = tuple(
        TritonImplementation(
            f"tir.{family}.corex_prefill", family, "bi_v150_prefill", {"num_warps": warps, **params},
            {"mode": "prefill", "prefill_op": f"nn.{family}"},
            facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0, "independent_prefill": True},
        )
        for family, warps, params in (
            ("qsa_indexer", 4, {"groups_per_tile": 2}),
            ("dsa_paged_attention", 4, {"decode_schedule": "simt"}),
            ("rotary_embedding", 4, {"elements_per_program": 128}),
            ("rms_norm_rope", 4, {}),
        )
    )
    gdn_tiles = tuple(
        replace(impl, id=f"tir.{family}.corex_tiles", requires=(),
                parameters={**impl.parameters, "corex_gdn_tiles": True},
                facts={**impl.facts, "internal_grid_barriers": 0, "required_codegen_backend": "triton"})
        for family in ("gdn_convolution", "gdn_recurrent")
        for impl in (model.implementation(f"tir.{family}.persistent"),)
    )
    qsa_decode_phased = TritonImplementation(
        "tir.qsa_indexer.decode_phased",
        "qsa_indexer",
        "decode_phased",
        {"groups_per_tile": 2, "score_tasks": 64, "compute_num_warps": 4},
        {"mode": "decode", "single_owner_ordinary": True},
        requires=(),
        facts={
            "internal_grid_barriers": 0,
            "phased_qsa": True,
            "required_codegen_backend": "triton",
        },
    )
    dsa_decode_phased = TritonImplementation(
        "tir.dsa_paged_attention.corex_decode_phased",
        "dsa_paged_attention",
        "bi_v150_decode_phased",
        {
            "token_tile": 64,
            "d_chunk": 128,
            "compute_num_warps": 4,
            "decode_schedule": "corex_decode_phased",
        },
        {"mode": "decode", "corex_g32_decode": True},
        requires=(),
        facts={
            "internal_grid_barriers": 0,
            "phased_dsa_corex": True,
            "required_codegen_backend": "triton",
        },
    )
    packed_gemv_tn64 = model.implementation("tir.dense_matmul.packed_k_major_gemv_tn64_bk256")
    packed_gemv_tn8_bk256 = (
        (
            replace(
                packed_gemv_tn64,
                id="tir.dense_matmul.packed_k_major_gemv_tn8_bk256",
                parameters={**packed_gemv_tn64.parameters, "block_k": 256, "tile_n": 8},
            ),
        )
        if packed_gemv_tn64 is not None
        else ()
    )
    for implementation in (
        *model.implementations,
        *ple_prefill_implementations("bi_v150"),
        *prefill,
        *gdn_tiles,
        qsa_decode_phased,
        dsa_decode_phased,
        *packed_gemv_tn8_bk256,
    ):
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
    if qsa_decode_phased.id in supported:
        qsa_pref = preferences.get("qsa_indexer", ())
        preferences["qsa_indexer"] = (
            (qsa_decode_phased.id,) + tuple(c for c in qsa_pref if c != qsa_decode_phased.id)
        )
    if packed_gemv_tn8_bk256 and packed_gemv_tn8_bk256[0].id in supported:
        tn8_id = packed_gemv_tn8_bk256[0].id
        dense_pref = preferences.get("dense_matmul", ())
        preferences["dense_matmul"] = (
            tuple(c for c in dense_pref if c != tn8_id) + (tn8_id,)
        )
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
