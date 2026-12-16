# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical machine policies for Ascend 910 Triton compilation."""

from dataclasses import replace
from itertools import product

from flagmega.codegen.triton.implementation import (
    TritonImplementation, ascend_inline_f16_projection_geometry, ascend_split_k_vocab_geometry,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import tensor_type
from flagmega.ir.distributed_inference import tensor_of
from flagmega.passes.auto_distributed.realization import SameChipParameterViewReshardRealizationPolicy
from flagmega.passes.auto_distributed.reshard_cost import DistributedReshardCostModel
from flagmega.targets.ascend.capability import Ascend910Capability
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.nvidia.memory import sm90_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
from flagmega.targets.nvidia.verifier import verify_sm90_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements
from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model
from flagmega.targets.selection import CapabilitySelectionPolicy
from flagmega.targets.topology import (
    ASCEND_910C_24AIC, cost_model_from_topology, default_cooperative_placement, resolve_device_topology,
)


def _ascend_split_n_fp32_gemv_implementations():
    return tuple(
        TritonImplementation(
            id=f"tir.dense_matmul.ascend_split_n_gemv_tn{tile_n}_bk{block_k}",
            family="dense_matmul",
            variant="split_n_gemv",
            parameters={"tile_n": tile_n, "block_k": block_k, "compute_num_warps": 4},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
                "required_input_dtype": "float32",
                "required_output_dtype": "float32",
                "transpose_b": True,
                "supports_task_launch_recipe": True,
                "requires_dynamic_mesh": True,
            },
            facts={"portable_triton": True},
        )
        for tile_n, block_k in product((4, 8, 16), (256, 512))
    )


def _ascend_rounded_gemv_implementations():
    return tuple(
        TritonImplementation(
            "tir.dense_matmul.ascend_rounded_gemv" + (f"_tn{tile}" if tile > 1 else ""),
            "dense_matmul", "warp_gemv", {"tile_n": tile, "compute_num_warps": 4},
            contract={"architecture": "c220"},
        )
        for tile in (1, 2, 4, 8, 16)
    )


class AscendSelectionPolicy(CapabilitySelectionPolicy):
    def __init__(self, vector_cores: int):
        self.vector_cores = vector_cores

    def choose_default(self, module, point, candidates):
        node = module.node_map.get(point.owner)
        if node is not None and node.op == "math.matmul" and node.attrs.get("round_product"):
            width = tensor_of(node.type).shape[-1]
            if width.is_fixed:
                min_tasks = (2 * self.vector_cores + 2) // 3
                options = tuple(candidate for candidate in candidates
                                if candidate.parameters.get("variant") == "warp_gemv")
                tiled = tuple(candidate for candidate in options
                              if width.fixed_value // candidate.parameters["tile_n"] >= min_tasks)
                if tiled:
                    return max(tiled, key=lambda candidate: candidate.parameters["tile_n"]).id
                if options:
                    # Keep as many independent output tasks as the shape permits.
                    return min(options, key=lambda candidate: candidate.parameters["tile_n"]).id
        return super().choose_default(module, point, candidates)


def ascend_planar_q4_parameters(width: int, k: int, vector_cores: int) -> dict[str, object]:
    """Select N-contiguous tiles for wide projections and K-contiguous matrix tiles for tails."""
    wide_min_tasks = (2 * vector_cores + 2) // 3
    tile_n = next(
        (tile for tile in (256, 128, 64, 32)
         if width % tile == 0 and width // tile >= (wide_min_tasks if tile >= 128 else vector_cores)),
        None,
    )
    if tile_n is not None and k % 256 == 0:
        tile_k = min(256, 16384 // tile_n)
        return {
            "planar_q4_0": True,
            "planar_q4_layout": "tiled_k_major",
            "planar_q4_tile_n": tile_n,
            "planar_q4_tile_k": tile_k,
            "planar_q4_expand_scales": tile_n < 128,
        }
    tile_k = min(k & -k, 512)
    parameters = {
        "planar_q4_0": True,
        "planar_q4_layout": "matrix",
        "planar_q4_tile_k": tile_k,
    }
    if k >= 2048 and k % 1024 == 0:
        if width <= vector_cores and width % 2 == 0:
            parameters.update(planar_q4_tile_n=2, planar_q4_tile_k=min(k, 2048), planar_q4_loop_stages=2)
        elif width < 8 * vector_cores and width >= 4 * vector_cores and k >= 4096:
            parameters.update(planar_q4_tile_n=8, planar_q4_tile_k=1024, planar_q4_loop_stages=1)
        elif width % 16 == 0 and width // 16 >= wide_min_tasks:
            parameters.update(planar_q4_tile_n=16, planar_q4_loop_stages=1)
    return parameters


def _ascend_f16_projection_parameters(value_type, result_type, cores):
    from flagmega.ir import DType, DistributedType, TensorLayout

    value, output = tensor_of(value_type), tensor_of(result_type)
    if (value.rank != 2 or output.rank != 2
            or value.shape[0].value != 1 or output.shape[0].value != 1
            or value.dtype not in (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32)
            or output.dtype != DType.FLOAT32
            or any(t.layout != TensorLayout() for t in (value, output))
            or any(isinstance(t, DistributedType) and t.placement.physical_level_size("b") != 1
                   for t in (value_type, result_type))):
        return {}
    k, n = value.shape[1].fixed_value, output.shape[1].fixed_value
    if not 1024 <= k <= 8192 or k & (k - 1):
        return {}
    tile = next((tile for tile in (256, 64) if n % tile == 0 and n // tile >= (2 * cores + 2) // 3), None)
    if tile is None:
        return {}
    # Keep one 16 KiB FP16 code load within the vector core's UB budget.
    return {
        "planar_q4_layout": "tiled_transposed_f16_codes",
        "planar_q4_tile_n": tile,
        "planar_q4_tile_k": (512 // tile) * 32,
        "planar_q4_expand_scales": False,
        "planar_q4_loop_stages": 1,
        "ascend_enable_ubuf_saving": True,
    }


def _routed_bank_implementation(family, tile_n, blk_blocks, *, hoist_x=False, num_stages=1, planar=False,
                                buffered=False, weighted_routes=False):
    variant = "q4_0_planar" if planar else "q4_0_persistent"
    identifier = f"tir.{family}.{variant}"
    if buffered:
        identifier += "_buffered"
    return TritonImplementation(
        identifier, family, variant,
        {"tile_n": tile_n, "blk_blocks": blk_blocks, "hoist_x": hoist_x,
         "compute_num_warps": 1, "persistent_grid": True, "num_stages": num_stages,
         **({"weighted_routes": True} if weighted_routes else {}),
         **({"planar_q4_0": True} if planar else {}),
         **({"ascend_num_stages": num_stages} if buffered else {})},
        {"architecture": "c220", "weight_encoding": "Q4_0",
         "k_alignment": blk_blocks * 32 if buffered else 32, "masked_rows": True},
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip"},
    )


def _scheduled_routed_bank(implementation, tile_n, blk_blocks, stages, schedule, *, fp16=False):
    return replace(
        implementation, id=f"{implementation.id}_{schedule}" + ("_f16" if fp16 else ""),
        parameters={
            **implementation.parameters, "tile_n": tile_n, "blk_blocks": blk_blocks,
            "planar_q4_0_tile_n": tile_n, "num_stages": stages, "ascend_num_stages": stages,
            "routed_schedule": schedule, "planar_q4_0_fp16_codes": fp16,
        },
        contract={**implementation.contract, "k_alignment": blk_blocks * 32, "masked_rows": False},
    )


def ascend_triton_implementation_model(capability: Ascend910Capability):
    model = portable_triton_implementation_model()
    split_n_gemv = _ascend_split_n_fp32_gemv_implementations()
    use_weighted_routes = capability.vector_core_num == 2 * ASCEND_910C_24AIC.sm_count
    buffered_routed = (
        _routed_bank_implementation("routed_bank_gate_up", 8, 32, planar=True, buffered=True,
                                    hoist_x=True, num_stages=2),
        _routed_bank_implementation("routed_bank_down", 32 if use_weighted_routes else 64, 8,
                                    planar=True, buffered=True, hoist_x=True, num_stages=2,
                                    weighted_routes=use_weighted_routes),
    )
    # Both c220 routed projections use 64 rows and 8 Q4_0 groups.
    # The replay medians favored one stage for gate/up and two for down.
    tiled_routed = tuple(
        replace(implementation, id=f"{implementation.id}_kmajor",
                parameters={**implementation.parameters, "tile_n": 64, "blk_blocks": 8,
                            "planar_q4_0_tile_n": 64, "num_stages": stages, "ascend_num_stages": stages},
                contract={**implementation.contract, "k_alignment": 256, "masked_rows": False})
        for implementation, stages in zip(buffered_routed, (1, 2), strict=True)
        if use_weighted_routes
    )
    scheduled_routed = (
        _scheduled_routed_bank(buffered_routed[0], 256, 2, 1, "split_k"),
        _scheduled_routed_bank(buffered_routed[0], 256, 2, 1, "split_k", fp16=True),
        _scheduled_routed_bank(buffered_routed[1], 128, 4, 1, "per_route"),
    )
    routed = (
        *scheduled_routed,
        *tiled_routed,
        *buffered_routed,
        _routed_bank_implementation("routed_bank_gate_up", 8, 32, planar=True),
        _routed_bank_implementation("routed_bank_down", 32, 8, planar=True),
        _routed_bank_implementation("routed_bank_gate_up", 32, 4, hoist_x=True),
        _routed_bank_implementation("routed_bank_down", 16, 8, num_stages=2),
    )
    shared = tuple(
        TritonImplementation(
            f"tir.{family}.q4_0_planar", family, "q4_0_planar",
            {"planar_q4_0": True, "vector_cores": capability.vector_core_num, "compute_num_warps": 4,
             **({"inject_ctas": capability.vector_core_num} if family == "gated_residual_inject" else {})},
            {"weight_encoding": "Q4_0"},
        )
        for family in ("swiglu_block_scaled_matmul", "gated_residual_inject")
    )
    routing = tuple(
        TritonImplementation(
            f"tir.staged_routing.vector_topk{tile}", "staged_routing", "vector_topk",
            {"elements_per_program": tile}, {"indexing": "local", "single_row_softmax": True},
        )
        for tile in (128, 256, 512)
    ) + (
        TritonImplementation(
            "tir.staged_routing.ascend_router_topk", "staged_routing", "router_topk",
            {"elements_per_program": 256, "router_tile_n": 8, "router_block_k": 512, "router_k": 2048},
            {"indexing": "local", "fused_projection": True},
        ),
    )
    local = (
        TritonImplementation("tir.hyper_inject.ascend_tiles", "hyper_inject", "ascend_tiles",
                             {"elements_per_program": 256}),
        TritonImplementation("tir.hc_pre_collapse.ascend_tiles", "hc_pre_collapse", "local",
                             {"elements_per_program": 128}, contract={"cap_vector_tasks": True},
                             facts={"internal_grid_barriers": 0, "launch_geometry": {"num_warps": (4,)}}),
        *(TritonImplementation(
            f"tir.{variant}.c220", family, variant,
            {"elements_per_program": 16, "vector_cores": capability.vector_core_num,
             "ascend_num_stages": 1, "ascend_multibuffer": variant == "norm_down_gate"},
            facts={"internal_grid_barriers": 0, "launch_geometry": {"num_warps": (4,)}},
        ) for family, variant in (("hc_pre_norm", "norm_down_gate"), ("hc_pre_collapse", "up_collapse"))),
        *routing,
        TritonImplementation("tir.block_fp8.ascend_simt", "block_fp8", "simt", {"tile_n": 4},
                             contract={"weight_storage": "gguf"}),
        TritonImplementation("tir.block_fp8.ascend_small_block", "block_fp8", "simt", {"tile_n": 32},
                             contract={"weight_storage": "gguf", "weight_encodings": ("Q4_0", "Q8_0")}),
        TritonImplementation("tir.block_fp8.ascend_wide_proj", "block_fp8", "simt",
                             {"tile_n": 16, "wide_schedule": "proj", "persistent_ascend": True,
                              "hc_epilogue_fusion": True},
                             contract={"weight_storage": "gguf", "weight_encodings": ("Q4_0", "Q8_0"), "max_output_width": 65535}),
        *_ascend_rounded_gemv_implementations(),
        TritonImplementation("tir.greedy_sample.local_argmax", "greedy_sample", "distributed_argmax",
                             {"vocab_tile": 1024, "single_owner": True},
                             {"tie_break": "lowest_index", "single_owner": True}),
        TritonImplementation(
            "tir.greedy_sample.ascend_two_phase_greedy_argmax", "greedy_sample", "distributed_argmax",
            {"vocab_tile": 4096, "single_owner": True},
            {"tie_break": "lowest_index", "single_owner": True, "ascend_two_phase": True},
        ),
        TritonImplementation("tir.update_paged_attention_kv_cache.decode_local",
                             "update_paged_attention_kv_cache", "decode_local", {"elements_per_program": 256},
                             {"mode": "decode", "single_owner_ordinary": True}),
        TritonImplementation("tir.gdn_convolution.local", "gdn_convolution", "persistent", {"tile_channels": 128}),
        TritonImplementation("tir.gdn_convolution.ascend_contiguous", "gdn_convolution", "contiguous",
                             {"tile_channels": 128}),
        TritonImplementation("tir.gdn_recurrent.local", "gdn_recurrent", "persistent",
                             {"tile_state": (128, 4), "projection_tile": 128}),
        *(TritonImplementation(f"tir.gdn_recurrent.ascend_contiguous{suffix}", "gdn_recurrent", "contiguous",
                              {"tile_state": (128, tile), "projection_tile": 1024, "num_stages": stages})
          for suffix, tile, stages in (
              ("_s2", 32, 2), ("_v64_s2", 64, 2), ("", 32, 1), ("_v64", 64, 1), ("_v128", 128, 1),
          )),
        *(TritonImplementation(
            f"tir.gdn_recurrent.ascend_split_v{suffix}", "gdn_recurrent", "contiguous",
            {"tile_state": (128, 128), "projection_tile": 1024, "num_stages": 1,
             "gdn_split_v": True, "gdn_q4_gates": True, "gdn_prepare_heads": prepare},
        ) for suffix, prepare in (("", False), ("_prepare", True))),
        # Prefer the fused Q4_0 gate path. Split-V remains selectable where
        # avoiding duplicated state or projection work pays for extra launches.
        TritonImplementation(
            "tir.gdn_recurrent.ascend_q4_gates", "gdn_recurrent", "contiguous",
            {"tile_state": (128, 128), "projection_tile": 1024, "num_stages": 1, "gdn_q4_gates": True},
        ),
        TritonImplementation("tir.qsa_indexer.decode_phased", "qsa_indexer", "decode_phased",
                             {"groups_per_tile": 16, "score_tasks": capability.vector_core_num,
                              "compute_num_warps": 4}, {"mode": "decode", "single_owner_ordinary": True},
                             facts={"phased_qsa": True, "internal_grid_barriers": 0}),
        TritonImplementation("tir.rms_norm_rope.decode", "rms_norm_rope", "decode",
                             {"num_warps": 4, "vector_cores": capability.vector_core_num}, {"mode": "decode"},
                             facts={"whole_head_cta": True, "internal_grid_barriers": 0}),
        TritonImplementation("tir.dsa_paged_attention.gqa_split_kv", "dsa_paged_attention", "gqa_split_kv",
                             {"decode_schedule": "gqa_split_kv", "split_tile": 64, "q_group_max": 8,
                              "d_chunk": 128, "partial_warps": 4, "num_warps": 4,
                              "cube_cores": capability.cube_core_num, "ascend_cube_tile": 64,
                              "ascend_attention_options": {
                                  "enable_ubuf_saving": True, "enable_hivm_auto_cv_balance": True,
                                  "set_workspace_multibuffer": 2, "multibuffer": False, "num_stages": 2,
                              }}, {"mode": "decode"},
                             facts={"whole_head_cta": True, "phased_whole_head": True,
                                    "internal_grid_barriers": 0}),
        TritonImplementation(
            "tir.block_fp8.ascend_vocab_gemv", "block_fp8", "simt",
            {"tile_n": 16, "wide_schedule": "vocab", "ascend_num_stages": 2, "persistent_ascend": True},
            contract={"weight_encodings": ("Q4_0", "Q8_0"), "min_output_width": 65536},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_planar_q4_0_gemv", "block_fp8", "simt",
            {"tile_n": 64, "tile_k": 256, "wide_schedule": "vocab", "planar_q4_0": True,
             "ascend_num_stages": 1, "persistent_ascend": True},
            contract={"weight_encodings": ("Q4_0",), "min_output_width": 65536},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_tiled_planar_q4_0_gemv", "block_fp8", "simt",
            {"tile_n": 512, "tile_k": 32, "wide_schedule": "vocab", "planar_q4_0": True,
             "ascend_num_stages": 2, "persistent_ascend": True, "planar_q4_0_tail_n": 64},
            contract={"weight_encodings": ("Q4_0",), "min_output_width": 65536,
                      "weight_layout": "tiled_transposed"},
        ),
        TritonImplementation(
            "tir.block_fp8.ascend_split_k_planar_q4_0_gemv", "block_fp8", "simt",
            {"tile_n": 512, "tile_k": 32, "wide_schedule": "vocab", "planar_q4_0": True,
             "ascend_num_stages": 1, "persistent_ascend": True, "planar_q4_0_split_k": True},
            contract={"weight_encodings": ("Q4_0",), "min_output_width": 65536,
                      "weight_layout": "tiled_transposed_f16_codes"},
        ),
    )
    implementations = (*routed, *shared, *local, *split_n_gemv, *(
        impl for impl in model.implementations
        if capability.supports(impl.requires)
        and not impl.facts.get("host_tensor_descriptor")
        and not impl.facts.get("requires_tle_gpu")
    ))
    active_ids = {impl.id for impl in implementations}
    preferences = {}
    for family, candidates in model.preferences.items():
        active = tuple(candidate for candidate in candidates if candidate in active_ids)
        if active:
            preferences[family] = active
    for impl in (*reversed(routed), *local):
        preferences[impl.family] = (impl.id, *preferences.get(impl.family, ()))
    # Order by median device time in the c220 FP32 GEMV sweep.
    preferences["dense_matmul"] = (
        "tir.dense_matmul.ascend_split_n_gemv_tn8_bk512",
        "tir.dense_matmul.ascend_split_n_gemv_tn8_bk256",
        "tir.dense_matmul.ascend_split_n_gemv_tn16_bk512",
        "tir.dense_matmul.ascend_split_n_gemv_tn16_bk256",
        "tir.dense_matmul.ascend_split_n_gemv_tn4_bk512",
        "tir.dense_matmul.ascend_split_n_gemv_tn4_bk256",
        *preferences["dense_matmul"],
    )
    return replace(model, name="ascend-c220/v1", implementations=implementations, preferences=preferences)


class Ascend910Machine:
    name = "ascend-910"
    policy_version = "ascend-910-machine/v1"
    codegen_platform = "ascend"
    codegen_architecture = "c220"

    def __init__(self, capability=None, *, topology=None, implementation_model=None) -> None:
        self.topology = resolve_device_topology(topology, default=ASCEND_910C_24AIC, expected_platform="ascend")
        if capability is None:
            capability = Ascend910Capability()
        count = self.topology.sm_count
        if capability.cube_core_num != count:
            capability = replace(capability, cube_core_num=count, vector_core_num=2 * count)
        self.capability = capability
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(default_cooperative_placement(self.topology),),
            vector_lane_bytes=16, vector_max_axes=1, packing_vector_bytes=16, packing_k_pack=2,
        )

    def triton_implementation_model(self, supplied=None):
        return supplied or self._implementation_model or ascend_triton_implementation_model(self.capability)

    def bufferization_options(self):
        return sm90_bufferization_options(self.capability)

    def memory_synchronization_protocol(self, module):
        return None

    def distributed_operation_cost_model(self):
        return cost_model_from_topology(self.topology)

    def distributed_reshard_realization_policy(self) -> SameChipParameterViewReshardRealizationPolicy:
        return SameChipParameterViewReshardRealizationPolicy()

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def selection_policy(self, options):
        return AscendSelectionPolicy(self.capability.vector_core_num)

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        annotated = attach_workspace_requirements(node, candidates, module, mesh_hierarchy=mesh_hierarchy,
                                                 topology=self.topology)
        result = []
        for candidate in annotated:
            if node.op == "nn.swiglu_block_scaled_matmul" and "swiglu_splits" in candidate.parameters:
                n = tensor_of(node.type).shape[1].fixed_value
                partials = {
                    "name": "swiglu_partials",
                    "type": tensor_type("float32", (2, candidate.parameters["swiglu_splits"], n)),
                    "memory_space": "workspace", "alignment": 256, "lifetime": "invocation",
                }
                candidate = replace(candidate, parameters={**candidate.parameters, "workspaces": (partials,)})
            if candidate.parameters.get("wide_schedule") == "proj":
                params = dict(candidate.parameters)
                if params.get("planar_q4_0") and node.op == "math.block_scaled_matmul":
                    value_type = module.node_map[node.inputs[0]].type
                    cores = self.capability.vector_core_num
                    f16 = _ascend_f16_projection_parameters(
                        value_type, node.type, cores,
                    )
                    gates = [
                        user for user in module.nodes
                        if user.op == "nn.hc_pre_down_gate" and user.inputs[0] == node.id
                    ] if f16 else []
                    if f16 and not any(
                        gate.attrs["up_rank"] % f16["planar_q4_tile_n"] for gate in gates
                    ):
                        params.update(f16)
                        n = tensor_of(node.type).shape[1].fixed_value
                        k = tensor_of(value_type).shape[1].fixed_value
                        geometry = None if gates else ascend_inline_f16_projection_geometry(n, k, cores)
                        if geometry is not None:
                            tile, splits = geometry
                            params.update(
                                planar_q4_tile_n=tile, planar_q4_tile_k=32, planar_q4_inline_splits=splits,
                                planar_q4_loop_stages=1 if splits == 3 else 2,
                                ascend_enable_ubuf_saving=False,
                                workspaces=({
                                    "name": "partials", "type": tensor_type("float32", (n // tile, splits, tile)),
                                    "memory_space": "workspace", "alignment": 256, "lifetime": "invocation",
                                },),
                            )
                params["ascend_num_stages"] = params.get("planar_q4_loop_stages") or 2
                candidate = replace(candidate, parameters=params)
            if candidate.parameters.get("variant") == "warp_gemv":
                tile = candidate.parameters["tile_n"]
                width = tensor_of(node.type).shape[-1]
                if tile > 1 and (not width.is_fixed or width.fixed_value % tile):
                    continue
            if candidate.parameters.get("variant") == "router_topk":
                size = candidate.parameters["elements_per_program"]
                workspaces = (
                    {"name": "router_logits", "type": tensor_type("float32", (1, size))},
                    {"name": "router_flags", "type": tensor_type("int32", (size,)), "lifetime": "persistent_zeroed"},
                )
                candidate = replace(candidate, parameters={**candidate.parameters, "workspaces": workspaces})
            splits = candidate.parameters.get("routed_k_splits", 1)
            route_groups = candidate.parameters.get("routed_route_groups", 1)
            if splits * route_groups > 1:
                output = tensor_of(node.type)
                rows = output.shape[1].fixed_value
                if node.op == "nn.routed_bank_gate_up":
                    shape = (2, splits, output.shape[0].fixed_value, rows)
                else:
                    tile = candidate.parameters["tile_n"]
                    shape = (rows // tile, route_groups, tile)
                partials = {
                    "name": "routed_partials", "type": tensor_type("float32", shape),
                    "memory_space": "workspace", "alignment": 256, "lifetime": "invocation",
                }
                candidate = replace(candidate, parameters={**candidate.parameters, "workspaces": (partials,)})
            if candidate.parameters.get("planar_q4_0_split_k"):
                k = tensor_of(module.node_map[node.inputs[0]].type).shape[1].fixed_value
                n = tensor_of(node.type).shape[1].fixed_value
                tile = candidate.parameters["tile_n"]
                cores = self.capability.vector_core_num
                _, tail, splits = ascend_split_k_vocab_geometry(n, k, tile, cores)
                shapes = {"activation_coefficients": (k + k // 32,)}
                if tail:
                    shapes["tail_partials"] = (tail, splits, tile)
                requirements = tuple({
                    "name": name, "type": tensor_type("float32", shape), "memory_space": "workspace",
                    "alignment": 256, "lifetime": "invocation",
                } for name, shape in shapes.items())
                candidate = replace(candidate, parameters={
                    **candidate.parameters, "ascend_vector_cores": cores, "workspaces": requirements,
                })
            if node.op == "nn.gdn_recurrent_core" and candidate.parameters.get("gdn_split_v"):
                params = candidate.parameters
                heads = node.attrs["num_value_heads"]
                value_dim = node.attrs["value_head_dim"]
                shapes = {"split_core": (heads, 1 << (value_dim - 1).bit_length())}
                if params["gdn_prepare_heads"]:
                    key_dim = node.attrs["key_head_dim"]
                    shapes.update(head_gates=(2, heads),
                                  head_qk=(2, heads, 1 << (key_dim - 1).bit_length()))
                requirements = tuple({
                    "name": name, "type": tensor_type("float32", shape), "alignment": 256,
                    "memory_space": "workspace", "lifetime": "invocation",
                } for name, shape in shapes.items())
                candidate = replace(candidate, parameters={**params, "workspaces": requirements})
            result.append(candidate)
        return tuple(result)

    def plan_launch(self, module, kernel_nodes):
        return {"num_warps": 32}

    def plan_codegen_package(self, module, kernel_nodes, options):
        return sm90_codegen_package_plan(module, kernel_nodes, self.capability, options)

    def verify(self, module, *, target_name, target_backend, policy_version, target_options, implementation_model):
        if module.stage in {
            "selected_tir", "canonicalized_tir", "microkernel_candidates", "selected_microkernels",
            "packaged_tir", "memory_placed_tir", "allocated_tir", "scheduled_tir", "synchronized_tir", "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend, "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name)) for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"Ascend backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage,
                )
        verify_sm90_module(
            module, self.capability, target_name=target_name, policy_version=policy_version,
            target_options=target_options, implementation_model=implementation_model,
        )
