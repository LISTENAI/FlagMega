# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Composable stage registry and built-in FlagMega pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from flagmega.abi.package.package_plan import selected_kernel_nodes
from flagmega.contracts.codegen import CodegenBackend
from flagmega.contracts.target import Target
from flagmega.errors import StageError
from flagmega.ir import IRModule, ProvenanceRecord, verify_module
from flagmega.passes.core.constants import (
    ConstantCSEPass,
    ConstantPhase,
    FreezeConstantIslandsPass,
    constant_phase,
    freeze_constant_islands,
    thaw_constant_islands,
)
from flagmega.passes.core.g3_adapter_inventory import check_g3_adapters
from flagmega.passes.core.shape_bucket import bind_shape_buckets
from flagmega.passes.core.target_independent import decompose_complex_ops
from flagmega.passes.distributed.policy import lower_vectorization_contracts
from flagmega.passes.distributed.search.independent_task_domain import (
    apply_independent_task_domains,
    prepare_ordinary_decode,
)
from flagmega.passes.functions import (
    hoist_call_invariant_expressions,
    lift_constant_parameter_expressions,
    post_function_boundary_pack_propagation,
    propagate_function_boundary_layouts,
    propagate_post_auto_distributed_function_boundary_layouts,
    remove_unused_functions,
    sink_norm_stats_boxing_across_function_boundaries,
    thread_norm_stats_across_function_boundaries,
)
from flagmega.passes.functions.form_function_add_norm_stats import form_add_norm_stats
from flagmega.passes.graph.matmul.combine_packed_qkv import (
    fold_materialized_packed_qkv_parallel_linear_combine,
    lower_packed_qkv_parallel_linear_combine,
)
from flagmega.passes.graph.moe.form_dense_routing import form_dense_routing
from flagmega.passes.graph.norm.form_norm_stats import (
    finalize_norm_stats_bindings,
    fuse_norm_stats_apply,
    lower_add_norm_stats,
)
from flagmega.passes.graph.recurrent.form_parallel_ple import form_parallel_ple, mark_parallel_ple_domains
from flagmega.passes.graph.residual.form_hyper_inject import hoist_gated_projection_gates
from flagmega.passes.tir.fusion.fuse_attention_gate import fuse_attention_gate
from flagmega.passes.tir.fusion.fuse_bank_qkv_weights import fuse_bank_qkv_weights
from flagmega.passes.tir.fusion.fuse_distributed_ops import fuse_distributed_ops
from flagmega.passes.tir.lowering.canonicalize_packed_qkv_weights import canonicalize_packed_qkv_weights
from flagmega.passes.tir.lowering.lower_tensor_subspans import lower_tensor_subspans
from flagmega.passes.tir.lowering.lower_transfer_pipeline_regions import lower_transfer_pipeline_regions
from flagmega.passes.tir.lowering.lower_tuple_boxing import lower_tuple_boxing
from flagmega.passes.tir.lowering.materialize_execution_functions import materialize_execution_functions
from flagmega.rules import DataflowRewriter
from flagmega.rules.neutral import auto_packing_neutral_rules

StageTransform = Callable[..., IRModule]


@dataclass(frozen=True)
class Stage:
    name: str
    input_stage: str
    output_stage: str
    transform: StageTransform
    output_dialect: str | None = None
    selection_point: bool = False
    compatible_input_stages: frozenset[str] = frozenset()
    target_extension: bool = False
    adapter_checkpoint: str | None = None
    backend_transform: Callable[[IRModule, Target, CodegenBackend], IRModule] | None = None

    def accepts(self, module_stage: str) -> bool:
        return module_stage == self.input_stage or module_stage in self.compatible_input_stages

    def run(
        self, module: IRModule, target: Target, *, require_adapter_free: bool = False,
        codegen_backend: CodegenBackend | None = None, transform_options=None,
    ) -> IRModule:
        verify_module(module)
        if not self.accepts(module.stage):
            accepted = sorted({self.input_stage, *self.compatible_input_stages})
            raise StageError(
                f"Stage {self.name!r} requires one of {accepted}, got {module.stage!r}.",
                stage=module.stage,
            )
        parent_hash = module.semantic_hash
        result = (
            self.backend_transform(module, target, codegen_backend)
            if self.backend_transform is not None and codegen_backend is not None
            else self.transform(module, target, **(transform_options or {}))
        )
        result = replace(
            result,
            stage=self.output_stage,
            dialect=self.output_dialect or result.dialect,
            provenance=result.provenance +
            (ProvenanceRecord(self.output_stage, parent_hash, f"flagmega.stage:{self.name}"), ),
        )
        verify_module(result, expected_stage=self.output_stage)
        target.verify(result)
        if require_adapter_free and self.adapter_checkpoint is not None:
            check_g3_adapters(result, checkpoint=self.adapter_checkpoint)
        return result


_STAGE_ALIASES = {
    "form-qkv-rope-with-cache": "decompose-gdn",
    "fuse-gather-reduce-add-norm-apply": "fuse-distributed-ops",
    "fuse-gather-reduce-norm-apply": "fuse-distributed-ops",
    "select-tir-variants": "propose-tir",
}


class StageRegistry:
    """Named stages and the historical aliases accepted by the CLI."""

    def __init__(self, stages=(), *, aliases=None):
        self._stages: dict[str, Stage] = {}
        self._aliases = dict(aliases or {})
        for stage in stages:
            self.register(stage)

    def register(self, stage: Stage) -> None:
        if stage.name in self._stages or stage.name in self._aliases:
            raise ValueError(f"Stage {stage.name!r} is already registered.")
        self._stages[stage.name] = stage

    def get(self, name: str) -> Stage:
        try:
            return self._stages[self._aliases.get(name, name)]
        except KeyError as error:
            raise StageError(f"Unknown FlagMega stage {name!r}; available: {sorted(self._stages)}") from error

    def names(self) -> tuple[str, ...]:
        return tuple(sorted({*self._stages, *self._aliases}))

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages.values())

    def copy(self) -> StageRegistry:
        return StageRegistry(self._stages.values(), aliases=self._aliases)


builtin_stages = StageRegistry(aliases=_STAGE_ALIASES)
register_stage = builtin_stages.register
get_stage = builtin_stages.get
stage_names = builtin_stages.names


def next_stage(module_stage: str) -> Stage | None:
    exact = [
        stage for stage in builtin_stages.stages if stage.input_stage == module_stage and not stage.target_extension
    ]
    matches = exact or [
        stage for stage in builtin_stages.stages if stage.accepts(module_stage) and not stage.target_extension
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise StageError(f"Stage {module_stage!r} has ambiguous successors: {[value.name for value in matches]}.")
    return matches[0]


def apply_target_hook(target: Target, hook: str, module: IRModule, *args, **kwargs) -> IRModule:
    transform = getattr(target, hook, None)
    return module if transform is None else transform(module, *args, **kwargs)


def run_extension_stage(target: Target, name: str, module: IRModule) -> IRModule:
    run = getattr(target, "run_extension_stage", None)
    return module if run is None else run(name, module)


def _propose_distribution(module: IRModule, target: Target, **options) -> IRModule:
    # Direct stage invocation may resume an older ``stats_combined`` Python
    # checkpoint. The grouped pipeline exposes removal and constant outlining
    # separately; direct stage calls need the same search preparation.
    return target.propose_distribution(_prepare_distribution(module, target), **options)


def _auto_distribute(module: IRModule, target: Target, **options) -> IRModule:
    if module.stage == "distribution_candidates":
        return target.apply_distribution(module, **options)
    return target.auto_distribute(_prepare_distribution(module, target), **options)


def _prepare_distribution(module: IRModule, target: Target) -> IRModule:
    module = apply_target_hook(target, "prepare_distribution_domains", module)
    return apply_independent_task_domains(_pre_distribution_freeze(module, target), target)


def _form_dsa_attention(module: IRModule, target: Target) -> IRModule:
    return run_extension_stage(target, "form-dsa-attention", module)


def _lower_vectorization_contracts(module: IRModule, _target: Target) -> IRModule:
    return lower_vectorization_contracts(module)


def _propose_vectorization(module: IRModule, target: Target) -> IRModule:
    module = apply_target_hook(target, "prepare_pre_vectorize", module)
    return target.propose_vectorization(prepare_ordinary_decode(module, target))


def _apply_vectorization(module: IRModule, target: Target) -> IRModule:
    # E-graph extraction emits the gate near its consumer. Restore the order
    # established during hyper-inject formation before scheduling programs.
    return hoist_gated_projection_gates(target.apply_vectorization(module))


def _propose_packing(module: IRModule, target: Target) -> IRModule:
    return target.propose_packing(module)


def _apply_packing(module: IRModule, target: Target) -> IRModule:
    packed = target.apply_packing(module)
    return DataflowRewriter(auto_packing_neutral_rules()).rewrite(packed)


def _decompose_paged_attention(module: IRModule, target: Target) -> IRModule:
    return run_extension_stage(target, "decompose-paged-attention", module)


def _propose_tir(module: IRModule, target: Target) -> IRModule:
    module = apply_target_hook(target, "prepare_pre_tir_proposal", lower_tuple_boxing(module))
    return target.propose_tir(hoist_gated_projection_gates(module))


def _lower_to_tir(module: IRModule, target: Target) -> IRModule:
    return target.lower_to_tir(module)


def _canonicalize_packed_qkv_weights(module: IRModule, target: Target) -> IRModule:
    module = fuse_bank_qkv_weights(canonicalize_packed_qkv_weights(module))
    return apply_target_hook(target, "canonicalize_tir_weights", module)


def _propose_microkernels(module: IRModule, target: Target) -> IRModule:
    # Direct canonical-TIR resumes perform the same pre-selection planning as
    # the named pipeline stages. Neither operation consults selection records.
    return target.propose_microkernels(lower_tensor_subspans(target.plan_storage_alignments(module)))


def _select_microkernels(module: IRModule, target: Target) -> IRModule:
    return apply_target_hook(target, "canonicalize_tir_weights", target.select_microkernels(module), final=True)


def _finalize_tir_package(
    module: IRModule, target: Target, backend: CodegenBackend | None = None,
) -> IRModule:
    kernels = selected_kernel_nodes(module)
    module = (
        apply_target_hook(target, "plan_execution_programs", module, kernels)
        if backend is None else backend.plan_package(module, target, kernels)
    )
    launch_contract = {
        **dict(module.metadata.get("launch_contract", {})),
        **target.plan_launch(module, kernels),
    }
    with_launch = replace(
        module,
        metadata={
            **dict(module.metadata),
            "launch_contract": launch_contract,
        },
    )
    package_plan = target.plan_codegen_package(with_launch, kernels)
    return replace(
        with_launch,
        metadata={
            **dict(with_launch.metadata),
            "codegen_package_plan": package_plan,
        },
    )


def _constant_cse(module: IRModule, target: Target) -> IRModule:
    return ConstantCSEPass().run(apply_target_hook(target, "prepare_constant_cse", module))


def _freeze_constants(module: IRModule, _target: Target, *, preserve_sharded_views: bool = False) -> IRModule:
    return FreezeConstantIslandsPass().run(module, preserve_sharded_views=preserve_sharded_views)


def _pre_distribution_freeze(module: IRModule, target: Target) -> IRModule:
    if constant_phase(module) == ConstantPhase.FROZEN:
        return verify_module(module)
    return freeze_constant_islands(apply_target_hook(target, "prepare_pre_vectorize", remove_unused_functions(module)))


def _post_distribution_thaw(module: IRModule, _target: Target) -> IRModule:
    # Older distributed checkpoints already contain ordinary constant IR.
    if constant_phase(module) == ConstantPhase.OPEN:
        return module
    return thaw_constant_islands(module)


def _bufferize(module: IRModule, target: Target, **options) -> IRModule:
    return target.bufferize(module, **options)


def _plan_function_memory(module: IRModule, target: Target) -> IRModule:
    return target.plan_function_memory(module)


def _plan_memory_synchronization(module: IRModule, target: Target) -> IRModule:
    return target.plan_memory_synchronization(module)


def _materialize_execution_functions(module: IRModule, _target: Target) -> IRModule:
    return materialize_execution_functions(module)


def _lower_transfer_pipeline_regions(module: IRModule, _target: Target) -> IRModule:
    return lower_transfer_pipeline_regions(module)


register_stage(
    Stage(
        "decompose-gdn",
        "shape_buckets_bound",
        "decomposed",
        lambda module, target: decompose_complex_ops(
            module,
            interleaved_projection=getattr(getattr(target, "machine", None), "forms_interleaved_projection", True),
            rms_norm_rope=getattr(getattr(target, "machine", None), "supports_rms_norm_rope", True),
        ),
        compatible_input_stages=frozenset(
            {"imported", "canonical", "egraph_candidates", "extracted", "normalization_decomposed"}
        ),
    )
)

register_stage(Stage(
    "form-dense-routing", "decomposed", "dense_routing_formed",
    lambda module, target: form_dense_routing(module, prefill_router=getattr(target, "symbolic_prefill", False)),
))

register_stage(Stage(
    "form-parallel-ple", "dense_routing_formed", "dense_routing_formed",
    lambda module, target: (
        mark_parallel_ple_domains(
            form_parallel_ple(module, prefill=getattr(target, "symbolic_prefill", False)),
        )
        if getattr(getattr(target, "machine", None), "forms_parallel_ple", True)
        else module
    ),
    target_extension=True,
))

def _fuse_routed_expert_banks(module: IRModule, target: Target) -> IRModule:
    return run_extension_stage(target, "fuse-routed-expert-banks", module)


register_stage(Stage(
    "fuse-routed-expert-banks", "dense_routing_formed", "routed_expert_banks_fused",
    _fuse_routed_expert_banks,
    compatible_input_stages=frozenset({
        "decomposed", "iq4_q8_prepared", "hyper_inject_formed", "dsa_attention_formed",
        "interleaved_projection_formed", "dense_linear_formed",
    }),
    target_extension=True,
))


def _fuse_shared_expert_and_inject(module: IRModule, target: Target) -> IRModule:
    return run_extension_stage(target, "fuse-shared-expert-and-inject", module)


register_stage(Stage(
    "fuse-shared-expert-and-inject", "routed_expert_banks_fused", "shared_expert_and_inject_fused",
    _fuse_shared_expert_and_inject,
    compatible_input_stages=frozenset({"hc_pre_formed"}),
    target_extension=True,
))


def _hoist_call_invariants(module: IRModule, target: Target) -> IRModule:
    return hoist_call_invariant_expressions(apply_target_hook(target, "prepare_before_hoist", module))


register_stage(
    Stage(
        "hoist-call-invariants",
        "dense_routing_formed",
        "call_invariants_hoisted",
        _hoist_call_invariants,
        compatible_input_stages=frozenset({
            "decomposed", "iq4_q8_prepared", "hyper_inject_formed", "dsa_attention_formed",
            "interleaved_projection_formed", "dense_linear_formed",
            "routed_expert_banks_fused", "hc_pre_formed", "shared_expert_and_inject_fused",
        }),
    ))
register_stage(
    Stage(
        "propose-vectorization",
        "call_invariants_hoisted",
        "vectorization_candidates",
        _propose_vectorization,
        selection_point=True,
        compatible_input_stages=frozenset({"decomposed", "hc_pre_formed"}),
    ))
def _bind_shape_buckets(module: IRModule, target: Target) -> IRModule:
    if getattr(target, "supports_symbolic_checkpoints", False) and "shape_bucket" not in module.metadata:
        return module
    return bind_shape_buckets(module)

register_stage(Stage(
    "bind-shape-buckets",
    "imported",
    "shape_buckets_bound",
    _bind_shape_buckets,
    compatible_input_stages=frozenset({"canonical"}),
))

register_stage(Stage(
    "apply-vectorization",
    "vectorization_candidates",
    "vectorized",
    _apply_vectorization,
))
register_stage(Stage(
    "propose-packing",
    "vectorized",
    "packing_candidates",
    _propose_packing,
    selection_point=True,
))
register_stage(Stage("apply-packing", "packing_candidates", "packed", _apply_packing))
register_stage(
    Stage(
        "thread-norm-stats",
        "boundary_layout_cleaned",
        "stats_threaded",
        lambda module, _target: thread_norm_stats_across_function_boundaries(module),
    ))
register_stage(
    Stage(
        "propagate-function-boundary-layouts",
        "packed",
        "boundary_layout_propagated",
        lambda module, _target: propagate_function_boundary_layouts(module),
    ))
register_stage(
    Stage(
        "post-function-boundary-pack-propagation",
        "boundary_layout_propagated",
        "boundary_layout_cleaned",
        lambda module, target: post_function_boundary_pack_propagation(module, target),
    ))
register_stage(
    Stage(
        "decompose-paged-attention",
        "stats_threaded",
        "attention_decomposed",
        _decompose_paged_attention,
    ))
register_stage(
    Stage(
        "form-add-norm-stats",
        "attention_decomposed",
        "stats_combined",
        lambda module, target: (
            form_add_norm_stats(module) if getattr(target, "combines_add_norm_stats", True) else module
        ),
        compatible_input_stages=frozenset({"stats_threaded"}),
    ))


def _fuse_distributed_tensor_boundaries(module, target):
    from flagmega.passes.core.rewriter import DataflowPass
    result = fuse_attention_gate(module)
    return DataflowPass("AbsorbSupportedNumericBoundariesAfterDistribution", target.pre_post_ops_rules(),
                        rewrite_constants=False).run(result)


def _remove_unused_functions(module: IRModule, target: Target) -> IRModule:
    result = remove_unused_functions(module)
    if getattr(target, "entry_parameter_pack_views", False):
        # Opt-in: the target passes entry tensors contiguously, so a pack of the
        # innermost axis of an entry parameter is a view, not an adapter.
        from flagmega.passes.functions.pack_entry_parameter_views import view_entry_parameter_packs
        result = view_entry_parameter_packs(result)
    return result


register_stage(
    Stage(
        "remove-unused-functions",
        "stats_combined",
        "unused_functions_removed",
        _remove_unused_functions,
        adapter_checkpoint="02_AutoPackingPass/After",
    ))
register_stage(
    Stage(
        "pre-distribution-freeze",
        "unused_functions_removed",
        "distribution_constants_frozen",
        _pre_distribution_freeze,
        compatible_input_stages=frozenset({"stats_combined"}),
    ))
register_stage(
    Stage(
        "propose-distribution",
        "distribution_constants_frozen",
        "distribution_candidates",
        _propose_distribution,
        selection_point=True,
        compatible_input_stages=frozenset({"stats_combined", "unused_functions_removed"}),
    ))
register_stage(
    Stage(
        "auto-distributed",
        "distribution_candidates",
        "distributed",
        _auto_distribute,
        compatible_input_stages=frozenset({
            "stats_combined",
            "unused_functions_removed",
            "distribution_constants_frozen",
        }),
    ))
register_stage(Stage(
    "post-distribution-thaw",
    "distributed",
    "distribution_constants_open",
    _post_distribution_thaw,
))
register_stage(
    Stage(
        "fold-materialized-packed-qkv-combine",
        "distribution_constants_open",
        "qkv_combine_folded",
        lambda module, target: fold_materialized_packed_qkv_parallel_linear_combine(
            _post_distribution_thaw(module, target)),
        compatible_input_stages=frozenset({"distribution_candidates", "distributed"}),
    ))
register_stage(
    Stage(
        "lower-packed-qkv-combine",
        "qkv_combine_folded",
        "qkv_combine_lowered",
        lambda module, _target: lower_packed_qkv_parallel_linear_combine(module),
    ))
register_stage(
    Stage(
        "sink-norm-stats-boxing",
        "qkv_combine_lowered",
        "norm_stats_boxing_sunk",
        lambda module, _target: sink_norm_stats_boxing_across_function_boundaries(module),
    ))
register_stage(
    Stage(
        "propagate-post-auto-distributed-function-boundary-layouts",
        "norm_stats_boxing_sunk",
        "distributed_boundary_layout_propagated",
        lambda module, target: propagate_post_auto_distributed_function_boundary_layouts(
            module,
            target.distributed_reshard_realization_policy(),
        ),
    ))
register_stage(
    Stage(
        "finalize-norm-stats-bindings",
        "distributed_boundary_layout_propagated",
        "norm_bindings_finalized",
        lambda module, _target: finalize_norm_stats_bindings(module),
        compatible_input_stages=frozenset({"norm_stats_boxing_sunk"}),
    ))
register_stage(
    Stage(
        "sink-finalized-norm-stats-boxing",
        "norm_bindings_finalized",
        "finalized_norm_stats_boxing_sunk",
        lambda module, _target: sink_norm_stats_boxing_across_function_boundaries(module),
    ))
register_stage(
    Stage(
        "lower-add-norm-stats",
        "finalized_norm_stats_boxing_sunk",
        "add_norm_stats_lowered",
        lambda module, _target: lower_add_norm_stats(module),
        compatible_input_stages=frozenset({"norm_bindings_finalized"}),
    ))
register_stage(
    Stage(
        "lower-vectorization-contracts",
        "add_norm_stats_lowered",
        "vector_contracts_lowered",
        _lower_vectorization_contracts,
        compatible_input_stages=frozenset({"norm_bindings_finalized"}),
    ))
register_stage(
    Stage(
        "fuse-attention-gate",
        "vector_contracts_lowered",
        "attention_gate_fused",
        _fuse_distributed_tensor_boundaries,
        adapter_checkpoint="03_AutoDistributedPass/After",
    ))
register_stage(
    Stage(
        "fuse-norm-stats-apply",
        "attention_gate_fused",
        "fused_norm",
        lambda module, _target: fuse_norm_stats_apply(module),
        compatible_input_stages=frozenset({
            "vector_contracts_lowered",
            "add_norm_stats_lowered",
            # Resume checkpoints emitted before vector-contract lowering became
            # an explicit pass.
            "norm_bindings_finalized",
        }),
    ))
register_stage(
    Stage(
        "lower-tuple-boxing",
        "distributed_ops_fused",
        "tuple_boxing_lowered",
        lambda module, _target: lower_tuple_boxing(module),
        compatible_input_stages=frozenset({"frozen_constants"}),
    ))
register_stage(
    Stage(
        "propose-tir",
        "tuple_boxing_lowered",
        "selected_tir_variants",
        _propose_tir,
        selection_point=True,
        compatible_input_stages=frozenset({"frozen_constants", "distributed_ops_fused"}),
    ))
register_stage(Stage(
    "constant-cse",
    "fused_norm",
    "canonical_constants",
    _constant_cse,
))
register_stage(
    Stage(
        "lift-constant-parameters",
        "canonical_constants",
        "constant_parameters_lifted",
        lambda module, _target: lift_constant_parameter_expressions(module),
    ))
register_stage(
    Stage("freeze-constants", "constant_parameters_lifted", "frozen_constants", _freeze_constants,
          compatible_input_stages=frozenset({"canonical_constants"})))
def _fuse_distributed_ops(module, target):
    rewrite = getattr(target, "fuse_target_distributed_ops", None)
    if rewrite is None:
        return fuse_distributed_ops(module, fusion_rules=target.pre_post_ops_rules(), fuse_qkv_cache_front=False)
    return rewrite(module)


register_stage(
    Stage(
        "fuse-distributed-ops",
        "frozen_constants",
        "distributed_ops_fused",
        _fuse_distributed_ops,
        compatible_input_stages=frozenset({"gather_reduce_add_norm_apply_fused", "gather_reduce_norm_apply_fused"}),
    ))
register_stage(Stage("lower-tir", "selected_tir_variants", "selected_tir", _lower_to_tir,
                     output_dialect="semantic_tir"))
register_stage(
    Stage(
        "canonicalize-packed-qkv-weights",
        "selected_tir",
        "canonicalized_tir",
        _canonicalize_packed_qkv_weights,
        output_dialect="semantic_tir",
    ))
register_stage(
    Stage(
        "plan-tir-alignments",
        "canonicalized_tir",
        "aligned_tir",
        lambda module, target: target.plan_storage_alignments(module),
        output_dialect="semantic_tir",
    ))
register_stage(
    Stage(
        "lower-tensor-subspans",
        "aligned_tir",
        "tensor_subspans_lowered",
        lambda module, _target: lower_tensor_subspans(module),
        output_dialect="semantic_tir",
    ))
register_stage(
    Stage(
        "propose-microkernels",
        "tensor_subspans_lowered",
        "microkernel_candidates",
        _propose_microkernels,
        compatible_input_stages=frozenset({"canonicalized_tir", "aligned_tir"}),
        output_dialect="semantic_tir",
        selection_point=True,
    ))
register_stage(
    Stage(
        "select-microkernels",
        "microkernel_candidates",
        "selected_microkernels",
        _select_microkernels,
        output_dialect="semantic_tir",
    ))
register_stage(
    Stage(
        "finalize-tir-package",
        "selected_microkernels",
        "packaged_tir",
        _finalize_tir_package,
        output_dialect="semantic_tir",
        backend_transform=_finalize_tir_package,
    ))
register_stage(
    Stage(
        "plan-function-memory",
        "packaged_tir",
        "memory_placed_tir",
        _plan_function_memory,
        output_dialect="semantic_tir",
    ))
register_stage(
    Stage(
        "bufferize",
        "memory_placed_tir",
        "allocated_tir",
        _bufferize,
        output_dialect="bufferized_tir",
        # Load pre-split selected_tir checkpoints produced by FlagMega v1. The
        # canonical successor remains canonicalize-packed-qkv-weights because
        # ``next_stage`` prefers exact input stages over compatibility edges.
        compatible_input_stages=frozenset({"packaged_tir", "selected_tir"}),
    ))
register_stage(
    Stage(
        "materialize-execution-functions",
        "allocated_tir",
        "scheduled_tir",
        _materialize_execution_functions,
        output_dialect="bufferized_tir",
    ))
register_stage(
    Stage(
        "plan-memory-synchronization",
        "scheduled_tir",
        "synchronized_tir",
        _plan_memory_synchronization,
        output_dialect="bufferized_tir",
    ))
register_stage(
    Stage(
        "lower-transfer-pipeline-regions",
        "synchronized_tir",
        "bufferized_tir",
        _lower_transfer_pipeline_regions,
        output_dialect="bufferized_tir",
    ))

def _insert_iq4_q8_preparation(module, target):
    return run_extension_stage(target, "insert-iq4-q8-preparation", module)


register_stage(Stage(
    "insert-iq4-q8-preparation", "dense_routing_formed", "iq4_q8_prepared",
    _insert_iq4_q8_preparation,
    compatible_input_stages=frozenset({"decomposed"}),
    target_extension=True,
))

register_stage(Stage(
    "form-hyper-inject", "dense_routing_formed", "hyper_inject_formed",
    lambda module, target: run_extension_stage(target, "form-hyper-inject", module),
    compatible_input_stages=frozenset({
        "decomposed", "iq4_q8_prepared", "dense_linear_formed", "routed_expert_banks_fused",
    }),
    target_extension=True,
))

register_stage(Stage(
    "form-dsa-attention", "decomposed", "dsa_attention_formed",
    _form_dsa_attention,
    compatible_input_stages=frozenset({"dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed"}),
    target_extension=True,
))

register_stage(Stage(
    "form-interleaved-projection", "dense_routing_formed", "interleaved_projection_formed",
    lambda module, target: run_extension_stage(target, "form-interleaved-projection", module),
    compatible_input_stages=frozenset({"decomposed", "iq4_q8_prepared", "hyper_inject_formed", "dsa_attention_formed"}),
    target_extension=True,
))

register_stage(Stage(
    "form-dense-linear", "decomposed", "dense_linear_formed",
    lambda module, target: run_extension_stage(target, "form-dense-linear", module),
    compatible_input_stages=frozenset({
        "dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed",
        "dsa_attention_formed", "interleaved_projection_formed",
    }),
    target_extension=True,
))

def _form_hc_pre(module, target):
    return run_extension_stage(target, "form-hc-pre", module)


register_stage(Stage(
    "form-hc-pre", "decomposed", "hc_pre_formed",
    _form_hc_pre,
    compatible_input_stages=frozenset({
        "dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed",
        "dsa_attention_formed", "interleaved_projection_formed",
        "dense_linear_formed", "routed_expert_banks_fused",
    }),
    target_extension=True,
))
