# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega pass management namespace."""

from flagmega.passes.core.analysis import AnalysisCacheKey, AnalysisManager, AnalysisProvider
from flagmega.passes.core.constants import (
    ConstantCSEPass,
    ConstnessAnalysis,
    ConstnessResult,
    FreezeConstantIslandsPass,
    constant_phase,
    freeze_constant_islands,
    require_constants_open,
)
from flagmega.passes.core.context import RunPassContext, current_pass_context
from flagmega.passes.core.function_pass import FunctionalFunctionPass, FunctionPass, FunctionTraversalOrder
from flagmega.passes.core.manager import FunctionalPass, ModulePass, PassExecution, PassManager, PassResult
from flagmega.passes.core.pipeline import (
    PIPELINE_GROUPS,
    PipelineGroup,
    PipelinePass,
    PipelinePassRegistry,
    TargetPipelineExtension,
    expand_pipeline_passes,
)
from flagmega.passes.core.prim_function_pass import FunctionalPrimFunctionPass, PrimFuncPass, PrimFunctionPass
from flagmega.passes.core.rewriter import DataflowPass, EGraphConstructPass, EGraphExtractPass, EGraphRulesPass
from flagmega.passes.core.shape_bucket import (
    DECLARATION_SCHEMA_V2,
    REFINEMENT_SCHEMA,
    ShapeBucketSpec,
    bind_shape_buckets,
    bucket_cost_bindings,
    bucket_index_for,
    compute_segment_list,
    parse_shape_bucket,
    refine_shape_bucket,
    shape_bucket_bindings,
    shape_bucket_declaration,
    shape_bucket_segments,
    shape_bucket_specs,
)
from flagmega.passes.distributed import AutoDistributedPass
from flagmega.passes.graph.matmul.combine_packed_qkv import (
    fold_materialized_packed_qkv_parallel_linear_combine,
    lower_packed_qkv_parallel_linear_combine,
)
from flagmega.passes.graph.recurrent.form_gated_delta_net import decompose_gated_delta_net
from flagmega.passes.vectorize.auto_vectorize import AutoVectorizePass

__all__ = [
    "AutoVectorizePass",
    "AutoDistributedPass",
    "fold_materialized_packed_qkv_parallel_linear_combine",
    "lower_packed_qkv_parallel_linear_combine",
    "AnalysisCacheKey",
    "AnalysisManager",
    "AnalysisProvider",
    "ConstantCSEPass",
    "ConstnessAnalysis",
    "ConstnessResult",
    "FreezeConstantIslandsPass",
    "FunctionalPass",
    "FunctionalFunctionPass",
    "FunctionalPrimFunctionPass",
    "FunctionPass",
    "FunctionTraversalOrder",
    "PrimFuncPass",
    "PrimFunctionPass",
    "DataflowPass",
    "EGraphConstructPass",
    "EGraphExtractPass",
    "EGraphRulesPass",
    "ModulePass",
    "PassExecution",
    "PassManager",
    "PassResult",
    "RunPassContext",
    "PIPELINE_GROUPS",
    "PipelineGroup",
    "PipelinePass",
    "PipelinePassRegistry",
    "TargetPipelineExtension",
    "expand_pipeline_passes",
    "constant_phase",
    "decompose_gated_delta_net",
    "freeze_constant_islands",
    "require_constants_open",
    "current_pass_context",
    "DECLARATION_SCHEMA_V2",
    "REFINEMENT_SCHEMA",
    "ShapeBucketSpec",
    "bind_shape_buckets",
    "bucket_cost_bindings",
    "bucket_index_for",
    "compute_segment_list",
    "parse_shape_bucket",
    "refine_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
    "shape_bucket_specs",
]
