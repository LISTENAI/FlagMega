# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega pass management namespace."""

from flagmega.passes.auto_vectorize import AutoVectorizePass
from flagmega.passes.auto_distributed import AutoDistributedPass
from flagmega.passes.graph.matmul.packed_qkv_combine import (
    fold_materialized_packed_qkv_parallel_linear_combine,
    lower_packed_qkv_parallel_linear_combine,
)
from flagmega.passes.analysis import AnalysisCacheKey, AnalysisManager, AnalysisProvider
from flagmega.passes.context import RunPassContext, current_pass_context
from flagmega.passes.function_pass import (
    FunctionPass,
    FunctionTraversalOrder,
    FunctionalFunctionPass,
)
from flagmega.passes.prim_function_pass import (
    FunctionalPrimFunctionPass,
    PrimFuncPass,
    PrimFunctionPass,
)
from flagmega.passes.constants import (
    ConstantCSEPass,
    ConstnessAnalysis,
    ConstnessResult,
    FreezeConstantIslandsPass,
    constant_phase,
    freeze_constant_islands,
    require_constants_open,
)
from flagmega.passes.manager import FunctionalPass, ModulePass, PassExecution, PassManager, PassResult
from flagmega.passes.pipeline import (
    PIPELINE_GROUPS,
    PipelineGroup,
    PipelinePass,
    PipelinePassRegistry,
    TargetPipelineExtension,
    expand_pipeline_passes,
)
from flagmega.passes.rewriter import (
    DataflowPass,
    EGraphConstructPass,
    EGraphExtractPass,
    EGraphRulesPass,
)
from flagmega.passes.graph.recurrent.gated_delta_net import decompose_gated_delta_net
from flagmega.passes.shape_bucket import (
    bind_shape_buckets,
    compute_segment_list,
    parse_shape_bucket,
    shape_bucket_bindings,
    shape_bucket_declaration,
    shape_bucket_segments,
)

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
    "bind_shape_buckets",
    "compute_segment_list",
    "parse_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
]
