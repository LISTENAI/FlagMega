# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TIR graph analyses and transformations."""


from flagmega.passes.tir.analysis.norm_consumer import NormConsumerMatch, find_norm_consumer_matches
from flagmega.passes.tir.analysis.projection_logits_argmax import (
    ProjectionLogitsArgmaxMatch,
    find_projection_logits_argmax_matches,
)
from flagmega.passes.tir.analysis.projection_residual_norm import (
    ProjectionResidualNormMatch,
    find_projection_residual_norm_matches,
)
from flagmega.passes.tir.fusion.fuse_bank_qkv_weights import fuse_bank_qkv_weights
from flagmega.passes.tir.fusion.fuse_gather_reduce_add_norm_apply import (
    FuseGatherReduceAddNormApplyPass,
    fuse_gather_reduce_add_norm_apply,
)
from flagmega.passes.tir.fusion.fuse_gather_reduce_norm_apply import (
    FuseGatherReduceNormApplyPass,
    fuse_gather_reduce_norm_apply,
)
from flagmega.passes.tir.fusion.fuse_rms_packed_dense_glu import (
    CompleteRmsGluMatch,
    find_complete_rms_glu_matches,
    fuse_rms_packed_dense_glu,
)
from flagmega.passes.tir.lowering.bind_prim_function_buffers import (
    BindPrimFunctionBuffersPass,
    bind_prim_function_buffers,
)
from flagmega.passes.tir.lowering.canonicalize_packed_qkv_weights import (
    CanonicalizePackedQKVWeightsPass,
    canonicalize_packed_qkv_weights,
)
from flagmega.passes.tir.lowering.lower_transfer_pipeline_regions import lower_transfer_pipeline_regions
from flagmega.passes.tir.lowering.lower_tuple_boxing import lower_tuple_boxing
from flagmega.passes.tir.lowering.materialize_execution_functions import materialize_execution_functions
from flagmega.passes.tir.lowering.materialize_kernel_definitions import (
    MaterializeKernelDefinitionsPass,
    materialize_kernel_definitions,
)
from flagmega.passes.tir.lowering.materialize_kernel_functions import (
    MaterializeKernelPrimFunctionsPass,
    materialize_kernel_prim_functions,
)
from flagmega.passes.tir.lowering.materialize_memory_synchronization import (
    materialize_memory_synchronization,
    memory_synchronization_from_execution_functions,
)
from flagmega.passes.tir.lowering.plan_function_memory import (
    FUNCTION_MEMORY_PLACEMENT_SCHEMA,
    MEMORY_SPACE_METADATA,
    plan_function_memory,
)
from flagmega.passes.tir.lowering.specialize_prim_function_layouts import specialize_prim_functions_for_buffer_layouts

__all__ = [
    "MaterializeKernelDefinitionsPass", "materialize_kernel_definitions",
    "ProjectionResidualNormMatch",
    "ProjectionLogitsArgmaxMatch",
    "NormConsumerMatch",
    "MaterializeKernelPrimFunctionsPass",
    "BindPrimFunctionBuffersPass",
    "CanonicalizePackedQKVWeightsPass",
    "FuseGatherReduceAddNormApplyPass",
    "FuseGatherReduceNormApplyPass",
    "canonicalize_packed_qkv_weights",
    "fuse_bank_qkv_weights",
    "find_norm_consumer_matches",
    "CompleteRmsGluMatch",
    "find_complete_rms_glu_matches",
    "fuse_rms_packed_dense_glu",
    "fuse_partial_rms_packed_dense_matmul_glu",
    "find_projection_logits_argmax_matches",
    "find_projection_residual_norm_matches",
    "fuse_gather_reduce_add_norm_apply",
    "fuse_gather_reduce_norm_apply",
    "materialize_kernel_prim_functions",
    "materialize_execution_functions",
    "materialize_memory_synchronization",
    "memory_synchronization_from_execution_functions",
    "FUNCTION_MEMORY_PLACEMENT_SCHEMA",
    "MEMORY_SPACE_METADATA",
    "plan_function_memory",
    "bind_prim_function_buffers",
    "specialize_prim_functions_for_buffer_layouts",
    "lower_transfer_pipeline_regions",
    "lower_tuple_boxing",
]

from flagmega.passes.tir.fusion.fuse_partial_rms_packed_dense_matmul_glu import fuse_partial_rms_packed_dense_matmul_glu
