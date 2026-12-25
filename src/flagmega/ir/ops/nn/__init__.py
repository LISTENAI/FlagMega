# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Preserve module attributes alongside the registered op classes.
from flagmega.ir.ops.nn.attention import attention_layout as attention_layout
from flagmega.ir.ops.nn.attention import mla_head_distribution as mla_head_distribution
from flagmega.ir.ops.nn.attention import rotary_distribution as rotary_distribution
from flagmega.ir.ops.nn.attention.dsa_indexer import DsaIndexer
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention
from flagmega.ir.ops.nn.attention.dsa_paged_attention_gated import DsaPagedAttentionGated as DsaPagedAttentionGated
from flagmega.ir.ops.nn.attention.gqa_decode_attn import GqaDecodeAttention as GqaDecodeAttention
from flagmega.ir.ops.nn.attention.mla_projection import MlaProjection
from flagmega.ir.ops.nn.attention.paged_attention import PagedAttention
from flagmega.ir.ops.nn.attention.qkv_rope_with_cache import QKVRoPEWithCache
from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer as QsaIndexer
from flagmega.ir.ops.nn.attention.rms_norm_rope import RMSNormRoPE as RMSNormRoPE
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.attention.rotary_cache_table import RotaryCacheTable as RotaryCacheTable
from flagmega.ir.ops.nn.attention.rotary_embedding import RotaryEmbedding
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import (
    UpdatePagedAttentionKVCache,
)
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache_pair import UpdatePagedAttentionKVCachePair
from flagmega.ir.ops.nn.elementwise.elu import Elu
from flagmega.ir.ops.nn.elementwise.ple_gate_arm import PleGateArm
from flagmega.ir.ops.nn.elementwise.softmax import Softmax
from flagmega.ir.ops.nn.embedding.token_embedding import Embedding
from flagmega.ir.ops.nn.matmul.dense_matmul_glu import DenseMatMulGlu
from flagmega.ir.ops.nn.matmul.interleaved_projection import InterleavedProjection
from flagmega.ir.ops.nn.matmul.packed_dense_matmul_glu import PackedDenseMatMulGlu
from flagmega.ir.ops.nn.matmul.partitioned_linear import PartitionedLinear
from flagmega.ir.ops.nn.matmul.qkv_parallel_linear import QKVParallelLinear
from flagmega.ir.ops.nn.moe import fp32_router_logits as fp32_router_logits
from flagmega.ir.ops.nn.moe import routed_experts as routed_experts
from flagmega.ir.ops.nn.moe import sparse_experts_common as sparse_experts_common
from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes as GroupRoutes
from flagmega.ir.ops.nn.moe.native_routed_experts import RoutedExperts
from flagmega.ir.ops.nn.moe.partitioned_sparse_experts_down import PartitionedSparseExpertsDown
from flagmega.ir.ops.nn.moe.quantized_moe_decode import (
    QuantizedMoeDecode,
    QuantizedMoePackedSharedDecode,
    QuantizedMoeSharedDecode,
)
from flagmega.ir.ops.nn.moe.routed_bank_down import RoutedBankDown as RoutedBankDown
from flagmega.ir.ops.nn.moe.routed_bank_gate_up import RoutedBankGateUp as RoutedBankGateUp
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK as RouterStagedTopK
from flagmega.ir.ops.nn.moe.sparse_experts import SparseExperts
from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsCombine, SparseExpertsWeightedSum
from flagmega.ir.ops.nn.moe.sparse_experts_dispatch import SparseExpertsDispatch
from flagmega.ir.ops.nn.moe.sparse_experts_down import SparseExpertsDown
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import SparseExpertsGateUp
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.ops.nn.norm import norm_common as norm_common
from flagmega.ir.ops.nn.norm.bind_norm_stats import BindNormStats
from flagmega.ir.ops.nn.norm.gated_norm_apply import GatedNormApply
from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization
from flagmega.ir.ops.nn.norm.layer_norm import LayerNorm
from flagmega.ir.ops.nn.norm.norm_apply import NormApply
from flagmega.ir.ops.nn.norm.norm_stats import NormStats
from flagmega.ir.ops.nn.norm.rms_norm import RMSNorm
from flagmega.ir.ops.nn.norm.vectorized_rms_norm import VectorizedRMSNorm
from flagmega.ir.ops.nn.quantized.gated_block_scaled_matmul import GatedBlockScaledMatMul
from flagmega.ir.ops.nn.quantized.matmul_glu import MatMulGlu
from flagmega.ir.ops.nn.quantized.pack_int8_weight import PackInt8Weight
from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import PackNvfp4Weight
from flagmega.ir.ops.nn.quantized.pack_q4_0x8_weight import PackQ40X8Weight
from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import PackQ6KWeight
from flagmega.ir.ops.nn.quantized.packed_matmul_glu import PackedMatMulGlu
from flagmega.ir.ops.nn.quantized.partitioned_block_scaled_linear import PartitionedBlockScaledLinear
from flagmega.ir.ops.nn.quantized.requantize_block_scaled_fp8 import RequantizeBlockScaledFP8
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import SwigluBlockScaledMatMul
from flagmega.ir.ops.nn.recurrent import gdn_attrs as gdn_attrs
from flagmega.ir.ops.nn.recurrent.delta_rule_block_update import DeltaRuleBlockUpdate
from flagmega.ir.ops.nn.recurrent.delta_rule_chunk_transfer import (
    DeltaRuleChunkedBlockUpdate as DeltaRuleChunkedBlockUpdate,
)
from flagmega.ir.ops.nn.recurrent.delta_rule_chunk_transfer import DeltaRuleChunkFixup as DeltaRuleChunkFixup
from flagmega.ir.ops.nn.recurrent.delta_rule_chunk_transfer import DeltaRuleChunkTransfer as DeltaRuleChunkTransfer
from flagmega.ir.ops.nn.recurrent.delta_rule_coefficients import DeltaRuleCoefficients
from flagmega.ir.ops.nn.recurrent.delta_rule_gates import DeltaRuleGates
from flagmega.ir.ops.nn.recurrent.delta_rule_log_prefix import DeltaRuleLogPrefix
from flagmega.ir.ops.nn.recurrent.gated_delta_net import GatedDeltaNet
from flagmega.ir.ops.nn.recurrent.gdn_convolution import GatedDeltaNetConvolution
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import GatedDeltaNetRecurrentCore
from flagmega.ir.ops.nn.recurrent.gdn_state_slice import GatedDeltaNetStateSlice
from flagmega.ir.ops.nn.recurrent.kda import KdaConvolution, KdaRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_gated_step import KdaGatedStep
from flagmega.ir.ops.nn.recurrent.kda_input_projection import KdaInputProjection
from flagmega.ir.ops.nn.recurrent.ple import PleGate as PleGate
from flagmega.ir.ops.nn.recurrent.ple import PleGatedNorm, PleGroupedGate
from flagmega.ir.ops.nn.recurrent.ple import PleShortConv as PleShortConv
from flagmega.ir.ops.nn.recurrent.ple_convolution import PleConvolution
from flagmega.ir.ops.nn.recurrent.ple_state_slice import PleStateSlice
from flagmega.ir.ops.nn.residual import mhc_contiguous_projection as mhc_contiguous_projection
from flagmega.ir.ops.nn.residual import mhc_ordered_projection as mhc_ordered_projection
from flagmega.ir.ops.nn.residual.gated_residual_inject import GatedResidualInject
from flagmega.ir.ops.nn.residual.hc_gate_scale import HcGateScale
from flagmega.ir.ops.nn.residual.hc_pre import HcInjectNormRows as HcInjectNormRows
from flagmega.ir.ops.nn.residual.hc_pre import HcInjectRoutedRows as HcInjectRoutedRows
from flagmega.ir.ops.nn.residual.hc_pre import HcPreCollapse as HcPreCollapse
from flagmega.ir.ops.nn.residual.hc_pre import HcPreDownGate as HcPreDownGate
from flagmega.ir.ops.nn.residual.hc_pre import HcPreNorm as HcPreNorm
from flagmega.ir.ops.nn.residual.hc_pre import HcUpCollapseRows as HcUpCollapseRows
from flagmega.ir.ops.nn.residual.hyper_inject import HyperInject
from flagmega.ir.ops.nn.residual.mhc_post import MhcPost
from flagmega.ir.ops.nn.residual.mhc_pre import MhcPre
from flagmega.ir.ops.nn.residual.token_rows import GatedAttentionRows as GatedAttentionRows
from flagmega.ir.ops.nn.residual.token_rows import GateDotRows as GateDotRows
from flagmega.ir.ops.nn.residual.token_rows import QueryNormRopeRows as QueryNormRopeRows
from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig

from .attention import (
    dsa_indexer as dsa_indexer,
)
from .attention import (
    dsa_paged_attention as dsa_paged_attention,
)
from .attention import (
    dsa_paged_attention_gated as dsa_paged_attention_gated,
)
from .attention import (
    gqa_decode_attn as gqa_decode_attn,
)
from .attention import (
    mla_projection as mla_projection,
)
from .attention import (
    paged_attention as paged_attention,
)
from .attention import (
    qkv_rope_with_cache as qkv_rope_with_cache,
)
from .attention import (
    qsa_indexer as qsa_indexer,
)
from .attention import (
    rms_norm_rope as rms_norm_rope,
)
from .attention import (
    rope as rope,
)
from .attention import (
    rotary_cache_table as rotary_cache_table,
)
from .attention import (
    rotary_embedding as rotary_embedding,
)
from .attention import (
    update_paged_attention_kv_cache as update_paged_attention_kv_cache,
)
from .attention import (
    update_paged_attention_kv_cache_pair as update_paged_attention_kv_cache_pair,
)
from .elementwise import (
    elu as elu,
)
from .elementwise import (
    ple_gate_arm as ple_gate_arm,
)
from .elementwise import (
    softmax as softmax,
)
from .matmul import (
    dense_matmul_glu as dense_matmul_glu,
)
from .matmul import (
    interleaved_projection as interleaved_projection,
)
from .matmul import (
    packed_dense_matmul_glu as packed_dense_matmul_glu,
)
from .matmul import (
    partitioned_linear as partitioned_linear,
)
from .matmul import (
    qkv_parallel_linear as qkv_parallel_linear,
)
from .moe import (
    group_routes as group_routes,
)
from .moe import (
    partitioned_sparse_experts_down as partitioned_sparse_experts_down,
)
from .moe import (
    quantized_moe_decode as quantized_moe_decode,
)
from .moe import (
    routed_bank_down as routed_bank_down,
)
from .moe import (
    routed_bank_gate_up as routed_bank_gate_up,
)
from .moe import (
    sparse_experts as sparse_experts,
)
from .moe import (
    sparse_experts_combine as sparse_experts_combine,
)
from .moe import (
    sparse_experts_dispatch as sparse_experts_dispatch,
)
from .moe import (
    sparse_experts_down as sparse_experts_down,
)
from .moe import (
    sparse_experts_gate_up as sparse_experts_gate_up,
)
from .moe import (
    staged_routing as staged_routing,
)
from .norm import (
    bind_norm_stats as bind_norm_stats,
)
from .norm import (
    gated_norm_apply as gated_norm_apply,
)
from .norm import (
    l2_normalization as l2_normalization,
)
from .norm import (
    layer_norm as layer_norm,
)
from .norm import (
    norm_apply as norm_apply,
)
from .norm import (
    norm_stats as norm_stats,
)
from .norm import (
    rms_norm as rms_norm,
)
from .norm import (
    vectorized_rms_norm as vectorized_rms_norm,
)
from .quantized import (
    gated_block_scaled_matmul as gated_block_scaled_matmul,
)
from .quantized import (
    matmul_glu as matmul_glu,
)
from .quantized import (
    pack_q4_0x8_weight as pack_q4_0x8_weight,
)
from .quantized import (
    packed_matmul_glu as packed_matmul_glu,
)
from .quantized import (
    partitioned_block_scaled_linear as partitioned_block_scaled_linear,
)
from .quantized import (
    requantize_block_scaled_fp8 as requantize_block_scaled_fp8,
)
from .quantized import (
    swiglu_block_scaled_matmul as swiglu_block_scaled_matmul,
)
from .recurrent import (
    delta_rule_block_update as delta_rule_block_update,
)
from .recurrent import (
    delta_rule_chunk_transfer as delta_rule_chunk_transfer,
)
from .recurrent import (
    delta_rule_coefficients as delta_rule_coefficients,
)
from .recurrent import (
    delta_rule_gates as delta_rule_gates,
)
from .recurrent import (
    delta_rule_log_prefix as delta_rule_log_prefix,
)
from .recurrent import (
    gated_delta_net as gated_delta_net,
)
from .recurrent import (
    gdn_convolution as gdn_convolution,
)
from .recurrent import (
    gdn_recurrent_core as gdn_recurrent_core,
)
from .recurrent import (
    gdn_state_slice as gdn_state_slice,
)
from .recurrent import (
    kda as kda,
)
from .recurrent import (
    kda_gated_recurrent_core as kda_gated_recurrent_core,
)
from .recurrent import (
    kda_gated_step as kda_gated_step,
)
from .recurrent import (
    kda_input_projection as kda_input_projection,
)
from .recurrent import (
    ple as ple,
)
from .recurrent import (
    ple_convolution as ple_convolution,
)
from .recurrent import (
    ple_state_slice as ple_state_slice,
)
from .residual import (
    gated_residual_inject as gated_residual_inject,
)
from .residual import (
    hc_gate_scale as hc_gate_scale,
)
from .residual import (
    hc_pre as hc_pre,
)
from .residual import (
    hyper_inject as hyper_inject,
)
from .residual import (
    mhc_post as mhc_post,
)
from .residual import (
    mhc_pre as mhc_pre,
)
from .residual import (
    token_rows as token_rows,
)
from .sampling import (
    greedy_sample as greedy_sample,
)

__all__ = [
    "PleGroupedGate",
    "PleGatedNorm",
    "DeltaRuleGates",
    "L2Normalization",
    "DeltaRuleBlockUpdate",
    "DeltaRuleLogPrefix",
    "DeltaRuleCoefficients",
    "Elu", "Softmax", "KdaConvolution", "KdaRecurrentCore", "KdaGatedRecurrentCore", "KdaGatedStep", "StagedRouting",
    "MhcPre", "MhcPost", "GatedBlockScaledMatMul", "HyperInject", "GatedResidualInject", "SwigluBlockScaledMatMul",
    "MlaProjection", "KdaInputProjection", "PartitionedLinear", "PartitionedBlockScaledLinear",
    "PackInt8Weight",
    "PackNvfp4Weight",
    "PackQ40X8Weight",
    "PackQ6KWeight",
    "RequantizeBlockScaledFP8",
    "Embedding", "InterleavedProjection",
    "DenseMatMulGlu",
    "DsaIndexer",
    "DsaIndexerStateConfig",
    "DsaPagedAttention",
    "GatedDeltaNet",
    "GatedDeltaNetConvolution",
    "GatedDeltaNetRecurrentCore",
    "GatedDeltaNetStateSlice",
    "GreedySample",
    "RoutedExperts",
    "SparseExperts",
    "SparseExpertsGateUp",
    "SparseExpertsDown",
    "PartitionedSparseExpertsDown",
    "SparseExpertsDispatch",
    "SparseExpertsCombine",
    "SparseExpertsWeightedSum",
    "MatMulGlu",
    "PackedMatMulGlu",
    "PackedDenseMatMulGlu",
    "QuantizedMoeDecode",
    "QuantizedMoePackedSharedDecode",
    "QuantizedMoeSharedDecode",
    "PagedAttention",
    "PleConvolution",
    "HcGateScale",
    "PleGateArm",
    "PleStateSlice",
    "RoPE",
    "RotaryEmbedding",
    "UpdatePagedAttentionKVCache",
    "UpdatePagedAttentionKVCachePair",
    "BindNormStats",
    "LayerNorm",
    "GatedNormApply",
    "NormApply",
    "NormStats",
    "QKVParallelLinear",
    "QKVRoPEWithCache",
    "RMSNorm",
    "VectorizedRMSNorm",
]

from .tensor import image_primitives as image_primitives
