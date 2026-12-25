# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text inference import with independently owned decode state."""

import os
from collections import Counter
from math import prod
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.qwen3_5.decoder import build_moe
from flagmega.importer.models.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.models.qwen4_moe.decoder import (
    INT8_BLOCK_K,
    PREFILL_MIN_TOKENS,
    dense_shared_expert,
    full_attention,
    hyper_inject,
    hyper_mix,
    int8_block_k,
    linear,
    linear_attention,
    nvfp4_route_apply,
    nvfp4_route_plan,
    packed_moe,
    ple,
)
from flagmega.importer.models.qwen4_moe.modelopt import (
    expert_ranges,
    quantized_layers,
    ranked_resident_experts,
    validate_quantization,
)
from flagmega.importer.models.qwen4_moe.ple_staging import build_ple_host_staging_metadata, packed_ple_row_bytes
from flagmega.importer.models.qwen4_moe.w4a16 import check_banks, routed_g32
from flagmega.ir import DimVar, DType, F, Module, TupleType, effect, tensor_type, verify_module
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
from flagmega.ir.formats.block_scaled import Q8_0_RNE_F32, Q8_1_RNE_HP
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import nvfp4_weight_types
from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import q6_k_weight_type
from flagmega.ir.schemas.shape_bucket import SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.schemas.states.speculative_verify import (
    GDN_TRACE_LAYOUT,
    INDEX_TRACE_LAYOUT,
    MAX_SMALL_T,
    verify_trace_layout,
    with_verify_trace,
)

_DFLASH_TAPS = (20, 24, 28, 32, 36)


def _dflash_tap_layers(layers):
    raw = os.environ.get("FLAGMEGA_QWEN4_DFLASH_TAPS")
    try:
        taps = _DFLASH_TAPS if raw is None else tuple(int(layer) for layer in raw.split(","))
    except ValueError as error:
        raise ImporterError("FLAGMEGA_QWEN4_DFLASH_TAPS requires comma-separated layer numbers.") from error
    if len(taps) != len(_DFLASH_TAPS) or tuple(sorted(set(taps))) != taps or any(
            layer not in layers for layer in taps):
        raise ImporterError("DFlash2 requires five distinct, ascending, zero-based target input layer numbers.")
    return taps


def _pack_projection(name, value_type, *, int8_only):
    return (value_type.rank == 2 and value_type.dtype == DType.BFLOAT16
            and name.endswith(".weight") and name not in {
                "mlp.gate.weight", "mlp.shared_expert_gate.weight",
            } and (int8_only or name not in {"linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"}))


NVFP4_DENSE_POLICIES = ("outputs", "attention", "attention_hc", "attention_hc_all", "all")
_INT8_ATTENTION_GROUPS = {
    "linear_attention": ("linear_attn.in_proj_qkvz.weight", (
        "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
    )),
    "full_attention": ("self_attn.qkv_index_proj.weight", (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.indexer.index_qk_proj.weight",
    )),
}
_INT8_SHARED_GROUP = ("mlp.shared_expert.gate_up_proj.weight", (
    "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
))
_INT8_QKVZBA_GROUP = ("linear_attn.in_proj_qkvzba.weight", (
    *_INT8_ATTENTION_GROUPS["linear_attention"][1],
    "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
))
_DENSE_Q6_K_PROJECTIONS = frozenset((
    "linear_attn.out_proj.weight", "self_attn.o_proj.weight",
    _INT8_QKVZBA_GROUP[0], *_INT8_QKVZBA_GROUP[1],
    _INT8_ATTENTION_GROUPS["full_attention"][0], *_INT8_ATTENTION_GROUPS["full_attention"][1],
))
# The SM120 decode state uses 160 MiB for GDN and both paged caches.
# Leave another 64 MiB for the CUDA modules, allocator and output buffers.
_HYBRID_Q6K_DECODE_RESERVE_MIB = 224
NUMERICAL_ACCEPTANCE = {
    "policy": "exact_or_spec_tolerance",
    "artifact_verify_required": True,
    "baseline_artifact": ".local/artifacts/baseline",
    "baseline_manifest_sha256": "5f238cb303e81fba528ad023b933e55ead093f3687fd6c5d25954692216fcb5f",
    "perplexity": {
        "protocol": "teacher-forced next-token cross-entropy",
        "prompt_lengths": [32, 128, 1024],
        "target_tokens": 1181,
        "max_aggregate_rel_increase": 0.01,
        "max_prompt_rel_increase": 0.02,
    },
    "first_token_greedy_agreement": {"prompt_lengths": [32, 128, 1024, 2048], "required_matches": 4},
    "wave1_first_token_logits": {
        # The hybrid Q6_K/Q8 profile packs dense projections in Q6_K, HC weights in block-32 hc8,
        # and PLE, token embeddings, and lm_head in block-32 Q8_0. Across all 248,320 logits, it
        # achieves >=0.95 FP32 cosine with exact top-1 agreement and +0.11% aggregate PPL delta
        # versus the pinned BF16-dense/FP8-PLE baseline.
        "prompt_length": 128,
        "reference_precision": "bf16_dense_fp8_ple_bf16_embed",
        "min_fp32_cosine": 0.95,
        "top1_agreement_required": True,
        "required_when_present": True,
    },
    "eager_vs_two_phase_graph": {"prompt_length": 128, "exact_token_ids": 64},
    "finite_fp32_self_argmax": {"prompt_lengths": [32, 128, 1024, 2048], "steps": 3484},
    "cross_engine_trajectory": (
        "Different engines use batched prefill or host-side execution for cold experts, whereas FlagMega "
        "uses a sequential token scan and GPU Triton-TLE for mapped cold experts. Rounding and "
        "accumulation differences can change a near-tied argmax, and each subsequent greedy step "
        "conditions on that choice. First-token agreement and logit cosine use fixed FlagMega references, "
        "and teacher-forced perplexity measures next-token likelihood on identical inputs. "
        "See docs/design/05-numerics-and-gates.md#what-to-compare."
    ),
}
_HYBRID_QKV_GROUP = ("self_attn.qkv_proj.weight", _INT8_ATTENTION_GROUPS["full_attention"][1][:-1])
_HYBRID_BA_GROUP = ("linear_attn.in_proj_ba.weight", _INT8_QKVZBA_GROUP[1][-2:])
_HYBRID_Q6_K_PROJECTIONS = frozenset((
    "linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight",
    _INT8_ATTENTION_GROUPS["linear_attention"][0], *_INT8_ATTENTION_GROUPS["linear_attention"][1],
    _HYBRID_QKV_GROUP[0], *_HYBRID_QKV_GROUP[1],
    _INT8_SHARED_GROUP[0], *_INT8_SHARED_GROUP[1],
))
_HYBRID_BF16_PROJECTIONS = frozenset((
    "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "self_attn.indexer.index_qk_proj.weight",
    "ple.key_proj.weight", "ple.value_proj.weight", "mlp.shared_expert_gate.weight", _HYBRID_BA_GROUP[0],
))
_INT8_HC_GROUPS = tuple(
    (f"{site}.input_mix_weight_down_inject.weight", (
        f"{site}.input_mix_weight_down.weight", f"{site}.block_inject_weight.weight",
    ))
    for site in ("attn_hyper_connection", "mlp_hyper_connection")
)


QWEN4_BUCKETS = (
    ("decode", 1, 1),
    ("prefill", 2, 2048),
)


class Qwen4MoeImporter:

    int8_scale_dtype = "float32"
    hybrid_q6k_q8 = False
    pack_dense_q6_k = False

    @staticmethod
    def _parse_longctx_options(buckets, num_blocks, block_size, modelopt, *, num_tokens):
        prefill_max_env = os.environ.get("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS")
        dflash = os.environ.get("FLAGMEGA_QWEN4_DFLASH_VERIFY") == "1"
        prefill_max = int(prefill_max_env) if prefill_max_env is not None else (8192 if dflash else 2048)
        if prefill_max < 2:
            raise ImporterError("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS must be at least 2.")
        if buckets is not None:
            ranges = tuple((low, high) for _, low, high in buckets)
            if len(ranges) != 2 or ranges[0] != (1, 1) or ranges[1][0] != 2 or ranges[1][1] < 2:
                raise ImporterError("Qwen4 dual-bucket import requires decode [1,1] and prefill [2,max].")
            prefill_max = ranges[1][1]
        max_context_env = os.environ.get("FLAGMEGA_QWEN4_MAX_CONTEXT")
        if max_context_env is not None:
            max_context = int(max_context_env)
            if max_context < 256:
                raise ImporterError("FLAGMEGA_QWEN4_MAX_CONTEXT must be at least 256.")
            num_blocks = max(num_blocks, (max_context + block_size - 1) // block_size)
        elif modelopt:
            num_blocks = max(num_blocks, (prefill_max + 64 + block_size - 1) // block_size)
        capacity = num_blocks * block_size
        if num_tokens > capacity:
            raise ImporterError(
                f"Qwen4 fixed token count {num_tokens} exceeds the KV cache capacity of {capacity} tokens."
            )
        kv_quant = os.environ.get("FLAGMEGA_QWEN4_KV_QUANT") or None
        if kv_quant not in {None, "int8_g64"}:
            raise ImporterError(f"Unsupported FLAGMEGA_QWEN4_KV_QUANT {kv_quant!r}.")
        return prefill_max, num_blocks, kv_quant

    def _configure_modelopt_profile(self, c, layer, use_hc_pre):
        if layer is not None:
            raise ImporterError("Qwen4 ModelOpt expert bank requires a full-model import.")
        self._configure_dense_packing(c, use_hc_pre)
        if self.hybrid_q6k_q8 and not self.int8_fp32_streams:
            raise ImporterError("The hybrid Q6_K/Q8 profile requires the packed INT8 FP32 streams profile.")
        self.pack_dense_q6_k = (
            self.hybrid_q6k_q8 or os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_Q6_K") == "1"
        )
        if self.pack_dense_q6_k and not self.int8_fp32_streams:
            raise ImporterError("Dense Q6_K requires the packed INT8 FP32 streams profile.")
        self.expert_bank = self.modelopt_expert_bank()

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16, use_hc_pre=False,
                 enable_prefill=None, buckets=None, context_tokens=None, num_tokens=1, qsa_query_block=1,
                 cuda_graph_decode=True):
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ImporterError("Qwen4 num_tokens must be a positive integer.")
        self.num_tokens = num_tokens
        if type(qsa_query_block) is not int or qsa_query_block <= 0 or num_tokens % qsa_query_block:
            raise ImporterError("Qwen4 qsa_query_block must be a positive divisor of num_tokens.")
        self.qsa_query_block = qsa_query_block
        self.dflash_tap_layers = ()
        if context_tokens is not None:
            if type(context_tokens) is not int or context_tokens <= 0 or context_tokens % block_size:
                raise ImporterError(f"Qwen4 context_tokens must be a positive multiple of {block_size}.")
            num_blocks = context_tokens // block_size
        if enable_prefill is not None and type(enable_prefill) is not bool:
            raise ImporterError("Qwen4 enable_prefill must be a boolean.")
        self.enable_prefill = (buckets is not None or os.environ.get("FLAGMEGA_QWEN4_ENABLE_PREFILL") == "1"
                               if enable_prefill is None else enable_prefill)
        self.dflash_verify = os.environ.get("FLAGMEGA_QWEN4_DFLASH_VERIFY") == "1"
        if self.dflash_verify:
            self.enable_prefill = True
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.gguf = self.checkpoint.config.get("gguf")
        self.gguf_q8_0_rne_f32 = self.gguf and os.environ.get("FLAGMEGA_QWEN4_GGUF_Q8_ACTIVATIONS") == "1"
        self.gguf_routed_bank = self.enable_prefill or os.environ.get("FLAGMEGA_QWEN4_GGUF_ROUTED_BANK") == "1"
        modelopt = not self.gguf and bool(quantized_layers(self.checkpoint))
        self.config = c = Qwen4MoeConfig.parse(self.checkpoint.config, modelopt=modelopt)
        if num_tokens > 1:
            self.dflash_tap_layers = _checkpoint_dflash_tap_layers(self.checkpoint)
        self.prefill_max_tokens, num_blocks, self.kv_quant = self._parse_longctx_options(
            buckets, num_blocks, block_size, modelopt, num_tokens=num_tokens,
        )
        self.tokens = DimVar("tokens", 1, self.prefill_max_tokens) if self.enable_prefill else num_tokens
        if layer is not None and (type(layer) is not int or not 0 <= layer < c.num_hidden_layers):
            raise ImporterError("Qwen4 requested layer is out of range.")
        self.layers = tuple(range(c.num_hidden_layers)) if layer is None else (layer,)
        self.dflash_taps = _dflash_tap_layers(self.layers) if self.dflash_verify else ()
        self.ple_layers = tuple(layer for layer in self.layers if layer + 1 in c.ple_layer_ids)
        if type(use_hc_pre) is not bool:
            raise ImporterError("Qwen4 use_hc_pre must be a boolean.")
        if use_hc_pre and self.gguf:
            raise ImporterError("Qwen4 packed GGUF HC uses native linear projections.")
        self.use_hc_pre = use_hc_pre
        self.revision = revision
        prefixes = [prefix for prefix in ("model.language_model.", "model.")
                    if prefix + "embed_tokens.weight" in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError("Qwen4 checkpoint must provide one unambiguous text prefix.")
        self.model_prefix = prefixes[0]
        self.w4a16 = bool(
            self.gguf and self.enable_prefill
            and self.checkpoint.tensor_info(
                self.model_prefix + f"layers.{self.layers[0]}.mlp.experts.gate_proj"
            ).quant_type == "Q4_0"
        )
        self.cuda_graph_decode = cuda_graph_decode and (not self.gguf or self.w4a16)
        self.activation_dtype = DType.FLOAT32 if self.gguf and not self.w4a16 else DType.BFLOAT16
        self.expert_bank = None
        self.extra_resident_experts = ()
        self.hybrid_q6k_q8 = os.environ.get("FLAGMEGA_QWEN4_HYBRID_Q6K_Q8") == "1"
        if self.hybrid_q6k_q8 and not modelopt:
            raise ImporterError("The hybrid Q6_K/Q8 profile requires a native ModelOpt NVFP4 checkpoint.")
        self.pack_q4_0x8 = bool(self.gguf) and os.environ.get(
            "FLAGMEGA_QWEN4_PACK_Q4_0X8", "1" if self.gguf.get("pack_q4_0x8") else "0") == "1"
        self.pack_dense = False
        self.pack_nvfp4 = False
        self.fuse_int8_projections = False
        self.int8_fp32_streams = False
        self.lm_head_encoding = "INT8"
        self.nvfp4_dense_policy = "all"
        self.host_token_embedding = None
        if modelopt and validate_quantization(self.checkpoint, c, self.model_prefix):
            self._configure_modelopt_profile(c, layer, use_hc_pre)
        self._configure_execution_profile(c)
        if self.dflash_verify and (
                not self.hybrid_q6k_q8 or (c.hidden_size, c.vocab_size) != (2048, 248320)
                or self.prefill_max_tokens <= MAX_SMALL_T + 1):
            raise ImporterError("DFlash2 verification requires the full hybrid Q6_K/Q8 target profile.")
        self.counts = counts = Counter(c.layer_types[layer] for layer in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1, counts["linear_attention"]), c.num_key_heads,
                                                  c.num_value_heads, c.key_head_dim, c.value_head_dim,
                                                  c.conv_kernel_size, c.hidden_size,
                                                  activation_dtype=self.activation_dtype)
        self.gdn_updates_type = self.gdn_config.updates_type(max(1, num_tokens))
        self.kept_rows_type = tensor_type("int32", (PREFILL_MIN_TOKENS,))
        self.gate_padding_type = tensor_type("float32", (num_tokens, c.num_value_heads))
        kv_cache_dtype = (DType.UINT8 if self.kv_quant == "int8_g64"
                          else (DType.FLOAT16 if self.gguf and not self.w4a16 else DType.BFLOAT16))
        self.paged_config = PagedAttentionStateConfig(max(1, counts["full_attention"]), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks,
                                                      cache_dtype=kv_cache_dtype, kv_quant=self.kv_quant)
        self.index_config = PagedAttentionStateConfig(
            self.paged_config.num_layers, 1, c.indexer_head_dim,
            block_size=block_size, num_blocks=num_blocks,
            pooled_ratio=(c.indexer_compress_ratio if self.kv_quant == "int8_g64" else None),
        )
        self.gdn_ref_type = self.gdn_config.ref_type
        self.index_ref_type = self.index_config.ref_type
        if self.dflash_verify:
            if (counts["linear_attention"], counts["full_attention"], len(self.ple_layers), self.kv_quant
                    ) != (30, 10, 1, "int8_g64"):
                raise ImporterError("DFlash2 verification requires 30 recurrent layers, 10 pooled layers and one PLE.")
            self.gdn_ref_type = with_verify_trace(
                self.gdn_ref_type, verify_trace_layout(GDN_TRACE_LAYOUT, MAX_SMALL_T),
            )
            self.index_ref_type = with_verify_trace(
                self.index_ref_type, verify_trace_layout(INDEX_TRACE_LAYOUT, MAX_SMALL_T),
            )

    def _configure_execution_profile(self, c):
        if self.w4a16:
            check_banks(self.checkpoint, self.model_prefix, self.layers, self.ple_layers)
            if self.kv_quant:
                raise ImporterError("W4A16 requires BF16 KV.")
        elif self.enable_prefill:
            if (self.expert_bank is None and not self.gguf) or self.use_hc_pre:
                raise ImporterError(
                    "Qwen4 prefill requires native GGUF or ModelOpt NVFP4 experts and primitive HC import."
                )
            if self.host_token_embedding is None and not self.gguf:
                self.host_token_embedding = {
                    "key": self.model_prefix + "embed_tokens.weight", "padding_idx": c.padding_idx,
                    "width": c.hidden_size,
                }
        if self.num_tokens > 1 and (
            not self.gguf or self.expert_bank is not None or self.use_hc_pre or self.enable_prefill
        ):
            raise ImporterError("Qwen4 fixed multi-token steps need a packed GGUF or ONNX checkpoint.")
        if self.gguf and not self.w4a16 and os.environ.get("FLAGMEGA_QWEN4_GGUF_HOST_TOKEN_EMBEDDING") == "1":
            self.host_token_embedding = {
                "key": self.model_prefix + "embed_tokens.weight", "padding_idx": c.padding_idx,
                "width": c.hidden_size,
            }

    def _configure_dense_packing(self, c, use_hc_pre):
        self.pack_nvfp4 = os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_NVFP4") == "1"
        if self.pack_nvfp4:
            self.nvfp4_dense_policy = os.environ.get("FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY", "outputs")
            if self.nvfp4_dense_policy not in NVFP4_DENSE_POLICIES:
                raise ImporterError(f"FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY must be one of {NVFP4_DENSE_POLICIES}.")
            self.lm_head_encoding = os.environ.get("FLAGMEGA_QWEN4_LM_HEAD_ENCODING", "INT8")
            if self.lm_head_encoding not in {"INT8", "NVFP4", "Q6_K"}:
                raise ImporterError("FLAGMEGA_QWEN4_LM_HEAD_ENCODING must be INT8, NVFP4, or Q6_K.")
        self.pack_dense = self.pack_nvfp4 or os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_INT8") == "1"
        if self.pack_dense:
            self.fuse_int8_projections = (not self.pack_nvfp4
                                         and os.environ.get("FLAGMEGA_QWEN4_FUSE_INT8_PROJECTIONS") == "1")
            self.int8_scale_dtype = os.environ.get("FLAGMEGA_QWEN4_INT8_SCALE_DTYPE", "float32")
            if self.int8_scale_dtype not in {"float32", "float16"}:
                raise ImporterError("FLAGMEGA_QWEN4_INT8_SCALE_DTYPE must be float32 or float16.")
            self.int8_fp32_streams = (
                not self.pack_nvfp4 and os.environ.get("FLAGMEGA_QWEN4_INT8_FP32_STREAMS") == "1"
            )
            if self.int8_fp32_streams:
                self.activation_dtype = DType.FLOAT32
                self.int8_scale_dtype = "float16"
            if use_hc_pre:
                raise ImporterError("Packed Qwen4 projections require primitive HC lowering.")
            key = self.model_prefix + "embed_tokens.weight"
            info = self.checkpoint.tensor_info(key)
            source = self.checkpoint.tensor_byte_range(key)
            shape = (c.vocab_size, c.hidden_size)
            if (info.dtype != DType.BFLOAT16 or info.shape != shape or source is None
                    or source.nbytes != prod(shape) * DType.BFLOAT16.itemsize):
                raise ImporterError(f"Host token embedding requires a contiguous BF16 checkpoint tensor {key!r}.")
            self.host_token_embedding = {"key": key, "padding_idx": c.padding_idx, "width": c.hidden_size}

    def nvfp4_projection(self, name, value_type):
        if not self.pack_nvfp4:
            return False
        n, k = (dim.fixed_value for dim in value_type.shape)
        if k % 32 or n * k < 262144:
            return False
        if name == "lm_head.weight":
            return self.lm_head_encoding == "NVFP4"
        policy = self.nvfp4_dense_policy
        if policy == "all" or name.startswith("mlp.shared_expert."):
            return True
        if name.startswith(("linear_attn.", "self_attn.")):
            return policy != "outputs" or name in {"linear_attn.out_proj.weight", "self_attn.o_proj.weight"}
        if policy in {"attention_hc", "attention_hc_all"} and name.endswith(
                (".input_mix_weight_down.weight", ".block_inject_weight.weight")):
            return True
        return policy == "attention_hc_all" and name.endswith(".input_mix_weight_up.weight")

    def pack_projection(self, name, value_type):
        return (self.pack_dense and (not self.hybrid_q6k_q8 or name not in _HYBRID_BF16_PROJECTIONS)
                and _pack_projection(name, value_type, int8_only=not self.pack_nvfp4))

    def q6_k_projection(self, name):
        if self.hybrid_q6k_q8:
            return name in _HYBRID_Q6_K_PROJECTIONS
        return ((self.pack_dense_q6_k and name in _DENSE_Q6_K_PROJECTIONS)
                or (name == "lm_head.weight" and self.lm_head_encoding == "Q6_K"))

    def projection_storage(self, name, value_type):
        if self.q6_k_projection(name):
            return (q6_k_weight_type(value_type),)
        if self.nvfp4_projection(name, value_type):
            return nvfp4_weight_types(value_type)
        n, k = (dim.fixed_value for dim in value_type.shape)
        block_k = 32 if self.hybrid_q6k_q8 else INT8_BLOCK_K
        return tensor_type("uint8", (n, k)), tensor_type(self.int8_scale_dtype, (n, -(-k // block_k)))

    def int8_projection_groups(self, kind):
        if self.hybrid_q6k_q8:
            attention = _INT8_ATTENTION_GROUPS[kind] if kind == "linear_attention" else _HYBRID_QKV_GROUP
            gates = (_HYBRID_BA_GROUP,) if kind == "linear_attention" else ()
            return (attention, *gates, _INT8_SHARED_GROUP, *_INT8_HC_GROUPS)
        if self.int8_fp32_streams:
            attention = _INT8_QKVZBA_GROUP if kind == "linear_attention" else _INT8_ATTENTION_GROUPS[kind]
            return (attention, _INT8_SHARED_GROUP, *_INT8_HC_GROUPS)
        return (_INT8_ATTENTION_GROUPS[kind], _INT8_SHARED_GROUP) if self.fuse_int8_projections else ()

    def modelopt_expert_bank(self):
        c = self.config
        geometry = dict(num_layers=c.num_hidden_layers, num_experts=c.num_experts,
                        top_k=c.num_experts_per_tok, hidden_dim=c.hidden_size, intermediate_dim=c.intermediate_size)
        layout = NVFP4ExpertLayout(**geometry, resident_count=0)
        keys = frozenset(self.checkpoint.keys)
        for layer in self.layers:
            for expert in range(c.num_experts):
                expert_ranges(self.checkpoint, self.model_prefix, layer, expert, layout.projection_shapes, keys)
        dense_types = [(name, weight) for layer in self.layers
                       for name, weight in c.weight_types(c.layer_types[layer]).items()
                       if not name.startswith("mlp.experts.")]
        dense_types.extend((name, weight) for _ in self.ple_layers for name, weight in c.ple_types().items())
        dense_types.extend(c.hc_types("hyper_connection_mixer", inject=False).items())
        head_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        dense_types.append(("lm_head.weight", head_type))
        if not self.host_token_embedding and not c.tie_word_embeddings:
            dense_types.append(("embed_tokens.weight", head_type))
        storage_types = [storage_type for name, weight in dense_types
                         for storage_type in (self.projection_storage(name, weight)
                                              if self.pack_projection(name, weight)
                                              else (weight,))]
        dense_bytes = sum(weight.dtype.itemsize * prod(dim.fixed_value for dim in weight.shape)
                          for weight in storage_types)
        try:
            budget_mib = int(os.environ.get("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "12288"))
            if budget_mib <= 0:
                raise ValueError
        except ValueError as error:
            raise ImporterError("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB must be a positive integer.") from error
        reserve_mib = _HYBRID_Q6K_DECODE_RESERVE_MIB if self.hybrid_q6k_q8 else 0
        available = max(0, ((budget_mib - reserve_mib) << 20) - dense_bytes - layout.top_k * layout.slot_bytes)
        count = min(layout.num_layers * layout.num_experts, available // layout.slot_bytes)
        profile = os.environ.get("FLAGMEGA_QWEN4_EXPERT_PROFILE")
        if profile:
            packed_count_text = os.environ.get("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT")
            packed_count = count
            if packed_count_text is not None:
                try:
                    packed_count = int(packed_count_text)
                    if not 0 < packed_count <= count:
                        raise ValueError
                except ValueError as error:
                    raise ImporterError("Packed expert count must fit within the weight budget.") from error
            resident_ids = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, packed_count)
            if packed_count < count:
                full = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, count)
                self.extra_resident_experts = tuple(
                    tuple(sorted(set(desired).difference(packed)))
                    for packed, desired in zip(resident_ids, full, strict=True)
                )
            bank = nvfp4_bank(NVFP4ExpertLayout(**geometry, resident_count=None, resident_ids=resident_ids))
            expected_layout = os.environ.get("FLAGMEGA_QWEN4_PACKED_EXPERT_LAYOUT_SHA256")
            if expected_layout is not None and expected_layout != bank.manifest_sha256:
                raise ImporterError("Expert snapshot placement differs from the requested ranked layout.")
            return bank
        return nvfp4_bank(NVFP4ExpertLayout(**geometry, resident_count=count // layout.num_layers))

    def gguf_layer_types(self, kind, prefix):
        c = self.config
        types = c.weight_types(kind)
        del types["mlp.experts.gate_up_proj"]
        for part in ("gate", "up"):
            types[f"mlp.experts.{part}_proj"] = tensor_type(
                "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
        if kind == "full_attention":
            del types["self_attn.indexer.index_qk_proj.weight"]
            types["self_attn.indexer.q_proj.weight"] = tensor_type(
                "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size))
            types["self_attn.indexer.k_proj.weight"] = tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size))
        elif prefix + "linear_attn.in_proj_qkvz.weight" in self.checkpoint.keys:
            del types["linear_attn.in_proj_qkv.weight"], types["linear_attn.in_proj_z.weight"]
            types["linear_attn.in_proj_qkvz.weight"] = tensor_type(
                "bfloat16", (c.conv_dim + c.value_dim, c.hidden_size),
            )
        for block in ("attn", "mlp"):
            stem = f"{block}_hyper_connection."
            combined = stem + "input_mix_weight_down_inject.weight"
            if prefix + combined in self.checkpoint.keys:
                del types[stem + "input_mix_weight_down.weight"], types[stem + "block_inject_weight.weight"]
                types[combined] = tensor_type("bfloat16", (c.hc_lowrank + c.hc_count, c.hc_width))
        shexp_gate = "mlp.shared_expert_gate.weight"
        if (
            prefix + shexp_gate in self.checkpoint.keys
            and self.checkpoint.tensor_info(prefix + shexp_gate).shape == (c.hidden_size,)
        ):
            types[shexp_gate] = tensor_type("float32", (c.hidden_size,))
        return types

    def _numerical_contract(self):
        if self.w4a16:
            return "qwen4-gguf-w4a16-g32"
        return "qwen4-gguf-decode" if self.gguf else "qwen4-bf16-decode"

    def _build_shape_bucket_metadata(self):
        if self.dflash_verify:
            first_prefill = MAX_SMALL_T + 1
            buckets_spec = [
                {"id": "small_t", "ranges": {"tokens": [1, MAX_SMALL_T]},
                 "execution_mode": "cuda_graph", "role": SPECULATIVE_VERIFY_ROLE},
            ]
        else:
            first_prefill = 2
            mode = "cuda_graph" if self.cuda_graph_decode else "eager_static"
            buckets_spec = [{"id": "decode", "ranges": {"tokens": [1, 1]}, "execution_mode": mode}]
        short_raw = os.environ.get("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX")
        if short_raw is not None:
            try:
                short_max = int(short_raw)
                if not first_prefill <= short_max < self.prefill_max_tokens:
                    raise ValueError
            except ValueError as error:
                raise ImporterError(
                    "FLAGMEGA_QWEN4_PREFILL_SHORT_MAX must be an integer in "
                    f"[{first_prefill}, prefill_max_tokens)."
                ) from error
            buckets_spec.extend((
                {
                    "id": "prefill_short", "ranges": {"tokens": [first_prefill, short_max]},
                    "execution_mode": "eager_dynamic",
                },
                {
                    "id": "prefill",
                    "ranges": {"tokens": [short_max + 1, self.prefill_max_tokens]},
                    "execution_mode": "eager_dynamic",
                },
            ))
        else:
            buckets_spec.append({
                "id": "prefill", "ranges": {"tokens": [first_prefill, self.prefill_max_tokens]},
                "execution_mode": "eager_dynamic",
            })
        return {
            "schema": "flagmega.shape-bucket/v2", "enable": True,
            "variables": {"tokens": {"min": 1, "max": self.prefill_max_tokens}},
            "buckets": buckets_spec,
        }

    def import_module(self):
        c = self.config
        config_digest = getattr(self.checkpoint, "genai_config_sha256", None)

        metadata = {
            "architecture": "Qwen4MoeForConditionalGeneration",
            "model_type": "qwen4_moe",
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "qwen4_decode_abi": 1,
            "tokens_per_call": self.num_tokens,
            "rollback_slots": self.num_tokens - 1 if self.num_tokens < PREFILL_MIN_TOKENS else 0,
            **({"prefill_kept_rows": PREFILL_MIN_TOKENS} if self.num_tokens >= PREFILL_MIN_TOKENS else {}),
            **({"dflash_tap_layers": self.dflash_tap_layers} if self.dflash_tap_layers else {}),
            "checkpoint_path": (str(self.checkpoint.path) if self.gguf else
                                str(self.checkpoint.root) if hasattr(self.checkpoint, "root") else None),
            "num_hidden_layers": len(self.layers),
            "source_num_hidden_layers": c.num_hidden_layers,
            "imported_layer_indices": self.layers,
            "layer_types": tuple(c.layer_types[layer] for layer in self.layers),
            "ple_layer_ids": tuple(layer + 1 for layer in self.ple_layers),
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "numerical_contract": self._numerical_contract(),
            **({"checkpoint_provenance": {
                "format": "onnx-int4-gs32", "declared_revision": self.revision,
                "genai_config_sha256": config_digest,
            }} if config_digest is not None else {}),
        }
        if self.enable_prefill:
            metadata["shape_bucket"] = self._build_shape_bucket_metadata()
        if self.dflash_verify:
            metadata["dflash_tap_layers"] = self.dflash_taps
            metadata["speculative_state_abi"] = 1
            metadata["sm120_lazy_gdn_commit"] = True
            metadata["dflash_head_key"] = (
                self.model_prefix + "embed_tokens.weight" if c.tie_word_embeddings else "lm_head.weight"
            )
        self._describe_expert_bank(metadata)
        overlap_gather = self.dflash_verify or (
            self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_OVERLAP_GATHER") == "1"
        )
        screen_head = self.dflash_verify or (
            self.int8_fp32_streams and (c.vocab_size, c.hidden_size) == (248320, 2048)
            and os.environ.get("FLAGMEGA_QWEN4_SCREEN_INT8_HEAD") == "1"
        )
        if screen_head:
            dp4a3 = self.dflash_verify or os.environ.get("FLAGMEGA_QWEN4_SCREEN_INT8_HEAD_DP4A3") == "1"
            metadata["int8_head_weight_layout"] = "int8_dp4a_3_3_2" if dp4a3 else "int8_hi4_mid2_lo2"
        if screen_head and os.environ.get("FLAGMEGA_QWEN4_SM120_DECODE_TUNING") == "1":
            metadata["sm120_decode_tuning"] = "seeded"
        if overlap_gather:
            self._describe_expert_overlap(metadata)
        if self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_BF16_RESIDUALS") == "1":
            metadata["sm120_bf16_residual_rounding"] = True
        if (self.int8_fp32_streams and self.enable_prefill
                and os.environ.get("FLAGMEGA_QWEN4_PREFILL_BF16_STREAMS") == "1"):
            metadata["sm120_prefill_bf16_streams"] = True
        if self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_INT8_REUSE_ROWS") == "1":
            metadata["sm120_int8_reuse_rows"] = True
        if self.host_token_embedding:
            metadata.update(host_token_embedding=self.host_token_embedding, batched=self.enable_prefill,
                            numerical_contract=("qwen4-modelopt-nvfp4-dense-decode" if self.pack_nvfp4
                                                else "qwen4-modelopt-nvfp4-int8-decode"))
            if self.gguf:
                metadata["numerical_contract"] = "qwen4-gguf-decode"
        if self.int8_fp32_streams:
            metadata["fp32_residual_fusions"] = True
        if self.hybrid_q6k_q8:
            metadata["host_table_storage"] = "q8_0"
            metadata["host_q8_decode_reserve_mib"] = _HYBRID_Q6K_DECODE_RESERVE_MIB
            if len(self.layers) == c.num_hidden_layers:
                metadata["numerical_acceptance"] = NUMERICAL_ACCEPTANCE
        if self.pack_dense_q6_k:
            metadata["dense_projection_encoding"] = "Q6_K"
        if self.ple_layers or self.host_token_embedding:
            metadata["host_staging_tables"] = build_ple_host_staging_metadata(
                self.checkpoint, c, self.model_prefix, metadata["ple_layer_ids"],
                token_embedding=self.host_token_embedding, batched=self.enable_prefill,
            )
        graph = _Qwen4MoeGraph(self, metadata=metadata).build()
        return verify_module(attach_import_source_locations(graph, architecture=metadata["architecture"],
                                                            revision=self.revision))


    def _describe_expert_overlap(self, metadata):
        metadata["sm120_nvfp4_overlap_gather"] = True
        metadata["sm120_nvfp4_overlap_hits"] = True
        if (slots := os.environ.get("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS")) is not None:
            try:
                slots = int(slots)
                if not 0 <= slots <= 256:
                    raise ValueError
                if self.dflash_verify and slots > 128:
                    raise ImporterError("DFlash2 verification supports at most 128 dynamic expert slots.")
            except ValueError as error:
                raise ImporterError("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS must be between 0 and 256.") from error
            metadata["nvfp4_dynamic_slots"] = slots
            profile = os.environ.get("FLAGMEGA_QWEN4_EXPERT_PROFILE")
            if slots and profile and self.expert_bank is not None:
                layout = self.expert_bank.nvfp4
                total = sum(len(layout.resident_experts(layer)) for layer in range(layout.num_layers))
                total += sum(map(len, self.extra_resident_experts or ()))
                ranked = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, total,
                                                 preserve_rank=True)
                metadata["nvfp4_cache_victims"] = tuple(tuple(reversed(layer[-slots:])) for layer in ranked)

    def _describe_expert_bank(self, metadata):
        if self.expert_bank is not None:
            metadata.update(expert_bank=self.expert_bank.to_data(), numerical_contract="qwen4-modelopt-nvfp4-decode")
            if not self.host_token_embedding:
                metadata["untiled_gdn_convolution"] = True
        if self.extra_resident_experts:
            metadata["nvfp4_extra_resident_experts"] = self.extra_resident_experts

class _Qwen4MoeGraph(Module):
    def __init__(self, importer, *, metadata):
        super().__init__(dialect="high_level", stage="imported", entry="main", metadata=metadata)
        self.importer = importer
        self.config = importer.config
        self._share_mlp = importer.dflash_verify and importer.expert_bank is not None
        self._screen_head = "int8_head_weight_layout" in metadata
        self._screen_head_mode = (
            "dp4a_3_3_2"
            if metadata.get("int8_head_weight_layout") == "int8_dp4a_3_3_2"
            else bool(self._screen_head)
        )
        self._bf16_qsa_norms = (
            importer.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_QSA_BF16_NORMS") == "1"
        )
        self._preactivate_experts = (
            importer.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_PREACTIVATE_NVFP4") == "1"
        )


    def weight_abi(self, key, value_type):
        importer = self.importer
        info = importer.checkpoint.tensor_info(key)
        shape = tuple(dim.fixed_value for dim in value_type.shape)
        if info.shape != shape or (not importer.gguf and info.dtype != value_type.dtype):
            raise ImporterError(f"Qwen4 tensor {key!r} requires {value_type.dtype.value}{shape}; "
                                f"got {info.dtype.value}{info.shape}.")
        encoding = info.quant_type
        if encoding is not None:
            if encoding not in BLOCK_BYTES or info.physical_shape is None:
                raise ImporterError(f"Qwen4 tensor {key!r} has unsupported packed storage {encoding}.")
            value_type = tensor_type(DType.UINT8, info.physical_shape)
            if importer.pack_q4_0x8 and encoding == "Q4_0":
                encoding = "Q4_0X8"
        else:
            value_type = tensor_type(info.dtype, info.shape)
        return value_type, encoding

    def _gguf_encoding_metadata(self, encoding):
        if encoding is None:
            return {}
        metadata = {"gguf_encoding": encoding}
        activation = {"Q8_0": Q8_0_RNE_F32, "Q4_K": Q8_1_RNE_HP}.get(encoding)
        if activation is not None and self.importer.gguf_q8_0_rne_f32:
            metadata["gguf_activation_quantization"] = activation
        return metadata

    def weight_at(self, key, value_type, *, group=None, fp32_gemv=False):
        importer = self.importer
        value_type, encoding = self.weight_abi(key, value_type)
        info = importer.checkpoint.tensor_info(key)
        metadata = {} if group is None else {"rdata_group": group}
        metadata.update(self._gguf_encoding_metadata(encoding))
        if fp32_gemv:
            metadata["bf16_weight_fp32_gemv"] = True
        if encoding == "Q4_0X8":
            source = self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                                 metadata={"gguf_encoding": "Q4_0"})
            return F.nn.pack_q4_0x8_weight(source, name=f"{key}.q4_0x8", metadata=metadata)
        return self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                           metadata=metadata)

    def projection_at(self, key, value_type, *, name, group=None):
        importer = self.importer
        if not importer.pack_projection(name, value_type):
            return self.weight_at(key, value_type, group=group, fp32_gemv=(
                importer.hybrid_q6k_q8 and name in _HYBRID_BF16_PROJECTIONS
            ))
        source = self.weight_at(key, value_type)
        if importer.q6_k_projection(name):
            metadata = {"gguf_encoding": "Q6_K"}
            if group is not None:
                metadata["rdata_group"] = {**group, "sources_by_position": True}
            return F.nn.pack_q6_k_weight(source, name=f"{key}.q6_k",
                                         metadata=metadata)
        if importer.nvfp4_projection(name, value_type):
            packed = F.nn.pack_nvfp4_weight(source)
        else:
            head = name == "lm_head.weight"
            rounding = "default"
            if importer.hybrid_q6k_q8:
                rounding = "ggml_q8_0" if head else "hc8"
            packed = F.nn.pack_int8_weight(
                source, block_k=32 if importer.hybrid_q6k_q8 else INT8_BLOCK_K,
                scale_dtype=importer.int8_scale_dtype, rounding=rounding,
                bit_planes=self._screen_head_mode if head else False)
        fields = []
        for i, component in enumerate(("codes", "scales")):
            metadata = None if group is None else {"rdata_group": {
                **group, "name": f"{group['name']}.{component}", "sources_by_position": True,
            }}
            fields.append(F.tensors.get_item(packed, i, name=f"{key}.{component}", metadata=metadata))
        return tuple(fields)

    def decoder(self, kind, rotary_type, *, native_types=None, suffix="", deferred=False):
        importer = self.importer
        c = self.config
        is_linear = kind == "linear_attention"
        name = ("decode_linear" if is_linear else "decode_qsa") + suffix
        if deferred:
            name += "_deferred"
        params = []

        def parameter(key, type_, encoding=None):
            metadata = {"function_parameter": name}
            if importer.hybrid_q6k_q8 and key in _HYBRID_BF16_PROJECTIONS:
                metadata["bf16_weight_fp32_gemv"] = True
            metadata.update(self._gguf_encoding_metadata(encoding))
            node = self.input(key, type_, id=f"{name}_{key.replace('.', '_')}",
                              metadata=metadata)
            params.append(node)
            return node

        num_tokens = importer.num_tokens
        streams = parameter("streams", tensor_type(importer.activation_dtype, (importer.tokens, c.hc_width)))
        state = parameter("state", importer.gdn_ref_type if is_linear else importer.paged_config.ref_type)
        layer_id = parameter("layer_id", tensor_type("int32", ()))
        slots = tuple(parameter(f"token_state_{t}", importer.gdn_config.ref_type)
                      for t in range(num_tokens - 1)) if is_linear and 1 < num_tokens < PREFILL_MIN_TOKENS else ()
        updates = parameter("updates", importer.gdn_updates_type) if slots else None
        kept = (parameter("kept_rows", importer.kept_rows_type), parameter("gate_padding", importer.gate_padding_type)
                ) if is_linear and num_tokens >= PREFILL_MIN_TOKENS else None
        if not is_linear:
            index = parameter("index_state", importer.index_ref_type)
            advance = parameter("advance", tensor_type("bool", ()))
            cos, sin = (parameter(key, rotary_type) for key in ("cos", "sin"))
        if deferred:
            delta = parameter("prev_delta", tensor_type(importer.activation_dtype, (importer.tokens, c.hidden_size)))
            injection_type = tensor_type(importer.activation_dtype, (importer.tokens, c.hc_count))
            injection = parameter("prev_injection", injection_type)
            streams = hyper_inject(streams, delta, injection, c, round_residual_product=True)
        types = c.weight_types(kind)
        if importer.expert_bank:
            types = {key: type_ for key, type_ in types.items()
                     if not key.startswith("mlp.experts.") and key != "mlp.gate.weight"
                     and not (importer.int8_fp32_streams and key.startswith("mlp.shared_expert"))}
        else:
            del types["mlp.experts.gate_up_proj"]
            for part in ("gate", "up"):
                types[f"mlp.experts.{part}_proj"] = tensor_type(
                    "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
        if not is_linear and not importer.pack_dense:
            del types["self_attn.indexer.index_qk_proj.weight"]
            types.update({
                "self_attn.q_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                "self_attn.gate_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                "self_attn.indexer.q_proj.weight": tensor_type(
                    "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size)),
                "self_attn.indexer.k_proj.weight": tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size)),
            })
        if self._share_mlp:
            types = {key: type_ for key, type_ in types.items() if not self._mlp_weight(key)}
        if native_types is not None:
            types = native_types
            weights = {key: parameter(key, type_, encoding) for key, (type_, encoding) in types.items()}
        else:
            for key, members in importer.int8_projection_groups(kind):
                if (self._share_mlp and self._mlp_weight(key)
                        or importer.int8_fp32_streams and key.startswith("mlp.shared_expert")):
                    continue
                fields = tuple(types.pop(member) for member in members)
                rows = sum(field.shape[0].fixed_value for field in fields)
                types[key] = tensor_type(fields[0].dtype, (rows, fields[0].shape[1]))
            weights = {}
            for key, type_ in types.items():
                if not importer.pack_projection(key, type_):
                    weights[key] = parameter(key, type_)
                    continue
                storage = importer.projection_storage(key, type_)
                if importer.q6_k_projection(key):
                    packed, = storage
                    weights[key] = parameter(f"{key}.q6_k", packed, "Q6_K")
                else:
                    weights[key] = tuple(
                        parameter(f"{key}.{suffix}", storage_type)
                        for suffix, storage_type in zip(("codes", "scales"), storage, strict=True)
                    )
        mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="attn_hyper_connection",
                                     name=f"{name}_attn_hc", use_hc_pre=importer.use_hc_pre)
        taps = (F.tensors.cast(mixed, "bfloat16", metadata={"dflash_tap": True}),) if importer.dflash_verify else ()
        if is_linear:
            output = linear_attention(mixed, state, layer_id, weights, c, prefix=name,
                                      packed_projection_q8_1=bool(importer.gguf and not importer.w4a16),
                                      value_head_order=(importer.gguf or {}).get("value_head_order", "grouped"),
                                      token_states=slots, updates=updates, kept=kept)
            states = (state, *slots)
        else:
            output, state, index = full_attention(mixed, state, index, layer_id, advance, cos, sin,
                                                 weights, c, prefix=name,
                                                 cache_dtype=importer.paged_config.cache_dtype,
                                                 contiguous_query_gate=importer.int8_fp32_streams,
                                                 bf16_norm_boundaries=self._bf16_qsa_norms,
                                                 qsa_query_block=importer.qsa_query_block)
            states = (state, index)
        streams = hyper_inject(streams, output, injection, c)
        results = self._decoder_mlp(streams, weights, states, name, native_types)
        results = (*results, *taps)
        self.function(name, params, results,
                      attrs={"calling_convention": "device", "noinline": True, "reusable": True})
        return name, tuple(types), tuple(result.type for result in results)

    def _decoder_mlp(self, streams, weights, states, name, native_types):
        importer, c = self.importer, self.config
        mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="mlp_hyper_connection",
                                     name=f"{name}_mlp_hc", use_hc_pre=importer.use_hc_pre)
        if importer.int8_fp32_streams:
            results = (streams, mixed, injection, *states)
        elif importer.expert_bank:
            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=name)
            results = (streams, mixed, injection, shared, *states)
        else:
            mlp = self._inline_experts(mixed, weights, native_types, name)
            results = (hyper_inject(streams, mlp, injection, c), *states)
        return results

    @staticmethod
    def _mlp_weight(key):
        return key.startswith("mlp.")

    def _build_shared_mlp(self, mixed, weights, roots):
        name = "mlp_layer"
        params = []

        def parameter(key, source_type, metadata=None):
            value = self.input(key, source_type, id=f"{name}_{key.replace('.', '_')}",
                               metadata={"function_parameter": name, **(metadata or {})})
            params.append(value)
            return value

        layer = parameter("layer_id", tensor_type("int32", ()))
        mixed = parameter("mixed", mixed.type)
        bank = {key: parameter(key, value.type) for key, value in roots.items()}
        formals = {}
        for key, weight in weights.items():
            parts = weight if isinstance(weight, tuple) else (weight,)
            local = tuple(parameter(
                f"{key}_{index}" if len(parts) > 1 else key, part.type,
                {field: part.metadata[field] for field in ("gguf_encoding", "bf16_weight_fp32_gemv")
                 if field in part.metadata},
            ) for index, part in enumerate(parts))
            formals[key] = local if isinstance(weight, tuple) else local[0]
        result = self._staged_mlp_delta(mixed, formals, bank, layer, prefix=name)
        self.function(name, params, (result,), attrs={
            "calling_convention": "device", "noinline": True, "reusable": True,
            "inline_single_token": True,
        })
        return result.type

    def _staged_mlp_delta(self, mixed, weights, roots, layer, *, prefix, shared=None):
        importer = self.importer
        if shared is None:
            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=prefix)
        route_plan = nvfp4_route_plan(mixed, weights["mlp.gate.weight"], self.config, importer.expert_bank,
                                      roots, layer, fp32_router=importer.int8_fp32_streams)
        routed = nvfp4_route_apply(mixed, route_plan, importer.expert_bank.nvfp4, layer,
                                   preactivated=self._preactivate_experts)
        routed = F.tensors.cast(routed, shared.type.dtype)
        return F.math.add(shared, routed) if importer.hybrid_q6k_q8 else F.math.add(routed, shared)

    def _inline_experts(self, mixed, weights, native_types, name):
        c = self.config
        if self.importer.w4a16:
            return routed_g32(mixed, weights, c, prefix=name)
        if native_types is not None:
            return packed_moe(mixed, weights, c, prefix=name, routed_bank=self.importer.gguf_routed_bank)
        return build_moe(mixed, weights, c, prefix=name, build_shared_expert=dense_shared_expert,
                         router_output_dtype="float32")

    def _ple_inputs(self, prefix):
        importer, c = self.importer, self.config
        num_tokens = getattr(importer, "num_tokens", 1)
        ple_inputs = {}
        for layer in importer.ple_layers:
            rows_type = tensor_type("bfloat16", (importer.tokens, c.ple_embed_dim))
            encoding = None
            if importer.gguf and importer.enable_prefill and not importer.w4a16:
                rows_type = tensor_type("float32", (importer.tokens, c.ple_embed_dim))
            elif importer.gguf and not importer.w4a16:
                key = f"{prefix}layers.{layer}.ple.ple_embedding.weight"
                info = importer.checkpoint.tensor_info(key)
                if info.dtype is DType.FLOAT8_E4M3FN:
                    rows_type = tensor_type("float32", (num_tokens, c.ple_embed_dim))
                else:
                    row_bytes = packed_ple_row_bytes(info, c.ple_embed_dim // c.ngram_heads)
                    rows_type = tensor_type("uint8", (num_tokens * c.ngram_heads, row_bytes))
                    encoding = info.quant_type
            rows = self.input(f"ple_rows_{layer}", rows_type, id=f"ple_rows_{layer}")
            history = self.input(
                f"ple_history_{layer}", tensor_type(importer.activation_dtype, (c.ple_history, c.hc_width)),
                id=f"ple_history_{layer}",
            )
            ple_inputs[layer] = rows, history, encoding

        return ple_inputs

    def _apply_ple_layer(self, layer, layer_prefix, streams, ple_entry, kept, num_tokens):
        importer, c = self.importer, self.config
        rows, history, encoding = ple_entry
        if encoding is not None:
            head_ids = [F.builtin.splat_const(tensor_type("int32", (1,)), i)
                        for i in range(num_tokens * c.ngram_heads)]
            head_ids = head_ids[0] if len(head_ids) == 1 else F.tensors.concat(*head_ids, axis=0)
            rows = F.tensors.reshape(
                F.nn.embedding(head_ids, rows, weight_encoding=encoding, output_data_type=importer.activation_dtype),
                (num_tokens, c.ple_embed_dim),
            )
        weights = {key: self.projection_at(layer_prefix + key, type_, name=key)
                   for key, type_ in c.ple_types().items()}
        return ple(streams, rows, history, weights, c, prefix=f"layer_{layer}_ple",
                   kept_rows=kept[0] if kept else None, return_steps=True)

    def _record_dflash_tap(self, taps, layer, streams, num_tokens):
        c = self.config
        if num_tokens < PREFILL_MIN_TOKENS:
            rows_view = F.tensors.reshape(streams, (num_tokens * c.hc_count, c.hidden_size))
            taps[layer] = []
            for t in range(num_tokens):
                total = None
                for k in range(c.hc_count):
                    row = t * c.hc_count + k
                    part = F.tensors.slice(rows_view, starts=(row,), ends=(row + 1,), axes=(0,))
                    total = part if total is None else F.math.add(total, part)
                taps[layer].append(F.math.mul(
                    total, F.builtin.splat_const(total.type, 1.0 / c.hc_count),
                    name=f"dflash_tap_{layer}_{t}"))
        else:
            parts = [F.tensors.slice(streams, starts=(k * c.hidden_size,), ends=((k + 1) * c.hidden_size,),
                                     axes=(1,)) for k in range(c.hc_count)]
            total = parts[0]
            for part in parts[1:]:
                total = F.math.add(total, part)
            taps[layer] = F.math.mul(total, F.builtin.splat_const(total.type, 1.0 / c.hc_count),
                                     name=f"dflash_tap_{layer}")

    def _apply_expert_bank_layer(self, fields, weights, roots, layer):
        importer, c = self.importer, self.config
        streams, mixed, injection, *rest = fields
        router = weights["mlp.gate.weight"]
        if importer.int8_fp32_streams:
            states = rest
            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=f"layer_{layer}")
        else:
            shared, *states = rest
        route_plan = nvfp4_route_plan(mixed, router, c, importer.expert_bank, roots, layer,
                                      fp32_router=importer.int8_fp32_streams)
        routed = nvfp4_route_apply(mixed, route_plan, importer.expert_bank.nvfp4, layer,
                                   preactivated=self._preactivate_experts)
        routed = F.tensors.cast(routed, shared.type.dtype)
        # Visit the shared branch first when the gather can overlap it.
        mlp = F.math.add(shared, routed) if importer.hybrid_q6k_q8 else F.math.add(routed, shared)
        return hyper_inject(streams, mlp, injection, c), states

    def _layer_decoder_and_weights(self, decoders, kind, layer_prefix, ordinal, layer, rotary, *, deferred=False):
        importer = self.importer
        if importer.gguf:
            layout = importer.gguf_layer_types(kind, layer_prefix)
            native = {key: self.weight_abi(layer_prefix + key, type_) for key, type_ in layout.items()}
            signature = (kind, deferred, tuple(native.items()))
            if signature not in decoders:
                decoders[signature] = self.decoder(kind, rotary, native_types=native,
                                                   suffix=f"_gguf_{layer}", deferred=deferred)
            decoder, weight_keys, result_types = decoders[signature]
            weights = {key: self.weight_at(layer_prefix + key, type_) for key, type_ in layout.items()}
            return decoder, weight_keys, result_types, weights
        signature = (kind, deferred)
        if signature not in decoders:
            decoders[signature] = self.decoder(kind, rotary, deferred=deferred)
        decoder, weight_keys, result_types = decoders[signature]
        return decoder, weight_keys, result_types, self.dense_layer_weights(kind, layer_prefix, ordinal, layer)

    def _assemble_dflash_taps(self, taps, tap_layers, num_tokens):
        c = self.config
        if num_tokens < PREFILL_MIN_TOKENS:
            joined = F.tensors.concat(*(taps[layer][t] for t in range(num_tokens) for layer in tap_layers), axis=0)
            return F.tensors.reshape(joined, (num_tokens, len(tap_layers) * c.hidden_size), name="dflash_taps")
        return F.tensors.concat(*(taps[layer] for layer in tap_layers), axis=1, name="dflash_taps")

    def forward(self):
        importer = self.importer
        c = self.config
        num_tokens = getattr(importer, "num_tokens", 1)
        ids = self.input("input_ids", tensor_type("int32", (importer.tokens,)), id="input_ids")
        gdn = self.input("gated_delta_net_state", importer.gdn_ref_type, id="gdn_state")
        paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
        index = self.input("qsa_index_state", importer.index_ref_type, id="qsa_index_state")
        params = [ids, gdn, paged, index]
        prefix = importer.model_prefix
        ple_inputs = self._ple_inputs(prefix)
        params.extend(value for rows, history, _ in ple_inputs.values() for value in (rows, history))

        if importer.host_token_embedding:
            embedding_dtype = "float32" if importer.gguf else "bfloat16"
            hidden = self.input("token_embedding_row", tensor_type(embedding_dtype, (importer.tokens, c.hidden_size)),
                                id="token_embedding_row")
            params.append(hidden)

        roots = {}
        if importer.expert_bank:
            for name, root in importer.expert_bank.roots.items():
                if name != "stage_base":
                    roots[name] = self.input(name, tensor_type(root.dtype, root.shape), id=name)
            params.extend(roots.values())

        token_slots = [self.input(f"gdn_token_state_{t}", importer.gdn_config.ref_type, id=f"gdn_token_state_{t}")
                       for t in range(num_tokens - 1 if 1 < num_tokens < PREFILL_MIN_TOKENS else 0)]
        params.extend(token_slots)
        updates = (self.input("gdn_updates", importer.gdn_updates_type, id="gdn_updates"),) if token_slots else ()
        params.extend(updates)
        kept = () if num_tokens < PREFILL_MIN_TOKENS else (
            self.input("kept_rows", importer.kept_rows_type, id="kept_rows"),
            self.input("gate_padding", importer.gate_padding_type, id="gate_padding"))
        params.extend(kept)

        embedding_key = prefix + "embed_tokens.weight"
        embedding_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        if not importer.host_token_embedding:
            embedding = self.weight_at(embedding_key, embedding_type)
            hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, name="token_embedding",
                                    weight_encoding=embedding.metadata.get("gguf_encoding"),
                                    output_data_type=(importer.activation_dtype
                                                      if embedding.metadata.get("gguf_encoding") else None))
        streams = F.tensors.reshape(
            F.tensors.broadcast_to(F.tensors.reshape(hidden, (importer.tokens, 1, c.hidden_size)),
                                   shape=(importer.tokens, c.hc_count, c.hidden_size),
                                   output_dtype=DType.FLOAT32 if importer.int8_fp32_streams else None),
            (importer.tokens, c.hc_width), name="initial_streams")
        cos, sin = None, None
        if importer.counts["full_attention"]:
            cos, sin = F.tensors.get_items(
                F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                      name="position_embeddings"), 0, 1, name_prefix="main_rotary")
        rotary = cos.type if cos is not None else None
        decoders = {}
        mlp_type = None
        pending = ()
        next_history = []
        history_steps = []
        taps = {}
        tap_layers = (
            getattr(importer, "dflash_tap_layers", ())
            if num_tokens > 1 and len(importer.layers) == c.num_hidden_layers else ()
        )
        indices = Counter()
        for layer in importer.layers:
            kind = c.layer_types[layer]
            layer_prefix = f"{prefix}layers.{layer}."
            if layer in ple_inputs:
                if pending:
                    streams = hyper_inject(streams, *pending, c, round_residual_product=True)
                    pending = ()
                streams, history, steps = self._apply_ple_layer(
                    layer, layer_prefix, streams, ple_inputs[layer], kept, num_tokens,
                )
                next_history.append(history)
                if steps is not None:
                    history_steps.append(steps)
            ordinal = indices[kind]
            indices[kind] += 1
            layer_id = F.builtin.scalar_const(tensor_type("int32", ()), ordinal, name=f"layer_{layer}_state_id")
            is_linear = kind == "linear_attention"
            states = (gdn,) if is_linear else (paged, index)
            args = [streams, states[0], layer_id]
            if is_linear:
                args.extend((*token_slots, *updates, *kept))
            else:
                advance = F.builtin.scalar_const(tensor_type("bool", ()),
                                                 indices[kind] == importer.counts[kind])
                args.extend((index, advance, cos, sin))
            args.extend(pending)
            decoder, weight_keys, result_types, weights = self._layer_decoder_and_weights(
                decoders, kind, layer_prefix, ordinal, layer, rotary, deferred=bool(pending),
            )
            for key in weight_keys:
                weight = weights[key]
                args.extend(weight if isinstance(weight, tuple) else (weight,))
            resource = "gated_delta_net_state" if is_linear else "paged_attention_kv_cache"
            call = F.builtin.call(*args, callee=decoder, result_type=TupleType(result_types),
                                  effect=effect("read_write", resource), name=f"layer_{layer}_call",
                                  metadata={"layer_index": layer, "state_layer_index": ordinal})
            fields = F.tensors.get_items(call, *range(len(result_types)), name_prefix=f"layer_{layer}")
            if importer.dflash_verify:
                *fields, tap = fields
                taps[layer] = tap
            streams, states, pending, mlp_type = self._layer_mlp(fields, weights, roots, layer, mlp_type)
            if is_linear:
                gdn, *token_slots = states
            else:
                paged, index = states
            if layer in tap_layers:
                self._record_dflash_tap(taps, layer, streams, num_tokens)

        if num_tokens > 1:
            logits, token = self._decode_head(streams, prefix)
            hidden_streams = (F.tensors.reshape(streams, (num_tokens, c.hc_width), name="hidden_streams"),)
            if tap_layers:
                hidden_streams += (self._assemble_dflash_taps(taps, tap_layers, num_tokens),)
            self.function("main", params, (logits, token, gdn, paged, index, *next_history,
                                           *token_slots, *history_steps, *hidden_streams))
        else:
            self._finish(params, prefix, streams, (gdn, paged, index, *next_history), taps, pending)

    def _layer_mlp(self, fields, weights, roots, layer, mlp_type):
        importer = self.importer
        pending = ()
        if self._share_mlp:
            streams, mixed, injection, *states = fields
            mlp_weights = {key: weight for key, weight in weights.items() if self._mlp_weight(key)}
            if mlp_type is None:
                mlp_type = self._build_shared_mlp(mixed, mlp_weights, roots)
            expert_layer = F.builtin.scalar_const(tensor_type("int32", ()), layer)
            mlp_args = [expert_layer, mixed, *roots.values()]
            for weight in mlp_weights.values():
                mlp_args.extend(weight if isinstance(weight, tuple) else (weight,))
            delta = F.builtin.call(*mlp_args, callee="mlp_layer", result_type=mlp_type,
                                   name=f"layer_{layer}_mlp", metadata={"inline_prefix": f"layer_{layer}"})
            pending = (delta, injection)
        elif importer.expert_bank:
            streams, mixed, injection, *rest = fields
            shared, states = (None, rest) if importer.int8_fp32_streams else (rest[0], rest[1:])
            delta = self._staged_mlp_delta(mixed, weights, roots, layer, prefix=f"layer_{layer}", shared=shared)
            streams = hyper_inject(streams, delta, injection, self.config)
        else:
            streams, *states = fields
        return streams, states, pending, mlp_type

    def _finish(self, params, prefix, streams, state, taps, pending):
        importer = self.importer
        auxiliary = ()
        if importer.dflash_verify:
            hidden = self._head_input(streams, prefix, pending=pending)
            streams = F.tensors.slice(hidden, starts=(-1,), ends=(None,), axes=(0,), name="last_hidden")
            tap_output = F.tensors.concat(*(taps[layer] for layer in importer.dflash_taps), axis=1, name="dflash_taps")
            auxiliary = (tap_output, hidden)
        elif importer.enable_prefill:
            streams = F.tensors.slice(streams, starts=(-1,), ends=(None,), axes=(0,), name="last_streams")
        logits, token = self._decode_head(streams, prefix, mixed=bool(auxiliary))
        self.function("main", params, (logits, token, *state, *auxiliary))

    def _head_input(self, streams, prefix, *, pending=()):
        importer, c = self.importer, self.config
        if pending:
            streams = hyper_inject(streams, *pending, c, round_residual_product=True)
        mixer = {key: self.projection_at(prefix + key, type_, name=key)
                 for key, type_ in c.hc_types("hyper_connection_mixer", inject=False).items()}
        hidden, _ = hyper_mix(streams, mixer, c, inject=False, prefix="hyper_connection_mixer",
                              use_hc_pre=importer.use_hc_pre)
        return hidden

    def _decode_head(self, streams, prefix, *, mixed=False):
        importer, c = self.importer, self.config
        num_tokens = getattr(importer, "num_tokens", 1)
        embedding_key = prefix + "embed_tokens.weight"
        embedding_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        hidden = streams if mixed else self._head_input(streams, prefix)
        if c.tie_word_embeddings and not importer.host_token_embedding:
            head = self.weight_at(embedding_key, embedding_type)
        else:
            head_key = embedding_key if c.tie_word_embeddings else "lm_head.weight"
            head = self.projection_at(head_key, embedding_type, name="lm_head.weight")
        if importer.lm_head_encoding == "Q6_K":
            hidden = F.tensors.cast(hidden, "float32")
        if self._screen_head:
            logits = F.math.block_scaled_matmul(
                hidden, *head, weight_block_n=1, weight_block_k=int8_block_k(*head),
                activation_quantization="none", output_data_type="float32",
                int8_plane_screen=self._screen_head_mode, name="logits")
        else:
            if num_tokens >= PREFILL_MIN_TOKENS:
                hidden = F.tensors.slice(hidden, starts=(num_tokens - 1,), ends=(num_tokens,), axes=(0,))
            logits = linear(hidden, head, output_dtype="float32", name="logits", matrix_cores=False)
        token = F.nn.greedy_sample(logits, name="next_token")
        return logits, token

    def dense_layer_weights(self, kind, layer_prefix, ordinal, layer):
        importer = self.importer
        c = self.config
        groups = importer.int8_projection_groups(kind)
        fused_members = {member for _, members in groups for member in members}
        weights = {
            key: self.projection_at(layer_prefix + key, type_, name=key,
                                    group=None if key in fused_members else {
                                        "name": f"decoder.{kind}.{key}", "index": ordinal,
                                        "count": importer.counts[kind],
                                    })
            for key, type_ in c.weight_types(kind).items()
            if not importer.expert_bank or not key.startswith("mlp.experts.")
        }
        for key, members in groups:
            fields = tuple(weights.pop(member) for member in members)
            if importer.hybrid_q6k_q8 and key == _HYBRID_BA_GROUP[0]:
                weights[key] = F.tensors.concat(*fields, axis=0, name=layer_prefix + key, metadata={
                    "bf16_weight_fp32_gemv": True,
                    "rdata_group": {"name": f"decoder.{kind}.{key}", "index": ordinal,
                                    "count": importer.counts[kind], "sources_by_position": True},
                })
                continue
            q6_k = importer.q6_k_projection(key)
            if q6_k:
                fields = tuple((field,) for field in fields)
            if importer.int8_fp32_streams and key in ("self_attn.qkv_index_proj.weight", _HYBRID_QKV_GROUP[0]):
                query_gate, *remaining = fields
                by_component = []
                for tensor in query_gate:
                    width = tensor.type.shape[-1].fixed_value
                    grouped = F.tensors.reshape(tensor, (c.num_attention_heads, 2, c.head_dim, width))
                    by_component.append(tuple(
                        F.tensors.reshape(F.tensors.slice(grouped, starts=(i,), ends=(i + 1,), axes=(1,)),
                                          (c.query_size, width))
                        for i in (0, 1)))
                fields = (*zip(*by_component, strict=True), *remaining)
            components = ("q6_k",) if q6_k else ("codes", "scales")
            packed = tuple(
                F.tensors.concat(*operands, axis=0, name=f"{layer_prefix}{key}.{component}", metadata={
                    "rdata_group": {"name": f"decoder.{kind}.{key}.{component}", "index": ordinal,
                                    "count": importer.counts[kind], "sources_by_position": True},
                    **({"gguf_encoding": "Q6_K"} if q6_k else {}),
                })
                for component, operands in zip(components, zip(*fields, strict=True), strict=True)
            )
            weights[key] = packed[0] if q6_k else packed
        if not importer.expert_bank:
            packed = weights.pop("mlp.experts.gate_up_proj")
            width = c.intermediate_size
            for part, start in (("gate", 0), ("up", width)):
                weights[f"mlp.experts.{part}_proj"] = F.tensors.slice(
                    packed, starts=(start,), ends=(start + width,), axes=(1,),
                    name=f"layer_{layer}_{part}_bank")
        if kind == "full_attention" and not importer.pack_dense:
            q_gate = F.tensors.reshape(weights["self_attn.q_proj.weight"],
                                       (c.num_attention_heads, 2, c.head_dim, c.hidden_size))
            for offset, part in enumerate(("q", "gate")):
                rows = F.tensors.slice(q_gate, starts=(offset,), ends=(offset + 1,), axes=(1,))
                weights[f"self_attn.{part}_proj.weight"] = F.tensors.reshape(
                    rows, (c.query_size, c.hidden_size))
            index_qk = weights.pop("self_attn.indexer.index_qk_proj.weight")
            split = c.indexer_n_heads * c.indexer_head_dim
            for part, start, end in (("q", 0, split), ("k", split, None)):
                weights[f"self_attn.indexer.{part}_proj.weight"] = F.tensors.slice(
                    index_qk, starts=(start,), ends=(end,), axes=(0,))
        return weights


def _checkpoint_dflash_tap_layers(checkpoint):
    """The target layers a DFlash2 drafter shipped beside the checkpoint reads, or ()."""
    import json

    raw_path = getattr(checkpoint, "root", None) or getattr(checkpoint, "path", None)
    if raw_path is None:
        return ()
    path = Path(raw_path)
    folder = (path if path.is_dir() else path.parent) / "dflash2"
    for meta in sorted(folder.glob("*.onnx.json")) if folder.is_dir() else ():
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        layers = payload.get("target_layer_ids") if isinstance(payload, dict) else None
        if isinstance(layers, list) and layers:
            return tuple(int(layer) for layer in layers)
    return ()
