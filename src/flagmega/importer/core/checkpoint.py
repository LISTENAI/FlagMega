# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IR-typed checkpoint access and model-specific storage bindings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import (
    CheckpointStorage,
    DictStorage,
    GgufStorage,
    RawTensorMeta,
    SafetensorsStorage,
)
from flagmega.io.checkpoint_storage import (
    TensorByteRange as TensorByteRange,
)
from flagmega.ir import DType, tensor_type


@dataclass(frozen=True)
class TensorInfo:
    key: str
    dtype: DType
    shape: tuple[int, ...]
    source: str
    data_offsets: tuple[int, int] | None = None
    quant_type: str | None = None
    physical_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise ImporterError(f"Tensor {self.key!r} has an invalid dtype descriptor.")
        raw = self._to_raw()
        for name in ("shape", "data_offsets", "physical_shape"):
            object.__setattr__(self, name, getattr(raw, name))

    def _to_raw(self) -> RawTensorMeta:
        return RawTensorMeta(self.key, self.dtype.value, self.shape, self.source,
                             self.data_offsets, self.quant_type, self.physical_shape)

    @property
    def storage_type(self):
        """Exact packed storage type; logical dimensions remain in TensorInfo."""
        if self.quant_type is not None:
            if self.physical_shape is None:
                raise ImporterError(f"Quantized tensor {self.key!r} requires a physical shape.")
            return tensor_type(DType.UINT8, self.physical_shape)
        return tensor_type(self.dtype, self.shape)


class Checkpoint(CheckpointStorage, Protocol):
    @property
    def keys(self) -> tuple[str, ...]: ...

    def tensor_info(self, key: str) -> TensorInfo: ...

    def quantization_of(self, key: str) -> str | None: ...


class _TypedCheckpoint(CheckpointStorage):
    def tensor_info(self, key: str) -> TensorInfo:
        raw = self.raw_tensor_meta(key)
        return TensorInfo(raw.key, DType(raw.dtype_name), raw.shape, raw.source,
                          raw.data_offsets, raw.quant_type, raw.physical_shape)


class DirectoryCheckpoint(SafetensorsStorage, _TypedCheckpoint):
    def __init__(self, root: str | Path, *, integrity_report: str | Path | None = None) -> None:
        super().__init__(root)
        if self._single_shard and not self._config:
            from flagmega.importer.models.qwen_image_21 import identify_component

            self._config = identify_component(self.keys)
        if integrity_report is not None:
            self.attach_integrity_report(integrity_report)

    def quantization_of(self, key: str) -> str | None:
        """Return the encoding while tensor_info describes physical storage."""
        info = self.tensor_info(key)
        if info.dtype != DType.UINT8 or not key.endswith(".weight"):
            return None
        from flagmega.importer.formats.nvfp4 import nvfp4_layout

        return "nvfp4" if nvfp4_layout(self, key) is not None else None


class MemoryCheckpoint(DictStorage, _TypedCheckpoint):
    def __init__(
        self, config: Mapping[str, Any], tensors: Mapping[str, TensorInfo], values: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(config, {key: info._to_raw() for key, info in tensors.items()}, values)

    def quantization_of(self, key: str) -> None:
        self.raw_tensor_meta(key)
        return None


class GGUFCheckpoint(GgufStorage, _TypedCheckpoint):
    _QWEN_PREFIX = "model.language_model."
    _HYBRID_ARCHITECTURES = frozenset({"qwen35", "qwen3next"})
    # GGUF tensor names below ``blk.<layer>.`` and their Hugging Face names below ``layers.<layer>.``.
    _LAYER_TENSORS = {
        "attn_norm.weight": "input_layernorm.weight",
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "nextn.eh_proj.weight": "nextn.eh_proj.weight",
        "nextn.enorm.weight": "nextn.enorm.weight",
        "nextn.hnorm.weight": "nextn.hnorm.weight",
        "nextn.shared_head_norm.weight": "nextn.shared_head_norm.weight",
        "nextn.embed_tokens.weight": "nextn.embed_tokens.weight",
        "nextn.shared_head_head.weight": "nextn.shared_head_head.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
        "ffn_gate_exps.weight": "mlp.experts.gate_proj.weight",
        "ffn_up_exps.weight": "mlp.experts.up_proj.weight",
        "ffn_down_exps.weight": "mlp.experts.down_proj.weight",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    }

    def _configure_tensors(self, architecture: str) -> None:
        self._aliases = self._build_aliases()
        if architecture == "qwen4exp":
            for key, name in tuple(self._aliases.items()):
                if key.endswith(".in_proj_ba.weight"):
                    rows = int(self._raw[name].shape[1])
                    if not rows or rows % 2:
                        raise ImporterError(f"Qwen4 beta/alpha projection {name!r} must have two equal row groups.")
                    for part, rowslice in (("b", slice(0, rows // 2)), ("a", slice(rows // 2, rows))):
                        alias = key.removesuffix("ba.weight") + part + ".weight"
                        self._aliases[alias] = name
                        self._row_slices[alias] = rowslice
        for canonical, raw in self._aliases.items():
            if (
                architecture == "qwen4exp"
                or not canonical.endswith(".weight")
                or canonical.endswith("embed_tokens.weight")
            ):
                continue
            raw_tensor = self._raw.get(raw)
            if raw_tensor is not None and str(raw_tensor.tensor_type.name) in self._QUANTIZED:
                self._virtual_scales[canonical[:-len("weight")] + "weight_scale_inv"] = canonical

    def _tensor_shapes(self, key, shape, physical_shape):
        if key.endswith(("linear_attn.conv1d.weight", ".ple.conv1d.weight")) and len(shape) == 2:
            # GGUF writes this [out_channels, kernel] tensor with reversed
            # dimensions.  The importer contract is HF's [out, 1, kernel].
            shape = (shape[0], 1, shape[1])
        if key.endswith(".mlp.shared_expert_gate.weight") and len(shape) == 1:
            shape = (1, *shape)
            physical_shape = (1, *physical_shape)
        return shape, physical_shape

    def _external_transform(self, key):
        if key in self._aliases and self._config["model_type"] != "qwen3":
            if key.endswith("linear_attn.A_log"):
                return "log_neg"
            if (key.endswith(("norm.weight", ".ple.norm_key.weight", ".ple.norm_query.weight",
                              ".ple.norm_conv.weight")) and not key.endswith("linear_attn.norm.weight")):
                return "subtract_one"
        return "identity"

    def _transform_loaded_values(self, key, values):
        # GGML stores the actual decay coefficient and RMS multiplier.
        transform = self._external_transform(key)
        if transform == "log_neg":
            import numpy as np

            if not np.all(values < 0):
                raise ImporterError(f"GGUF SSM decay {key!r} must be strictly negative.")
            return np.log(-values)
        if transform == "subtract_one":
            return values - 1.0
        return values

    def quantization_of(self, key: str) -> str | None:
        return self.raw_tensor_meta(key).quant_type

    def _build_config(self) -> dict[str, Any]:
        arch = str(self._metadata("general.architecture", ""))
        if arch == "qwen3":
            return self._build_qwen3_config()
        if arch == "dflash":
            return self._build_dflash_config()
        if arch == "qwen35moe":
            return self._build_qwen35moe_config()
        if arch == "qwen4exp":
            from flagmega.importer.models.qwen4_moe.gguf import config_from_gguf
            return config_from_gguf(self)
        if arch not in self._HYBRID_ARCHITECTURES:
            raise ImporterError(
                f"Unsupported GGUF checkpoint architecture {arch!r}; expected qwen3, qwen35, qwen35moe, qwen3next, "
                f"qwen4exp or dflash."
            )
        hidden = _gguf_positive_int(self._metadata(f"{arch}.embedding_length"), "embedding_length")
        intermediate = _gguf_positive_int(
            self._metadata(f"{arch}.feed_forward_length", self._metadata(f"{arch}.expert_feed_forward_length")),
            "feed_forward_length",
        )
        layers = _gguf_positive_int(self._metadata(f"{arch}.block_count"), "block_count")
        inner = _gguf_positive_int(self._metadata(f"{arch}.ssm.inner_size"), "ssm.inner_size")
        key_heads = _gguf_positive_int(self._metadata(f"{arch}.ssm.group_count"), "ssm.group_count")
        value_dim = inner
        # Qwen3.8 stores [2 * key_dim + value_dim, hidden] in GGUF's logical
        # (reversed) shape.  Derive the remaining head geometry from layer 0
        # instead of hard-coding a model revision.
        qkv = self._raw.get("blk.0.attn_qkv.weight")
        if qkv is None:
            raise ImporterError("GGUF checkpoint is missing blk.0.attn_qkv.weight.")
        qkv_out = int(qkv.shape[1])
        if (qkv_out - value_dim) % 2:
            raise ImporterError("GGUF QKV output must contain equally sized query and key projections.")
        key_dim = (qkv_out - value_dim) // 2
        if key_dim <= 0 or key_dim % key_heads:
            raise ImporterError("GGUF Qwen3.8 QKV shape is incompatible with ssm.group_count.")
        key_head_dim = key_dim // key_heads
        value_heads = _gguf_positive_int(
            self._metadata(f"{arch}.ssm.time_step_rank", value_dim // key_head_dim),
            "ssm.time_step_rank",
        )
        if value_dim % value_heads:
            raise ImporterError("GGUF SSM inner size must divide into complete value heads.")
        layers -= int(self._metadata(f"{arch}.nextn_predict_layers", 0))
        if layers <= 0:
            raise ImporterError("GGUF checkpoint must contain at least one decoder layer beyond MTP.")
        interval = _gguf_positive_int(self._metadata(f"{arch}.full_attention_interval", 4), "full_attention_interval")
        vocab = self._metadata("tokenizer.ggml.tokens")
        vocab_size = len(vocab) if isinstance(vocab, list) else int(self._raw["token_embd.weight"].shape[1])
        text = {
            "layer_types": ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)],
            "vocab_size":
            vocab_size,
            "num_hidden_layers":
            layers,
            "hidden_size":
            hidden,
            "intermediate_size":
            intermediate,
            "linear_num_key_heads":
            key_heads,
            "linear_num_value_heads":
            value_heads,
            "linear_key_head_dim":
            key_head_dim,
            "linear_value_head_dim":
            value_dim // value_heads,
            "linear_conv_kernel_dim":
            _gguf_positive_int(self._metadata(f"{arch}.ssm.conv_kernel"), "ssm.conv_kernel"),
            "rms_norm_eps":
            float(self._metadata(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            "pad_token_id":
            self._metadata("tokenizer.ggml.padding_token_id"),
            "num_attention_heads":
            self._metadata(f"{arch}.attention.head_count"),
            "num_key_value_heads":
            self._metadata(f"{arch}.attention.head_count_kv"),
            "head_dim":
            self._metadata(f"{arch}.attention.key_length"),
            "rope_theta":
            self._metadata(f"{arch}.rope.freq_base", 10000000.0),
            "partial_rotary_factor":
            float(self._metadata(f"{arch}.rope.dimension_count", 64)) /
            int(self._metadata(f"{arch}.attention.key_length", 256)),
        }
        return {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": text,
            "quantization_config": {
                "quant_method": "gguf",
                "activation_scheme": "native",
                "fmt": "IQ4_XS/Q4_K",
                "weight_block_size": [128, 128],
            },
            "gguf": {
                "path": self.path.name, "architecture": arch, "value_head_order":
                "grouped" if arch == "qwen3next" else "tiled",
                "nextn_predict_layers": int(self._metadata(f"{arch}.nextn_predict_layers", 0)),
            },
        }

    def _build_qwen3_config(self) -> dict[str, Any]:
        def positive(name, default=None):
            return _gguf_positive_int(self._metadata("qwen3." + name, default), name)

        hidden = positive("embedding_length")
        heads = positive("attention.head_count")
        kv_heads = positive("attention.head_count_kv", heads)
        head_dim = positive("attention.key_length", hidden // heads)
        if heads % kv_heads:
            raise ImporterError("GGUF Qwen3 attention heads must be divisible by KV heads.")
        if positive("attention.value_length", head_dim) != head_dim:
            raise ImporterError("GGUF Qwen3 key and value head dimensions must match.")
        embedding = self._raw.get("token_embd.weight")
        if embedding is None or len(embedding.shape) != 2 or int(embedding.shape[0]) != hidden:
            raise ImporterError("GGUF Qwen3 token embedding must be a matrix with embedding_length columns.")
        return {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": _gguf_positive_int(embedding.shape[1], "vocab_size"),
            "num_hidden_layers": positive("block_count"),
            "hidden_size": hidden,
            "intermediate_size": positive("feed_forward_length"),
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": float(self._metadata("qwen3.attention.layer_norm_rms_epsilon", 1e-6)),
            "rope_theta": float(self._metadata("qwen3.rope.freq_base", 1000000.0)),
            "max_position_embeddings": positive("context_length"),
            # GGUF padding is tokenizer metadata, not a zero embedding row.
            "pad_token_id": None,
            "tie_word_embeddings": "output.weight" not in self._raw,
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": False,
            "quantization_config": {"quant_method": "gguf", "activation_scheme": "native"},
            "gguf": {
                "path": self.path.name,
                "architecture": "qwen3",
                "padding_token_id": self._metadata("tokenizer.ggml.padding_token_id"),
            },
        }

    def _build_dflash_config(self) -> dict[str, Any]:
        # DFlash borrows embeddings/head from a separately bound target model;
        # unlike Qwen, it need not contain token_embd or any recurrent tensors.
        required = ("embedding_length", "feed_forward_length", "block_count",
                    "attention.head_count", "attention.head_count_kv", "attention.key_length")
        text = {key: _gguf_positive_int(self._metadata("dflash." + key), key) for key in required}
        targets = self._metadata("dflash.target_layers")
        if not isinstance(targets, (list, tuple)) or not targets or any(
                type(x) is not int or x < 0 for x in targets) or len(set(targets)) != len(targets):
            raise ImporterError("DFlash requires nonempty distinct nonnegative dflash.target_layers.")
        if text["attention.head_count"] % text["attention.head_count_kv"]:
            raise ImporterError("DFlash attention heads must be divisible by KV heads.")
        epsilon = float(self._metadata("dflash.attention.layer_norm_rms_epsilon", 1e-6))
        import math
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ImporterError("DFlash RMS epsilon must be finite and positive.")
        options = {}
        for key in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
            value = self._metadata("dflash." + key, 0)
            if type(value) is not int or value < 0:
                raise ImporterError(f"DFlash {key} must be a nonnegative integer.")
            options[key] = value
        return {"model_type": "dflash", "architectures": ["DFlashForCausalLM"],
                "gguf": {"architecture": "dflash", "path": self.path.name},
                "text_config": {**text, "rms_norm_eps": epsilon},
                "dflash": {**options, "target_layers": tuple(targets),
                           "hidden_act": self._metadata("dflash.hidden_act", "silu")}}

    def _build_qwen35moe_config(self) -> dict[str, Any]:
        arch = str(self._metadata("general.architecture", ""))
        hidden = _gguf_positive_int(self._metadata(f"{arch}.embedding_length"), "embedding_length")
        experts = _gguf_positive_int(self._metadata(f"{arch}.expert_count"), "expert_count")
        used = _gguf_positive_int(self._metadata(f"{arch}.expert_used_count"), "expert_used_count")
        moe_intermediate = _gguf_positive_int(self._metadata(f"{arch}.expert_feed_forward_length"),
                                              "expert_feed_forward_length")
        shared_intermediate = _gguf_positive_int(
            self._metadata(f"{arch}.expert_shared_feed_forward_length", moe_intermediate),
            "expert_shared_feed_forward_length")
        layers = _gguf_positive_int(self._metadata(f"{arch}.block_count"), "block_count")
        inner = _gguf_positive_int(self._metadata(f"{arch}.ssm.inner_size"), "ssm.inner_size")
        key_heads = _gguf_positive_int(self._metadata(f"{arch}.ssm.group_count"), "ssm.group_count")
        value_dim = inner
        # Same QKV geometry contract as the dense hybrid archs: layer 0 is a
        # GDN layer and carries [2 * key_dim + value_dim, hidden].
        qkv = self._raw.get("blk.0.attn_qkv.weight")
        if qkv is None:
            raise ImporterError("GGUF checkpoint is missing blk.0.attn_qkv.weight.")
        qkv_out = int(qkv.shape[1])
        if (qkv_out - value_dim) % 2:
            raise ImporterError("GGUF QKV output must contain equally sized query and key projections.")
        key_dim = (qkv_out - value_dim) // 2
        if key_dim <= 0 or key_dim % key_heads:
            raise ImporterError("GGUF Qwen3.5 MoE QKV shape is incompatible with ssm.group_count.")
        key_head_dim = key_dim // key_heads
        value_heads = _gguf_positive_int(
            self._metadata(f"{arch}.ssm.time_step_rank", value_dim // key_head_dim),
            "ssm.time_step_rank",
        )
        if value_dim % value_heads:
            raise ImporterError("GGUF SSM inner size must divide into complete value heads.")
        layers -= int(self._metadata(f"{arch}.nextn_predict_layers", 0))
        if layers <= 0:
            raise ImporterError("GGUF checkpoint must contain at least one decoder layer beyond MTP.")
        interval = _gguf_positive_int(self._metadata(f"{arch}.full_attention_interval", 4), "full_attention_interval")
        vocab = self._metadata("tokenizer.ggml.tokens")
        vocab_size = len(vocab) if isinstance(vocab, list) else int(self._raw["token_embd.weight"].shape[1])
        text = {
            "layer_types": ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)],
            "vocab_size": vocab_size,
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "intermediate_size": moe_intermediate,
            "moe_intermediate_size": moe_intermediate,
            "shared_expert_intermediate_size": shared_intermediate,
            "num_experts": experts,
            "num_experts_per_tok": used,
            "linear_num_key_heads": key_heads,
            "linear_num_value_heads": value_heads,
            "linear_key_head_dim": key_head_dim,
            "linear_value_head_dim": value_dim // value_heads,
            "linear_conv_kernel_dim":
            _gguf_positive_int(self._metadata(f"{arch}.ssm.conv_kernel"), "ssm.conv_kernel"),
            "rms_norm_eps":
            float(self._metadata(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            "pad_token_id": self._metadata("tokenizer.ggml.padding_token_id"),
            "num_attention_heads": self._metadata(f"{arch}.attention.head_count"),
            "num_key_value_heads": self._metadata(f"{arch}.attention.head_count_kv"),
            "head_dim": self._metadata(f"{arch}.attention.key_length"),
            "rope_theta": self._metadata(f"{arch}.rope.freq_base", 10000000.0),
            "partial_rotary_factor":
            float(self._metadata(f"{arch}.rope.dimension_count", 64)) /
            int(self._metadata(f"{arch}.attention.key_length", 256)),
            "tie_word_embeddings": "output.weight" not in self._raw,
        }
        return {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "text_config": text,
            "quantization_config": {
                "quant_method": "gguf",
                "activation_scheme": "native",
                "fmt": "/".join(sorted({str(t.tensor_type.name) for t in self._raw.values()
                                        if str(t.tensor_type.name) in self._QUANTIZED})),
            },
            "gguf": {"path": self.path.name, "architecture": arch, "value_head_order": "tiled"},
        }

    def _build_aliases(self) -> dict[str, str]:
        aliases: dict[str, str] = {}
        if self._metadata("general.architecture") == "qwen4exp":
            from flagmega.importer.models.qwen4_moe.gguf import tensor_aliases
            return tensor_aliases(self._raw, self._QWEN_PREFIX, self._metadata("qwen4exp.ple.layers", ()))
        if self._metadata("general.architecture") == "dflash":
            return aliases  # DFlash norms are GGML multipliers, not Qwen zero-centred HF weights.
        return self._layer_aliases("model." if self._metadata("general.architecture") == "qwen3" else self._QWEN_PREFIX)

    def _layer_aliases(self, prefix: str) -> dict[str, str]:
        aliases: dict[str, str] = {}
        for raw in self._raw:
            if raw == "output.weight":
                aliases["lm_head.weight"] = raw
                continue
            if raw == "output_norm.weight":
                aliases[prefix + "norm.weight"] = raw
                continue
            if raw == "token_embd.weight":
                aliases[prefix + "embed_tokens.weight"] = raw
                continue
            if not raw.startswith("blk."):
                continue
            parts = raw.split(".")
            if len(parts) < 3:
                continue
            try:
                layer = int(parts[1])
            except ValueError:
                continue
            tail = ".".join(parts[2:])
            mapped = self._LAYER_TENSORS.get(tail)
            if mapped is not None:
                aliases[f"{prefix}layers.{layer}.{mapped}"] = raw
        return aliases


def checkpoint_from_path(path: str | Path, *, in_place_gguf: bool = False) -> Checkpoint:
    """Open a safetensors directory, safetensors file, GGUF file, or INT4 ONNX directory."""

    value = Path(path)
    if in_place_gguf:
        if not (value.is_file() and value.suffix.lower() == ".gguf"):
            raise ImporterError("--in-place-gguf requires a .gguf checkpoint file.")
        from flagmega.importer.gguf_in_place import InPlaceGGUFCheckpoint

        return InPlaceGGUFCheckpoint(value)
    if value.is_file() and value.suffix.lower() == ".gguf":
        try:
            return GGUFCheckpoint(value)
        except ImporterError as error:
            if "Unsupported GGUF checkpoint architecture" not in str(error):
                raise
            from flagmega.importer.gguf_in_place import InPlaceGGUFCheckpoint

            return InPlaceGGUFCheckpoint(value)
    from flagmega.importer.formats.onnx_int4 import OnnxInt4Checkpoint

    if OnnxInt4Checkpoint.accepts(value):
        return OnnxInt4Checkpoint(value)
    return DirectoryCheckpoint(value)


def _gguf_positive_int(value: Any, name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ImporterError(f"GGUF metadata {name!r} must be a positive integer.") from error
    if result <= 0:
        raise ImporterError(f"GGUF metadata {name!r} must be positive, got {result}.")
    return result


SafetensorsCheckpoint = DirectoryCheckpoint
GgufCheckpoint = GGUFCheckpoint
