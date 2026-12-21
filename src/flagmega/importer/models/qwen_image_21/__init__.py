# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one Qwen Image 2.1 text-to-image components."""

from flagmega import ir
from flagmega.errors import ImporterError
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.formats.nvfp4 import nvfp4_layout

F = ir.F
TEXT = "qwen3_vl"
DIT = "qwen_image_21_dit"
VAE = "qwen_image_21_vae"


def identify_component(keys):
    keys = set(keys)
    if {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.comfy_quant"} <= keys:
        return {"model_type": TEXT}
    if {"txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.img_mlp.gate_up.weight"} <= keys:
        return {"model_type": DIT}
    if {"conv2.weight", "decoder.conv1.weight", "decoder.head.2.weight"} <= keys:
        return {"model_type": VAE}
    return {}


def _extent(value):
    return tuple(d.fixed_value if d.is_fixed else d for d in value.type.shape)


def _slice(value, start, end, axis=-1):
    return F.tensors.slice(value, starts=(start,), ends=(end,), axes=(axis,))


def _broadcast(value, like):
    return F.tensors.broadcast_to(value, shape=_extent(like))


def _splat(shape, value, dtype="bfloat16"):
    return F.builtin.splat_const(ir.tensor_type(dtype, shape), value)


def _matrix_chunks(value, count):
    width = _extent(value)[-1] // count
    return tuple(_slice(value, i * width, (i + 1) * width) for i in range(count))


class _Component(ir.Module):
    def __init__(self, source, kind, rows, revision, *, entry="main", **metadata):
        super().__init__(dialect="high_level", stage="imported", entry=entry, metadata={
            # These primitives use a complete local tensor. Independent tiles
            # get their own CTAs after the buffer planner selects one owner.
            "execution_mesh": 1, "kernel_program_kind": "ordinary",
            "model_type": kind, **metadata,
        })
        self.source = source
        self.kind = kind
        self.rows = rows
        self.revision = revision
        self._parameters = {}

    def input(self, name, shape, dtype="bfloat16"):
        return super().input(name, ir.tensor_type(dtype, shape), id=name)

    def parameter(self, key):
        if key not in self._parameters:
            info = self.source.tensor_info(key)
            self._parameters[key] = self.weight(key, ir.tensor_type(info.dtype, info.shape),
                                                source=info.source, key=key)
        return self._parameters[key]

    def linear(self, value, prefix, *, quantized=False):
        key = prefix + ".weight"
        weight = self.parameter(key)
        if quantized:
            layout = nvfp4_layout(self.source, key)
            if layout is None:
                raise ImporterError(f"Expected a Comfy NVFP4 matrix for {key}.")
            return F.nn.block_scaled_fp4_matmul(
                value, weight, self.parameter(layout.block_scale), self.parameter(layout.tensor_scale),
                swizzled=layout.swizzled)
        return F.nn.dense_projection(value, weight)

    def rms(self, value, path, epsilon, **attrs):
        return F.nn.row_normalize(value, self.parameter(path + ".weight"), mode="rms", epsilon=epsilon, **attrs)

    def import_module(self):
        self._parameters.clear()
        return ir.verify_module(attach_import_source_locations(
            self.build(), architecture=self.kind, revision=self.revision))


class _Text(_Component):
    def __init__(self, source, revision, *, batch):
        cfg = source.config.get("text_config", source.config)
        self.head_width = int(cfg.get("head_dim", 128))
        self.heads = int(cfg.get("num_attention_heads", 32))
        self.kv_heads = int(cfg.get("num_key_value_heads", 8))
        self.layers = int(cfg.get("num_hidden_layers", 36))
        self.epsilon = float(cfg.get("rms_norm_eps", 1e-6))
        super().__init__(source, TEXT, batch.tokens, revision, component="text_encoder_prefill",
                         shape_bucket=batch.declaration(logits=False, sequences=False),
                         rope_theta=float(cfg.get("rope_theta", 5_000_000.)), head_dim=self.head_width)

    def forward(self):
        ids = self.input("input_ids", (self.rows,), "int32")
        rotary = self.input("rotary_cos_sin", (self.rows, 2, self.head_width // 2), "float32")
        x = F.nn.embedding(ids, self.parameter("model.embed_tokens.weight"))
        hidden = _extent(x)[-1]
        for layer in range(self.layers):
            prefix = f"model.layers.{layer}"
            norm = self.rms(x, prefix + ".input_layernorm", self.epsilon, round_before_weight=True)
            attn = prefix + ".self_attn"
            projected = []
            for role, heads in (("q", self.heads), ("k", self.kv_heads), ("v", self.kv_heads)):
                value = self.linear(norm, f"{attn}.{role}_proj", quantized=True)
                value = F.tensors.reshape(value, (self.rows, heads, self.head_width))
                if role != "v":
                    value = self.rms(value, f"{attn}.{role}_norm", self.epsilon, round_before_weight=True)
                    value = F.nn.rotary_pairs(value, rotary, interleaved=False, round_products=True)
                projected.append(value)
            attention = F.nn.sequence_attention(*projected, causal=True)
            attention = F.tensors.reshape(attention, (self.rows, self.heads * self.head_width))
            x = F.math.add(x, self.linear(attention, attn + ".o_proj", quantized=True))
            norm = self.rms(x, prefix + ".post_attention_layernorm", self.epsilon, round_before_weight=True)
            mlp = prefix + ".mlp"
            gate = self.linear(norm, mlp + ".gate_proj", quantized=True)
            up = self.linear(norm, mlp + ".up_proj", quantized=True)
            x = F.math.add(x, self.linear(F.math.mul(F.math.silu(gate), up), mlp + ".down_proj",
                                          quantized=True))
        result = F.tensors.reshape(x, (self.rows, hidden), name="hidden_states")
        self.function("main", (ids, rotary), (result,))


class _DiT(_Component):
    def __init__(self, source, revision, *, batch):
        cfg = source.config
        self.layers = int(cfg.get("num_layers", 32))
        self.heads = int(cfg.get("num_attention_heads", 32))
        self.dim = int(cfg.get("attention_head_dim", 128))
        self.width = self.heads * self.dim
        self.context = int(cfg.get("context_in_dim", 4096))
        self.channels = int(cfg.get("in_channels", 64))
        self.height = int(cfg.get("latent_height", 64))
        self.image_width = int(cfg.get("latent_width", 64))
        self.epsilon = float(cfg.get("eps", 1e-6))
        axes = tuple(cfg.get("axes_dims_rope", (16, 56, 56)))
        if (cfg.get("patch_size", 1) != 1 or cfg.get("causal_condition", True) is not True
                or len(axes) != 3 or any(a <= 0 or a % 2 for a in axes) or sum(axes) != self.dim):
            raise ImporterError("T2I requires patch size one, causal conditioning, and three even RoPE axes.")
        prefix_rows = ir.DimVar("prefix_tokens", 1, batch.max_batched_tokens)
        super().__init__(
            source, DIT, prefix_rows, revision, entry="denoise_step", component="dit",
            axes_dims_rope=axes, latent_height=self.height, latent_width=self.image_width,
            layers=self.layers, heads=self.heads, head_dim=self.dim,
            model_entries=("encode_condition", "denoise_step"),
            shape_bucket=batch.declaration(logits=False, sequences=False, token_axis="prefix_tokens"),
        )

    def forward(self):
        self._build_entry(conditioning=True)
        self._build_entry(conditioning=False)

    def _build_entry(self, *, conditioning):
        prefix_rows = self.rows
        rows = prefix_rows if conditioning else self.height * self.image_width
        if conditioning:
            context = self.input("hidden_states", (rows, self.context))
            rotary = self.input("condition_rotary_cos_sin" if conditioning else "rotary_cos_sin",
                                (rows, 2, self.dim // 2), "float32")
            parameters = (context, rotary)
            sigma = _splat((1,), 0., "float32")
            x = self.rms(context, "txt_in.text_norm", self.epsilon, weight_offset=1.)
            x = self.linear(x, "txt_in.in_layer")
            x = self.linear(F.nn.pointwise_activation(x, mode="gelu_tanh"), "txt_in.out_layer")
        else:
            latent = self.input("noisy_latent_tokens", (rows, self.channels))
            sigma = self.input("sigma", (1,), "float32")
            rotary = self.input("condition_rotary_cos_sin" if conditioning else "rotary_cos_sin",
                                (rows, 2, self.dim // 2), "float32")
            cache_shape = (prefix_rows, self.layers, self.heads, self.dim)
            cond_k = self.input("cond_k", cache_shape)
            cond_v = self.input("cond_v", cache_shape)
            parameters = (latent, sigma, rotary, cond_k, cond_v)
            x = self.linear(latent, "img_in")

        ts = "time_text_embed.timestep_embedder"
        time_width = self.source.tensor_info(ts + ".linear_1.weight").shape[1]
        time = F.nn.timestep_features(sigma, width=time_width)
        temb = self.linear(F.math.silu(self.linear(time, ts + ".linear_1")), ts + ".linear_2")
        modulation = F.math.silu(temb)
        s1, g1, s2, g2 = _matrix_chunks(self.linear(modulation, "modulation.1"), 4)
        one = _splat((1, self.width), 1.)
        s1, s2 = F.math.add(s1, one), F.math.add(s2, one)
        g1, g2 = (F.nn.pointwise_activation(g, mode="tanh") for g in (g1, g2))

        def modulate(value, scale):
            normalized = F.nn.row_normalize(value, mode="layer", epsilon=self.epsilon)
            return F.math.mul(normalized, _broadcast(scale, normalized))

        keys, values = [], []
        for layer in range(self.layers):
            block = f"transformer_blocks.{layer}"
            attn = block + ".attn"
            normalized = modulate(x, s1)

            def project(role, normalized=normalized, attn=attn):
                value = self.linear(normalized, f"{attn}.to_{role}", quantized=True)
                value = F.tensors.reshape(value, (rows, self.heads, self.dim))
                if role != "v":
                    value = self.rms(value, f"{attn}.norm_{role}", self.epsilon, round_before_weight=True)
                    value = F.nn.rotary_pairs(value, rotary, interleaved=True)
                return value

            k, v = project("k"), project("v")
            if conditioning:
                keys.append(F.tensors.reshape(k, (rows, 1, self.heads, self.dim)))
                values.append(F.tensors.reshape(v, (rows, 1, self.heads, self.dim)))
                if layer == self.layers - 1:
                    break
            else:
                def layer_cache(cache, layer=layer):
                    return F.tensors.reshape(_slice(cache, layer, layer + 1, 1),
                                             (prefix_rows, self.heads, self.dim))
            prefix_kv = () if conditioning else (layer_cache(cond_k), layer_cache(cond_v))
            attended = F.nn.sequence_attention(project("q"), k, v, *prefix_kv, causal=conditioning)
            attn_out = self.linear(F.tensors.reshape(attended, (rows, self.width)), attn + ".to_out.0",
                                   quantized=True)
            x = F.math.add(x, F.math.mul(attn_out, _broadcast(g1, attn_out)))
            fused = self.linear(modulate(x, s2), block + ".img_mlp.gate_up", quantized=True)
            gate, up = _matrix_chunks(fused, 2)
            mlp = self.linear(F.math.mul(F.math.silu(gate), up), block + ".img_mlp.out", quantized=True)
            x = F.math.add(x, F.math.mul(mlp, _broadcast(g2, mlp)))

        if conditioning:
            def stack(items, name):
                return (F.tensors.concat(*items, axis=1, name=name) if len(items) > 1
                        else F.tensors.reshape(items[0], _extent(items[0]), name=name))
            outputs = (stack(keys, "encoded_k"), stack(values, "encoded_v"))
        else:
            scale = F.math.add(self.linear(modulation, "norm_out.linear"), one)
            velocity = self.linear(modulate(x, scale), "proj_out")
            outputs = (F.tensors.reshape(velocity, _extent(velocity), name="velocity"),)
        self.function("encode_condition" if conditioning else "denoise_step", parameters, outputs)


def import_text(source, revision, *, batch):
    return _Text(source, revision, batch=batch).import_module()


def import_dit(source, revision, *, batch):
    return _DiT(source, revision, batch=batch).import_module()


def import_vae(source, revision, *, batch):
    from flagmega.importer.models.qwen_image_21.vae import Decoder

    return Decoder(source, revision).import_module()


def reject_layer(source, layer, revision, **options):
    raise ImporterError("Image pipeline components require --full-model.")
