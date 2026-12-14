# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Eager BF16 oracles for the W4A16 text encoder and condition-prefix cache."""

import json

import torch
from safetensors import safe_open
from torch.nn import functional as F


def dequantize_weights(packed, scales, tensor_scale, *, swizzled):
    """Decode Comfy high-nibble-first E2M1 and preserve BF16 rounding."""
    rows, packed_width = packed.shape
    groups = packed_width // 8
    if swizzled:
        scale_rows = torch.arange(rows, device=packed.device)[:, None]
        scale_cols = torch.arange(groups, device=packed.device)[None, :]
        tile = (scale_rows // 128) * (scales.shape[1] // 4) + scale_cols // 4
        offset = (scale_rows % 32) * 16 + (scale_rows // 32 % 4) * 4 + scale_cols % 4
        scales = scales.bfloat16().flatten()[tile * 512 + offset]
    else:
        scales = scales.bfloat16()
    scales = scales * tensor_scale.bfloat16()
    lut = packed.new_tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.bfloat16,
    )
    weights = torch.empty((rows, packed_width * 2), device=packed.device, dtype=torch.bfloat16)
    weights[:, ::2] = lut[(packed >> 4).int()]
    weights[:, 1::2] = lut[(packed & 15).int()]
    return (weights.reshape(rows, groups, 16) * scales[:, :, None]).flatten(1)


class Weights:
    def __init__(self, checkpoint, device):
        self.checkpoint = checkpoint
        self.device = device

    def __getitem__(self, name):
        return self.checkpoint.get_tensor(name).to(self.device)

    def linear(self, value, name, *, packed=False):
        key = name + ".weight"
        weight = self[key]
        if packed:
            marker = self.checkpoint.get_tensor(name + ".comfy_quant")
            layout = json.loads(bytes(marker.tolist())).get("scale_layout")
            scales = self[key + "_scale"]
            groups = weight.shape[1] // 8
            padded = ((weight.shape[0] + 127) // 128 * 128, (groups + 3) // 4 * 4)
            swizzled = layout == "swizzled" or layout is None and scales.shape == padded
            weight = dequantize_weights(weight, scales, self[key + "_scale_2"], swizzled=swizzled)
        return F.linear(value, weight)


def rms(value, weight, epsilon, *, offset=0):
    x = value.float()
    normalized = x * (x.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    if offset:
        return (normalized * (weight.float() + offset)).bfloat16()
    return normalized.bfloat16() * weight


def causal_attention(q, k, v):
    q, k, v = (x.transpose(0, 1)[None] for x in (q, k, v))
    output = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.shape[1] != k.shape[1])
    return output[0].transpose(0, 1).flatten(1)


@torch.inference_mode()
def text_conditioning(path, ids, table, start, config):
    with safe_open(path, framework="pt") as checkpoint:
        weights = Weights(checkpoint, ids.device)
        # Read only the selected token embedding rows.
        embedding = checkpoint.get_slice("model.embed_tokens.weight")
        x = torch.cat([embedding[i:i + 1] for i in ids.tolist()]).to(ids.device)
        cos, sin = (part[:, None].bfloat16() for part in table.unbind(1))
        head_dim = config["head_dim"]
        eps = config["rms_norm_eps"]
        for layer in range(config["num_hidden_layers"]):
            block = f"model.layers.{layer}"
            attn, mlp = block + ".self_attn", block + ".mlp"
            h = rms(x, weights[block + ".input_layernorm.weight"], eps)
            q, k, v = (weights.linear(h, f"{attn}.{role}_proj", packed=True).unflatten(-1, (-1, head_dim))
                       for role in ("q", "k", "v"))

            def rotary(value, role):
                a, b = rms(value, weights[f"{attn}.{role}_norm.weight"], eps).chunk(2, -1)
                return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

            x = x + weights.linear(causal_attention(rotary(q, "q"), rotary(k, "k"), v),
                                   attn + ".o_proj", packed=True)
            h = rms(x, weights[block + ".post_attention_layernorm.weight"], eps)
            product = F.silu(weights.linear(h, mlp + ".gate_proj", packed=True))
            product = product * weights.linear(h, mlp + ".up_proj", packed=True)
            x = x + weights.linear(product, mlp + ".down_proj", packed=True)
    return x[start:].contiguous()


@torch.inference_mode()
def condition_cache(path, conditioning, table, config):
    with safe_open(path, framework="pt") as checkpoint:
        weights = Weights(checkpoint, conditioning.device)
        eps = config["eps"]
        head_dim = config["attention_head_dim"]
        x = rms(conditioning, weights["txt_in.text_norm.weight"], eps, offset=1)
        x = weights.linear(F.gelu(weights.linear(x, "txt_in.in_layer"), approximate="tanh"), "txt_in.out_layer")
        time_in = "time_text_embed.timestep_embedder.linear_1"
        width, channels = checkpoint.get_slice(time_in + ".weight").get_shape()
        time = x.new_zeros((1, channels))
        time[:, :channels // 2] = 1
        temb = weights.linear(F.silu(weights.linear(time, time_in)), "time_text_embed.timestep_embedder.linear_2")
        s1, g1, s2, g2 = weights.linear(F.silu(temb), "modulation.1").chunk(4, -1)
        cos, sin = (part[:, None] for part in table.unbind(1))
        phase = torch.complex(cos, sin)
        keys, values = [], []
        for layer in range(config["num_layers"]):
            block = f"transformer_blocks.{layer}"
            attn = block + ".attn"
            h = F.layer_norm(x, (width,), eps=eps) * (1 + s1)
            q, k, v = (weights.linear(h, f"{attn}.to_{role}", packed=True).unflatten(-1, (-1, head_dim))
                       for role in ("q", "k", "v"))

            def rotary(value, role):
                normalized = rms(value, weights[f"{attn}.norm_{role}.weight"], eps)
                pairs = torch.view_as_complex(normalized.float().unflatten(-1, (-1, 2)))
                return torch.view_as_real(pairs * phase).flatten(-2).bfloat16()

            k = rotary(k, "k")
            keys.append(k)
            values.append(v)
            attended = causal_attention(rotary(q, "q"), k, v)
            x = x + g1.tanh() * weights.linear(attended, attn + ".to_out.0", packed=True)
            h = F.layer_norm(x, (width,), eps=eps) * (1 + s2)
            gate, up = weights.linear(h, block + ".img_mlp.gate_up", packed=True).chunk(2, -1)
            x = x + g2.tanh() * weights.linear(F.silu(gate) * up, block + ".img_mlp.out", packed=True)
    return torch.stack(keys), torch.stack(values)
