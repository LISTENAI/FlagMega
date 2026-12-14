"""Resident Qwen-Image-2.1 T2I adapters for the ComfyUI NVFP4 release."""

import json
import re

import comfy_kitchen as ck
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers import Qwen3VLProcessor

from lightx2v_kernel_nvidia.gemm import cutlass_scaled_nvfp4_mm, scaled_nvfp4_quant
from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.common.ops.silu_mul import fused_silu_mul
from lightx2v.models.input_encoders.hf.qwen_image_21.qwen3vl import Qwen3VLTextLayer
from lightx2v.models.networks.qwen_image_21.infer.transformer_infer import QwenImage21TransformerInfer
from lightx2v.models.networks.qwen_image_21.model import QwenImage21TransformerModel
from lightx2v.models.networks.qwen_image_21.input_utils import prepare_condition_inputs
from lightx2v.models.networks.qwen_image_21.weights.transformer_weights import QwenImage21TransformerWeights
from lightx2v.models.video_encoders.hf.qwen_image_21.vae import ImageConv, Decoder, QwenImage21VAE
from lightx2v.utils.registry_factory import EMBEDDING_WEIGHT_REGISTER, MM_WEIGHT_REGISTER


DIT_FILE = "diffusion_models/qwen_image_2.1_nvfp4.safetensors"
TEXT_FILE = "text_encoders/qwen3vl_8b_nvfp4.safetensors"
VAE_FILE = "vae/qwen_image_2.1_vae_bf16.safetensors"


def checkpoint_matrix(handle, name, shape):
    packed = handle.get_tensor(name)
    blocks = handle.get_tensor(name + "_scale")
    scale = handle.get_tensor(name + "_scale_2")
    marker = handle.get_tensor(name.removesuffix("weight") + "comfy_quant")
    n, k = shape
    if (packed.dtype, tuple(packed.shape)) != (torch.uint8, (n, k // 2)):
        raise ValueError(f"Invalid E2M1 byte layout for {name}")
    if (blocks.dtype, tuple(blocks.shape)) != (torch.float8_e4m3fn, ((n + 127) // 128 * 128, (k + 63) // 64 * 4)):
        raise ValueError(f"Invalid E4M3 scale layout for {name}")
    if scale.dtype != torch.float32 or scale.numel() != 1 or not 0 < float(scale) < float("inf"):
        raise ValueError(f"Invalid FP32 global scale for {name}")
    if marker.dtype != torch.uint8 or json.loads(marker.numpy().tobytes()) != {"format": "nvfp4"}:
        raise ValueError(f"Invalid ComfyUI quantization marker for {name}")
    return packed, blocks, scale


def native_bytes(packed):
    # ComfyUI stores even K in the high nibble. CUTLASS consumes low nibble first.
    return (packed << 4) | (packed >> 4)


def manifest_matrices(path, count):
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    matrices = {record["name"]: record["shape"] for record in manifest["tensors"] if record["storage"] == "nvfp4"}
    if len(matrices) != count:
        raise ValueError(f"Expected {count} NVFP4 matrices in {path}, got {len(matrices)}")
    return matrices


def read_weights(path, required, count, source_name):
    matrices = manifest_matrices(path, count)
    if set(matrices) != {source_name(name) for name in required if source_name(name) in matrices}:
        raise ValueError(f"A quantized matrix is absent from the runtime graph for {path}")
    weights = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name in sorted(required):
            key = source_name(name)
            if key in matrices:
                packed, blocks, scale = checkpoint_matrix(handle, key, matrices[key])
                weights[name] = native_bytes(packed.cuda())
                weights[name + "_scale"] = blocks.cuda()
                # The LightX2V NVFP4 loader stores the reciprocal global scale.
                weights[name + "_global_scale"] = scale.cuda().reciprocal()
            else:
                weights[name] = handle.get_tensor(key).to(device="cuda", dtype=torch.bfloat16)
    return weights


def relative_rmse(actual, expected):
    return float(((actual.float() - expected).square().mean() / expected.square().mean()).sqrt())


def verify_gemms(model_dir):
    variants = {
        TEXT_FILE: (252, ("model.layers.0.self_attn.k_proj.weight", "model.layers.0.mlp.down_proj.weight")),
        DIT_FILE: (192, tuple(f"transformer_blocks.0.{name}.weight" for name in (
            "attn.to_q", "img_mlp.gate_up", "img_mlp.out"))),
    }
    errors = {}
    generator = torch.Generator(device="cuda").manual_seed(17)
    for component, (count, keys) in variants.items():
        path = model_dir / component
        matrices = manifest_matrices(path, count)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in keys:
                n, k = matrices[key]
                weight, blocks, global_scale = (t.cuda() for t in checkpoint_matrix(handle, key, (n, k)))
                x = torch.randn((83, k), device="cuda", dtype=torch.bfloat16, generator=generator)
                x_multiplier = 2688.0 / x.abs().amax().float()
                x_bytes, x_blocks = scaled_nvfp4_quant(x, x_multiplier)
                actual = cutlass_scaled_nvfp4_mm(x_bytes, native_bytes(weight), x_blocks, blocks, global_scale / x_multiplier)
                # The independent Comfy Kitchen eager implementation decodes the checkpoint's
                # nibble order and 128x4 scale tiling directly to FP32.
                weight_ref = ck.dequantize_nvfp4(weight.cpu(), global_scale.cpu(), blocks.cpu(), torch.float32).cuda()
                x_ref = ck.dequantize_nvfp4(x_bytes.cpu(), x_multiplier.reciprocal().cpu(), x_blocks.cpu(), torch.float32, hi_first=False).cuda()
                expected = x_ref @ weight_ref.T
                error = relative_rmse(actual, expected)
                if not error < 5e-3:
                    raise ValueError(f"SM120 NVFP4 GEMM gate failed for {key}. Relative RMSE {error}")
                errors[key] = error
                if "gate_up" in key:
                    gate, up = actual.chunk(2, dim=-1)
                    ref_gate, ref_up = expected.to(torch.bfloat16).chunk(2, dim=-1)
                    error = relative_rmse(fused_silu_mul(gate, up), (F.silu(ref_gate) * ref_up).float())
                    if not error < 5e-3:
                        raise ValueError(f"[gate; up] SwiGLU gate failed. Relative RMSE {error}")
                    errors["gate_up_swiglu"] = error
    return errors


class ResidentTextEncoder(WeightModule):
    def __init__(self, model_dir, fixture):
        super().__init__()
        root = model_dir / "upstream"
        self.processor = Qwen3VLProcessor.from_pretrained(root / "processor", local_files_only=True)
        self.fixture = fixture
        self.config = json.loads((root / "text_encoder/config.json").read_text())["text_config"]
        self.add_module("embedding", EMBEDDING_WEIGHT_REGISTER["Default"]("model.language_model.embed_tokens.weight"))
        runtime = {"text_encoder_quantized": True, "text_encoder_quant_scheme": "nvfp4"}
        self.add_module("layers", WeightModuleList(Qwen3VLTextLayer(i, self.config, runtime) for i in range(self.config["num_hidden_layers"])))
        leaves = [leaf for _, leaf in self.named_weight_leaves() if getattr(leaf, "weight_name", None)]
        for leaf in leaves:
            if hasattr(leaf, "dynamic_activation_scale"):
                leaf.dynamic_activation_scale = True
        self.load(read_weights(model_dir / TEXT_FILE, {leaf.weight_name for leaf in leaves}, 252,
                               lambda key: key.replace("model.language_model.", "model.", 1)))
        self.inv_frequency = (1.0 / (self.config["rope_theta"] ** (torch.arange(0, self.config["head_dim"], 2).float() / self.config["head_dim"]))).cuda()

    def infer(self):
        ids = prepare_condition_inputs(self.processor, self.fixture["prompt"]).input_ids[0]
        if ids.tolist() != self.fixture["token_ids"]:
            raise ValueError("Qwen3-VL tokenizer output differs from the EMBER fixture")
        start = self.fixture["conditioning_start"]
        x = self.embedding.apply(ids.cuda())
        # For text-only inputs all three Qwen3-VL position axes are equal.
        freq = torch.arange(len(ids), device=x.device, dtype=torch.float32)[:, None] * self.inv_frequency
        freq = torch.cat((freq, freq), -1)
        cos, sin = freq.cos().to(x.dtype), freq.sin().to(x.dtype)
        for layer in self.layers:
            x = layer.forward(x, cos, sin)
        # TextEncodeQwenImage21 returns the final decoder block before final RMSNorm.
        return ids, x[start:]


class ResidentDiTWeights(QwenImage21TransformerWeights):
    def __init__(self, config):
        super().__init__(config)
        for i, block in enumerate(self.blocks):
            gate_up = MM_WEIGHT_REGISTER["nvfp4"](f"transformer_blocks.{i}.img_mlp.gate_up.weight", bias_name=None, lora_prefix=None)
            block.add_module("gate_up", gate_up)
            for name in ("gate", "up"):
                del block._modules[name]
                delattr(block, name)


class ResidentDiTInfer(QwenImage21TransformerInfer):
    def _finish_block(self, block, x, attention, modulation):
        _, gate1, scale2, gate2 = modulation
        fused = self.use_fused_block_ops and x.shape[0] >= self.fused_block_min_tokens
        update = block.out.apply(attention)
        if fused:
            x, h = self.block_ops.fused_residual_norm_scale(x, update, gate1, scale2, block.norm2.eps)
        else:
            x = x + gate1 * update
            h = block.norm2.apply(x) * scale2
        gate, up = block.gate_up.apply(h).chunk(2, dim=-1)
        hidden = fused_silu_mul(gate, up) if fused else F.silu(gate) * up
        update = block.down.apply(hidden)
        return self.block_ops.fused_residual_add(x, update, gate2) if fused else x + gate2 * update


class ResidentDiT(QwenImage21TransformerModel):
    transformer_weight_class = ResidentDiTWeights

    def _init_infer_class(self):
        super()._init_infer_class()
        self.transformer_infer_class = ResidentDiTInfer

    def _init_weights(self, weight_dict=None):
        # Use the upstream weight classes to identify the 192 packed and all BF16 leaves.
        trees = (self.pre_weight_class(self.config), self.transformer_weight_class(self.config), self.post_weight_class(self.config))
        required = {leaf.weight_name for tree in trees for _, leaf in tree.named_weight_leaves() if getattr(leaf, "weight_name", None)}
        path = self.config["dit_quantized_ckpt"]
        super()._init_weights(read_weights(path, required, 192, lambda key: key))
        self.original_weight_dict = None


def vae_destination(name):
    prefix, field = name.rsplit(".", 1)
    top = {
        "conv2": "post_quant_conv",
        "decoder.conv1": "decoder.conv_in",
        "decoder.head.0": "decoder.norm_out",
        "decoder.head.2": "decoder.conv_out",
    }
    if prefix in top:
        return f"{top[prefix]}.{field}"
    if prefix.startswith("decoder.middle.1."):
        return prefix.replace("decoder.middle.1.", "decoder.mid_block.attentions.0.", 1) + "." + field
    if prefix.startswith("decoder.middle."):
        _, _, layer, suffix = prefix.split(".", 3)
        prefix = f"decoder.mid_block.resnets.{int(layer) // 2}.{suffix}"
    elif match := re.fullmatch(r"decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.(.+)", prefix):
        stage, layer, suffix = match.groups()
        prefix = f"decoder.up_blocks.{stage}." + (f"upsampler.{suffix}" if layer == "3" else f"resnets.{layer}.{suffix}")
    for original, dest in (("residual.0", "norm1"), ("residual.2", "conv1"), ("residual.3", "norm2"),
                           ("residual.6", "conv2"), ("shortcut", "conv_shortcut")):
        if prefix.endswith("." + original):
            prefix = prefix.removesuffix(original) + dest
            break
    return f"{prefix}.{field}"


class ResidentVAE(QwenImage21VAE):
    def __init__(self, model_dir):
        nn.Module.__init__(self)
        cfg = self.config = json.loads((model_dir / "upstream/vae/config.json").read_text())
        self.scale_factor = 16
        self.vae_decode_parallel = False
        self.use_tiling_vae = False
        with torch.device("meta"):
            self.decoder = Decoder(cfg)
            self.post_quant_conv = ImageConv(cfg["z_dim"], cfg["z_dim"], 1)
        expected = self.state_dict()
        weights = {}
        with safe_open(model_dir / VAE_FILE, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if not name.startswith(("decoder.", "conv2.")):
                    continue
                key = vae_destination(name)
                tensor = handle.get_tensor(name)
                if tensor.ndim == 5 and expected[key].ndim == 4:
                    tensor = tensor.squeeze(2)
                if tensor.dtype != torch.bfloat16 or tensor.shape != expected[key].shape:
                    raise ValueError(f"Invalid BF16 VAE tensor {name} for {key}")
                weights[key] = tensor.cuda()
        self.load_state_dict(weights, strict=True, assign=True)
        for key in ("latents_mean", "latents_std"):
            self.register_buffer(key, torch.tensor(cfg[key], device="cuda", dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
        self.eval().requires_grad_(False)
