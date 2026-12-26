# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from flagmega import cli, ir
from flagmega.evaluator.backends.torch_backend import CheckpointWeightResolver, TorchEvaluator
from flagmega.importer.core.checkpoint import DirectoryCheckpoint, checkpoint_from_path
from flagmega.ir.ops.nn.tensor.image_primitives import dequantize_e2m1
from flagmega.optimize.generalization_gate import scan_source_hygiene
from flagmega.passes.graph.tensor.fuse_static_tensor_blocks import fuse_static_tensor_blocks


def test_nvfp4_safetensors_dtype(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    save_file({"packed": torch.tensor([[0x18]], dtype=torch.uint8)}, tmp_path / "model.safetensors")
    assert DirectoryCheckpoint(tmp_path).tensor_info("packed").dtype == ir.DType.UINT8


def _swizzle(scale):
    n, g = scale.shape
    padded = torch.zeros(((n + 127) // 128 * 128, (g + 3) // 4 * 4), dtype=torch.uint8)
    for row in range(n):
        for group in range(g):
            tile = (row // 128 * (padded.shape[1] // 4) + group // 4) * 512
            padded.flatten()[tile + (row % 32) * 16 + (row % 128 // 32) * 4 + group % 4] = scale[row, group]
    return padded.view(torch.float8_e4m3fn)


def _reference_nvfp4(packed, scales, global_scale):
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.bfloat16)
    n, byte_k = packed.shape
    result = torch.empty((n, byte_k * 2), dtype=torch.bfloat16)
    for parity in range(2):
        code = (packed >> (4 if parity == 0 else 0)) & 15
        magnitude = lut[(code & 7).long()]
        result[:, parity::2] = torch.copysign(magnitude, (8 - code.int()).bfloat16() - 0.5)
    return result * (scales.bfloat16() * global_scale.bfloat16()).repeat_interleave(16, dim=1)


def test_comfy_nvfp4_layout():
    # Cross the 32-row subtile and both tile boundaries, including padded tails.
    n, k = 131, 80
    generator = torch.Generator().manual_seed(12)
    packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=generator)
    scales = (torch.rand(n, k // 16, generator=generator) * 13).to(torch.float8_e4m3fn)
    global_scale = torch.tensor(0.17391)
    expected = _reference_nvfp4(packed, scales, global_scale)
    for swizzled in (False, True):
        physical = _swizzle(scales.view(torch.uint8)) if swizzled else scales
        actual = dequantize_e2m1(packed, physical, global_scale, swizzled=swizzled, dtype=torch.bfloat16)
        torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)


class Weights(dict):
    def __init__(self):
        super().__init__()
        self.generator = torch.Generator().manual_seed(15)

    def dense(self, name, *shape, scale=.12, offset=0):
        self[name] = (torch.randn(shape, generator=self.generator) * scale + offset).bfloat16()

    def quant(self, name, out, dim):
        shape = out, dim // 2
        packed = torch.randint(256, shape, generator=self.generator, dtype=torch.uint8)
        scales = (torch.rand((out, dim // 16), generator=self.generator) + 0.5).to(torch.float8_e4m3fn)
        self[name] = packed
        self[name + "_scale"] = _swizzle(scales.view(torch.uint8))
        self[name + "_scale_2"] = torch.tensor(.04)
        self[name.removesuffix("weight") + "comfy_quant"] = torch.tensor(
            list(b'{"format":"nvfp4"}'), dtype=torch.uint8)

    def linear(self, x, name):
        key = name + ".weight"
        w = self[key]
        if w.dtype == torch.uint8:
            scales = self[key + "_scale"].view(torch.uint8).flatten()
            positions = torch.arange(len(w))[:, None]
            groups = torch.arange(x.shape[-1] // 16)[None, :]
            blocks = self[key + "_scale"].shape[-1] // 4
            index = ((positions // 128 * blocks + groups // 4) * 512 + (positions % 32) * 16
                     + (positions % 128 // 32) * 4 + groups % 4)
            w = _reference_nvfp4(w, scales[index].view(torch.float8_e4m3fn), self[key + "_scale_2"])
        return F.linear(x, w)

    def save(self, root, config, *, single=False):
        root.mkdir()
        (root / "config.json").write_text(json.dumps(config))
        file = root / "weights.safetensors"
        save_file(self, file)
        return file if single else root


def _text_checkpoint(root):
    w = Weights()
    w.dense("model.embed_tokens.weight", 8, 32, scale=.65)
    w.dense("lm_head.weight", 8, 32)
    w.dense("model.norm.weight", 32)
    w.dense("model.visual.patch_embed.proj.weight", 2, 2)
    p = "model.layers.0."
    for name, width in (("input_layernorm", 32), ("post_attention_layernorm", 32),
                        ("self_attn.q_norm", 16), ("self_attn.k_norm", 16)):
        w.dense(p + name + ".weight", width, offset=1.)
    for name, out, k in (
        ("self_attn.q_proj", 32, 32), ("self_attn.k_proj", 16, 32), ("self_attn.v_proj", 16, 32),
        ("self_attn.o_proj", 32, 32), ("mlp.gate_proj", 48, 32), ("mlp.up_proj", 48, 32),
        ("mlp.down_proj", 32, 48),
    ):
        w.quant(p + name + ".weight", out, k)
    path = w.save(root, dict(model_type="qwen3_vl", num_hidden_layers=1, head_dim=16,
                             num_attention_heads=2, num_key_value_heads=1), single=True)
    return path, w


def _dit_checkpoint(root):
    w = Weights()
    for name, out, k in (
        ("img_in", 16, 8), ("txt_in.in_layer", 16, 32), ("txt_in.out_layer", 16, 16),
        ("time_text_embed.timestep_embedder.linear_1", 16, 8),
        ("time_text_embed.timestep_embedder.linear_2", 16, 16),
        ("modulation.1", 64, 16), ("norm_out.linear", 16, 16), ("proj_out", 8, 16),
    ):
        w.dense(name + ".weight", out, k)
    w.dense("txt_in.text_norm.weight", 32)
    for layer in range(2):
        p = f"transformer_blocks.{layer}."
        for role in ("q", "k"):
            w.dense(p + f"attn.norm_{role}.weight", 16, offset=1.)
        for name, out, k in (
            ("attn.to_q", 16, 16), ("attn.to_k", 16, 16), ("attn.to_v", 16, 16),
            ("attn.to_out.0", 16, 16), ("img_mlp.gate_up", 64, 16), ("img_mlp.out", 16, 32),
        ):
            w.quant(p + name + ".weight", out, k)
    path = w.save(root, dict(model_type="qwen_image_21_dit", num_layers=2, num_attention_heads=1,
                             attention_head_dim=16, axes_dims_rope=[4, 6, 6], in_channels=8, context_in_dim=32,
                             latent_height=2, latent_width=2))
    return path, w


def _vae_checkpoint(root):
    w = Weights()

    def conv(key, out, inp, kh=3, kt=1):
        shape = (out, inp, kh, kh) if kt is None else (out, inp, kt, kh, kh)
        w.dense(key + ".weight", *shape)
        w.dense(key + ".bias", out, scale=.02)

    def residual(key, channels_in, channels_out):
        w.dense(key + ".residual.0.gamma", channels_in, 1, 1, 1, offset=1.)
        w.dense(key + ".residual.3.gamma", channels_out, 1, 1, 1, offset=1.)
        conv(key + ".residual.2", channels_out, channels_in, kt=3)
        conv(key + ".residual.6", channels_out, channels_out)
        if channels_in != channels_out:
            conv(key + ".shortcut", channels_out, channels_in, 1)

    conv("conv1", 4, 4, 1)
    conv("encoder.conv1", 4, 4, 1)
    conv("conv2", 2, 2, 1)
    conv("decoder.conv1", 8, 2)
    for i in (0, 2):
        residual(f"decoder.middle.{i}", 8, 8)
    w.dense("decoder.middle.1.norm.gamma", 8, 1, 1, offset=1.)
    conv("decoder.middle.1.to_qkv", 24, 8, 1, None)
    conv("decoder.middle.1.proj", 8, 8, 1, None)
    residual("decoder.upsamples.0.upsamples.0", 8, 4)
    conv("decoder.upsamples.0.upsamples.1.resample.1", 4, 4, 3, None)
    conv("decoder.upsamples.0.upsamples.1.time_conv", 8, 4, 1)
    residual("decoder.upsamples.1.upsamples.0", 4, 4)
    w.dense("decoder.head.0.gamma", 4, 1, 1, 1, offset=1.)
    conv("decoder.head.2", 4, 4)
    path = w.save(root, dict(model_type="qwen_image_21_vae", z_dim=2, latent_height=2, latent_width=2,
                             dim_mult=[1, 2], num_res_blocks=0, temperal_downsample=[True],
                             latents_mean=[.15, -.5], latents_std=[1.5, .65]))
    return path, w


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("mini")
    return {name: factory(root / name) for name, factory in (
        ("text", _text_checkpoint), ("dit", _dit_checkpoint), ("vae", _vae_checkpoint))}


def _cli(capsys, *args):
    argv = [*map(str, args), "--json"]
    result = cli.main(argv)
    captured = capsys.readouterr()
    # CI normally captures this. A verbose job log retains every CLI result.
    with capsys.disabled():
        print("flagmega", *argv)
        print(captured.out, end="")
        print(captured.err, end="")
    assert result == 0, captured
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    return payload


def _compile(checkpoint, entry, tokens, tmp_path, capsys, placement):
    imported = tmp_path / "imported.py"
    output = tmp_path / "artifact"
    bucket = ("--buckets", tokens) if tokens is not None else ()
    _cli(capsys, "import", "--model", checkpoint, "--full-model", "--entry", entry, *bucket, "--output", imported)
    capsys.readouterr()
    _cli(capsys, "verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
    capsys.readouterr()
    _cli(capsys, "compile", "--input", imported, "--checkpoint", checkpoint, "--target", "nvidia-sm120",
         "--codegen-backend", "triton", "--emit-executable", *placement, "--output", output)
    _cli(capsys, "verify", output / "ir/final.py", "--expect-stage", "bufferized_tir",
         "--expect-dialect", "bufferized_tir")
    result = _cli(capsys, "artifact", "verify", output)
    assert result["artifact"]["status"] == "executable"
    assert result["artifact"]["target"] == "nvidia-sm120"
    codegen = result["artifact"]["codegen"]
    assert any(kernel.get("task_owner_partition") for kernel in codegen["kernels"])
    assert all(pool["storage"] != "block_local_data" for pool in codegen["runtime_binding"]["pools"])
    generated = (output / codegen["source"]).read_text()
    assert "import triton.experimental.tle" in generated
    ast.parse(generated)
    return ir.load_module(imported), output


@pytest.mark.full_model
@pytest.mark.parametrize(("component", "entry", "tokens"), [
    ("text", "main", 3), ("dit", "encode_condition", 3), ("dit", "denoise_step", 3), ("vae", "main", None),
])
def test_compile_components(component, entry, tokens, checkpoints, tmp_path, capsys):
    checkpoint, _ = checkpoints[component]
    module, artifact = _compile(checkpoint, entry, tokens, tmp_path, capsys, ())
    weights = [n.attrs["key"] for n in module.nodes if n.op == "builtin.weight"]
    assert not any(k.startswith(("lm_head.", "model.norm.", "model.visual.", "encoder.", "conv1."))
                   for k in weights)
    assert (artifact / "generated_kernels.py").is_file()
    if component == "dit":
        assert set(module.function_map) == {"encode_condition", "denoise_step"}
        assert module.entry == entry
    if component != "vae":
        assert "_scale_2" in " ".join(weights)
        source = (artifact / "generated_kernels.py").read_text()
        assert "# flagmega-kernel: qk_rms_norm_rope/local" in source
        assert "# flagmega-kernel: strided_swiglu/local" in source
        if component == "dit":
            assert "# flagmega-kernel: gated_residual_norm_scale/local" in source
            assert "# flagmega-kernel: gated_residual_add/local" in source
            assert "# flagmega-kernel: row_norm_scale/local" in source


def test_source_hygiene():
    report = scan_source_hygiene(Path(__file__).resolve().parents[2], strict=False)
    assert report["ok"] and report["violations"] == []


@pytest.mark.parametrize("entry", ["encode_condition", "denoise_step"])
def test_dit_interval_preserves_dynamic_prefix_in_both_entries(checkpoints, entry, tmp_path, capsys):
    checkpoint, _ = checkpoints["dit"]
    imported, artifact = _compile(checkpoint, entry, "2-3", tmp_path, capsys, ())
    assert set(imported.function_map) == {"encode_condition", "denoise_step"}
    assert imported.metadata["shape_bucket"]["schema"] == "flagmega.shape-bucket/v2"
    assert imported.node_map["hidden_states"].type.shape[0] == ir.DimVar("prefix_tokens", 1, 3)
    lowered = ir.load_module(artifact / "ir/final.py")
    assert lowered.metadata["shape_bucket_binding"]["ranges"]["prefix_tokens"] == (2, 3)
    function = lowered.function_map[entry]
    signature = (*function.parameters, *function.outputs)
    assert any(ir.DimVar("prefix_tokens", 2, 3) in lowered.node_map[node].type.shape
               for node in signature if isinstance(lowered.node_map[node].type, ir.TensorType))


def test_vae_accepts_unrounded_euler_latent(checkpoints, tmp_path, capsys):
    checkpoint, _ = checkpoints["vae"]
    imported = tmp_path / "imported.py"
    _cli(capsys, "import", "--model", checkpoint, "--full-model", "--entry", "main", "--output", imported)
    module = ir.load_module(imported)
    latent = next(node for node in module.nodes if node.id == "latent_tokens")
    assert latent.type.dtype == ir.DType.FLOAT32


def _rms(x, weight, *, offset=0., early_round=False):
    z = x.float()
    norm = z * torch.rsqrt(torch.mean(z * z, -1, keepdim=True) + 1e-6)
    if early_round:
        norm = norm.bfloat16()
    weight = weight.float() + offset if offset else weight
    return (norm * weight).bfloat16()


def _rope(x, table, *, interleaved):
    if interleaved:
        # Complex multiplication independently expresses adjacent-pair RoPE.
        current = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        angles = torch.complex(table[:, 0], table[:, 1])[:, None]
        return torch.view_as_real(current * angles).flatten(-2).bfloat16()
    rotate = torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)
    cos = table[:, 0].repeat(1, 2)[:, None].bfloat16()
    sin = table[:, 1].repeat(1, 2)[:, None].bfloat16()
    return x * cos + rotate * sin


def _attend(q, k, v, causal):
    q, k, v = [tensor.transpose(0, 1).float() for tensor in (q, k, v)]
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** .5
    if causal:
        scores = scores.masked_fill(torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1), -torch.inf)
    return (scores.softmax(-1) @ v).transpose(0, 1).bfloat16()


def _text_reference(w, ids, rotary):
    prefix = "model.layers.0."
    x = w["model.embed_tokens.weight"][ids]
    h = _rms(x, w[prefix + "input_layernorm.weight"], early_round=True)
    attn = prefix + "self_attn."
    q, k, v = (w.linear(h, attn + role + "_proj").reshape(len(ids), -1, 16) for role in "qkv")
    q = _rope(_rms(q, w[attn + "q_norm.weight"], early_round=True), rotary, interleaved=False)
    k = _rope(_rms(k, w[attn + "k_norm.weight"], early_round=True), rotary, interleaved=False)
    h = _attend(q, k, v, True).reshape(len(ids), -1)
    x = x + w.linear(h, attn + "o_proj")
    h = _rms(x, w[prefix + "post_attention_layernorm.weight"], early_round=True)
    mlp = prefix + "mlp."
    return x + w.linear(F.silu(w.linear(h, mlp + "gate_proj")) * w.linear(h, mlp + "up_proj"),
                        mlp + "down_proj")


def _dit_reference(w, x, rotary, *, sigma=None, cached=None):
    condition = cached is None
    if condition:
        x = _rms(x, w["txt_in.text_norm.weight"], offset=1.)
        x = w.linear(F.gelu(w.linear(x, "txt_in.in_layer"), approximate="tanh"), "txt_in.out_layer")
        sigma = torch.zeros(1)
    else:
        x = w.linear(x, "img_in")
    t = (sigma * 1000).bfloat16().div(1000).float() * 1000
    freqs = torch.exp(-torch.log(torch.tensor(10_000.)) * torch.arange(4) / 4)
    args = torch.outer(t, freqs)
    timestep = torch.cat((args.cos(), args.sin()), -1).bfloat16()
    base = "time_text_embed.timestep_embedder."
    temb = F.silu(w.linear(F.silu(w.linear(timestep, base + "linear_1")), base + "linear_2"))
    scale, gate, scale2, gate2 = w.linear(temb, "modulation.1").chunk(4, -1)
    all_k, all_v = [], []

    def norm(y):
        return F.layer_norm(y, (16,), eps=1e-6)

    for index in range(2):
        block = f"transformer_blocks.{index}."
        z = norm(x) * (1 + scale)
        q, k, v = (w.linear(z, block + "attn.to_" + role)[:, None] for role in "qkv")
        q = _rope(_rms(q, w[block + "attn.norm_q.weight"], early_round=True), rotary, interleaved=True)
        k = _rope(_rms(k, w[block + "attn.norm_k.weight"], early_round=True), rotary, interleaved=True)
        if condition:
            all_k.append(k)
            all_v.append(v)
        else:
            k = torch.cat((cached[0][index], k))
            v = torch.cat((cached[1][index], v))
        x = x + gate.tanh() * w.linear(_attend(q, k, v, condition).squeeze(1), block + "attn.to_out.0")
        gate_z, up = w.linear(norm(x) * (1 + scale2), block + "img_mlp.gate_up").chunk(2, -1)
        x = x + gate2.tanh() * w.linear(F.silu(gate_z) * up, block + "img_mlp.out")
    if condition:
        return torch.stack(all_k), torch.stack(all_v)
    return (w.linear(norm(x) * (1 + w.linear(temb, "norm_out.linear")), "proj_out"),)


def _vae_reference(w, x):
    def conv(x, key):
        weight, bias = (w[key + suffix] for suffix in (".weight", ".bias"))
        pad = weight.shape[-1] // 2
        if weight.ndim == 4:
            return F.conv2d(x, weight, bias, padding=pad)
        t = weight.shape[2]
        padded = F.pad(x.unsqueeze(2), (pad, pad, pad, pad, t - 1, 0))
        return F.conv3d(padded.float(), weight.float(), bias.float()).squeeze(2).bfloat16()

    def norm(x, key):
        return F.normalize(x.float(), dim=1).bfloat16() * x.shape[1] ** .5 * w[key + ".gamma"].reshape(
            1, x.shape[1], 1, 1)

    def res(x, key):
        a = conv(F.silu(norm(x, key + ".residual.0")), key + ".residual.2")
        b = conv(F.silu(norm(a, key + ".residual.3")), key + ".residual.6")
        return b + (x if x.shape[1] == b.shape[1] else conv(x, key + ".shortcut"))

    x = x.T.reshape(1, 2, 2, 2)
    x = x * torch.tensor([1.5, .65])[None, :, None, None]
    x = (x + torch.tensor([.15, -.5])[None, :, None, None]).bfloat16()
    x = res(conv(conv(x, "conv2"), "decoder.conv1"), "decoder.middle.0")
    p = "decoder.middle.1"
    q, k, v = (value[0].flatten(1).T[None, None].contiguous()
               for value in conv(norm(x, p + ".norm"), p + ".to_qkv").chunk(3, 1))
    attention = F.scaled_dot_product_attention(q, k, v)
    x = x + conv(attention[0, 0].T.reshape_as(x), p + ".proj")
    x = res(x, "decoder.middle.2")
    current = res(x, "decoder.upsamples.0.upsamples.0")
    # Materialize both temporal subframes as upstream DupUp3D does, then select frame 1.
    duplicate = x.repeat_interleave(4, 1).reshape(1, 4, 2, 2, 2, 2, 2)
    duplicate = duplicate[:, :, 1].permute(0, 1, 4, 2, 5, 3).reshape(1, 4, 4, 4)
    x = conv(F.interpolate(current, scale_factor=2, mode="nearest-exact"),
             "decoder.upsamples.0.upsamples.1.resample.1") + duplicate
    x = res(x, "decoder.upsamples.1.upsamples.0")
    return conv(F.silu(norm(x, "decoder.head.0")), "decoder.head.2").clamp(-1, 1)


def _rotary(rows, generator):
    phase = torch.rand((rows, 8), generator=generator)
    return torch.stack((phase.cos(), phase.sin()), dim=1)


def test_component_evaluator_parity(checkpoints, tmp_path, capsys):
    generator = torch.Generator().manual_seed(40)
    text_path, text = checkpoints["text"]
    dit_path, dit = checkpoints["dit"]
    vae_path, vae = checkpoints["vae"]
    inputs = {
        "input_ids": torch.tensor([1, 2, 4], dtype=torch.int32),
        "rotary_cos_sin": _rotary(3, generator),
    }

    def evaluate(checkpoint, entry, count, args):
        imported = tmp_path / (checkpoint.name + "-" + entry + ".py")
        bound = () if count is None else ("--max-batched-tokens", count)
        _cli(capsys, "import", "--model", checkpoint, "--full-model", "--entry", entry, *bound, "--output", imported)
        source = checkpoint_from_path(checkpoint)
        evaluator = TorchEvaluator(CheckpointWeightResolver(source))
        module = ir.load_module(imported)
        expected = evaluator.run(module, args)
        torch.testing.assert_close(evaluator.run(fuse_static_tensor_blocks(module), args), expected, atol=0, rtol=0)
        return expected

    hidden, = evaluate(text_path, "main", 3, inputs)
    torch.testing.assert_close(hidden, _text_reference(text, *inputs.values()), atol=.004, rtol=.01)
    rotary = _rotary(3, generator)
    k, v = evaluate(dit_path, "encode_condition", 3, {"hidden_states": hidden, "condition_rotary_cos_sin": rotary})
    ref_k, ref_v = _dit_reference(dit, hidden, rotary)
    assert k.shape == v.shape == (3, 2, 1, 16)
    torch.testing.assert_close(k.transpose(0, 1), ref_k, atol=.008, rtol=.02)
    torch.testing.assert_close(v.transpose(0, 1), ref_v, atol=.004, rtol=.02)
    latent = torch.randn((4, 8), generator=generator).bfloat16()
    rotary = _rotary(4, generator)
    sigma = torch.tensor([.63])
    velocity, = evaluate(dit_path, "denoise_step", 3, {
        "noisy_latent_tokens": latent, "sigma": sigma, "rotary_cos_sin": rotary, "cond_k": k, "cond_v": v,
    })
    expected, = _dit_reference(dit, latent, rotary, sigma=sigma, cached=(ref_k, ref_v))
    torch.testing.assert_close(velocity, expected, atol=.006, rtol=.02)
    latent = torch.randn((4, 2), generator=generator)
    rgba, = evaluate(vae_path, "main", None, {"latent_tokens": latent})
    assert rgba.shape == (1, 4, 4, 4)
    torch.testing.assert_close(rgba, _vae_reference(vae, latent), atol=.004, rtol=.025)
