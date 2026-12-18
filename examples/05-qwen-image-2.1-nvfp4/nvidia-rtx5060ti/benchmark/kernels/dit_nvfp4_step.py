# SPDX-License-Identifier: Apache-2.0
"""Replay the six FlagMega-rendered NVFP4 projections over 32 resident layers."""

import json
import math
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys

from flagmega import ir
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.formats.nvfp4 import nvfp4_layout
from flagmega.dialects.quantized.nvfp4.ops.ops import decode_operands
from flagmega.dialects.quantized.nvfp4.ops.packing import swap_nibbles, unswizzle_block_scale
from nvfp4_sweep import check_amax, check_output, check_quant, loaded_resources
from projection_artifact import INSTRUCTIONS, ProjectionArtifact, compile_artifact, flagmega

CHECKPOINT = Path("/var/tmp/flagmega-models/BennyDaBall-Qwen-Image-2.1-NVFP4/"
                  "diffusion_models/qwen_image_2.1_nvfp4.safetensors")
QKV = "dit_nvfp4_qkv"
OUT = "dit_nvfp4_attn_out"
GATE_UP = "dit_nvfp4_mlp_gate_up_gemm_only"
DOWN = "dit_nvfp4_mlp_down"
SPANS = {
    QKV: ("q", "k", "v"),
    OUT: ("out",),
    GATE_UP: ("gate_up",),
    DOWN: ("down",),
}
SUFFIXES = {
    "q": "attn.to_q", "k": "attn.to_k", "v": "attn.to_v", "out": "attn.to_out.0",
    "gate_up": "img_mlp.gate_up", "down": "img_mlp.out",
}
BOUNDARY = ("32-layer DiT single denoising step (M=4096) all 6 NVFP4 projections GEMM+quant total GPU kernel time "
            "excluding SwiGLU (128x 4096x4096 + 32x 24576x4096 + 32x 4096x12288, CUDA events)")


def weight_key(layer, name):
    return f"transformer_blocks.{layer}.{SUFFIXES[name]}.weight"


def build_artifact(root, checkpoint, rows=4096):

    source = checkpoint_from_path(checkpoint)

    class Projections(ir.Module):
        def forward(self):
            parameters = {}
            results = []
            for span, names in SPANS.items():
                k = 12288 if span == DOWN else 4096
                x = self.input(span, ir.tensor_type("bfloat16", (rows, k)), id=span)
                parameters[span] = x
                for name in names:
                    key = weight_key(0, name)
                    layout = nvfp4_layout(source, key)
                    assert layout is not None
                    weight = []
                    for leaf in (key, layout.block_scale, layout.tensor_scale):
                        info = source.tensor_info(leaf)
                        weight.append(self.weight(leaf, ir.tensor_type(info.dtype, info.shape),
                                                  source=info.source, key=leaf))
                    results.append(ir.F.nn.block_scaled_fp4_matmul(
                        x, *weight, swizzled=layout.swizzled, name=name))
            self.function("main", tuple(parameters.values()), results)

    root.mkdir(parents=True, exist_ok=True)
    graph = root / "projections.py"
    artifact = root / "artifact"
    ir.emit_module(Projections(dialect="high_level", stage="imported", entry="main",
                               metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"}).build(), graph)
    compile_artifact(graph, checkpoint, artifact)
    return ProjectionArtifact(artifact)


def buffer_view(storage, binding):
    import torch

    abi = binding["abi"]
    shape = abi["logical_shape"]
    size = math.prod(shape) * abi["scalar_itemsize"]
    dtype = getattr(torch, abi["scalar_dtype"])
    return storage.narrow(0, abi["pool_byte_offset"], size).view(dtype).reshape(shape)


def weights_for_call(call):
    return tuple(op["buffers"][0] for op in call["inputs"][3:])


def packed_layer_images(artifact, checkpoint):
    """Yield each CPU layer image, reusing the staging allocation after layer zero."""
    import torch
    from safetensors import safe_open

    source = checkpoint_from_path(checkpoint)
    verified = artifact.readonly_image()
    staging = torch.zeros_like(verified)
    with safe_open(checkpoint, framework="pt", device="cpu") as tensors:
        for layer in range(32):
            for name in SUFFIXES:
                key = weight_key(layer, name)
                layout = nvfp4_layout(source, key)
                assert layout is not None
                packed = tensors.get_tensor(key)
                scale = tensors.get_tensor(layout.block_scale).view(torch.uint8)
                swizzled = artifact.calls[name]["semantic_attrs"]["swizzled"]
                if swizzled and not layout.swizzled:
                    raise ValueError(f"Expected swizzled scales for {key}.")
                if layout.swizzled and not swizzled:
                    scale = unswizzle_block_scale(scale, packed.shape[0], packed.shape[1] // 8)
                tensor_scale = tensors.get_tensor(layout.tensor_scale).reciprocal().reciprocal()
                leaves = (swap_nibbles(packed), scale, tensor_scale)
                for value, binding in zip(leaves, weights_for_call(artifact.calls[name]), strict=True):
                    if layer == 0:
                        torch.testing.assert_close(buffer_view(verified, binding), value, rtol=0, atol=0)
                    else:
                        buffer_view(staging, binding).copy_(value)
            yield staging if layer else verified


def _span_entries(artifact):
    by_call = {call: entry for entry in artifact.entries for call in entry["calls"]}
    result = {}
    for span, names in SPANS.items():
        quantized = tuple(item["call"] for item in artifact.calls.values()
                          if item["family"] in ("nvfp4_amax_partials", "nvfp4_quantize_activation")
                          and item["inputs"][0]["buffers"][0]["runtime_argument"] == span)
        assert len(quantized) == 2, (span, quantized)
        assert [artifact.calls[key]["family"] for key in quantized] == [
            "nvfp4_amax_partials", "nvfp4_quantize_activation",
        ]
        quant_outputs = [v["buffers"][0]["actual"] for v in artifact.calls[quantized[-1]]["outputs"]]
        for name in names:
            assert [v["buffers"][0]["actual"] for v in artifact.calls[name]["inputs"][:3]] == quant_outputs
        result[span] = tuple(by_call[key] for key in (*quantized, *names))
    assert sum(len(entries) for entries in result.values()) == len(artifact.entries) == 14
    return result


def _validate_span(artifact, span, entries, args, x, workspace, outputs, image, resources):
    for entry in entries[:2]:
        kernel = artifact.launch(entry, args)
        inst = [instruction for key in entry["calls"] for instruction in INSTRUCTIONS[artifact.calls[key]["family"]]]
        resources[entry["symbol"]] = loaded_resources(kernel, inst)
    amax = artifact.calls[entries[0]["calls"][0]]
    partials = buffer_view(workspace, amax["outputs"][0]["buffers"][0])
    check_amax(x, partials)
    quant = artifact.calls[entries[1]["calls"][0]]
    q, s, g = (buffer_view(workspace, value["buffers"][0]) for value in quant["outputs"])
    multiplier = quant["semantic_attrs"].get("store_multiplier", False)
    check_quant(x, q, s, g, store_multiplier=multiplier)
    activation = decode_operands(q, s)
    activation = activation / g if multiplier else activation * g
    errors = {}
    for entry, name in zip(entries[2:], SPANS[span], strict=True):
        kernel = artifact.launch(entry, args)
        call = artifact.calls[name]
        resources[entry["symbol"]] = loaded_resources(kernel, INSTRUCTIONS[call["family"]])
        w, scale, global_scale = (buffer_view(image, binding) for binding in weights_for_call(call))
        if call["semantic_attrs"]["swizzled"]:
            scale = unswizzle_block_scale(scale, w.shape[0], w.shape[1] // 8)
        # Bound reference memory while checking every element.
        errors[name] = max(check_output(outputs[name][:, start:start+512],
                                        (activation @ (decode_operands(w[start:start+512], scale[start:start+512])
                                                       * global_scale).T).bfloat16())
                           for start in range(0, w.shape[0], 512))
    return errors


def measure(root, checkpoint, runs, output, artifact_path=None):
    import torch
    import triton

    from offline_probe import require_sm120

    require_sm120()
    if artifact_path is None:
        artifact = build_artifact(root, checkpoint)
    else:
        flagmega("artifact", "verify", artifact_path)
        artifact = ProjectionArtifact(artifact_path)
    spans = _span_entries(artifact)
    weights = [image.cuda() for image in packed_layer_images(artifact, checkpoint)]
    inputs = {span: torch.randn((4096, 12288 if span == DOWN else 4096), dtype=torch.bfloat16, device="cuda")
              for span in SPANS}
    values = {arg["value"]: inputs[arg["name"]] for arg in artifact.bindings if arg["role"] == "parameter"}
    outputs = {}
    for call in SUFFIXES:
        binding = artifact.calls[call]["outputs"][0]["buffers"][0]
        results = {arg["name"]: arg["value"] for arg in artifact.bindings if arg["role"] == "result"}
        tensor = torch.empty(binding["abi"]["logical_shape"], dtype=torch.bfloat16, device="cuda")
        values[results[binding["runtime_argument"]]] = outputs[call] = tensor
    workspace_size = artifact.manifest["metadata"]["buffer_plan"]["workspace_bytes"]
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device="cuda")
    arguments = [artifact.entry_args(dict(values, workspace=workspace, rdata=image)) for image in weights]
    resources, errors = {}, []
    for layer, (args, image) in enumerate(zip(arguments, weights, strict=True)):
        error = {}
        for span, entries in spans.items():
            error.update(_validate_span(artifact, span, entries, args, inputs[span], workspace,
                                        outputs, image, resources))
        errors.append(error)
        print(f"Layer {layer} numerical gate passed", flush=True)

    if not runs:
        output.write_text(json.dumps(dict(relative_rmse_by_layer=errors, resource_audit=resources), indent=2) + "\n")
        return

    evict = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
    shared, unshared = [], []
    qkv = spans[QKV]
    unshared_spans = {QKV: tuple(entry for gemm in qkv[2:] for entry in (*qkv[:2], gemm))}
    for index in range(runs):
        shared.append(_time_spans(artifact, arguments, spans, evict))
        diagnostic = _time_spans(artifact, arguments, unshared_spans, evict)
        unshared.append({**shared[-1], **diagnostic})
        print(f"Run {index + 1}: {json.dumps(dict(shared=shared[-1], unshared_qkv=diagnostic[QKV]))}",
              flush=True)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).splitlines()[0]
    flagtree = subprocess.check_output(["git", "-C", str(Path(triton.__file__).resolve().parents[2]),
                                        "rev-parse", "HEAD"], text=True).strip()
    result = dict(command=shlex.join([sys.executable, *sys.argv]), runs=[math.fsum(run.values()) for run in shared],
                  unit="ms", metric="latency_ms", direction="lower", boundary=BOUNDARY, numerics="pass",
                  software="flagmega-triton-tle-sm120", per_op_runs_ms=shared,
                  unshared_qkv_runs_ms=[math.fsum(run.values()) for run in unshared],
                  unshared_qkv_span_runs_ms=[run[QKV] for run in unshared],
                  per_op_median_ms={span: median(run[span] for run in shared) for span in spans},
                  selected_configs={name: {**{k: v for k, v in call["parameters"].items() if k != "distribution"},
                                           **call["semantic_attrs"]}
                                    for name, call in artifact.calls.items()},
                  environment=dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                   triton=triton.__version__, flagtree=flagtree, flagtree_revision=flagtree, driver=driver,
                                   target="nvidia-sm120"),
                  artifact=str(artifact.path), resident_weight_bytes=sum(w.numel() for w in weights),
                  relative_rmse_by_layer=errors, resource_audit=resources,
                  activation_input="deterministic BF16 Gaussian input per projection span")
    if not all(math.isfinite(ms) and ms > 0 for run in (*shared, *unshared) for ms in run.values()):
        raise RuntimeError("CUDA events returned nonfinite or nonpositive latencies.")
    output.write_text(json.dumps(result, indent=2) + "\n")


def _time_spans(artifact, arguments, spans, evict):
    import torch

    events = {span: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                     for _ in arguments] for span in spans}
    for pairs in events.values():
        for start, end in pairs:
            start.record()
            end.record()
    torch.cuda.synchronize()
    for index, args in enumerate(arguments):
        for span, entries in spans.items():
            start, end = events[span][index]
            evict.zero_()
            start.record()
            for entry in entries:
                artifact.launch(entry, args)
            end.record()
    torch.cuda.synchronize()
    return {span: math.fsum(start.elapsed_time(end) for start, end in pairs) for span, pairs in events.items()}
