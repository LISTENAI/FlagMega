#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the compiled BF16 front end on a single H800."""

import argparse
from copy import copy
import json
from math import prod
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys

import torch
from safetensors import safe_open

from flagmega import ir
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.runtime.states.paged_attention import create_paged_attention_state
from flagmega.runtime import load

EXAMPLE = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
TARGET = "nvidia-sm90"
LAYERS, WIDTH, Q_HEADS, KV_HEADS, DIM = 16, 2048, 32, 8, 64
CONFIG = PagedAttentionStateConfig(LAYERS, KV_HEADS, DIM)
SHORT_POSITION = 63
POSITION = 159
OVERFLOW_POSITION = 271
STEPS = 50
TOKEN = 83017
LAYOUT = ("seq", "head", "dim")
BOUNDARY = "16-layer BF16 CUDA Graph decode front end including output projection and residual, sequence length 160 with warm KV"
SIZES = (WIDTH, KV_HEADS * DIM, KV_HEADS * DIM)
WEIGHT_ROLES = ("q_proj", "k_proj", "v_proj")


def cli(directory, name, *args):
    cmd = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    print(shlex.join(cmd), flush=True)
    with (directory / f"{name}.json").open("w") as log:
        subprocess.run(cmd, stdout=log, check=True)
    return json.loads((directory / f"{name}.json").read_text())


def build_frontend(path):
    imported = ir.load_module(EXAMPLE / ".local/optimize/artifacts/imported.py")
    rotary_attrs = imported.node_map["main_rotary_embedding"].attrs
    builder = ir.IRBuilder(stage="imported", dialect="high_level",
                           metadata={"mode": "decode-1", "tokens_per_call": 1})

    def call(op, name, *inputs, **attrs):
        prepared = ir.get_definition(op).prepare(inputs, attrs)
        return builder.call(op, prepared.inputs, prepared.result_type, id=name,
                            attrs=prepared.attrs, effect=prepared.effect)

    def weight(key, name, shape):
        return builder.weight(key, ir.tensor_type("bfloat16", shape), source="model.safetensors",
                              key=key, id=name)

    token = builder.var("input_ids", ir.tensor_type("int32", (1,)), id="input_ids")
    state = builder.var("state", CONFIG.ref_type, id="state")
    hidden = tuple(builder.var(f"hidden_{i}", ir.tensor_type("bfloat16", (1, WIDTH)), id=f"hidden_{i}")
                   for i in range(1, LAYERS))
    embed_weight = weight("model.embed_tokens.weight", "embedding_weight", (128256, WIDTH))
    embedding = call("nn.embedding", "embedding", token, embed_weight)
    rotary = call("nn.rotary_embedding", "rotary", embedding, state, **rotary_attrs)
    cos = call("builtin.get_item", "cos", rotary, index=0)
    sin = call("builtin.get_item", "sin", rotary, index=1)
    none = call("builtin.none", "none")
    no_advance = call("builtin.scalar_const", "not_last", result_type=ir.tensor_type("bool", ()), value=False)
    advance = call("builtin.scalar_const", "last", result_type=ir.tensor_type("bool", ()), value=True)
    def parameter(name, shape, dtype="bfloat16"):
        return builder.var(f"layer_{name}", ir.tensor_type(dtype, shape), id=f"layer_{name}")

    activation = parameter("input", (1, WIDTH))
    layer_state = builder.var("layer_state", CONFIG.ref_type, id="layer_state")
    layer_id = parameter("id", (), "int32")
    layer_advance = parameter("advance", (), "bool")
    layer_cos = builder.var("layer_cos", cos.type, id="layer_cos")
    layer_sin = builder.var("layer_sin", sin.type, id="layer_sin")
    norm_weight = parameter("norm_weight", (WIDTH,))
    qkv_weights = tuple(parameter(role, (n, WIDTH)) for n, role in zip(SIZES, WEIGHT_ROLES, strict=True))
    o_weight = parameter("o_proj", (WIDTH, WIDTH))
    normalized = call("nn.rms_norm", "layer_rms", activation, norm_weight, epsilon=1e-5, weight_bias=0.0)
    weights = tuple(call("tensors.permute", f"{w.id}_transpose", w, axes=(1, 0)) for w in qkv_weights)
    qkv = call("nn.qkv_parallel_linear", "layer_qkv", normalized, *weights, *((none,) * 9),
               num_heads=Q_HEADS, num_kv_heads=KV_HEADS, output_data_type="bfloat16")
    vectors = []
    for j, heads in enumerate((Q_HEADS, KV_HEADS, KV_HEADS)):
        vector = call("builtin.get_item", f"layer_qkv_{j}", qkv, index=j)
        vector = call("tensors.reshape", f"layer_head_{j}", vector, shape=(1, heads, DIM))
        if j < 2:
            vector = call("nn.rope", f"layer_rope_{j}", vector, layer_cos, layer_sin)
        vectors.append(call("tensors.pack", f"layer_pack_{j}", vector, lanes=(8,), axes=(2,)))
    q, k, v = vectors
    layer_next = call("nn.update_paged_attention_kv_cache", "layer_k_cache", k, layer_state, layer_id, no_advance,
                      cache_kind="key", layout=LAYOUT)
    layer_next = call("nn.update_paged_attention_kv_cache", "layer_v_cache", v, layer_next, layer_id, layer_advance,
                      cache_kind="value", layout=LAYOUT)
    output = call("nn.paged_attention", "layer_attn_pack", q, layer_next, layer_id,
                  scale=DIM ** -0.5, layout=LAYOUT, hidden_size=WIDTH)
    output = call("tensors.unpack", "layer_attn", output, axes=(2,))
    output = call("tensors.reshape", "layer_attn_flat", output, shape=(1, WIDTH))
    projected = call("math.matmul", "layer_projection", output, o_weight, transpose_b=True)
    layer_output = call("math.add", "layer_o_proj_res", activation, projected)
    builder.function("frontend_layer", (activation, layer_state, norm_weight, *qkv_weights, o_weight,
                                        layer_id, layer_advance, layer_cos, layer_sin), (layer_output, layer_next))

    results = []
    current = state
    for i, hidden_input in enumerate((embedding, *hidden)):
        prefix = f"model.layers.{i}."
        layer = call("builtin.scalar_const", f"layer_{i}", result_type=ir.tensor_type("int32", ()), value=i)
        norm = weight(prefix + "input_layernorm.weight", f"norm_weight_{i}", (WIDTH,))
        projection_weights = tuple(
            weight(prefix + f"self_attn.{role}.weight", f"weight_{i}_{role}", (n, WIDTH))
            for n, role in zip((*SIZES, WIDTH), (*WEIGHT_ROLES, "o_proj"), strict=True)
        )
        step = call("builtin.call", f"frontend_layer_{i}", hidden_input, current, norm, *projection_weights,
                    layer, advance if i == LAYERS - 1 else no_advance, cos, sin, callee="frontend_layer",
                    result_type=ir.TupleType((layer_output.type, layer_next.type)), effect=layer_next.effect)
        results.append(call("builtin.get_item", f"o_proj_res_{i}", step, index=0))
        current = call("builtin.get_item", f"updated_state_{i}", step, index=1)
    output = call("builtin.tuple", "outputs", embedding, *results)
    builder.function("main", (token, state, *hidden), (output, current))
    ir.emit_module(builder.build(entry="main"), path)
    return tuple(rotary_attrs["inverse_frequencies"])


def verify_artifact(directory, path):
    cli(directory, "frontend-verify-final-ir", "verify", path / "ir/final.py",
        "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    cli(directory, "frontend-verify-artifact", "artifact", "verify", path)
    manifest = json.loads((path / "artifact.json").read_text())
    return manifest["codegen"]["kernels"]


def prepare_artifact(directory, imported, supplied):
    full_model = None
    if supplied is not None:
        programs = verify_artifact(directory, supplied)
        if len(programs) in (66, 67, 81, 82, 83):
            full_model = supplied
            supplied = None
    if supplied is None:
        local = EXAMPLE / ".local"
        path = directory / "frontend-artifact"
        cli(directory, "frontend-compile", "compile", "--input", imported, "--checkpoint", CHECKPOINT,
            "--mode", "decode-1", "--target", TARGET, "--codegen-backend", "triton", "--emit-executable",
            "--checkpoint-integrity-report", local / "cache/integrity/checkpoint-integrity.json",
            "--rdata-cache-dir", local / "cache/rdata-cache", "--output", path)
        programs = verify_artifact(directory, path)
    else:
        path = supplied
    assert len(programs) in (33, 48, 49)
    symbols = [program["entry_symbol"] for program in programs]
    for symbol in ("flagmega_main_rms_qkv_proj", "flagmega_main_rope_kv_cache_gqa_decode"):
        assert symbol in symbols and sum(name.startswith(symbol) for name in symbols) == LAYERS
    gqa_calls = 2 if len(programs) == 33 else 1
    assert all(len(program["calls"]) == gqa_calls for program in programs
               if "rope_kv_cache_gqa_decode" in program["entry_symbol"])
    for program in programs:
        assert program["entry_symbol"].startswith("flagmega_main_"), program
        assert program["launch_pdl"] is True and program["requires_grid_wide_sync"] is False, program
        assert program["program_kind"] == "ordinary", program
    return path, full_model, len(programs)


def environment():
    properties = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and (properties.major, properties.minor) == (9, 0)
    uuid = "GPU-" + str(properties.uuid).removeprefix("GPU-")
    values = subprocess.check_output(
        ["nvidia-smi", "-i", uuid,
         "--query-gpu=name,driver_version,clocks.applications.graphics,clocks.applications.memory",
         "--format=csv,noheader,nounits"], text=True)
    gpu, driver, sm_clock, mem_clock = map(str.strip, values.split(","))
    assert "H800" in gpu
    flagtree = subprocess.check_output(
        ["git", "-C", str(EXAMPLE / ".local/flagtree-sm90"), "rev-parse", "HEAD"], text=True).strip()
    return dict(gpu=gpu, driver=driver, torch=str(torch.__version__), flagtree=flagtree, gpu_uuid=uuid,
                sm_count=properties.multi_processor_count, target=TARGET,
                flagmega_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                application_graphics_clock_mhz=sm_clock, application_memory_clock_mhz=mem_clock)


def reference(state, hidden, inv_freq, position):
    device = hidden[0].device
    angles = torch.tensor(inv_freq, device=device, dtype=torch.float32) * position
    cos, sin = angles.cos().repeat(2), angles.sin().repeat(2)

    def rope(value):
        first, last = value.float().chunk(2, dim=-1)
        rotated = torch.cat((-last, first), dim=-1)
        return (value.float() * cos + rotated * sin).to(torch.bfloat16)

    expected, appended = [], []
    with safe_open(CHECKPOINT / "model.safetensors", framework="pt", device=0) as weights:
        embedding = weights.get_slice("model.embed_tokens.weight")[TOKEN:TOKEN + 1]
        tokens = torch.arange(position, device=device)
        offsets = tokens % CONFIG.block_size
        pages = state.block_table[0, tokens // CONFIG.block_size].long()
        for i, activation in enumerate((embedding, *hidden)):
            prefix = f"model.layers.{i}."
            norm_weight = weights.get_tensor(prefix + "input_layernorm.weight")
            x = activation.float()
            x_norm = (x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).to(torch.bfloat16)
            x_norm = (x_norm * norm_weight).float()
            q, k, v = [
                (x_norm @ weights.get_tensor(prefix + f"self_attn.{role}.weight").float().T)
                .to(torch.bfloat16).view(-1, DIM)
                for role in WEIGHT_ROLES
            ]
            q, k = rope(q), rope(k)
            cache = state.kv_caches[pages, i, :, offsets].flatten(-2)
            keys = torch.cat((cache[:, 0], k[None]), dim=0).repeat_interleave(Q_HEADS // KV_HEADS, dim=1).float()
            values = torch.cat((cache[:, 1], v[None]), dim=0).repeat_interleave(Q_HEADS // KV_HEADS, dim=1).float()
            scores = torch.einsum("hd,thd->ht", q.float(), keys) * DIM ** -0.5
            attention = torch.einsum("ht,thd->hd", scores.softmax(-1), values).reshape(1, WIDTH)
            o_weight = weights.get_tensor(prefix + "self_attn.o_proj.weight")
            projected = attention.to(torch.bfloat16).float() @ o_weight.float().T
            expected.append((projected + activation.float()).to(torch.bfloat16))
            appended.extend((k, v))
    return [embedding, *expected], appended


def metrics(actual, reference):
    a, b = actual.float().flatten(), reference.float().flatten()
    error = a - b
    return {
        "finite": bool(a.isfinite().all() & b.isfinite().all()),
        "cosine": float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0)),
        "relative_l2": float(error.norm() / b.norm()),
        "peak_normalized_max_abs": float(error.abs().max() / b.abs().max()),
    }


def parity(directory, name, state, outputs, expected, position):
    physical = int(state.block_table[0, position // CONFIG.block_size])
    current = state.kv_caches[physical, :, :, position % CONFIG.block_size].flatten(-2)
    reference_out, reference_cache = expected
    tensors = {key: metrics(value, ref) for key, value, ref in zip(
        ["embedding", *(f"o_proj_res_{i}" for i in range(LAYERS))],
        outputs, reference_out, strict=True)}
    tensors.update({f"{role}_{i}": metrics(current[i, j], reference_cache[2 * i + j])
                    for i in range(LAYERS) for j, role in enumerate(("key", "value"))})
    seq_len = int(state.seq_lens[0])
    report = dict(tensors=tensors, initial_seq_len=position, seq_len=seq_len,
                  slot_mapping=int(state.slot_mapping[0]), query_start_loc=state.query_start_loc.tolist())
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    assert seq_len == position + 1 and report["slot_mapping"] == position, report
    assert report["query_start_loc"] == [0, 1], report
    for key, entry in tensors.items():
        assert (entry["finite"] and entry["cosine"] > 0.9999 and entry["relative_l2"] <= 0.015
                and entry["peak_normalized_max_abs"] <= 0.025), (key, entry)
    return report


def o_proj_wave1_ctas(grid, registers, warps, sm_count):
    # Hopper allocates registers in groups of 256 per warp.
    cta_registers = ((registers + 7) // 8) * 256 * warps
    whole, extra = divmod(prod(grid), sm_count)
    return {
        cap: ((sm_count - extra) * (max(0, 65536 - whole * cta_registers) // (128 * cap))
              + extra * (max(0, 65536 - (whole + 1) * cta_registers) // (128 * cap)))
        for cap in (80, 96, 112, 128)
    }


def o_proj_one_wave(grid, registers, warps, sm_count):
    return {cap: capacity >= 512 for cap, capacity in o_proj_wave1_ctas(grid, registers, warps, sm_count).items()}


def inspect_pdl_sass(compiled, cubin, sass):
    prefix, wait, after = sass.partition("ACQBULK")
    if compiled.name == "flagmega_main_program_0":
        assert wait and "PREEXIT" in after and "PREEXIT" not in prefix, (compiled.name, cubin)
        calls = re.findall(r"\bCALL(?:\.[A-Z]+)*\b", sass)
        functions = re.findall(r"Function\s*:\s*(\S+)", sass)
        targets = re.findall(r"\bcall(?:\.uni)?\s+(?:\([^)]*\)\s*,\s*)?([\w$]+)",
                             compiled.asm["ptx"])
        assert not calls, (compiled.name, cubin, calls, functions, targets)
        return dict(acqbulk_before_preexit=True, embedding_inlined=True, rotary_embedding_inlined=True,
                    sass_call_count=len(calls),
                    sass_functions=functions, ptx_call_targets=targets)
    functions = re.split(r"^\s*Function\s*:", sass, flags=re.M)
    loads = []
    prefetches = []
    for function in functions:
        before, acquire, _ = function.partition("ACQBULK")
        if not acquire:
            continue
        instructions = re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\b", before)
        loads.extend(instructions)
        vectors = [mnemonic for mnemonic in instructions if re.search(r"\.(64|128)(\.|$)", mnemonic)]
        prefetches.extend(op for op in vectors if "rms_qkv_proj" not in compiled.name or ".EL" not in op)
    assert prefetches, (compiled.name, cubin, loads)
    return dict(pre_acqbulk_ldg_count=len(loads), pre_acqbulk_data_ldg_count=len(prefetches),
                sass_bar_sync_count=len(re.findall(r"\bBAR\.SYNC(?:\.[A-Z0-9]+)*\b", sass)))


def pdl_prefetch_segments(ptx):
    """Collect the instructions that can reach each PDL wait along prefetch paths."""
    segments = []
    block_end = re.compile(r"^\s*(?:(@!?%p\d+)\s+)?(bra(?:\.uni)?|ret(?:\.uni)?|exit)\b\s*([^;]*);", re.M)
    labels = re.compile(r"^\s*(\$L__BB\w+):", re.M)
    for function in re.split(r"(?=^\s*(?:\.visible\s+)?\.(?:entry|func)\b)", ptx, flags=re.M):
        if "griddepcontrol.wait;" not in function:
            continue
        boundaries = sorted({0, len(function), *(m.start() for m in labels.finditer(function)),
                             *(m.end() for m in block_end.finditer(function))})
        blocks = [function[start:end] for start, end in zip(boundaries, boundaries[1:])]
        label_indices = {match[1]: i for i, block in enumerate(blocks) if (match := labels.match(block))}
        successors = [set() for _ in blocks]
        for i, block in enumerate(blocks):
            transfer = block_end.search(block)
            if transfer and transfer[2].startswith("bra"):
                successors[i].add(label_indices[transfer[3].strip()])
            if i + 1 < len(blocks) and (not transfer or transfer[1]):
                successors[i].add(i + 1)
        sources = [set() for _ in blocks]
        for i, destinations in enumerate(successors):
            for dest in destinations:
                sources[dest].add(i)
        for i, block in enumerate(blocks):
            prefix, wait, _ = block.partition("griddepcontrol.wait;")
            if not wait:
                continue
            visited = {i}
            pending = list(sources[i])
            while pending:
                parent = pending.pop()
                if parent not in visited and "griddepcontrol.wait;" not in blocks[parent]:
                    visited.add(parent)
                    pending.extend(sources[parent])
            segments.append("".join(prefix if j == i else blocks[j] for j in sorted(visited)))
    assert 1 <= len(segments) <= 4
    return segments


def inspect_programs(directory, path, runtime):
    directory.mkdir(parents=True, exist_ok=True)
    dump = directory / "frontend-dumps"
    checks = {}
    codegen = json.loads((path / "artifact.json").read_text())["codegen"]
    sources = {entry["symbol"]: path / entry["source"] for entry in codegen["program_sources"]}
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    for prepared in runtime._prepared:
        compiled = prepared.compiled_kernel
        if compiled.name in checks:
            assert checks[compiled.name]["compiled_hash"] == compiled.hash
            continue
        report = prepared.resource_report
        ttgir, ptx = compiled.asm["ttgir"], compiled.asm["ptx"]
        layouts = ttgir.count("ttg.convert_layout")
        assert layouts == 0 and report["spill_bytes"] == 0 and report["launch_pdl"], (layouts, report)
        assert report["spill_store_bytes"] == report["spill_load_bytes"] == report["local_memory_bytes"] == 0, report
        fused = "atom.global.gpu.acq_rel.add.u64" in ptx and "rope_kv_cache_gqa_decode" in compiled.name
        qkv = "rms_qkv_proj" in compiled.name
        gqa = "rope_kv_cache_gqa_decode" in compiled.name
        waits = ptx.count("griddepcontrol.wait;")
        releases = ptx.count("griddepcontrol.launch_dependents;")
        assert (1 <= waits <= 4 if gqa else waits == 1) and releases == waits, report
        segments = pdl_prefetch_segments(ptx)
        assert len(segments) == waits and "st.global" in ptx, compiled.name
        assert all("st.global" not in segment for segment in segments), compiled.name
        if qkv:
            source = sources[compiled.name].read_text()
            block_k, = re.findall(r"^\s*BLOCK_K: tl\.constexpr = min\(PADDED_WIDTH, (\d+)\)$", source, re.M)
            if int(block_k) == 256:
                assert report["registers_per_thread"] <= 128, report
        between = re.findall(
            r"griddepcontrol\.wait;((?:(?!griddepcontrol\.(?:wait|launch_dependents);).)*)"
            r"griddepcontrol\.launch_dependents;", ptx, re.S)
        kernel_dir = dump / compiled.hash
        kernel_dir.mkdir(parents=True, exist_ok=True)
        cubin = kernel_dir / f"{compiled.name}.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        sass_text = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
        (kernel_dir / f"{compiled.name}.sass").write_text(sass_text)
        sass = dict(
            cuobjdump_resources=subprocess.check_output(["cuobjdump", "-res-usage", str(cubin)], text=True),
            sass_bf16_conversion_count=len(re.findall(r"\bF2FP\.BF16\b", sass_text)),
            sass_prmt_count=len(re.findall(r"\bPRMT\b", sass_text)),
            sass_acqbulk_count=len(re.findall(r"\bACQBULK\b", sass_text)),
            sass_global_load_count=len(re.findall(r"\bLDG\b", sass_text)),
            n_spills=compiled.n_spills,
            ptxas_spill_store_bytes=report["spill_store_bytes"],
            ptxas_spill_load_bytes=report["spill_load_bytes"],
        )
        if qkv or gqa:
            for segment in segments:
                assert "ld.global" in segment and ".nc" not in segment and "st.global" not in segment, compiled.name
            sass.update(inspect_pdl_sass(compiled, cubin, sass_text))
        if fused:
            assert "ld.global.cg.b64" in ptx and re.search(r"ld\.global\.cg\.(?:v[24]\.)?b(?:16|32)", ptx)
        if compiled.name == "flagmega_main_program_0":
            sass.update(inspect_pdl_sass(compiled, cubin, sass_text))
        if fused:
            warps = report["num_warps"]
            assert warps in (4, 8) and report["registers_per_thread"] <= 128
            wave_slots = sm_count * (65536 // (warps * 32 * 128))
            assert prod(report["grid"]) <= wave_slots
            occupancy = dict(fused_wave_slots=wave_slots, fused_grid_is_single_wave=True)
        else:
            capacity = o_proj_wave1_ctas(report["grid"], report["registers_per_thread"], report["num_warps"], sm_count)
            occupancy = dict(o_proj_res_wave1_ctas=capacity,
                             o_proj_res_one_wave={cap: ctas >= 512 for cap, ctas in capacity.items()})
        checks[compiled.name] = {**report, "compiled_hash": compiled.hash, "convert_layout_count": layouts,
                                 "cta_registers": report["registers_per_thread"] * report["num_warps"] * 32,
                                 "allocated_registers_per_cta": ((report["registers_per_thread"] + 7) // 8)
                                 * 256 * report["num_warps"],
                                 "no_allocate_l2_256b_loads": ptx.count("ld.global.L1::no_allocate.L2::256B"),
                                 "evict_first_l2_256b_loads": ptx.count("ld.global.L1::evict_first.L2::256B"),
                                 "l2_evict_first_policy_loads": ptx.count(
                                     "ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32"),
                                 "no_allocate_l2_128b_loads": ptx.count("ld.global.L1::no_allocate.L2::128B"),
                                 "l2_evict_first_128b_policy_loads": ptx.count(
                                     "ld.global.L1::no_allocate.L2::128B.L2::cache_hint.v4.b32"),
                                 "pdl_wait_count": waits, "pdl_release_count": releases,
                                 "loads_before_wait": sum(segment.count("ld.global") for segment in segments),
                                 "loads_after_wait_before_launch": (sum(segment.count("ld.global") for segment in between)
                                                                     if "launch_dependents;" not in segments[0] else 0),
                                 "bar_sync_count": ptx.count("bar.sync"),
                                 **occupancy,
                                 **sass}
        (kernel_dir / f"{compiled.name}.ttgir").write_text(ttgir)
        (kernel_dir / f"{compiled.name}.ptx").write_text(ptx)
    (directory / "frontend-programs.json").write_text(json.dumps(checks, indent=2) + "\n")
    evidence = directory / "frontend-ttgir"
    cli(directory, "frontend-pin-ttgir", "analyze", "ttgir", "--artifact", path, "--dump-dir", dump,
        "--output", evidence)
    analysis = cli(directory, "frontend-analyze", "analyze", "--artifact", path, "--ttgir-evidence", evidence)
    assert not analysis["analysis"]["findings"] and not analysis["ttgir"]["analysis"]["findings"], analysis
    return checks


def capture(stream, state, runtime, bindings, position):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        state.seq_lens.fill_(position)
        runtime.run_into(*bindings)
    return graph


def measure(graphs, runs, warmups=5):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def sample(graph):
        start.record()
        for _ in range(STEPS):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / STEPS

    def collect(count):
        if not count:
            return tuple(() for _ in graphs)
        samples = [tuple(sample(graph) for graph in graphs) for _ in range(count)]
        return tuple(zip(*samples, strict=True))

    return collect(warmups), collect(runs)


def verify_full_model(path):
    report = path.parent / "full-numerics.json"
    if not report.is_file():
        report = path.parent / "numerics.json"
    full_gate = json.loads(report.read_text())
    assert full_gate["numerics"] == "pass" and full_gate["first_token"] == TOKEN


def run_frontend(directory, path, frequencies, runs, *, verify_before_timing, warmups=5, check_only=False):
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        device = "cuda:0"
        generator = torch.Generator(device=device).manual_seed(2026)
        state = create_paged_attention_state(CONFIG, device=device)
        for page in range(2):
            state.kv_caches[page].normal_(mean=0.0, std=0.35, generator=generator)
        hidden = [torch.randn((1, WIDTH), dtype=torch.bfloat16, device=device, generator=generator)
                  for _ in range(LAYERS - 1)]
        outputs = [torch.empty((1, WIDTH), dtype=torch.bfloat16, device=device) for _ in range(LAYERS + 1)]
        token = torch.tensor([TOKEN], device=device, dtype=torch.int32)
        runtime = load(path, device=device)
        parameters = {"input_ids": token, **{f"hidden_{i}": h for i, h in enumerate(hidden, 1)},
                      **{f"state.{field}": getattr(state, field) for field, _ in CONFIG.ref_type.fields}}
        output_iterator = iter(outputs)
        bindings = tuple(next(output_iterator) if arg["role"] == "result" else parameters[arg["buffer"]]
                         for arg in runtime.external_arguments)
        try:
            runtime.prepare(*bindings)
            positions = (POSITION, OVERFLOW_POSITION, SHORT_POSITION)
            for pos in (0, 1, 32, 64, 128, 160, 192, 256, 260, 272, *positions):
                expected = reference(state, hidden, frequencies, pos)
                state.seq_lens.fill_(pos)
                runtime.run_into(*bindings)
                parity(directory, f"frontend-parity-{pos}", state, outputs, expected, pos)
            inspect_programs(directory, path, runtime)
            print("Standalone parity, launch resources, PTX and analysis passed", flush=True)
            if check_only:
                return
            verify_before_timing()
            # Seed all three current slots before computing references so that
            # each graph observes the same history regardless of replay order.
            references = {pos: reference(state, hidden, frequencies, pos) for pos in positions}
            pdl_graphs = tuple(capture(stream, state, runtime, bindings, pos) for pos in positions)
            # The matched baseline uses the same cubins and disables CUDA's launch attribute.
            for program in runtime._prepared:
                # Structured programs bind an invocation around the prepared launcher.
                prepared = getattr(program, "prepared", program)
                prepared._launcher = copy(prepared.compiled_kernel.run)
                prepared._launcher.launch_pdl = False
            baseline_graphs = []
            for pos in positions:
                suffix = "" if pos == POSITION else f"-{pos}"
                state.seq_lens.fill_(pos)
                runtime.run_into(*bindings)
                parity(directory, f"frontend-parity-no-pdl{suffix}", state, outputs, references[pos], pos)
                baseline_graphs.append(capture(stream, state, runtime, bindings, pos))
            for pos, pdl_graph, baseline_graph in zip(positions, pdl_graphs, baseline_graphs, strict=True):
                suffix = "" if pos == POSITION else f"-{pos}"
                for name, graph in (("pdl", pdl_graph), ("no-pdl", baseline_graph)):
                    for _ in range(2):
                        graph.replay()
                    parity(directory, f"frontend-graph-parity-{name}{suffix}", state, outputs, references[pos], pos)
            graphs = tuple(graph for pair in zip(pdl_graphs, baseline_graphs, strict=True) for graph in pair)
            return measure(graphs, runs, warmups)
        finally:
            stream.synchronize()
            runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--skip-full-model-verify", action="store_true",
                        help="time an intermediate standalone sweep configuration")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if args.out_dir is None and args.runs_json is None:
        parser.error("provide --out-dir or --runs-json")
    directory = (args.out_dir or args.runs_json.parent).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    env = environment()
    imported = directory / "frontend.py"
    frequencies = build_frontend(imported)
    cli(directory, "frontend-verify-ir", "verify", imported, "--expect-stage", "imported",
        "--expect-dialect", "high_level")
    path, full_model, frontend_launches = prepare_artifact(directory, imported, args.artifact)
    if full_model is not None:
        from flagmega.serving.backend import ArtifactBackend

        with torch.inference_mode():
            backend = ArtifactBackend.load(full_model, cuda_graph=False, warmups=0)
            try:
                inspect_programs(directory / "full-model-audit", full_model, backend.model)
            finally:
                backend.close()

    def verify_before_timing():
        if full_model is not None and not args.skip_full_model_verify:
            verify_full_model(full_model)

    timing = run_frontend(directory, path, frequencies, args.runs, warmups=args.warmups,
                          check_only=args.check_only, verify_before_timing=verify_before_timing)
    if timing is None:
        return
    (warmups, baseline_warmups, overflow_warmups, overflow_baseline_warmups, short_warmups, short_baseline_warmups), (
        runs, baseline, overflow_runs, overflow_baseline, short_runs, short_baseline,
    ) = timing
    command = [sys.executable, *sys.argv]
    traffic = (LAYERS * (2 * WIDTH * (sum(SIZES) + WIDTH + 1) + 4 * (POSITION + 1) * KV_HEADS * DIM)
               + 2 * WIDTH)
    report = dict(command=command, argv=sys.argv, runs=runs, runs_ms=runs, unit="ms", direction="lower",
                  boundary=f"{frontend_launches} launches, {BOUNDARY}", environment=env,
                  launch_count=frontend_launches, warmups_ms=warmups, replays_per_run=STEPS,
                  includes_in_graph_position_reset=True, no_pdl_runs_ms=baseline,
                  no_pdl_warmups_ms=baseline_warmups, median_ms=statistics.median(runs),
                  no_pdl_median_ms=statistics.median(baseline), seq_len=POSITION + 1,
                  short_seq_len=SHORT_POSITION + 1, short_runs_ms=short_runs,
                  short_median_ms=statistics.median(short_runs), short_warmups_ms=short_warmups,
                  short_no_pdl_runs_ms=short_baseline, short_no_pdl_warmups_ms=short_baseline_warmups,
                  short_no_pdl_median_ms=statistics.median(short_baseline),
                  overflow_seq_len=OVERFLOW_POSITION + 1, overflow_runs_ms=overflow_runs,
                  overflow_no_pdl_runs_ms=overflow_baseline, overflow_warmups_ms=overflow_warmups,
                  overflow_no_pdl_warmups_ms=overflow_baseline_warmups,
                  overflow_median_ms=statistics.median(overflow_runs),
                  overflow_no_pdl_median_ms=statistics.median(overflow_baseline), effective_bytes=traffic,
                  effective_gb_s=traffic / statistics.median(runs) / 1e6)
    runs_file = args.runs_json or directory / "runs.json"
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    runs_file.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
