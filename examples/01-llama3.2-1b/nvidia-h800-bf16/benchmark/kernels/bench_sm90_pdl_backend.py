#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the ordinary SM90 PDL backend launches of one context-160 decode."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache, partial
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from flagmega.analyze.ttgir import parse_convert_layouts
from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import render_kernel
from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import (
    DEFAULT_GEOMETRIES, Geometry, rms_lm_head_argmax_grid,
)


CHECKPOINT = Path(os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct"))
REFERENCE = Path(__file__).resolve().parents[1] / "reference_ppl.json"
ROLES = ("o_proj_res", "rms_glu", "down_proj_res", "lm_head")
KEYS = dict(zip(ROLES, ("residual_short", "rms_dense_matmul_glu", "residual_long", "rms_lm_head_argmax")))
HBM_GB_S = 3352.32
CONTEXT = 160


def resolve_geometry(geometry, sharded):
    if not sharded:
        return geometry
    return replace(
        geometry,
        ctas_per_sm=geometry.sharded_ctas_per_sm if geometry.sharded_ctas_per_sm is not None else geometry.ctas_per_sm,
        maxnreg=geometry.sharded_maxnreg if geometry.sharded_maxnreg is not None else geometry.maxnreg,
    )


def launch(variant, args, n, k, geometry, *, pdl, sm_count, epsilon=1e-5,
           phase="body", prefetch_residual=None, sharded_sum_input=False, sharded_sum_output=False,
           clear_shards=True, inline_merge=None):
    g = resolve_geometry(geometry, sharded_sum_input or sharded_sum_output)
    effective_res = g.prefetch_residual if prefetch_residual is None else prefetch_residual
    effective_inline = g.inline_merge if inline_merge is None else inline_merge
    kernel = render_kernel(variant, phase, warp_norm=g.warp_norm, persistent=g.persistent,
                           round_activation=g.round_activation, work_queue_reserve=g.work_queue_reserve,
                           single_round_norm=g.single_round_norm, release_early=g.release_early, cache_mode=g.cache_mode,
                           norm_mode=g.norm_mode, release_mode=g.release_mode, work_queue=g.work_queue,
                           sharded_sum_input=sharded_sum_input, sharded_sum_output=sharded_sum_output,
                           clear_shards=clear_shards, split_mid_k=g.split_mid_k, inline_merge=effective_inline)
    partials = rms_lm_head_argmax_grid(n, g.tile_n, sm_count, g.ctas_per_sm, balance=g.balance_grid)
    tasks = (n + g.tile_n - 1) // g.tile_n
    if variant == "rms_lm_head_argmax":
        tasks = partials if phase == "body" else 1
    elif g.persistent:
        tasks = partials
    options = {"num_warps": 4 if phase == "merge" else g.num_warps, "launch_pdl": pdl}
    if g.maxnreg is not None and phase != "merge":
        options["maxnreg"] = g.maxnreg
    return kernel[(tasks,)](
        *args, n, k, g.tile_n, g.block_k, g.num_warps, pdl, g.collaborative, g.register_norm,
        epsilon, 0.0, partials, g.prefetch_k, effective_res, g.unroll, **options,
    )


def _ptx_global_loads(ptx):
    parameters = {}
    for line in ptx.splitlines():
        parameter = re.search(r"ld\.param\.\w+\s+(%rd\d+),\s*\[\w+_param_(\d+)\]", line)
        if parameter:
            parameters[parameter[1]] = {int(parameter[2])}
            continue
        load = re.search(r"ld\.global[^ ]* .*?\[\s*(%rd\d+)", line)
        if load:
            yield parameters.get(load[1], set()), line
            continue
        assign = re.match(r"\s*\w+(?:\.\w+)+\s+(%rd\d+),([^;]+);", line)
        if assign:
            parameters[assign[1]] = set().union(
                *(parameters.get(reg, set()) for reg in re.findall(r"%rd\d+", assign[2]))
            )


def spill_bytes(compiled):
    return tuple(int(getattr(compiled.metadata, f"ptxas_spill_{kind}_bytes", 0) or 0)
                 for kind in ("store", "load"))


def _reaches_global_store(ptx, signal):
    # PTX can lay out the release block after the store and branch back to it.
    lines = ptx.splitlines()
    labels = {label[1]: index for index, line in enumerate(lines)
              if (label := re.match(r"\s*([.$\w]+):", line))}
    pending = [next(index + 1 for index, line in enumerate(lines) if signal in line)]
    visited = set()
    while pending:
        index = pending.pop()
        if index >= len(lines) or index in visited:
            continue
        visited.add(index)
        instruction = lines[index].strip()
        if re.match(r"(?:@\S+\s+)?st\.global\b", instruction):
            return True
        branch = re.match(r"(@\S+\s+)?bra(?:\.uni)?\s+(\S+);", instruction)
        if branch:
            pending.append(labels[branch[2]])
        if not re.match(r"(?:ret|exit)\b", instruction) and (not branch or branch[1]):
            pending.append(index + 1)
    return False


@lru_cache(maxsize=512)
def sass_counts(cubin, cuobjdump):
    with TemporaryDirectory(prefix="flagmega-sass-") as directory:
        path = Path(directory) / "kernel.cubin"
        path.write_bytes(cubin)
        sass = subprocess.check_output([cuobjdump, "-sass", str(path)], text=True)
        resources = subprocess.check_output([cuobjdump, "-res-usage", str(path)], text=True)
    before, wait, _ = sass.partition("ACQBULK")
    # Cached RMS scales and residuals use evict-last. Count only weight cache policies.
    loads = re.findall(r"\bLDG\.E[^;]*;", before) if wait else ()
    weights = sum(".CONSTANT" not in load and bool(re.search(r"\.(?:EF|NA|LTC(?:128|256)B)(?=\.|\s)", load))
                  for load in loads)
    evict_last = sum(bool(re.search(r"\.EL(?=\.|\s)", load)) for load in loads)
    return dict(
        sass_acqbulk_count=len(re.findall(r"\bACQBULK\b", sass)),
        sass_bar_sync_count=len(re.findall(r"\bBAR\.SYNC\b", sass)),
        sass_global_load_count=len(re.findall(r"\bLDG\b", sass)),
        sass_bf16_conversion_count=len(re.findall(r"\bF2FP\.BF16\b", sass)),
        sass_prmt_count=len(re.findall(r"\bPRMT\b", sass)),
        cuobjdump_resources=resources,
        sass_pre_acqbulk_weight_ldgs=weights,
        sass_pre_acqbulk_evict_last_ldgs=evict_last,
    )


def residency(tasks, sm_count, registers, num_warps):
    allocated = ((registers + 7) // 8) * 8
    launched = (tasks + sm_count - 1) // sm_count
    regs_per_cta = allocated * 32 * num_warps
    used = launched * regs_per_cta
    free = max(0, 65536 - used)
    underfilled = launched * sm_count - tasks
    underfilled_free = max(0, 65536 - max(0, launched - 1) * regs_per_cta)
    free_slots = (sm_count - underfilled) * (free // 8192) + underfilled * (underfilled_free // 8192)
    return dict(tasks=tasks, num_warps=num_warps, launched_ctas_per_sm=launched,
                register_ctas_per_sm=65536 // regs_per_cta, used_regs_per_sm=used, free_regs_per_sm=free,
                free_4w64_slots_per_sm=free // 8192, underfilled_sms=underfilled,
                total_free_4w64_slots_at_t0=free_slots)


def assembly_gate(compiled, *, pdl, merge=False, activation_prefetch=False, norm=False, warp_norm=False,
                  sharded_sum_input=False, check_operands=True):
    ptx = compiled.asm["ptx"]
    conversions = len(parse_convert_layouts(compiled.asm["ttgir"]))
    stores, loads = spill_bytes(compiled)
    # PTX debug filenames may contain a ".local/" directory component.
    uses_local_memory = bool(re.search(r"\.local(?=[\s.\[;]|$)", ptx))
    if conversions or compiled.n_spills != 0 or stores + loads or uses_local_memory:
        raise AssertionError(f"Layout conversions={conversions}, register spills={compiled.n_spills}, "
                             f"PTXAS spill store/load bytes={stores}/{loads}, local memory={uses_local_memory}")
    vector_load = r"\bld\.global\.L1::(?:evict_first|no_allocate)(?:\.L2::(?:cache_hint|128B|256B))*\.v4\.b32\b"
    if not merge and not re.search(vector_load, ptx):
        raise AssertionError("Missing 128-bit evict-first weight loads")
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        raise AssertionError("cuobjdump is required for assembly verification")
    sass = sass_counts(compiled.asm["cubin"], cuobjdump)
    if pdl:
        wait = "griddepcontrol.wait;"
        launch = "griddepcontrol.launch_dependents;"
        if ptx.count(wait) != 1 or ptx.count(launch) != 1 or ptx.index(wait) > ptx.index(launch):
            raise AssertionError("Unexpected PDL instruction count or ordering")
        before = ptx.partition(wait)[0]
        if re.search(r"\bld\.global(?:\.[\w:]+)*\.nc\b", before):
            raise AssertionError("Non-coherent global load before PDL wait")
        if "st.global" in before or (not merge and not re.search(vector_load, before)):
            raise AssertionError("Weight prefetch or output-store ordering violated")
        if not sass["sass_acqbulk_count"]:
            raise AssertionError("Missing SASS ACQBULK")
        if not merge and not sass["sass_pre_acqbulk_weight_ldgs"]:
            raise AssertionError("No weight LDG.E before SASS ACQBULK")
        if activation_prefetch and not sass["sass_pre_acqbulk_evict_last_ldgs"]:
            raise AssertionError("No evict-last residual LDG.E before SASS ACQBULK")
        if check_operands:
            allowed = set()
            if not merge:
                allowed.update((1, 2, 3) if norm else (1,))
                if activation_prefetch:
                    allowed.add(2)
            early_loads = list(_ptx_global_loads(before))
            for origins, instruction in early_loads:
                if len(origins) != 1 or not origins <= allowed:
                    raise AssertionError(f"Unverified or dependent input read before PDL wait: {instruction}")
            if activation_prefetch and not any(origins == {2} for origins, _ in early_loads):
                raise AssertionError("Proven residual did not prefetch before PDL wait")
            if not merge:
                weight_origins = {2} if norm and "lm_head" in compiled.name else {2, 3} if norm else {1}
                prefetched = set().union(
                    *(origins for origins, instruction in early_loads if re.search(vector_load, instruction))
                )
                if not weight_origins <= prefetched:
                    raise AssertionError(f"Weight parameters {weight_origins - prefetched} are missing early vector loads")
            if not sharded_sum_input and not any(origins == {0} for origins, _ in _ptx_global_loads(ptx)):
                raise AssertionError("Missing dependent input read")
        if not _reaches_global_store(ptx, launch):
            raise AssertionError("PDL launch signal must precede the final global write")
    elif "griddepcontrol." in ptx:
        raise AssertionError("No-PDL control still contains grid dependency instructions")
    barriers = len(re.findall(r"\bbar\.sync\b", ptx))
    shared = compiled.metadata.shared
    if warp_norm and (barriers or shared):
        raise AssertionError(f"Warp-local RMS used {barriers} CTA barriers and {shared} shared bytes")
    return {"compiled_hash": compiled.hash, "symbol": compiled.name,
            "registers": compiled.n_regs, "n_regs": compiled.n_regs, "spills": compiled.n_spills,
            "local_memory_bytes": compiled.n_spills * 4,
            "stack_frame_bytes": int(getattr(compiled.metadata, "ptxas_stack_frame_bytes", 0)),
            "n_spills": compiled.n_spills, "convert_layout_count": conversions,
            "spill_store_bytes": stores, "spill_load_bytes": loads, "spill_bytes": stores + loads,
            "ptxas_spill_bytes": stores + loads,
            "ptxas_spill_store_bytes": stores, "ptxas_spill_load_bytes": loads,
            "ptx_uses_local_memory": uses_local_memory,
            **sass,
            "barriers": barriers, "shared_bytes": shared, "prefetch_residual": activation_prefetch}


def rms(value, weight, eps):
    source = value.float()
    norm = source * (source.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (norm.to(torch.bfloat16).float() * weight.float()).to(torch.bfloat16)


def projection(x, w):
    return F.linear(x.float(), w.float())


def compare(actual, expected, label):
    actual, expected = actual.float().flatten(), expected.float().flatten()
    if not torch.isfinite(actual).all().item():
        raise AssertionError(f"{label} contains nonfinite values")
    denominator = torch.linalg.vector_norm(expected).item()
    error = torch.linalg.vector_norm(actual - expected).item()
    rel_l2 = error / denominator if denominator else (0.0 if error == 0 else float("inf"))
    cosine = F.cosine_similarity(actual, expected, dim=0).item() if denominator else float(error == 0)
    if rel_l2 > 1.5e-2 or cosine < 0.9998:
        raise AssertionError(f"{label} relative L2 {rel_l2:.8f}, cosine {cosine:.8f}")
    return {"relative_l2": rel_l2, "cosine": cosine}


class Backend:
    def __init__(self, checkpoint):
        from transformers import AutoModelForCausalLM

        torch.backends.cuda.matmul.allow_tf32 = False
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa",
        ).to("cuda").eval()
        self.layers = self.model.model.layers
        self.sm_count = torch.cuda.get_device_properties(0).multi_processor_count
        self.epsilon = self.model.config.rms_norm_eps
        tokens = json.loads(REFERENCE.read_text())["eval_token_ids"][:CONTEXT]
        if len(tokens) != CONTEXT:
            raise ValueError("The recorded evaluation sequence must contain 160 tokens")
        self.token_ids = torch.tensor([tokens], device="cuda", dtype=torch.long)
        self.attention = [None] * len(self.layers)
        self.real_residual = [None] * len(self.layers)
        handles = []
        for index, layer in enumerate(self.layers):
            handles.append(layer.register_forward_pre_hook(partial(self._capture, self.real_residual, index)))
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(partial(self._capture, self.attention, index)))
        try:
            # The last token uses the preceding 159 positions as its real context.
            self.model.model(self.token_ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        self.scratch = {}
        self.counters = {}
        self._references()

    @staticmethod
    def _capture(destination, index, _module, arguments):
        destination[index] = arguments[0][:, -1, :].contiguous().clone()

    def _references(self):
        self.reference = {role: [] for role in ROLES}
        self.outputs = {role: [] for role in ROLES}
        self.inputs = {role: [] for role in ROLES}
        self.weights = {role: [] for role in ROLES}
        hidden = self.real_residual[0]
        for index, layer in enumerate(self.layers):
            o_weight = layer.self_attn.o_proj.weight
            norm_weight = layer.post_attention_layernorm.weight
            gate, up, down = (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight)
            after = (projection(self.attention[index], o_weight) + hidden.float()).to(torch.bfloat16)
            normalized = rms(after, norm_weight, self.epsilon)
            glu = (F.silu(projection(normalized, gate)).to(torch.bfloat16).float()
                   * projection(normalized, up)).to(torch.bfloat16)
            final = (projection(glu, down) + after.float()).to(torch.bfloat16)
            rows = (
                ("o_proj_res", after, (self.attention[index], o_weight, hidden), (o_weight,)),
                ("rms_glu", glu, (after, norm_weight, gate, up), (gate, up)),
                ("down_proj_res", final, (glu, down, after), (down,)),
            )
            for role, output, inputs, weights in rows:
                self.reference[role].append(output)
                self.outputs[role].append(torch.empty_like(output))
                self.inputs[role].append(inputs)
                self.weights[role].extend(weights)
            hidden = final
        norm_weight, weight = self.model.model.norm.weight, self.model.lm_head.weight
        logits = projection(rms(hidden, norm_weight, self.epsilon), weight)
        self.reference["lm_head"].append(logits)
        self.outputs["lm_head"].append(torch.empty_like(logits))
        self.inputs["lm_head"].append((hidden, norm_weight, weight))
        self.weights["lm_head"].append(weight)
        self.token = torch.empty((1,), device="cuda", dtype=torch.int32)
        self.ref_token = logits.argmax(dim=-1).to(torch.int32)

    def call(self, role, index, geometry, pdl, *, chained=False, prefetch_residual=None, shards=None):
        geometry = resolve_geometry(geometry, shards is not None)
        output = self.outputs[role][index]
        inputs = self.inputs[role][index]
        if chained:
            if role == "o_proj_res" and index:
                inputs = (*inputs[:2], self.outputs["down_proj_res"][index - 1])
            elif role == "rms_glu":
                inputs = (self.outputs["o_proj_res"][index], *inputs[1:])
            elif role == "down_proj_res":
                inputs = (self.outputs["rms_glu"][index], inputs[1], self.outputs["o_proj_res"][index])
            elif role == "lm_head":
                inputs = (self.outputs["down_proj_res"][-1], *inputs[1:])
        n, k = output.shape[-1], inputs[0].shape[-1]
        args = (*inputs, output)
        options = {"pdl": pdl, "sm_count": self.sm_count, "epsilon": self.epsilon}
        shard_args = ()
        if shards is not None:
            if not chained:
                shards_in, shards_out = shards[index]
            else:
                glu_slot, down_slot = shards
                # The synthetic first O projection has the steady ABI and a ready residual.
                shards_in = down_slot if role in ("lm_head", "o_proj_res") else (
                    glu_slot if role in ("rms_glu", "down_proj_res") else None)
                shards_out = glu_slot if role == "o_proj_res" else down_slot if role == "down_proj_res" else None
            options.update(sharded_sum_input=shards_in is not None, sharded_sum_output=shards_out is not None)
            shard_args = tuple(buffer for buffer in (shards_in, shards_out) if buffer is not None)
        if role != "lm_head":
            counter = ()
            if geometry.persistent and geometry.work_queue:
                if role not in self.counters:
                    self.counters[role] = torch.zeros(2, device="cuda", dtype=torch.int32)
                counter = (self.counters[role],)
            return [launch("matmul_residual" if role != "rms_glu" else "rms_dense_matmul_glu",
                           (*args, *counter, *shard_args), n, k, geometry, prefetch_residual=prefetch_residual, **options)]
        partials = rms_lm_head_argmax_grid(
            n, geometry.tile_n, self.sm_count, geometry.ctas_per_sm, balance=geometry.balance_grid,
        )
        inline_merge = geometry.inline_merge and geometry.work_queue
        key = (partials, geometry.work_queue, inline_merge)
        if key not in self.scratch:
            counter = (torch.zeros(1, device="cuda", dtype=torch.int32),) if geometry.work_queue else ()
            arrival = (torch.zeros(1, device="cuda", dtype=torch.int32),) if inline_merge else ()
            self.scratch[key] = (*self._scratch(partials), *counter, *arrival)
        peak, ids, *counter = self.scratch[key]
        variant = "rms_lm_head_argmax"
        if inline_merge:
            return [launch(variant, (*args, peak, ids, *counter, self.token, *shard_args),
                           n, k, geometry, clear_shards=chained, **options)]
        return [
            launch(variant, (*args, peak, ids, *counter, *shard_args), n, k, geometry, **options),
            # The isolated graph reuses a read-only RMS fixture across replays.
            launch(variant, (peak, ids, self.token, *counter, *shard_args), n, k, geometry,
                   phase="merge", clear_shards=chained, **options),
        ]

    @staticmethod
    def _scratch(partials):
        return (torch.empty(partials, device="cuda", dtype=torch.float32),
                torch.empty(partials, device="cuda", dtype=torch.int32))

    def build(self, geometries, pdl, *, role=None, sharded=False, one_wave=False):
        if role is not None:
            roles = [(role, i) for i in range(len(self.outputs[role]))]
        else:
            roles = [(stage, i) for i in range(len(self.layers)) for stage in ROLES[:-1]] + [("lm_head", 0)]
        shards = None
        if sharded and role is None:
            shards = list(torch.zeros((2, 32), device="cuda").unbind())
        elif sharded and role in ("rms_glu", "lm_head"):
            shards = [(torch.full((32,), inputs[0].float().square().sum().item() / 32, device="cuda"), None)
                      for inputs in self.inputs[role]]
        elif sharded:
            shards = [tuple(torch.zeros((2, 32), device="cuda").unbind()) for _ in roles]
        operation = partial(self._invoke, roles, geometries, pdl, role is None, shards)
        compiled = operation()
        torch.cuda.synchronize()
        if not pdl:
            uncapped = {stage for (stage, phase, _early, _hash), kernel in compiled.items()
                        if phase == 0 and kernel.metadata.maxnreg is not None
                        and (kernel.n_spills or sum(spill_bytes(kernel)))}
            if uncapped:
                geometries = {stage: replace(geometry, maxnreg=None, sharded_maxnreg=None) if stage in uncapped else geometry
                              for stage, geometry in geometries.items()}
                operation = partial(self._invoke, roles, geometries, pdl, role is None, shards)
                compiled = operation()
                torch.cuda.synchronize()
        evidence = {}
        for (stage, phase, early, _), kernel in compiled.items():
            geometry = resolve_geometry(geometries[stage], sharded)
            try:
                data = assembly_gate(kernel, pdl=pdl, merge=phase == 1, activation_prefetch=early,
                                     norm=stage in ("rms_glu", "lm_head"),
                                     warp_norm=stage == "rms_glu" and geometry.warp_norm,
                                     sharded_sum_input=shards is not None and stage in ("rms_glu", "lm_head"))
                k_dim = self.inputs[stage][0][0].shape[-1]
                steps = (k_dim + geometry.block_k - 1) // geometry.block_k
                if pdl and stage == "o_proj_res" and geometry.prefetch_k >= steps:
                    expected_ldgs = ((geometry.tile_n // geometry.num_warps) * (geometry.block_k // 256)
                                     * min(geometry.prefetch_k, steps))
                    if data["sass_pre_acqbulk_weight_ldgs"] != expected_ldgs:
                        raise AssertionError(f"Expected {expected_ldgs} pre-ACQBULK weight loads, got "
                                             f"{data['sass_pre_acqbulk_weight_ldgs']}")
            except AssertionError as error:
                raise AssertionError(f"{stage} phase {phase}: {error}") from error
            if phase == 0:
                n = self.outputs[stage][0].shape[-1]
                tasks = (n + geometry.tile_n - 1) // geometry.tile_n
                persistent = geometry.persistent or stage == "lm_head"
                if persistent:
                    tasks = rms_lm_head_argmax_grid(
                        n, geometry.tile_n, self.sm_count, geometry.ctas_per_sm, balance=geometry.balance_grid,
                    )
                data.update(residency(tasks, self.sm_count, kernel.n_regs, geometry.num_warps))
                capacity = data["register_ctas_per_sm"]
                if persistent:
                    data["one_wave"] = tasks <= capacity * self.sm_count and kernel.metadata.maxnreg is not None
                    if one_wave and not data["one_wave"]:
                        raise AssertionError(f"{stage} launches {tasks} CTAs at {capacity} CTAs/SM "
                                             f"with {kernel.n_regs} registers/thread")
                if (stage in ("rms_glu", "lm_head") and geometry.norm_mode == "smem_1bar"
                        and not geometry.warp_norm and not geometry.work_queue):
                    expected = 1 if stage == "rms_glu" else 4
                    if data["barriers"] != expected:
                        raise AssertionError(f"{stage} has {data['barriers']} barriers, expected {expected}")
            else:
                data.update(residency(1, self.sm_count, kernel.n_regs, kernel.metadata.num_warps))
            evidence.setdefault(stage, []).append(dict(data, maxnreg=kernel.metadata.maxnreg, phase=phase))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                operation()
        torch.cuda.current_stream().wait_stream(stream)
        # An isolated residual measures the same shard accumulation as its chain
        # counterpart. Its output shards have no consumer, so reset outside timing.
        graph._accumulators = [out for _, out in shards] if sharded and role in ("o_proj_res", "down_proj_res") else []
        for buffer in graph._accumulators:
            buffer.zero_()
        graph.replay()
        torch.cuda.synchronize()
        errors = self.check(role)
        for output, buffer in zip(self.outputs.get(role, ()), graph._accumulators):
            torch.testing.assert_close(buffer.sum(), output.float().square().sum(), rtol=1e-5, atol=0)
        # CUDA graph nodes hold pointers, so retain all shard storage.
        graph._shards = shards
        graph._zeroed = [*self.counters.values(), *(buffer for item in self.scratch.values() for buffer in item[2:])]
        if role is None and shards is not None:
            graph._zeroed.extend(shards)
        check_reset(graph)
        return graph, evidence, errors

    def check_short_startup(self, geometry, *, sharded):
        shards = torch.zeros(32, device="cuda", dtype=torch.float32) if sharded else None
        kernel, = self.call("o_proj_res", 0, geometry, True, prefetch_residual=False,
                            shards=[(None, shards)] if sharded else None)
        data = assembly_gate(kernel, pdl=True, activation_prefetch=False)
        if sharded and data["registers"] > 128:
            raise AssertionError(f"Startup O-projection uses {data['registers']} registers")
        expected_loads = geometry.tile_n // geometry.num_warps * (geometry.block_k // 256) * geometry.prefetch_k
        if data["sass_pre_acqbulk_weight_ldgs"] != expected_loads:
            raise AssertionError(f"Startup O-projection: expected {expected_loads} pre-ACQBULK weight loads, "
                                 f"got {data['sass_pre_acqbulk_weight_ldgs']}")
        output = self.outputs["o_proj_res"][0]
        compare(output, self.reference["o_proj_res"][0], "startup O-projection")
        if sharded:
            torch.testing.assert_close(shards.sum(), output.float().square().sum(), rtol=1e-5, atol=0)
        return data

    def _invoke(self, roles, geometries, pdl, chained, shards):
        compiled = {}
        for role, index in roles:
            # The synthetic chain skips attention. Its later O-projection residual
            # is produced immediately before use and must wait for that launch.
            prefetch_residual = geometries[role].prefetch_residual and (
                role == "down_proj_res" or (role == "o_proj_res" and (not chained or index == 0))
            )
            geometry = geometries[role]
            if (chained and role == "down_proj_res" and index == len(self.layers) - 1
                    and geometry.final_release_mode is not None):
                geometry = replace(geometry, release_mode=geometry.final_release_mode)
            kernels = self.call(role, index, geometry, pdl, chained=chained,
                                prefetch_residual=prefetch_residual, shards=shards)
            for phase, kernel in enumerate(kernels):
                compiled.setdefault((role, phase, prefetch_residual, kernel.hash), kernel)
        return compiled

    def check(self, role):
        errors = {}
        for stage in ROLES if role is None else (role,):
            errors[stage] = [compare(output, expected, f"{stage}[{index}]")
                             for index, (output, expected) in enumerate(
                                 zip(self.outputs[stage], self.reference[stage], strict=True)
                             )]
        if role in (None, "lm_head") and not torch.equal(self.token, self.ref_token):
            raise AssertionError(f"Greedy token {self.token.item()} != {self.ref_token.item()}")
        return errors

    def bytes(self, role=None):
        return sum(weight.numel() * weight.element_size()
                   for stage in ROLES if role is None or stage == role for weight in self.weights[stage])


def tie_gate(sm_count):
    geometry = Geometry(4, 256)
    x = torch.ones((1, 256), device="cuda", dtype=torch.bfloat16)
    norm = torch.ones_like(x)
    weight = torch.zeros((21, 256), device="cuda", dtype=torch.bfloat16)
    weight[[3, 14, 20]] = 1
    logits = torch.empty((1, 21), device="cuda", dtype=torch.float32)
    peak, ids = Backend._scratch(6)
    token = torch.empty((1,), device="cuda", dtype=torch.int32)
    kwargs = dict(pdl=True, sm_count=sm_count)
    body = launch("rms_lm_head_argmax", (x, norm, weight, logits, peak, ids), 21, 256, geometry, **kwargs)
    merge = launch("rms_lm_head_argmax", (peak, ids, token), 21, 256, geometry, phase="merge", **kwargs)
    assembly_gate(body, pdl=True, norm=True)
    assembly_gate(merge, pdl=True, merge=True)
    if token.item() != 3 or logits.argmax().item() != token.item():
        raise AssertionError("Greedy tie must return the lowest index")


def check_reset(graph):
    if any(torch.count_nonzero(buffer).item() for buffer in graph._zeroed):
        raise AssertionError("CUDA Graph replay left stale queue counters or norm shards")


def measure(graph, reps):
    for accumulator in getattr(graph, "_accumulators", ()):
        accumulator.zero_()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(reps):
        graph.replay()
    stop.record()
    stop.synchronize()
    elapsed = start.elapsed_time(stop) / reps
    check_reset(graph)
    return elapsed


CACHE_128B = ("no_alloc_ef_128b", "no_alloc_128b")
DOWN_RELEASE_MODES = ("mid_k", "k6", "post_fma")
GLU_PERSISTENT_RELEASE_MODES = ("post_fma", "final_tile")


def sweep_reference(role):
    geometry = DEFAULT_GEOMETRIES[KEYS[role]]
    if role == "rms_glu":
        return Geometry(8, 256, 8, 80, prefetch_k=2, unroll=2, ctas_per_sm=3,
                        cache_mode="no_alloc_ef_128b", norm_mode="smem_1bar", release_mode="k6",
                        sharded_ctas_per_sm=4, sharded_maxnreg=64)
    if role == "lm_head":
        return replace(geometry, inline_merge=False, prefetch_k=3, ctas_per_sm=6, sharded_ctas_per_sm=6,
                       maxnreg=80, sharded_maxnreg=80, release_mode="post_fma")
    if role == "down_proj_res":
        return replace(geometry, release_mode="mid_k")
    return geometry


def glu_candidates(default):
    for mode, cache in (("post_fma", "no_alloc_128b"), ("post_fma", "no_alloc_ef_128b")):
        yield replace(default, release_mode=mode, cache_mode=cache)

    persistent = replace(default, persistent=True, balance_grid=True, prefetch_k=3)
    for tile, warps, ctas, sharded_ctas in ((8, 8, 3, 4), (4, 4, 6, 8)):
        geometry = replace(persistent, tile_n=tile, num_warps=warps, ctas_per_sm=ctas,
                           sharded_ctas_per_sm=sharded_ctas)
        for mode, cache in product(GLU_PERSISTENT_RELEASE_MODES, CACHE_128B):
            yield replace(geometry, release_mode=mode, cache_mode=cache)
        if warps == 8:
            for mode, cache in product(GLU_PERSISTENT_RELEASE_MODES, CACHE_128B):
                yield replace(geometry, prefetch_k=2, balance_grid=False, release_mode=mode, cache_mode=cache)
        else:
            for queue, mode in product((False, True), ("post_fma", "k6", "final_tile")):
                yield replace(geometry, prefetch_k=2, work_queue=queue, release_mode=mode,
                              cache_mode="no_alloc_128b")

    four_warp = replace(persistent, tile_n=4, num_warps=4, ctas_per_sm=6, cache_mode="no_alloc_128b")
    for (ctas, regs, queue), balance, mode in product(
        ((7, 72, False), (6, 80, False), (6, 80, True)),
        (True, False), GLU_PERSISTENT_RELEASE_MODES,
    ):
        yield replace(four_warp, sharded_ctas_per_sm=ctas, sharded_maxnreg=regs, work_queue=queue,
                      balance_grid=balance, release_mode=mode)
    yield replace(four_warp, tile_n=8, ctas_per_sm=3, maxnreg=144, sharded_ctas_per_sm=4,
                  sharded_maxnreg=128, prefetch_k=2, release_mode="post_fma")

    grouped = replace(default, cache_mode="no_alloc_128b")
    for (tile, warps), (depth, sharded_regs, regs, mode) in product(
        ((8, 4), (16, 8)),
        ((2, 64, 80, "post_fma"), (3, 80, 96, "k6"), (3, 80, 96, "post_fma")),
    ):
        yield replace(grouped, tile_n=tile, num_warps=warps, prefetch_k=depth, maxnreg=regs,
                      sharded_maxnreg=sharded_regs, release_mode=mode)
    for depth, regs in ((2, 80), (3, 96)):
        yield replace(grouped, tile_n=4, block_k=512, num_warps=4, prefetch_k=depth,
                      maxnreg=regs, sharded_maxnreg=regs, release_mode="post_fma")


def candidates(role):
    default = sweep_reference(role)
    yield default
    if role == "rms_glu":
        yield from glu_candidates(default)
    elif role == "down_proj_res":
        for mode in DOWN_RELEASE_MODES:
            yield replace(default, release_mode=mode)
    elif role == "lm_head":
        for inline, (depth, ctas, regs, mode) in product(
            (False, True),
            ((3, 6, 80, "post_fma"), (3, 6, 80, "final_tile"), (3, 7, 72, "post_fma"),
             (4, 6, 80, "post_fma"), (4, 5, 96, "post_fma")),
        ):
            yield replace(default, inline_merge=inline, prefetch_k=depth, release_mode=mode,
                          ctas_per_sm=ctas, sharded_ctas_per_sm=ctas,
                          maxnreg=regs, sharded_maxnreg=regs)


def ranked_candidates(records, role):
    return sorted((record for record in records if record["role"] == role and "ms" in record),
                  key=lambda record: record["ms"])


def timed_samples(graph, reps, *, warmups, runs):
    warm_graph(graph, warmups)
    return [measure(graph, reps) for _ in range(runs)]


def warm_graph(graph, warmups):
    for _ in range(warmups):
        graph.replay()
    check_reset(graph)


def tuning_record(record, graph, reps, weight_bytes, *, warmups, runs):
    samples = timed_samples(graph, reps, warmups=warmups, runs=runs)
    median = statistics.median(samples)
    return dict(record, runs_ms=samples, ms=median, effective_gb_s=weight_bytes / median / 1e6)


def sweep(backend, reps, previous=(), *, sharded=False, warmups=5, runs=5):
    records = list(previous)
    seen = {(r["role"], Geometry(**r["geometry"])) for r in records}

    def run(role, geometries):
        for geometry in geometries:
            if (role, geometry) in seen:
                continue
            seen.add((role, geometry))
            record = dict(role=role, geometry=asdict(geometry), pdl=True)
            try:
                graph, evidence, _ = backend.build({role: geometry}, True, role=role, sharded=sharded, one_wave=True)
                record["assembly"] = evidence[role]
                if role == "o_proj_res":
                    record["startup_assembly"] = backend.check_short_startup(geometry, sharded=sharded)
                if sharded:
                    _, fallback, _ = backend.build({role: geometry}, True, role=role, one_wave=True)
                    record["unsharded_assembly"] = fallback[role]
                record = tuning_record(record, graph, reps, backend.bytes(role), warmups=warmups, runs=runs)
            except Exception as error:
                record["error"] = str(error)
            print(json.dumps(record), file=sys.stderr, flush=True)
            records.append(record)

    for role in ROLES:
        run(role, candidates(role))
    return records


def tune_chain(backend, isolated, reps, *, sharded=False, warmups=5, runs=5):
    ranked = {role: ranked_candidates(isolated, role) for role in ROLES}
    for role, candidates_for_role in ranked.items():
        if role != "o_proj_res" and not candidates_for_role:
            raise RuntimeError(f"No eligible geometry for {role}")
    records = {}

    def run(geometries, group):
        key = tuple(geometries[role] for role in ROLES)
        if key in records:
            if group not in records[key]["groups"]:
                records[key]["groups"].append(group)
            return records[key]
        record = {"chain": {role: asdict(g) for role, g in geometries.items()}, "groups": [group]}
        try:
            graph, evidence, _ = backend.build(geometries, True, sharded=sharded, one_wave=True)
            record["assembly"] = evidence
            if sharded:
                _, fallback, _ = backend.build(geometries, True, one_wave=True)
                record["unsharded_assembly"] = fallback
            record = tuning_record(record, graph, reps, backend.bytes(), warmups=warmups, runs=runs)
        except Exception as error:
            record["error"] = str(error)
        print(json.dumps(record), file=sys.stderr, flush=True)
        records[key] = record
        return record

    defaults = {role: sweep_reference(role) for role in ROLES}
    run(defaults, "g010_anchor")
    eligible = {role: [Geometry(**record["geometry"]) for record in ranked[role]] for role in ROLES}
    glu_families = {}
    for geometry in eligible["rms_glu"]:
        family = (geometry.tile_n, geometry.block_k, geometry.num_warps, geometry.persistent,
                  geometry.sharded_maxnreg)
        glu_families.setdefault(family, geometry)

    for glu, down in product(list(glu_families.values())[:5], eligible["down_proj_res"]):
        run({**defaults, "rms_glu": glu, "down_proj_res": down}, "glu_down")
    passing = [record for record in records.values() if "ms" in record]
    if not passing:
        raise RuntimeError("No GLU and down-projection pair passed the chained gates")
    winner = min(passing, key=lambda record: record["ms"])
    base = {role: Geometry(**geometry) for role, geometry in winner["chain"].items()}
    for head in eligible["lm_head"]:
        run({**base, "lm_head": head}, "head_on_fastest_chain")
    return list(records.values())


def ablations(backend, geometries, reps, *, warmups=5, runs=5):
    shared = {role: replace(g, norm_mode="smem_1bar", warp_norm=False)
              for role, g in geometries.items()}
    head = shared["lm_head"]
    static = {**shared, "lm_head": replace(head, work_queue=False)}
    queued = {**shared, "lm_head": replace(head, work_queue=True)}
    controls = {
        "smem_1bar": (shared, False),
        "evict_first": ({**shared, "lm_head": replace(head, cache_mode="evict_first")}, False),
        "l2_256b": ({**shared, "lm_head": replace(head, cache_mode="l2_256b")}, False),
        "sharded_sum_sq_smem_1bar": (shared, True),
        "sharded_sum_sq_warp_norm": (
            {role: replace(g, warp_norm=role in ("rms_glu", "lm_head")) for role, g in shared.items()}, True),
        "static_tail": (static, False),
        "work_queue": (queued, False),
    }
    records, graphs = {}, {}
    for name, (config, sharded) in controls.items():
        try:
            graph, evidence, _ = backend.build(config, True, sharded=sharded, one_wave=True)
            records[name] = {"assembly": evidence, "runs_ms": []}
            graphs[name] = graph
        except Exception as error:
            records[name] = {"error": str(error)}
            print(json.dumps({name: records[name]}), file=sys.stderr, flush=True)
    for graph in graphs.values():
        warm_graph(graph, warmups)
    for _ in range(runs):
        for name, graph in graphs.items():
            records[name]["runs_ms"].append(measure(graph, reps))
    for name in graphs:
        records[name]["median_ms"] = statistics.median(records[name]["runs_ms"])
        graphs[name].replay()
        torch.cuda.synchronize()
        backend.check(None)
        if controls[name][1] and any(torch.count_nonzero(shards).item() for shards in graphs[name]._shards):
            raise AssertionError(f"{name} left stale norm shards after replay")
    return records


def verify_artifact(artifact, expected_launches, *, inline_merge=False):
    result = subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                            check=True, text=True, capture_output=True)
    manifest = json.loads((artifact / "artifact.json").read_text())
    pdl = [spec for spec in manifest["codegen"]["kernels"]
           if spec.get("launch_pdl") is True and "sm90_pdl_gemv" in spec.get("entry_symbol", "")]
    if len(pdl) != expected_launches or manifest["status"] != "executable" or manifest["target"] != "nvidia-sm90":
        raise RuntimeError(f"{artifact} has {len(pdl)} of {expected_launches} expected SM90 PDL launches")
    expected = {f"flagmega_main_program_{i}_sm90_pdl_gemv_0" for i in (3, 4, 5, 6)}
    if not inline_merge:
        expected.add("flagmega_main_program_6_sm90_pdl_gemv_0_merge")
    observed = {spec["entry_symbol"] for spec in pdl}
    optional = {"flagmega_main_program_3_sm90_pdl_gemv_0_startup",
                "flagmega_main_program_5_sm90_pdl_gemv_0_final"}
    if not expected <= observed <= expected | optional:
        raise RuntimeError(f"{artifact} does not have the expected SM90 PDL backend entry symbols")
    return json.loads(result.stdout)


def benchmark_environment(args, reps):
    import triton

    device = torch.cuda.get_device_properties(0)
    gpu_uuid = str(device.uuid)
    if not gpu_uuid.startswith("GPU-"):
        gpu_uuid = "GPU-" + gpu_uuid
    fields = ("name", "uuid", "driver_version", "clocks.current.sm", "clocks.current.memory",
              "clocks.applications.graphics", "clocks.applications.memory", "power.limit")
    telemetry = subprocess.run(
        ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=" + ",".join(fields), "--format=csv,noheader"],
        check=True, text=True, capture_output=True,
    ).stdout.strip().split(", ")
    gpu, uuid, driver, sm_clock, memory_clock, app_sm, app_memory, power = telemetry
    triton_root = Path(triton.__file__).parent
    native = triton_root / "_C/libtriton.so"
    revision = subprocess.run(
        ["git", "-C", str(triton_root), "rev-parse", "HEAD"], text=True, capture_output=True,
    )
    flagmega = subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True)
    return dict(
        gpu=gpu, gpu_uuid=uuid, target="nvidia-sm90", sm_count=device.multi_processor_count,
        driver=driver, torch=torch.__version__, torch_cuda=torch.version.cuda,
        flagtree=revision.stdout.strip() if revision.returncode == 0 else triton.__version__,
        flagtree_native_library=str(native), flagtree_native_library_resolved=str(native.resolve()),
        flagmega_base=flagmega.stdout.strip(), checkpoint=str(args.checkpoint.resolve()), precision="BF16",
        prompt_source_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        sampling="greedy", sm_clock=sm_clock, memory_clock=memory_clock, application_sm_clock=app_sm,
        application_memory_clock=app_memory, power_limit=power, context=CONTEXT,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), replays_per_run=reps,
        runs_per_mode=args.runs, warmups=args.warmups,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--artifact", type=Path, default=Path(os.getenv("FLAGMEGA_JOB_DIR", ".")) / "artifact")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--reps", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--ablate", action="store_true")
    mode.add_argument("--tune-from", type=Path, help="extend a previous sweep JSON and retune the chain")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--sharded", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or (args.reps is not None and args.reps < 1) or args.warmups < 0:
        parser.error("runs and reps must be positive and warmups must be nonnegative")
    if args.runs_json and (args.sweep or args.tune_from or args.ablate or args.verify_only):
        parser.error("--runs-json requires a chain benchmark")
    if torch.cuda.get_device_capability(0) != (9, 0):
        parser.error("requires SM90 at cuda:0")
    backend = Backend(args.checkpoint)
    backends = {role: DEFAULT_GEOMETRIES[KEYS[role]] for role in ROLES}
    tie_gate(backend.sm_count)
    if args.ablate:
        data = ablations(backend, backends, args.reps or 50, warmups=args.warmups, runs=args.runs)
        print(json.dumps(data, indent=2 if args.json else None))
        return
    if args.sweep or args.tune_from:
        previous = json.loads(args.tune_from.read_text())["sweep"] if args.tune_from else ()
        timing = dict(sharded=args.sharded, warmups=args.warmups, runs=args.runs)
        records = sweep(backend, args.reps or 25, previous, **timing)
        result = {"sharded": args.sharded, "sweep": records,
                  "environment": benchmark_environment(args, args.reps or 25),
                  "chained_sweep": tune_chain(backend, records, args.reps or 25, **timing)}
        print(json.dumps(result, indent=2 if args.json else None))
        return
    fallback = backend.build(backends, True, one_wave=True)[1:] if args.sharded else None
    variants = {pdl: backend.build(backends, pdl, sharded=args.sharded, one_wave=pdl) for pdl in (True, False)}
    inline_merge = backends["lm_head"].inline_merge and backends["lm_head"].work_queue
    head_launches = 1 if inline_merge else 2
    result = {
        "geometry": {role: asdict(g) for role, g in backends.items()},
        "context": CONTEXT, "sharded": args.sharded, "launches": len(backend.layers) * 3 + head_launches,
        "numerics": {str(pdl): values[2] for pdl, values in variants.items()},
        "assembly": {str(pdl): values[1] for pdl, values in variants.items()},
        "greedy_token": backend.ref_token.item(), "tie_break": "pass",
        "weight_bytes": backend.bytes(),
    }
    if not args.sharded:
        result["startup_assembly"] = backend.check_short_startup(backends["o_proj_res"], sharded=False)
    if fallback is not None:
        result["unsharded_verification"] = dict(assembly=fallback[0], numerics=fallback[1])
    if not args.verify_only:
        result["artifact_verification"] = verify_artifact(
            args.artifact, result["launches"], inline_merge=inline_merge,
        )
        reps = args.reps or 50
        times = {pdl: [] for pdl in variants}
        before = benchmark_environment(args, reps)
        for graph, _, _ in variants.values():
            warm_graph(graph, args.warmups)
        for _ in range(args.runs):
            for pdl, (graph, _, _) in variants.items():
                times[pdl].append(measure(graph, reps))
                print(json.dumps({"pdl": pdl, "run": len(times[pdl]), "ms": times[pdl][-1]}),
                      file=sys.stderr, flush=True)
        after = benchmark_environment(args, reps)
        environment = dict(before, sm_clock_before=before["sm_clock"], memory_clock_before=before["memory_clock"],
                           sm_clock_after=after["sm_clock"], memory_clock_after=after["memory_clock"])
        norm = "sharded-norm" if args.sharded else "unsharded-norm"
        runs = dict(command=[sys.executable, *sys.argv], runs=times[True], no_pdl_runs=times[False],
                    unit="ms", boundary=f"{result['launches']}-launch BF16 {norm} backend CUDA Graph, "
                    f"context {CONTEXT}, {reps} replays/run", sharded=args.sharded, environment=environment)
        result.update(runs)
        med = statistics.median(times[True])
        result.update(median_ms=med, effective_gb_s=backend.bytes() / med / 1e6,
                      hbm_percent=backend.bytes() / med / 1e6 / HBM_GB_S * 100)
        per_stage = {}
        per_stage_assembly = {}
        for role in ROLES:
            per_stage[role] = {}
            per_stage_assembly[role] = {}
            for pdl in variants:
                graph, assembly, _ = backend.build(backends, pdl, role=role, sharded=args.sharded, one_wave=pdl)
                warm_graph(graph, args.warmups)
                per_stage[role][str(pdl)] = [measure(graph, reps) for _ in range(args.runs)]
                per_stage_assembly[role][str(pdl)] = assembly[role]
        result["per_stage_ms"] = per_stage
        result["per_stage_median_ms"] = {
            role: {mode: statistics.median(samples) for mode, samples in timings.items()}
            for role, timings in per_stage.items()
        }
        result["per_stage_assembly"] = per_stage_assembly
        result["per_stage_weight_bytes"] = {role: backend.bytes(role) for role in ROLES}
        result["per_stage_effective_gb_s"] = {
            role: {mode: backend.bytes(role) / sample / 1e6 for mode, sample in timings.items()}
            for role, timings in result["per_stage_median_ms"].items()
        }
        if args.runs_json:
            args.runs_json.write_text(json.dumps(runs, indent=2) + "\n")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
