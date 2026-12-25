# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a bufferized TIR call graph as a C++ FTT package.

The execution ABI supplies verified buffer bindings, index expressions and the
call schedule. The C++ source generator types these bindings and resolves each
selected kernel using its own template registry.
"""

from __future__ import annotations

import ast
import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.abi.native.cpu_policy import (
    CPU_EXECUTION_POLICY,
    CPU_WORKER_EXECUTION_POLICY,
)
from flagmega.abi.native.program_abi import (
    CPP_PACKAGE_DESCRIPTOR_SCHEMA,
    CPP_RENDERER_VERSION,
    runtime_dimension_formal,
)
from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.abi.package.runtime_binding import runtime_dimension_arguments
from flagmega.abi.package.safe_expr import SafeExpressionError, parse_arithmetic_expr
from flagmega.codegen.cpp.hexagon_chunks import chunk_table_words, plan_finished_chunks
from flagmega.codegen.cpp.hexagon_fusion import apply_hexagon_fusions, hexagon_launch_flags
from flagmega.codegen.cpp.platforms.amd import (
    AMD_BLOCK_THREADS,
    amd_compute_capability,
    configure_amd_entry,
)
from flagmega.codegen.cpp.templates import (
    CppKernelTemplateSpec,
    CppTemplateRegistry,
)
from flagmega.codegen.source_package import default_source_services, project_source_package
from flagmega.contracts.codegen import resolve_capability_snapshot
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan, verify_module
from flagmega.weight_quantization import (
    INT8_WEIGHT_QUANTIZATION,
    int8_weight_buffers,
    uses_int8_weights,
)

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper


# Threads per CTA for a generated C++ entry.
#
# The Triton backend derives its block size from `num_warps`, which the
# autotuner owns. A C++ kernel has no autotuner, so the block size is part of
# the generated source and must be stated here.
#
# 1024 = 16 physical warps x 64 lanes. The shared descriptor's `num_warps`
# describes the Triton launch; the C++ host shim uses CPP_BLOCK_THREADS.
# Measured on BI-V150 with the 28-layer Qwen3-1.7B batch-1 decode model
# (median of 5 reps x 32 tokens at a fixed 128-token context, eager):
#
#     256 threads   96.6 ms/token
#     512 threads   73.7
#    1024 threads   73.7
#    2048 threads   78.7
#    4096 threads   launch rejected (invalid configuration)
#
# So this saturates at 512 and regresses past 1024; the device's advertised
# 4096 max threads/block is not launchable for a kernel with this register
# footprint. Decode at batch 1 is memory-bound, which is why the curve is flat
# between 512 and 1024 rather than scaling.
#
# Re-confirmed 2026-10-13 with the SME staging path enabled: 2048 still fails
# the launch outright (backend error 1), so this is not a limit the SME work
# relaxed. Wider CTAs would help the staging engine -- at 16 CTAs it measures
# 628 GB/s with 12 warps of a 1024-thread block against 669 with 32 warps of a
# 4096-thread block -- but the register footprint, not the thread count, is
# what the driver rejects, and cutting registers means giving up the in-flight
# depth the vector path depends on. `FLAGMEGA_CPP_BLOCK_THREADS` overrides it
# for re-measurement if that footprint ever shrinks.
CPP_BLOCK_THREADS = 1024

# Independent K-walk depth for the vectorized (tiled) GEMV path: how many K
# groups one thread keeps in flight at once.
#
# Separate from `k_streams`, which is tuned for the scalar walk where a stream
# is one 2-byte load. In the tiled path a stream is three 16-byte loads, so the
# two want different values. This matters because the machine is latency-bound,
# not bandwidth-bound: the whole model runs at 183 GB/s against a ~670 GB/s
# scalar ceiling, so the figure of merit is independent loads in flight per
# thread. Measured end to end at context 1 (see the tutorial's
# .local/perf-iteration/cpp-backend-iteration.zh.md):
#
#     depth 2    20.06 ms/token
#     depth 4    20.04            (= the old coupled k_streams value)
#     depth 8    19.89            <- optimum
#     depth 16   20.38
#     depth 32   21.15
#
# The optimum differs from `k_streams`' 4, which is the point of separating
# them: 8 x 3 wide loads = 24 in flight per thread, against 12 before.
#
# `FLAGMEGA_CPP_TILED_DEPTH` overrides it for sweeps without touching the
# scalar path's own tuning.

# Use the SME G2S engine with a batched producer/consumer loop in the GEMV
# kernels. Target selection below additionally requires the flat SME engine.

# Two disjoint batches of staging slots. G2S count waits complete the oldest
# batch while retaining the newer one in flight; a full drain after each tile
# loses that issue depth. Four slots hold two groups per batch and cost 96 KB
# at the largest GLU site, within its 112 KB staging budget. Each lane also
# completes its shared reads before the producer may overwrite consumed slots.

# Padding elements appended to each staged tile, to shift its bank alignment.
# A standalone probe showed +53% on this access pattern from padding, but that
# probe disagreed with the kernel's own achieved bandwidth by 2x, so this is a
# switch to be measured in the real kernel rather than a believed win.

# Chunked payload walk in the fused QKV GEMV. Off because it loses, and the
# reason has now been checked twice. First measured at 20.30 against 20.04
# ms/token: the kernel writes three outputs from one K loop, so a chunk of 8
# triples its live register count. Re-measured after the packed bf16 dot
# halved the inner loop's register needs, in case that was the binding
# constraint -- still slower, 9.391 against 9.245. Register pressure from the
# three fused outputs is the cause, not the arithmetic form.
#
# This leaves QKV the least utilized GEMV site (405 GB/s, 49.5% of peak
# against GLU's 65.4%), so it is where the headroom is -- but it needs fewer
# live outputs per loop, not a wider payload walk.

# Hold the QKV activation element in a register across the payload items one
# thread owns, instead of reloading it per item.
#
# The premise holds: a thread's items are `block_threads` apart and that is a
# whole multiple of `k_lane`, so every item it owns reads a byte-identical
# activation element, and an off-device oracle confirms the hoisted walk
# multiplies the identical (weight, source) multiset for all 128 outputs while
# emitting 25% fewer loads. It is still a measured loss -- 10.31 against 9.56
# ms/token, reproduced in both orders on one card -- so it is off.
#
# The reason is why it matters, because it bounds the whole family: moving the
# activation out of the step loop puts the N items *inside* the unrolled body,
# and the compiler fully unrolls `items * kg` instead of `kg`. That doubled
# body measured +3584 `ml_fma_f32` and +3584 `ml_cvt_f32_bf16`, 27% more
# arithmetic, with spills unchanged at 2386 and address arithmetic unchanged at
# 3 `ml_mad_u32_u16`. The loads it removed were L2 hits on a 4 KB activation,
# while the instructions it added occupy the issue slots this kernel is
# actually limited by -- so it trades cheap loads for expensive issue.
#
# This is the same ordering that makes `CPP_QKV_TILED` lose, by a different
# mechanism: that one widens the weight load and pays in registers, this one
# narrows the load count and pays in issue slots. The site is at 405 GB/s
# (49.5% of peak) because its scalar walk converts each 2-byte weight
# separately -- `ftt::to_float(weight) * ftt::to_float(source)`, no packed
# dot -- and neither knob addresses that.

# Reduce an adjacent K pair per thread in the fused QKV GEMV, so the packed
# bf16 dot applies there too.
#
# The scalar walk advances one thread per K element, so a thread's consecutive
# elements are `k_lane` apart and never adjacent -- which is why this is the
# one GEMV family still emitting `to_float(w) * to_float(s)` per element after
# the packed dot landed everywhere else, and why it measures lowest at
# 405 GB/s (49.5% of peak). Pairing halves the work items, and here that is
# exactly `block_threads`, so residency stays at 100% rather than falling off
# the cliff a pair of 4 would reach.

# Load the packed weight runs as 4-byte transactions instead of 16-byte ones.
#
# On BI-V150 a 128-bit load is issue-capped near one per cycle per MP (~46% of
# the per-die peak) while 32-bit loads reach ~82%, so narrowing can raise
# throughput even though it issues four times as many instructions. Measured
# neutral on this package (10.380 vs 10.378 ms/token): the advantage shows up
# at high occupancy, and these grid-barrier megakernels are pinned to 16 CTAs,
# one per MP. Off by default; kept because the ordering inverts with occupancy.


def _cpp_block_threads(descriptor, capability, config: CppCodegenConfig) -> int:
    # Preserve the measured COREX default. NVIDIA follows the saved physical
    # launch plan instead of inheriting a 16-warp, 64-lane Iluvatar setting.
    threads = config.block_threads
    if threads is None:
        threads = (CPP_BLOCK_THREADS if descriptor["platform"] == "iluvatar"
                   else 1 if descriptor["platform"] == "hexagon"
                   else int(capability.warp_size) if descriptor["platform"] == "cpu"
                   else int(descriptor["num_warps"]) * int(capability.warp_size))
        # A prefill recurrence owns one state row per thread; every other AMD kernel assumes the full block.
        calls = descriptor.get("render_calls", ())
        exact = bool(calls) and all(
            call.get("family") == "gdn_recurrent" and call.get("variant") == "sequence" for call in calls
        )
        if descriptor["platform"] == "amd" and not exact:
            threads = max(threads, AMD_BLOCK_THREADS)
    if threads <= 0 or threads % capability.warp_size or threads > capability.max_threads_per_block:
        raise CodegenError(
            f"C++ block_threads={threads} must be a positive multiple of the target "
            f"warp size {capability.warp_size}, at most {capability.max_threads_per_block}.")
    return threads


def _cpu_diagnostic_pools(descriptor) -> dict[str, dict[str, int]]:
    names = tuple(str(value) for value in descriptor.get("signature_arguments", ()))
    result: dict[str, dict[str, int]] = {}
    for pool in descriptor.get("runtime_binding", {}).get("pools", ()):
        name = str(pool["name"])
        if name not in {"workspace", "block_local_data"}:
            continue
        result[name] = {
            "argument_index": names.index(name),
            "nbytes": int(pool["nbytes"]),
        }
    return result


def describe_cpp_package(
    module: IRModule, *, config: CppCodegenConfig | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Extend the shared TIR descriptor with the C++ package's own facts."""

    # The C++ device-function ABI passes one pointer per buffer and types every
    # formal from the ABI of the kernel call that binds it. The pooled calling
    # convention instead folds provable buffer formals into a pool base plus a
    # displacement read from a generated offset table, which leaves those
    # formals with no binding to be typed from and adds a table argument that
    # is not a buffer at all. Ask the shared descriptor for the unpooled
    # convention rather than teaching every template to undo it.
    active = CppCodegenConfig.from_env_or_defaults() if config is None else config
    abi = describe_execution_package(module, pool_function_arguments=False)
    if abi.target_platform == "spacemit" and abi.target_architecture == "k3":
        from flagmega.codegen.cpp.platforms.spacemit.k3.package import describe

        return describe(module, abi, active)
    registry = CppTemplateRegistry()

    def resolve_templates(specs, platform, architecture):
        templates = (CppKernelTemplateSpec(str(spec["kernel"]), str(spec["variant"]), platform, architecture)
                     for spec in specs)
        return tuple(registry.resolve(spec) if registry.available(spec) else None for spec in templates)

    descriptor = project_source_package(
        module, abi, services=default_source_services(), resolve_templates=resolve_templates,
        descriptor_schema=CPP_PACKAGE_DESCRIPTOR_SCHEMA, pool_function_arguments=False,
    )
    descriptor["cpp_codegen_config"] = asdict(active)
    worker_execution = (
        descriptor.get("platform") == "cpu"
        and module.metadata.get("execution_policy") == CPU_WORKER_EXECUTION_POLICY
    )
    if worker_execution and descriptor.get("programs"):
        raise CodegenError(
            "cpu-worker/v1 does not support native program packages.",
            stage=module.stage,
        )
    if 'counter_epoch_plan' in module.metadata and (
            not descriptor.get('programs') or descriptor.get('platform') != 'nvidia'):
        raise CodegenError('Counter epoch plans require a serial NVIDIA program package.', stage=module.stage)
    if descriptor.get("programs"):
        from .programs import describe_cpp_programs

        return describe_cpp_programs(
            module,
            descriptor,
            lambda m, d: _describe_cpp_entry(m, d, config=active, capability_snapshot=capability_snapshot),
        )
    binding = descriptor["runtime_binding"]
    if dimensions := runtime_dimension_arguments(binding):
        descriptor["native_runtime_dimensions"] = [
            runtime_dimension_formal(name, binding["dim_bounds"][symbol]) for symbol, name in dimensions.items()
        ]
    return _describe_cpp_entry(module, descriptor, config=active, capability_snapshot=capability_snapshot)


def _validate_cpu_worker_entry(descriptor, stage):
    if tuple(descriptor.get("grid", ())) != (1, 1, 1):
        raise CodegenError(
            "cpu-worker/v1 only supports single-block grid entries.",
            stage=stage,
        )
    events = list(descriptor.get("entry_events", ()))
    for definition in descriptor.get("device_functions", ()):
        events.extend(definition.get("schedule", {}).get("consumer_events", ()))
    unsupported_events = tuple(
        str(event.get("kind")) for event in events
        if event.get("kind") not in {"tir.kernel_call", "function_call", "barrier"}
    )
    if unsupported_events:
        raise CodegenError(
            "cpu-worker/v1 does not support entry event(s) "
            f"{list(dict.fromkeys(unsupported_events))}.",
            stage=stage,
        )
    if any(
        call.get("family") == "paged_attention_partial"
        and call.get("probability_rounding", "normalized") == "normalized"
        and int(call.get("context_shards", 1)) != 1
        for call in descriptor.get("render_calls", ())
    ):
        raise CodegenError(
            "cpu-worker/v1 normalized paged attention requires one context shard.",
            stage=stage,
        )


def _attention_capture_calls(descriptor, event_name):
    events = [
        event for event in descriptor.get("entry_events", ())
        if event.get("kind") == "function_call" and event.get("call") == event_name
    ]
    combines = [
        call for call in descriptor.get("render_calls", ())
        if call.get("family") == "paged_attention_combine" and call.get("variant") == "decode"
    ]
    after_attention = [
        call for call in descriptor.get("render_calls", ())
        if call.get("call") == "decode_layer_after_attention.vectorized.compute"
        and call.get("family") == "elementwise"
        and call.get("variant") == "add"
    ]
    post_norm = [
        call for call in descriptor.get("render_calls", ())
        if call.get("call") == "decode_layer_post_attention_norm.vectorized.compute"
        and call.get("family") == "norm_apply"
    ]
    gate_up = [
        call for call in descriptor.get("render_calls", ())
        if call.get("call") == "decode_layer_mlp_gate_up"
        and call.get("family") == "dense_matmul_glu"
    ]
    return events, combines, after_attention, post_norm, gate_up


def _attention_capture_capacity(combines, stage):
    outputs = combines[0].get("outputs", ())
    buffers = outputs[0].get("buffers", ()) if len(outputs) == 1 else ()
    abi = buffers[0].get("abi", {}) if len(buffers) == 1 else {}
    shape = abi.get("logical_shape", ())
    lanes = abi.get("scalar_lane_count")
    if (
        abi.get("storage_kind") != "canonical_global"
        or len(shape) != 3
        or not isinstance(lanes, int)
        or any(not isinstance(dimension, int) for dimension in shape)
    ):
        raise CodegenError(
            "Attention capture requires a fixed canonical-global output ABI.",
            stage=stage,
        )
    tokens, query_heads, vector_dim = shape
    if (
        query_heads != int(combines[0]["num_query_heads"])
        or vector_dim * lanes != int(combines[0]["head_dim"])
    ):
        raise CodegenError(
            "Attention capture output ABI and call shapes disagree.",
            stage=stage,
        )
    capacity = tokens * query_heads * vector_dim * lanes
    if capacity <= 0:
        raise CodegenError("Attention capture requires a positive output capacity.", stage=stage)
    return capacity


def _attention_capture_gate_capacity(gate_up, post_norm, capacity, stage):
    gate_outputs = gate_up[0].get("outputs", ())
    gate_buffers = gate_outputs[0].get("buffers", ()) if len(gate_outputs) == 1 else ()
    gate_abi = gate_buffers[0].get("abi", {}) if len(gate_buffers) == 1 else {}
    gate_shape = gate_abi.get("logical_shape", ())
    gate_lanes = gate_abi.get("scalar_lane_count")
    if (
        len(gate_shape) != 2 or not isinstance(gate_lanes, int)
        or any(not isinstance(dimension, int) for dimension in gate_shape)
    ):
        raise CodegenError("MLP capture requires a fixed output ABI.", stage=stage)
    gate_up_capacity = gate_shape[0] * gate_shape[1] * gate_lanes
    if gate_up_capacity <= 0 or post_norm[0].get("local_capacity") != capacity:
        raise CodegenError("MLP capture output capacities disagree.", stage=stage)
    return gate_up_capacity


def _attention_capture_diagnostic(descriptor, *, platform, worker_execution, stage):
    layer_env = os.environ.get("FLAGMEGA_CPP_CPU_ATTENTION_DIAGNOSTIC_LAYER")
    if layer_env is None:
        return None
    if platform != "cpu" or worker_execution:
        raise CodegenError(
            "Attention capture requires the CPU emulated-grid backend.",
            stage=stage,
        )
    try:
        layer = int(layer_env)
    except ValueError as error:
        raise CodegenError("Attention capture layer must be an integer.", stage=stage) from error
    event_name = f"layer_{layer}_decode_layer_call"
    events, combines, after_attention, post_norm, gate_up = _attention_capture_calls(descriptor, event_name)
    if (
        layer < 0 or len(events) != 1 or len(combines) != 1
        or len(after_attention) != 1 or len(post_norm) != 1 or len(gate_up) != 1
    ):
        raise CodegenError(
            f"Attention capture cannot uniquely bind layer {layer_env!r}.",
            stage=stage,
        )
    capacity = _attention_capture_capacity(combines, stage)
    gate_up_capacity = _attention_capture_gate_capacity(gate_up, post_norm, capacity, stage)
    return {
        "layer": layer,
        "event": event_name,
        "capacity": capacity,
        "after_attention_call": after_attention[0]["call"],
        "post_norm_call": post_norm[0]["call"],
        "gate_up_call": gate_up[0]["call"],
        "gate_up_capacity": gate_up_capacity,
    }


def _resolve_cpp_templates(registry, specs, worker_execution, stage):
    if worker_execution:
        resolved_templates = tuple(registry.resolve(spec) for spec in specs)
        missing = tuple(
            f"{spec.kernel}/{spec.variant}"
            for spec, template in zip(specs, resolved_templates, strict=True)
            if "/platforms/cpu_worker/" not in template
        )
    else:
        missing = tuple(
            f"{spec.kernel}/{spec.variant}"
            for spec in specs
            if not registry.available(spec)
        )
    if missing:
        implementation = "worker template" if worker_execution else "template"
        raise CodegenError(
            f"The C++ backend has no {implementation} for kernel(s) "
            f"{list(missing)}. Add them under {registry.root}, or compile this "
            "model with the Triton backend.",
            stage=stage,
        )
    if not worker_execution:
        resolved_templates = tuple(registry.resolve(spec) for spec in specs)
    return resolved_templates


def _cpp_launch_fields(descriptor, platform, worker_execution):
    return {
        "launch_admission": (
            "cuda-occupancy-cooperative/v1" if platform in ("nvidia", "amd")
            else "hexagon-sequential/v1" if platform == "hexagon"
            else "cpu-worker/v1" if worker_execution else "corex-sm-bound/v1"
        ),
        "launch_abi_version": 2 if platform in ("nvidia", "amd") else 1,
        **({"hexagon_launch_flags": hexagon_launch_flags(descriptor)} if platform == "hexagon" else {}),
        "launch_scratch": ({
            "kind": "grid-barrier-counters/v1",
            "count": _grid_barrier_counter_slots(descriptor),
            "nbytes": 4 * _grid_barrier_counter_slots(descriptor),
            "dtype": "int32",
            "reset": "per-launch-stream",
        } if platform in ("nvidia", "amd") and descriptor.get("barrier_abi", descriptor.get("distributed_entry"))
           else None),
    }


def _apply_sme_call_hints(descriptor, block_threads: int, warp_size: int, config: CppCodegenConfig) -> None:
    for call in descriptor.get("render_calls", ()):
        if call.get("cpp_shard_major_weight") and call.get("variant") == "packed_k_major_gemv_norm_stats":
            groups = call["local_k_capacity"] // call["weight_k_lane"]
            tiles = call["local_n_capacity"] * call["weight_k_lane"] // 512
            concurrency = block_threads // warp_size // tiles
            if groups % (6 * concurrency) == 0:
                call["sme_slots"] = 6
        if call.get("family") == "qkv_parallel_linear":
            outputs = call.get("outputs", ())
            source_walk = _affine_source_walk(call.get("source_offset", ""), "qkv_local_k_offsets")
            if source_walk is not None:
                call["cpp_sme_source_base"], call["cpp_sme_source_stride"] = source_walk
            call["cpp_fused_sme"] = (
                block_threads == 1024 and config.sme_pad == 0
                and call.get("k_lane") == 16
                and call.get("n_lane") == 4
                and [o["local_n_capacity"] for o in outputs] == [128, 64, 64]
                and [o["weight_group_start"] for o in outputs] == [0, 32, 48]
                and call.get("k_predicate_redundant")
                and call.get("local_k_capacity", 0) % 256 == 0
                and call.get("weight_n_group_stride") == 64
                and call.get("weight_k_group_stride") == 4096
                and source_walk is not None and source_walk[1] == 1
                and call.get("weight_owner_stride") == (call.get("local_k_capacity", 0) // 16) * 4096)


def _describe_cpp_entry(module, descriptor, *, config: CppCodegenConfig, capability_snapshot=None):
    descriptor = dict(descriptor)
    platform = str(descriptor.get("platform", ""))
    architecture = str(descriptor.get("target_architecture", ""))
    registry = CppTemplateRegistry()
    execution_policy = (
        module.metadata.get("execution_policy", CPU_EXECUTION_POLICY)
        if platform == "cpu" else CPU_EXECUTION_POLICY
    )
    if platform == "cpu" and execution_policy not in {
        CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY
    }:
        raise CodegenError(
            f"Unsupported CPU execution policy {execution_policy!r}.",
            stage=module.stage,
        )
    worker_execution = execution_policy == CPU_WORKER_EXECUTION_POLICY and platform == "cpu"
    worker_count = int(module.metadata.get("worker_count", 0))
    if worker_execution:
        _validate_cpu_worker_entry(descriptor, module.stage)
    specs = tuple(
        CppKernelTemplateSpec(
            str(value["kernel"]),
            str(value["variant"]),
            "cpu_worker" if worker_execution else (platform or None),
            architecture or None,
        )
        for value in descriptor.get("kernel_template_specs", ())
    )
    resolved_templates = _resolve_cpp_templates(registry, specs, worker_execution, module.stage)
    attention_diagnostic = _attention_capture_diagnostic(
        descriptor, platform=platform, worker_execution=worker_execution, stage=module.stage)
    _reject_unsupported_constructs(descriptor, module)
    weight_quantization = _mark_int8_weights(descriptor, module, worker_execution)
    if descriptor.get("distributed_entry") and tuple(descriptor["grid"][1:]) != (1, 1):
        raise CodegenError("C++ distributed mesh addressing requires a one-dimensional physical launch grid.")
    if platform == "hexagon":
        apply_hexagon_fusions(descriptor)
        _require_hexagon_kernels(descriptor, module)
    # Derive the per-call GEMV knobs first: the arena size below reads the
    # weight group stride this fills in.
    _gemv_k_streams(descriptor)
    if platform == "cpu" and worker_execution:
        _mark_contiguous_norm_sources(descriptor)
    # The flat SME ISA and FIFO count waits are an ivcore11 capability.
    from types import SimpleNamespace

    snapshot = capability_snapshot or module.metadata.get("target_capability")
    if not isinstance(snapshot, Mapping):
        snapshot = resolve_capability_snapshot(architecture)
    if snapshot is None:
        raise CodegenError(f"No registered C++ capability for {architecture!r}.")
    capability = SimpleNamespace(**snapshot)
    block_threads = (
        int(capability.warp_size) if worker_execution
        else _cpp_block_threads(descriptor, capability, config)
    )
    warp_size = int(capability.warp_size)
    if worker_execution and "cpp_codegen_config" in descriptor:
        # cpu-worker/v1 forces one warp per block; record the effective width so
        # the artifact's typed-plan check reads it instead of the SIMT formula.
        descriptor["cpp_codegen_config"]["block_threads"] = block_threads
    if platform == "nvidia" and warp_size != 32:
        raise CodegenError("NVIDIA FTT requires the target's physical 32-lane warp contract.")
    use_sme = (
        config.use_sme and not worker_execution
        and getattr(capability, "supports_flat_sme_count_wait", False)
    )
    if use_sme:
        from flagmega.codegen.cpp.readonly_layout import select_readonly_layouts

        descriptor.update(block_threads=block_threads, warp_size=warp_size,
                          sme_slots=config.sme_slots, sme_pad=config.sme_pad)
        descriptor["readonly_device_layout"] = select_readonly_layouts(module, descriptor)
        _apply_sme_call_hints(descriptor, block_threads, warp_size, config)
        # A schedule barrier immediately after the call drains every CTA's
        # partial readers before any following call can reuse shared storage.
        # Standalone calls and schedules without that proof retain the exit
        # rendezvous in the fused template.
        _mark_shared_exit_barriers(descriptor)
    descriptor.update({
        "schema": CPP_PACKAGE_DESCRIPTOR_SCHEMA,
        "kernel_templates": resolved_templates,
        "entry_template": (
            "entrypoints/cpu_worker_call_graph.cpp.jinja" if worker_execution
            else "entrypoints/call_graph.cpp.jinja"
        ),
        **({
            "execution_policy": execution_policy,
            "worker_count": worker_count,
            "weight_quantization": weight_quantization,
        } if platform == "cpu" else {}),
        "block_threads": block_threads,
        "tiled_depth": config.tiled_depth,
        # Warp geometry is a target property, not an FTT constant: the
        # reductions fold inside a warp before touching shared memory, so the
        # slot count follows the target's warp size. Taken from the registered
        # target's capability rather than hardcoded, so a target with a
        # different warp width renders correctly instead of silently
        # mis-sizing the buffers.
        "warp_size": warp_size,
        "warps": block_threads // warp_size,
        **_cpp_launch_fields(descriptor, platform, worker_execution),
        "launch_resource_limits": {
            "max_threads_per_block": capability.max_threads_per_block,
            "max_shared_memory_bytes": capability.max_shared_memory_bytes,
            "max_registers_per_sm": capability.max_registers_per_sm,
            "compute_capability": (amd_compute_capability(architecture) if platform == "amd"
                                   else list(getattr(capability, "compute_capability", (7, 1)))),
        },
        "sme": use_sme,
        "sme_slots": config.sme_slots,
        "sme_pad": config.sme_pad,
        "qkv_tiled": config.qkv_tiled,
        "qkv_hoist": config.qkv_hoist,
        "qkv_pair": config.qkv_pair,
        "run_load": "load_run_narrow" if config.narrow_loads else "load_run",
        "sme_arena_elems": _sme_arena_elems(
            descriptor, block_threads // warp_size, config=config),
        "grid_total_blocks": _grid_total_blocks(descriptor),
        "grid_barrier_counter_slots": _grid_barrier_counter_slots(descriptor),
        "grid_barrier_group_bases": _barrier_group_bases(descriptor),
        "argument_types": _argument_types(descriptor, module),
        "cpu_diagnostic_pools": (
            _cpu_diagnostic_pools(descriptor) if platform == "cpu" else {}
        ),
        "cpu_attention_diagnostic": attention_diagnostic,
    })
    if platform == "amd":
        configure_amd_entry(descriptor)
    if platform == "espressif":
        from flagmega.codegen.cpp.platforms.espressif.esp32p4.package import RUNNER_TEMPLATE, runner_layout

        descriptor["launch_resource_limits"].pop("compute_capability")
        descriptor.update(entry_template=RUNNER_TEMPLATE, launch_admission="single-hart/v1",
                          native_runner=runner_layout(module, descriptor))
    from flagmega.codegen.gdn_head_gates import validate_call as validate_head_gates
    for call in descriptor.get("render_calls", ()):
        validate_head_gates(call, descriptor)
    if use_sme and descriptor["sme_arena_elems"]:
        descriptor["shared_arena_reuse"] = True
        _select_attention_staging(descriptor, capability)
        shared_floats = max((
            int(call.get("cpp_attention_shared_bytes", 0)) // 4
            or (2 * int(call.get("token_tile", 0)) + 4 + block_threads)
            for call in descriptor["render_calls"] if call["family"] == "paged_attention_partial"), default=0)
        if any(call["family"] == "greedy_sample" for call in descriptor["render_calls"]):
            shared_floats = max(shared_floats, 3 * block_threads)
        descriptor["sme_arena_elems"] = max(descriptor["sme_arena_elems"], 2 * shared_floats)
        if descriptor["sme_arena_elems"] * 2 > capability.max_shared_memory_bytes:
            raise CodegenError("C++ shared arena exceeds the target per-block memory budget.")
    if not use_sme:
        descriptor["sme_arena_elems"] = 0
    return descriptor


def _select_attention_staging(descriptor, capability):
    """Prove the uniform single-query, contiguous GQA-pair staging domain.

    Four head groups share a CTA and its barriers. Pair members cooperate on
    one KV tile, so neither differing query lengths nor a split through a KV
    head's query group is legal. Other domains use the general scalar template.
    """
    if descriptor["block_threads"] != 1024 or descriptor["warp_size"] != 64:
        return

    def affine(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value, {}
        if isinstance(node, ast.Name):
            return 0, {node.id: 1}
        if isinstance(node, ast.BinOp):
            a, av = affine(node.left)
            b, bv = affine(node.right)
            if isinstance(node.op, ast.Add):
                merged = dict(av)
                for key, value in bv.items():
                    merged[key] = merged.get(key, 0) + value
                return a + b, merged
            if isinstance(node.op, ast.Mult) and not (av and bv):
                return a * b, {key: value * b for key, value in av.items()} | {
                    key: value * a for key, value in bv.items()}
        raise ValueError

    for call in descriptor["render_calls"]:
        if call["family"] != "paged_attention_partial":
            continue
        if (call["variant"] != "decode_t16" or call["token_tile"] != 16
                or call["head_dim"] != 128 or call["query_dim_stride"] != call["query_lanes"]
                or call["query_lanes"] % 4 or call["num_query_heads"] != 2 * call["num_kv_heads"]
                or tuple(call["semantic_attrs"]["layout"]) != ("seq", "head", "dim")):
            continue
        inputs = {group["formal"]: group["buffers"] for group in call["inputs"]}
        query = inputs["q"][0]["abi"]
        cache = inputs["state"][0]["abi"]
        state = call["outputs"][0]["buffers"][0]["abi"]
        shape = tuple(state["local_capacity_shape"])
        if (query["scalar_dtype"] != "bfloat16" or query["logical_shape"][0] != 1
                or cache["scalar_dtype"] != "bfloat16" or shape[0] != 1 or shape[2] != 1
                or shape[1] % 4 or call["local_capacity"] != shape[1]):
            continue
        scalar_shape = list(cache["logical_shape"])
        scalar_shape[-1] *= cache["scalar_lane_count"]
        strides, stride = [], 1
        for extent in reversed(scalar_shape):
            strides.append(stride)
            stride *= extent
        # Packed dimension strides count physical vectors; scalar lanes fill
        # the final vector. The other dimensions are scalar storage strides.
        strides[0] = cache["scalar_lane_count"]
        if tuple(reversed(strides)) != tuple(cache["scalar_storage_strides"]):
            continue
        try:
            origin, coefficients = affine(ast.parse(
                state["logical_coordinate_expressions"][1], mode="eval").body)
        except (ValueError, SyntaxError):
            continue
        if (origin % 2 or coefficients.pop("local_coord_1", 0) != 1
                or any(value % 2 for value in coefficients.values())):
            continue
        heads, tile, padding, groups = 4, 64, 32, 8
        shared_bytes = 4 * (heads * (2 * tile + 16 + 2 * groups * 128)) + (
            heads // 2 * 2 * tile * (128 + padding) * 2)
        if shared_bytes > capability.max_shared_memory_bytes:
            continue
        call["cpp_attention_staging"] = {
            "heads": heads, "token_tile": tile, "padding": padding,
            "groups": groups, "gqa": 2, "softmax_tile": 16,
            "value_buffers": 2,
        }
        call["cpp_attention_shared_bytes"] = shared_bytes


def _affine_source_walk(expression: str, variable: str) -> tuple[int, int] | None:
    """Prove an entire source expression is base + stride * local K."""
    def affine(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value, 0
        if isinstance(node, ast.Name) and node.id == variable:
            return 0, 1
        if not isinstance(node, ast.BinOp):
            raise ValueError
        a, b = affine(node.left), affine(node.right)
        if isinstance(node.op, ast.Add):
            return a[0] + b[0], a[1] + b[1]
        if isinstance(node.op, ast.Mult) and not (a[1] and b[1]):
            return a[0] * b[0], a[1] * b[0] + b[1] * a[0]
        raise ValueError
    try:
        base, stride = affine(ast.parse(expression.strip(), mode="eval").body)
        return (base, stride) if base >= 0 and base % 8 == 0 and stride > 0 else None
    except (SyntaxError, ValueError, AttributeError):
        return None


def _eval_offset_binop(op, left, right):
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.FloorDiv):
        return left // right
    if isinstance(op, ast.Mod):
        return left % right
    if isinstance(op, ast.BitAnd):
        return left and right
    if isinstance(op, ast.BitOr):
        return left or right
    raise ValueError(type(op))


def _eval_offset_compare(op, left, right):
    if isinstance(op, ast.Lt):
        return left < right
    if isinstance(op, ast.LtE):
        return left <= right
    if isinstance(op, ast.Gt):
        return left > right
    if isinstance(op, ast.GtE):
        return left >= right
    raise ValueError(type(op))


def _evaluate_offset_ast(node, env):
    if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate_offset_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        left = _evaluate_offset_ast(node.left, env)
        right = _evaluate_offset_ast(node.right, env)
        return _eval_offset_binop(node.op, left, right)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = _evaluate_offset_ast(node.left, env)
        right = _evaluate_offset_ast(node.comparators[0], env)
        return _eval_offset_compare(node.ops[0], left, right)
    raise ValueError(type(node))


class _StripOuterCompare(ast.NodeTransformer):
    def __init__(self, variable):
        self.variable = variable

    def visit_Compare(self, node):
        names = {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}
        if self.variable not in names:
            return ast.copy_location(ast.Constant(True), node)
        if names != {self.variable}:
            raise ValueError("mixed")
        return node


def _contiguous_source_base(offset, predicate, variable, size):
    """Prove a reduction reads one contiguous row; return its base expression.

    The source offset must equal `offset(0) + index` at every index of the
    row. Comparisons in the active predicate that mention the index must hold
    at every index; the ones that depend only on other loop coordinates stay
    in the template as a runtime guard. Mixed terms are not provable.
    """
    import re
    if not isinstance(size, int) or not isinstance(offset, str) or not offset or size < 4:
        return None
    try:
        offset_tree = ast.parse(offset.strip(), mode="eval").body
        if isinstance(predicate, str) and predicate.strip():
            ast.parse(predicate.strip(), mode="eval")
    except SyntaxError:
        return None
    try:
        guard_tree = _StripOuterCompare(variable).visit(
            ast.parse(predicate.strip(), mode="eval").body
            if isinstance(predicate, str) and predicate.strip() else "True")
        env = {name: 1 for name in sorted({child.id for tree in (offset_tree, guard_tree)
                                           for child in ast.walk(tree)
                                           if isinstance(child, ast.Name) and child.id != variable})}
        env[variable] = 0
        origin = _evaluate_offset_ast(offset_tree, env)
        for index in range(size):
            env[variable] = index
            if not _evaluate_offset_ast(guard_tree, env) or _evaluate_offset_ast(offset_tree, env) != origin + index:
                return None
    except (ValueError, ZeroDivisionError, KeyError, TypeError):
        return None
    return re.sub(r"(?<!\w)" + re.escape(variable) + r"(?!\w)", "0", offset)


def _mark_contiguous_norm_sources(descriptor):
    """Let the row statistic read through a pointer when its row is contiguous."""
    for call in descriptor.get("render_calls", ()):
        variable = "norm_reduction_offsets"
        if (call.get("family") == "norm_stats" and call.get("variant") == "local"
                and not call.get("use_mean") and "tl.bfloat16" in str(call.get("source", ""))):
            keys = ("source_offset", "source_active", "reduction_capacity")
        elif (call.get("family") == "dense_matmul"
              and call.get("variant") == "packed_k_major_gemv_norm_stats"
              and "tl.bfloat16" in str(call.get("result", ""))):
            keys = ("result_offset", "result_active", "local_n_capacity")
            variable = "dense_local_n_offsets"
        else:
            continue
        offset, predicate, size = (call.get(key) for key in keys)
        if keys[0] == "result_offset" and call.get("result_writer_active"):
            predicate = f"(({predicate}) and ({call['result_writer_active']}))"
        base = _contiguous_source_base(offset, predicate, variable, size)
        if base is not None:
            call["cpp_source_base"] = base


def _mark_shared_exit_barriers(descriptor):
    """Merge an exit rendezvous only when every enclosing call reaches one."""
    functions = {f["function"]: f for f in descriptor.get("device_functions", ())}
    schedules = [(None, descriptor["entry_events"]), *(
        (name, f["schedule"]["consumer_events"]) for name, f in functions.items())]

    def follows_barrier(events, index, enclosing, seen=()):
        if index + 1 < len(events):
            return events[index + 1].get("kind") == "barrier"
        if enclosing is None or enclosing in seen:
            return False
        callers = [(owner, events, i) for owner, events in schedules
                   for i, event in enumerate(events)
                   if event.get("kind") == "function_call" and event.get("callee") == enclosing]
        return bool(callers) and all(follows_barrier(events, i, owner, (*seen, enclosing))
                                     for owner, events, i in callers)

    for call in descriptor["render_calls"]:
        if not (call.get("cpp_fused_sme") or (
                call.get("family") == "dense_matmul"
                and call.get("variant") == "packed_k_major_gemv_norm_stats")):
            continue
        uses = [(owner, events, i) for owner, events in schedules
                for i, event in enumerate(events) if event.get("symbol") == call["symbol"]]
        if uses and all(follows_barrier(events, i, owner) for owner, events, i in uses):
            call["cpp_shared_exit_barrier_in_schedule"] = True


def _sme_arena_elems(
    descriptor: Mapping[str, object], warps: int, *, config: CppCodegenConfig | None = None,
) -> int:
    """Elements the shared SME staging arena needs, or 0 if unused.

    Sized for the largest single staging site rather than the sum: the sites
    are separated by schedule barriers, so their live staging data can share
    one allocation. The completed arena is checked against the registered
    target's per-block shared-memory budget.
    """

    config = CppCodegenConfig.from_env_or_defaults() if config is None else config
    if not config.use_sme:
        return 0
    largest = 0
    for call in descriptor.get("render_calls", ()):
        family = call.get("family")
        slots = int(call.get("sme_slots", config.sme_slots))
        if family == "qkv_parallel_linear":
            if call.get("cpp_fused_sme"):
                largest = max(largest, warps * 8 * 512)
            # Q, K and V stage concurrently across K even when the package
            # contains no dense/GLU site to supply an arena on their behalf.
            lane = int(call.get("k_lane") or 0)
            for output in call.get("outputs", ()):
                group = int(output.get("local_n_capacity") or 0) * lane
                if group and group % 512 == 0:
                    tiles = group // 512
                    if tiles < warps and warps % tiles == 0:
                        largest = max(
                            largest, warps * config.sme_slots * (512 + config.sme_pad))
            continue
        if family not in {"dense_matmul", "dense_matmul_glu"}:
            continue
        lane = int(call.get("weight_k_lane") or 0)
        capacity = int(call.get("local_n_capacity") or 0)
        if not lane or not capacity or not call.get("weight_group_stride"):
            continue
        group = capacity * lane
        if group % 512 or (family == "dense_matmul" and group // 512 > warps):
            # Large N may contain complete tiles plus a bounded tail.
            if family == "dense_matmul" and group >= 512:
                largest = max(largest, warps * config.sme_slots * (512 + config.sme_pad))
            continue
        tiles = group // 512
        if tiles > warps:
            continue
        # `config.sme_slots` ring slots per projection the kernel stages.
        projections = 2 if family == "dense_matmul_glu" else 1
        # Dense sites with fewer tiles than warps stage several groups at once
        # so every warp owns a tile and the arena covers all active groups.
        staged = (warps // tiles) * tiles if family == "dense_matmul" and tiles < warps else tiles
        largest = max(
            largest,
            staged * slots * projections * (512 + config.sme_pad))
    return largest


def _grid_barrier_counter_slots(descriptor: Mapping[str, object]) -> int:
    """Size the generated package's grid-barrier counter array.

    Slot 0 is the whole-grid barrier. Each axis group then needs one slot per
    *instance* of that group -- the CTAs sharing a group's axes rendezvous
    independently of the CTAs at other coordinates on the axes it excludes, so
    they cannot share a counter. The instance count is the product of the mesh
    extents the group does not span.
    """

    return 1 + sum(
        instances for _, instances in _barrier_group_bases(descriptor).values()
    )


def _barrier_group_bases(
    descriptor: Mapping[str, object]
) -> dict[str, tuple[int, int]]:
    """Per-group ``(counter base, instance count)`` in the counter array.

    Groups are laid out after slot 0 in descriptor order, each occupying as
    many consecutive slots as it has instances. Without a per-group base, two
    groups' instance indices would collide and one group's arrivals would
    release the other.
    """

    hierarchy = tuple(int(value) for value in descriptor.get("mesh_hierarchy", ()))
    bases: dict[str, tuple[int, int]] = {}
    cursor = 1
    for group in descriptor.get("grid_barrier_axis_groups", ()):
        axes = {int(value) for value in group.get("axes", ())}
        instances = 1
        for axis, extent in enumerate(hierarchy):
            if axis not in axes:
                instances *= extent
        bases[str(group["key"])] = (cursor, instances)
        cursor += instances
    return bases


def _gemv_k_streams(descriptor: Mapping[str, object]) -> None:
    """Annotate each GEMV call with how many independent K streams to use.

    These kernels are latency-bound, not bandwidth-bound. A K loop with one
    dependent load chain reaches ~94 GB/s on BI-V150 against a 819 GB/s peak,
    because the generated code waits on each load before forming the next
    address. Eight independent streams over the same bytes reach ~317 GB/s.

    Measured non-factors, each confirmed in the device assembly rather than
    assumed: coalescing the lane-to-address mapping (73.7 -> 70.1 ms/token,
    noise) and widening the loads to 16 bytes (73.7 -> 71.8, noise, despite
    `dwordx4` genuinely rising from 196 to 366). So the stream count is the
    only knob here worth setting.

    Four streams is the measured optimum for the vectorized GEMV form, where
    each iteration already issues two or three 16-byte loads, so the depth that
    eight scalar streams bought is reached with less register pressure. End to
    end on a 28-layer batch-1 decode model at context 1:

        2 streams   24.01 ms/token
        4 streams   20.04
        8 streams   20.62
       16 streams   23.80

    The scalar form's own saturation point was eight (~317 GB/s against ~94 for
    a single dependent chain), which is why the count changed with the shape of
    the loop rather than because the earlier number was wrong.

    The stream count must *divide* the K extent. A bounds check inside the
    unrolled stream body re-serializes the loads completely -- measured 98.6
    vs 316.9 GB/s for the same 8-stream loop with and without a `break`,
    because the branch collapses the generated load cluster from 6 to 1. So
    the count is chosen to divide evenly and the guard is omitted, rather than
    emitted and relied upon to be cheap.

    The same reasoning applies to the call's own `source_active` predicate. It
    is usually just `k < k_capacity`, which the loop bound already guarantees,
    so `k_predicate_redundant` records when it can be dropped. A predicate
    that is *not* provably implied stays, and the stream count drops to 1 --
    better to lose the pipelining than to emit a branch that silently costs
    3x, or to drop a guard that was actually doing something.
    """

    import re
    if descriptor.get("platform") == "espressif":
        return

    for call in descriptor.get("render_calls", ()):
        if call.get("family") not in {
            "dense_matmul",
            "dense_matmul_glu",
            "qkv_parallel_linear",
        }:
            continue
        capacity = int(call.get("local_k_capacity", 0) or 0)
        prefix = {
            "dense_matmul_glu": "dense_glu",
            "qkv_parallel_linear": "qkv",
        }.get(call["family"], "dense")
        # Accept the shapes the renderers actually emit for a pure bounds
        # check, normalizing whitespace and redundant parentheses. Anything
        # else is treated as a real predicate.
        predicate = re.sub(r"\s+", "", str(call.get("source_active", "")))
        expected = {
            f"(0<(1))&(({prefix}_local_k_offsets)<({capacity}))",
            f"({prefix}_local_k_offsets)<({capacity})",
            "True",
        }
        redundant = predicate in expected
        call["k_predicate_redundant"] = redundant
        value = 4 if redundant else 1
        while value > 1 and (capacity < value * 2 or capacity % value):
            value //= 2
        call["k_streams"] = value
        lane = _weight_k_lane(call, prefix)
        call["weight_k_lane"] = lane
        block = _weight_block(call, prefix, lane, capacity)
        if block:
            call["weight_block_n"], call["weight_block_k"] = block
            stride = _weight_group_stride(call, prefix, lane)
            if stride:
                call["weight_group_stride"] = stride


def _compile_weight_offset(
    call: Mapping[str, object], prefix: str
) -> Callable[[int, int], int] | None:
    source = call.get("weight_offset") or call.get("gate_weight_offset")
    if not isinstance(source, str) or not source:
        return None
    try:
        expression = parse_arithmetic_expr(
            source, allow_broadcast_subscript=True, allow_min_max=True
        )
    except SafeExpressionError:
        return None

    def offset(k: int, n: int) -> int:
        return expression.evaluate({f"{prefix}_global_k": k, f"{prefix}_global_n": n, "one": 1})

    return offset


def _weight_block(
    call: Mapping[str, object],
    prefix: str,
    lane: int,
    capacity: int,
) -> tuple[int, int] | None:
    """Return the packed layout's contiguous `(block_n, block_k)` tile, or None.

    `_weight_k_lane` finds the contiguous K run for one N. That run is not the
    whole contiguous region: in `k_major_n8_k16` the layout stores a whole
    `block_n x block_k` tile contiguously (8 N by 16 K = one 128-element,
    256-byte block), N-major inside it, and only then strides to the next K
    group. Knowing the tile -- not just the run -- is what lets a thread read
    `block_n * block_k` elements as a sequence of *independent* 16-byte loads.

    That distinction is the whole point. Loading one 32-byte run per iteration
    is wide but leaves a single dependent chain, which measured 30.1 ms/token
    against the narrow 8-stream loop's 21.8: this device is limited by loads in
    flight, and width alone trades that away. A whole tile is both wide *and*
    16 loads deep, so the two effects compose instead of competing.

    Derived from the call's own address formula by checking the tile identity

        offset(k0 + kl, n0 + ni) == offset(k0, n0) + ni * block_k + kl

    at several `(k0, n0)` tile origins rather than trusting the layout name, so
    a differently interleaved layout falls back to the scalar path instead of
    reading the wrong bytes.
    """

    if lane < 8 or lane % 8 or capacity <= 0 or capacity % lane:
        return None
    offset = _compile_weight_offset(call, prefix)
    if offset is None:
        return None

    try:
        # Widen the N extent while the tile stays contiguous. `lane` is the K
        # extent; N grows until the next N no longer continues the block.
        block_n = 1
        while block_n < 64 and offset(0, block_n) == offset(0, 0) + block_n * lane:
            block_n *= 2
        if block_n < 2:
            return None
        # Verify the full tile identity at origins the kernel actually walks,
        # including a shard-shifted one, rather than only at (0, 0).
        for k0 in (0, lane, capacity - lane):
            for n0 in (0, block_n, block_n * 3):
                base = offset(k0, n0)
                for ni in range(block_n):
                    for kl in range(lane):
                        if offset(k0 + kl, n0 + ni) != base + ni * lane + kl:
                            return None
        return block_n, lane
    except Exception:
        return None


def _weight_group_stride(
    call: Mapping[str, object],
    prefix: str,
    lane: int,
) -> int | None:
    """Elements between consecutive K groups of the packed weight, or None.

    An SME producer stages a whole K group per transaction batch, so it needs
    the distance from one group to the next. Derived from the call's own
    address formula (the offset at `k = lane` minus the offset at `k = 0`)
    rather than from the layout name, and only accepted when the step is
    uniform across several groups -- a layout that interleaves differently
    falls back to the non-staged path instead of staging wrong bytes.
    """

    offset = _compile_weight_offset(call, prefix)
    if offset is None:
        return None

    try:
        base = offset(0, 0)
        step = offset(lane, 0) - base
        if step <= 0:
            return None
        for group in range(1, 4):
            if offset(group * lane, 0) - base != group * step:
                return None
        return int(step)
    except Exception:
        return None


def _weight_k_lane(call: Mapping[str, object], prefix: str) -> int:
    """Length of the weight layout's contiguous K run, or 0 if unknown.

    This is the `k_lane` of the packed layout: the weight stores `k_lane`
    consecutive K values for one N, and the N groups follow each other, so the
    payload slot `s` maps to `(n = s / k_lane, k = s % k_lane)` and consecutive
    slots are consecutive addresses.

    Walking that order is what makes adjacent *threads* read adjacent
    addresses. Walking the logical `(n, k)` order instead -- one thread per N,
    stepping K -- puts adjacent threads one whole run apart, which is the
    32 KB-strided scatter the Triton backend's own notes identify as the
    difference between ~16-25 GB/s and full bandwidth (ITERATION.md Trial 79).

    Measured from the call's own address formula rather than assumed: the ABI's
    innermost stride for these buffers is 128, not 1, so the run length is a
    property of the formula and not of any single ABI axis.
    """

    offset = _compile_weight_offset(call, prefix)
    if offset is None:
        return 0

    try:
        base = offset(0, 0)
        run = 1
        while run < 64 and offset(run, 0) == base + run:
            run *= 2
        if run < 2:
            return 0
        # The payload order only holds if the next N group begins exactly where
        # this one ends. Verify rather than assume; a layout that interleaves
        # differently keeps the logical-order path.
        if offset(0, 1) != base + run:
            return 0
        return run
    except Exception:
        return 0


def _argument_types(
    descriptor: Mapping[str, object], module: IRModule
) -> dict[str, dict[str, object]]:
    """Resolve the C++ element type of every generated pointer parameter.

    A Triton kernel parameter arrives already typed: the JIT reads the dtype
    off the tensor for an external buffer, and a byte pool carries an explicit
    ``.to(tl.pointer_type(...))`` cast in the renderer's own pointer
    expressions. C++ has neither, so the element type has to come from
    somewhere -- and the only authority on it is the buffer plan.

    This reads it back out of the call and runtime ABIs: every buffer binding names the
    runtime argument it resolves against and the scalar dtype it views that
    argument with. Pooled storage keeps its byte-pointer parameter, because
    the renderer's cast already retypes it at each use. A non-pooled argument
    viewed through two different dtypes raises rather than picking one.

    An unresolved argument also raises. An earlier revision defaulted to
    ``unsigned char *``, which compiled cleanly and then read a bf16 buffer
    one byte at a time -- wrong results, no diagnostic. There is no safe
    default here, so there is none.
    """

    from flagmega.abi.package.call_abi import describe_local_buffer_abi
    from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
    from flagmega.codegen.cpp.expressions import cpp_scalar_type
    from flagmega.ir import verify_buffer_plan

    byte_pointer = "unsigned char"
    resolved: dict[str, dict[str, object]] = dict(descriptor.get("native_argument_types", {}))

    def record(argument: str, abi: Mapping[str, object]) -> None:
        storage = str(abi.get("storage"))
        spelling = (
            byte_pointer
            if bool(abi.get("pooled", False))
            or storage in {"rdata", "workspace"}
            else cpp_scalar_type(str(abi.get("scalar_dtype")))
        )
        # A compile-time/runtime scalar is passed by value; every other
        # argument is a pointer into a buffer.
        entry = {"type": spelling, "pointer": storage != "scalar"}
        previous = resolved.setdefault(argument, entry)
        if previous != entry:
            raise CodegenError(
                f"Runtime argument {argument!r} is viewed as both "
                f"{previous} and {entry}; the C++ backend cannot give it one "
                "parameter type.",
                stage=module.stage,
            )

    # `render_calls` is every call in the package, from the entry and from each
    # reusable device function, with each buffer binding naming the formal of
    # its own enclosing function. Reading it covers device-function parameters
    # as well as entry parameters.
    for call in descriptor.get("render_calls", ()):
        # `parameters` holds the kernel's non-buffer template parameters; only
        # inputs and outputs carry buffer bindings.
        for group in (*call.get("inputs", ()), *call.get("outputs", ())):
            for buffer in group.get("buffers", ()):
                abi = buffer.get("abi")
                argument = buffer.get("runtime_argument")
                if isinstance(abi, Mapping) and isinstance(argument, str) and argument:
                    record(argument, abi)
    # A reference or bank field can enter only through a reusable function,
    # or remain an unused external parameter. Its typed physical buffer still
    # belongs to the runtime signature even when no kernel consumes it here.
    # Resolve those roots through the same binding/BufferPlan authority used
    # by source scheduling, without inventing a byte-pointer fallback.
    plan = verify_buffer_plan(module)
    root_binding = descriptor.get("runtime_binding")
    bindings = [root_binding if isinstance(root_binding, Mapping) else
                describe_function_runtime_binding(module)]
    bindings.extend(describe_function_runtime_binding(module, function_name=str(function["function"]))
                    for function in descriptor.get("device_functions", ()))
    for binding in bindings:
        resolved.update({name: {"type": "int32_t", "pointer": False}
                         for name in runtime_dimension_arguments(binding).values()})
        for value in binding.get("values", ()):
            argument, buffer_id = value.get("runtime_argument"), value.get("buffer")
            if isinstance(argument, str) and argument and buffer_id in plan.buffer_map:
                record(argument, describe_local_buffer_abi(plan.buffer_map[buffer_id], plan))
        for pool in binding.get("pools", ()):
            # Runtime pools are explicit byte allocations. Their scalar views
            # are supplied at each use, independently of any external dtype.
            if pool.get("storage") not in plan.memory_space_map:
                raise CodegenError("C++ runtime pool has no physical memory-space contract.", stage=module.stage)
            record(str(pool["name"]), {"storage": pool["storage"], "pooled": True})
    required = [
        *(str(name) for name in descriptor.get("signature_arguments", ())),
        *(
            str(name)
            for function in descriptor.get("device_functions", ())
            for name in function.get("signature_arguments", ())
        ),
    ]
    types: dict[str, dict[str, object]] = {}
    for name in required:
        if name not in resolved:
            raise CodegenError(
                f"C++ codegen cannot type argument {name!r}: no kernel call "
                "or runtime signature binds it to a physical buffer ABI.",
                stage=module.stage,
            )
        types[name] = resolved[name]
    return types


def _split_top_level_args(text: str) -> list[str]:
    arguments: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index])
            start = index + 1
    arguments.append(text[start:])
    return [arg for arg in arguments if arg.strip()]


def _collect_chunks_from_expr(
    expr: object, chunks: Sequence[tuple[int, int]], *, allow_bare_rdata: bool = False,
) -> set[int]:
    from flagmega.codegen.cpp.expressions import translate

    if not isinstance(expr, str) or "rdata" not in expr:
        return set()
    used: set[int] = set()
    translate(expr, rdata_chunks=chunks, used_chunks=used, allow_bare_rdata=allow_bare_rdata)
    return used


def _collect_chunks_from_nested(value: object, chunks: Sequence[tuple[int, int]]) -> set[int]:
    used: set[int] = set()
    if isinstance(value, str):
        if "rdata.to(" in value:
            return _collect_chunks_from_expr(value, chunks, allow_bare_rdata=True)
        return set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in {"abi", "inputs", "outputs", "semantic_attrs", "parameters", "arguments"}:
                continue
            used.update(_collect_chunks_from_nested(item, chunks))
    elif isinstance(value, (list, tuple)):
        for item in value:
            used.update(_collect_chunks_from_nested(item, chunks))
    return used


def _event_used_rdata_chunks(
    event: Mapping[str, object],
    chunks: Sequence[tuple[int, int]],
    hexagon_calls: Mapping[str, Mapping[str, object]],
    calls_by_symbol: Mapping[str, Mapping[str, object]],
    dev_fn_chunks: Mapping[str, set[int]],
) -> set[int]:
    used: set[int] = set()
    kind = event.get("kind")
    if kind == "function_call":
        for arg in _split_top_level_args(str(event.get("arguments") or "")):
            used.update(_collect_chunks_from_expr(arg, chunks, allow_bare_rdata=True))
        callee = str(event.get("callee") or "")
        used.update(dev_fn_chunks.get(callee, ()))
        return used
    if kind == "loop_copy":
        for field in ("result", "source", "value"):
            used.update(_collect_chunks_from_expr(event.get(field), chunks))
        return used
    if kind == "barrier":
        return used
    symbol = str(event.get("symbol") or "")
    if symbol in hexagon_calls:
        used.update(_collect_chunks_from_nested(hexagon_calls[symbol], chunks))
    if symbol in calls_by_symbol:
        used.update(_collect_chunks_from_nested(calls_by_symbol[symbol], chunks))
    return used


def attach_hexagon_rdata_chunks(
    descriptor: Mapping[str, object],
    chunks: Sequence[tuple[int, int]],
    *,
    emit_table: bool = True,
    report_chunks: bool = False,
) -> dict[str, object]:
    """Attach native Hexagon rdata chunk layout metadata onto a C++ package descriptor."""
    if descriptor.get("platform") != "hexagon":
        raise CodegenError("Hexagon rdata chunking requires a Hexagon C++ descriptor.")
    normalized = tuple((int(lo), int(hi)) for lo, hi in chunks)
    if len(normalized) < 2:
        raise CodegenError("Hexagon rdata chunking requires a head chunk and at least one payload chunk.")
    updated = dict(descriptor)
    updated["hexagon_rdata_chunks"] = normalized
    updated["hexagon_report_chunks"] = bool(report_chunks)
    if emit_table:
        updated["hexagon_rdata_chunk_table_words"] = chunk_table_words(normalized)
    else:
        updated.pop("hexagon_rdata_chunk_table_words", None)

    if report_chunks:
        hexagon_calls = descriptor.get("hexagon_calls") or {}
        calls_by_symbol = {str(call.get("symbol") or ""): call for call in descriptor.get("render_calls", ())}
        dev_fn_chunks: dict[str, set[int]] = {}
        for fn in descriptor.get("device_functions", ()):
            fn_used: set[int] = set()
            for ev in (fn.get("schedule") or {}).get("consumer_events", ()):
                fn_used.update(_event_used_rdata_chunks(ev, normalized, hexagon_calls, calls_by_symbol, {}))
            dev_fn_chunks[str(fn.get("function") or "")] = fn_used
        entry_events = [dict(ev) for ev in descriptor.get("entry_events", ())]
        event_chunks = [
            _event_used_rdata_chunks(ev, normalized, hexagon_calls, calls_by_symbol, dev_fn_chunks)
            for ev in entry_events
        ]
        finished = plan_finished_chunks(event_chunks)
        for idx, chunk_ids in finished.items():
            entry_events[idx]["hexagon_finished_chunks"] = chunk_ids
        updated["entry_events"] = entry_events
    return updated


def render_hexagon_chunked_source(
    module: IRModule,
    chunks: Sequence[tuple[int, int]],
    *,
    emit_table: bool = True,
    report_chunks: bool = False,
    config: CppCodegenConfig | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> str:
    """Render a Hexagon C++ source package natively with chunked rdata addressing."""
    verify_module(module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    verify_buffer_plan(module)
    descriptor = describe_cpp_package(module, config=config, capability_snapshot=capability_snapshot)
    chunked = attach_hexagon_rdata_chunks(
        descriptor, chunks, emit_table=emit_table, report_chunks=report_chunks,
    )
    return render_cpp_package(chunked, CPP_RENDERER_VERSION)


def render_cpp_package(
    descriptor: Mapping[str, object], renderer_version: str
) -> str:
    if descriptor.get("platform") == "spacemit":
        return CppTemplateRegistry().render(descriptor["entry_template"], descriptor)
    if descriptor.get("cpp_programs"):
        from .programs import render_program_package
        return render_program_package(descriptor, renderer_version)
    context = {**descriptor, "renderer_version": renderer_version}
    return CppTemplateRegistry().render("module.cpp.jinja", context)


def _grid_total_blocks(descriptor: Mapping[str, object]) -> int:
    grid = descriptor.get("grid")
    if not isinstance(grid, (tuple, list)) or len(grid) != 3:
        raise CodegenError("C++ package descriptor has no three-dimensional grid.")
    total = 1
    for extent in grid:
        total *= int(extent)
    return total


# (family, variant) pairs whose cpu-worker kernels decode int8 packed weights.
_INT8_WEIGHT_KERNELS = {
    ("dense_matmul", "packed_k_major_gemv"),
    ("dense_matmul", "packed_k_major_gemv_norm_stats"),
    ("dense_matmul_glu", "packed_k_major_gemv"),
    ("qkv_parallel_linear", "packed_fused_gemv"),
}
_INT8_WEIGHT_FORMALS = {
    "dense_matmul": (("weight_int8_scale_byte_offset", ("rhs",)),),
    "dense_matmul_glu": (
        ("gate_int8_scale_byte_offset", ("gate_weight",)),
        ("up_int8_scale_byte_offset", ("up_weight",)),
    ),
    "qkv_parallel_linear": (("weight_int8_scale_byte_offset", ("weight", "q_weight_qkv_fused")),),
}


def _mark_int8_weights(
    descriptor: Mapping[str, object], module: IRModule, worker_execution: bool
) -> str:
    """Bind each int8 packed weight to the worker kernel that decodes it.

    The kernels keep addressing int8 weights through the BF16
    ``k_major_n8_k16`` slot expression, so a call only needs to know that its
    weights are int8 and where the FP32 row scales start: the first byte after
    the int8 tiles, which is the first half of the buffer. Every packed weight
    a kernel reads must be decoded by that kernel, so anything the worker
    templates do not decode raises here instead of reading BF16 out of int8
    bytes.
    """


    if not uses_int8_weights(module):
        return "bf16"
    if not worker_execution:
        raise CodegenError(
            "int8 weights require the cpu-worker/v1 execution policy.", stage=module.stage
        )
    plan = verify_buffer_plan(module)
    decoded: set[str] = set()

    def mark(call: Mapping[str, object], binding: Mapping[str, object], name: str) -> None:
        abi = binding.get("abi")
        buffer_id = str(abi.get("buffer", "")) if isinstance(abi, Mapping) else ""
        buffer = plan.buffer_map.get(buffer_id)
        if buffer is None:
            raise CodegenError(
                f"int8 weight {buffer_id!r} has no physical buffer.", stage=module.stage
            )
        if (buffer.storage != "rdata" or abi.get("coordinate_space") != "canonical_global"
                or abi.get("owner_count", 1) != 1
                or abi.get("pool_scope_stride_bytes", 0)):
            raise CodegenError(
                f"int8 weight {buffer_id!r} must be a replicated canonical-global "
                "readonly buffer.", stage=module.stage,
            )
        call[name] = buffer.nbytes // 2
        decoded.add(buffer_id)

    for call in descriptor.get("render_calls", ()):
        family = str(call.get("family"))
        if (family, str(call.get("variant"))) not in _INT8_WEIGHT_KERNELS:
            continue
        local_m = call.get("local_m_capacity", call.get("local_m", 1))
        if int(local_m or 1) != 1:
            raise CodegenError(
                "int8 weights support single-token decode (local_m == 1) only.",
                stage=module.stage,
            )
        # The packed k-major layout always has a 16-element k run; the calls
        # leave `weight_k_lane` unset and the template macro defaults it.
        lane = call.get("weight_k_lane", call.get("k_lane", 16))
        if int(lane or 0) != 16:
            raise CodegenError(
                f"int8 packed weights require a 16-element k lane, got {lane!r}.",
                stage=module.stage,
            )
        call["weight_quantization"] = INT8_WEIGHT_QUANTIZATION
        if family == "qkv_parallel_linear":
            # The fused bank stacks the outputs as whole n-groups; one scale row
            # belongs to one logical row of the bank, eight rows per n-group.
            group_stride = int(call["weight_n_group_stride"])
            if group_stride % 128:
                raise CodegenError(
                    "int8 fused QKV weights require 128-scalar n-groups.",
                    stage=module.stage,
                )
            call["weight_scale_group_rows"] = group_stride // 128 * int(call["n_lane"])
        for name, formals in _INT8_WEIGHT_FORMALS[family]:
            bindings = [
                buffer for group in call.get("inputs", ())
                for buffer in group.get("buffers", ())
                if buffer.get("formal") in formals
            ]
            if len(bindings) != 1:
                raise CodegenError(
                    f"int8 call {call.get('call')!r} binds {len(bindings)} of the weight "
                    f"formal(s) {formals}; the k_major_n8_k16 layout is required.",
                    stage=module.stage,
                )
            mark(call, bindings[0], name)
    undecoded = sorted(
        buffer.id for buffer in int8_weight_buffers(module, plan.buffers)
        if buffer.id not in decoded
    )
    if undecoded:
        raise CodegenError(
            f"int8 weight buffer(s) {undecoded} are not consumed by a cpu-worker "
            "packed kernel; only dense_matmul, dense_matmul_glu and "
            "qkv_parallel_linear packed GEMV decode int8 weights.",
            stage=module.stage,
        )
    return INT8_WEIGHT_QUANTIZATION


def _require_hexagon_kernels(descriptor: dict, module: IRModule) -> None:
    """Under ``FLAGMEGA_HEXAGON_REQUIRE_KERNELS=1`` a call that would run the scalar loops stops the build."""
    scalar = descriptor.get("hexagon_scalar_calls") or ()
    if scalar and os.environ.get("FLAGMEGA_HEXAGON_REQUIRE_KERNELS") == "1":
        listed = "; ".join(f"{item['call']}: {item['reason']}" for item in scalar[:8])
        raise CodegenError(f"{len(scalar)} call(s) have no Hexagon vector kernel and would run scalar loops: {listed}. "
                           "FLAGMEGA_HEXAGON_REQUIRE_KERNELS=0 accepts them.",
                           stage=module.stage)


def _reject_unsupported_constructs(
    descriptor: Mapping[str, object], module: IRModule
) -> None:
    """Fail on descriptor features the C++ templates do not implement yet.

    Each of these is a real feature of the Triton backend, not a corner case,
    and each would silently change behavior if ignored: a dropped fusion
    epilogue computes the wrong value, a dropped warp-specialized pipeline
    computes the right value by the wrong schedule, and a dropped host tensor
    descriptor reads unbound memory. Raising keeps "compiled with the C++
    backend" an honest statement about what the source does.
    """

    if descriptor.get('programs'):
        raise CodegenError(
            'The C++ backend does not implement separate kernel programs and their per-program execution meshes.',
            stage=module.stage,
        )
    unsupported_encodings = tuple(
        str(call.get("call"))
        for call in descriptor.get("render_calls", ())
        if ((call.get("family") in {"block_fp8", "matmul_glu", "interleaved_projection"}
             and call.get("weight_encoding") not in {"IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
             and not (descriptor.get("platform") == "cpu"
                      and call["family"] != "interleaved_projection"
                      and call.get("weight_encoding") in {"Q4_0", "Q4_1", "Q5_0"})
             and not (descriptor.get("platform") == "amd" and call["family"] == "block_fp8"
                      and call.get("weight_encoding") == "Q4_0X8"))
            or (call.get("family") == "embedding"
                and call.get("weight_encoding")
                not in {None, "IQ4_XS", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_K", "Q6_K", "Q8_0"}))
    )
    if unsupported_encodings:
        raise CodegenError(
            "C++ kernels do not implement the weight encoding on call(s) "
            f"{list(unsupported_encodings)}.", stage=module.stage)
    for call in descriptor.get("render_calls", ()):
        if call.get("family") == "matmul_glu" and any(
                call.get(key) not in (None, "None") for key in ("gate_clamp_max", "up_clamp")):
            raise CodegenError("C++ native GLU does not implement projection clamps.", stage=module.stage)
        if (call.get("family") == "gdn_recurrent"
                and (call.get("b_weight_encoding") or call.get("a_weight_encoding"))
                and int(call.get("projection_dim", 0)) % 256):
            raise CodegenError("C++ packed projection requires a whole number of 256-element blocks.",
                               stage=module.stage)
    if descriptor.get("pipeline_schedule") is not None:
        raise CodegenError(
            "The C++ backend does not implement warp-specialized "
            "producer/consumer pipelines; compile this model without the "
            "SMEM pipeline implementations or use the Triton backend.",
            stage=module.stage,
        )
    # A device function whose schedule has only consumer events is an ordinary
    # reusable function -- the whole CTA runs its body. One with producer or
    # auxiliary events is warp-specialized and needs the pipeline machinery
    # rejected above, so check per function rather than rejecting the list.
    specialized = tuple(
        str(function.get("symbol"))
        for function in descriptor.get("device_functions", ())
        if function.get("schedule", {}).get("producer_events")
        or function.get("schedule", {}).get("auxiliary_events")
    )
    if specialized:
        raise CodegenError(
            "The C++ backend does not implement warp-specialized device "
            f"function(s) {list(specialized)}.",
            stage=module.stage,
        )
    if descriptor.get("host_tensor_descriptor_specs"):
        raise CodegenError(
            "The C++ backend does not implement host tensor descriptors "
            "(TMA-style descriptor arguments).",
            stage=module.stage,
        )
    from flagmega.codegen.cpp.fusion import validate_call
    for call in descriptor.get("render_calls", ()):
        validate_call(call)


def render_cpp_source_package(
    module: IRModule,
    output_dir: str | Path,
    *,
    dumper: Dumper | None = None,
    cpp_operator_profile: str | None = None,
    config: CppCodegenConfig | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Write one generated ``generated_kernels.cpp`` and describe it."""

    verify_module(
        module,
        expected_stage="bufferized_tir",
        expected_dialect="bufferized_tir",
    )
    verify_buffer_plan(module)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    descriptor = describe_cpp_package(module, config=config, capability_snapshot=capability_snapshot)
    if cpp_operator_profile is not None:
        if runtime_dimension_arguments(descriptor["runtime_binding"]):
            raise CodegenError("C++ operator profiling requires fixed runtime shapes.")
        from flagmega.codegen.cpp.operator_profile import configure_descriptor
        descriptor = configure_descriptor(descriptor, cpp_operator_profile)
    source = render_cpp_package(descriptor, CPP_RENDERER_VERSION)
    source_path = destination / "generated_kernels.cpp"
    source_path.write_text(source, encoding="utf-8", newline="\n")
    package = {
        "renderer": CPP_RENDERER_VERSION,
        "renderer_spec": "bufferized-tir-cpp",
        "kind": "tir_call_graph_cpp/v1",
        "source": source_path.name,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "symbol": descriptor["symbol"],
        "grid": descriptor["grid"],
        "block_threads": descriptor["block_threads"],
        "dynamic_argument_indices": descriptor.get(
            "dynamic_argument_indices", ()
        ),
        **{
            key: value
            for key, value in descriptor.items()
            if key not in {
                "symbol",
                "grid",
                "kernel_templates",
                "kernel_template_specs",
                "render_calls",
                "entry_events",
                "entry_template",
                "block_threads",
            }
        },
    }
    if dumper is not None:
        from flagmega.codegen.package_diagnostics import (
            dump_codegen,
            dump_schedules,
        )

        dump_schedules(module, dumper)
        dump_codegen(module, package, source, dumper)
    from flagmega.abi.package.launch_attestation import DIGEST_FIELD, launch_identity

    package[DIGEST_FIELD] = launch_identity(package, module.semantic_hash)
    return package


__all__ = [
    "CPP_BLOCK_THREADS",
    "CPP_PACKAGE_DESCRIPTOR_SCHEMA",
    "CPP_RENDERER_VERSION",
    "CppCodegenConfig",
    "attach_hexagon_rdata_chunks",
    "describe_cpp_package",
    "render_cpp_package",
    "render_cpp_source_package",
    "render_hexagon_chunked_source",
]
