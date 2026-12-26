# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton JIT preparation, launch and resource admission."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext, suppress

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.runtime.backends.triton.cold_expert_prefill import (
    ColdExpertPrefillStager,
    cold_stage_enabled,
    cold_stage_groups,
    prefill_cpu_share,
)
from flagmega.runtime.backends.triton.mr100 import prepare_native_prefill
from flagmega.runtime.core.prepared import _BASE_PREPARED_LAUNCH, PreparedKernel, prepare_jit_kernel
from flagmega.runtime.entries.tensor_abi import _device_core_count, _torch
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.base import BaseDeviceHal
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
from flagmega.runtime.programs.function_offsets import verify_function_offset_source
from flagmega.runtime.programs.kernel_programs import verified_kernel_programs


def _requires_grid_wide_sync(ir_module) -> bool:
    launch_contract = ir_module.metadata.get("launch_contract")
    if not isinstance(launch_contract, Mapping):
        return False
    return bool(launch_contract.get("cooperative_grid", False))


def _resource_contract(codegen, target, *, requires_grid_wide_sync=False, device=None,
                       diagnostic_resources=None):
    target = str(target or "")
    return builtin_device_hal(target).build_resource_contract(
        codegen, target, requires_grid_wide_sync=requires_grid_wide_sync,
        device=device, diagnostic_resources=diagnostic_resources,
    )


def _target_shared_memory_capacity_bytes(target: str) -> int:
    return builtin_device_hal(target).shared_memory_capacity(target)


def _triton_readonly_device_pool(pool, codegen, module):
    """Transform a freshly verified pool once, before preparation or capture."""
    contract = codegen.get("triton_readonly_device_layout")
    if contract is None:
        return pool
    if codegen.get("triton_readonly_layout") is not None:
        from flagmega.abi.memory.readonly_layout import validate_layout_data
        validate_layout_data(codegen, module_semantic_hash=module.semantic_hash)
    from flagmega.abi.memory.readonly_layout import apply_readonly_layout
    return apply_readonly_layout(pool, contract, module)


class TritonCallGraphRuntime(BaseCallGraphRuntime):
    """Prepare JIT entries and submit their verified serial or DAG schedule."""

    def __init__(self, artifact, manifest, ir_module, kernel, *, hal=None, package_descriptor=None,
                 trust_verified=False):
        super().__init__(
            artifact, manifest, ir_module, hal=hal, package_descriptor=package_descriptor,
            trust_verified=trust_verified,
        )
        # `kernel` is either a single JITFunction (the only shape every
        # existing caller/artifact uses today) or a tuple of JITFunctions:
        # a sequence launched in order on one stream, replacing in-kernel
        # grid barriers with launch boundaries for targets that opt in via
        # `codegen["kernels"]` (see perf-iteration/ITERATION.md Trial
        # 31-32). `self.kernel` stays a single JITFunction for backward
        # compatibility with every reader of that attribute.
        self.kernels: tuple = kernel if isinstance(kernel, tuple) else (kernel,)
        self.kernel = self.kernels[0]
        expected = self.runtime_binding["signature"]
        descriptor_names = tuple(spec["name"] for spec in self._descriptor_specs)
        for entry_kernel in self.kernels:
            verify_function_offset_source(
                entry_kernel, self._function_offset_specs,
                existing_names=(*expected, "device_dptr", *self._context_argument_names,
                                *self._counter_argument_names, *descriptor_names),
            )


    @property
    def resource_report(self):
        # Single-kernel case (every artifact today): identical to before --
        # the first (only) prepared kernel's report, same dict shape every
        # existing caller depends on (e.g. report["spill_bytes"]).
        # Multi-kernel case: no artifact exercises this yet; reporting a
        # tuple of per-kernel reports here rather than silently picking one
        # is the safer default until a real caller defines what "the"
        # resource report of a kernel sequence should mean.
        if self._prepared is None:
            return None
        if len(self._prepared) == 1:
            return self._prepared[0].resource_report
        return tuple(prepared.resource_report for prepared in self._prepared)

    @property
    def required_prefill_chunk_size(self) -> int | None:
        return getattr(getattr(self, "_mr100_native", None), "required_prefill_chunk_size", None)

    def sequence_programs(self):
        """Resolve the compiler's per-invocation ABI in verified launch order."""
        from flagmega.abi.programs.sequence_launch import SequenceLaunchPlan

        plan = SequenceLaunchPlan.verified(self.codegen)
        programs = tuple(zip(plan.entries, self._prepared, strict=True))
        pools = {root.buffer: self._pool_values[root.buffer] for root in plan.roots
                 if root.role in ("workspace", "readonly")}
        return plan, programs, pools

    def _kernel_launch_specs(self) -> tuple[dict[str, object], ...]:
        """Per-kernel (dynamic_argument_indices, grid) for each entry in
        self.kernels, in launch order.

        Single-kernel artifacts (every one today) have no `codegen["kernels"]`
        key: this returns exactly the one spec built from the existing
        top-level `codegen["dynamic_argument_indices"]`/`["grid"]`, unchanged
        from before this method existed. Multi-kernel artifacts (opt-in via
        `codegen["kernels"]`, see ITERATION.md Trial 31-32) get one spec per
        list entry instead.
        """
        if getattr(self.ir_module, "is_serve_artifact", False):
            raw_kernels = self.codegen.get("kernels")
            if raw_kernels is not None:
                return tuple(dict(spec) for spec in raw_kernels)
            return (
                {
                    "dynamic_argument_indices": tuple(
                        int(value) for value in self.codegen["dynamic_argument_indices"]
                    ),
                    "grid": tuple(int(value) for value in self.codegen["grid"]),
                },
            )
        if "kernel_program_schema" in self.codegen:
            return verified_kernel_programs(
                self.codegen, self.kernels, self.ir_module,
                package=self.package_descriptor, trust_verified=self._trust_verified,
            )
        raw_kernels = self.codegen.get("kernels")
        if raw_kernels is None:
            if len(self.kernels) != 1:
                raise ArtifactError(
                    "Runtime module has multiple kernels but the manifest's "
                    "codegen has no 'kernels' list describing them."
                )
            return (
                {
                    "dynamic_argument_indices": tuple(
                        int(value) for value in self.codegen["dynamic_argument_indices"]
                    ),
                    "grid": tuple(int(value) for value in self.codegen["grid"]),
                },
            )
        if any(set(spec) & {"enable_static_shared", "maxnreg", "launch_pdl"} for spec in raw_kernels):
            raise ArtifactError("Per-entry compile options require a verified kernel program schema.")
        if len(raw_kernels) != len(self.kernels):
            raise ArtifactError(
                f"Manifest describes {len(raw_kernels)} kernel(s) but "
                f"{len(self.kernels)} were resolved from the generated source."
            )
        return tuple(
            {
                "dynamic_argument_indices": tuple(
                    int(value) for value in spec["dynamic_argument_indices"]
                ),
                "grid": tuple(int(value) for value in spec["grid"]),
            }
            for spec in raw_kernels
        )

    def bind_diagnostic_resources(self, context) -> None:
        from flagmega.runtime.profiling.diagnostic_resources import BoundDiagnosticResourceContract
        if (type(context) is not BoundDiagnosticResourceContract
                or context.artifact != str(self.artifact.resolve())
                or self._diagnostic_resources is not None or self._prepared is not None):
            raise ArtifactError("Diagnostic context must bind its exact artifact before preparation.")
        context.verify_artifact(self.artifact, self.manifest, self.codegen)
        # Check every entry now; selecting one must never leave partial coverage.
        symbols = ([spec["symbol"] for spec in self.codegen["kernels"]]
                   if self.codegen.get("kernels") is not None else [self.codegen["symbol"]])
        for symbol in symbols:
            context.for_entry(symbol).require_bound()
        self._diagnostic_resources = context

    def bind_frozen_native(self, context) -> None:
        from flagmega.runtime.backends.triton.frozen_native import BoundFrozenNative
        if type(context) is not BoundFrozenNative:
            raise ArtifactError("Frozen native selection requires a verified per-artifact binding.")
        context.verify_artifact(self.artifact, self.manifest, self.codegen)
        context.validate_kernels(self.kernels)
        self._frozen_native = context

    def _triton_hal_method(self, name):
        method = getattr(self._device_hal, name, None)
        if method is not None:
            return method
        # Device HALs registered before the per-program hooks use the base defaults.
        return getattr(BaseDeviceHal, name).__get__(self._device_hal)

    def _load_pools(self, device, shared_rdata, workspace, workspace_pools, shared_expert_bank):
        from flagmega.runtime.backends.triton.cpu_nvfp4_experts import NativeExpertFallback

        result = super()._load_pools(device, shared_rdata, workspace, workspace_pools, shared_expert_bank)
        self._native_expert_fallback = (
            NativeExpertFallback() if shared_expert_bank is None
            else shared_expert_bank.setdefault("_native_expert_fallback", NativeExpertFallback())
        )
        bank = getattr(self, "_expert_bank", None)
        if bank is None:
            return result
        source = self._native_expert_source()
        binding = self.ir_module.metadata.get("shape_bucket_binding", {})
        _, max_rows = binding.get("ranges", {}).get("tokens", (1, 1))
        self._prefill_cpu_expected = bool(
            max_rows > 1 and binding.get("role") != "speculative_verify" and prefill_cpu_share(max_rows)
        )
        verify_cpu_expected = (binding.get("role") == "speculative_verify"
                               and os.environ.get("FLAGMEGA_SMALL_T_CPU_COLD") == "1")
        if source is not None or (
            getattr(self.ir_module, "is_serve_artifact", False) and bank is not None and bank.nvfp4 is not None
            and bank.cold_bytes and (self._prefill_cpu_expected or verify_cpu_expected)
        ):
            self._native_expert_fallback.available(source)
        return result

    def _create_cold_stager(self, specs):
        bank = getattr(self, "_expert_bank", None)
        if (bank is None or bank.nvfp4 is None or not bank.cold_bytes
                or self.manifest.get("target") != "nvidia-sm120"
                or not cold_stage_enabled()
                or getattr(self, "_frozen_native", None) is not None or self._diagnostic_resources is not None):
            return None
        mapped = next(self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                      if pool["storage"] == "cold_mapped_base")
        expert_offsets = next((self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                               if pool["storage"] == "expert_offsets"), None)
        resident_base = next((self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                              if pool["storage"] == "resident_base"), None)
        layer_desc = next((self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                           if pool["storage"] == "layer_desc"), None)
        groups = cold_stage_groups(self.kernels, specs, mapped.cold_slot_sources, bank.nvfp4.num_experts)
        expects_cpu = getattr(self.ir_module, "is_serve_artifact", False) and self._prefill_cpu_expected
        if groups:
            first_group = min(groups)
            fixed_tokens = specs[first_group + 2]["grid"][0] if first_group + 2 < len(specs) else None
            torch = _torch()
            borrowed = getattr(self, "_borrowed_cold_staging", None)
            extra = {}
            if borrowed is not None:
                staging_buffer, num_banks, stage_slots = borrowed
                extra.update(staging_buffer=staging_buffer, num_banks=num_banks, stage_slots=stage_slots)
            try:
                stager = ColdExpertPrefillStager(
                    torch, self._device, mapped, bank.nvfp4, groups,
                    expert_offsets=expert_offsets, fixed_tokens=fixed_tokens,
                    resident_base=resident_base, layer_desc=layer_desc,
                    original_cold_bytes=bank.cold_bytes, **extra,
                )
                from flagmega.runtime.backends.triton.cpu_nvfp4_experts import PrefillCpuOffload, prefill_cpu_bindings

                source_path = self._native_expert_source()
                if (getattr(self.ir_module, "is_serve_artifact", False)
                        and (source_path is not None or self._prefill_cpu_expected)
                        and not self._native_expert_fallback.available(source_path)):
                    return stager

                if getattr(self.ir_module, "is_serve_artifact", False):
                    raw_bindings = self.codegen.get("prefill_cpu_bindings") or {}
                    bindings = {
                        int(i): (item[0], item[1])
                        for i, item in raw_bindings.items()
                        if int(i) in groups
                    }
                else:
                    bindings = prefill_cpu_bindings(groups, specs, self.runtime_binding, module=self.ir_module)
                if bindings:
                    stager.bind_cpu(PrefillCpuOffload(
                        torch, self._device, mapped.host_address, bank.nvfp4, bindings,
                        source_path=source_path,
                    ))
                elif expects_cpu:
                    self._native_expert_fallback.warn("artifact has no compatible CPU prefill buffer bindings")
                return stager
            except torch.OutOfMemoryError as error:
                if expects_cpu:
                    self._native_expert_fallback.warn(error)
                return None
        if expects_cpu and any(mapped.cold_slot_sources):
            self._native_expert_fallback.warn("artifact has no compatible grouped prefill launches")
        return None

    @staticmethod
    def _wrap_optional_native(native_adapter, index: int, entry):
        if native_adapter is None:
            return entry
        return native_adapter.wrap(index, entry)

    def _native_expert_source(self):
        if not getattr(self.ir_module, "is_serve_artifact", False):
            return None
        source = self.manifest.get("host_kernels", {}).get("nvfp4_experts")
        return resolve_artifact_path(self.artifact, source) if source is not None else None

    def _prepare_small_t_cpu_experts(self, specs, arguments, *, enabled):
        bank = getattr(self, "_expert_bank", None)
        layout = bank.nvfp4 if bank is not None else None
        if (not enabled or os.environ.get("FLAGMEGA_SMALL_T_CPU_COLD", "0") != "1"
                or layout is None or not bank.cold_bytes
                or self.manifest.get("target") != "nvidia-sm120"
                or self.ir_module.metadata.get("nvfp4_dynamic_slots", 0) > 128
                or self._diagnostic_resources is not None or getattr(self, "_frozen_native", None) is not None):
            return
        symbols = tuple(self._runtime_dim_names)
        bounds = self.runtime_binding.get("dim_bounds", {}).get("tokens")
        if symbols and (symbols != ("tokens",) or bounds is None or not 1 <= bounds[0] <= bounds[1] <= 16):
            return
        from flagmega.runtime.backends.triton.small_t_cpu_experts import (
            SmallTCpuExperts,
            compact_cpu_bindings,
            compact_cpu_groups,
        )

        if getattr(self.ir_module, "is_serve_artifact", False):
            available = set(compact_cpu_groups(specs))
            groups = {int(i): item for i, item in self.codegen.get("compact_cpu_bindings", {}).items()
                      if int(i) in available and "cold_dest" in item[1]}
        else:
            groups = compact_cpu_bindings(specs, self.runtime_binding, self.ir_module)
        source_path = self._native_expert_source()
        if not groups:
            self._native_expert_fallback.warn("artifact has no compatible compact expert launch groups")
            return
        if not self._native_expert_fallback.available(source_path):
            return
        rows = {int(specs[index + 2]["grid"][0]) for index in groups}
        if len(rows) != 1:
            self._native_expert_fallback.warn("compact expert groups disagree on token rows")
            return
        max_tokens, = rows
        if not 1 <= max_tokens <= 16 or symbols and max_tokens != bounds[1]:
            self._native_expert_fallback.warn("compact expert capacity differs from the runtime token bound")
            return
        roots = {pool["storage"]: self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                 if pool.get("expert_bank") is not None}
        mapped = roots["cold_mapped_base"]
        offload = None
        try:
            offload = SmallTCpuExperts(_torch(), self._device, mapped, layout, max_tokens, source_path=source_path)
        except (OSError, ValueError, RuntimeError, RuntimeContractError) as error:
            if offload is not None:
                offload.close()
            self._native_expert_fallback.warn(error)
            return

        def contract(warps):
            return self._device_hal.build_resource_contract(
                {**self.codegen, "num_warps": warps}, self.manifest["target"],
                device=self._device, capability_snapshot=self._capability_snapshot,
            )

        try:
            with self._device_hal.compilation_knobs(self.manifest["target"]):
                self._small_t_cpu_entries = offload.prepare(
                    groups, specs, arguments, self.codegen, self._device, contract,
                    token_symbol=symbols[0] if symbols else None,
                )
        except ImportError as error:
            offload.close()
            self._native_expert_fallback.warn(error)
            return
        except BaseException:
            offload.close()
            raise
        self._small_t_cpu = offload

    def _bank_step_context(self):
        offload = getattr(self, "_small_t_cpu", None)
        return offload.step(self._bank_stream) if offload is not None else nullcontext()

    def _prepare_backend(self, external_arguments: tuple[object, ...]) -> None:
        self._clear_step_graphs()
        self._step_graph_compatible = False
        self._mr100_native = None
        context = getattr(self, "_diagnostic_resources", None)
        if context is not None:
            context.verify_artifact(self.artifact, self.manifest, self.codegen)
        frozen = getattr(self, "_frozen_native", None)
        if frozen is not None:
            frozen.verify_artifact(self.artifact, self.manifest, self.codegen)
        arguments = self._prepare_runtime_arguments(external_arguments)
        cross=self.codegen.get('continuous_stream_contract',{})
        if cross.get('pointer_table_arguments'):
            root_names=self.runtime_binding['signature']
            pointers=[arguments[root_names.index(name)].data_ptr() for name in cross['pointer_table_arguments']]
            if getattr(self,'_cross_pointer_values',None)!=pointers:
                table=_torch().tensor(pointers,dtype=_torch().int64)
                begin=cross['pointer_table_base']
                self._pool_values['workspace'][begin:begin+8*len(pointers)].view(_torch().int64).copy_(table,non_blocking=False)
                self._cross_pointer_values=pointers
        specs = getattr(self, "_bank_launch_specs", None) or self._kernel_launch_specs()
        target = self.manifest.get("target", "")
        stager = self._create_cold_stager(specs)
        staged_entries = stager.entry_variants() if stager is not None else {}
        is_serve_artifact = getattr(self.ir_module, "is_serve_artifact", False)
        mr100_adapter = (
            None
            if is_serve_artifact or frozen is not None
            else prepare_native_prefill(
                self,
                specs,
                arguments,
                device=self._device,
            )
        )
        program_context = (
            None if is_serve_artifact else self._triton_hal_method("triton_program_context")(self.ir_module)
        )
        from flagmega.runtime.backends.triton.precompiled_cubins import (
            active_cubin_recorder,
            use_precompiled_cubins,
        )

        bucket_hash = str(self.manifest.get("semantic_hash") or "")
        recorder = active_cubin_recorder()
        if recorder is not None:
            recorder.record_bucket_metadata(self.manifest, self._function_offset_specs, self.kernels)

        with self._device_hal.compilation_knobs(target), use_precompiled_cubins(
            self.artifact, bucket_semantic_hash=bucket_hash,
        ):
            prepared, grid_functions = [], []
            for index, (kernel, spec) in enumerate(zip(self.kernels, specs, strict=True)):
                grid = spec['grid']
                grid_function = None
                if "launch_recipe" in spec:
                    recipe = TaskLaunchRecipe.from_data(spec["launch_recipe"])
                    cores = _device_core_count(_torch(), self._device)
                    if "dynamic_grid_expressions" in spec:
                        grid_function = self._runtime_grid_function(kernel, spec, recipe, cores)
                    else:
                        grid = recipe.resolve(sm_count=cores)
                grid_functions.append(grid_function)
                partition = spec.get("task_owner_partition", {})
                grid = self._triton_hal_method("triton_program_grid")(grid, partition, self._device)
                context = getattr(self, "_diagnostic_resources", None)
                if context is not None:
                    symbol = (self.codegen["kernels"][index]["symbol"]
                              if self.codegen.get("kernels") is not None else self.codegen["symbol"])
                    context = context.for_entry(symbol)
                contract = self._device_hal.build_resource_contract(
                    {**self.codegen, "num_warps": spec.get("num_warps", self.codegen["num_warps"])},
                    self.manifest.get("target"),
                    requires_grid_wide_sync=spec.get(
                        "requires_grid_wide_sync", _requires_grid_wide_sync(self.ir_module)
                    ),
                    device=self._device,
                    capability_snapshot=self._capability_snapshot, diagnostic_resources=context,
                )
                if is_serve_artifact and "resolved_launch_options" in spec:
                    from dataclasses import replace

                    contract = replace(
                        contract,
                        resident_blocks_per_sm=int(spec.get("resolved_resident_blocks_per_sm", 1)),
                        registers_per_thread_limit=int(
                            spec.get("resolved_registers_per_thread_limit", contract.registers_per_thread_limit)
                        ),
                    )
                    options = dict(spec["resolved_launch_options"])
                else:
                    contract, options = self._triton_hal_method("triton_program_options")(
                        self.ir_module, target, self._device, spec, grid, contract, program_context,
                    )
                from flagmega.runtime.programs.program_arguments import BoundProgram, project_arguments
                bindings = spec.get("argument_bindings")
                bound_arguments = arguments if bindings is None else project_arguments(bindings, arguments)
                stream_contract=spec.get('continuous_stream_contract', {})
                if stream_contract.get('q8_aligned'):
                    cores = _device_core_count(_torch(), self._device)
                    if grid[0] > stream_contract.get("resident_ctas_per_sm", 6) * cores:
                        raise ArtifactError(f'Q8 polling grid {grid[0]} exceeds six-CTA resident capacity')
                if frozen is None:
                    instance = prepare_jit_kernel(
                        kernel,
                        bound_arguments,
                        spec["dynamic_argument_indices"],
                        grid=grid,
                        contract=contract,
                        allocation_device=self._device,
                        device_hal=self._device_hal,
                        **options,
                    )
                else:
                    instance = frozen.prepare(
                        kernel,
                        bound_arguments,
                        spec["dynamic_argument_indices"],
                        grid=grid,
                        contract=contract,
                        allocation_device=self._device,
                        **options,
                    )
                if not is_serve_artifact:
                    self._triton_hal_method("verify_triton_program_resources")(spec, instance, program_context)
                static_roots = (
                    None
                    if bindings is None
                    else {
                        bindings[idx]["source"]: arguments[bindings[idx]["source"]]
                        for idx in spec["dynamic_argument_indices"]
                        if bindings[idx]["kind"] != "immediate"
                        and bindings[idx]["source"] not in self.codegen["dynamic_argument_indices"]
                    }
                )
                entry = (
                    instance
                    if bindings is None
                    else BoundProgram(
                        instance, bindings, spec['dynamic_argument_indices'],
                        self.codegen['dynamic_argument_indices'], static_roots=static_roots,
                    )
                )
                prepared.append(self._wrap_optional_native(mr100_adapter, index, entry))
                if index in staged_entries:
                    staged_entries[index] = self._prepare_staged_variants(
                        stager, staged_entries[index], spec, bound_arguments, bindings,
                        grid, contract, options, program_context, static_roots=static_roots,
                    )
            if getattr(self, "_expert_bank", None) is None and self.codegen.get("kernel_program_schema") in {
                "flagmega.kernel-programs/v2-dag", "flagmega.kernel-programs/v3-dag-completion",
                "flagmega.kernel-programs/v4-functions",
                "flagmega.kernel-programs/v7-mesh-dag",
            }:
                from flagmega.runtime.programs.program_dag import ProgramDAG

                self._program_dag = ProgramDAG(
                    specs, tuple(prepared), device=self._device, target=self.manifest.get("target"),
                    hal=self._device_hal,
                )
            self._runtime_grids = tuple(grid_functions)
            self._prepared = tuple(prepared)
            self._release_backend()
            self._cold_stager = stager
            self._mr100_native = mr100_adapter
            if stager is not None:
                stager.bind_prepared(staged_entries)
            self._step_graph_compatible = (
                stager is None and (not self.runtime_binding.get("runtime_dim_symbols")
                                    or self._fixed_graph_stream is not None)
                and self._triton_hal_method("supports_triton_step_graph")(self._device)
                and self._program_dag is None and not self._needs_device_dptr
                and (len(prepared) > 1 or self._fixed_graph_stream is not None)
                and all(self._step_graph_kernel_compatible(kernel) for kernel in prepared)
            )

        self._prepare_small_t_cpu_experts(specs, arguments, enabled=recorder is None and stager is None)
        self.prepare_count += 1
        self._mark_prepared()

    def _prepare_staged_variants(
        self, stager, entry, spec, arguments, bindings, grid, contract, options, program_context,
        *, static_roots=None,
    ):
        from flagmega.runtime.programs.program_arguments import BoundProgram

        phase, variants = entry
        stage_grid = stager.phase_grid(phase, grid, stager.experts)

        if phase == 1:
            kernels = ((variants[0], (stager.snapshot,), False),)
        else:
            resident, cold = variants
            bank_args = [(mapping,) for mapping in stager.stage_map]
            dynamic_weights = phase in (4, 6)
            if dynamic_weights:
                bank_args = [(*args, weights, stager.slot_bytes)
                             for args, weights in zip(bank_args, stager.staging, strict=True)]
            kernels = (
                (resident, bank_args[0], False),
                *((cold, args, dynamic_weights) for args in bank_args),
            )

        prepared = []
        for variant, stage_args, dynamic_weights in kernels:
            dyn_indices = (
                (*spec["dynamic_argument_indices"], len(arguments) + 1)
                if dynamic_weights
                else spec["dynamic_argument_indices"]
            )
            alternative = prepare_jit_kernel(
                variant, (*arguments, *stage_args), dyn_indices,
                grid=getattr(variant, "flagmega_stage_grid", stage_grid), contract=contract,
                allocation_device=self._device, device_hal=self._device_hal, **options,
            )
            if not getattr(self.ir_module, "is_serve_artifact", False):
                self._triton_hal_method("verify_triton_program_resources")(spec, alternative, program_context)
            if dynamic_weights:
                prepared.append(_DynamicWeightStagedProgram(
                    alternative, bindings, spec["dynamic_argument_indices"],
                    self.codegen["dynamic_argument_indices"], static_roots=static_roots,
                ))
            else:
                prepared.append(alternative if bindings is None else BoundProgram(
                    alternative, bindings, spec["dynamic_argument_indices"],
                    self.codegen["dynamic_argument_indices"], static_roots=static_roots,
                ))
        return tuple(prepared)

    def _runtime_grid_function(self, kernel, spec, recipe, cores):
        if recipe.program_kind.value == "ordinary":
            if getattr(kernel, "is_direct_cubin_proxy", False):
                from flagmega.ir.types.dim_expr import Dimension, evaluate_dim

                axes = tuple(
                    Dimension.from_data(axis) if isinstance(axis, Mapping) else int(axis)
                    for axis in spec["dynamic_grid_expressions"]
                )

                def resolve(dims):
                    return tuple(
                        evaluate_dim(axis, dims) if isinstance(axis, Dimension) else axis
                        for axis in axes
                    )

                return resolve
            name = f"_flagmega_grid_{spec['symbol']}"
            function = getattr(getattr(kernel, "fn", kernel), "__globals__", {}).get(name)
            if not callable(function):
                raise ArtifactError(f"Missing verified runtime grid function {name!r}.")

            def resolve(dims):
                return function(*(dims[symbol] for symbol in self._runtime_dim_names))
        else:
            def resolve(dims):
                return recipe.resolve(sm_count=cores, runtime_dims=dims)
        return resolve

    def _step_graph_kernel_compatible(self, kernel):
        metadata = kernel.compiled_kernel.metadata
        cooperative = getattr(metadata, "launch_cooperative_grid", False)
        if getattr(metadata, "profile_scratch_size", 0):
            return False
        if getattr(self, "_fixed_graph_stream", None) is not None:
            # The static grid was admitted at prepare, including ordinary
            # launches with a resident TLE barrier. Every invocation uses
            # this same stream and retains the prepared scratch addresses.
            return getattr(metadata, "num_ctas", 1) == 1
        if getattr(self, "_expert_bank", None) is not None:
            return (kernel.contract.requires_grid_wide_sync == cooperative
                    and getattr(metadata, "num_ctas", 1) == 1)
        return not kernel.contract.requires_grid_wide_sync and not cooperative and kernel._global_scratch is None


    def _launch_prepared(
        self, external_arguments, *, stream=None, dynamic_descriptors=(), runtime_dims=None, kernel_indices=None
    ):
        # Launched in order on the caller's stream (or the current stream,
        # when `stream` is None -- see PreparedKernel.launch). CUDA/CoreX
        # serializes kernel launches on one stream by construction: by the
        # time a later launch's CTAs start, every earlier launch's CTAs have
        # retired and their global-memory writes (workspace, external
        # buffers) are visible. For the multi-kernel case, this is exactly
        # the cross-CTA visibility guarantee an in-kernel grid barrier would
        # have provided, via a mechanism this backend actually supports
        # (see ITERATION.md Trial 31's hardware-measured validation).
        grids = None
        if runtime_dims:
            dynamic_descriptors = (*dynamic_descriptors, *(runtime_dims[symbol] for symbol in self._runtime_dim_names))
            grids = tuple(resolve(runtime_dims) if resolve else None for resolve in self._runtime_grids)
        if self._program_dag is not None:
            options = {"grids": grids} if grids is not None else {}
            self._program_dag.launch(external_arguments, dynamic_descriptors, stream=stream, **options)
            return
        stager = getattr(self, "_cold_stager", None)
        if stager is not None and not _torch().cuda.is_current_stream_capturing():
            active_tokens = None
            if runtime_dims:
                active_tokens = runtime_dims.get("tokens")
                if active_tokens is None and len(runtime_dims) == 1:
                    active_tokens = next(iter(runtime_dims.values()))
            elif not self._runtime_dim_names:
                active_tokens = stager.fixed_tokens
            self._launch_cold_staged(
                stager, (*external_arguments, *dynamic_descriptors), stream, grids, active_tokens=active_tokens,
            )
            return
        indices = range(len(self._prepared)) if kernel_indices is None else kernel_indices
        if self._bank_gather_schedule:
            self._launch_prepared_gather(indices, (*external_arguments, *dynamic_descriptors), grids)
            return
        for index in indices:
            prepared = self._prepared[index]
            options = {"grid": grids[index]} if grids is not None and grids[index] is not None else {}
            prepared.launch(*external_arguments, *dynamic_descriptors, stream=stream, **options)

    def _launch_prepared_gather(self, indices, arguments, grids):
        caller = self._bank_stream
        gather = self._bank_gather_stream
        fork_ready, gather_done = self._bank_gather_events
        shared = self._bank_shared_stream
        shared_schedule = self._bank_shared_schedule
        streams = (caller, gather, shared)
        replacements = getattr(self, "_small_t_cpu_entries", {})
        publishers = getattr(self, "_bank_gather_input_publishers", ())
        deferred_gather = False
        for index in indices:
            prepared = replacements.get(index, self._prepared[index])
            if prepared is None:
                continue
            stream_index, fork, join = self._bank_gather_schedule[index]
            replacement = index in replacements
            if replacement and not fork:
                # CPU publication and combine use the resident compute stream.
                stream_index, join = 0, False
            if shared_schedule:
                fork_shared, join_shared = shared_schedule[index]
                shared_fork, shared_done = self._bank_shared_events
                if fork_shared:
                    shared_fork.record(caller)
                    shared.wait_event(shared_fork)
                if join_shared:
                    shared_done.record(shared)
                    caller.wait_event(shared_done)
            if fork:
                fork_ready.record(caller)
                gather.wait_event(fork_ready)
            if fork and replacement:
                deferred_gather = True
            if join and stream_index == 0:
                gather_done.record(gather)
                caller.wait_event(gather_done)
                deferred_gather = False
            grid = grids[index] if grids is not None and not replacement else None
            options = {"grid": grid} if grid is not None else {}
            prepared.launch(
                *arguments,
                stream=streams[stream_index].cuda_stream, **options,
            )
            if index in publishers and not replacement:
                ready = self._bank_gather_input_ready
                ready.record(caller)
                gather.wait_event(ready)
            if join and stream_index == 1:
                gather_done.record(gather)
                caller.wait_event(gather_done)
        if deferred_gather:
            gather_done.record(gather)
            caller.wait_event(gather_done)

    def _launch_cold_staged(self, stager, arguments, stream, grids, *, active_tokens=None):
        active_staging = getattr(self, "_active_cold_staging", None)
        if active_staging is not None:
            stager.rebind_staging(*active_staging)

        def launch(entry, *, cold_count=None, stage_weights=None, stream=stream):
            if isinstance(entry, int):
                grid = grids[entry] if grids is not None else None
                entry = self._prepared[entry]
            else:
                grid = (entry.grid[0], cold_count, entry.grid[2]) if cold_count is not None else None
            options = {"grid": grid} if grid is not None else {}
            if getattr(entry, "_accepts_stage_weights", False):
                entry.launch(*arguments, stage_weights=stage_weights, stream=stream, **options)
            else:
                entry.launch(*arguments, stream=stream, **options)

        compute = self._bank_stream
        schedule = self._bank_gather_schedule
        graphs = self._cold_prefill_graphs(compute, arguments, grids, stream, active_tokens, schedule)
        try:
            warmup_prompt_tokens = getattr(self, "_prefill_clock_tokens", 0)
            if warmup_prompt_tokens:
                stager.begin_prefill(compute, active_tokens, warmup_prompt_tokens=warmup_prompt_tokens)
            else:
                stager.begin_prefill(compute, active_tokens)
            stager.begin_cpu(
                self._pool_values, self.codegen.get("signature_arguments", self.runtime_binding["signature"]),
                self.codegen["dynamic_argument_indices"], arguments,
            )
            index = 0
            while index < len(self._prepared):
                if index in stager.groups:
                    combined = stager.launch(index, compute, launch)
                    index += 3 + len(stager.groups[index][2]) + int(bool(combined))
                    continue
                if graphs is not None:
                    end = index + 1
                    while (end < len(self._prepared) and end not in stager.groups
                           and not stager.captures_cpu_hidden(end - 1)):
                        end += 1
                    if end == index + 1 or not _replay_dense_segment(graphs, compute, index, end, launch):
                        for entry in range(index, end):
                            launch(entry)
                    stager.capture_cpu_hidden(end - 1, compute)
                    index = end
                    continue
                if schedule:
                    gather = self._bank_gather_stream
                    stream_index, fork, join = schedule[index]
                    if fork:
                        gather.wait_stream(compute)
                    if join:
                        compute.wait_stream(gather)
                    launch(index, stream=(gather if stream_index == 1 else compute).cuda_stream)
                else:
                    launch(index)
                stager.capture_cpu_hidden(index, compute)
                index += 1
        except BaseException:
            with suppress(Exception):
                stager.drain_prefill()
            raise
        finally:
            stager.end_prefill()

    def _cold_prefill_graphs(self, compute, arguments, grids, stream, active_tokens, schedule):
        if (active_tokens is None or compute is None or schedule or stream != compute.cuda_stream
                or os.environ.get("FLAGMEGA_DISABLE_BATCH_LAUNCH") == "1" or not self._step_graph_enabled()):
            return None

        try:
            from triton import knobs
        except ImportError:
            knobs = None
        if knobs is not None:
            hooks = (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook)
            if any(getattr(hook, "calls", hook) for hook in hooks):
                return None
        torch = _torch()
        if any(not isinstance(value, torch.Tensor) and type(value) not in (bool, int) for value in arguments):
            return None
        cache = self._cold_dense_graphs
        key = (active_tokens, grids, self._step_graph_key(torch, compute, arguments))
        if key not in cache:
            cache[key] = {}
            if len(cache) > 16:
                cache.popitem(last=False)
            # Let each binding run eagerly once before attempting capture.
            return None
        cache.move_to_end(key)
        return cache[key]

    def _release_backend(self):
        offload = getattr(self, "_small_t_cpu", None)
        if offload is not None:
            offload.close()
        self._small_t_cpu = None
        self._small_t_cpu_entries = {}
        self._cold_dense_graphs = OrderedDict()
        stager = getattr(self, "_cold_stager", None)
        if stager is not None:
            stager.close()
        self._cold_stager = None
        self._mr100_native = None

    def _abort_small_t_cpu(self):
        offload = getattr(self, "_small_t_cpu", None)
        if offload is not None:
            offload.abort()

    def _release_resources(self):
        # Release any device-side wait before the base class synchronizes or unmaps the expert bank.
        self._abort_small_t_cpu()
        super()._release_resources()

    def close(self, *, synchronize=True):
        self._abort_small_t_cpu()
        return super().close(synchronize=synchronize)

    def __del__(self):
        if getattr(self, "_small_t_cpu", None) is not None:
            with suppress(Exception):
                self.close()

    def _can_capture_backend(self) -> bool:
        return PreparedKernel.launch is _BASE_PREPARED_LAUNCH

    def _has_readonly_device_layout(self) -> bool:
        return self.codegen.get("triton_readonly_device_layout") is not None

    def _transform_readonly_pool(self, pool):
        return _triton_readonly_device_pool(pool, self.codegen, self.ir_module)


def _replay_dense_segment(graphs, stream, begin, end, launch):
    key = (begin, end)
    if key not in graphs:
        cuda = _torch().cuda
        graph = cuda.CUDAGraph()
        try:
            # Scratch, argument bindings and grids are already prepared.
            # Capture directly to avoid the graph context's device-wide sync.
            with cuda.stream(stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    for index in range(begin, end):
                        launch(index)
                finally:
                    graph.capture_end()
        except RuntimeError:
            graphs[key] = None
        else:
            graphs[key] = graph
    graph = graphs[key]
    if graph is None:
        return False
    graph.replay()
    return True


class _DynamicWeightStagedProgram:
    """Wrap a cold-staged PreparedKernel whose staging-weight pointer is bound per prefill."""

    _accepts_stage_weights = True

    def __init__(self, prepared, bindings, dynamic_indices, root_dynamic_indices, *, static_roots=None):
        self.prepared = prepared
        self._bindings = None if bindings is None else tuple(bindings[i] for i in dynamic_indices)
        self._root_dynamic = tuple(root_dynamic_indices)
        self._static_roots = {} if static_roots is None else dict(static_roots)

    def __getattr__(self, name):
        return getattr(self.prepared, name)

    def launch(self, *arguments, stage_weights=None, stream=None, **options):
        if self._bindings is None:
            self.prepared.launch(*arguments, stage_weights, stream=stream, **options)
            return
        from flagmega.runtime.programs.program_arguments import project_arguments

        roots = {**self._static_roots, **dict(zip(self._root_dynamic, arguments, strict=True))}
        self.prepared.launch(*project_arguments(self._bindings, roots), stage_weights, stream=stream, **options)


def create_triton_tir_runtime(artifact, manifest, ir_module, kernel, *, hal=None, package_descriptor=None,
                              trust_verified=False):
    from flagmega.runtime.entries.entry_adapters import tir_runtime_type

    adapter = tir_runtime_type(ir_module)
    if hal is None and package_descriptor is None and not trust_verified:
        return adapter(artifact, manifest, ir_module, kernel)
    options = {"hal": hal, "package_descriptor": package_descriptor}
    if trust_verified:
        options["trust_verified"] = True
    return adapter(artifact, manifest, ir_module, kernel, **options)
