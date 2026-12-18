# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton JIT preparation, launch and resource admission."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import ArtifactError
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

    def __init__(self, artifact, manifest, ir_module, kernel, *, hal=None, package_descriptor=None):
        super().__init__(artifact, manifest, ir_module, hal=hal, package_descriptor=package_descriptor)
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
        if "kernel_program_schema" in self.codegen:
            return verified_kernel_programs(self.codegen, self.kernels, self.ir_module, package=self.package_descriptor)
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
        from flagmega.runtime.memory.frozen_native import BoundFrozenNative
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

    def _prepare_backend(self, external_arguments: tuple[object, ...]) -> None:
        self._clear_step_graphs()
        self._step_graph_compatible = False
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
        program_context = self._triton_hal_method("triton_program_context")(self.ir_module)
        with self._device_hal.compilation_knobs(target):
            prepared = []
            for index, (kernel, spec) in enumerate(zip(self.kernels, specs, strict=True)):
                grid = spec['grid']
                if 'launch_recipe' in spec:
                    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
                    grid = TaskLaunchRecipe.from_data(spec['launch_recipe']).resolve(
                        sm_count=_device_core_count(_torch(), self._device))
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
                contract, options = self._triton_hal_method("triton_program_options")(
                    self.ir_module, target, self._device, spec, grid, contract, program_context,
                )
                from flagmega.runtime.programs.program_arguments import BoundProgram, project_arguments
                bindings = spec.get("argument_bindings")
                stream_contract=spec.get('continuous_stream_contract', {})
                if stream_contract.get('q8_aligned'):
                    cores = _device_core_count(_torch(), self._device)
                    if grid[0] > stream_contract.get("resident_ctas_per_sm", 6) * cores:
                        raise ArtifactError(f'Q8 polling grid {grid[0]} exceeds six-CTA resident capacity')
                if frozen is None:
                    instance = prepare_jit_kernel(
                        kernel,
                        arguments if bindings is None else project_arguments(bindings, arguments),
                        spec["dynamic_argument_indices"],
                        grid=grid,
                        contract=contract,
                        allocation_device=self._device,
                        **options,
                    )
                else:
                    instance = frozen.prepare(
                        kernel,
                        arguments if bindings is None else project_arguments(bindings, arguments),
                        spec["dynamic_argument_indices"],
                        grid=grid,
                        contract=contract,
                        allocation_device=self._device,
                        **options,
                    )
                self._triton_hal_method("verify_triton_program_resources")(spec, instance, program_context)
                prepared.append(instance if bindings is None else BoundProgram(
                    instance, bindings, spec['dynamic_argument_indices'], self.codegen['dynamic_argument_indices']))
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
            self._prepared = tuple(prepared)
            self._step_graph_compatible = (
                self._triton_hal_method("supports_triton_step_graph")(self._device)
                and self._program_dag is None and not self._needs_device_dptr and len(prepared) > 1
                and all(self._step_graph_kernel_compatible(kernel) for kernel in prepared)
            )

        self.prepare_count += 1
        self._mark_prepared()

    def _step_graph_kernel_compatible(self, kernel):
        metadata = kernel.compiled_kernel.metadata
        cooperative = getattr(metadata, "launch_cooperative_grid", False)
        if getattr(metadata, "profile_scratch_size", 0):
            return False
        if getattr(self, "_expert_bank", None) is not None:
            # Eager launches and replays share the bank stream, keeping the
            # prepared TLE barrier scratch private and ordered across invocations.
            return (kernel.contract.requires_grid_wide_sync == cooperative
                    and getattr(metadata, "num_ctas", 1) == 1)
        return not kernel.contract.requires_grid_wide_sync and not cooperative and kernel._global_scratch is None


    def _launch_prepared(self, external_arguments, *, stream=None, dynamic_descriptors=()):
        # Launched in order on the caller's stream (or the current stream,
        # when `stream` is None -- see PreparedKernel.launch). CUDA/CoreX
        # serializes kernel launches on one stream by construction: by the
        # time a later launch's CTAs start, every earlier launch's CTAs have
        # retired and their global-memory writes (workspace, external
        # buffers) are visible. For the multi-kernel case, this is exactly
        # the cross-CTA visibility guarantee an in-kernel grid barrier would
        # have provided, via a mechanism this backend actually supports
        # (see ITERATION.md Trial 31's hardware-measured validation).
        if self._program_dag is not None:
            self._program_dag.launch(external_arguments, dynamic_descriptors, stream=stream)
            return
        if self._bank_gather_schedule:
            caller = self._bank_stream
            gather = self._bank_gather_stream
            for prepared, (stream_index, fork, join) in zip(self._prepared, self._bank_gather_schedule, strict=True):
                if fork:
                    gather.wait_stream(caller)
                if join:
                    caller.wait_stream(gather)
                prepared.launch(
                    *external_arguments, *dynamic_descriptors,
                    stream=(gather if stream_index == 1 else caller).cuda_stream)
            return
        for prepared in self._prepared:
            prepared.launch(
                *external_arguments,
                *dynamic_descriptors,
                stream=stream,
            )

    def _can_capture_backend(self) -> bool:
        return PreparedKernel.launch is _BASE_PREPARED_LAUNCH

    def _has_readonly_device_layout(self) -> bool:
        return self.codegen.get("triton_readonly_device_layout") is not None

    def _transform_readonly_pool(self, pool):
        return _triton_readonly_device_pool(pool, self.codegen, self.ir_module)


def create_triton_tir_runtime(artifact, manifest, ir_module, kernel, *, hal=None, package_descriptor=None):
    from flagmega.runtime.entries.entry_adapters import tir_runtime_type

    adapter = tir_runtime_type(ir_module)
    if hal is None and package_descriptor is None:
        return adapter(artifact, manifest, ir_module, kernel)
    return adapter(artifact, manifest, ir_module, kernel, hal=hal, package_descriptor=package_descriptor)
