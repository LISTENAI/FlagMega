# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native C++ call-graph execution and resource ownership."""

from __future__ import annotations

import ctypes as ctypes
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.backends.cpp.library import _CppPackageLibrary
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime


def _cuda_device_guard(torch, device):
    """Enter a CUDA device context only for a CUDA device.

    The CPU target reuses this adapter with a host device; its launch is a
    plain library call and has no CUDA context to select.
    """
    if torch.device(device).type == "cuda":
        return torch.cuda.device(device)
    return nullcontext()


def _cpu_host_isa() -> frozenset[str] | None:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return None
    features: set[str] = set()
    for line in cpuinfo.splitlines():
        name, separator, value = line.partition(":")
        if separator and name.strip().lower() == "features":
            features.update(value.split())
    return frozenset(features)


def _validate_cpu_execution_contract(codegen) -> None:
    contract = codegen.get("cpu_execution") if isinstance(codegen, Mapping) else None
    if not isinstance(contract, Mapping):
        raise RuntimeContractError(
            "CPU Artifact has no execution/ISA contract; rebuild it with the current backend."
        )
    from flagmega.abi.native.cpu_policy import (
        CPU_WORKER_EXECUTION_POLICY,
        validate_cpu_execution_policy,
        validate_weight_quantization_contract,
    )
    policy = contract.get("execution_policy")
    try:
        _, worker_count = validate_cpu_execution_policy(policy, contract.get("worker_count"))
    except (TypeError, ValueError) as error:
        raise RuntimeContractError(str(error)) from error
    try:
        quantization = validate_weight_quantization_contract(contract.get("weight_quantization"), policy)
    except ValueError as error:
        raise RuntimeContractError(str(error)) from error
    if quantization != contract.get("weight_quantization"):
        raise RuntimeContractError(
            "CPU Artifact weight quantization is inconsistent with its execution policy."
        )
    if contract.get("worker_count") not in (None, worker_count):
        raise RuntimeContractError(
            "CPU Artifact worker_count is inconsistent with its execution policy."
        )
    if policy == CPU_WORKER_EXECUTION_POLICY and contract.get("worker_count") != worker_count:
        raise RuntimeContractError("CPU worker Artifact requires an explicit worker_count.")
    if contract.get("target_architecture") != "aarch64":
        raise RuntimeContractError("CPU Artifact target architecture must be aarch64.")
    required_isa = contract.get("required_isa")
    if not isinstance(required_isa, (list, tuple)) or any(
        not isinstance(feature, str) for feature in required_isa
    ):
        raise RuntimeContractError("CPU Artifact has an invalid ISA requirement list.")
    if required_isa:
        host_isa = _cpu_host_isa()
        missing = set(required_isa) if host_isa is None else set(required_isa) - host_isa
        if missing:
            raise RuntimeContractError(
                "CPU Artifact requires unsupported or undetectable host ISA features: "
                + ", ".join(sorted(missing))
            )


@contextmanager
def _cpp_program_stream(torch, device, stream):
    """Select the launch stream for capture inspection, then restore the caller.

    ExternalStream wraps an existing handle without allocating a CUDA stream.
    Handle zero needs the existing default stream, not an ExternalStream
    constructor (which may interpret zero as a request for a new stream).
    """
    with torch.cuda.device(device):
        current = torch.cuda.current_stream(device)
        selected = current
        if stream is not None:
            stream_device = getattr(stream, 'device', None)
            if stream_device is not None and torch.device(stream_device) != current.device:
                raise RuntimeContractError('Native program stream belongs to another device.')
            handle = int(getattr(stream, 'cuda_stream', stream))
            if handle != int(current.cuda_stream):
                selected = (torch.cuda.default_stream(device) if handle == 0 else
                            torch.cuda.ExternalStream(handle, device=device))
        with torch.cuda.stream(selected):
            yield selected


class CppCallGraphRuntime(BaseCallGraphRuntime):
    """Bind, admit and launch a generated native shared library."""

    def __init__(self, artifact, manifest, ir_module, kernel=None, *, hal=None, package_descriptor=None,
                 trust_verified=False):
        if kernel is not None:
            raise ArtifactError("A C++ package has no JIT kernel object; the loader must pass None.")
        super().__init__(
            artifact, manifest, ir_module, hal=hal, package_descriptor=package_descriptor,
            trust_verified=trust_verified,
        )

    def load(self, device: str = "cuda:0", *, shared_rdata=None, worker_count=None):
        if str(self.manifest.get("target") or "") == "cpu-aarch64":
            _validate_cpu_execution_contract(self.codegen)
        if worker_count is not None:
            self._requested_worker_count = worker_count
        result = super().load(device, shared_rdata=shared_rdata)
        if worker_count is not None:
            self._cpp_library()
        return result

    def _has_readonly_device_layout(self) -> bool:
        return self.codegen.get("readonly_device_layout") is not None

    def _transform_readonly_pool(self, pool):
        contract = self.codegen.get("readonly_device_layout")
        if contract is not None:
            from flagmega.abi.memory.readonly_layout import apply_cpp_readonly_layout
            return apply_cpp_readonly_layout(pool, contract, self.ir_module)
        return pool

    def _cpp_library(self) -> _CppPackageLibrary:
        library = getattr(self, "_library_handle", None)
        if library is None:
            name = self.codegen.get("library")
            if not isinstance(name, str) or not name:
                raise ArtifactError(
                    "C++ artifact codegen descriptor names no built library."
                )
            if self.codegen.get('cpp_programs') is not None:
                from flagmega.runtime.programs.cpp_programs import CppProgramLibrary, verified_cpp_programs
                if "sections" in self.manifest:
                    programs = verified_cpp_programs(self.codegen, self.ir_module, package=self.package_descriptor)
                    sections = {v['name']: v for v in self.manifest['sections']}
                    library_sha256 = sections['codegen.library']['sha256']
                    source_path = resolve_artifact_path(Path(self.artifact), self.codegen['source'])
                else:
                    programs = self.codegen['cpp_programs']
                    files = self.manifest.get('files') or {}
                    file_entry = files.get(name) if isinstance(files, Mapping) else None
                    library_sha256 = (
                        file_entry.get('sha256')
                        if isinstance(file_entry, Mapping)
                        else self.codegen.get('library_sha256')
                    )
                    source_path = None
                library = CppProgramLibrary(resolve_artifact_path(Path(self.artifact), name), programs,
                    library_sha256=library_sha256,
                    source_path=source_path,
                    source_sha256=self.codegen.get('source_sha256'), profile=self.codegen.get('program_profile'),
                    counter_epoch_plan=self.codegen.get('cpp_counter_epoch_plan'))
                self._library_handle = library
                return library
            library = _CppPackageLibrary(
                resolve_artifact_path(Path(self.artifact), name),
                expected_arguments=len(self.runtime_binding["signature"]),
                abi_version=int(self.codegen.get("launch_abi_version", 1)),
                resource_admission=self.codegen.get("launch_admission") == "cuda-occupancy-cooperative/v1",
                operator_profile=self.codegen.get("operator_profile"),
                runtime_dim_count=len(self._runtime_dim_names),
                execution_contract=self.codegen.get("cpu_execution"),
                worker_count=getattr(self, "_requested_worker_count", None),
            )
            self._library_handle = library
        return library

    def _prepare_backend(self, external_arguments: tuple[object, ...]) -> None:
        """Validate arguments and bind the library; nothing is JIT-compiled.

        NVIDIA queries the compiled function and occupancy before preparation
        and again before launch. COREX retains its software SM-count bound.
        """

        if self.codegen.get('cpp_programs') is not None:
            return self._prepare_cpp_programs(external_arguments)
        self._require_loaded()
        self._validate_external_arguments(external_arguments)
        import torch
        with _cuda_device_guard(torch, self._device):
            self._cpp_resource_report = self._cpp_library().validate_resources()
            contract = self.codegen.get("launch_scratch")
            if contract is not None and getattr(self, "_cpp_scratch", None) is None:
                if (not isinstance(contract, Mapping) or contract.get("kind") != "grid-barrier-counters/v1"
                        or contract.get("dtype") != "int32" or contract.get("reset") != "per-launch-stream"
                        or type(contract.get("count")) is not int or contract["count"] <= 0
                        or type(contract.get("nbytes")) is not int or contract["nbytes"] % 4 != 0
                        or contract["nbytes"] < 4 * contract["count"]
                        or contract["count"] != self.codegen.get("grid_barrier_counter_slots")):
                    raise ArtifactError("C++ launch scratch does not match its barrier counter contract.")
                self._cpp_scratch = torch.empty((contract["nbytes"] // 4,), dtype=torch.int32, device=self._device)
                self._cpp_scratch_stream = None
            if self._cpp_resource_report is not None:
                self._cpp_resource_report.update(
                    grid=list(self.codegen["grid"]), block_threads=self.codegen["block_threads"],
                    cooperative_grid=bool(self.codegen.get("distributed_entry")),
                    launch_scratch_bytes=0 if contract is None else contract["nbytes"],
                )
        profile = self.codegen.get("operator_profile")
        if profile is not None:
            from flagmega.runtime.profiling.operator_profile import ProfileSession
            self._operator_profile_session = ProfileSession(
                profile, grid=self.codegen["grid"], block_threads=self.codegen["block_threads"])
            self._operator_profile_trace = torch.empty((profile["trace_nbytes"] // 8,),
                dtype=torch.uint64, device=self._device)
            with torch.cuda.device(self._device):
                self._operator_profile_device_identity=self._cpp_library().profile_device_identity()
                self._operator_profile_events=[]
                try:
                    for _ in range(3):
                        self._operator_profile_events.append(self._cpp_library().profile_event_create())
                except BaseException:
                    for event in self._operator_profile_events:
                        self._cpp_library().profile_event_destroy(event)
                    self._operator_profile_events=[]
                    raise
                self._operator_clock_output=torch.empty((4,),dtype=torch.uint64,device=self._device)
                self._operator_clock_state={'known_complete':True,'pending':False,'raw':None,'error':None}
        self._prepared = ()
        self.prepare_count += 1
        self._mark_prepared()

    def _can_capture_backend(self) -> bool:
        # Managed program frames have their own graph lifetime protocol.
        return (getattr(self, "_fixed_graph_stream", None) is not None and not self._runtime_dim_names
                and self.codegen.get("cpp_programs") is None and self.codegen.get("operator_profile") is None)

    def _launch_external(self, external_arguments, *, stream=None, capture_graph=True):
        if (capture_graph and self._can_capture_backend()
                and self._replay_step_graph(external_arguments, stream)):
            return
        self._launch_prepared(external_arguments, stream=stream)

    @property
    def resource_report(self):
        return getattr(self, "_cpp_resource_report", None)

    def _launch_prepared(
        self, external_arguments: tuple[object, ...], *, stream=None, dynamic_descriptors=()
    ) -> None:
        self._require_prepared()
        if self.codegen.get('cpp_programs') is not None:
            return self._launch_cpp_programs(external_arguments, stream=stream)
        if self.codegen.get("operator_profile") is not None:
            sink = getattr(self, "_operator_profile_sink", None)
            if not callable(sink) or getattr(self, "_operator_profile_sink_failed", False):
                raise RuntimeContractError(
                    "Diagnostic artifact requires an explicit healthy eager token sink; graph profiling unsupported."
                )
            epoch, raw = self.launch_profiled(external_arguments, stream=stream)
            try:
                ack=sink(epoch, raw)  # Binary+index persistence before buffer reuse.
                self._operator_profile_session.consume(epoch,ack)
            except BaseException as error:
                self._operator_profile_sink_failed = True
                self._operator_profile_session.fail(error,raw=raw,stage='durable_sink',failure_sink=getattr(self,'_operator_profile_failure_sink',None))
                raise
            return
        dims = self._validate_external_arguments(external_arguments)
        pool_arguments = tuple(
            self._pool_values[str(pool["name"])]
            for pool in self.runtime_binding["pools"]
        )
        if stream is None:
            import torch

            if torch.device(self._device).type == "cuda":
                stream = torch.cuda.current_stream(self._device).cuda_stream
            else:
                # The CPU target's launch ignores the stream handle entirely.
                stream = 0
        else:
            stream = getattr(stream, "cuda_stream", stream)
        scratch = getattr(self, "_cpp_scratch", None)
        if scratch is not None:
            previous = self._cpp_scratch_stream
            if previous is not None and previous != int(stream):
                raise RuntimeContractError("A C++ runtime with launch scratch is bound to its first CUDA stream; "
                                           "prepare another runtime instance for a different or concurrent stream.")
            self._cpp_scratch_stream = int(stream)
        import torch
        with _cuda_device_guard(torch, self._device):
            options = {}
            if dims:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeContractError("Native runtime dimensions require an eager launch.")
                options["runtime_dims"] = tuple(dims[symbol] for symbol in self._runtime_dim_names)
            self._cpp_library().launch(
                tuple(_device_pointer(value) for value in (*external_arguments, *pool_arguments)),
                int(stream), scratch=0 if scratch is None else _device_pointer(scratch), **options,
            )

    def _cpp_program_roots(self, external_arguments):
        dims = self._validate_external_arguments(external_arguments)
        return (*external_arguments, *(self._pool_values[p["name"]] for p in self.runtime_binding["pools"]),
                *(dims[symbol] for symbol in self._runtime_dim_names))

    def _prepare_cpp_programs(self, external_arguments):
        import torch

        from flagmega.runtime.programs.cpp_programs import CppCounterEpochFrame, CppProgramFrame
        self._require_loaded()
        roots = self._cpp_program_roots(external_arguments)
        old = getattr(self, '_cpp_program_frame', None)
        if old is not None:
            old.require_releasable()
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError('Native program preparation is forbidden during capture.')
            if isinstance(old, CppCounterEpochFrame):
                old.release()
            library = self._cpp_library()
            device = torch.cuda.current_device()
            self._cpp_resource_report = library.prepare(device=device)
            size = max((e['scratch_nbytes'] for e in library.manifest['entries']), default=0)
            self._cpp_scratch = torch.zeros((size,), dtype=torch.uint8, device=self._device) if size else None
            if library.counter_epoch_plan is not None:
                self._cpp_program_frame = CppCounterEpochFrame(library, roots, device=device,
                    scratch=self._cpp_scratch.data_ptr(), scratch_bytes=size,
                    keepalive=(self, self._cpp_scratch, *self._pool_values.values()))
            else:
                self._cpp_program_frame = CppProgramFrame(library, roots, device=device,
                    scratch=self._cpp_scratch.data_ptr() if size else 0, scratch_bytes=size)
            if library.profile is not None:
                trace_bytes = library.profile['trace_nbytes']
                self._cpp_program_trace = torch.empty((trace_bytes // 8,), dtype=torch.uint64, device=self._device)
                self._cpp_program_frame.configure_trace(self._cpp_program_trace.data_ptr(), trace_bytes)
        self._prepared = ()
        self.prepare_count += 1
        self._mark_prepared()

    def _launch_cpp_programs(self, external_arguments, *, stream=None):
        import torch
        roots = self._cpp_program_roots(external_arguments)
        with _cpp_program_stream(torch, self._device, stream) as selected:
            frame = self._cpp_program_frame
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and self._runtime_dim_names:
                raise RuntimeContractError("Native runtime dimensions require an eager launch.")
            if frame.library.counter_epoch_plan is not None:
                frame.submit(roots, selected, capturing=capturing)
            else:
                if capturing and getattr(self, "_capturing_managed_step_graph", False):
                    frame = type(frame)(frame.library, roots, device=frame.device,
                        scratch=frame.scratch, scratch_bytes=frame.scratch_bytes)
                    self._cpp_captured_frame = frame
                frame.bind(roots)
                frame.enqueue(int(selected.cuda_stream), capturing=capturing)

    def capture_cpp_programs(self, external_arguments, *, stream=None, before=None, after=None, keepalive=()):
        """Capture the complete normal plan and return its managed replay owner.

        Raw torch.cuda.graph around a counter-epoch launch is rejected. Update
        captured tensor contents in place and use this returned wrapper only.
        before/after retain original same-graph input updates and GPU feedback;
        keepalive must contain their additional tensor roots.
        """
        self._require_prepared()
        import torch
        frame = self._cpp_program_frame
        if self._runtime_dim_names:
            raise RuntimeContractError("Native runtime dimensions require an eager launch.")
        if frame.library.counter_epoch_plan is None:
            raise RuntimeContractError('Managed counter epoch capture requires an explicit normal plan.')
        self._validate_external_arguments(external_arguments)
        with _cpp_program_stream(torch, self._device, stream) as selected:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError('Nested counter epoch graph capture is unsupported.')
            roots = (*external_arguments, *(self._pool_values[str(p['name'])] for p in self.runtime_binding['pools']))
            return frame.capture(roots, selected, torch, before=before, after=after, keepalive=keepalive)

    def retire_cpp_program_graphs(self):
        """Actually retire owned graphs, including a failed capture quarantine."""
        import torch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeContractError('Graph retirement requires execution outside capture.')
        frame = self._cpp_program_frame
        if frame.library.counter_epoch_plan is None:
            raise RuntimeContractError('No managed counter epoch graph owner.')
        frame.retire_graphs()

    def enqueue_cpp_program_trace(self, external_arguments, *, stream, epoch):
        """Enqueue into preallocated ranges; collection is a separate completion boundary."""
        self._require_prepared()
        import torch
        roots = self._cpp_program_roots(external_arguments)
        with _cpp_program_stream(torch, self._device, stream) as selected:
            frame = self._cpp_program_frame
            frame.bind(roots)
            frame.enqueue(
                int(selected.cuda_stream), capturing=torch.cuda.is_current_stream_capturing(), trace_epoch=epoch
            )

    def collect_cpp_program_trace(self, stream, *, epoch):
        import struct

        import torch

        from flagmega.abi.native.program_profile import validate_observation
        frame = self._cpp_program_frame
        if (
            torch.cuda.is_current_stream_capturing()
            or not frame.trace_pending
            or int(stream.cuda_stream) != frame.stream
        ):
            raise RuntimeContractError("Trace collection requires its owned stream outside capture.")
        stream.synchronize()
        raw = self._cpp_program_trace.view(torch.uint8).cpu().numpy().tobytes()
        profile = self._cpp_library().profile
        observations = []
        for scope in profile['ranges']:
            count, dropped = struct.unpack_from('<QQ', raw, scope['offset'])
            records = []
            for index in range(min(count, scope['capacity'])):
                values = struct.unpack_from('<QQIIII', raw, scope['offset'] + 16 + index * 32)
                record = dict(zip(('tick','epoch','entry_id','invocation','warp','event'),values, strict=True))
                if record['epoch'] != epoch:
                    raise RuntimeContractError('Trace contains a different capture epoch.')
                records.append(record)
            validate_observation(profile, scope, count=count, dropped=dropped,
                observed_warps=[r['warp'] for r in records], grid=scope['grid'], records=records)
            observations.append(dict(scope=scope, count=count, dropped=dropped, records=records))
        # Preserve cells until the caller durably consumes this exact raw capture.
        self._cpp_trace_observation = dict(epoch=epoch, raw=raw, observations=observations,
            source_library_plan_identity=self._cpp_library().identity, resources=self._cpp_resource_report,
            profile=profile, timing_eligible=False)
        return self._cpp_trace_observation

    def acknowledge_cpp_program_trace(self, epoch, durable_pin):
        import hashlib
        observation = getattr(self, '_cpp_trace_observation', None)
        raw = Path(durable_pin['path']).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if (observation is None or observation['epoch'] != epoch or raw != observation['raw'] or
                digest != durable_pin['sha256'] or len(raw) != durable_pin['nbytes']):
            raise RuntimeContractError('Trace acknowledgement does not bind the durably retained capture.')
        self._cpp_program_frame.trace_pending = False
        self._cpp_trace_observation = None

    def complete_cpp_programs(self, stream, *, graph_released=False):
        """Retire a native frame after its owned stream and graph lifetime."""
        import torch
        frame = self._cpp_program_frame
        if (
            torch.cuda.is_current_stream_capturing()
            or not hasattr(stream, "synchronize")
            or int(stream.cuda_stream) != frame.stream
        ):
            raise RuntimeContractError("Native completion requires its owned stream outside capture.")
        if frame.library.counter_epoch_plan is not None:
            if graph_released:
                raise RuntimeContractError('A boolean cannot certify graph retirement; close its owned wrapper.')
            frame.synchronize()
        else:
            frame.complete(stream.synchronize, graph_released=graph_released)

    @property
    def profile_identity(self):
        from flagmega.runtime.profiling.operator_profile import loaded_identity

        return {
            **loaded_identity(self.artifact, self.manifest, self._cpp_library().path),
            **self._operator_profile_device_identity,
        }

    @property
    def profile_event_observation(self):
        import copy
        return copy.deepcopy(getattr(self,'_operator_profile_event_observation',None))

    @property
    def profile_failure(self):
        session=getattr(self,'_operator_profile_session',None)
        return None if session is None else session.failure

    def attach_profile_sink(self, sink, *, failure_sink=None, stream_id=None):
        if self.codegen.get("operator_profile") is None or not callable(sink):
            raise RuntimeContractError("Profile sink requires a diagnostic artifact and callable collector.")
        if getattr(self, "_operator_profile_sink", None) is not None:
            raise RuntimeContractError("Profile sink is immutable; use a new prepared runtime.")
        if failure_sink is not None and not callable(failure_sink):
            raise RuntimeContractError('Failure sink must be callable.')
        self._operator_profile_sink = sink
        self._operator_profile_failure_sink = failure_sink
        self._operator_profile_expected_stream=stream_id
        self._operator_profile_sink_failed = False

    def acknowledge_profile(self, epoch, durable_index_pin):
        self._operator_profile_session.consume(epoch,durable_index_pin)

    def launch_profiled(self, external_arguments, *, stream=None):
        """One explicit eager token launch; returns complete raw bytes after stream completion.

        The caller must persist this token before the next launch. No graph path,
        timing eligibility or independent aggregation receipt is provided here.
        """
        self._require_prepared()
        self._validate_external_arguments(external_arguments)
        if self.codegen.get("operator_profile") is None:
            raise RuntimeContractError("Ordinary artifact has no diagnostic trace ABI.")
        if getattr(self,'_operator_clock_state',{}).get('pending'):
            raise RuntimeContractError('Clock observation not durably consumed; no model enqueue.')
        import torch
        with torch.cuda.device(self._device):
            stream = torch.cuda.current_stream(self._device) if stream is None else stream
            if not hasattr(stream, "synchronize") or not hasattr(stream, "cuda_stream"):
                raise RuntimeContractError("Diagnostic collection requires an owned CUDA stream object.")
            trace = self._operator_profile_trace
            session = self._operator_profile_session
            if str(stream.device)!=str(torch.device(self._device)):
                raise RuntimeContractError('Diagnostic stream belongs to another device.')
            expected=getattr(self,'_operator_profile_expected_stream',None)
            if expected is not None and expected!=int(stream.cuda_stream):
                raise RuntimeContractError('Capture archive belongs to another stream.')
            epoch = session.reserve(int(stream.cuda_stream), pointer=trace.data_ptr(),
                capacity=trace.numel()*trace.element_size(), capturing=torch.cuda.is_current_stream_capturing())
            pools = tuple(self._pool_values[str(p["name"])] for p in self.runtime_binding["pools"])
            scratch = getattr(self, "_cpp_scratch", None)
            if str(stream.device)!=str(torch.device(self._device)):
                raise RuntimeContractError('Diagnostic stream belongs to another device.')
            events=self._operator_profile_events
            def enqueue():
                self._cpp_library().launch_profile(
                    tuple(_device_pointer(v) for v in (*external_arguments,*pools)),int(stream.cuda_stream),
                    scratch=0 if scratch is None else scratch.data_ptr(),trace=trace.data_ptr(),
                    capacity=trace.numel()*trace.element_size(),epoch=epoch,events=events)
            raw=session.capture(enqueue,stream.synchronize,lambda: trace.view(torch.uint8).cpu().numpy().tobytes(),
                                failure_sink=getattr(self,'_operator_profile_failure_sink',None))
            try:
                lib=self._cpp_library()
                self._operator_profile_event_observation={'event_launch_abi':'flagmega_launch_profile_events/v1',
                    'epoch':str(epoch),'stream':str(stream.cuda_stream),'device':str(self._device),'event_status':0,
                    'reset_inclusive_ms':lib.profile_event_elapsed(events[0],events[2]),
                    'kernel_only_ms':lib.profile_event_elapsed(events[1],events[2]),
                    'reset_ms':lib.profile_event_elapsed(events[0],events[1]),'accepted_timing_eligible':False}
            except BaseException as error:
                session.fail(error,raw=raw,stage='event_elapsed',failure_sink=getattr(self,'_operator_profile_failure_sink',None))
                raise
            return epoch,raw

    def calibrate_profile_clock(self,iterations,seed,epoch,*,stream,failure_sink=None):
        """Normal auxiliary kernel, owned events; returns raw observation, never a passed receipt."""
        self._require_prepared()
        from flagmega.runtime.profiling.profile_clock import LADDER

        if (
            iterations not in LADDER
            or type(seed) is not int
            or not 0 <= seed < (1 << 32)
            or type(epoch) is not int
            or not 0 < epoch < (1 << 64)
        ):
            raise RuntimeContractError('Bounded clock controls required.')
        import torch
        with torch.cuda.device(self._device):
            if not hasattr(stream,'synchronize') or str(stream.device)!=str(torch.device(self._device)):
                raise RuntimeContractError('Owned same-device stream required.')
            if self._operator_profile_session.pending or self._operator_profile_session.poisoned:
                raise RuntimeContractError('Model trace still pending/poisoned.')
            state=self._operator_clock_state
            if state['pending']:
                raise RuntimeContractError('Clock resources pending/quarantined.')
            out=self._operator_clock_output
            events=self._operator_profile_events
            lib=self._cpp_library()
            state.update(pending=True,known_complete=False,raw=None,error=None)
            try:
                status=lib._library.flagmega_profile_clock_calibrate(out.data_ptr(),32,epoch,iterations,seed,int(stream.cuda_stream),events[0],events[1])
                if status:
                    raise RuntimeContractError(f'Clock enqueue failed {status}.')
                stream.synchronize()
                state['known_complete']=True
                raw=out.view(torch.uint8).cpu().numpy().tobytes()
                state['raw']=raw
                import struct
                start,end,observed_epoch,check=struct.unpack('<QQQQ',raw)
                if observed_epoch!=epoch or end<=start:
                    raise RuntimeContractError('Clock output epoch/order failed.')
                observation={'iterations':iterations,'seed':seed,'epoch':str(epoch),'start_tick':str(start),'end_tick':str(end),'checksum':str(check),
                    'event_elapsed_ms':lib.profile_event_elapsed(events[0],events[1]),'event_status':0,'identity':self.profile_identity,'raw':raw}
                state['epoch']=epoch
                state['observation']={k:v for k,v in observation.items() if k!='raw'}
                return observation
            except BaseException as error:
                state['error']=error
                if not state['known_complete']:
                    try:
                        stream.synchronize()
                        state['known_complete']=True
                    except BaseException as sync_error:
                        if hasattr(error,'add_note'):
                            error.add_note('Clock completion unknown: '+str(sync_error))
                if state['known_complete'] and state['raw'] is None:
                    with suppress(BaseException):
                        state['raw']=out.view(torch.uint8).cpu().numpy().tobytes()
                if callable(failure_sink):
                    try:
                        state['failure_receipt']=failure_sink(epoch,state['raw'],error,dict(state))
                    except BaseException as archive_error:
                        if hasattr(error,'add_note'):
                            error.add_note('Clock failure archival failed: '+str(archive_error))
                raise

    def acknowledge_clock(self,epoch,durable_pin):
        """Release calibration cells only after the exact observation is persisted."""
        import hashlib
        import json
        state=self._operator_clock_state
        if not state['pending'] or not state['known_complete'] or state.get('epoch')!=epoch:
            raise RuntimeContractError('No completed matching clock observation.')
        p=Path(durable_pin['path'])
        data=p.read_bytes()
        if len(data)!=durable_pin['nbytes'] or hashlib.sha256(data).hexdigest()!=durable_pin['sha256']:
            raise RuntimeContractError('Clock persistence pin drift.')
        observation=json.loads(data)
        if (
            observation.get("schema") != "flagmega.profile-clock-observation/v1"
            or observation.get("epoch") != str(epoch)
            or observation.get("raw_sha256") != hashlib.sha256(state["raw"]).hexdigest()
        ):
            raise RuntimeContractError('Wrong archived clock cells.')
        if state.get('error') is not None:
            raise RuntimeContractError('Failed calibration cannot acknowledge success.')
        for key,value in state['observation'].items():
            if observation.get(key)!=value:
                raise RuntimeContractError('Persisted clock observation differs '+key)
        state['pending']=False

    def close(self, *, synchronize=True):
        frame = getattr(self, '_cpp_program_frame', None)
        if frame is not None and frame.pending and synchronize:
            import torch
            if torch.cuda.is_current_stream_capturing() or frame.captured:
                raise RuntimeContractError('Complete and release the owned graph before closing its native frame.')
            if frame.library.counter_epoch_plan is not None:
                frame.synchronize()
            else:
                frame.complete(lambda: torch.cuda.synchronize(torch.device(self._device)))
            synchronize = False
        return super().close(synchronize=synchronize)

    def _release_backend(self) -> None:
        frame = getattr(self, '_cpp_program_frame', None)
        if frame is not None:
            frame.require_releasable()
            if frame.library.counter_epoch_plan is not None:
                frame.release()
        session=getattr(self,'_operator_profile_session',None)
        clock=getattr(self,'_operator_clock_state',None)
        if session is not None and not session.safe_release:
            raise RuntimeContractError(
                "Pending/failed diagnostic resources quarantined; archive/owned stream completion required before "
                "release."
            )
        if clock and clock["pending"]:
            raise RuntimeContractError(
                "Clock resources quarantined after failure; owned child completion/archive required."
            )
        for event in getattr(self, "_operator_profile_events", []):
            self._cpp_library().profile_event_destroy(event)
        self._operator_profile_events=[]
        self._cpp_program_frame = None
        self._cpp_program_trace = None
        self._cpp_trace_observation = None
        self._operator_profile_sink = None
        self._operator_profile_sink_failed = False
        self._operator_profile_trace = None
        self._operator_profile_session = None
        self._cpp_scratch = None
        self._cpp_resource_report = None
        self._cpp_scratch_stream = None
        self._library_handle = None


def _device_pointer(value: object) -> int:
    pointer = getattr(value, "data_ptr", None)
    if pointer is None:
        raise RuntimeContractError(
            "A C++ package launch argument must be a device tensor; got "
            f"{type(value).__name__}."
        )
    return int(pointer())



def create_cpp_tir_runtime(artifact, manifest, ir_module, kernel=None, *, hal=None, package_descriptor=None,
                           trust_verified=False):
    from flagmega.runtime.entries.entry_selection import entry_interface

    interface = entry_interface(ir_module)
    adapter = CppCallGraphRuntime if interface is None else _CPP_ADAPTERS.get(interface)
    if adapter is None:
        name = interface.__name__.removesuffix("Entry")
        adapter = type(f"GeneratedCppTir{name}Module", (interface, CppCallGraphRuntime), {})
        _CPP_ADAPTERS[interface] = adapter
    options = {"hal": hal, "package_descriptor": package_descriptor}
    if trust_verified:
        options["trust_verified"] = True
    return adapter(artifact, manifest, ir_module, kernel, **options)


_CPP_ADAPTERS: dict[type, type] = {}
