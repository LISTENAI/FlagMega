# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bindings to the native single-entry library ABI."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from pathlib import Path

from flagmega.errors import ArtifactError, RuntimeContractError


class _CppPackageLibrary:
    """One loaded generated library and its validated C entry points."""

    def __init__(self, path: Path, *, expected_arguments: int, abi_version: int = 1,
                 resource_admission: bool = False, operator_profile: Mapping | None = None,
                 runtime_dim_count: int = 0, execution_contract: Mapping | None = None,
                 worker_count: int | None = None) -> None:
        self.path = path
        try:
            self._library = ctypes.CDLL(str(path))
        except OSError as error:
            raise ArtifactError(
                f"Cannot load generated C++ package {path}: {error}."
            ) from error
        launch = "flagmega_launch_dynamic" if runtime_dim_count else "flagmega_launch"
        launch_args = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
        if abi_version == 2:
            launch_args += (ctypes.c_void_p,)
        if runtime_dim_count:
            launch_args += (ctypes.POINTER(ctypes.c_int64),)
        for name, restype, argtypes in (
            (launch, ctypes.c_int, launch_args),
            ("flagmega_argument_count", ctypes.c_int, ()),
            ("flagmega_abi_version", ctypes.c_int, ()),
        ):
            try:
                symbol = getattr(self._library, name)
            except AttributeError as error:
                raise ArtifactError(
                    f"Generated C++ package {path} has no {name!r}; it was not "
                    "built from a FlagMega C++ package source."
                ) from error
            symbol.restype = restype
            symbol.argtypes = list(argtypes)
        from flagmega.abi.native.program_abi import CPP_RENDERER_VERSION

        abi = int(self._library.flagmega_abi_version())
        if abi_version not in {1, 2} or abi != abi_version:
            raise ArtifactError(
                f"Generated C++ package {path} declares launch ABI version "
                f"{abi}; this runtime ({CPP_RENDERER_VERSION}) speaks version "
                f"{abi_version}. Recompile the artifact."
            )
        count = int(self._library.flagmega_argument_count())
        if count != expected_arguments:
            raise ArtifactError(
                f"Generated C++ package {path} takes {count} argument(s) but "
                f"the artifact's runtime binding has {expected_arguments}. The "
                "library and the manifest are out of sync."
            )
        self._launch = getattr(self._library, launch)
        self._runtime_dim_count = runtime_dim_count
        self.argument_count = count
        self.abi_version = abi
        self._bind_execution_contract(execution_contract, worker_count)
        self.weight_quantization = None
        if execution_contract is not None:
            self.weight_quantization = self._read_weight_quantization(
                execution_contract.get("weight_quantization")
            )
        self._resource_info = None
        if resource_admission:
            try:
                self._resource_info = self._library.flagmega_resource_info
            except AttributeError as error:
                raise ArtifactError(f"C++ package {path} has no compiled launch admission entry point.") from error
            self._resource_info.restype = ctypes.c_int
            self._resource_info.argtypes = [ctypes.POINTER(ctypes.c_int)]

        self._launch_profile = None
        if operator_profile is not None:
            from flagmega.runtime.profiling.operator_profile import ProfileSession
            ProfileSession(operator_profile)
            try:
                self._launch_profile = self._library.flagmega_launch_profile
            except AttributeError as error:
                raise ArtifactError("Diagnostic library missing flagmega_launch_profile.") from error
            self._launch_profile.restype = ctypes.c_int
            self._launch_profile.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]

            for name, types in (
                ("flagmega_launch_profile_events", self._launch_profile.argtypes + [ctypes.c_void_p] * 3),
                ("flagmega_profile_device_info", [ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_int)]),
                ("flagmega_profile_event_create", [ctypes.POINTER(ctypes.c_void_p)]),
                ("flagmega_profile_event_destroy", [ctypes.c_void_p]),
                ("flagmega_profile_event_elapsed", [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]),
                (
                    "flagmega_profile_clock_calibrate",
                    [
                        ctypes.c_void_p,
                        ctypes.c_ulonglong,
                        ctypes.c_ulonglong,
                        ctypes.c_uint,
                        ctypes.c_uint,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                    ],
                ),
                ("flagmega_profile_clock_resource_info", [ctypes.POINTER(ctypes.c_int)]),
            ):
                try:
                    entry=getattr(self._library,name)
                except AttributeError as error:
                    raise ArtifactError('Missing normal diagnostic export '+name) from error
                entry.argtypes=types
                entry.restype=ctypes.c_int

    def _bind_execution_contract(self, execution_contract, worker_count):
        self.execution_policy = None
        self.worker_count = None
        self.selected_worker_count = None
        if execution_contract is None:
            if worker_count is not None:
                raise ArtifactError("worker_count requires a CPU Artifact execution contract.")
            return
        expected_policy = str(execution_contract.get("execution_policy"))
        expected_workers = int(execution_contract.get("worker_count", 0))
        try:
            policy_symbol = self._library.flagmega_execution_policy
            worker_symbol = self._library.flagmega_worker_count
        except AttributeError as error:
            if expected_policy == "cpu-worker/v1":
                raise ArtifactError(
                    f"CPU worker package {self.path} has no execution-policy exports; "
                    "recompile the artifact."
                ) from error
        else:
            policy_symbol.restype = ctypes.c_char_p
            policy_symbol.argtypes = []
            worker_symbol.restype = ctypes.c_int
            worker_symbol.argtypes = []
            actual_policy = policy_symbol().decode("utf-8")
            actual_workers = int(worker_symbol())
            if actual_policy != expected_policy or actual_workers != expected_workers:
                raise ArtifactError(
                    f"Generated C++ package {self.path} declares execution policy "
                    f"{actual_policy!r} with {actual_workers} worker(s), but the "
                    f"artifact requires {expected_policy!r} with {expected_workers}."
                )
            self.execution_policy = actual_policy
            self.worker_count = actual_workers
            self.selected_worker_count = actual_workers
            if worker_count is not None:
                if actual_policy != "cpu-worker/v1":
                    raise ArtifactError("worker_count requires a cpu-worker/v1 Artifact.")
                if type(worker_count) is not int or not 1 <= worker_count <= actual_workers:
                    raise ArtifactError(
                        f"Runtime worker_count must be between 1 and the Artifact maximum "
                        f"{actual_workers}."
                    )
                try:
                    setter = self._library.flagmega_set_worker_count
                    selected = self._library.flagmega_selected_worker_count
                except AttributeError as error:
                    raise ArtifactError(
                        "This CPU worker Artifact has no runtime worker configuration; "
                        "recompile it with the current backend."
                    ) from error
                setter.restype = selected.restype = ctypes.c_int
                setter.argtypes = [ctypes.c_int]
                selected.argtypes = []
                if int(setter(worker_count)) != 0:
                    raise ArtifactError("The generated library rejected runtime worker_count.")
                self.selected_worker_count = int(selected())
                if self.selected_worker_count != worker_count:
                    raise ArtifactError("The generated library selected a different worker_count.")

    def _read_weight_quantization(self, expected) -> str | None:
        """Confirm the DSO itself decodes the weights the contract declares.

        Nothing is asked of a BF16 package, so an artifact built before this
        export existed still loads. An int8 artifact must say so: its packed
        bytes are not BF16, and a BF16 kernel reading them would produce
        plausible garbage rather than an error.
        """
        if expected is None:
            return None
        try:
            symbol = self._library.flagmega_weight_quantization
        except AttributeError as error:
            raise ArtifactError(
                f"Generated C++ package {self.path} does not declare its weight "
                "quantization; recompile the artifact."
            ) from error
        symbol.restype = ctypes.c_char_p
        symbol.argtypes = []
        actual = symbol().decode("utf-8")
        if actual != expected:
            raise ArtifactError(
                f"Generated C++ package {self.path} stores weights as {actual!r}, "
                f"but the artifact requires {expected!r}."
            )
        return actual

    def profile_device_identity(self):
        uuid=(ctypes.c_ubyte*16)()
        values=(ctypes.c_int*5)()
        status=self._library.flagmega_profile_device_info(uuid,values)
        if status:
            raise RuntimeContractError(f"Diagnostic device query failed {status}.")
        text = bytes(uuid).hex()
        text = "GPU-" + text[:8] + "-" + text[8:12] + "-" + text[12:16] + "-" + text[16:20] + "-" + text[20:]
        return {
            "device_UUID": text,
            "device_ordinal": values[0],
            "compute_capability": [values[1], values[2]],
            "SM_count": values[3],
            "driver_version": values[4],
        }

    def profile_event_create(self):
        event=ctypes.c_void_p()
        status=self._library.flagmega_profile_event_create(ctypes.byref(event))
        if status:
            raise RuntimeContractError(f'Diagnostic event create failed {status}.')
        return event

    def profile_event_destroy(self,event):
        status=self._library.flagmega_profile_event_destroy(event)
        if status:
            raise RuntimeContractError(f'Diagnostic event destroy failed {status}.')

    def profile_event_elapsed(self,start,end):
        value=ctypes.c_float()
        status=self._library.flagmega_profile_event_elapsed(start,end,ctypes.byref(value))
        if status:
            raise RuntimeContractError(f'Diagnostic event elapsed/completion failed {status}.')
        return float(value.value)

    def launch_profile(self, pointers, stream, *, scratch, trace, capacity, epoch, events=None):
        if self._launch_profile is None or len(pointers) != self.argument_count:
            raise RuntimeContractError("Profiling launch ABI does not match the diagnostic artifact.")
        array = (ctypes.c_void_p * self.argument_count)(*pointers)
        status = (self._launch_profile(array, stream, scratch, trace, capacity, epoch) if events is None else
                  self._library.flagmega_launch_profile_events(array,stream,scratch,trace,capacity,epoch,*events))
        if status:
            raise RuntimeContractError(f"Diagnostic launch error {status}; preserve pending trace.")

    def validate_resources(self) -> dict[str, object] | None:
        if self._resource_info is None:
            return None
        values = (ctypes.c_int * 6)()
        status = int(self._resource_info(values))
        if status != 0:
            raise RuntimeContractError(f"C++ compiled launch resource admission failed with CUDA error {status}.")
        return dict(
            zip(
                (
                    "available_sm_count",
                    "registers_per_thread",
                    "shared_memory_bytes",
                    "local_memory_bytes",
                    "resident_blocks_per_sm",
                    "max_threads_per_block",
                ),
                values,
                strict=True,
            )
        )

    def launch(self, pointers: tuple[int, ...], stream: int, *, scratch: int = 0, runtime_dims=()) -> None:
        if len(pointers) != self.argument_count:
            raise RuntimeContractError(
                f"Generated C++ package expects {self.argument_count} device "
                f"pointer(s), got {len(pointers)}."
            )
        array = (ctypes.c_void_p * self.argument_count)(*pointers)
        if len(runtime_dims) != self._runtime_dim_count:
            raise RuntimeContractError("Native runtime dimension count differs from the launch ABI.")
        extra = (ctypes.c_void_p(scratch),) if self.abi_version == 2 else ()
        if runtime_dims:
            extra += ((ctypes.c_int64 * self._runtime_dim_count)(*runtime_dims),)
        status = int(self._launch(array, ctypes.c_void_p(stream), *extra))
        if status != 0:
            raise RuntimeContractError(
                f"Launching the generated C++ package failed with backend "
                f"error {status}."
            )
