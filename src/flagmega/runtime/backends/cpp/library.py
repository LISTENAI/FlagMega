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
                 runtime_dim_count: int = 0) -> None:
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
