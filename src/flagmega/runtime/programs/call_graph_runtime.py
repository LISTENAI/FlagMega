# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared call-graph storage, validation, and execution lifecycle."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import RLock
from typing import NamedTuple

from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ABI,
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    runtime_dimension_arguments,
)
from flagmega.artifacts.rdata import read_rdata_index, verify_rdata
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError, RuntimeContractError
from flagmega.ir import RefType, VectorType, verify_buffer_plan
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.ir.types.dim_expr import Dimension
from flagmega.runtime.core.device_backend import device_namespace
from flagmega.runtime.core.lifecycle import RuntimeModule, RuntimeState
from flagmega.runtime.core.scalar import validate_scalar_argument
from flagmega.runtime.entries.shape_unification import evaluate_external_shape, resolve_runtime_dims
from flagmega.runtime.entries.tensor_abi import _bind_ref_buffers, _resolve_runtime_device, _runtime_chip_index, _torch
from flagmega.runtime.entries.tensor_descriptor import TensorDescriptorCache
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.base import DeviceHal
from flagmega.runtime.profiling.workspace_diagnostics import materialize_memory_pool_views, memory_pool_view_specs
from flagmega.runtime.programs.function_offsets import (
    materialize_function_offset_affine,
    materialize_function_offset_tables,
    validate_function_offset_tables,
)

# Linux libc ABI values for the ctypes residency path (_apply_rdata_memory_policy
# loads libc.so.6 directly, so it cannot reuse the mmap module's constants).
MADV_WILLNEED, MADV_HUGEPAGE = 3, 14
MAP_PRIVATE, MAP_ANONYMOUS, MAP_FIXED = 0x02, 0x20, 0x10
PROT_READ, PROT_WRITE = 0x1, 0x2


def _map_readonly_rdata(torch, path, nbytes, offset, segment_nbytes, entries=()):
    """Map one verified rdata image read-only instead of copying it into RSS.

    The digest above already streamed the file, so its pages are hot in the OS
    page cache and every process serving this artifact shares them.  The image
    must never be permuted in place: a write faults instead of corrupting it.
    """

    import mmap
    import warnings

    policy = _rdata_memory_policy_from_env()
    with open(path, "rb") as image:
        if os.fstat(image.fileno()).st_size != nbytes:
            raise ArtifactError("Readonly rdata image size does not match its index.")
        if os.environ.get("FLAGMEGA_RDATA_ANON_THP") == "1":
            mapping = _copy_rdata_to_anonymous_huge_pages(image, nbytes)
        elif any(policy.values()):
            mapping = mmap.mmap(image.fileno(), nbytes, flags=mmap.MAP_PRIVATE,
                                prot=mmap.PROT_READ | mmap.PROT_WRITE)
            _apply_rdata_memory_policy(mapping, entries, image_fd=image.fileno(), policy=policy)
        else:
            mapping = mmap.mmap(image.fileno(), nbytes, access=mmap.ACCESS_READ)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        host = torch.frombuffer(mapping, dtype=torch.uint8)
    host._readonly_mapping = mapping
    return host.narrow(0, offset, segment_nbytes)


def _copy_rdata_to_anonymous_huge_pages(image, nbytes):
    """Experimental (FLAGMEGA_RDATA_ANON_THP=1): serve rdata from 2 MiB pages.

    File mappings cannot use transparent huge pages without
    CONFIG_READ_ONLY_THP_FOR_FS, so every 4 KiB page of a multi-GiB image costs
    its own TLB walk.  This copies the already verified image into an
    anonymous MADV_HUGEPAGE mapping and drops the file's page cache so the
    image is not resident twice.  The copy is private and not shared between
    processes; the file stays the source of truth.
    """

    import mmap
    import sys
    import time

    started = time.time()
    mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        mapping.madvise(mmap.MADV_HUGEPAGE)
    view = memoryview(mapping)
    chunk = 64 << 20
    try:
        offset = 0
        while offset < nbytes:
            count = image.readinto(view[offset:min(offset + chunk, nbytes)])
            if not count:
                raise ArtifactError("Readonly rdata image ended before its indexed size.")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(image.fileno(), offset, count, os.POSIX_FADV_DONTNEED)
            offset += count
    finally:
        view.release()
    huge = None
    try:
        with open("/proc/self/smaps_rollup") as rollup:
            huge = next((line.split()[1] for line in rollup if line.startswith("AnonHugePages:")), None)
    except OSError:
        pass
    print(f"[flagmega-rdata] anonymous THP copy {nbytes / (1 << 30):.2f} GiB in {time.time() - started:.1f}s, "
          f"process AnonHugePages {huge} kB", file=sys.stderr, flush=True)
    return mapping


def _rdata_memory_policy_from_env():
    """Per-tensor rdata memory policy selected by comma-separated name substrings.

    Default empty: the image stays a plain read-only file mapping.  ``willneed``
    populates the page cache for a range, ``mlock`` pins it (needs RLIMIT_MEMLOCK
    headroom or CAP_IPC_LOCK), and ``thp`` remaps the range to anonymous 2 MiB
    pages (file mappings cannot use THP without CONFIG_READ_ONLY_THP_FOR_FS).
    """

    def split(name):
        return tuple(part.strip() for part in os.environ.get(name, "").split(",") if part.strip())

    return {
        "willneed": split("FLAGMEGA_RDATA_WILLNEED_TENSORS"),
        "mlock": split("FLAGMEGA_RDATA_MLOCK_TENSORS"),
        "thp": split("FLAGMEGA_RDATA_THP_TENSORS"),
        "exclude": split("FLAGMEGA_RDATA_EXCLUDE_TENSORS"),
    }


def _rdata_memory_actions(entries, policy):
    """Pure selection of ``(kind, buffer, offset, nbytes)`` treatments per tensor.

    A ``*`` pattern matches every tensor; ``exclude`` substrings suppress all
    treatments for a tensor (e.g. pin the whole compute set except the PLE table).
    THP supersedes WILLNEED for the same range: the range becomes anonymous and
    fully resident during the sequential copy, so a file readahead hint is moot.
    mlock is additive and may pin either a file range or the anonymous THP range.
    """

    actions = []
    exclude = policy.get("exclude", ())
    for entry in entries:
        name = str(entry.get("buffer") or entry.get("key") or "")
        if any(pattern in name for pattern in exclude):
            continue
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])

        def matches(patterns, name=name):
            return "*" in patterns or any(pattern in name for pattern in patterns)

        if matches(policy.get("thp", ())):
            actions.append(("thp", name, offset, nbytes))
        elif matches(policy.get("willneed", ())):
            actions.append(("willneed", name, offset, nbytes))
        if matches(policy.get("mlock", ())):
            actions.append(("mlock", name, offset, nbytes))
    return actions


def _apply_rdata_memory_policy(mapping, entries, *, image_fd=None, policy=None):
    """Apply the selected per-tensor residency / huge-page policy to a mapping.

    The mapping must be a writable private mapping so its base address can be
    taken and individual ranges remapped.  Verified bytes are never permuted:
    THP copies the exact image bytes into the anonymous range before dropping
    the file's page cache for it.
    """

    import ctypes
    import sys
    import time

    policy = _rdata_memory_policy_from_env() if policy is None else policy
    actions = _rdata_memory_actions(entries, policy)
    if not actions:
        return
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    page = os.sysconf("SC_PAGE_SIZE")
    started = time.time()
    for kind, name, offset, nbytes in actions:
        # rdata tensors are 256-byte aligned, not page aligned; madvise/mlock and
        # MAP_FIXED require whole pages.  Round the range out and copy the exact
        # file bytes for the rounded range so neighbouring partial pages survive.
        start = (offset // page) * page
        length = ((offset + nbytes + page - 1) // page) * page - start
        addr = base + start
        if kind == "willneed":
            if libc.madvise(addr, length, MADV_WILLNEED) != 0:
                print(f"[flagmega-rdata] WILLNEED {name} failed errno={ctypes.get_errno()}",
                      file=sys.stderr, flush=True)
        elif kind == "thp":
            if image_fd is None:
                raise ArtifactError("Selective rdata THP requires the image file descriptor.")
            new = libc.mmap(addr, length, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0)
            if new != addr:
                raise ArtifactError("Selective rdata THP MAP_FIXED remap did not land in place.")
            libc.madvise(addr, length, MADV_HUGEPAGE)
            chunk = 64 << 20
            copied = 0
            # The image need not be page-padded; the rounded range can extend past
            # EOF.  Copy only the real bytes and leave the tail zero (unused).
            file_size = os.fstat(image_fd).st_size
            copy_len = min(length, max(0, file_size - start))
            while copied < copy_len:
                data = os.pread(image_fd, min(chunk, copy_len - copied), start + copied)
                if not data:
                    raise ArtifactError("Readonly rdata image ended before its indexed size.")
                ctypes.memmove(addr + copied, data, len(data))
                copied += len(data)
            libc.mprotect(addr, length, PROT_READ)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(image_fd, start, length, os.POSIX_FADV_DONTNEED)
        elif kind == "mlock" and libc.mlock(addr, length) != 0:
            print(f"[flagmega-rdata] mlock {name} ({length / (1 << 30):.2f} GiB) failed "
                  f"errno={ctypes.get_errno()} (RLIMIT_MEMLOCK / CAP_IPC_LOCK)",
                  file=sys.stderr, flush=True)
    print(f"[flagmega-rdata] memory policy {[(k, n) for k, n, _, _ in actions]} "
          f"applied in {time.time() - started:.1f}s", file=sys.stderr, flush=True)


class _CapturedCallGraph(NamedTuple):
    graph: object
    bindings: tuple[object, ...]
    stream: object
    pre_graph: object = None
    post_graph: object = None
    native_graph: object = None


def _validate_source_root_specs(manifest, binding, codegen, pools, supported_dtypes):
    views = tuple(codegen.get("source_root_views", ()))
    binding_views = tuple(binding.get("source_root_views", ()))
    if bool(views) != bool(binding_views):
        raise ArtifactError("Source root views differ from the runtime binding.")
    if not views:
        return ()
    if binding_views != views:
        raise ArtifactError("Source root views differ from the runtime binding.")
    pool_records = {str(pool["storage"]): pool for pool in pools}
    names = set()
    for view in views:
        if not isinstance(view, Mapping):
            raise ArtifactError("Source root view entries must be mappings.")
        name, storage, dtype = (str(view.get(key, "")) for key in ("name", "storage", "dtype"))
        itemsize = int(view.get("itemsize", 0))
        nbytes = int(view.get("nbytes", -1))
        pool = pool_records.get(storage)
        expected_itemsize = supported_dtypes.get(dtype)
        if (
            not name.isidentifier()
            or name in names
            or pool is None
            or str(view.get("pool_name")) != str(pool["name"])
            or expected_itemsize is None
            or itemsize != expected_itemsize
            or nbytes != int(pool["nbytes"])
            or nbytes % itemsize
        ):
            raise ArtifactError(f"Invalid source root view {storage}/{dtype}.")
        names.add(name)
    return views


class BaseCallGraphRuntime(RuntimeModule):
    """Own the validated call ABI, runtime allocations, and invocation lifecycle."""

    _counter_slots = 0
    _counter_argument_names = ()
    _counter_values = None
    _function_offset_affine = ()
    _trust_verified = False

    def __init__(self, artifact: Path, manifest: dict[str, object], ir_module, *,
                 hal: DeviceHal | None = None, package_descriptor=None, trust_verified: bool = False) -> None:
        super().__init__()
        self.artifact = artifact
        self.manifest = manifest
        self.ir_module = ir_module
        self.codegen = manifest["codegen"]
        self.hal = hal or builtin_device_hal(str(manifest.get("target") or ""))
        self.package_descriptor = package_descriptor
        self._trust_verified = bool(trust_verified)
        self._diagnostic_resources = None
        binding = self.codegen.get("runtime_binding")
        if not isinstance(binding, Mapping):
            raise ArtifactError("TIR call-graph artifact has no runtime binding.")
        self.runtime_binding = binding
        self._runtime_dim_names = runtime_dimension_arguments(binding)
        self._external_shapes = tuple(
            (edge, tuple(Dimension.from_data(axis) for axis in edge["logical_shape"]))
            for edge in binding.get("external_dim_bindings", ())
        )
        self.buffer_plan = (
            ir_module.serve_buffer_plan
            if getattr(ir_module, "is_serve_artifact", False)
            else verify_buffer_plan(ir_module)
        )
        self._expert_bank = self.buffer_plan.expert_bank if ir_module.metadata.get("expert_bank") is not None else None
        if self._expert_bank is not None:
            from flagmega.abi.package.package_plan import plain_package_value
            from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
            from flagmega.abi.programs.contracts import KERNEL_PROGRAM_STRUCTURED_SCHEMA

            bank_schemas = {"flagmega.kernel-programs/v4-functions", "flagmega.kernel-programs/v7-mesh-dag"}
            if self._expert_bank.nvfp4 is not None:
                bank_schemas = {KERNEL_PROGRAM_STRUCTURED_SCHEMA}
            binding_mismatch = (
                False
                if self._trust_verified or getattr(ir_module, "is_serve_artifact", False)
                else plain_package_value(describe_function_runtime_binding(ir_module)) != plain_package_value(binding)
            )
            if (binding_mismatch
                    or self.codegen.get("kernel_program_schema") not in bank_schemas
                    or self.codegen.get("distributed_device_dptr")
                    or self.codegen.get("device_window_storage") is not None):
                raise ArtifactError("Expert bank requires its verified single-device function program ABI.")
            self._bank_lock = RLock()
            self._bank_mapping = None
            self._bank_stream = None
            self._bank_capture = None
            self._bank_external_writes = frozenset()
            self._bank_launch_specs = None
        persistent_request = ir_module.metadata.get("persistent_window_resources")
        persistent_plan = self.codegen.get("persistent_window_resources")
        if persistent_request is not None or persistent_plan is not None:
            from flagmega.abi.package.package_plan import plain_package_value
            from flagmega.ir.schemas.persistent_window import plan_window_resources

            try:
                expected_persistent = plan_window_resources(
                    persistent_request, binding["pools"], self.codegen.get("kernels"),
                    self.codegen.get("device_window_storage"),
                )
            except IRVerificationError as error:
                raise ArtifactError(str(error)) from error
            if plain_package_value(expected_persistent) != plain_package_value(persistent_plan):
                raise ArtifactError("Persistent window resources differ from the typed module request.")
        # None is the unprepared state. A native library can use an empty
        # tuple once its entries have been admitted.
        self._prepared: tuple | None = None
        self._program_dag = None
        self._bank_gather_stream = None
        self._bank_gather_schedule = ()
        self._bank_gather_events = None
        self._bank_gather_input_ready = None
        self._bank_gather_input_publishers = frozenset()
        self._bank_shared_stream = None
        self._bank_shared_events = None
        self._bank_shared_schedule = ()
        self._step_graphs = OrderedDict()
        self._seen_step_graph_keys = OrderedDict()
        self._step_graph_stream = None
        self._step_graph_last_stream = None
        self._step_graph_lock = RLock()
        self._step_graph_compatible = False
        self._pool_values: dict[str, object] = {}
        self._device_window = None
        self._device_dptr = None
        self._tensor_descriptors = TensorDescriptorCache()
        self._function_offset_values = ()
        self._function_offset_affine = ()
        self._function_offset_last_dims: list[int | None] = []
        self.prepare_count = 0
        self.graph_replay_count = 0
        self._fixed_graph_stream = self._graph_pool = None

        arguments = tuple(binding.get("arguments", ()))
        pools = tuple(binding.get("pools", ()))
        signature = tuple(str(value) for value in binding.get("signature", ()))
        ordered = (*arguments, *pools)
        expected = tuple(str(value["name"]) for value in ordered)
        if signature != expected:
            raise ArtifactError(
                "TIR runtime binding signature does not match arguments and pools."
            )
        self._source_root_views = _validate_source_root_specs(
            self.manifest, binding, self.codegen, pools,
            getattr(self.hal, "source_root_dtypes", {}),
        )
        typed_pool_names = {str(view["pool_name"]) for view in self._source_root_views}
        source_roots = tuple(name for name in expected if name not in typed_pool_names)
        raw_specs = self.codegen.get("host_tensor_descriptor_specs", ())
        if not isinstance(raw_specs, (tuple, list)):
            raise ArtifactError(
                "TIR host tensor descriptor specs must be a sequence."
            )
        self._descriptor_specs = tuple(raw_specs)
        try:
            descriptor_names = TensorDescriptorCache.validate_specs(
                self._descriptor_specs, source_names=expected
            )
        except RuntimeContractError as error:
            raise ArtifactError(
                f"Invalid TIR host tensor descriptor ABI: {error}"
            ) from error
        self._needs_device_dptr = bool(
            self.codegen.get("distributed_device_dptr", False)
        )
        context_abi = self.codegen.get("device_context_abi")
        if context_abi not in (None, "runtime-handles/v1", DEVICE_CONTEXT_ABI):
            raise ArtifactError(f"Unsupported distributed device context ABI: {context_abi!r}.")
        if context_abi is not None and not self._needs_device_dptr:
            raise ArtifactError("A distributed device context ABI requires a device context.")
        self._context_argument_names = (
            DEVICE_CONTEXT_ARGUMENTS if context_abi == DEVICE_CONTEXT_ABI else
            DEVICE_CONTEXT_HANDLES if context_abi == "runtime-handles/v1" else ("device_dptr",)
        ) if self._needs_device_dptr else ()
        if set(descriptor_names).intersection(("device_dptr", *self._context_argument_names)):
            raise ArtifactError("Host tensor descriptor name conflicts with a device context argument.")
        # Template-requested int64 counters: one runtime-owned allocation,
        # zeroed at every prepare and never reused for other data.
        self._counter_slots = int(self.codegen.get("counter_slots", 0) or 0)
        counter_argument = self.codegen.get("counter_slot_argument")
        if self._counter_slots < 0 or bool(self._counter_slots) != bool(counter_argument):
            raise ArtifactError("Invalid template counter-slot ABI.")
        self._counter_argument_names = (str(counter_argument),) if self._counter_slots else ()
        self._counter_values = None
        self._function_offset_specs = validate_function_offset_tables(
            self.codegen.get("function_offset_tables", ()),
            existing_names=(*expected, *(view["name"] for view in self._source_root_views),
                            "device_dptr", *self._context_argument_names,
                            *self._counter_argument_names, *descriptor_names),
        )
        expected_codegen_signature = (
            *source_roots,
            *(str(view["name"]) for view in self._source_root_views),
            *self._context_argument_names,
            *self._counter_argument_names,
            *descriptor_names,
            *(spec["name"] for spec in self._function_offset_specs),
            *self._runtime_dim_names.values(),
        )
        codegen_signature = tuple(
            str(value) for value in self.codegen.get(
                "signature_arguments", expected_codegen_signature
            )
        )
        if codegen_signature != expected_codegen_signature:
            raise ArtifactError(
                "TIR generated signature does not match runtime roots and "
                "host tensor descriptors and function offset tables."
            )
        external_names = {str(value["name"]) for value in arguments}
        descriptor_base = (
            len(source_roots) + len(self._source_root_views)
            + len(self._context_argument_names) + len(self._counter_argument_names)
        )
        self._dynamic_descriptor_indices = tuple(
            index
            for index, spec in enumerate(self._descriptor_specs)
            if str(spec["source"]) in external_names
        )
        expected_dynamic = (
            *range(len(arguments)),
            *(
                descriptor_base + index
                for index in self._dynamic_descriptor_indices
            ),
            *range(len(expected_codegen_signature) - len(self._runtime_dim_names), len(expected_codegen_signature)),
        )
        dynamic = tuple(
            int(value)
            for value in self.codegen.get("dynamic_argument_indices", ())
        )
        if dynamic != expected_dynamic:
            raise ArtifactError(
                "TIR call-graph dynamic arguments must be its external buffers "
                "followed by descriptors backed by those buffers."
            )

    @property
    def prepared(self) -> bool:
        return self._prepared is not None

    @property
    def external_arguments(self) -> tuple[Mapping[str, object], ...]:
        return tuple(self.runtime_binding["arguments"])

    def bind_inputs(self, inputs: Mapping[str, object]) -> tuple[object, ...]:
        """Expand named entry tensors and bound state objects into the flat input ABI."""
        bound_states = {}
        arguments = []
        for edge in self.external_arguments:
            if edge["role"] != "parameter":
                continue
            node = self.ir_module.node_map[edge["value"]]
            name = node.attrs.get("name", node.id)
            if name not in inputs:
                raise RuntimeContractError(f"Missing entry input {name!r}.")
            value = inputs[name]
            if isinstance(node.type, RefType):
                if node.id not in bound_states:
                    config = getattr(value, "config", None)
                    if getattr(config, "ref_type", None) != node.type or not hasattr(value, "tensor_fields"):
                        raise RuntimeContractError(f"Entry state {name!r} must match the compiled reference type.")
                    fields = value.tensor_fields()
                    buffers = tuple(dict(self.buffer_plan.function_map[self.ir_module.entry].parameters)[node.id])
                    bound_states[node.id] = _bind_ref_buffers(node.type, buffers, fields)
                value = bound_states[node.id][edge["buffer"]]
                if value is None:
                    raise RuntimeContractError(
                        f"Entry state {name!r} needs compact scheduler metadata from bind_batch.")
            arguments.append(value)
        return tuple(arguments)

    @property
    def prepare_arguments(self) -> tuple[Mapping[str, object], ...]:
        """The caller-owned values ``prepare`` takes positionally, in order.

        The raw bufferized ABI takes every published external buffer, entry
        outputs included: the caller owns their storage.  Convenience
        adapters that allocate their own outputs override this with the
        entry's inputs, so binding by the published buffers cannot pass a
        wider argument tuple than ``prepare`` accepts.
        """
        return self.external_arguments

    def load(self, device: str = "cuda:0", *, shared_rdata=None, workspace=None) -> BaseCallGraphRuntime:
        """Load weights and scratch, optionally binding caller-owned invocation scratch.

        The caller must order all users of shared scratch on the same stream
        and keep inputs and outputs disjoint from that scratch.
        """
        if getattr(self, "_expert_bank", None) is not None and workspace is not None:
            raise RuntimeContractError("Expert bank execution requires a private workspace.")
        return self._load(device, shared_rdata=shared_rdata, workspace=workspace)

    def load_with_shared_rdata(self, device, shared_rdata):
        return self.load(device, shared_rdata=shared_rdata)

    @property
    def captured_graph_count(self) -> int:
        return len(self._step_graphs)

    def memory_pool(self, name):
        """Return the bound device byte view for a published runtime pool."""
        self._require_loaded()
        return self._pool_values[name]

    def _load_bucket_pools(self, device, *, shared_rdata, workspace_pools, graph_stream=None,
                           shared_expert_bank=None, graph_pool=None):
        self._fixed_graph_stream = graph_stream
        self._graph_pool = graph_pool
        return self._load(device, shared_rdata=shared_rdata, workspace_pools=workspace_pools,
                          shared_expert_bank=shared_expert_bank)

    def _structured_bank_external_writes(self):
        from flagmega.ir.bufferization.access_analysis import _node_accesses
        from flagmega.ir.bufferization.call_accesses import CallAccessResolver
        from flagmega.ir.core.graph_walk import function_nodes

        module, plan = self.ir_module, self.buffer_plan
        entry = module.function_map[module.entry]
        bindings = dict(plan.function_map[entry.name].values)
        resolver = CallAccessResolver(module, plan, _node_accesses)
        written = {access.physical_id for node in function_nodes(module, entry)
                   if node.op in {"tir.call", "tir.kernel", "builtin.call", "control.for"}
                   for access in resolver.accesses(entry.name, node, bindings) if access.mode != "read"}
        return frozenset(index for index, binding in enumerate(self.external_arguments)
                         if str(plan.buffer_map[binding["buffer"]].physical_id) in written)


    def _load(self, device, *, shared_rdata, workspace=None, workspace_pools=None, shared_expert_bank=None):
        if getattr(self, "_expert_bank", None) is None:
            return self._load_pools(device, shared_rdata, workspace, workspace_pools, shared_expert_bank)
        with self._bank_lock:
            if self.runtime_state is not RuntimeState.CREATED:
                raise RuntimeContractError("Expert bank load requires a fresh runtime context.")
            specs = self._kernel_launch_specs()
            self._bank_launch_specs = specs
            self._bank_external_writes = (
                frozenset(int(index) for index in self.codegen["external_writes"])
                if "external_writes" in self.codegen
                else (
                    frozenset(index for spec in specs for index in spec["external_writes"])
                    if self._expert_bank.nvfp4 is None else self._structured_bank_external_writes()
                )
            )
            try:
                return self._load_pools(device, shared_rdata, workspace, workspace_pools, shared_expert_bank)
            except BaseException:
                self._release_resources()
                raise

    def _load_pools(self, device, shared_rdata, workspace, workspace_pools, shared_expert_bank):
        torch = _torch()
        target = str(self.manifest.get("target") or "")
        hal = self._device_hal
        hal.prepare_process_environment(target)
        hal.validate_device(torch, device, target)
        device = _resolve_runtime_device(torch, device)
        window_storage = self.codegen.get("device_window_storage")
        window_storage = None if window_storage is None else str(window_storage)
        if window_storage is not None and not self._needs_device_dptr:
            raise ArtifactError(
                "A FlagCX symmetric-window pool requires the distributed device "
                "context."
            )
        pools: dict[str, object] = {}
        persistent = self.codegen.get("persistent_window_resources")
        if persistent is not None:
            from flagmega.ir.schemas.persistent_window import validate_window_resources

            try:
                validate_window_resources(persistent, self.runtime_binding["pools"])
            except IRVerificationError as error:
                raise ArtifactError(str(error)) from error
            if persistent["storage"] != window_storage:
                raise ArtifactError("Persistent resources must use the registered symmetric window.")
        self._function_offset_values = materialize_function_offset_tables(
            torch, self._function_offset_specs, device=device,
        )
        self._function_offset_affine = materialize_function_offset_affine(
            torch, self._function_offset_specs, device=device,
        )
        self._function_offset_last_dims = [None] * len(self._function_offset_specs)
        from flagmega.ir.tir import WorkspaceLifetime
        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        zeroed_spaces = {value.storage for value in getattr(self.buffer_plan, "buffers", ())
                         if value.role == zeroed_role}
        min_workspace_bytes = hal.minimum_workspace_bytes(self.codegen)
        if workspace is not None and (
            self._needs_device_dptr or window_storage is not None or persistent is not None
            or getattr(self, "_phase_binding", False)
            or self.codegen.get("continuous_stream_contract")
            or min_workspace_bytes > 0
            or "workspace" in zeroed_spaces
            or sum(pool["storage"] == "workspace" for pool in self.runtime_binding["pools"]) != 1
        ):
            raise RuntimeContractError("Shared workspace requires one ordinary invocation scratch pool.")
        if workspace_pools is not None and (
            self._needs_device_dptr or window_storage is not None or persistent is not None
            or self.codegen.get("continuous_stream_contract") or min_workspace_bytes > 0 or zeroed_spaces
            or set(workspace_pools) != {pool["name"] for pool in self.runtime_binding["pools"]
                                        if pool["storage"] != "rdata" and pool.get("expert_bank") is None}
        ):
            raise RuntimeContractError("Multi-bucket workspace requires ordinary invocation scratch pools.")
        for pool in self.runtime_binding["pools"]:
            if getattr(self, "_expert_bank", None) is not None and pool.get("expert_bank") is not None:
                continue
            name = str(pool["name"])
            storage = str(pool["storage"])
            nbytes = int(pool["nbytes"])
            aligned_contract=self.codegen.get('continuous_stream_contract', {})
            q8_extension=storage=='workspace' and aligned_contract.get('q8_aligned')
            if q8_extension:
                if nbytes > aligned_contract['q8_storage_base']:
                    raise ArtifactError('Q8 extension overlaps original workspace')
                nbytes=aligned_contract['q8_storage_base']+aligned_contract['q8_storage_bytes']
            if storage == "workspace":
                nbytes = max(nbytes, min_workspace_bytes)
            packet_lut = storage == "workspace" and any(
                c.get("parameters", {}).get("packet_mode") == "global_lut"
                for c in self.runtime_binding.get("call_abi", {}).get("kernel_calls", ())
            )
            if packet_lut:
                nbytes = max(nbytes, 8192)
            if workspace_pools is not None and storage != "rdata":
                tensor = workspace_pools[name]
                if packet_lut or tensor.numel() != nbytes:
                    raise RuntimeContractError(f"Shared workspace pool {name!r} differs from its runtime binding.")
                pools[name] = tensor
                continue
            self._allocate_bound_pool(
                storage,
                workspace,
                packet_lut,
                torch,
                device,
                nbytes,
                pools,
                name,
                shared_rdata,
                persistent,
                window_storage,
                q8_extension,
                zeroed_spaces,
                zeroed_role,
                pool,
            )
        if window_storage is not None and self._device_window is None:
            raise ArtifactError(
                f"Cross-chip reads require the {window_storage!r} pool, which "
                "this artifact does not allocate."
            )
        if getattr(self, "_expert_bank", None) is not None:
            pools.update(self._load_bank_pools(device, shared_expert_bank))
        self._pool_values = pools
        self._counter_values = (
            torch.zeros((self._counter_slots,), dtype=torch.int64, device=device)
            if self._counter_slots else None
        )
        self._mark_loaded(device)
        return self

    def _load_bank_pools(self, device, shared_expert_bank):
        from flagmega.runtime.memory.source_rdata import load_expert_bank

        dynamic_cache = any(
            spec.get("expert_cache_phase") == "plan" or spec.get("fork_gather")
            for spec in self.codegen.get("kernels", ())
        )
        values = shared_expert_bank
        if values is None or not values:
            kv_reserve_bytes = 0
            paged_cfg = getattr(self, "_paged_config", None)
            index_cfg = getattr(self, "_index_config", None)
            if paged_cfg is not None and index_cfg is not None and paged_cfg.max_sequence_length > 16384:
                from math import prod

                torch = _torch()
                p_bytes = prod(paged_cfg.storage_shape) * getattr(torch, paged_cfg.cache_dtype.value).itemsize
                i_bytes = prod(index_cfg.storage_shape) * getattr(torch, index_cfg.cache_dtype.value).itemsize
                # Reserve 2 MiB VMM page-granularity rounding slack for paged, index, and tail alignment.
                kv_reserve_bytes = -(-p_bytes // 256) * 256 + -(-i_bytes // 256) * 256 + 6 * 1024 * 1024
            extra_borrow = int(getattr(self, "_extra_borrow_bytes", 0) or 0)
            if extra_borrow > 0:
                kv_reserve_bytes += -(-extra_borrow // 256) * 256
            bank_kwargs = {
                "device": device,
                "dynamic_cache": dynamic_cache,
                "extra_resident_experts": self.ir_module.metadata.get("nvfp4_extra_resident_experts"),
                "dynamic_slots": self.ir_module.metadata.get("nvfp4_dynamic_slots"),
                "victim_layers": self.ir_module.metadata.get("nvfp4_cache_victims"),
                "kv_reserve_bytes": kv_reserve_bytes,
                "profile_path": os.environ.get("FLAGMEGA_EXPERT_PROFILE"),
                "verify_images": not self._trust_verified,
            }
            headroom_override = getattr(self, "_bank_headroom_bytes", None)
            if headroom_override is not None:
                bank_kwargs["headroom_bytes"] = int(headroom_override)
            values, self._bank_mapping = load_expert_bank(
                self.artifact, self.manifest["expert_bank"], self._expert_bank, **bank_kwargs,
            )
            if shared_expert_bank is not None:
                shared_expert_bank.update(values)
        self._tail_borrow = values.get("_tail_borrow")
        self._resident_expert_count = values.get("_resident_expert_count")
        return {pool["name"]: values[pool["storage"]] for pool in self.runtime_binding["pools"]
                if pool.get("expert_bank") is not None}

    def _allocate_bound_pool(
        self,
        storage,
        workspace,
        packet_lut,
        torch,
        device,
        nbytes,
        pools,
        name,
        shared_rdata,
        persistent,
        window_storage,
        q8_extension,
        zeroed_spaces,
        zeroed_role,
        pool,
    ):
        if storage == "workspace" and workspace is not None:
            if (packet_lut or not isinstance(workspace, torch.Tensor) or workspace.dtype != torch.uint8
                    or workspace.device != torch.device(device) or workspace.ndim != 1
                    or not workspace.is_contiguous() or workspace.numel() < nbytes
                    or workspace.data_ptr() % self.buffer_plan.alignment):
                raise RuntimeContractError("Shared workspace must be an aligned, matching device byte tensor.")
            pools[name] = workspace[:nbytes]
        elif storage == "rdata":
            pools[name] = self._load_rdata(torch, device, nbytes, shared_rdata=shared_rdata)
        elif storage == "workspace" or storage in self.buffer_plan.memory_space_map:
            space = self.buffer_plan.memory_space_map[storage]
            if space.kind == "shared" or space.allocation_scope.value == "external":
                raise ArtifactError(
                    f"Unsupported TIR runtime pool storage {storage!r}."
                )
            pools[name] = (
                self._allocate_device_window(
                    torch, device, persistent["allocation_nbytes"] if persistent else nbytes
                )
                if storage == window_storage
                else (torch.zeros if q8_extension else torch.empty)((nbytes,), dtype=torch.uint8, device=device)
            )
            if packet_lut:
                table = (-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113)
                raw = b''.join(bytes((table[i & 15] & 255, table[i >> 4] & 255)) for i in range(256))
                pools[name][7168:7680].copy_(torch.tensor(list(raw), dtype=torch.uint8, device=device))
            if persistent and storage == window_storage:
                for resource in persistent["resources"]:
                    begin = resource["offset"]
                    self._device_window[begin:begin + resource["nbytes"]].zero_()
                # Consumers bind only the ordinary scratch extent. The
                # registered allocation owns the channel for module life.
                pools[name] = self._device_window[:nbytes]
                namespace = device_namespace(torch, device)
                if namespace is not None:
                    namespace.current_stream(device).synchronize()
            if storage in zeroed_spaces:
                if getattr(self.ir_module, "is_serve_artifact", False):
                    views = self.buffer_plan.zeroed_views.get(storage, ())
                else:
                    views = memory_pool_view_specs(
                        self.buffer_plan, entry=self.ir_module.entry, memory_space=storage, role=zeroed_role,
                    )
                scope_bytes = int(pool.get("scope_nbytes", nbytes))
                scope_count = int(pool.get("scope_count", 1))
                scopes = pools[name][:scope_count * scope_bytes].view(scope_count, scope_bytes)
                for view in views:
                    begin = view.byte_offset
                    scopes[:, begin:begin + view.byte_size].zero_()
                namespace = device_namespace(torch, device)
                if namespace is not None:
                    namespace.current_stream(device).synchronize()
        else:
            raise ArtifactError(
                f"Unsupported TIR runtime pool storage {storage!r}."
            )

    def prepare(self, *external_arguments) -> BaseCallGraphRuntime:
        self._prepare_external(tuple(external_arguments))
        return self

    def run_into(self, *external_arguments, stream=None) -> None:
        if self._runtime_dim_names and not self.prepared:
            with self._step_graph_lock:
                if not self.prepared:
                    self._prepare_external(external_arguments)
        self._launch_external(tuple(external_arguments), stream=stream)

    def diagnostic_workspace(self, *, clone: bool = False) -> dict[str, object]:
        """Return views over the default lifetime pool (compatibility API).

        Keys in the entry function are logical buffer ids.  Reusable/nested
        function buffers use ``call/path::buffer`` keys so two invocations do
        not masquerade as one SSA value.  Because reusable allocations and call
        frames are reused, these are current raw bytes, not historical
        snapshots of every value at its definition point.
        """

        return self.diagnostic_memory_pools(clone=clone).get(
            self.buffer_plan.default_workspace, {}
        )

    def diagnostic_memory_pools(
        self, *, clone: bool = False
    ) -> dict[str, dict[str, object]]:
        """Return typed current-value views for every runtime lifetime pool.

        A block- or device-scoped runtime allocation has a leading physical
        scope dimension. Nested function frames remain resolved relative to
        each scope, exactly as they are in the generated call ABI.
        """

        self._require_loaded()
        result: dict[str, dict[str, object]] = {}
        for pool in self.runtime_binding["pools"]:
            storage = str(pool["storage"])
            space = self.buffer_plan.memory_space_map.get(storage)
            if (
                space is None
                or not space.supports_lifetime_reuse
                or space.allocation_scope.value != "function"
                or space.kind == "shared"
            ):
                continue
            name = str(pool["name"])
            try:
                allocation = self._pool_values[name]
            except KeyError as error:
                raise RuntimeContractError(
                    f"Runtime memory pool {name!r} has not been loaded."
                ) from error
            scope_count = int(pool.get("scope_count", 1))
            scope_nbytes = int(
                pool.get(
                    "scope_nbytes",
                    int(pool["nbytes"]) // scope_count,
                )
            )
            specs = memory_pool_view_specs(
                self.buffer_plan,
                entry=self.ir_module.entry,
                memory_space=storage,
            )
            result[storage] = materialize_memory_pool_views(
                allocation,
                specs,
                scope_count=scope_count,
                scope_nbytes=scope_nbytes,
                clone=clone,
            )
        return result

    def _prepare_bound(self, values_by_buffer: Mapping[str, object]) -> None:
        self._prepare_external(self._external_values(values_by_buffer))

    def _launch_bound(
        self,
        values_by_buffer: Mapping[str, object],
        *,
        stream=None,
    ) -> None:
        self._launch_external(
            self._external_values(values_by_buffer), stream=stream
        )

    def _launch_bound_eager(self, values_by_buffer: Mapping[str, object], *, stream=None) -> None:
        self._launch_external_eager(self._external_values(values_by_buffer), stream=stream)

    def _external_values(
        self, values_by_buffer: Mapping[str, object]
    ) -> tuple[object, ...]:
        values: list[object] = []
        for argument in self.external_arguments:
            buffer = str(argument["buffer"])
            try:
                values.append(values_by_buffer[buffer])
            except KeyError as error:
                raise RuntimeContractError(
                    f"Runtime adapter did not bind external buffer {buffer!r}."
                ) from error
        return tuple(values)

    def _prepare_external(self, external_arguments: tuple[object, ...]) -> None:
        if getattr(self, "_expert_bank", None) is None:
            self._prepare_backend(external_arguments)
            return
        with self._bank_lock:
            self._require_loaded()
            if self._prepared is not None:
                raise RuntimeContractError("Expert bank context is already prepared.")
            torch = _torch()
            with torch.cuda.device(self._device):
                # Keep verification and inline prefix commits ordered on the same stream.
                stream = self._fixed_graph_stream if is_transactional_verify(self.ir_module.metadata) else None
                if stream is None:
                    stream = torch.cuda.Stream(device=self._device)
                self._prepare_backend(external_arguments)
                schedule = tuple(
                    (spec.get("stream_index", 0), spec.get("fork_gather", False), spec.get("join_gather", False))
                    for spec in self.codegen["kernels"]
                )
                if any(fork for _, fork, _ in schedule):
                    self._bank_gather_stream = torch.cuda.Stream(device=self._device)
                    self._bank_gather_events = torch.cuda.Event(), torch.cuda.Event()
                    self._bank_gather_schedule = schedule
                    self._bank_gather_input_publishers = frozenset(
                        index for index, spec in enumerate(self.codegen["kernels"]) if spec.get("publish_gather_inputs")
                    )
                    if self._bank_gather_input_publishers:
                        self._bank_gather_input_ready = torch.cuda.Event()
                shared = tuple(
                    (spec.get("fork_shared", False), spec.get("join_shared", False))
                    for spec in self.codegen["kernels"]
                )
                if any(fork for fork, _ in shared):
                    self._bank_shared_stream = torch.cuda.Stream(device=self._device)
                    self._bank_shared_events = torch.cuda.Event(), torch.cuda.Event()
                    self._bank_shared_schedule = shared
            self._bank_stream = stream

    def _launch_external_eager(self, external_arguments: tuple[object, ...], *, stream=None) -> None:
        # C++ and custom adapters can override the launch hook with the older signature.
        launch = self._launch_external
        if getattr(launch, "__func__", None) is BaseCallGraphRuntime._launch_external:
            launch(external_arguments, stream=stream, capture_graph=False)
        else:
            super()._launch_external_eager(external_arguments, stream=stream)

    def _launch_external(
        self, external_arguments: tuple[object, ...], *, stream=None, capture_graph=True
    ) -> None:
        if getattr(self, "_expert_bank", None) is None:
            if capture_graph and self._step_graph_compatible and self._replay_step_graph(external_arguments, stream):
                return
            self._enqueue_external(external_arguments, stream=stream)
            return
        with self._bank_lock:
            self._require_prepared()
            self._validate_external_arguments(external_arguments)
            with self._bank_submission(stream):
                if capture_graph and self._step_graph_compatible and self._replay_bank_step_graph(external_arguments):
                    return
                self._enqueue_bank_eager(external_arguments)

    def _enqueue_bank_eager(self, arguments):
        torch = _torch()
        # Keep rebound caller buffers live through work on the bank stream.
        for value in arguments:
            if isinstance(value, torch.Tensor):
                value.record_stream(self._bank_stream)
        self._enqueue_external(arguments, stream=self._bank_stream.cuda_stream)


    @staticmethod
    def _step_graph_key(torch, stream, arguments):
        keys = []
        for value in arguments:
            if isinstance(value, torch.Tensor):
                key = (value.data_ptr(), value.dtype, tuple(value.shape), tuple(value.stride()))
            elif callable(getattr(value, "data_ptr", None)) and hasattr(value, "dtype"):
                key = (value.data_ptr(), value.dtype)
            else:
                key = (type(value), repr(value))
            keys.append(key)
        return stream.cuda_stream, tuple(keys)


    def _step_graph_enabled(self):
        return os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") != "1" and self._can_capture_backend()

    def _bank_graph_key(self, torch, stream, arguments):
        tensors = self._step_graph_key(torch, stream, arguments)
        if getattr(self, "_runtime_dim_names", None):
            active = self._runtime_dims_for_arguments(arguments)
            return tuple(active.items()), tensors
        return tensors

    def _bank_graph_capacity(self):
        bounds = getattr(self, "runtime_binding", {}).get("dim_bounds", {}).get("tokens")
        return max(8, 2 * (bounds[1] - bounds[0] + 1)) if bounds else 8

    def _workspace_capture_guard(self):
        tail_borrow = getattr(self, "_tail_borrow", None)
        return nullcontext() if tail_borrow is None else tail_borrow.workspace_capture_guard()

    def _replay_bank_step_graph(self, arguments) -> bool:
        if not self._step_graph_enabled():
            return False
        torch = _torch()
        stream = self._bank_stream
        key = self._bank_graph_key(torch, stream, arguments)
        cached = self._step_graphs.get(key)
        if cached is None:
            if key not in self._seen_step_graph_keys:
                self._enqueue_bank_eager(arguments)
                self._seen_step_graph_keys[key] = None
                if len(self._seen_step_graph_keys) > self._bank_graph_capacity():
                    self._seen_step_graph_keys.popitem(last=False)
                return True
            if getattr(self, "_runtime_dim_names", None):
                self._sync_function_offset_tables(dict(key[0]))
            descriptors = self._materialize_dynamic_tensor_descriptors(arguments)
            pool = getattr(self, "_graph_pool", None)
            capture_options = {} if pool is None else {"pool": pool}
            split_plan = getattr(self, "_bank_graph_split_plan", None)
            if split_plan is not None:
                pre_indices, post_indices = split_plan
                pre_graph = torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(pre_graph, stream=stream, **capture_options):
                    self._enqueue_external(
                        arguments, stream=stream.cuda_stream, dynamic_descriptors=descriptors,
                        kernel_indices=pre_indices,
                    )
                post_graph = torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(post_graph, stream=stream, **capture_options):
                    self._enqueue_external(
                        arguments, stream=stream.cuda_stream, dynamic_descriptors=descriptors,
                        kernel_indices=post_indices,
                    )
                graph = None
            else:
                native_verify = is_transactional_verify(getattr(getattr(self, "ir_module", None), "metadata", {}))
                graph = torch.cuda.CUDAGraph(keep_graph=True) if native_verify else torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(graph, stream=stream, **capture_options):
                    self._enqueue_external(arguments, stream=stream.cuda_stream, dynamic_descriptors=descriptors)
                pre_graph = post_graph = None
            entry = _CapturedCallGraph(
                graph, (*arguments, *descriptors), stream, pre_graph=pre_graph, post_graph=post_graph,
            )
            self._step_graphs[key] = entry
            del self._seen_step_graph_keys[key]
        else:
            entry = cached
        self._replay_bank_graph_entry(key, entry)
        return True

    def _replay_bank_graph_entry(self, key, entry):
        if getattr(self, "_runtime_dim_names", None):
            self._sync_function_offset_tables(dict(key[0]))
        if entry.graph is not None:
            self._replay_cached_bank_graph(key, entry.graph)
        else:
            self._replay_cached_bank_graph(key, entry.pre_graph)
            entry.post_graph.replay()
        self.graph_replay_count += 1

    def _prebound_bank_graph(self, arguments, stream):
        # Transactional verification stages its inputs on the fixed bank stream.
        if (getattr(self, "_bank_lock", None) is None or self._bank_stream is not stream
                or not self._step_graph_compatible):
            return None
        with self._bank_lock:
            key = self._bank_graph_key(_torch(), stream, arguments)
            return key if key in self._step_graphs else None

    def _replay_prebound_bank_graph(self, key):
        with self._bank_lock:
            entry = self._step_graphs.get(key)
            if entry is None or not self._step_graph_enabled():
                return False
            if _torch().cuda.is_current_stream_capturing():
                raise RuntimeContractError("Use capture_expert_bank for capture of mapped expert roots.")
            with self._bank_step_context():
                self._replay_bank_graph_entry(key, entry)
            return True

    @contextmanager
    def _prebound_native_verify_graph(self, key):
        """Borrow the executable of a captured single-graph verification."""
        with self._bank_lock:
            entry = self._step_graphs.get(key)
            if (entry is None or entry.graph is None or not self._step_graph_enabled()
                    or _torch().cuda.is_current_stream_capturing()):
                yield None
                return
            if entry.native_graph is None:
                from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit

                entry = entry._replace(native_graph=cuda_async_submit().instantiate(entry.graph))
                self._step_graphs[key] = entry
            self._sync_function_offset_tables(dict(key[0]))
            self._step_graphs.move_to_end(key)
            yield entry.native_graph

    def _replay_cached_bank_graph(self, key, graph):
        self._step_graphs.move_to_end(key)
        if len(self._step_graphs) > self._bank_graph_capacity():
            self._bank_stream.synchronize()
            self._step_graphs.popitem(last=False)
        graph.replay()


    def _clear_step_graphs(self):
        if not hasattr(self, "_step_graph_lock"):
            return
        bank_lock = getattr(self, "_bank_lock", None)
        with bank_lock if bank_lock is not None else self._step_graph_lock:
            if self._step_graphs:
                if bank_lock is not None:
                    self._bank_stream.synchronize()
                else:
                    _torch().cuda.synchronize(self._device)
                self._step_graphs.clear()
            self._seen_step_graph_keys.clear()
            self._step_graph_last_stream = None

    def _replay_step_graph(self, arguments, stream) -> bool:
        if os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1" or not self._can_capture_backend():
            return False
        torch = _torch()
        with torch.cuda.device(self._device):
            caller = torch.cuda.current_stream(self._device) if stream is None else stream
            if not isinstance(caller, torch.cuda.Stream):
                caller = torch.cuda.ExternalStream(caller, device=self._device)
            with torch.cuda.stream(caller):
                if torch.cuda.is_current_stream_capturing():
                    return False
            self._require_prepared()
            self._validate_external_arguments(arguments)
            key = (caller.cuda_stream, tuple(
                (value.data_ptr(), value.dtype, tuple(value.shape), tuple(value.stride()))
                if isinstance(value, torch.Tensor) else (type(value), repr(value))
                for value in arguments
            ))
            with self._step_graph_lock:
                previous = self._step_graph_last_stream
                if previous is not None and caller.cuda_stream != previous.cuda_stream:
                    # Both graphs can reuse this instance's mutable lifetime
                    # pools. Order replay across streams before rebinding.
                    caller.wait_stream(previous)
                cached = self._step_graphs.get(key)
                if cached is None:
                    if key not in self._seen_step_graph_keys:
                        self._enqueue_external(arguments, stream=caller.cuda_stream)
                        self._step_graph_last_stream = caller
                        self._seen_step_graph_keys[key] = None
                        if len(self._seen_step_graph_keys) > 8:
                            self._seen_step_graph_keys.popitem(last=False)
                        return True
                    if self._step_graph_stream is None:
                        self._step_graph_stream = self._fixed_graph_stream or torch.cuda.Stream(device=self._device)
                    capture = self._step_graph_stream
                    with torch.cuda.stream(caller):
                        descriptors = self._materialize_dynamic_tensor_descriptors(arguments)
                    if capture.cuda_stream != caller.cuda_stream:
                        capture.wait_stream(caller)
                    graph = torch.cuda.CUDAGraph()
                    pool = self._graph_pool
                    capture_options = {} if pool is None else {"pool": pool}
                    with self._workspace_capture_guard(), torch.cuda.graph(graph, stream=capture, **capture_options):
                        self._enqueue_external(arguments, stream=capture.cuda_stream, dynamic_descriptors=descriptors)
                    # Each graph owns its descriptor addresses even when another
                    # binding replaces the corresponding descriptor cache entries.
                    self._step_graphs[key] = _CapturedCallGraph(graph, (*arguments, *descriptors), caller)
                    del self._seen_step_graph_keys[key]
                else:
                    graph = cached.graph
                self._step_graphs.move_to_end(key)
                if len(self._step_graphs) > 8:
                    # Cached addresses must stay alive until their final replay completes.
                    next(iter(self._step_graphs.values())).stream.synchronize()
                    self._step_graphs.popitem(last=False)
                with torch.cuda.stream(caller):
                    graph.replay()
                self.graph_replay_count += 1
                self._step_graph_last_stream = caller
            return True

    def _enqueue_external(
        self, external_arguments: tuple[object, ...], *, stream=None, dynamic_descriptors=None,
        kernel_indices=None,
    ) -> None:
        self._require_prepared()
        if self._prepared is None:
            raise RuntimeContractError("Artifact must be prepared before launch.")
        # Expert-bank launches already validated their bindings before taking
        # the bank stream. Recover the runtime sizes needed by dynamic grids.
        runtime_dims = (
            self._validate_external_arguments(external_arguments)
            if getattr(self, "_expert_bank", None) is None
            else self._runtime_dims_for_arguments(external_arguments)
        )
        if dynamic_descriptors is None:
            dynamic_descriptors = self._materialize_dynamic_tensor_descriptors(external_arguments)
            if dynamic_descriptors:
                torch = _torch()
                for descriptor in dynamic_descriptors:
                    if isinstance(descriptor, torch.Tensor):
                        # The cache can evict this device table before an eager
                        # launch on a different stream has finished using it.
                        caller = torch.cuda.current_stream(self._device) if stream is None else stream
                        if not isinstance(caller, torch.cuda.Stream):
                            caller = torch.cuda.ExternalStream(caller, device=self._device)
                        descriptor.record_stream(caller)
        options = {"runtime_dims": runtime_dims} if runtime_dims else {}
        if kernel_indices is not None:
            options["kernel_indices"] = kernel_indices
        self._sync_function_offset_tables(runtime_dims)
        self._launch_prepared(external_arguments, stream=stream, dynamic_descriptors=dynamic_descriptors, **options)

    def _sync_function_offset_tables(self, runtime_dims) -> None:
        if not runtime_dims or not self._function_offset_affine:
            return
        torch = _torch()
        for index, affine in enumerate(self._function_offset_affine):
            if affine is None:
                continue
            base, stride, symbol = affine
            if symbol not in runtime_dims:
                continue
            dim_val = int(runtime_dims[symbol])
            if self._function_offset_last_dims[index] != dim_val:
                torch.add(base, stride, alpha=dim_val, out=self._function_offset_values[index])
                self._function_offset_last_dims[index] = dim_val

    @contextmanager
    def _bank_submission(self, stream, *, skip_idle_wait=False):
        torch = _torch()
        if stream is None:
            stream = torch.cuda.current_stream(self._device)
        elif not isinstance(stream, torch.cuda.Stream):
            stream = torch.cuda.ExternalStream(stream, device=self._device)
        if str(stream.device) != self._device:
            raise RuntimeContractError("Expert bank stream must be on the prepared device.")
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeContractError("Use capture_expert_bank for capture of mapped expert roots.")
            join = stream.cuda_stream != self._bank_stream.cuda_stream
            if join and (not skip_idle_wait or not stream.query()):
                self._bank_stream.wait_stream(stream)
            try:
                with torch.cuda.stream(self._bank_stream), self._bank_step_context():
                    yield
            finally:
                if join:
                    stream.wait_stream(self._bank_stream)

    @contextmanager
    def _bank_step_context(self):
        yield

    def capture_expert_bank(self, *external_arguments):
        """Capture a prepared bank invocation and retain all referenced addresses."""
        if getattr(self, "_expert_bank", None) is None:
            raise RuntimeContractError("Managed expert bank capture requires an expert bank artifact.")
        with self._bank_lock:
            self._require_prepared()
            if self._bank_capture is not None:
                raise RuntimeContractError("Close the current expert bank capture before capturing again.")
            args = tuple(external_arguments)
            self._validate_external_arguments(args)
            torch = _torch()
            with torch.cuda.device(self._device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeContractError("Expert bank capture requires an independent CUDA graph.")
                graph = torch.cuda.CUDAGraph()
                with self._workspace_capture_guard(), torch.cuda.graph(graph, stream=self._bank_stream):
                    self._enqueue_external(args, stream=self._bank_stream.cuda_stream)
            self._bank_capture = _ExpertBankCapture(self, graph, args)
            return self._bank_capture

    def close(self, *, synchronize=True):
        if getattr(self, "_expert_bank", None) is None:
            return super().close(synchronize=synchronize)
        with self._bank_lock:
            # Mapped reads and captured pointers always retire before release.
            return super().close(synchronize=False)

    def _materialize_dynamic_tensor_descriptors(self, external_arguments):
        if not self._dynamic_descriptor_indices:
            return ()
        # Pool-backed descriptors stay bound to the prepared kernels.
        specs = tuple(self._descriptor_specs[index] for index in self._dynamic_descriptor_indices)
        return self._materialize_tensor_descriptors(external_arguments, descriptor_specs=specs)

    def _materialize_tensor_descriptors(
        self, external_arguments: tuple[object, ...], *,
        descriptor_specs: tuple[Mapping[str, object], ...] | None = None,
    ) -> tuple[object, ...]:
        specs = self._descriptor_specs if descriptor_specs is None else descriptor_specs
        if not specs:
            return ()
        sources = {
            str(descriptor["name"]): value
            for descriptor, value in zip(
                self.external_arguments, external_arguments, strict=True
            )
        }
        sources.update(self._pool_values)
        return self._tensor_descriptors.materialize_many(
            str(self.codegen["symbol"]),
            specs,
            sources,
        )

    def _resolve_runtime_dims(self, bound_tensors_by_arg) -> dict[str, int]:
        return resolve_runtime_dims(
            ((edge, shape, self.buffer_plan.buffer_map[edge["buffer"]].dtype)
             for edge, shape in self._external_shapes),
            bound_tensors_by_arg,
            {symbol: self.runtime_binding["dim_bounds"][symbol] for symbol in self._runtime_dim_names},
        )

    def _runtime_dims_for_arguments(self, external_arguments):
        if not self._runtime_dim_names:
            return {}
        return self._resolve_runtime_dims({
            arg["name"]: value for arg, value in zip(self.external_arguments, external_arguments, strict=True)
            if arg.get("runtime_value_kind") != "scalar"
        })

    def _validate_external_arguments(
        self, external_arguments: tuple[object, ...]
    ) -> dict[str, int]:
        if len(external_arguments) != len(self.external_arguments):
            raise RuntimeContractError(
                f"TIR entry expects {len(self.external_arguments)} external "
                f"buffers, got {len(external_arguments)}."
            )
        torch = _torch()
        bank = getattr(self, "_expert_bank", None)
        spans = []
        for index, (descriptor, value) in enumerate(zip(self.external_arguments, external_arguments, strict=True)):
            if descriptor.get("runtime_value_kind") == "scalar":
                validate_scalar_argument(str(descriptor["buffer"]), value, str(descriptor["scalar_dtype"]))
                continue
            if not isinstance(value, torch.Tensor):
                raise RuntimeContractError(
                    f"TIR external buffer {descriptor['buffer']!r} must be a torch.Tensor."
                )
            if str(value.device) != self._device or not value.is_contiguous():
                raise RuntimeContractError(
                    f"TIR external buffer {descriptor['buffer']!r} must be contiguous "
                    f"and on {self._device}."
                )
            if bank is not None:
                buffer = self.buffer_plan.buffer_map[descriptor["buffer"]]
                dtype = buffer.dtype.elem_type if isinstance(buffer.dtype, VectorType) else buffer.dtype
                extent = buffer.physical_access_span.nbytes
                supplied = value.numel() * value.element_size()
                if self._runtime_dim_names:
                    extent = min(extent, supplied)
                if value.dtype != getattr(torch, dtype.value) or supplied < extent:
                    raise RuntimeContractError(
                        f"Expert bank external buffer {buffer.id!r} has an invalid dtype or extent."
                    )
                if extent:
                    begin = value.data_ptr()
                    spans.append((begin, begin + extent, index in self._bank_external_writes))
        if spans:
            end = write_end = 0
            for begin, limit, writable in sorted(spans):
                if begin < write_end or writable and begin < end:
                    raise RuntimeContractError("Expert bank invocation has undeclared writable external aliases.")
                end = max(end, limit)
                if writable:
                    write_end = limit
        return self._runtime_dims_for_arguments(external_arguments)

    def _load_split_serve_rdata(self, torch, device: str, expected_nbytes: int, rdata_desc: Mapping, shared_rdata):
        from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
        from flagmega.runtime.memory.mapped_readonly import MappedReadonlyPool

        leading_path = resolve_artifact_path(self.artifact, rdata_desc["leading_image"])
        tail_path = resolve_artifact_path(self.artifact, rdata_desc["tail_image"])
        leading_nbytes = int(rdata_desc["leading_nbytes"])
        tail_nbytes = int(rdata_desc["tail_nbytes"])
        if leading_nbytes + tail_nbytes != expected_nbytes:
            raise ArtifactError("Split serve rdata image size does not match its runtime binding.")
        if isinstance(shared_rdata, MappedReadonlyPool):
            pool = shared_rdata._bind_split_images(
                leading_path,
                leading_nbytes,
                rdata_desc.get("leading_sha256"),
                tail_path,
                tail_nbytes,
                rdata_desc.get("tail_sha256"),
                device=device,
                expected_nbytes=expected_nbytes,
                verify_digests=not self._trust_verified,
            )
            return self._transform_readonly_pool(pool)
        pool = torch.empty((expected_nbytes,), dtype=torch.uint8, device=device)
        if leading_nbytes:
            if (
                not self._trust_verified
                and isinstance(rdata_desc.get("leading_sha256"), str)
                and hash_file(leading_path) != rdata_desc["leading_sha256"]
            ):
                raise ArtifactError(f"Split serve leading rdata digest mismatch: {leading_path.name}.")
            pool[:leading_nbytes].copy_(
                torch.from_file(str(leading_path), shared=False, size=leading_nbytes, dtype=torch.uint8)
            )
        if tail_nbytes:
            if (
                not self._trust_verified
                and isinstance(rdata_desc.get("tail_sha256"), str)
                and hash_file(tail_path) != rdata_desc["tail_sha256"]
            ):
                raise ArtifactError(f"Split serve tail rdata digest mismatch: {tail_path.name}.")
            pool[leading_nbytes:].copy_(
                torch.from_file(str(tail_path), shared=False, size=tail_nbytes, dtype=torch.uint8)
            )
        return self._transform_readonly_pool(pool)

    def _load_rdata(self, torch, device: str, expected_nbytes: int, *, shared_rdata=None):
        if shared_rdata is not None and self._has_readonly_device_layout():
            raise ArtifactError("Shared readonly canonical pools cannot bind a distinct device layout.")
        rdata_desc = self.manifest.get("rdata") or self.manifest.get("shared_readonly")
        if rdata_desc is None:
            raise ArtifactError(
                "Executable TIR artifact requires a packed rdata image."
            )
        # This is the point where the payload bytes are actually mapped, so it is
        # also where they are digested.  ``load_artifact`` defers the payload
        # digest to here (see ``verify_rdata(verify_image_bytes=...)``) precisely
        # so the image is hashed once per process rather than once per layer that
        # inspects the artifact, and scoped to the one segment this chip maps.
        if shared_rdata is not None:
            from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool

            if not isinstance(shared_rdata, SharedReadonlyPool):
                raise ArtifactError("Shared readonly storage requires a SharedReadonlyPool proof owner.")
            full_image = shared_rdata._bind_artifact_tensor(self.artifact, device, expected_nbytes)
            if full_image is not None:
                return full_image
        if (isinstance(rdata_desc, Mapping)
                and isinstance(rdata_desc.get("leading_image"), str)
                and isinstance(rdata_desc.get("tail_image"), str)):
            return self._load_split_serve_rdata(torch, device, expected_nbytes, rdata_desc, shared_rdata)
        if isinstance(rdata_desc, Mapping) and isinstance(rdata_desc.get("dense_image"), str):
            from flagmega.artifacts.manifest import hash_file, resolve_artifact_path

            dense_path = resolve_artifact_path(self.artifact, rdata_desc["dense_image"])
            segment_nbytes = int(rdata_desc.get("segment_nbytes", rdata_desc["nbytes"]))
            if segment_nbytes != expected_nbytes or dense_path.stat().st_size != segment_nbytes:
                raise ArtifactError("Dense serve rdata image size does not match its runtime binding.")
            if (
                not self._trust_verified
                and isinstance(rdata_desc.get("sha256"), str)
                and hash_file(dense_path) != rdata_desc["sha256"]
            ):
                raise ArtifactError("Dense serve rdata image SHA-256 digest mismatch.")
            if getattr(torch.version, "hip", None) and torch.device(device).type == "cuda":
                pool = _stream_readonly_image(torch, dense_path, 0, segment_nbytes, device)
                return self._transform_readonly_pool(pool)
            pool = self._map_readonly_file(torch, dense_path, offset=0, nbytes=segment_nbytes, device=device)
            return self._transform_readonly_pool(pool)
        assets = self.artifact / "assets"
        published = read_rdata_index(assets)
        chip = _runtime_chip_index(int(published.get("chip_count", 1)))
        if self._trust_verified:
            index = verify_rdata(assets, module=None, verify_image_bytes=False)
        else:
            from flagmega.runtime.memory.mapped_readonly import MappedReadonlyPool
            # An index predating per-segment digests can only be verified whole, so
            # the scope follows what the image actually publishes.
            scope = chip if (isinstance(published.get("segment_sha256"), list)
                             or published.get("digest_kind") == "sha256-source-layout/v1") else None
            deferred = isinstance(shared_rdata, MappedReadonlyPool)
            index = verify_rdata(assets, module=self.ir_module, segment=None if deferred else scope,
                                 verify_image_bytes=not deferred, reuse_source_proofs=True)
        if shared_rdata is not None:
            return shared_rdata._bind_verified(assets, index, self.ir_module, chip=chip,
                                               device=device, expected_nbytes=expected_nbytes)
        if index.get("digest_kind") == "sha256-source-layout/v1":
            from flagmega.runtime.memory.source_rdata import load_source_rdata
            if int(index["segment_nbytes"]) != expected_nbytes:
                raise ArtifactError("Source rdata segment size does not match the runtime readonly pool.")
            pool = load_source_rdata(assets, index, self.ir_module, chip=chip, device=device)
            return self._transform_readonly_pool(pool)
        segment_nbytes = int(index.get("segment_nbytes", index["nbytes"]))
        if segment_nbytes != expected_nbytes:
            raise ArtifactError(
                "TIR rdata pool size does not match its runtime binding."
            )
        if getattr(torch.version, "hip", None) and torch.device(device).type == "cuda":
            pool = _stream_readonly_image(torch, self.artifact / "assets" / str(index["image"]),
                                          chip * segment_nbytes, segment_nbytes, device)
            return self._transform_readonly_pool(pool)
        pool = self._map_readonly_file(
            torch,
            self.artifact / "assets" / str(index["image"]),
            offset=chip * segment_nbytes,
            nbytes=segment_nbytes,
            device=device,
            total_nbytes=int(index["nbytes"]),
            entries=published.get("entries", ()),
        )
        return self._transform_readonly_pool(pool)

    def _map_readonly_file(
        self,
        torch,
        path: Path,
        *,
        offset: int,
        nbytes: int,
        device,
        total_nbytes: int | None = None,
        entries=(),
    ):
        file_nbytes = int(total_nbytes) if total_nbytes is not None else offset + nbytes
        if (
            torch.device(device).type == "cpu"
            and self.codegen.get("triton_readonly_device_layout") is None
        ):
            return _map_readonly_rdata(
                torch,
                path,
                file_nbytes,
                offset,
                nbytes,
                entries=entries,
            )
        host = torch.from_file(str(path), shared=False, size=file_nbytes, dtype=torch.uint8)
        return host.narrow(0, offset, nbytes).to(device=device)

    def _release_resources(self) -> None:
        self._clear_step_graphs()
        self._step_graph_compatible = False
        self._step_graph_stream = None
        self._fixed_graph_stream = self._graph_pool = None
        if getattr(self, "_expert_bank", None) is not None:
            if self._device is not None:
                _torch().cuda.synchronize(self._device)
            if self._bank_capture is not None:
                self._bank_capture._reset()
                self._bank_capture = None
            self._prepared = None
            self._bank_stream = None
            self._bank_gather_stream = None
            self._bank_gather_schedule = ()
            self._bank_gather_events = None
            self._bank_gather_input_ready = None
            self._bank_gather_input_publishers = frozenset()
            self._bank_shared_stream = None
            self._bank_shared_events = None
            self._bank_shared_schedule = ()
            self._bank_launch_specs = None
        tail_borrow = getattr(self, "_tail_borrow", None)
        if tail_borrow is not None:
            tail_borrow.close()
        # The restore worker reads pinned weight views until it stops.
        if getattr(self, "_bank_mapping", None) is not None:
            device = self._device
            if device is None:
                self._bank_mapping.close()
            else:
                with _torch().cuda.device(device):
                    self._bank_mapping.close()
            self._bank_mapping = None
        self._tail_borrow = None
        self._borrowed_cold_staging = None
        self._active_cold_staging = None
        self._expert_bank = None
        # ``_device_window`` is assigned before world-size validation and
        # window registration.  Treat that partially initialized state as a
        # live communicator too, so a failed prepare cannot leak FlagCX.
        has_device_context = (
            self._device_dptr is not None or self._device_window is not None
        )
        self._release_backend()
        self._prepared = None
        self._program_dag = None
        self._pool_values = {}
        self._counter_values = None
        self._tensor_descriptors.clear()
        self._function_offset_values = ()
        self._function_offset_affine = ()
        self._function_offset_last_dims = []
        self._device_dptr = None
        self._device_window = None
        if has_device_context:
            # The context is process-wide in TLE/FlagCX.  Release it only
            # after the prepared launch and its backing window are no longer
            # reachable; cleanup also respects ownership of a caller-created
            # torch process group.
            import triton.experimental.tle.language as tle

            tle.cleanup_communicator()

    def _allocate_device_window(self, torch, device: str, nbytes: int):
        """Allocate one runtime pool as this process' FlagCX symmetric window.

        A kernel reading a peer chip addresses the peer's instance of the pool
        at the same offsets, which only holds when the pool allocation itself is
        the registered window.  Registration happens later, with the rest of
        the device context, once the caller's tensors exist.
        """

        import triton.experimental.tle.language as tle

        if self._device_window is not None:
            raise ArtifactError(
                "Only one runtime pool can back the FlagCX symmetric window."
            )
        if nbytes <= 0:
            raise ArtifactError(
                "A FlagCX symmetric-window pool requires a non-empty allocation."
            )
        self._device_window = tle.allocate_dist_tensor(
            (nbytes,), dtype=torch.uint8, device=device
        )
        return self._device_window

    def _initialize_device_context(self, torch, device: str) -> None:
        """Create the static FlagCX context required by chip/node lowering."""
        import triton.experimental.tle.language as tle

        # The registered window must be backed by a native, page-aligned CUDA
        # allocation.  FlagCX's pluggable pool can return 512-byte-aligned
        # blocks, which are invalid as symmetric-window bases.
        expected_devices = int(self.codegen.get("mesh_device_extent", 1))
        expected_nodes = int(self.codegen.get("mesh_node_extent", 1))
        expected_world = expected_devices * expected_nodes
        import torch.distributed as dist
        # ``allocate_dist_tensor`` owns the normal FlagMega entry path: it
        # initializes FlagCX and, when the caller is a torchrun worker, the
        # NCCL/Gloo process groups.  Do not require the CLI to duplicate that
        # backend bootstrap before loading an artifact.  A remote-reading
        # artifact already allocated its window pool that way at load time.
        if self._device_window is None:
            self._device_window = tle.allocate_dist_tensor(
                (1,), dtype=torch.uint8, device=device
            )
        actual_devices = dist.get_world_size() if dist.is_initialized() else 0
        if actual_devices != expected_world:
            raise ArtifactError(
                f"Launch mesh requires {expected_devices} devices across "
                f"{expected_nodes} nodes ({expected_world} ranks), but the process group has "
                f"{actual_devices} ranks."
            )
        self._device_dptr = tle.create_dist_tensor(self._device_window)

    @property
    def _device_hal(self) -> DeviceHal:
        hal = getattr(self, "hal", None)
        return hal if hal is not None else builtin_device_hal(str(self.manifest.get("target") or ""))

    @property
    def _capability_snapshot(self):
        package = getattr(self, "package_descriptor", None)
        if package is not None:
            return package.abi.capability_snapshot
        return self.ir_module.metadata.get("target_capability")

    def run(self, *external_arguments, stream=None):
        """For dynamic entries, allocate and return the outputs when given inputs alone."""
        if not self._runtime_dim_names or len(external_arguments) == len(self.external_arguments):
            return self.run_into(*external_arguments, stream=stream)
        inputs = tuple(arg for arg in self.external_arguments if arg["role"] == "parameter")
        if len(inputs) != len(external_arguments):
            raise RuntimeContractError(f"TIR entry expects {len(inputs)} inputs, got {len(external_arguments)}.")
        self._require_loaded()
        values = {arg["name"]: value for arg, value in zip(inputs, external_arguments, strict=True)}
        dims = self._resolve_runtime_dims(values)
        outputs = []
        for arg in self.external_arguments:
            if arg["role"] != "result":
                continue
            output = self._allocate_runtime_output(arg["name"], dims)
            values[arg["name"]] = output
            outputs.append(output)
        self.run_into(*(values[arg["name"]] for arg in self.external_arguments), stream=stream)
        return tuple(outputs)

    def _allocate_runtime_output(self, name, dims):
        edge, shape = next((edge, shape) for edge, shape in self._external_shapes if edge["name"] == name)
        extents = evaluate_external_shape(edge, shape, dims)
        dtype = self.buffer_plan.buffer_map[edge["buffer"]].dtype
        if isinstance(dtype, VectorType):
            extents += dtype.lanes
            dtype = dtype.elem_type
        torch = _torch()
        return torch.empty(extents, dtype=getattr(torch, dtype.value), device=self._device)

    def _prepare_runtime_arguments(self, external_arguments):
        self._require_loaded()
        dims = self._validate_external_arguments(external_arguments)
        # All caller-owned tensors (including adapter-created outputs and
        # state) must exist before FlagCX registers its symmetric window.
        # FlagCX's registration changes the CUDA allocation state and a later
        # cudaMalloc may return ``cudaErrorInvalidValue``.  Initialize the
        # static device context at the ABI boundary, after those tensors have
        # been materialized but before kernel preparation consumes its dptr.
        if self._needs_device_dptr and self._device_dptr is None:
            self._initialize_device_context(_torch(), self._device)
        typed_pool_names = {str(view["pool_name"]) for view in self._source_root_views}
        pool_arguments = tuple(
            self._pool_values[str(pool["name"])]
            for pool in self.runtime_binding["pools"]
            if str(pool["name"]) not in typed_pool_names
        )
        typed_pool_arguments = ()
        if self._source_root_views:
            try:
                typed_pool_arguments = self._device_hal.materialize_source_roots(
                    _torch(), self._pool_values, self._source_root_views,
                )
            except (CodegenError, RuntimeError, TypeError, ValueError) as error:
                raise RuntimeContractError(f"Could not materialize source root views: {error}") from error
        if self.codegen.get("q8_schedule", {}).get("resolved") == "vectorized":
            # Named offsets and lengths are verified from final IR at reload.
            # Confirm the alignment premise at the prepared device bases.
            for pool in ("rdata", "block_local_data", "workspace"):
                allocation = self._pool_values.get(pool)
                if allocation is not None and allocation.data_ptr() % 16:
                    raise RuntimeContractError(f"Vectorized Q8_0 requires a 16-byte aligned {pool} pool.")
        descriptors = self._materialize_tensor_descriptors(
            external_arguments
        )
        arguments = (
            *external_arguments, *pool_arguments, *typed_pool_arguments,
        )
        if self._needs_device_dptr:
            if self._device_dptr is None:
                raise RuntimeContractError(
                    "Chip/node launch requires an initialized distributed device context."
                )
            context_arguments = (self._device_dptr,)
            if self._context_argument_names in (DEVICE_CONTEXT_HANDLES, DEVICE_CONTEXT_ARGUMENTS):
                # Match the memory/communicator indices read by TLE device ops.
                context_arguments = (int(self._device_dptr[0]), int(self._device_dptr[1]))
                if self._context_argument_names == DEVICE_CONTEXT_ARGUMENTS:
                    # Injection changes the compiled entry and launcher ABI.
                    # Keep that decision in the specialization key even though
                    # process-local handle addresses remain runtime data.
                    context_arguments = (*context_arguments, bool(self._device_dptr.is_lite_mode))
            arguments = (*arguments, *context_arguments)
        if self._counter_values is not None:
            # The kernel's counter contract starts from zero at each prepare.
            self._counter_values.zero_()
            arguments = (*arguments, self._counter_values)
        self._sync_function_offset_tables(dims)
        arguments = (*arguments, *descriptors, *self._function_offset_values)
        if dims:
            arguments += tuple(dims[symbol] for symbol in self._runtime_dim_names)
        return arguments

    def _prepare_backend(self, external_arguments) -> None:
        raise NotImplementedError

    def _launch_prepared(self, external_arguments, *, stream=None, dynamic_descriptors=()) -> None:
        raise NotImplementedError

    def _can_capture_backend(self) -> bool:
        return False

    def _release_backend(self) -> None:
        pass

    def _has_readonly_device_layout(self) -> bool:
        return False

    def _transform_readonly_pool(self, pool):
        return pool

    def bind_frozen_native(self, context) -> None:
        raise ArtifactError("Frozen native selection requires the normal TIR call-graph adapter.")

    def bind_diagnostic_resources(self, context) -> None:
        raise ArtifactError("This adapter does not support diagnostic resource contracts.")

    def _bind_frozen_native(self, context) -> None:
        self.bind_frozen_native(context)

    def _bind_diagnostic_resources(self, context) -> None:
        self.bind_diagnostic_resources(context)



def _stream_readonly_image(torch, path, offset: int, nbytes: int, device):
    """Copy a file segment to the device through one pinned buffer.

    ROCm pins a private file mapping for the transfer, which turns every page into
    anonymous memory: a 20 GB image then needs 20 GB of host memory at once.
    """
    pool = torch.empty((nbytes,), dtype=torch.uint8, device=device)
    buffer = torch.empty((min(nbytes, 256 << 20),), dtype=torch.uint8, pin_memory=True)
    view = memoryview(buffer.numpy())
    with open(path, "rb", buffering=0) as source:
        source.seek(offset)
        position = 0
        while position < nbytes:
            count = source.readinto(view[:min(len(view), nbytes - position)])
            if not count:
                raise ArtifactError(f"Short readonly image read from {path}.")
            pool[position:position + count].copy_(buffer[:count])
            position += count
    view.release()
    return pool


class _ExpertBankCapture:
    """A CUDA graph whose address lifetime is subordinate to its bank context."""

    def __init__(self, owner, graph, arguments):
        self._owner = owner
        self._graph = graph
        self._arguments = arguments

    def replay(self, *, stream=None):
        owner = self._owner
        with owner._bank_lock:
            if self._graph is None:
                raise RuntimeContractError("Expert bank capture is closed.")
            with owner._bank_submission(stream):
                self._graph.replay()

    def _reset(self):
        self._graph.reset()
        self._graph = None
        self._arguments = ()

    def close(self):
        with self._owner._bank_lock:
            if self._graph is None:
                return
            self._owner._bank_stream.synchronize()
            self._reset()
            self._owner._bank_capture = None
