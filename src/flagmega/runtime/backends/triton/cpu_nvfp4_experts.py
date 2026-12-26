# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate light expert batches directly from packed host bank slots."""

import ctypes
import hashlib
import logging
import os
import platform
import subprocess
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock

import numpy as np

from flagmega.ir.formats.host_fp8 import _e4m3fn_values

_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


@lru_cache(maxsize=1)
def _native_arch():
    # -march=native also depends on the CPU features exposed by the host.
    features = set()
    with suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() in {"flags", "Features", "model name", "CPU part"}:
                features.add(value.strip())
    return platform.machine(), tuple(sorted(features))


def _native_library_result(source_path=None):
    try:
        source = Path(__file__).with_suffix(".c") if source_path is None else Path(source_path)
        code = source.read_bytes()
    except OSError as error:
        return None, f'could not read host kernel source: {error}'
    flags = ("-O3", "-march=native", "-fopenmp", "-pthread", "-shared", "-fPIC")
    return _compile_native(code, _native_arch(), flags)


@lru_cache(maxsize=8)
def _compile_native(code, arch, flags):
    try:
        identity = b"\0".join((code, repr(arch).encode(), " ".join(flags).encode()))
        key = hashlib.sha256(identity).hexdigest()[:24]
        cache = Path.home() / ".cache" / "flagmega-cpu-ext"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        library = cache / f"experts-{key}.so"
        if not library.is_file():
            fd, temp = tempfile.mkstemp(prefix="build-", dir=cache)
            os.close(fd)
            try:
                subprocess.run(["gcc", *flags, "-x", "c", "-", "-o", temp, "-lm", "-ldl"],
                               input=code, check=True, capture_output=True, timeout=60)
                os.replace(temp, library)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(temp)
        native = ctypes.CDLL(str(library))
    except FileNotFoundError as error:
        return None, f"gcc or a host kernel build file is missing: {error}"
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or b"").decode(errors="replace").strip()
        return None, f"gcc exited with status {error.returncode}: {detail}"
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"native host kernel build or load failed: {error}"
    try:
        _bind_native_library(native)
    except AttributeError as error:
        return None, f"native host kernel has an incomplete ABI: {error}"
    return native, None


def _bind_native_library(native):
    ptr = ctypes.c_void_p
    native.cpu_nvfp4_experts.argtypes = (ptr,) * 8 + (ctypes.c_int,) * 4 + (ctypes.c_size_t,) * 2
    native.cpu_nvfp4_experts.restype = None
    native.cpu_nvfp4_ring_create.argtypes = (
        (ptr,) + (ctypes.c_size_t,) * 4 + (ptr,) * 7 + (ctypes.c_int,) * 6 + (ptr,)
    )
    native.cpu_nvfp4_ring_create.restype = ptr
    native.cpu_nvfp4_ring_destroy.argtypes = (ptr,)
    native.cpu_nvfp4_ring_destroy.restype = None
    if hasattr(native, "cpu_nvfp4_has_avx2"):
        native.cpu_nvfp4_has_avx2.argtypes = ()
        native.cpu_nvfp4_has_avx2.restype = ctypes.c_int
    if hasattr(native, "cpu_nvfp4_ring_enable_quantization"):
        native.cpu_nvfp4_ring_enable_quantization.argtypes = (ptr,)
        native.cpu_nvfp4_ring_enable_quantization.restype = ctypes.c_int
    if hasattr(native, "cpu_nvfp4_ring_enable_route_parts"):
        native.cpu_nvfp4_ring_enable_route_parts.argtypes = (ptr,)
        native.cpu_nvfp4_ring_enable_route_parts.restype = None
    if hasattr(native, "cpu_nvfp4_ring_take_misses"):
        native.cpu_nvfp4_ring_enable_misses.argtypes = (ptr,)
        native.cpu_nvfp4_ring_enable_misses.restype = None
        native.cpu_nvfp4_ring_take_misses.argtypes = (ptr, ptr)
        native.cpu_nvfp4_ring_take_misses.restype = ctypes.c_int


def _load_native_library(source_path=None):
    return _native_library_result(source_path)[0]


class PackedRowShard(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("row_end", ctypes.c_size_t)]


class VerifyRowTables(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_void_p) for name in ("multipliers", "sizes", "offsets", "shards", "embedding")),
        *((name, ctypes.c_size_t) for name in
          ("heads", "shard_count", "ple_stride", "vocab_size", "embedding_stride", "context_size")),
        ("eos", ctypes.c_int64), ("padding", ctypes.c_int64),
    ]


@lru_cache(maxsize=8)
def load_dflash_cuda_submit(source_path=None):
    """Bind the optional host submission helpers on hosts with a CUDA driver."""
    native = _load_native_library(source_path)
    if native is None:
        return None
    ptr, size, address = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
    try:
        native.dflash_cuda_submit_available.argtypes = ()
        native.dflash_cuda_submit_available.restype = ctypes.c_int
        native.dflash_copy_submit.argtypes = (address, ptr, size, ptr, ptr, ptr, ptr)
        native.dflash_commit_submit.argtypes = (ptr,) * 6
        native.dflash_verify_submit.argtypes = (
            ctypes.POINTER(VerifyRowTables), ptr, size, ptr, address, ptr, size, size, size, ptr, ptr, ptr,
        )
        for function in (native.dflash_copy_submit, native.dflash_commit_submit, native.dflash_verify_submit):
            function.restype = ctypes.c_int
        submit_chain = getattr(native, "dflash_verify_submit_chain", None)
        if submit_chain is not None:
            submit_chain.argtypes = (*native.dflash_verify_submit.argtypes, ptr, ptr, ptr, ptr)
            submit_chain.restype = ctypes.c_int
        draft_launch = getattr(native, "dflash_anchor_and_draft_launch", None)
        if draft_launch is not None:
            draft_launch.argtypes = (address, ptr, size, ptr, size, ctypes.c_int32, ptr,
                                     ctypes.c_int32, ctypes.c_int32, ptr, ptr, ptr, ptr)
            draft_launch.restype = ctypes.c_int
    except AttributeError:
        return None
    return native if native.dflash_cuda_submit_available() else None


@lru_cache(maxsize=8)
def load_host_row_kernels(source_path=None):
    library, reason = _native_library_result(source_path)
    if library is not None:
        try:
            ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64
            library.gather_verify_packed_rows.argtypes = (
                ptr, size, ptr, size, integer, ptr, ptr, ptr, size, ptr, size, size,
                ptr, size, size, integer, ptr, ptr, ptr,
            )
            library.gather_verify_packed_rows.restype = ctypes.c_int
            library.dequant_q8_0_row_to_bf16.argtypes = (ptr, ptr, size)
            library.dequant_q8_0_row_to_bf16.restype = None
            return library
        except AttributeError as error:
            reason = f"incomplete host row ABI: {error}"
    message = f"Native Q8_0 host row staging unavailable ({reason}). Using Python host row staging."
    logging.warning(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    return None


class NativeExpertFallback:
    """Report CPU path fallbacks once across the buckets in one runtime load."""

    def __init__(self):
        self._warned = False
        self._warned_scalar = False

    def available(self, source_path):
        library, reason = _native_library_result(source_path)
        if reason is not None:
            self.warn(reason)
        elif (not self._warned_scalar and hasattr(library, "cpu_nvfp4_has_avx2")
              and not library.cpu_nvfp4_has_avx2()):
            self._warned_scalar = True
            message = "NVFP4 CPU cold-expert offload is using the scalar host kernel (AVX2 unavailable)."
            logging.warning(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return library is not None

    def warn(self, reason):
        if self._warned:
            return
        self._warned = True
        message = (f"NVFP4 CPU cold-expert offload unavailable ({reason}), "
                   "falling back to pure-GPU cold-expert transfer.")
        logging.warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def _load_native(source_path=None):
    library = _load_native_library(source_path)
    return library.cpu_nvfp4_experts if library is not None else None


def _worker_cpus(threads):
    allowed = sorted(os.sched_getaffinity(0))
    first = {}
    for cpu in allowed:
        siblings = str(cpu)
        with suppress(OSError):
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        first.setdefault(siblings, cpu)
    physical = list(first.values())
    if threads is None:
        threads = int(os.environ.get("FLAGMEGA_CPU_EXPERT_THREADS", max(1, min(8, len(physical) - 4))))
    if not 1 <= threads <= len(allowed):
        raise ValueError("NVFP4 worker count must fit the process CPU affinity.")
    secondary = [cpu for cpu in allowed if cpu not in physical]
    return np.asarray((physical + secondary)[:threads], dtype=np.int32)


class CpuNvfp4Ring:
    """Own the workers for a serial producer using stable host or CUDA-mapped arrays."""

    def __init__(self, host_address, bank_bytes, layout, hidden, plan, output, doorbell, done, abort, *,
                 threads=None, source_path=None, route_parts=False):
        self._handle = None
        self._close_lock = Lock()
        self._native = _load_native_library(source_path)
        if self._native is None:
            raise RuntimeError("Native NVFP4 experts are unavailable.")
        max_tokens = len(hidden)
        self.capacity = max_tokens * layout.top_k
        self._plan = plan
        self._bank_bytes = bank_bytes
        self._slot_bytes = layout.slot_bytes
        self._max_tokens = max_tokens
        self._storage = (hidden, plan, output, doorbell, done, abort)
        flags = (layout.num_layers, 16)
        rows = (max_tokens, layout.hidden_dim)
        output_rows = self.capacity if route_parts else max_tokens
        required = ((rows, np.float32), ((3 + 6 * self.capacity,), np.int32),
                    ((output_rows, layout.hidden_dim), np.float32),
                    (flags, np.uint32), (flags, np.uint32), ((16,), np.uint32))
        if any(array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous
               or not array.flags.aligned or not array.flags.writeable
               for array, (shape, dtype) in zip(self._storage, required, strict=True)):
            raise ValueError("Invalid NVFP4 ring storage.")
        enable_parts = getattr(self._native, "cpu_nvfp4_ring_enable_route_parts", None)
        if route_parts and enable_parts is None:
            raise RuntimeError("Native NVFP4 expert ring cannot emit per-route parts.")
        self._scales = _e4m3fn_values()
        cpus = _worker_cpus(threads)
        up_offset, down_offset = (component[0] for component in layout.components[1:])
        self._handle = self._native.cpu_nvfp4_ring_create(
            host_address, bank_bytes, layout.slot_bytes, up_offset, down_offset, self._scales.ctypes.data,
            *(array.ctypes.data for array in self._storage),
            layout.num_layers, max_tokens, layout.top_k, layout.hidden_dim, layout.intermediate_dim, len(cpus),
            cpus.ctypes.data,
        )
        if self._handle is None:
            raise RuntimeError("Could not start the NVFP4 worker ring.")
        if route_parts:
            enable_parts(self._handle)

    def enable_quantization(self):
        enable = getattr(self._native, "cpu_nvfp4_ring_enable_quantization", None)
        return enable is not None and bool(enable(self._handle))

    def enable_misses(self):
        if not hasattr(self._native, "cpu_nvfp4_ring_take_misses"):
            return False
        self._misses = np.empty((256, 3), dtype=np.int32)
        self._native.cpu_nvfp4_ring_enable_misses(self._handle)
        return True

    def take_misses(self):
        count = self._native.cpu_nvfp4_ring_take_misses(self._handle, self._misses.ctypes.data)
        return self._misses[:count]

    def write_plan(self, routes):
        """Fill an idle ring slot from the host, for standalone consumers."""
        if self._handle is None:
            raise RuntimeError("The NVFP4 worker ring is closed.")
        count = len(routes)
        capacity = self.capacity
        if not 0 < count <= capacity:
            raise ValueError("Invalid NVFP4 ring expert count.")
        plan = self._plan
        offsets = plan[2:2 + 2 * capacity].view(np.int64)
        ends = plan[2 + 2 * capacity:3 + 3 * capacity]
        tokens = plan[3 + 3 * capacity:3 + 4 * capacity]
        scores = plan[3 + 4 * capacity:3 + 5 * capacity].view(np.float32)
        ids = plan[3 + 5 * capacity:]
        end = 0
        ends[0] = 0
        for e, (expert, offset, indices, weights) in enumerate(routes):
            begin = end
            end += len(indices)
            if (not 0 <= offset <= self._bank_bytes - self._slot_bytes or end > capacity or end == begin
                    or len(indices) != len(weights) or any(not 0 <= t < self._max_tokens for t in indices)):
                raise ValueError("Invalid NVFP4 ring routes.")
            ids[e], offsets[e], ends[e + 1] = expert, offset, end
            tokens[begin:end], scores[begin:end] = indices, weights
        plan[:2] = count, end

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        with self._close_lock:
            if self._handle is not None:
                self._native.cpu_nvfp4_ring_destroy(self._handle)
                self._handle = None


def _project_numpy(address, rows, width, activations, scale_values):
    codes_count = rows * (width // 2)
    scale_count = rows * (width // 16)
    view = (ctypes.c_uint8 * (codes_count + scale_count + 4)).from_address(address)
    packed = np.frombuffer(view, np.uint8, count=codes_count).reshape(rows, width // 2)
    scales = np.frombuffer(view, np.uint8, count=scale_count, offset=codes_count).reshape(rows, width // 16)
    global_scale = np.frombuffer(view, "<f4", count=1, offset=codes_count + scale_count)[0]
    result = np.empty((len(activations), rows), dtype=np.float32)
    for begin in range(0, rows, 128):
        block = packed[begin:begin + 128]
        decoded = np.empty((len(block), width), dtype=np.float32)
        decoded[:, ::2] = _E2M1[block & 15]
        decoded[:, 1::2] = _E2M1[block >> 4]
        local_scales = scale_values[scales[begin:begin + len(block)]]
        decoded.reshape(len(block), -1, 16)[:] *= local_scales[:, :, None]
        result[:, begin:begin + len(block)] = (activations @ decoded.T) * global_scale
    return result


class CpuNvfp4ExpertPool:
    """Submit expert work while the caller schedules device kernels."""

    def __init__(self, host_address, layout, *, threads=None, source_path=None):
        self._native = partial(_load_native, source_path) if source_path is not None else _load_native
        self._base = host_address
        self._layout = layout
        self._threads = threads if threads is not None else min(20, os.cpu_count() or 1)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nvfp4-prefill")

    @property
    def native_available(self):
        return self._native() is not None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._executor.shutdown(wait=True)

    def submit(self, hidden, routes, *, ready=None, output=None):
        """Accumulate (expert, byte offset, token indices, scores) into FP32 rows."""
        return self._executor.submit(self._evaluate, hidden, tuple(routes), ready, output)

    def _evaluate(self, hidden, routes, ready, output):
        import torch

        if ready is not None:
            ready.synchronize()
        if output is None:
            output = torch.empty(hidden.shape, dtype=torch.float32, device="cpu")
        result = output.numpy()
        result.fill(0)
        if not routes:
            return output
        _, offsets, tokens, scores = zip(*routes, strict=True)
        indices = np.concatenate(tokens, dtype=np.intp)
        weights = np.concatenate(scores, dtype=np.float32)
        ends = np.empty(len(routes) + 1, dtype=np.int32)
        ends[0] = 0
        np.cumsum([len(group) for group in tokens], out=ends[1:])
        inputs = hidden.float().numpy()[indices]
        projected = np.empty_like(inputs)
        layout = self._layout
        kernel = self._native()
        scale_values = _e4m3fn_values()
        up_offset, down_offset = (component[0] for component in layout.components[1:])
        if kernel is not None:
            offsets = np.asarray(offsets, dtype=np.int64)
            inner = (len(indices), layout.intermediate_dim)
            gate = np.empty(inner, dtype=np.float32)
            up = np.empty_like(gate)
            pointers = (array.ctypes.data for array in (offsets, ends, scale_values, inputs, gate, up, projected))
            kernel(self._base, *pointers, len(routes), layout.hidden_dim, layout.intermediate_dim, self._threads,
                   up_offset, down_offset)
        else:
            for offset, start, end in zip(offsets, ends[:-1], ends[1:], strict=True):
                gate, up = (
                    _project_numpy(self._base + offset + component, layout.intermediate_dim,
                                   layout.hidden_dim, inputs[start:end], scale_values)
                    for component in (0, up_offset)
                )
                activated = (gate / (1 + np.exp(-gate))) * up
                projected[start:end] = _project_numpy(
                    self._base + offset + down_offset, layout.hidden_dim, layout.intermediate_dim,
                    activated, scale_values,
                )
        projected *= weights[:, None]
        np.add.at(result, indices, projected)
        return output


def _nested_grouped_views(operands, call, names):
    """Resolve a callee's formal operands and scratch into its root call frame."""
    arguments = {edge["formal"]: edge for edge in (*call["arguments"], *call["results"])}
    pools = {pool["memory_space"]: pool for pool in call["memory_pools"]}
    views = {}
    for name in names:
        operand = operands[name]
        edge = arguments.get(operand["actual"])
        if edge is not None:
            views[name] = _host_view_binding({
                "runtime_argument": edge["actual_runtime_argument"], "abi": edge["actual_abi"],
            })
            continue
        abi = operand["abi"]
        frame = pools.get(abi["storage"])
        if frame is None or frame["scope_count"] != 1:
            return {}
        linear = abi.get("pool_byte_offset_linear")
        frame_linear = frame.get("offset_linear")
        if linear is not None and frame_linear is not None:
            if linear["symbol"] != frame_linear["symbol"]:
                return {}
            linear = {**linear, "stride_bytes": linear["stride_bytes"] + frame_linear["stride_bytes"]}
        views[name] = _host_view_binding({
            "runtime_argument": frame["runtime_argument"],
            "abi": {**abi, "pool_byte_offset": frame["offset"] + abi["pool_byte_offset"],
                    "pool_byte_offset_linear": linear or frame_linear},
        })
    return views


def _prefill_operands(call):
    return {operand["formal"]: operand["buffers"][0]
            for kind in ("inputs", "outputs", "workspaces")
            for operand in call[kind] if operand["buffers"]}


def _fused_prefill_delta(specs, index, local_calls, route_spec, operands):
    # The offload owns the next launch only if the typed schedule binds it
    # immediately after the final grouped projection, in the same call frame.
    tail = specs[index + 6:index + 7]
    if not tail or tail[0].get("call_path") != route_spec.get("call_path") or tail[0].get("stream_index", 0):
        return None
    call_ids = tail[0].get("calls", ())
    if len(call_ids) != 1:
        return None
    merge = local_calls.get(call_ids[0])
    if merge is None or merge["family"] != "gated_residual_inject":
        return None
    fields = _prefill_operands(merge)
    if ("streams" in fields or "inject_gate" in fields
            or any(name not in fields for name in ("routed_out", "activation", "shared_down", "result"))
            or fields["routed_out"]["actual"] != operands["result"]["actual"]):
        return None
    return {**operands, "parts": operands["result"], "result": fields["result"],
            "shared_logit": fields["activation"], "shared_down": fields["shared_down"]}


def _prefill_group_operands(specs, index, call, local_calls):
    names = ("hidden", "scores", "sorted_tokens", "sorted_routes", "parts", "result")
    operands = _prefill_operands(call)
    if call.get("semantic_attrs", {}).get("return_parts"):
        operands = _fused_prefill_delta(specs, index, local_calls, specs[index], operands)
        names += ("shared_logit", "shared_down")
    if operands is not None and all(name in operands for name in names):
        return operands, names
    return {}, ()


def prefill_cpu_bindings(groups, specs, runtime_binding, *, module=None):
    """Find root-addressable grouped operands and the launch that produces hidden."""
    call_abi = runtime_binding.get("call_abi", {})
    calls = {call["call"]: call for call in call_abi.get("kernel_calls", ())}
    writers = {}
    for call in calls.values():
        for output in call["outputs"]:
            for buffer in output["buffers"]:
                writers[buffer["actual"]] = call["call"]
    invocations = {e["call"]: e for e in call_abi.get("events", ()) if e["kind"] == "function_call"}
    for event in invocations.values():
        for edge in event["results"]:
            writers[edge["actual"]] = event["call"]

    from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
    callees = {}

    last_launch = {}
    for index, spec in enumerate(specs):
        path = spec.get("call_path")
        for call in (path[:1] if path else spec.get("calls", ())):
            last_launch[call] = index

    bindings = {}
    for index in groups:
        spec = specs[index]
        path = spec.get("call_path") or ()
        if len(path) > 1 or len(spec.get("calls", ())) != 1:
            continue
        invocation = None
        local_calls = calls
        if path:
            invocation = invocations.get(path[0])
            if invocation is None or module is None:
                continue
            callee = invocation["callee"]
            if callee not in callees:
                abi = describe_function_runtime_binding(module, function_name=callee)["call_abi"]
                callees[callee] = {item["call"]: item for item in abi["kernel_calls"]}
            local_calls = callees[callee]
        call = local_calls.get(spec["calls"][0])
        if call is None or call["family"] != "routed_experts_nvfp4_grouped":
            continue
        operands, names = _prefill_group_operands(specs, index, call, local_calls)
        if not operands:
            continue
        hidden = operands["hidden"]["actual"]
        if invocation is None:
            views = {name: _host_view_binding(operands[name]) for name in names}
        else:
            views = _nested_grouped_views(operands, invocation, names)
            hidden = next((edge["actual"] for edge in invocation["arguments"] if edge["formal"] == hidden), None)
        if not views or any(view is None for view in views.values()):
            continue
        capture_at = last_launch.get(writers.get(hidden))
        if (capture_at is not None and
                (capture_at >= index - 1 or specs[capture_at].get("stream_index", 0))):
            capture_at = None
        bindings[index] = (capture_at, views)
    return bindings


def _host_view_binding(operand):
    abi = operand["abi"]
    if (abi.get("owner_count", 1) != 1 or abi.get("pool_scope_stride_bytes")
            or "view_byte_offset" in abi or abi.get("address_cast")):
        return None
    linear = abi.get("pool_byte_offset_linear")
    return (operand["runtime_argument"], abi["scalar_dtype"], abi.get("pool_byte_offset", 0), linear)


def _view(torch, roots, binding, shape):
    name, scalar_dtype, offset, linear = binding
    if linear is not None:
        offset += int(roots["dim_" + linear["symbol"]]) * linear["stride_bytes"]
    dtype = getattr(torch, scalar_dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    return roots[name].view(torch.uint8).reshape(-1).narrow(0, offset, size).view(dtype).view(shape)


class PrefillCpuOffload:
    """Keep the CPU worker and the device-to-host stream alive across prompts."""

    def __init__(self, torch, device, host_base, layout, bindings, *, source_path=None):
        self.torch = torch
        self.device = device
        self.layout = layout
        self.bindings = bindings
        self.stream = torch.cuda.Stream(device=device)
        self.pool = CpuNvfp4ExpertPool(host_base, layout, source_path=source_path)

    def begin(self, tokens, roots):
        # Compile before entering the first layer's critical path.
        self.pool._native()
        return _PrefillCpuBatch(self, tokens, roots)

    def close(self):
        self.pool.close()
        self.stream.synchronize()


class _PrefillCpuBatch:
    def __init__(self, offload, tokens, roots):
        torch = offload.torch
        self.offload = offload
        self.roots = roots
        self.stream = offload.stream
        self.hidden_shape = (tokens, offload.layout.hidden_dim)
        self.route_shape = (tokens, offload.layout.top_k)
        self.route_count = tokens * offload.layout.top_k
        self.output = torch.empty(self.hidden_shape, dtype=torch.float32, pin_memory=True)
        self.hidden = {}
        self.scores = torch.empty(self.route_shape, dtype=torch.float32, pin_memory=True)
        self.sorted_tokens = torch.empty(self.route_count, dtype=torch.int32, pin_memory=True)
        self.sorted_routes = torch.empty_like(self.sorted_tokens, pin_memory=True)
        self.pairs = torch.empty(self.route_count, dtype=torch.int64, pin_memory=True)
        self.produced = torch.cuda.Event()
        self.ready = torch.cuda.Event()
        self.capture_indices = {
            capture: group for group, (capture, _) in offload.bindings.items() if capture is not None
        }
        self.captured = None
        self.pending = None

    def capture(self, index, compute):
        group = self.capture_indices.get(index)
        if group is not None:
            self._capture_hidden(group, compute)

    def _capture_hidden(self, group, compute):
        torch = self.offload.torch
        source = _view(torch, self.roots, self.offload.bindings[group][1]["hidden"], self.hidden_shape)
        if source.dtype not in self.hidden:
            self.hidden[source.dtype] = torch.empty_like(source, device="cpu", pin_memory=True)
        self.produced.record(compute)
        self.stream.wait_event(self.produced)
        with torch.cuda.stream(self.stream):
            self.hidden[source.dtype].copy_(source, non_blocking=True)
        self.captured = (group, source.dtype)

    def for_group(self, group, compute):
        if group not in self.offload.bindings:
            return None
        if self.captured is None or self.captured[0] != group:
            self._capture_hidden(group, compute)
        self.views = self.offload.bindings[group][1]
        return self

    def copy_routes(self, compute):
        torch = self.offload.torch
        self.produced.record(compute)
        self.stream.wait_event(self.produced)
        with torch.cuda.stream(self.stream):
            for name in ("scores", "sorted_tokens", "sorted_routes"):
                host = getattr(self, name)
                host.copy_(_view(torch, self.roots, self.views[name], host.shape), non_blocking=True)
        self.ready.record(self.stream)

    def submit(self, selected):
        self.ready.synchronize()
        tokens = self.sorted_tokens.numpy()
        routes = self.sorted_routes.numpy()
        scores = self.scores.numpy()
        pairs = self.pairs.numpy()
        routes_for_cpu = []
        count = 0
        for expert, offset, begin, end in selected:
            token = tokens[begin:end]
            route = routes[begin:end]
            pairs[count:count + len(token)] = token * self.route_shape[1] + route
            count += len(token)
            routes_for_cpu.append((expert, offset, token, scores[token, route]))
        self.pending = self.offload.pool.submit(self.hidden[self.captured[1]], routes_for_cpu, output=self.output)
        return count

    def combine(self, count, compute, launch, combine_index):
        torch = self.offload.torch
        roots = self.roots
        parts = _view(torch, roots, self.views["parts"], (self.route_count, self.hidden_shape[1]))
        result = _view(torch, roots, self.views["result"], self.hidden_shape)
        with torch.cuda.stream(compute):
            # Skipped routes still occupy entries in the GPU combine workspace.
            pairs = self.pairs[:count].to(device=self.offload.device, non_blocking=True)
            parts.index_fill_(0, pairs, 0)
            fused_delta = "shared_logit" in self.views
            if not fused_delta:
                launch(combine_index, stream=compute.cuda_stream)
            contribution = self.pending.result().to(device=self.offload.device, non_blocking=True)
            self.pending = None
            if fused_delta:
                self._combine_delta(parts, contribution, result)
            else:
                result.add_(contribution)

    def _combine_delta(self, parts, contribution, result):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            from flagmega.runtime.backends.triton.kernels.portable.residual_inject import combine_cpu_gated_delta

            return combine_cpu_gated_delta

        torch = self.offload.torch
        tokens, width = self.hidden_shape
        _, top_k = self.route_shape
        scores = _view(torch, self.roots, self.views["scores"], self.route_shape)
        logit = _view(torch, self.roots, self.views["shared_logit"], (tokens, 1))
        down = _view(torch, self.roots, self.views["shared_down"], self.hidden_shape)
        tile = 128
        launch_helper_kernel(
            "residual_inject.combine_cpu_gated_delta",
            _load,
            (tokens * -(-width // tile),),
            (parts, scores, logit, down, contribution, result, width, top_k, tile),
            {"num_warps": 4, "enable_fp_fusion": False},
            device=result.device,
        )

    def drain(self):
        self.stream.synchronize()
        if self.pending is not None:
            self.pending.result()
