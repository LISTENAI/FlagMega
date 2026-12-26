# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind compact verify groups to an optional CUDA-mapped host expert ring."""

import ctypes
import os
from contextlib import contextmanager, suppress
from math import prod

import numpy as np

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.programs.routed_experts import compact_grouped_streams
from flagmega.errors import RuntimeContractError
from flagmega.runtime.backends.triton.cpu_nvfp4_experts import CpuNvfp4Ring, _host_view_binding, _nested_grouped_views
from flagmega.runtime.core.prepared import prepare_jit_kernel
from flagmega.runtime.programs.program_arguments import BoundProgram, project_arguments

COMBINE_TILE = 256
PROMOTION_TILE_BYTES = 8192

_ROUTE = ("offsets", "sorted_tokens", "sorted_routes", "experts", "groups", "counts", "cold_rows", "cold_dest")
_QUANT = ("hidden_codes", "hidden_scales", "hidden_globals")
_OPERANDS = ("ids", "scores", "hidden", "layer_desc", "expert_offsets", "parts", "result", *_ROUTE, *_QUANT)


def _compact_cpu_phase_count(specs, index):
    tail = specs[index + 9:index + 10]
    has_combine = tail and tail[0].get("entry_symbol") == f"{specs[index]['entry_symbol']}_grouped_9"
    return 10 if has_combine else 9


def _matches_compact_stream(spec, expected):
    return all(
        spec.get(key, 0) == expected.get(key, 0)
        for key in ("stream_index", "fork_gather", "join_gather", "publish_gather_inputs")
    )


def compact_cpu_groups(specs):
    """Locate complete compact programs, with or without a standalone combine."""
    for index, route in enumerate(specs):
        parent = route.get("entry_symbol")
        if not parent or not specs[index + 1:index + 2] or not specs[index + 1].get("fork_gather"):
            continue
        length = _compact_cpu_phase_count(specs, index)
        phases = specs[index:index + length]
        if len(phases) != length:
            continue
        overlap = phases[8].get("stream_index", 0) == 1
        schedule = {"compact_overlap_cold": overlap}
        if any(
            spec.get("entry_symbol") != (f"{parent}_grouped_{phase}" if phase else parent)
            or spec.get("calls") != route.get("calls") or spec.get("call_path") != route.get("call_path")
            or spec.get("requires_grid_wide_sync")
            or not _matches_compact_stream(spec, compact_grouped_streams(schedule, phase))
            for phase, spec in enumerate(phases)
        ):
            continue
        yield index


def compact_cpu_bindings(specs, runtime_binding, module):
    """Project the typed compact operands into the root ABI, including reused layer functions."""
    abi = runtime_binding.get("call_abi", {})
    top_calls = {call["call"]: call for call in abi.get("kernel_calls", ())}
    invocations = {event["call"]: event for event in abi.get("events", ()) if event["kind"] == "function_call"}
    callees = {}
    groups = {}
    for index in compact_cpu_groups(specs):
        spec = specs[index]
        path = spec.get("call_path") or ()
        if len(path) > 1 or len(spec.get("calls", ())) != 1:
            continue
        calls = top_calls
        invocation = invocations.get(path[0]) if path else None
        if path:
            if invocation is None:
                continue
            callee = invocation["callee"]
            if callee not in callees:
                local = describe_function_runtime_binding(module, function_name=callee)["call_abi"]
                callees[callee] = {call["call"]: call for call in local["kernel_calls"]}
            calls = callees[callee]
        call = calls.get(spec["calls"][0])
        if call is None or call["family"] != "routed_experts_nvfp4_grouped":
            continue
        operands = {item["formal"]: item["buffers"][0] for kind in ("inputs", "outputs", "workspaces")
                    for item in call[kind] if item["buffers"]}
        if call["semantic_attrs"].get("preweighted_parts"):
            operands["parts"] = operands["result"]
        if any(name not in operands for name in _OPERANDS):
            continue
        raw_layer = call["semantic_attrs"].get("layer_id")
        try:
            layer = None if raw_layer is None else int(raw_layer)
        except (TypeError, ValueError):
            layer = None
        if layer is None and invocation is not None:
            formal = raw_layer if isinstance(raw_layer, str) else (
                operands["layer_index"]["actual"] if "layer_index" in operands else None
            )
            if formal is not None:
                resolved = next((edge["actual_runtime_argument"] for edge in invocation["arguments"]
                                 if edge["formal"] == formal
                                 and edge["actual_runtime_value_kind"] == "immediate"), None)
                if resolved is not None:
                    layer = int(resolved)
        if layer is None:
            continue
        views = (_nested_grouped_views(operands, invocation, _OPERANDS) if invocation is not None
                 else {name: _host_view_binding(operands[name]) for name in _OPERANDS})
        if views and all(view is not None and view[0] in runtime_binding["signature"]
                         for view in views.values()):
            groups[index] = (int(layer), views)
    return groups


class _MappedArray:
    """A pinned CPU array and its Triton device pointer to the same bytes."""

    def __init__(self, shape, dtype, torch_dtype):
        driver = ctypes.CDLL("libcuda.so.1")
        allocate = driver.cuMemHostAlloc
        allocate.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        alias = driver.cuMemHostGetDevicePointer_v2
        alias.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
        self._free = driver.cuMemFreeHost
        self._free.argtypes = (ctypes.c_void_p,)
        self._host, self._device = ctypes.c_void_p(), ctypes.c_uint64()
        self.dtype = torch_dtype
        self.nbytes = prod(shape) * np.dtype(dtype).itemsize
        self._check(allocate(ctypes.byref(self._host), self.nbytes, 2))
        try:
            self._check(alias(ctypes.byref(self._device), self._host, 0))
            buffer = (ctypes.c_uint8 * self.nbytes).from_address(self._host.value)
            self.array = np.frombuffer(buffer, dtype=dtype).reshape(shape)
            self.array.fill(0)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeContractError(f"CUDA mapped expert buffer failed with driver status {status}.")

    def data_ptr(self):
        return self._device.value

    def close(self):
        if self._host:
            self._check(self._free(self._host))
            self._host = None


class SmallTCpuExperts:
    """One serial producer, with resident GPU work overlapping the native ring."""

    def __init__(self, torch, device, bank, layout, max_tokens, *, source_path=None):
        self._ring = None
        self._regions = []
        self._completion = None
        self.layout = layout
        self.torch = torch
        self.bank = bank
        self.max_tokens = max_tokens
        self.layers = layout.num_layers
        self.routes = max_tokens * layout.top_k
        # The mapped route plan stores aligned pairs of 32-bit words for byte offsets.
        if self.routes % 2 or layout.top_k > 32 or layout.hidden_dim % 16:
            raise RuntimeContractError(
                "Compact CPU experts require an even route count, at most 32 routes per token and 16-column groups."
            )
        try:
            def region(shape, dtype):
                value = _MappedArray(shape, dtype, getattr(torch, dtype))
                self._regions.append(value)
                return value

            self.hidden = region((max_tokens, layout.hidden_dim), "float32")
            self.plan = region((3 + 6 * self.routes,), "int32")
            self.output = region((self.routes, layout.hidden_dim), "float32")
            self.doorbell = region((self.layers, 16), "uint32")
            self.done = region((self.layers, 16), "uint32")
            self.abort_word = region((16,), "uint32")
            self.epoch = region((16,), "uint32")
            self.arrived = torch.zeros(1, dtype=torch.int32, device=device)
            self.cold_pairs = torch.zeros(self.routes, dtype=torch.int32, device=device)
            arrays = (self.hidden, self.plan, self.output, self.doorbell, self.done, self.abort_word)
            self._ring = CpuNvfp4Ring(bank.host_address, bank.nbytes, layout, *(x.array for x in arrays),
                                      source_path=source_path, route_parts=True)
            if not self._ring.enable_quantization():
                raise RuntimeContractError("Native expert ring cannot match the compact NVFP4 activation format.")
            self._event = torch.cuda.Event()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def step(self, stream):
        try:
            # An earlier graph may still read this mapped word at any of its layers.
            if self._completion is not None and not self._completion.query():
                self._completion.synchronize()
            if self.abort_word.array[0]:
                raise RuntimeContractError("The compact NVFP4 CPU expert ring aborted.")
            epoch = int(self.epoch.array[0]) + 1
            if epoch >= np.iinfo(np.uint32).max // self.layers:
                raise RuntimeContractError("Compact NVFP4 CPU expert ring exhausted its replay epochs.")
            self.epoch.array[0] = epoch
            yield
            self._event.record(stream)
            self._completion = self._event
        except BaseException:
            self.abort()
            raise

    def abort(self):
        ring = self._ring
        if ring is not None:
            ring.close()
            self._ring = None

    def close(self):
        self.abort()
        for region in reversed(self._regions):
            region.close()
        self._regions.clear()

    def __del__(self):
        if self._regions:
            with suppress(Exception):
                self.close()

    def prepare(self, groups, specs, arguments, codegen, device, build_contract, *, token_symbol=None):
        from flagmega.runtime.backends.triton.kernels.nvidia.sm120.small_t_cpu_experts import (
            combine_cpu_m8,
            gather_cpu_promotions,
            plan_cpu_routes_m8,
            publish_quantize_m8,
        )

        root_names = codegen["runtime_binding"]["signature"]
        signature = codegen.get("signature_arguments", root_names)
        root_dynamic = codegen["dynamic_argument_indices"]
        token_index = signature.index(f"dim_{token_symbol}") if token_symbol is not None else None
        max_tokens, layout, routes = self.max_tokens, self.layout, self.routes
        active_tokens = (({"kind": "argument", "source": token_index}, arguments[token_index])
                         if token_index is not None else (None, max_tokens))
        promote_cap = int(os.environ.get("FLAGMEGA_SMALL_T_CPU_PROMOTE_PER_LAYER", "2"))
        if not 0 <= promote_cap <= 64:
            raise ValueError("Compact CPU expert promotions per layer must be between 0 and 64.")
        replacements = {}
        route_tile = 1 << (routes - 1).bit_length()
        promotion_counts = self.cold_pairs.new_empty((len(groups),)) if promote_cap else None
        promotion_offsets = (self.cold_pairs.new_empty((2, len(groups), promote_cap), dtype=self.torch.int64)
                             if promote_cap else None)

        def bind(kernel, grid, warps, operands):
            bindings, args = zip(*operands, strict=True)
            dynamic = tuple(i for i, binding in enumerate(bindings) if binding is not None and
                            (binding["source"] in root_dynamic or binding.get("linear_source") in root_dynamic))
            static_roots = {bindings[i]["source"]: arguments[bindings[i]["source"]] for i in dynamic
                            if bindings[i]["source"] not in root_dynamic}
            instance = prepare_jit_kernel(
                kernel, args, dynamic, grid=grid, contract=build_contract(warps), allocation_device=device,
                num_warps=warps, enable_fp_fusion=False,
            )
            if instance.compiled_kernel.n_spills:
                raise RuntimeContractError(f"Compact CPU expert kernel {kernel.__name__} spills registers.")
            return BoundProgram(instance, bindings, dynamic, root_dynamic, static_roots=static_roots)

        def static(*values):
            return tuple((None, value) for value in values)

        for row, (index, (layer, views)) in enumerate(groups.items()):
            if not 0 <= layer < self.layers:
                raise RuntimeContractError("Compact CPU expert group layer is out of range.")

            def pointer(name, views=views):
                root, dtype, offset, linear = views[name]
                binding = dict(kind="pointer", source=root_names.index(root), byte_offset=offset, dtype=dtype)
                if linear is not None:
                    binding.update(linear_source=signature.index(f"dim_{linear['symbol']}"),
                                   linear_stride_bytes=linear["stride_bytes"])
                return binding, project_arguments((binding,), arguments)[0]

            promotion = ((promotion_counts[row], promotion_offsets[0, row], promotion_offsets[1, row])
                         if promote_cap else (None, None, None))
            counts, ids, table, layers = map(pointer, ("counts", "ids", "expert_offsets", "layer_desc"))
            replacements[index] = bind(
                plan_cpu_routes_m8, (1,), specs[index]["num_warps"],
                (ids, layers, table, *(pointer(name) for name in _ROUTE if name != "cold_dest"),
                 *static(self.cold_pairs, *promotion, layer), active_tokens,
                 *static(self.layers, layout.num_experts, layout.top_k, routes, route_tile, promote_cap)),
            )
            gather = specs[index + 1]
            replacements[index + 1] = (
                bind(gather_cpu_promotions, gather["grid"], gather["num_warps"],
                     static(self.bank, *promotion, layout.slot_bytes, gather["num_warps"], PROMOTION_TILE_BYTES))
                if promote_cap else None
            )
            replacements[index + 2] = bind(
                publish_quantize_m8, (max_tokens,), 4,
                (pointer("hidden"), ids, pointer("scores"), layers, table,
                 *(pointer(name) for name in _ROUTE if name not in ("experts", "cold_dest")),
                 *(pointer(name) for name in _QUANT),
                 *static(self.hidden, self.plan, self.doorbell, self.abort_word, self.epoch, self.arrived, layer),
                 active_tokens, *static(self.layers, layout.num_experts, layout.top_k, layout.hidden_dim,
                                        routes, route_tile)),
            )
            return_parts = _compact_cpu_phase_count(specs, index) == 9
            replacements[index + 6] = bind(
                combine_cpu_m8, (max_tokens, -(-layout.hidden_dim // COMBINE_TILE)), 4,
                (pointer("parts"), *static(self.output), pointer("result"), *static(self.cold_pairs), counts,
                 *static(self.epoch, self.done, self.abort_word, layer), active_tokens,
                 *static(self.layers, layout.hidden_dim, layout.top_k, COMBINE_TILE, return_parts)),
            )
            replacements[index + 7] = replacements[index + 8] = None
            if not return_parts:
                replacements[index + 9] = None
        return replacements
