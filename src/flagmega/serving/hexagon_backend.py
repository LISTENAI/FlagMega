# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Text generation over FlagMega artifacts on a Hexagon cDSP (FastRPC).

The decoder may be split into pipelined artifacts (importer ``part`` prefix /
suffix) when one DSP session cannot map every weight: each artifact runs in
its own cDSP session and the hidden state passes between them. Every buffer
is dmabuf shared with the DSP; a token is one synchronous launch per part.
Prefill: with prefill artifacts (importer execution_phase="prefill", one
chunk of tokens per call, the same layer split) each part's decode and
prefill programs are one DSP library (libflagmega_programs.so in the first
prefill set's artifact, codegen.cpp.build.build_hexagon_program_library:
the decode source, then one source per set) in one session, on one rdata
buffer and the same state buffers, so a prompt streams the weights once per
chunk. Several sets of different chunk sizes cover a prompt with the largest
chunks that fit; the prompt's last token (whose logits are sampled) and
whatever no chunk covers run on the decode parts.
Without them prefill is a token scan of the one-token entries. The recurrent
(GDN) state cannot be rewound, so a rewind to a shorter prefix resets the
sessions and replays that prefix.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .sampling import SamplingConfig, sample_logits

_MEMCPY_POOL: ThreadPoolExecutor | None = None
_PRESTAGE_POOL: ThreadPoolExecutor | None = None
_PLE_PREFETCH_POOL: ThreadPoolExecutor | None = None


_NT_COPY_FN = None
_NT_COPY_PROBED = False


def _host_total_ram_gb() -> float:
    """Return total physical host RAM in GiB (0.0 if unavailable)."""
    try:
        if os.name == "nt":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / float(1 << 30)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            psize = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and psize > 0:
                return float(pages * psize) / float(1 << 30)
    except Exception:
        pass
    return 0.0


def _get_nt_copy_fn():
    """Return ctypes callable `flagmega_fast_copy_nt(dst, src, nbytes, workers)` if available."""
    global _NT_COPY_FN, _NT_COPY_PROBED
    if _NT_COPY_PROBED:
        return _NT_COPY_FN
    _NT_COPY_PROBED = True
    try:
        dll = HostQwen4SuffixPart._dll_cache
        if dll is None:
            dll = HostQwen4SuffixPart._load_dll()
        fn = getattr(dll, "flagmega_fast_copy_nt", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            fn.restype = None
            _NT_COPY_FN = fn
    except Exception:
        _NT_COPY_FN = None
    return _NT_COPY_FN


def _fast_memmove(dst_addr: int, src_addr: int, nbytes: int, *, max_workers: int | None = None) -> None:
    """Multi-threaded non-temporal memcpy for large overflow rdata staging (>= 64 MiB)."""
    if nbytes < (64 << 20):
        ctypes.memmove(dst_addr, src_addr, nbytes)
        return
    global _MEMCPY_POOL
    default_w = min(8, os.cpu_count() or 4)
    workers = default_w if max_workers is None else max(1, min(default_w, int(max_workers)))
    nt_copy = _get_nt_copy_fn() if os.environ.get("FLAGMEGA_HEXAGON_NT_COPY", "1") != "0" else None
    if nt_copy is not None:
        nt_copy(dst_addr, src_addr, nbytes, workers)
        return
    if workers <= 1:
        ctypes.memmove(dst_addr, src_addr, nbytes)
        return
    if _MEMCPY_POOL is None:
        _MEMCPY_POOL = ThreadPoolExecutor(max_workers=default_w)
    chunk = ((nbytes + workers - 1) // workers + 4095) & ~4095
    futs = []
    for off in range(0, nbytes, chunk):
        sz = min(chunk, nbytes - off)
        futs.append(_MEMCPY_POOL.submit(ctypes.memmove, dst_addr + off, src_addr + off, sz))
    for f in futs:
        f.result()


SOURCE_LAYOUT = "sha256-source-layout/v1"


def read_rdata(artifact, manifest, view, module=None):
    """Write an artifact's readonly pool into view (host-mapped uint8 bytes).

    A source-layout index (rdata index v5: a GGUF or safetensors build records
    its weights as checkpoint byte ranges and leaves them as holes in the
    image) is fused from the artifact's source snapshots, verified first, as
    FlagMega's other runtimes load it (runtime/source_rdata.load_source_rdata).
    """
    from flagmega.artifacts import read_rdata_index
    assets = Path(artifact) / "assets"
    if read_rdata_index(assets).get("digest_kind") != SOURCE_LAYOUT:
        with open(Path(artifact) / manifest["rdata"]["image"], "rb") as image:
            image.readinto(memoryview(view.numpy()))
        return
    from flagmega.artifacts import load_artifact, verify_rdata
    from flagmega.runtime.memory.source_rdata import load_source_rdata
    if module is None:
        _, module = load_artifact(artifact, verify_rdata_payload=False)
    index = verify_rdata(assets, module=module, segment=0, reuse_source_proofs=True)
    size = int(index["segment_nbytes"])
    if int(index.get("chip_count", 1)) != 1 or size > view.numel():
        raise ValueError(f"{artifact}: its rdata ({size} bytes, {index.get('chip_count')} chips) does not fit "
                         f"the {view.numel()}-byte pool")
    load_source_rdata(assets, index, module, chip=0, device="cpu", pool=view.narrow(0, 0, size))


def _state_tensors(ref_type, paged_state=None):
    """Host tensors for one RefType entry parameter, in field order.

    The paged-attention reference gets its initial cache bookkeeping (block
    table, sequence lengths, ...); every other state starts at zero, stored as
    raw bytes of the packed field type (vector lanes included)."""
    import torch
    tensors = []
    for field_name, field_type in ref_type.fields:
        if paged_state is not None:
            tensors.append(getattr(paged_state, field_name))
            continue
        dtype = field_type.dtype
        lanes = 1
        if hasattr(dtype, "lanes"):
            for lane in dtype.lanes:
                lanes *= int(lane)
            dtype = dtype.elem_type
        elements = lanes
        for extent in field_type.shape:
            elements *= int(extent.fixed_value)
        tensors.append(torch.zeros(elements, dtype=getattr(torch, dtype.value)))
    return tensors


def _local_type(value_type):
    return getattr(value_type, "tensor", value_type)


class HexagonPart:
    """One artifact in one cDSP session: its states, results and pools in dmabuf."""

    def _build_host_tensors(self, module, signature, pools, artifact):
        import torch

        from flagmega.abi.states.paged_attention import create_paged_attention_state
        from flagmega.ir import RefType
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        entry = module.function_map[module.entry]
        parameter_types = [_local_type(module.node_map[p].type) for p in entry.parameters]
        host, position, capacity, ref_names, paged_ref_names = {}, 0, None, [], set()
        for value_type in parameter_types:
            is_state = isinstance(value_type, RefType)
            if is_state:
                paged = None
                if value_type.name == "paged_attention_kv_cache":
                    config = paged_attention_state_config_from_type(value_type)
                    paged, capacity = create_paged_attention_state(config), config.max_sequence_length
                tensors = _state_tensors(value_type, paged)
            else:
                dtype = getattr(torch, value_type.dtype.value)
                tensors = [torch.zeros(tuple(d.fixed_value for d in value_type.shape), dtype=dtype)]
            for tensor in tensors:
                host[signature[position]] = tensor
                if is_state:
                    ref_names.append(signature[position])
                    if value_type.name == "paged_attention_kv_cache":
                        paged_ref_names.add(signature[position])
                position += 1
        outputs = [
            t for t in (_local_type(module.node_map[v].type) for v in entry.outputs) if not isinstance(t, RefType)
        ]
        results = [name for name in signature[position:] if name not in pools]
        if len(results) != len(outputs):
            raise ValueError(f"{artifact}: signature {signature} does not match {len(outputs)} entry outputs.")
        for name, value_type in zip(results, outputs, strict=True):
            host[name] = torch.zeros(
                tuple(d.fixed_value for d in value_type.shape),
                dtype=getattr(torch, value_type.dtype.value),
            )
        return host, capacity, results, set(ref_names), paged_ref_names

    def _resolve_shared_rdata(self, artifact, manifest, module, pools, shared_states):
        if shared_states is None or "rdata" not in pools or "rdata" not in shared_states._signature:
            return None
        owner = shared_states.views["rdata"]
        nbytes = int(pools["rdata"]["nbytes"])
        digest = (manifest["rdata"].get("sha256"), manifest["rdata"].get("nbytes"))
        owner_rdata = shared_states.manifest.get("rdata", {})
        owner_digest = (owner_rdata.get("sha256"), owner_rdata.get("nbytes"))
        if digest[0] is not None and digest == owner_digest:
            shared_states._prefix_rdata.add(digest)
        elif digest[0] is None or digest not in shared_states._prefix_rdata:
            from flagmega.artifacts import read_rdata_index
            index = read_rdata_index(artifact / "assets")
            if index.get("digest_kind") == SOURCE_LAYOUT:
                import torch
                fused = torch.zeros(int(index["segment_nbytes"]), dtype=torch.uint8)
                read_rdata(artifact, manifest, fused, module)
                mine = fused.numpy().tobytes()
            else:
                with open(artifact / manifest["rdata"]["image"], "rb") as image:
                    mine = image.read()
            if len(mine) > owner.numel() or mine != owner[:len(mine)].numpy().tobytes():
                raise ValueError(f"{artifact}: its rdata is not a prefix of the shared part's.")
            shared_states._prefix_rdata.add(digest)
        if nbytes > owner.numel():
            raise ValueError(f"{artifact}: its rdata pool exceeds the shared part's.")
        return shared_states.buffer("rdata"), owner

    def _configure_host_access(self, signature, pools, state_names, shared_states, shared_pools):
        for (buffer, _), name in zip(self.arguments, signature, strict=True):
            pool = pools.get(name)
            if buffer is None:
                continue
            shared = (
                (shared_states is not None and (name in state_names or name == "rdata"))
                or (shared_pools is not None and pool is not None and pool["storage"] in shared_pools)
                or (self._overflow_slot is not None and name == "rdata")
            )
            host_io_names = (self.first_name, "last_row", "ple_rows")
            if name not in host_io_names and name not in self.results and not shared:
                self.session.set_host_access(buffer, False)
            elif not shared and os.name == "nt" and os.environ.get("FLAGMEGA_HEXAGON_DIR_SYNC", "1") == "1":
                if name in host_io_names and name not in self.results:
                    self.session.set_host_access(buffer, 2)  # host->DSP input-only
                elif name in self.results and name != self.first_name:
                    self.session.set_host_access(buffer, 3)  # DSP->host output-only

    def _allocate_buffers(self, signature, pools, host, artifact, manifest, module, state_names, paged_ref_names,
                          unused_paged, shared_states, shared_rdata, rdata_buffer, shared_pools, rdata_preloaded):
        allocated = {}
        for name in sorted(signature, key=lambda item: item != "rdata"):
            pool = pools.get(name)
            if unused_paged and name in paged_ref_names:
                buffer, view = None, host[name]
            elif shared_states is not None and name in state_names:
                buffer, view = shared_states.buffer(name), shared_states.views[name]
            elif shared_rdata is not None and name == "rdata":
                buffer, view = shared_rdata
            elif pool is None:
                value = host[name]
                buffer = self.session.allocate(value.numel() * value.element_size())
                view = buffer.tensor(value.dtype, tuple(value.shape))
                view.copy_(value)
            else:
                if rdata_buffer is not None and pool["storage"] == "rdata":
                    buffer = rdata_buffer
                elif shared_pools is not None and pool["storage"] in shared_pools:
                    buffer = shared_pools[pool["storage"]]
                else:
                    buffer = self.session.allocate(int(pool["nbytes"]))
                view = buffer.tensor()
                if pool["storage"] == "rdata":
                    if not rdata_preloaded:
                        read_rdata(artifact, manifest, view, module)
                elif shared_pools is None or pool["storage"] not in shared_pools:
                    view.zero_()
            self.views[name] = view
            allocated[name] = buffer
        self.arguments = [
            (allocated[name], self._rdata_offset if name == "rdata" else 0)
            for name in signature
        ]

    def __init__(self, index, artifact, library, shared_states=None, program=0, session=None, rdata_buffer=None,
                 shared_pools=None, rdata_preloaded=False, rdata_offset=0, overflow_slot=None, overflow_id=None,
                 overflow_host=None, overflow_nbytes=0, shared_dummy_paged=None):
        """``shared_states``: another part over the same layers whose state
        buffers, rdata buffer (when this artifact's rdata is a byte prefix of
        its) and session this part uses: ``program`` of that part's
        multi-program library. ``session``: an open session (another part's)
        whose library holds this part as ``program``, with this part's own
        states and rdata (several layer ranges in one cDSP process, each rdata
        its own mapping). rdata_buffer: a buffer of session already
        allocated for this part's rdata pool (a caller mapping every part's
        rdata before any state, so large states cannot split the address
        regions the rdata mappings need)."""
        from flagmega.artifacts import load_artifact
        from flagmega.runtime.device.hexagon import HexagonSession

        artifact = Path(artifact)
        manifest, module = load_artifact(artifact, verify_rdata_payload=False)
        self.target = str(manifest.get("target"))
        if not self.target.startswith("hexagon-") or manifest.get("codegen_backend") != "cpp":
            raise ValueError(f"{artifact} is not a Hexagon C++ artifact (target {self.target!r}).")
        binding = manifest["codegen"]["runtime_binding"]
        signature = list(binding["signature"])
        pools = {pool["name"]: pool for pool in binding["pools"]}
        host, self.capacity, self.results, state_names, paged_ref_names = self._build_host_tensors(
            module, signature, pools, artifact
        )
        self.first_name = signature[0]
        self.metadata, self.manifest, self.artifact = module.metadata, manifest, artifact
        if "last_row" in host:
            host["last_row"].fill_(int(module.metadata.get("tokens_per_call", 1)) - 1)
        layer_types = tuple(module.metadata.get("layer_types") or ())
        unused_paged = bool(layer_types) and "full_attention" not in layer_types and bool(paged_ref_names)
        active_state_names = state_names - paged_ref_names if unused_paged else state_names
        if shared_states is not None:
            if set(shared_states._initial) != active_state_names:
                raise ValueError(f"{artifact}: its state arguments differ from the part it shares them with.")
            for name in active_state_names:
                if (tuple(shared_states.views[name].shape) != tuple(host[name].shape)
                        or shared_states.views[name].dtype != host[name].dtype):
                    raise ValueError(f"{artifact}: state {name!r} differs from the shared part's.")
        self._initial = {} if shared_states is not None else {
            name: host[name].clone() for name in active_state_names
        }
        self.program = program
        self._prefix_rdata = set()
        self._aliased_input = False
        self._overflow_slot = shared_states._overflow_slot if shared_states is not None else overflow_slot
        self._overflow_id = shared_states._overflow_id if shared_states is not None else overflow_id
        self._overflow_host = shared_states._overflow_host if shared_states is not None else overflow_host
        self._overflow_nbytes = shared_states._overflow_nbytes if shared_states is not None else int(overflow_nbytes)
        self._rdata_offset = shared_states._rdata_offset if shared_states is not None else int(rdata_offset)
        self._owns_session = shared_states is None and session is None
        if session is not None and shared_states is not None:
            raise ValueError("A part takes either shared_states or a session, not both.")
        self.session = (session if session is not None else
                        HexagonSession(library, session=index) if shared_states is None else shared_states.session)
        shared_rdata = self._resolve_shared_rdata(artifact, manifest, module, pools, shared_states)
        self.views, self.arguments, self._signature = {}, [], signature
        try:
            self._allocate_buffers(
                signature, pools, host, artifact, manifest, module, state_names, paged_ref_names,
                unused_paged, shared_states, shared_rdata, rdata_buffer, shared_pools, rdata_preloaded,
            )
            self._configure_host_access(signature, pools, state_names, shared_states, shared_pools)
        except BaseException:
            if self._owns_session:
                self.session.close()
            raise
        self.dsp_us = self.host_us = 0.0

    def buffer(self, name):
        return self.arguments[self._signature.index(name)][0]

    def _stage_overflow_in(self, *, max_workers=None, from_bg: bool = False):
        slot = getattr(self, "_overflow_slot", None)
        if slot is None:
            return
        if not from_bg:
            fut = slot.pop("inflight", None)
            if fut is not None:
                fut.result()
        if slot["resident"] != self._overflow_id:
            buf = slot["buffer"]
            nbytes = self._overflow_nbytes
            _fast_memmove(buf.address, int(self._overflow_host.ctypes.data), nbytes, max_workers=max_workers)
            if not (os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_DIRECT", "1") == "1" and nbytes >= (64 << 20)):
                self.session.sync_range(buf, 0, nbytes, to_host=False)
            slot["resident"] = self._overflow_id

    def _snapshot_overflow_if_needed(self):
        slot = getattr(self, "_overflow_slot", None)
        if slot is None:
            return
        key = (self._overflow_id, self.program)
        if key not in slot["warmed_programs"]:
            buf = slot["buffer"]
            nbytes = self._overflow_nbytes
            if not (os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_DIRECT", "1") == "1" and nbytes >= (64 << 20)):
                self.session.sync_range(buf, 0, nbytes, to_host=True)
            _fast_memmove(int(self._overflow_host.ctypes.data), buf.address, nbytes)
            slot["warmed_programs"].add(key)

    def run(self, first, flags=0, valid=None, ple_rows=None):
        """One launch; returns the result views (aliasing the dmabuf memory). ``valid``: of a prefill
        chunk's rows, the leading ones that are prompt tokens (the rest are padding, launch flags 4-13)."""
        if not getattr(self, "_aliased_input", False):
            self.views[self.first_name].copy_(first.reshape(self.views[self.first_name].shape))
        if ple_rows is not None and "ple_rows" in self.views:
            self.views["ple_rows"].copy_(ple_rows.reshape(self.views["ple_rows"].shape))
        rows = int(self.metadata.get("tokens_per_call", 1))
        if valid is not None and valid != rows:
            if not 0 < valid < rows or valid > 0x3ff:
                raise ValueError(f"{valid} valid rows of a {rows}-row call.")
            flags = int(flags) | (int(valid) << 4)
        if "last_row" in self.views:
            self.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
        self._stage_overflow_in()
        status, dsp_us, host_us = self.session.launch(self.arguments, self.program | (int(flags) << 16))
        if status:
            raise RuntimeError(f"Hexagon entry returned {status}.")
        self._snapshot_overflow_if_needed()
        self.dsp_us, self.host_us = dsp_us, host_us
        return [self.views[name] for name in self.results]

    def reset(self):
        slot = getattr(self, "_overflow_slot", None)
        if slot is not None:
            fut = slot.pop("inflight", None)
            if fut is not None:
                fut.result()
        buffers = {name: buffer for (buffer, _), name in zip(self.arguments, self._signature, strict=True)}
        for name, value in self._initial.items():
            self.session.set_host_access(buffers[name], True)
            self.views[name].copy_(value)
            self.session.set_host_access(buffers[name], False)

    def close(self):
        slot = getattr(self, "_overflow_slot", None)
        if slot is not None:
            fut = slot.pop("inflight", None)
            if fut is not None:
                fut.result()
        if self._owns_session:
            self.session.close()


def _wire_session_chains(chain):
    """Group consecutive parts sharing a HexagonSession into zero-copy chained runs.

    For adjacent parts (prev, nxt) in the same session, aliases nxt's input hidden
    buffer directly to prev's output hidden buffer and marks it device-only so
    intermediate hidden states never cross CPU cache or FastRPC boundaries."""
    runs = []
    prev_all = None
    for part in chain:
        aliased = False
        if prev_all is not None and prev_all.session is part.session and len(prev_all.results) == 1:
            out_name = prev_all.results[0]
            in_name = part.first_name
            if (prev_all.views[out_name].shape == part.views[in_name].shape
                    and prev_all.views[out_name].dtype == part.views[in_name].dtype):
                out_buf = prev_all.buffer(out_name)
                old_in_buf = part.buffer(in_name)
                in_idx = part._signature.index(in_name)
                part.arguments[in_idx] = (out_buf, 0)
                part.views[in_name] = prev_all.views[out_name]
                part._aliased_input = True
                if old_in_buf is not out_buf:
                    part.session.free(old_in_buf)
                part.session.set_host_access(out_buf, False)
                aliased = True
        can_chain = (
            aliased
            and runs
            and runs[-1][-1] is prev_all
            and getattr(part, "_overflow_slot", None) is None
            and getattr(prev_all, "_overflow_slot", None) is None
        )
        if can_chain:
            runs[-1].append(part)
            # Ping-pong reuse of dead intermediate hidden buffers across sequential parts
            # (p2.out reuses p0.out while reading p1.out), saving (N-2) hidden dmabufs.
            if (len(runs[-1]) >= 3 and part is not chain[-1] and len(part.results) == 1):
                prev2 = runs[-1][-3]
                p_out = part.results[0]
                p2_out = prev2.results[0]
                out_buf = prev_all.buffer(prev_all.results[0])
                if (prev2.views[p2_out].shape == part.views[p_out].shape
                        and prev2.views[p2_out].dtype == part.views[p_out].dtype):
                    reuse_buf = prev2.buffer(p2_out)
                    old_out_buf = part.buffer(p_out)
                    if reuse_buf is not out_buf and old_out_buf is not reuse_buf:
                        out_idx = part._signature.index(p_out)
                        part.arguments[out_idx] = (reuse_buf, 0)
                        part.views[p_out] = prev2.views[p2_out]
                        part.session.free(old_out_buf)
        else:
            runs.append([part])
        prev_all = part
    return runs


class HostQwen4SuffixPart:
    """Host ARM64 NEON execution of a 0-layer Qwen4 output_hc + Q8_0 lm_head suffix artifact.

    Uses zero MCDM dmabuf and zero overflow staging: loads the artifact's rdata.bin once
    into regular host RAM and runs exact FP32 output_hc + 15-bit int16_block32 Q8_0 GEMV
    via ``flagmega_host_head.dll`` (~9-13 ms on 12-core ARM64)."""

    _dll_cache = None

    @classmethod
    def _load_dll(cls):
        if cls._dll_cache is not None:
            return cls._dll_cache
        candidates = []
        env_path = os.environ.get("FLAGMEGA_HEXAGON_HOST_HEAD_LIBRARY")
        if env_path:
            candidates.append(Path(env_path))
        host_lib = os.environ.get("FLAGMEGA_HEXAGON_HOST_LIBRARY")
        if host_lib:
            candidates.append(Path(host_lib).parent / "flagmega_host_head.dll")
        for cand in candidates:
            if cand.is_file():
                dll = ctypes.CDLL(str(cand), winmode=0) if os.name == "nt" else ctypes.CDLL(str(cand))
                dll.flagmega_qwen4_host_suffix.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
                ]
                dll.flagmega_qwen4_host_suffix.restype = ctypes.c_int32
                cls._dll_cache = dll
                return dll
        raise FileNotFoundError(
            f"flagmega_host_head.dll not found in {[str(c) for c in candidates]}. "
            "Set FLAGMEGA_HEXAGON_HOST_HEAD_LIBRARY or build flagmega_host_head_win.cpp."
        )

    def __init__(self, index, artifact, *, shared_weights=None):
        import numpy as np
        import torch

        self.index = index
        self.artifact = Path(artifact)
        self.manifest = json.loads((self.artifact / "artifact.json").read_text())
        self.metadata = self.manifest["metadata"]
        self.session = None
        self.program = -1
        self.capacity = None
        self.first_name = "hidden"
        self.results = ["logits", "next_token"]
        self.dsp_us = 0.0
        self.host_us = 0.0

        self.hc_count = int(self.metadata["hc_count"])
        self.hidden = int(self.metadata["hidden_size"])
        self.hc_width = int(self.metadata["hc_width"])
        self.vocab = int(self.metadata["vocab_size"])
        self.eps = 1e-6

        if shared_weights is not None:
            self._rdata = shared_weights._rdata
            self._offsets = shared_weights._offsets
            self.hc_low_rank = shared_weights.hc_low_rank
        else:
            rdata_idx = json.loads((self.artifact / self.manifest["rdata"]["index"]).read_text())
            entries = rdata_idx["entries"]
            off_norm = off_down = off_up = off_lm = None
            low_rank = 256
            for e in entries:
                buf_name = e["buffer"]
                if "output_hc_down" in buf_name:
                    off_down = int(e["offset"])
                    low_rank = int(e["shape"][0]) * 32
                elif "output_hc_up" in buf_name:
                    off_up = int(e["offset"])
                elif "w_lm_head_weight" in buf_name or "w_model_embed_tokens_weight" in buf_name:
                    off_lm = int(e["offset"])
                elif int(e["nbytes"]) == self.hc_width * 4 and off_norm is None:
                    off_norm = int(e["offset"])
            if None in (off_norm, off_down, off_up, off_lm):
                raise RuntimeError(f"Could not locate Qwen4 output_hc/lm_head rdata entries in {self.artifact}")
            self._rdata = np.fromfile(self.artifact / self.manifest["rdata"]["image"], dtype=np.uint8)
            self._offsets = (off_norm, off_down, off_up, off_lm)
            self.hc_low_rank = low_rank

        self._dll = self._load_dll()
        self._logits_np = np.zeros((1, self.vocab), dtype=np.float32)
        self._token_np = np.zeros((1,), dtype=np.int32)
        self._logits_t = torch.from_numpy(self._logits_np)
        self._token_t = torch.from_numpy(self._token_np)
        self.views = {"logits": self._logits_t, "next_token": self._token_t}

    def run(self, first, flags=0, valid=None, ple_rows=None):
        if (int(flags) & 1) != 0:
            self.dsp_us = 0.0
            self.host_us = 0.0
            return [self._logits_t, self._token_t]
        t0 = time.perf_counter()
        rows = int(self.metadata.get("tokens_per_call", 1))
        if rows == 1 and first.is_contiguous():
            row_t = first
        else:
            row_idx = (rows if valid is None else int(valid)) - 1
            row_t = first.reshape(rows, self.hc_width)[row_idx].contiguous()
        base = int(self._rdata.ctypes.data)
        off_norm, off_down, off_up, off_lm = self._offsets
        top1 = self._dll.flagmega_qwen4_host_suffix(
            int(row_t.data_ptr()),
            base + off_norm,
            base + off_down,
            base + off_up,
            base + off_lm,
            int(self._logits_np.ctypes.data),
            self.hc_count,
            self.hidden,
            self.hc_low_rank,
            self.vocab,
            self.eps,
        )
        self._token_np[0] = int(top1)
        self.dsp_us = 0.0
        self.host_us = (time.perf_counter() - t0) * 1e6
        return [self._logits_t, self._token_t]

    def reset(self):
        return None

    def close(self):
        return None


def _is_skippable_suffix(part, is_last_run: bool, flags: int) -> bool:
    return (
        is_last_run
        and (int(flags) & 1) != 0
        and part.metadata.get("model_part") == "suffix"
        and int(part.metadata.get("num_hidden_layers", -1)) == 0
    )


def _maybe_start_prestage(target_part, is_last_run: bool, flags: int):
    """Kick off async background prestaging into target_part's shared overflow slot."""
    global _PRESTAGE_POOL
    slot = getattr(target_part, "_overflow_slot", None)
    if (
        slot is None
        or slot.get("inflight") is not None
        or slot["resident"] == target_part._overflow_id
        or (target_part._overflow_id, target_part.program) not in slot["warmed_programs"]
        or _is_skippable_suffix(target_part, is_last_run, flags)
        or os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_DIRECT", "1") != "1"
        or os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_PRESTAGE", "1") == "0"
        or target_part._overflow_nbytes < (64 << 20)
    ):
        return None
    if _PRESTAGE_POOL is None:
        _PRESTAGE_POOL = ThreadPoolExecutor(max_workers=1)
    pw_env = os.environ.get("FLAGMEGA_HEXAGON_PRESTAGE_WORKERS", "").strip()
    pw = int(pw_env) if pw_env else None
    fut = _PRESTAGE_POOL.submit(target_part._stage_overflow_in, max_workers=pw, from_bg=True)
    slot["inflight"] = fut
    return fut


def _run_pipeline_chain(runs, first, flags=0, valid=None, ple_rows=None):
    """Execute a chain of HexagonPart runs, using session.launch_chain for multi-part runs."""
    value = first
    rest = ()
    n_runs = len(runs)
    ov_indices = [
        i for i, r in enumerate(runs)
        if len(r) == 1 and getattr(r[0], "_overflow_slot", None) is not None
    ]
    first_ov = runs[ov_indices[0]][0] if len(ov_indices) >= 2 else None
    last_ov_idx = ov_indices[-1] if len(ov_indices) >= 2 else -1
    for run_idx, run in enumerate(runs):
        if len(run) == 1:
            part = run[0]
            if _is_skippable_suffix(part, run_idx == n_runs - 1, flags):
                part.dsp_us = 0.0
                part.host_us = 0.0
                outputs = [part.views[name] for name in part.results]
                value, *rest = outputs
                continue
            value, *rest = part.run(value, flags, valid=valid, ple_rows=ple_rows)
            # On non-final prefill chunks (flags & 1: host suffix skipped), start prestaging the
            # first overflow part right after the last overflow part finishes (overlaps p17 + next
            # chunk's Chain 1 with zero CPU suffix contention). On decode, let HostQwen4SuffixPart
            # use 100% of CPU DRAM bandwidth solo, then prestage during Chain 1 / Chain 2.
            if run_idx == last_ov_idx and first_ov is not None and (int(flags) & 1) != 0:
                _maybe_start_prestage(first_ov, False, flags)
            continue
        p0 = run[0]
        if not getattr(p0, "_aliased_input", False):
            p0.views[p0.first_name].copy_(value.reshape(p0.views[p0.first_name].shape))
        segments = []
        for p in run:
            if ple_rows is not None and "ple_rows" in p.views:
                p.views["ple_rows"].copy_(ple_rows.reshape(p.views["ple_rows"].shape))
            rows = int(p.metadata.get("tokens_per_call", 1))
            p_flags = int(flags)
            if valid is not None and valid != rows:
                if not 0 < valid < rows or valid > 0x3ff:
                    raise ValueError(f"{valid} valid rows of a {rows}-row call.")
                p_flags |= int(valid) << 4
            if "last_row" in p.views:
                p.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
            segments.append((p.arguments, p.program | (p_flags << 16)))
        # Overlap CPU memcpy of the next overflow part while the DSP runs this non-overflow chain.
        if run_idx + 1 < n_runs and len(runs[run_idx + 1]) == 1:
            _maybe_start_prestage(runs[run_idx + 1][0], run_idx + 1 == n_runs - 1, flags)
        status, dsp_us, host_us = p0.session.launch_chain(segments)
        if status:
            raise RuntimeError(f"Hexagon chained entry returned {status}.")
        for p in run:
            p.dsp_us = 0.0
            p.host_us = 0.0
        p0.dsp_us, p0.host_us = dsp_us, host_us
        last = run[-1]
        outputs = [last.views[name] for name in last.results]
        value, *rest = outputs
    return value, rest


def _artifact_target(artifact) -> str:
    return str(json.loads((Path(artifact) / "artifact.json").read_text(encoding="utf-8")).get("target", ""))


class HexagonPipelineBackend:
    """The serving backend interface (append/sample/rewind/reset/info/close) on cDSP sessions."""

    def _init_per_part_sessions(self, parsed_parts, sets):
        for index, (artifact, library) in enumerate(parsed_parts):
            if sets:
                library = Path(sets[0][index]) / "libflagmega_programs.so"
                if not library.is_file():
                    raise ValueError(
                        f"{library} is missing: build it with build_hexagon_program_library "
                        "from the decode and prefill sources."
                    )
            if library is None:
                manifest = json.loads((artifact / "artifact.json").read_text())
                library = artifact / manifest["codegen"]["library"]
            self.parts.append(HexagonPart(index, artifact, library))
        self.prefill_sets = {}
        for number, artifacts in enumerate(sets):
            chain = [
                HexagonPart(index, artifact, None, shared_states=self.parts[index], program=1 + number)
                for index, artifact in enumerate(artifacts)
            ]
            chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
            self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)

    @staticmethod
    def _normalize_session_groups(session_groups, num_parts):
        normalized_groups, covered = [], []
        for g in session_groups:
            if (isinstance(g, tuple) and len(g) == 2
                    and isinstance(g[0], (str, Path)) and not isinstance(g[1], (str, Path))):
                g_lib, g_indices = Path(g[0]), [int(i) for i in g[1]]
            else:
                g_lib, g_indices = None, [int(i) for i in g]
            if not g_indices:
                raise ValueError("Each session group must contain at least one part index.")
            normalized_groups.append((g_lib, g_indices))
            covered.extend(g_indices)
        if sorted(covered) != list(range(num_parts)):
            raise ValueError(
                f"session_groups must partition part indices 0..{num_parts - 1}, got {covered}."
            )
        return normalized_groups

    @staticmethod
    def _resolve_group_library(g_lib, g_indices, parsed_parts, sets):
        if g_lib is None:
            first_art, first_lib = parsed_parts[g_indices[0]]
            if first_lib is not None:
                g_lib = first_lib
            elif sets:
                g_lib = Path(sets[0][g_indices[0]]) / "libflagmega_programs.so"
            else:
                manifest = json.loads((first_art / "artifact.json").read_text())
                g_lib = first_art / manifest["codegen"]["library"]
        if not Path(g_lib).is_file():
            raise ValueError(f"Shared session library {g_lib} is missing.")
        return Path(g_lib)

    @staticmethod
    def _detect_host_suffix_parts(g_indices, parsed_parts, host_suffix):
        use_host_suffix = (
            bool(host_suffix)
            if host_suffix is not None
            else os.environ.get("FLAGMEGA_HEXAGON_HOST_SUFFIX", "0") == "1"
        )
        if not use_host_suffix:
            return set()
        found = set()
        for idx in g_indices:
            m_hs = json.loads((parsed_parts[idx][0] / "artifact.json").read_text())["metadata"]
            if (m_hs.get("model_type") == "qwen4_moe" and m_hs.get("model_part") == "suffix"
                    and int(m_hs.get("num_hidden_layers", -1)) == 0):
                found.add(idx)
        return found

    @staticmethod
    def _allocate_group_overflow(sess, group_ov, parsed_parts, rdata_bufs):
        ov_slot, ov_hosts, ov_nbytes = None, {}, {}
        if not group_ov:
            return ov_slot, ov_hosts, ov_nbytes
        import numpy as np
        max_ov = 0
        for idx in group_ov:
            artifact = parsed_parts[idx][0]
            manifest = json.loads((artifact / "artifact.json").read_text())
            pools = {p["name"]: p for p in manifest["codegen"]["runtime_binding"]["pools"]}
            if "rdata" in pools:
                nb = int(pools["rdata"]["nbytes"])
                ov_nbytes[idx] = nb
                max_ov = max(max_ov, nb)
                ov_hosts[idx] = np.fromfile(artifact / manifest["rdata"]["image"], dtype=np.uint8)
                if ov_hosts[idx].nbytes < nb:
                    padded = np.zeros(nb, dtype=np.uint8)
                    padded[:ov_hosts[idx].nbytes] = ov_hosts[idx]
                    ov_hosts[idx] = padded
        if max_ov > 0:
            slot_buf = sess.allocate(max_ov)
            sess.set_host_access(slot_buf, False)
            ov_slot = {"buffer": slot_buf, "resident": None, "warmed_programs": set()}
            for idx in group_ov:
                if idx in ov_nbytes:
                    rdata_bufs[idx] = slot_buf
        return ov_slot, ov_hosts, ov_nbytes

    @staticmethod
    def _allocate_group_rdata_and_scratch(sess, g_indices, parsed_parts, sets, overflow_set, host_suffix_set,
                                          rdata_bufs):
        delayed = os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1"
        for idx in g_indices:
            if idx in overflow_set or idx in host_suffix_set:
                continue
            artifact = parsed_parts[idx][0]
            manifest = json.loads((artifact / "artifact.json").read_text())
            pools = {p["name"]: p for p in manifest["codegen"]["runtime_binding"]["pools"]}
            if "rdata" in pools:
                buf = sess.allocate(int(pools["rdata"]["nbytes"]))
                if delayed:
                    read_rdata(artifact, manifest, buf.tensor())
                    sess.set_host_access(buf, False)
                rdata_bufs[idx] = buf
        if not delayed:
            return False, None
        max_scratch = {}
        for idx in g_indices:
            if idx in host_suffix_set:
                continue
            for art in [parsed_parts[idx][0]] + [Path(s[idx]) for s in sets]:
                m = json.loads((art / "artifact.json").read_text())
                for p in m["codegen"]["runtime_binding"]["pools"]:
                    st = p["storage"]
                    if st in ("workspace", "block_local_data"):
                        max_scratch[st] = max(max_scratch.get(st, 0), int(p["nbytes"]))
        shared_pools = {}
        for st, nb in max_scratch.items():
            buf = sess.allocate(nb)
            buf.tensor().zero_()
            sess.set_host_access(buf, False)
            shared_pools[st] = buf
        return True, shared_pools

    @staticmethod
    def _alias_prefill_hidden_buffers(chain, part, index, total_artifacts):
        if not chain or chain[-1].session is not part.session or len(chain[-1].results) != 1:
            return
        prev = chain[-1]
        out_name, in_name = prev.results[0], part.first_name
        if (prev.views[out_name].shape != part.views[in_name].shape
                or prev.views[out_name].dtype != part.views[in_name].dtype):
            return
        out_buf = prev.buffer(out_name)
        old_in_buf = part.buffer(in_name)
        part.arguments[part._signature.index(in_name)] = (out_buf, 0)
        part.views[in_name] = prev.views[out_name]
        if old_in_buf is not out_buf:
            part.session.free(old_in_buf)
        part.session.set_host_access(out_buf, False)
        if len(chain) < 2 or index + 1 >= total_artifacts or len(part.results) != 1:
            return
        prev2 = chain[-2]
        p_out, p2_out = part.results[0], prev2.results[0]
        if (prev2.session is part.session and len(prev2.results) == 1
                and prev2.views[p2_out].shape == part.views[p_out].shape
                and prev2.views[p2_out].dtype == part.views[p_out].dtype):
            reuse_buf = prev2.buffer(p2_out)
            old_out_buf = part.buffer(p_out)
            if reuse_buf is not out_buf and old_out_buf is not reuse_buf:
                part.arguments[part._signature.index(p_out)] = (reuse_buf, 0)
                part.views[p_out] = prev2.views[p2_out]
                part.session.free(old_out_buf)

    def _init_shared_sessions(self, parsed_parts, sets, session_groups, w8_enable, overflow_parts, host_suffix):
        from flagmega.runtime.device.hexagon import HexagonSession

        normalized_groups = self._normalize_session_groups(session_groups, len(parsed_parts))
        built_parts = [None] * len(parsed_parts)
        group_pos, group_shared_pools = {}, {}
        for g_idx, (g_lib, g_indices) in enumerate(normalized_groups):
            resolved_lib = self._resolve_group_library(g_lib, g_indices, parsed_parts, sets)
            sess = HexagonSession(str(resolved_lib), session=g_idx)
            self._owned_sessions.append(sess)
            rdata_bufs = {}
            host_suffix_set = self._detect_host_suffix_parts(g_indices, parsed_parts, host_suffix)
            overflow_set = {int(i) for i in (overflow_parts or ())} - host_suffix_set
            group_ov = [idx for idx in g_indices if idx in overflow_set]
            ov_slot, ov_hosts, ov_nbytes = self._allocate_group_overflow(sess, group_ov, parsed_parts, rdata_bufs)
            rdata_preloaded, shared_pools = self._allocate_group_rdata_and_scratch(
                sess, g_indices, parsed_parts, sets, overflow_set, host_suffix_set, rdata_bufs
            )
            shared_dummy_paged = {}
            for local_i, idx in enumerate(g_indices):
                artifact = parsed_parts[idx][0]
                if idx in host_suffix_set:
                    built_parts[idx] = HostQwen4SuffixPart(idx, artifact)
                    group_pos[idx] = (len(g_indices), local_i)
                    group_shared_pools[idx] = shared_pools
                    continue
                is_ov = idx in ov_hosts
                if not is_ov and idx in rdata_bufs:
                    self._w8_rdata_by_session.setdefault(id(sess), []).append(rdata_bufs[idx])
                built_parts[idx] = HexagonPart(
                    idx, artifact, None, program=local_i, session=sess,
                    rdata_buffer=rdata_bufs.get(idx), shared_pools=shared_pools,
                    rdata_preloaded=rdata_preloaded or is_ov,
                    rdata_offset=((idx + 1) << 32) if (is_ov or w8_enable) else 0,
                    overflow_slot=ov_slot if is_ov else None,
                    overflow_id=idx if is_ov else None,
                    overflow_host=ov_hosts.get(idx),
                    overflow_nbytes=ov_nbytes.get(idx, 0),
                    shared_dummy_paged=shared_dummy_paged,
                )
                group_pos[idx] = (len(g_indices), local_i)
                group_shared_pools[idx] = shared_pools
        self.parts = built_parts
        self.prefill_sets = {}
        for number, artifacts in enumerate(sets):
            chain = []
            for index, artifact in enumerate(artifacts):
                if isinstance(self.parts[index], HostQwen4SuffixPart):
                    chain.append(HostQwen4SuffixPart(index, artifact, shared_weights=self.parts[index]))
                    continue
                g_size, local_i = group_pos[index]
                part = HexagonPart(
                    index, artifact, None, shared_states=self.parts[index],
                    program=(1 + number) * g_size + local_i, shared_pools=group_shared_pools.get(index),
                )
                self._alias_prefill_hidden_buffers(chain, part, index, len(artifacts))
                chain.append(part)
            chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
            self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)

    def _register_w8a8_arenas(self, w8_enable: bool, w8_mb_env: str | None) -> None:
        if not (w8_enable and w8_mb_env != "0" and self.prefill_tokens >= 128):
            return
        total_rdata = sum(
            int(p.manifest.get("rdata", {}).get("nbytes", 0)) for p in self.parts if p.session is not None
        )
        dense_only_large = w8_mb_env is None and total_rdata > (4608 << 20) and _host_total_ram_gb() >= 40.0
        if not (w8_mb_env is not None or total_rdata <= (4608 << 20) or dense_only_large):
            return
        delayed_mode = os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1"
        pf_chain = self.prefill_sets.get(self.prefill_tokens, ())
        sess_parts: dict[int, list[Any]] = {}
        for p in pf_chain:
            if p.session is not None:
                sess_parts.setdefault(id(p.session), []).append(p)
        for parts_in_sess in sess_parts.values():
            self._register_session_w8a8_arena(
                parts_in_sess, total_rdata, dense_only_large, delayed_mode, w8_mb_env
            )

    @staticmethod
    def _register_dense_only_arena(sess, parts_in_sess, total_rdata, mapped_b):
        mcdm_cap_b = int(min(_host_total_ram_gb() * 0.62, 27.5) * (1 << 30))
        budget_rem = min(3072 << 20, max(0, mcdm_cap_b - total_rdata - mapped_b))
        for pf_p in parts_in_sess:
            if budget_rem < (64 << 20):
                break
            n_layers = len(pf_p.metadata.get("imported_layer_indices", ()))
            if n_layers <= 0:
                continue
            rb = int(pf_p.manifest.get("rdata", {}).get("nbytes", 0))
            need = min(256 << 20, max(64 << 20, ((n_layers * 56 + 63) // 64) * (64 << 20)))
            headroom = max(0, (3072 << 20) - rb - mapped_b)
            target = (min(need, headroom, budget_rem) // (64 << 20)) * (64 << 20)
            if target >= (64 << 20):
                reg = sess.register_w8a8_arena(target, max_slab_bytes=target, bind_program=pf_p.program)
                budget_rem = max(0, budget_rem - reg)

    def _register_session_w8a8_arena(self, parts_in_sess, total_rdata, dense_only_large, delayed_mode, w8_mb_env):
        sess = parts_in_sess[0].session
        can_set_delayed = getattr(sess._host, "fmh_set_delayed", None) is not None
        sess_rdata = self._w8_rdata_by_session.get(id(sess), [])
        rdata_ids = {id(b) for b in sess_rdata}
        mapped_b = sum(b.nbytes for b in sess._buffers.values() if id(b) not in rdata_ids)
        sess_rdata_b = sum(b.nbytes for b in sess_rdata)
        max_arena_b = 0
        if dense_only_large:
            if delayed_mode or can_set_delayed:
                self._register_dense_only_arena(sess, parts_in_sess, total_rdata, mapped_b)
        elif (delayed_mode or can_set_delayed) and w8_mb_env is None:
            for pf_p in parts_in_sess:
                rb = int(pf_p.manifest.get("rdata", {}).get("nbytes", 0))
                need = int(rb * 1.65)
                headroom = max(0, (3648 << 20) - rb - mapped_b)
                target = (min(need, headroom, 2048 << 20) // (64 << 20)) * (64 << 20)
                if target > 0:
                    reg = sess.register_w8a8_arena(
                        target, max_slab_bytes=512 << 20, bind_program=pf_p.program
                    )
                    max_arena_b = max(max_arena_b, reg)
            if can_set_delayed and sess_rdata:
                if sess_rdata_b + mapped_b + max_arena_b <= (3712 << 20):
                    try:
                        for b in sess_rdata:
                            sess.set_delayed(b, False)
                        self._rdata_is_delayed = False
                    except Exception:
                        for b in sess_rdata:
                            with contextlib.suppress(Exception):
                                sess.set_delayed(b, True)
                elif sess_rdata_b + mapped_b <= (3712 << 20):
                    self._dynamic_rdata_sessions.append((sess, sess_rdata))
        else:
            rb = sum(int(p.manifest.get("rdata", {}).get("nbytes", 0)) for p in parts_in_sess)
            max_rb = max(int(p.manifest.get("rdata", {}).get("nbytes", 0)) for p in parts_in_sess)
            if w8_mb_env is not None:
                target = int(w8_mb_env) << 20
            else:
                need = int(rb * 1.15)
                if delayed_mode:
                    headroom = max(0, (3712 << 20) - max_rb - mapped_b)
                    target = (min(need, headroom, 1536 << 20) // (128 << 20)) * (128 << 20)
                else:
                    target = min(need, 2048 << 20)
            if target > 0:
                sess.register_w8a8_arena(target)

    def __init__(self, parts, *, prefill=(), session_groups=None, sampling=None, ple_checkpoint=None,
                 host_embedding_checkpoint=None, overflow_parts=(), host_suffix=None):
        """``parts``: pipelined artifact directories in order, or (artifact, library)
        pairs; ``prefill``: optional prefill chunk artifacts, one per part, or
        several such sets (one chunk size each). ``session_groups``: optional
        partition of part indices sharing one cDSP session each (e.g. ``[[0, 1], [2, 3]]``
        or ``[(lib_path, [0, 1]), ...]``); within a group of k parts, the shared
        multi-program library links [decode_0..decode_{k-1}, prefill0_0..prefill0_{k-1}, ...],
        maps all rdata pools before any states, and chains consecutive parts in one FastRPC call."""
        import torch

        if sampling is None:
            sampling = SamplingConfig()
        started = time.perf_counter()
        self.parts = []
        self._owned_sessions = []
        prefill = list(prefill)
        sets = [prefill] if prefill and isinstance(prefill[0], (str, Path)) else [list(s) for s in prefill]
        w8_mb_env = os.environ.get("FLAGMEGA_HEXAGON_W8A8_CACHE_MB")
        w8_env = os.environ.get("FLAGMEGA_HEXAGON_W8A8_HMX")
        if w8_env is None:
            first = parts[0] if isinstance(parts[0], (str, Path)) else parts[0][0]
            w8_enable = _artifact_target(first) == "hexagon-v81" or w8_mb_env is not None
        else:
            w8_enable = (w8_env == "1") or (w8_mb_env is not None)
        self._dynamic_rdata_sessions: list[tuple[Any, list[Any]]] = []
        self._rdata_is_delayed: bool = os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1"
        self._w8_rdata_by_session: dict[int, list[Any]] = {}
        try:
            if any(len(artifacts) != len(parts) for artifacts in sets):
                raise ValueError("Prefill artifacts must match the decode parts one to one.")
            parsed_parts = [
                (Path(p), None) if isinstance(p, (str, Path))
                else (Path(p[0]), Path(p[1]) if p[1] is not None else None)
                for p in parts
            ]
            if session_groups is None:
                self._init_per_part_sessions(parsed_parts, sets)
            else:
                self._init_shared_sessions(
                    parsed_parts, sets, session_groups, w8_enable, overflow_parts, host_suffix
                )
        except BaseException:
            for part in [*self.parts, *(p for c in getattr(self, "prefill_sets", {}).values() for ch in c for p in ch)]:
                if part is not None:
                    part.close()
            for sess in self._owned_sessions:
                sess.close()
            raise

        def layers_of(part):
            return tuple(part.metadata.get("imported_layer_indices", ()))

        if (0 in self.prefill_sets or 1 in self.prefill_sets
                or any(len(chains) != 1 for chains in self.prefill_sets.values())
                or any([layers_of(p) for p in chain[0]] != [layers_of(p) for p in self.parts]
                       for chain in self.prefill_sets.values())):
            for part in [*(p for chains in self.prefill_sets.values() for c in chains for p in c), *self.parts]:
                part.close()
            for sess in self._owned_sessions:
                sess.close()
            raise ValueError("Each prefill set needs one chunk size of at least 2, distinct from the others, "
                             "and the decode parts' layers.")
        self.prefill_sets = {size: chains[0] for size, chains in sorted(self.prefill_sets.items(), reverse=True)}
        self.prefill_parts = [part for chain in self.prefill_sets.values() for part in chain]
        self.prefill_tokens = max(self.prefill_sets, default=0)
        self._decode_runs = _wire_session_chains(self.parts)
        self._prefill_runs = {size: _wire_session_chains(chain) for size, chain in self.prefill_sets.items()}
        unique_sessions = len({id(p.session) for p in self.parts if p.session is not None})
        self._keep_vtcm_flag = 2 if unique_sessions == 1 else 0
        self._register_w8a8_arenas(w8_enable, w8_mb_env)
        self.prefill_padding = bool(self.prefill_sets) and all(
            "valid-rows/v1" in part.manifest["codegen"].get("hexagon_launch_flags", ()) for part in self.prefill_parts)
        self.prefill_logits = bool(self.prefill_sets) and all(
            len(chain[-1].results) >= 2 for chain in self.prefill_sets.values())
        if (self.parts[0].first_name not in ("input_ids", "input_embeds")
                or any(p.first_name != "hidden" for p in self.parts[1:])):
            raise ValueError("A Hexagon pipeline starts at input_ids/input_embeds and continues with hidden states.")
        self.vocab_size = int(self.parts[-1].metadata["vocab_size"])
        layers = [index for part in self.parts for index in part.metadata.get("imported_layer_indices", ())]
        if layers != sorted(set(layers)):
            raise ValueError("Pipelined parts must cover distinct layers in order.")
        self.model = SimpleNamespace(state_config=SimpleNamespace(num_layers=len(layers)))
        self.history = []
        self.capacity = min(part.capacity for part in self.parts if part.capacity is not None)
        self.sampling = sampling
        self.generator = torch.Generator().manual_seed(sampling.seed)
        self.length, self.closed, self._has_logits = 0, False, False
        self._logits_view = None
        self._logits_source = None
        self._logits_synced = True
        self.token = None
        self._init_lazy_logits_and_host_tables(ple_checkpoint, host_embedding_checkpoint)
        self.load_ms = (time.perf_counter() - started) * 1000
        self.recomputed_tokens = 0
        self._warmup_and_profile()

    def _init_lazy_logits_and_host_tables(self, ple_checkpoint, host_embedding_checkpoint):
        self._lazy_logits_parts = set()
        if os.environ.get("FLAGMEGA_HEXAGON_LAZY_LOGITS", "1") == "1":
            for tail_part in [self.parts[-1], *(c[-1] for c in self.prefill_sets.values())]:
                if (
                    tail_part.session is not None
                    and len(tail_part.results) >= 2
                    and getattr(tail_part.session._host, "fmh_sync_range", None) is not None
                ):
                    tail_part.session.set_host_access(tail_part.buffer(tail_part.results[0]), False)
                    self._lazy_logits_parts.add(id(tail_part))
        self._ple_table = None
        ple_meta = next((p.metadata.get("ple") for p in self.parts if p.metadata.get("ple")), None)
        if ple_meta is not None and any("ple_rows" in p.views for p in self.parts):
            from flagmega.runtime.ple_gguf import PleGgufHostTable
            self._ple_table = PleGgufHostTable(ple_meta, path=ple_checkpoint)
        self._host_embed_table = None
        if self.parts[0].first_name == "input_embeds":
            emb_meta = self.parts[0].metadata.get("host_embedding")
            if emb_meta is None:
                raise ValueError("input_embeds part requires host_embedding metadata.")
            from flagmega.runtime.ple_gguf import TokenEmbedGgufHostTable
            self._host_embed_table = TokenEmbedGgufHostTable(emb_meta, path=host_embedding_checkpoint)

    def _warmup_and_profile(self):
        started = time.perf_counter()
        self.append(0)
        self.reset()
        started_chunk = time.perf_counter()
        self.append(0)  # timed after the first launch (its weight layout)
        self.decode_cost = time.perf_counter() - started_chunk
        for size in self.prefill_sets:
            self.reset()
            self._prefill_chunk([0] * size)
        self.prefill_cost = {}
        for size in self.prefill_sets:
            self.reset()
            started_chunk = time.perf_counter()
            self._prefill_chunk([0] * size)
            self.prefill_cost[size] = time.perf_counter() - started_chunk
        self.reset()
        self.prepare_ms = (time.perf_counter() - started) * 1000
        self.prefill_chunks = 0

    @classmethod
    def load(cls, parts, **kwargs):
        for key in ("device", "cuda_graph", "warmups"):  # GPU options of the artifact backend
            kwargs.pop(key, None)
        return cls(parts, **kwargs)

    @property
    def logits(self):
        if not self._logits_synced and self._logits_source is not None:
            sess, buf = self._logits_source
            sess.sync_range(buf, 0, buf.nbytes, to_host=True)
            self._logits_synced = True
        return self._logits_view

    @logits.setter
    def logits(self, value):
        self._logits_view = value
        self._logits_source = None
        self._logits_synced = True

    def _record_logits(self, tail_part, value):
        self._logits_view = value
        if id(tail_part) in self._lazy_logits_parts:
            self._logits_source = (tail_part.session, tail_part.buffer(tail_part.results[0]))
            self._logits_synced = False
        else:
            self._logits_source = None
            self._logits_synced = True

    def _ensure_rdata_mode(self, delayed: bool) -> None:
        """Switch multi-part dense rdata between pinned (Decode: 0 us/tok) and delayed (Prefill: W8A8 VA)."""
        if not self._dynamic_rdata_sessions or self._rdata_is_delayed == delayed:
            return
        try:
            for sess, bufs in self._dynamic_rdata_sessions:
                for b in bufs:
                    sess.set_delayed(b, delayed)
            self._rdata_is_delayed = delayed
        except Exception:
            for sess, bufs in self._dynamic_rdata_sessions:
                for b in bufs:
                    with contextlib.suppress(Exception):
                        sess.set_delayed(b, True)
            self._rdata_is_delayed = True
            self._dynamic_rdata_sessions.clear()

    def append(self, token):
        import torch
        self._require_open()
        self._ensure_rdata_mode(False)
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        value = (
            self._host_embed_table.gather_decode(token)
            if self._host_embed_table is not None
            else torch.tensor([token], dtype=torch.int32)
        )
        ple_rows = self._ple_table.gather_decode(token, self.history) if self._ple_table is not None else None
        value, rest = _run_pipeline_chain(self._decode_runs, value, self._keep_vtcm_flag, ple_rows=ple_rows)
        self._record_logits(self.parts[-1], value)
        self.token = rest[0]
        self.length += 1
        self.history.append(token)
        self._has_logits = True

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self.sampling.temperature != 0:
            return int(sample_logits(self.logits.reshape(1, -1), self.sampling, generator=self.generator).item())
        return int(self.token.reshape(-1)[0])

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Rewind length is outside the current prefix")
        if length == self.length:
            return
        # The GDN recurrent state cannot be rewound: recompute the prefix.
        prefix = self.history[:length]
        self.reset()
        for token in prefix:
            self.append(token)
        self.recomputed_tokens += len(prefix)

    def _prefill_chunk(self, tokens, head=True, size=None, *, ple_rows=None):
        """``size``: the chunk program's rows, when larger than ``tokens`` (the rest padded)."""
        import torch
        self._ensure_rdata_mode(True)
        size = len(tokens) if size is None else size
        valid = len(tokens)
        # Padding repeats the last token (any vocabulary ID: the padded rows change no state).
        value = (
            self._host_embed_table.gather_tokens(tokens, pad_to=size)
            if self._host_embed_table is not None
            else torch.tensor(list(tokens) + [tokens[-1]] * (size - valid), dtype=torch.int32)
        )
        if ple_rows is None and self._ple_table is not None:
            ple_rows = self._ple_table.gather_tokens(tokens, self.history, pad_to=size)
        # Without head: the chunk's next-token logits are not read (a later chunk or token follows).
        value, rest = _run_pipeline_chain(
            self._prefill_runs[size], value, (0 if head else 1) | self._keep_vtcm_flag,
            valid=valid if valid < size else None, ple_rows=ple_rows)
        if self.prefill_logits:
            self._record_logits(self.prefill_sets[size][-1], value)
            self.token = rest[0]

    def _run_prefill_plan(self, tokens, plan):
        """Execute a sequence of `(start, end, size, head)` prefill chunks, overlapping chunk c+1's
        PLE n-gram lookup on host CPU/NVMe with chunk c's Hexagon NPU execution."""
        global _PLE_PREFETCH_POOL
        self.last_prefill_dsp_us = 0.0
        if not plan:
            return
        ple_table = getattr(self, "_ple_table", None)
        if ple_table is None or len(plan) <= 1 or os.environ.get("FLAGMEGA_PLE_ASYNC_PREFETCH", "1") == "0":
            for start, end, size, head in plan:
                self.history = tokens[:start]
                self._prefill_chunk(tokens[start:end], head=head, size=size)
                self.last_prefill_dsp_us += sum(p.dsp_us for p in self.prefill_sets.get(size, ()))
                self.prefill_chunks += 1
            return
        if _PLE_PREFETCH_POOL is None:
            _PLE_PREFETCH_POOL = ThreadPoolExecutor(max_workers=1)
        s0, e0, sz0, _ = plan[0]
        cur_ple = ple_table.gather_tokens(tokens[s0:e0], tokens[:s0], pad_to=sz0)
        for idx, (start, end, size, head) in enumerate(plan):
            next_fut = None
            if idx + 1 < len(plan):
                ns, ne, nsz, _ = plan[idx + 1]
                next_fut = _PLE_PREFETCH_POOL.submit(
                    ple_table.gather_tokens, tokens[ns:ne], tokens[:ns], pad_to=nsz
                )
            try:
                self.history = tokens[:start]
                self._prefill_chunk(tokens[start:end], head=head, size=size, ple_rows=cur_ple)
                self.last_prefill_dsp_us += sum(p.dsp_us for p in self.prefill_sets.get(size, ()))
                self.prefill_chunks += 1
            finally:
                if next_fut is not None:
                    cur_ple = next_fut.result()

    def prefill(self, tokens):
        """Run a whole prompt from the empty prefix (the engine's batched prefill)."""
        self._require_open()
        tokens = [int(token) for token in tokens]
        if self.length:
            self.reset()
        if any(not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if len(tokens) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        done = 0
        plan = []
        # The largest chunks that fit; the last prompt token runs on the decode
        # parts (its logits are sampled) unless the chunks end in logits.
        keep = 0 if self.prefill_logits else 1
        sizes = list(self.prefill_sets)
        if self.prefill_padding and self.prefill_logits:
            # Whole chunks of one size, then the rest (2 or more tokens) in one chunk of the
            # smallest size that holds it, its rows after the prompt padded. Every chunk streams
            # all the weights: the plan of the least measured cost (prefill_cost) is taken, else
            # the one of the fewest chunks, then the fewest rows.
            cost = getattr(self, "prefill_cost", None) or {}
            measured = len(cost) == len(sizes)
            decode = getattr(self, "decode_cost", 0.0)
            # The exact plan (largest chunks that fit, a last token on the decode parts) competes.
            exact, left = [], len(tokens)
            for size in sizes:
                while left >= size:
                    exact.append(size)
                    left -= size
            best = ((sum(cost[size] for size in exact) + left * decode if measured else 0.0,
                     len(exact) + left, len(tokens), 1), None, 0, 0)
            for top in sizes:
                whole = len(tokens) // top
                rest = len(tokens) - whole * top
                fits = [size for size in sizes if rest <= size and rest <= 0x3ff]  # valid rows: a 10-bit field
                if rest > 1 and (not fits or whole * top + min(fits) > self.capacity):
                    continue  # a rest no padded chunk may take: the exact plan
                tail = min(fits) if rest > 1 else 0  # one last token runs on the decode parts
                last = rest == 1  # a decode step
                if measured:
                    estimate = whole * cost[top] + (cost[tail] if tail else 0.0) + (decode if last else 0.0)
                else:
                    estimate = 0.0
                key = (estimate, whole + bool(tail) + last, whole * top + tail + last, -top)
                if key < best[0]:
                    best = (key, top, whole, tail)
            if best[1] is not None:
                _, top, whole, tail = best
                for _ in range(whole):
                    plan.append((done, done + top, top, done + top >= len(tokens)))
                    done += top
                if tail:
                    plan.append((done, len(tokens), tail, True))
                    done = len(tokens)
                keep = len(tokens) - done  # (a last token is appended below)
        for chunk in sizes:
            while len(tokens) - keep - done >= chunk:
                plan.append((done, done + chunk, chunk, done + chunk >= len(tokens)))
                done += chunk
        self._run_prefill_plan(tokens, plan)
        self.length, self.history = done, tokens[:done]
        self._has_logits = bool(done) and self.prefill_logits
        for token in tokens[done:]:
            self.append(token)

    def reset(self):
        self._require_open()
        for part in self.parts:
            part.reset()
        self.length, self._has_logits, self.history = 0, False, []

    def synchronize(self):
        return None

    def info(self):
        import torch
        self._require_open()
        unique_sessions = len({id(p.session) for p in self.parts if p.session is not None})
        return {"backend": "flagmega", "device": self.parts[0].target,
                "prefill": (f"chunks of {', '.join(map(str, self.prefill_sets))}" if self.prefill_sets
                            else "compiled_token_scan"),
                "vllm": False, "prefill_chunks": self.prefill_chunks,
                "gpu": f"Hexagon cDSP, {unique_sessions} FastRPC sessions ({len(self.parts)} parts)",
                "recomputed_tokens": self.recomputed_tokens,
                "sessions": unique_sessions, "capacity": self.capacity, "vocab_size": self.vocab_size,
                "parts": [{"artifact": str(p.artifact), "part": p.metadata.get("model_part", "full"),
                           "layers": list(p.metadata.get("imported_layer_indices", ())),
                           "rdata_bytes": p.manifest["rdata"]["nbytes"], "last_dsp_us": p.dsp_us,
                           "last_host_us": p.host_us} for p in self.parts],
                "numerics_profile": self.parts[0].metadata.get("numerics_profile"),
                "load_ms": self.load_ms, "torch": torch.__version__}

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            if getattr(self, "_ple_table", None) is not None:
                self._ple_table.close()
                self._ple_table = None
            if getattr(self, "_host_embed_table", None) is not None:
                self._host_embed_table.close()
                self._host_embed_table = None
            for part in [*self.prefill_parts, *self.parts]:  # importers before owners
                part.close()
            for sess in getattr(self, "_owned_sessions", ()):
                sess.close()
            self.closed = True


__all__ = ["HexagonPart", "HexagonPipelineBackend"]
