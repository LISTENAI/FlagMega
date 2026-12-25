# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Triton-free direct CUDA Driver cubin loading and launching."""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.abi.memory.resources import ResourceContract
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.backends.triton.precompiled_cubins import (
    CUBIN_BLOB_NAME,
    CUBIN_MANIFEST_NAME,
    PRECOMPILED_CUBIN_SCHEMA,
    PrecompiledCubinBundle,
    canonical_function_offset_sha256,
    compute_direct_key,
)
from flagmega.runtime.core.prepared import PreparedKernel, _validate_resources
from flagmega.runtime.hal.nvidia.direct_cubin import (
    DirectCudaCompiledKernel,
    DirectCudaDriver,
    _CULaunchAttribute,
    _CULaunchConfig,
)


def test_direct_cubin_handles_belong_to_the_live_driver(monkeypatch):
    from flagmega.runtime.hal.nvidia import direct_cubin

    # Simulate reuse of a Python address by two successive driver objects.
    monkeypatch.setattr(direct_cubin, "id", lambda driver: 0, raising=False)
    binary = b"\x7fELF-driver-cache-fixture"
    kwargs = {
        "cubin_bytes": binary, "cubin_sha256": hashlib.sha256(binary).hexdigest(),
        "metadata": {"name": "cache_fixture"}, "params": (), "pointer_alignments": {},
    }
    for _ in range(2):
        library = _FakeCudaLib()
        driver = DirectCudaDriver(library)
        for _ in range(2):
            assert DirectCudaCompiledKernel(driver=driver, **kwargs).run.function
        assert len(library.loaded_functions) == 1


class _BlockTritonImports:
    """Meta-path finder that forbids any triton import during direct cubin execution."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            raise AssertionError(f"Unexpected triton import in direct cubin path: {fullname}")
        return None


class _FakeTensor:
    def __init__(self, ptr: int, dtype: str = "torch.float16") -> None:
        self._ptr = int(ptr)
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


class _FakeCudaLib:
    """Minimal libcuda.so.1 stub validating ctypes calls and recording launches."""

    def __init__(self, *, n_regs: int = 32, local_bytes: int = 0, max_threads: int = 1024) -> None:
        self.n_regs = n_regs
        self.local_bytes = local_bytes
        self.max_threads = max_threads
        self.loaded_modules: list[bytes] = []
        self.loaded_functions: list[str] = []
        self.func_attrs_set: list[tuple[int, int]] = []
        self.cache_configs: list[int] = []
        self.launches: list[dict[str, object]] = []
        self._has_ctx = False

        self.cuCtxGetCurrent = self._wrap(self._cuCtxGetCurrent)
        self.cuDevicePrimaryCtxRetain = self._wrap(self._cuDevicePrimaryCtxRetain)
        self.cuCtxSetCurrent = self._wrap(self._cuCtxSetCurrent)
        self.cuModuleLoadData = self._wrap(self._cuModuleLoadData)
        self.cuModuleGetFunction = self._wrap(self._cuModuleGetFunction)
        self.cuFuncGetAttribute = self._wrap(self._cuFuncGetAttribute)
        self.cuFuncSetAttribute = self._wrap(self._cuFuncSetAttribute)
        self.cuFuncSetCacheConfig = self._wrap(self._cuFuncSetCacheConfig)
        self.cuDeviceGetAttribute = self._wrap(self._cuDeviceGetAttribute)
        self.cuLaunchKernelEx = self._wrap(self._cuLaunchKernelEx)
        self.cuGetErrorString = self._wrap(self._cuGetErrorString)

    @staticmethod
    def _wrap(fn):
        class _Fn:
            argtypes = ()
            restype = ctypes.c_int

            def __call__(self, *args):
                return fn(*args)

        return _Fn()

    def _cuCtxGetCurrent(self, out_ptr):
        out_ptr._obj.value = 0x1000 if self._has_ctx else 0
        return 0

    def _cuDevicePrimaryCtxRetain(self, out_ptr, device):
        out_ptr._obj.value = 0x2000 + int(device)
        return 0

    def _cuCtxSetCurrent(self, ctx):
        self._has_ctx = bool(ctx.value)
        return 0

    def _cuModuleLoadData(self, mod_out, data_ptr):
        mod_out._obj.value = 0x3000 + len(self.loaded_modules)
        self.loaded_modules.append(bytes([1]))
        return 0

    def _cuModuleGetFunction(self, func_out, mod, name):
        func_out._obj.value = 0x4000 + len(self.loaded_functions)
        self.loaded_functions.append(name.decode("utf-8"))
        return 0

    def _cuFuncGetAttribute(self, out_ptr, attr, func):
        if attr == 4:
            out_ptr._obj.value = self.n_regs
        elif attr == 3:
            out_ptr._obj.value = self.local_bytes
        elif attr == 0:
            out_ptr._obj.value = self.max_threads
        elif attr == 1:
            out_ptr._obj.value = 1024
        return 0

    def _cuFuncSetAttribute(self, func, attr, value):
        self.func_attrs_set.append((int(attr), int(value)))
        return 0

    def _cuFuncSetCacheConfig(self, func, config):
        self.cache_configs.append(int(config))
        return 0

    def _cuDeviceGetAttribute(self, out_ptr, attr, device):
        if attr == 97:
            out_ptr._obj.value = 101376
        return 0

    def _cuLaunchKernelEx(self, config_ref, func, param_ptrs, extra):
        cfg = config_ref._obj
        attrs = []
        for idx in range(int(cfg.numAttrs)):
            attr = cfg.attrs[idx]
            attrs.append((int(attr.id), int(attr.value.i32)))
        # Read back 3 params (ptr, ptr, i32) + 2 trailing scratch uint64s.
        p0 = ctypes.c_uint64.from_address(param_ptrs[0]).value
        p1 = ctypes.c_uint64.from_address(param_ptrs[1]).value
        p2 = ctypes.c_int32.from_address(param_ptrs[2]).value
        s0 = ctypes.c_uint64.from_address(param_ptrs[3]).value
        s1 = ctypes.c_uint64.from_address(param_ptrs[4]).value
        self.launches.append(
            {
                "func": int(func.value),
                "grid": (int(cfg.gridDimX), int(cfg.gridDimY), int(cfg.gridDimZ)),
                "block": (int(cfg.blockDimX), int(cfg.blockDimY), int(cfg.blockDimZ)),
                "shared": int(cfg.sharedMemBytes),
                "stream": int(cfg.hStream or 0),
                "attrs": attrs,
                "params": (p0, p1, p2, s0, s1),
            }
        )
        return 0

    def _cuGetErrorString(self, code, out_ref):
        out_ref._obj.value = f"fake CUDA error {code}".encode()
        return 0


def _write_direct_bundle(
    artifact_dir: Path,
    *,
    root_hash: str,
    bucket_hash: str,
    symbol: str,
    cubin_bytes: bytes,
    metadata: dict[str, object],
    arguments: list[object],
    launch_options: dict[str, object],
    params: list[list[object]],
    pointer_alignments: dict[str, int],
) -> Path:
    bundle_dir = artifact_dir / "assets" / "cubins"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    meta_bytes = json.dumps(metadata, sort_keys=True).encode("utf-8")
    blob_bytes = cubin_bytes + meta_bytes
    (bundle_dir / CUBIN_BLOB_NAME).write_bytes(blob_bytes)

    entry_key = "e" * 64
    dkey = compute_direct_key(bucket_hash, symbol, arguments, launch_options)
    manifest = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "artifact_semantic_hash": root_hash,
        "direct_launch": True,
        "blob": CUBIN_BLOB_NAME,
        "blob_nbytes": len(blob_bytes),
        "blob_sha256": hashlib.sha256(blob_bytes).hexdigest(),
        "count": 1,
        "buckets": {
            bucket_hash: {
                "launch_contract_sha256": "c" * 64,
                "function_offset_tables_sha256": canonical_function_offset_sha256(()),
                "kernel_arg_names": {symbol: ["x", "y", "n"]},
                "cold_stages": {},
            }
        },
        "direct_index": {dkey: [entry_key]},
        "entries": {
            entry_key: {
                "symbol": symbol,
                "binary_ext": "cubin",
                "binary_offset": 0,
                "binary_nbytes": len(cubin_bytes),
                "binary_sha256": hashlib.sha256(cubin_bytes).hexdigest(),
                "metadata_offset": len(cubin_bytes),
                "metadata_nbytes": len(meta_bytes),
                "metadata_sha256": hashlib.sha256(meta_bytes).hexdigest(),
                "direct_supported": True,
                "params": params,
                "pointer_alignments": pointer_alignments,
                "scalar_divisibilities": {},
                "scalar_equals": {},
                "constexpr_values": {},
            }
        },
    }
    (bundle_dir / CUBIN_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir


def test_cuda_launch_struct_abi_sizes():
    assert ctypes.sizeof(_CULaunchAttribute) == 72
    assert ctypes.sizeof(_CULaunchConfig) == 56


@pytest.mark.parametrize("target, threads", [(None, 128), ({"backend": "corex", "arch": 71, "warp_size": 64}, 256)])
def test_direct_cubin_loads_validates_and_launches_without_triton(tmp_path, target, threads):
    root_hash = "a" * 64
    bucket_hash = "b" * 64
    symbol = "flagmega_main_program_0"
    x = _FakeTensor(0x10000)
    y = _FakeTensor(0x20000)
    args = [x, y, 128]
    launch_opts = {"num_warps": 4, "launch_pdl": True}
    metadata = {
        "name": symbol,
        "num_warps": 4,
        "num_ctas": 1,
        "cluster_dims": [1, 1, 1],
        "shared": 65536,
        "static_shared": 0,
        "launch_cooperative_grid": False,
        "launch_pdl": True,
        "global_scratch_size": 0,
        "global_scratch_align": 1,
        "ptxas_stack_frame_bytes": 0,
        "ptxas_spill_store_bytes": 0,
        "ptxas_spill_load_bytes": 0,
    }
    if target is not None:
        metadata["target"] = target
    _write_direct_bundle(
        tmp_path,
        root_hash=root_hash,
        bucket_hash=bucket_hash,
        symbol=symbol,
        cubin_bytes=b"\x7fELFFAKECUBIN",
        metadata=metadata,
        arguments=args,
        launch_options=launch_opts,
        params=[[0, "*fp16"], [1, "*fp16"], [2, "i32"]],
        pointer_alignments={"0": 16, "1": 16},
    )

    fake_lib = _FakeCudaLib(n_regs=48, local_bytes=0, max_threads=1024)
    driver = DirectCudaDriver(fake_lib)

    blocker = _BlockTritonImports()
    sys.meta_path.insert(0, blocker)
    try:
        proxies = PrecompiledCubinBundle.try_build_direct_proxies(
            tmp_path,
            root_hash,
            {
                "semantic_hash": bucket_hash,
                "launch_contract_sha256": "c" * 64,
                "codegen": {"kernels": [{"symbol": symbol}]},
            },
        )
        assert isinstance(proxies, tuple) and len(proxies) == 1
        proxy = proxies[0]
        assert proxy.is_direct_cubin_proxy is True
        assert proxy.__name__ == symbol

        bundle = PrecompiledCubinBundle.load_if_present(tmp_path, cuda_driver=driver)
        assert bundle is not None
        try:
            compiled = bundle.load_compiled(proxy, args, launch_opts, device="cuda:0")
            assert compiled is not None
            assert compiled.is_direct_cubin is True

            contract = ResourceContract(
                compute_num_warps=4,
                resident_blocks_per_sm=1,
                shared_memory_capacity_bytes=101376,
                registers_per_thread_limit=128,
            )
            _validate_resources(compiled, contract, (8, 1, 1))
            prepared = PreparedKernel(
                compiled,
                args,
                dynamic_argument_indices=(1, 2),
                grid=(8, 1, 1),
                contract=contract,
                allocation_device="cuda:0",
            )
            # Dynamic shared > 49152 configured opt-in shared memory.
            assert fake_lib.cache_configs == [1]
            assert (8, 101376 - 1024) in fake_lib.func_attrs_set

            # Launch with updated dynamic pointer and scalar.
            y2 = _FakeTensor(0x30000)
            prepared.launch(y2, 256, stream=SimpleNamespace(cuda_stream=0x9990), grid=(4, 1, 1))
            assert len(fake_lib.launches) == 1
            rec = fake_lib.launches[0]
            assert rec["grid"] == (4, 1, 1)
            assert rec["block"] == (threads, 1, 1)
            assert rec["shared"] == 65536
            assert rec["stream"] == 0x9990
            assert rec["attrs"] == [(6, 1)]  # PDL attribute
            assert rec["params"] == (0x10000, 0x30000, 256, 0, 0)

            # Misaligned dynamic pointer must still be rejected by PreparedKernel.
            with pytest.raises(RuntimeContractError, match="16-byte pointer alignment"):
                prepared.launch(_FakeTensor(0x30004), 256, stream=SimpleNamespace(cuda_stream=0x9990))
        finally:
            bundle.close()
    finally:
        sys.meta_path.remove(blocker)


def test_direct_cubin_rejects_tampered_blob(tmp_path):
    root_hash = "a" * 64
    bucket_hash = "b" * 64
    symbol = "flagmega_main_program_0"
    args = [_FakeTensor(0x10000), _FakeTensor(0x20000), 64]
    launch_opts = {"num_warps": 4}
    bundle_dir = _write_direct_bundle(
        tmp_path,
        root_hash=root_hash,
        bucket_hash=bucket_hash,
        symbol=symbol,
        cubin_bytes=b"\x7fELFFAKECUBIN",
        metadata={"name": symbol, "num_warps": 4, "shared": 0},
        arguments=args,
        launch_options=launch_opts,
        params=[[0, "*fp16"], [1, "*fp16"], [2, "i32"]],
        pointer_alignments={},
    )
    # Flip a byte in kernels.bin.
    blob_path = bundle_dir / CUBIN_BLOB_NAME
    corrupted = bytearray(blob_path.read_bytes())
    corrupted[0] ^= 0xFF
    blob_path.write_bytes(bytes(corrupted))

    proxies = PrecompiledCubinBundle.try_build_direct_proxies(
        tmp_path,
        root_hash,
        {
            "semantic_hash": bucket_hash,
            "launch_contract_sha256": "c" * 64,
            "codegen": {"kernels": [{"symbol": symbol}]},
        },
    )
    assert proxies is not None
    bundle = PrecompiledCubinBundle.load_if_present(tmp_path, cuda_driver=DirectCudaDriver(_FakeCudaLib()))
    assert bundle is not None
    try:
        with pytest.raises(ArtifactError, match="digest mismatch"):
            bundle.load_compiled(proxies[0], args, launch_opts, device="cuda:0")
    finally:
        bundle.close()
