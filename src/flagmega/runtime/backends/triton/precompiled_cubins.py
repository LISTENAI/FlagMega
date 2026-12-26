# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable precompiled kernel binary (cubin/hsaco) bundle for zero-JIT, Triton-free startup."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import write_json_atomic
from flagmega.runtime.hal.nvidia.direct_cubin import (
    DirectCudaCompiledKernel,
    DirectCudaDriver,
    direct_integer_parameter_fits,
    supports_direct_param_types,
)

PRECOMPILED_CUBIN_SCHEMA = "flagmega.precompiled-kernels/v1"
CUBIN_DIR_REL = "assets/cubins"
CUBIN_MANIFEST_NAME = "manifest.json"
CUBIN_BLOB_NAME = "kernels.bin"
HELPER_BUCKET_NAMESPACE = "__flagmega_helper__"

_DIRECT_LAUNCH_OPTION_KEYS = (
    "num_warps",
    "num_ctas",
    "num_stages",
    "maxnreg",
    "launch_pdl",
    "enable_static_shared",
    "enable_fp_fusion",
    "ptx_options",
)

_STATE = threading.local()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_function_offset_sha256(specs: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic SHA-256 over validated function-offset table specs."""
    normalized = [
        {
            "name": str(spec["name"]),
            "dtype": str(spec["dtype"]),
            "values": [int(v) for v in spec["values"]],
            **(
                {
                    "linear_symbol": str(spec["linear_symbol"]),
                    "linear_strides": [int(v) for v in spec["linear_strides"]],
                }
                if "linear_strides" in spec
                else {}
            ),
        }
        for spec in specs
    ]
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(raw)


def artifact_semantic_hash_of(manifest: Mapping[str, Any]) -> str:
    """Return a stable non-empty semantic hash for single-bucket, v3 multi-bucket, and serve manifests."""
    for key in ("artifact_semantic_hash", "semantic_hash"):
        direct = manifest.get(key)
        if isinstance(direct, str) and direct:
            return direct
    buckets = manifest.get("buckets")
    if isinstance(buckets, Sequence) and buckets:
        anchor_id = str(manifest.get("anchor_bucket_id") or "")
        for item in buckets:
            if isinstance(item, Mapping) and str(item.get("id") or "") == anchor_id:
                anchor_hash = item.get("semantic_hash")
                if isinstance(anchor_hash, str) and anchor_hash:
                    return anchor_hash
        first = buckets[0]
        if isinstance(first, Mapping) and isinstance(first.get("semantic_hash"), str):
            return str(first["semantic_hash"])
    return ""


def _artifact_root(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.parent.name == "buckets" and (resolved.parent.parent / "artifact.json").is_file():
        return resolved.parent.parent
    return resolved


def cubin_bundle_dir(artifact: str | Path) -> Path:
    return _artifact_root(artifact) / CUBIN_DIR_REL


def _arg_kind(value: object) -> list[Any]:
    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", bool(value)]
    if isinstance(value, int):
        return ["int"]
    if isinstance(value, float):
        return ["float"]
    if callable(getattr(value, "data_ptr", None)):
        return ["ptr", str(getattr(value, "dtype", ""))]
    return ["other", type(value).__name__]


def _canonical_launch_options(launch_options: Mapping[str, object]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in _DIRECT_LAUNCH_OPTION_KEYS:
        if key in launch_options and launch_options[key] is not None:
            result[key] = launch_options[key]
    return result


def compute_direct_key(
    bucket_semantic_hash: str,
    symbol: str,
    arguments: Sequence[object],
    launch_options: Mapping[str, object],
) -> str:
    """Compute a Triton-independent lookup key for a kernel specialization."""
    payload = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "bucket": str(bucket_semantic_hash),
        "symbol": str(symbol),
        "arg_kinds": [_arg_kind(arg) for arg in arguments],
        "options": _canonical_launch_options(launch_options),
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _resolve_device_index(device: object) -> int:
    if device is None:
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
        except Exception:
            pass
        return 0
    index = getattr(device, "index", None)
    if isinstance(index, int):
        return index
    text = str(device)
    if ":" in text:
        try:
            return int(text.rsplit(":", 1)[1])
        except ValueError:
            return 0
    return 0


def _kernel_symbol(kernel: Any) -> str:
    return str(
        getattr(kernel, "__name__", None)
        or getattr(getattr(kernel, "fn", None), "__name__", "kernel")
    )


def _extract_direct_abi(
    kernel: Any,
    signature: Mapping[str, Any],
    constexprs: Mapping[Any, Any],
    attrs: Mapping[Any, Any],
    binary_ext: str,
) -> dict[str, Any]:
    arg_names = tuple(getattr(kernel, "arg_names", ()))
    params: list[list[Any]] = []
    direct_supported = binary_ext == "cubin" and bool(arg_names)
    for idx, name in enumerate(arg_names):
        ty = signature.get(name)
        if ty is None or ty == "constexpr":
            continue
        if not isinstance(ty, str) or ty.startswith("tensordesc"):
            direct_supported = False
            continue
        params.append([idx, ty])
    if direct_supported and not supports_direct_param_types([(p[0], p[1]) for p in params]):
        direct_supported = False

    pointer_alignments: dict[str, int] = {}
    scalar_divisibilities: dict[str, int] = {}
    scalar_equals: dict[str, int] = {}
    for path, facts in attrs.items():
        if not isinstance(path, tuple) or len(path) != 1 or not isinstance(path[0], int):
            continue
        idx = path[0]
        if not 0 <= idx < len(arg_names):
            continue
        ty = signature.get(arg_names[idx], "")
        is_ptr = isinstance(ty, str) and ty.startswith("*")
        for fact_name, fact_val in facts:
            if fact_name == "tt.divisibility":
                target_map = pointer_alignments if is_ptr else scalar_divisibilities
                target_map[str(idx)] = max(target_map.get(str(idx), 1), int(fact_val))
            elif fact_name == "tt.equal_to" and not is_ptr:
                scalar_equals[str(idx)] = int(fact_val)

    constexpr_values: dict[str, Any] = {}
    for path, value in constexprs.items():
        if (
            isinstance(path, tuple)
            and len(path) == 1
            and isinstance(path[0], int)
            and (isinstance(value, (bool, int, float, str)) or value is None)
        ):
            constexpr_values[str(path[0])] = value

    return {
        "direct_supported": direct_supported,
        "params": params,
        "pointer_alignments": pointer_alignments,
        "scalar_divisibilities": scalar_divisibilities,
        "scalar_equals": scalar_equals,
        "constexpr_values": constexpr_values,
    }


def _direct_preconditions_met(entry: Mapping[str, Any], arguments: Sequence[object]) -> bool:
    # A dispatch key groups Python integers across compiler specializations.
    # Skip a narrow cubin before ctypes can truncate its scalar arguments.
    for index, ty in entry.get("params", ()):
        index = int(index)
        if index >= len(arguments) or not direct_integer_parameter_fits(ty, arguments[index]):
            return False
    for idx_str, alignment in entry.get("pointer_alignments", {}).items():
        idx = int(idx_str)
        align = int(alignment)
        if align <= 1 or idx >= len(arguments):
            continue
        arg = arguments[idx]
        getter = getattr(arg, "data_ptr", None)
        if not callable(getter) or int(getter()) % align != 0:
            return False
    for idx_str, divisor in entry.get("scalar_divisibilities", {}).items():
        idx = int(idx_str)
        div = int(divisor)
        if div <= 1 or idx >= len(arguments):
            continue
        arg = arguments[idx]
        if not isinstance(arg, int) or isinstance(arg, bool) or arg % div != 0:
            return False
    for idx_str, expected in entry.get("scalar_equals", {}).items():
        idx = int(idx_str)
        if idx >= len(arguments) or arguments[idx] != expected:
            return False
    for idx_str, expected in entry.get("constexpr_values", {}).items():
        idx = int(idx_str)
        if idx < len(arguments) and arguments[idx] != expected:
            return False
    return True


def _kernel_specialization(
    kernel: Any,
    arguments: Sequence[object],
    launch_options: Mapping[str, object],
) -> tuple[str, Any, Any, str, Mapping[str, Any], Mapping[Any, Any], Mapping[Any, Any]] | None:
    """Build a portable (key, ASTSource, backend, symbol, sig, consts, attrs) tuple."""
    if not (hasattr(kernel, "device_caches") and hasattr(kernel, "_pack_args")):
        return None
    from triton import knobs
    from triton.runtime.driver import driver

    kwargs = dict(launch_options)
    kwargs["debug"] = kwargs.get("debug", getattr(kernel, "debug", False)) or knobs.runtime.debug
    kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    try:
        from triton.runtime import _flagprism
    except ImportError:
        _flagprism = None
    if _flagprism is not None and hasattr(_flagprism, "apply_compile_options"):
        _flagprism.apply_compile_options(kwargs)

    device = driver.active.get_current_device()
    _, _, target, backend, binder = kernel.device_caches[device]
    if not (hasattr(kernel, "ASTSource") and hasattr(kernel, "CompiledKernel")):
        return None
    bound_args, specialization, options = binder(*arguments, **kwargs)
    options, signature, constexprs, attrs = kernel._pack_args(backend, kwargs, bound_args, specialization, options)
    src = kernel.ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    symbol = _kernel_symbol(kernel)
    key_payload = {
        "schema": PRECOMPILED_CUBIN_SCHEMA,
        "symbol": symbol,
        "src_hash": src.hash(),
        "target": str(target),
        "options": options.hash(),
    }
    key = _sha256_bytes(json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return key, src, backend, symbol, signature, constexprs, attrs


class DirectCubinKernelProxy:
    """Triton-free kernel handle substituting for an exec'd JITFunction when direct cubins exist."""

    is_direct_cubin_proxy = True

    def __init__(
        self,
        symbol: str,
        *,
        bucket_semantic_hash: str,
        arg_names: Sequence[str] = (),
        launch_contract_sha256: str = "",
        function_offset_tables_sha256: str = "",
    ) -> None:
        self.__name__ = str(symbol)
        self.fn = self
        self.bucket_semantic_hash = str(bucket_semantic_hash)
        self.arg_names = tuple(str(name) for name in arg_names)
        self.launch_contract_sha256 = str(launch_contract_sha256)
        self.function_offset_tables_sha256 = str(function_offset_tables_sha256)
        self.flagmega_cold_stage: tuple[Any, ...] | None = None


class PrecompiledCubinBundle:
    """Read-only verified packed cubin/hsaco bundle attached to an artifact directory."""

    def __init__(
        self,
        bundle_dir: Path,
        entries: Mapping[str, Mapping[str, Any]],
        *,
        blob_path: Path | None = None,
        artifact_semantic_hash: str = "",
        direct_launch: bool = False,
        buckets: Mapping[str, Mapping[str, Any]] | None = None,
        direct_index: Mapping[str, Sequence[str]] | None = None,
        cuda_driver: DirectCudaDriver | None = None,
    ) -> None:
        self.bundle_dir = bundle_dir
        self.entries = dict(entries)
        self.blob_path = blob_path
        self.artifact_semantic_hash = str(artifact_semantic_hash)
        self.direct_launch = bool(direct_launch)
        self.buckets = {str(k): dict(v) for k, v in (buckets or {}).items()}
        self.direct_index = {str(k): tuple(v) for k, v in (direct_index or {}).items()}
        self._cuda_driver = cuda_driver
        self._blob_handle = blob_path.open("rb") if blob_path is not None and blob_path.is_file() else None
        self.hits = 0
        self.misses = 0
        self._direct_sessions: dict[tuple[str, int], tuple[Any, Any]] = {}

    def close(self) -> None:
        if self._blob_handle is not None:
            self._blob_handle.close()
            self._blob_handle = None
        self._direct_sessions.clear()

    @classmethod
    def load_if_present(
        cls,
        artifact: str | Path | None,
        *,
        cuda_driver: DirectCudaDriver | None = None,
    ) -> PrecompiledCubinBundle | None:
        if artifact is None:
            return None
        bundle_dir = cubin_bundle_dir(artifact)
        manifest_path = bundle_dir / CUBIN_MANIFEST_NAME
        if not manifest_path.is_file():
            return None
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ArtifactError(f"Cannot read precompiled cubin manifest {manifest_path}: {error}") from error
        if not isinstance(payload, Mapping) or payload.get("schema") != PRECOMPILED_CUBIN_SCHEMA:
            raise ArtifactError(f"Unsupported precompiled cubin manifest schema in {manifest_path}.")
        entries = payload.get("entries")
        if not isinstance(entries, Mapping):
            raise ArtifactError(f"Malformed entries in precompiled cubin manifest {manifest_path}.")
        blob_name = payload.get("blob")
        blob_path = None
        if isinstance(blob_name, str) and blob_name:
            blob_path = resolve_artifact_path(bundle_dir, blob_name)
            if not blob_path.is_file():
                raise ArtifactError(f"Missing precompiled cubin blob {blob_path}.")
        buckets = payload.get("buckets")
        direct_index = payload.get("direct_index")
        return cls(
            bundle_dir,
            entries,
            blob_path=blob_path,
            artifact_semantic_hash=str(payload.get("artifact_semantic_hash") or ""),
            direct_launch=bool(payload.get("direct_launch", False)),
            buckets=buckets if isinstance(buckets, Mapping) else None,
            direct_index=direct_index if isinstance(direct_index, Mapping) else None,
            cuda_driver=cuda_driver,
        )

    @classmethod
    def try_build_direct_proxies(
        cls,
        artifact: str | Path,
        root_semantic_hash: str,
        bucket_manifest: Mapping[str, Any],
    ) -> DirectCubinKernelProxy | tuple[DirectCubinKernelProxy, ...] | None:
        """Return verified Triton-free kernel proxies if direct cubin launch covers this bucket."""
        if active_cubin_recorder() is not None:
            return None
        if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
            return None
        bundle = cls.load_if_present(artifact)
        if bundle is None:
            return None
        try:
            if not bundle.direct_launch:
                return None
            if bundle.artifact_semantic_hash != str(root_semantic_hash):
                return None
            bucket_hash = str(bucket_manifest.get("semantic_hash") or "")
            bucket_meta = bundle.buckets.get(bucket_hash)
            if not isinstance(bucket_meta, Mapping):
                return None
            expected_lc = str(bucket_manifest.get("launch_contract_sha256") or "")
            recorded_lc = str(bucket_meta.get("launch_contract_sha256") or "")
            if expected_lc and recorded_lc and expected_lc != recorded_lc:
                raise ArtifactError(
                    "Precompiled cubin manifest launch_contract_sha256 does not match the artifact."
                )
            arg_names_map = bucket_meta.get("kernel_arg_names") or {}
            cold_stages = bucket_meta.get("cold_stages") or {}
            stage_grids = bucket_meta.get("stage_grids") or {}
            packed_activations = set(bucket_meta.get("packed_activations") or ())
            fn_offset_sha = str(bucket_meta.get("function_offset_tables_sha256") or "")
            codegen = bucket_manifest.get("codegen") or {}
            raw_kernels = codegen.get("kernels")

            proxies_by_entry: dict[str, DirectCubinKernelProxy] = {}

            def get_proxy(entry_sym: str) -> DirectCubinKernelProxy:
                proxy = proxies_by_entry.get(entry_sym)
                if proxy is None:
                    proxy = DirectCubinKernelProxy(
                        entry_sym,
                        bucket_semantic_hash=bucket_hash,
                        arg_names=arg_names_map.get(entry_sym, ()),
                        launch_contract_sha256=recorded_lc,
                        function_offset_tables_sha256=fn_offset_sha,
                    )
                    proxies_by_entry[entry_sym] = proxy
                    sg = stage_grids.get(entry_sym)
                    if isinstance(sg, Sequence) and not isinstance(sg, (str, bytes)):
                        proxy.flagmega_stage_grid = tuple(int(v) for v in sg)
                    if entry_sym in packed_activations:
                        proxy.flagmega_packed_activation = True
                    cs = cold_stages.get(entry_sym)
                    if isinstance(cs, Sequence) and len(cs) == 5:
                        phase, layer, experts, s1, s2 = cs
                        proxy.flagmega_cold_stage = (
                            int(phase),
                            layer if isinstance(layer, str) else int(layer),
                            int(experts),
                            get_proxy(str(s1)) if s1 is not None else None,
                            get_proxy(str(s2)) if s2 is not None else None,
                        )
                return proxy

            if raw_kernels is None:
                symbol = str(codegen.get("symbol") or "")
                return get_proxy(symbol)
            return tuple(
                get_proxy(str(spec.get("entry_symbol") or spec["symbol"]))
                for spec in raw_kernels
            )
        finally:
            bundle.close()

    def _read_entry_bytes(self, symbol: str, key: str, entry: Mapping[str, Any]) -> tuple[bytes, bytes]:
        bin_sha = str(entry.get("binary_sha256", ""))
        meta_sha = str(entry.get("metadata_sha256", ""))
        if self._blob_handle is not None and "binary_offset" in entry:
            self._blob_handle.seek(int(entry["binary_offset"]))
            bin_bytes = self._blob_handle.read(int(entry["binary_nbytes"]))
            self._blob_handle.seek(int(entry["metadata_offset"]))
            meta_bytes = self._blob_handle.read(int(entry["metadata_nbytes"]))
        else:
            bin_path = resolve_artifact_path(self.bundle_dir, str(entry.get("binary", "")))
            meta_path = resolve_artifact_path(self.bundle_dir, str(entry.get("metadata", "")))
            if not bin_path.is_file() or not meta_path.is_file():
                raise ArtifactError(f"Missing precompiled kernel binary or metadata for {symbol!r} ({key[:12]}).")
            bin_bytes = bin_path.read_bytes()
            meta_bytes = meta_path.read_bytes()
        if _sha256_bytes(bin_bytes) != bin_sha:
            raise ArtifactError(f"Precompiled kernel binary digest mismatch for {symbol!r} ({key[:12]}).")
        if _sha256_bytes(meta_bytes) != meta_sha:
            raise ArtifactError(f"Precompiled kernel metadata digest mismatch for {symbol!r} ({key[:12]}).")
        return bin_bytes, meta_bytes

    def load_direct_compiled(
        self,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        *,
        bucket_semantic_hash: str = "",
        device: object = None,
    ) -> DirectCudaCompiledKernel | None:
        """Load a cubin directly via libcuda.so.1 without importing Triton."""
        if not self.direct_launch or not self.direct_index:
            return None
        if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
            return None
        symbol = _kernel_symbol(kernel)
        b_hash = str(bucket_semantic_hash or getattr(kernel, "bucket_semantic_hash", ""))
        dkey = compute_direct_key(b_hash, symbol, arguments, launch_options)
        candidates = self.direct_index.get(dkey, ())
        for entry_key in candidates:
            entry = self.entries.get(entry_key)
            if not isinstance(entry, Mapping) or not entry.get("direct_supported"):
                continue
            if not _direct_preconditions_met(entry, arguments):
                continue
            bin_bytes, meta_bytes = self._read_entry_bytes(symbol, entry_key, entry)
            try:
                metadata = json.loads(meta_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise ArtifactError(
                    f"Malformed precompiled kernel metadata for {symbol!r} ({entry_key[:12]}): {error}"
                ) from error
            params = [(int(idx), str(ty)) for idx, ty in entry.get("params", ())]
            pointer_alignments = {int(k): int(v) for k, v in entry.get("pointer_alignments", {}).items()}
            self.hits += 1
            return DirectCudaCompiledKernel(
                cubin_bytes=bin_bytes,
                cubin_sha256=str(entry["binary_sha256"]),
                metadata=metadata,
                params=params,
                pointer_alignments=pointer_alignments,
                device_index=_resolve_device_index(device),
                driver=self._cuda_driver,
            )
        return None

    def launch_direct_helper(
        self,
        symbol: str,
        grid: tuple[int, ...],
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        *,
        namespace: str = HELPER_BUCKET_NAMESPACE,
        device: object = None,
    ) -> bool:
        """Launch a precompiled helper kernel directly via libcuda.so.1 without importing Triton."""
        if not self.direct_launch or not self.direct_index:
            return False
        if os.environ.get("FLAGMEGA_DISABLE_DIRECT_CUBIN") == "1":
            return False
        dkey = compute_direct_key(namespace, symbol, arguments, launch_options)
        candidates = self.direct_index.get(dkey, ())
        if not candidates:
            return False
        device_idx = _resolve_device_index(device)
        for entry_key in candidates:
            entry = self.entries.get(entry_key)
            if not isinstance(entry, Mapping) or not entry.get("direct_supported"):
                continue
            if not _direct_preconditions_met(entry, arguments):
                continue
            cache_key = (entry_key, device_idx)
            cached = self._direct_sessions.get(cache_key)
            if cached is None:
                bin_bytes, meta_bytes = self._read_entry_bytes(symbol, entry_key, entry)
                try:
                    metadata = json.loads(meta_bytes.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as error:
                    raise ArtifactError(
                        f"Malformed precompiled kernel metadata for {symbol!r} ({entry_key[:12]}): {error}"
                    ) from error
                params = [(int(idx), str(ty)) for idx, ty in entry.get("params", ())]
                pointer_alignments = {int(k): int(v) for k, v in entry.get("pointer_alignments", {}).items()}
                compiled = DirectCudaCompiledKernel(
                    cubin_bytes=bin_bytes,
                    cubin_sha256=str(entry["binary_sha256"]),
                    metadata=metadata,
                    params=params,
                    pointer_alignments=pointer_alignments,
                    device_index=device_idx,
                    driver=self._cuda_driver,
                )
                scratch = None
                scratch_size = int(getattr(compiled.metadata, "global_scratch_size", 0) or 0)
                if scratch_size > 0:
                    import torch

                    scratch = SimpleNamespace(
                        buffer=torch.empty(scratch_size, dtype=torch.uint8, device=f"cuda:{device_idx}")
                    )
                session = compiled.bind_session(
                    arguments, tuple(range(len(arguments))), scratch,
                )
                cached = (session, scratch)
                self._direct_sessions[cache_key] = cached
            session, _ = cached
            import torch

            stream_ptr = int(torch.cuda.current_stream(device_idx).cuda_stream)
            gx = int(grid[0]) if len(grid) >= 1 else 1
            gy = int(grid[1]) if len(grid) >= 2 else 1
            gz = int(grid[2]) if len(grid) >= 3 else 1
            session.launch(arguments, (gx, gy, gz), stream_ptr)
            self.hits += 1
            return True
        return False

    def load_compiled(
        self,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        *,
        device: object = None,
    ) -> Any | None:
        b_hash = str(getattr(_STATE, "bucket_semantic_hash", "") or getattr(kernel, "bucket_semantic_hash", ""))
        direct = self.load_direct_compiled(
            kernel, arguments, launch_options, bucket_semantic_hash=b_hash, device=device,
        )
        if direct is not None:
            return direct
        self.misses += 1
        return None


@dataclass(frozen=True)
class PrecompileCaptureSummary:
    bundle_dir: Path
    captured_count: int
    total_binary_bytes: int
    direct_launch: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "captured_count": self.captured_count,
            "total_binary_bytes": self.total_binary_bytes,
            "direct_launch": self.direct_launch,
        }


class PrecompiledCubinRecorder:
    """Capture compiled Triton kernel binaries and direct CUDA launch ABIs into 2 files."""

    def __init__(self, artifact: str | Path) -> None:
        self.artifact = _artifact_root(artifact)
        self.bundle_dir = cubin_bundle_dir(self.artifact)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)
        root_manifest_path = self.artifact / "artifact.json"
        self.artifact_semantic_hash = ""
        if root_manifest_path.is_file():
            try:
                root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
                self.artifact_semantic_hash = artifact_semantic_hash_of(root_manifest)
            except (OSError, ValueError):
                self.artifact_semantic_hash = ""
        self._captured: dict[str, tuple[str, str, bytes, bytes, dict[str, Any]]] = {}
        self._direct_index: dict[str, list[str]] = {}
        self._buckets: dict[str, dict[str, Any]] = {}

    def record_bucket_metadata(
        self,
        manifest: Mapping[str, Any],
        function_offset_specs: Sequence[Mapping[str, Any]],
        kernels: Sequence[Any],
    ) -> None:
        bucket_hash = str(manifest.get("semantic_hash") or "")
        if not bucket_hash:
            return
        bucket_entry = self._buckets.setdefault(
            bucket_hash,
            {
                "launch_contract_sha256": str(manifest.get("launch_contract_sha256") or ""),
                "function_offset_tables_sha256": canonical_function_offset_sha256(function_offset_specs),
                "kernel_arg_names": {},
                "cold_stages": {},
                "stage_grids": {},
                "packed_activations": [],
            },
        )
        arg_names_map: dict[str, list[str]] = bucket_entry["kernel_arg_names"]
        cold_stages: dict[str, list[Any]] = bucket_entry["cold_stages"]
        stage_grids: dict[str, list[int]] = bucket_entry.setdefault("stage_grids", {})
        packed_activations: list[str] = bucket_entry.setdefault("packed_activations", [])

        def register_kernel(k: Any) -> None:
            sym = _kernel_symbol(k)
            names = getattr(k, "arg_names", None)
            if names is not None and sym not in arg_names_map:
                arg_names_map[sym] = [str(n) for n in names]
            sg = getattr(k, "flagmega_stage_grid", None)
            if isinstance(sg, Sequence) and not isinstance(sg, (str, bytes)) and sym not in stage_grids:
                stage_grids[sym] = [int(v) for v in sg]
            if getattr(k, "flagmega_packed_activation", False) and sym not in packed_activations:
                packed_activations.append(sym)
            marker = getattr(k, "flagmega_cold_stage", None)
            if isinstance(marker, tuple) and len(marker) == 5 and sym not in cold_stages:
                phase, layer, experts, s1, s2 = marker
                s1_sym = _kernel_symbol(s1) if s1 is not None else None
                s2_sym = _kernel_symbol(s2) if s2 is not None else None
                cold_stages[sym] = [
                    int(phase),
                    layer if isinstance(layer, str) else int(layer),
                    int(experts),
                    s1_sym,
                    s2_sym,
                ]
                if s1 is not None:
                    register_kernel(s1)
                if s2 is not None:
                    register_kernel(s2)

        for kernel in kernels:
            register_kernel(kernel)

    def record(
        self,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        compiled: Any,
    ) -> None:
        spec = _kernel_specialization(kernel, arguments, launch_options)
        if spec is None or compiled is None:
            return
        key, _, backend, symbol, signature, constexprs, attrs = spec
        binary_ext = getattr(backend, "binary_ext", "cubin")
        b_hash = str(getattr(_STATE, "bucket_semantic_hash", ""))
        dkey = compute_direct_key(b_hash, symbol, arguments, launch_options)
        bucket_list = self._direct_index.setdefault(dkey, [])
        if key not in bucket_list:
            bucket_list.append(key)
        if key in self._captured:
            return
        binary_bytes = getattr(compiled, "kernel", None)
        if not isinstance(binary_bytes, (bytes, bytearray)):
            return
        metadata_group = getattr(compiled, "metadata_group", None) or {}
        meta_src = next((Path(p) for name, p in metadata_group.items() if str(name).endswith(".json")), None)
        if meta_src is None or not meta_src.is_file():
            return
        direct_abi = _extract_direct_abi(kernel, signature, constexprs, attrs, binary_ext)
        self._captured[key] = (symbol, binary_ext, bytes(binary_bytes), meta_src.read_bytes(), direct_abi)

    def record_helper(
        self,
        namespace: str,
        symbol: str,
        kernel: Any,
        arguments: Sequence[object],
        launch_options: Mapping[str, object],
        compiled: Any,
    ) -> None:
        previous_bucket = getattr(_STATE, "bucket_semantic_hash", "")
        _STATE.bucket_semantic_hash = str(namespace)
        try:
            spec = _kernel_specialization(kernel, arguments, launch_options)
            if spec is None or compiled is None:
                return
            key, _, backend, _, signature, constexprs, attrs = spec
            binary_ext = getattr(backend, "binary_ext", "cubin")
            dkey = compute_direct_key(namespace, symbol, arguments, launch_options)
            bucket_list = self._direct_index.setdefault(dkey, [])
            if key not in bucket_list:
                bucket_list.append(key)
            if key in self._captured:
                return
            binary_bytes = getattr(compiled, "kernel", None)
            if not isinstance(binary_bytes, (bytes, bytearray)):
                return
            metadata_group = getattr(compiled, "metadata_group", None) or {}
            meta_src = next((Path(p) for name, p in metadata_group.items() if str(name).endswith(".json")), None)
            if meta_src is None or not meta_src.is_file():
                return
            direct_abi = _extract_direct_abi(kernel, signature, constexprs, attrs, binary_ext)
            self._captured[key] = (symbol, binary_ext, bytes(binary_bytes), meta_src.read_bytes(), direct_abi)
        finally:
            _STATE.bucket_semantic_hash = previous_bucket

    def finalize(self) -> PrecompileCaptureSummary:
        blob_path = self.bundle_dir / CUBIN_BLOB_NAME
        entries: dict[str, dict[str, Any]] = {}
        cursor = 0
        blob_hasher = hashlib.sha256()
        all_direct = bool(self._captured) and bool(self._buckets)
        with blob_path.open("wb") as writer:
            for key in sorted(self._captured):
                symbol, binary_ext, bin_bytes, meta_bytes, direct_abi = self._captured[key]
                bin_offset = cursor
                writer.write(bin_bytes)
                blob_hasher.update(bin_bytes)
                cursor += len(bin_bytes)

                meta_offset = cursor
                writer.write(meta_bytes)
                blob_hasher.update(meta_bytes)
                cursor += len(meta_bytes)

                if not direct_abi.get("direct_supported"):
                    all_direct = False
                entries[key] = {
                    "symbol": symbol,
                    "binary_ext": binary_ext,
                    "binary_offset": bin_offset,
                    "binary_nbytes": len(bin_bytes),
                    "binary_sha256": _sha256_bytes(bin_bytes),
                    "metadata_offset": meta_offset,
                    "metadata_nbytes": len(meta_bytes),
                    "metadata_sha256": _sha256_bytes(meta_bytes),
                    **direct_abi,
                }

        payload = {
            "schema": PRECOMPILED_CUBIN_SCHEMA,
            "artifact_semantic_hash": self.artifact_semantic_hash,
            "direct_launch": all_direct,
            "blob": CUBIN_BLOB_NAME,
            "blob_nbytes": cursor,
            "blob_sha256": blob_hasher.hexdigest(),
            "count": len(entries),
            "buckets": self._buckets,
            "direct_index": self._direct_index,
            "entries": entries,
        }
        write_json_atomic(self.bundle_dir / CUBIN_MANIFEST_NAME, payload)
        total_bytes = sum(int(entry["binary_nbytes"]) for entry in entries.values())
        return PrecompileCaptureSummary(self.bundle_dir, len(entries), total_bytes, direct_launch=all_direct)


def active_cubin_bundle() -> PrecompiledCubinBundle | None:
    return getattr(_STATE, "bundle", None)


def active_cubin_recorder() -> PrecompiledCubinRecorder | None:
    return getattr(_STATE, "recorder", None)


@contextmanager
def bind_cubin_bundle(bundle: PrecompiledCubinBundle | None) -> Iterator[PrecompiledCubinBundle | None]:
    """Bind an already-loaded precompiled cubin bundle to the current thread without reloading."""
    if active_cubin_recorder() is not None:
        yield None
        return
    previous = getattr(_STATE, "bundle", None)
    if bundle is not None:
        _STATE.bundle = bundle
    try:
        yield active_cubin_bundle()
    finally:
        _STATE.bundle = previous


def launch_helper_kernel(
    symbol: str,
    kernel_loader: Callable[[], Any],
    grid: tuple[int, ...],
    arguments: Sequence[object],
    launch_options: Mapping[str, object] | None = None,
    *,
    device: object = None,
    bundle: PrecompiledCubinBundle | None = None,
    namespace: str = HELPER_BUCKET_NAMESPACE,
) -> Any:
    """Launch a runtime helper kernel via direct cubin if bundled, else Triton (recording if active)."""
    options = dict(launch_options or {})
    recorder = active_cubin_recorder()
    active = None if recorder is not None else (bundle or active_cubin_bundle())
    if active is not None and active.launch_direct_helper(
        symbol, grid, arguments, options, namespace=namespace, device=device,
    ):
        return None
    kernel = kernel_loader()
    compiled = kernel[grid](*arguments, **options)
    if recorder is not None:
        recorder.record_helper(namespace, symbol, kernel, arguments, options, compiled)
    return compiled


@contextmanager
def use_precompiled_cubins(
    artifact: str | Path | None,
    *,
    bucket_semantic_hash: str = "",
) -> Iterator[PrecompiledCubinBundle | None]:
    """Attach an artifact's precompiled cubin bundle (or bucket context) to the current thread."""
    previous_bucket = getattr(_STATE, "bucket_semantic_hash", "")
    _STATE.bucket_semantic_hash = str(bucket_semantic_hash)
    if active_cubin_recorder() is not None:
        try:
            yield None
        finally:
            _STATE.bucket_semantic_hash = previous_bucket
        return
    previous = getattr(_STATE, "bundle", None)
    bundle = PrecompiledCubinBundle.load_if_present(artifact)
    _STATE.bundle = bundle
    try:
        yield bundle
    finally:
        if bundle is not None:
            bundle.close()
        _STATE.bundle = previous
        _STATE.bucket_semantic_hash = previous_bucket


@contextmanager
def capture_precompiled_cubins(artifact: str | Path) -> Iterator[PrecompiledCubinRecorder]:
    """Capture every Triton kernel compiled while preparing/warming an artifact."""
    previous_recorder = getattr(_STATE, "recorder", None)
    previous_bundle = getattr(_STATE, "bundle", None)
    recorder = PrecompiledCubinRecorder(artifact)
    _STATE.recorder = recorder
    _STATE.bundle = None
    try:
        yield recorder
    finally:
        _STATE.recorder = previous_recorder
        _STATE.bundle = previous_bundle


__all__ = [
    "CUBIN_BLOB_NAME",
    "CUBIN_DIR_REL",
    "CUBIN_MANIFEST_NAME",
    "HELPER_BUCKET_NAMESPACE",
    "PRECOMPILED_CUBIN_SCHEMA",
    "DirectCubinKernelProxy",
    "PrecompileCaptureSummary",
    "PrecompiledCubinBundle",
    "PrecompiledCubinRecorder",
    "active_cubin_bundle",
    "active_cubin_recorder",
    "artifact_semantic_hash_of",
    "bind_cubin_bundle",
    "canonical_function_offset_sha256",
    "capture_precompiled_cubins",
    "compute_direct_key",
    "cubin_bundle_dir",
    "launch_helper_kernel",
    "use_precompiled_cubins",
]
