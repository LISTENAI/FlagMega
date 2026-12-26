# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validated artifact-to-runtime-module loader."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import linecache
import marshal
import os
import sys
import threading
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from types import SimpleNamespace

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.artifacts.program_sources import program_source_records
from flagmega.artifacts.reader import VerifiedCppProgramBundle, VerifiedMultiBucketPackage
from flagmega.artifacts.reader import _read_artifact as load_artifact
from flagmega.contracts.runtime import load_runtime_host
from flagmega.errors import ArtifactError
from flagmega.runtime.core.registry import package_registry as package_registry

_SOURCE_LINES_LOCK = threading.RLock()
_SOURCE_LINES_MAP: dict[str, list[str]] = {}
_ORIG_GETSOURCELINES = inspect.getsourcelines
_FAST_GETSOURCELINES_DEPTH = 0


def _locate_def_header(lines: list[str], start_idx: int):
    n = len(lines)
    if not (0 <= start_idx < n):
        return None
    first = start_idx
    line = lines[start_idx]
    stripped = line.lstrip(" ")
    indent = len(line) - len(stripped)
    prefix = " " * indent
    if stripped.startswith("@"):
        def_idx = start_idx + 1
        while def_idx < n:
            cur = lines[def_idx]
            cs = cur.lstrip(" ")
            if cs.startswith("def "):
                return first, def_idx, indent
            if cs.startswith("@") or not cs or cs[0] in "\r\n#" or (len(cur) - len(cs)) > indent:
                def_idx += 1
                continue
            return None
        return None
    if stripped.startswith("def "):
        while first > 0:
            prev = lines[first - 1]
            if prev.startswith(prefix) and prev[indent:indent + 1] == "@":
                first -= 1
            else:
                break
        return first, start_idx, indent
    return None


def _paren_delta(text: str) -> int:
    return (
        text.count("(") + text.count("[") + text.count("{")
        - text.count(")") - text.count("]") - text.count("}")
    )


def _fast_function_block(lines: list[str], start_idx: int):
    header = _locate_def_header(lines, start_idx)
    if header is None:
        return None
    first, def_idx, indent = header
    n = len(lines)
    idx = def_idx + 1
    last_code = def_idx
    paren = _paren_delta(lines[def_idx])
    triple = None
    while idx < n:
        ln = lines[idx]
        if triple is not None:
            if triple in ln and ln.count(triple) % 2 == 1:
                triple = None
            last_code = idx
            idx += 1
            continue
        s = ln.lstrip(" \t")
        if s and s[0] not in "\r\n#":
            if paren <= 0 and (len(ln) - len(s)) <= indent:
                break
            last_code = idx
        if '"""' in ln and ln.count('"""') % 2 == 1:
            triple = '"""'
        elif "'''" in ln and ln.count("'''") % 2 == 1:
            triple = "'''"
        if triple is None:
            code_part = ln.split("#", 1)[0]
            if '"' not in code_part and "'" not in code_part:
                paren += _paren_delta(code_part)
            elif paren > 0:
                return None
        idx += 1
    return lines[first:last_code + 1], first + 1


def _fast_getsourcelines(obj):
    code = getattr(obj, "__code__", None)
    if code is not None:
        lines = _SOURCE_LINES_MAP.get(code.co_filename)
        if lines is not None:
            result = _fast_function_block(lines, code.co_firstlineno - 1)
            if result is not None:
                return result
    return _ORIG_GETSOURCELINES(obj)


@contextmanager
def _fast_program_source_lines():
    global _FAST_GETSOURCELINES_DEPTH
    with _SOURCE_LINES_LOCK:
        if _FAST_GETSOURCELINES_DEPTH == 0:
            inspect.getsourcelines = _fast_getsourcelines
        _FAST_GETSOURCELINES_DEPTH += 1
    registered: list[str] = []
    try:
        yield registered
    finally:
        with _SOURCE_LINES_LOCK:
            for filename in registered:
                _SOURCE_LINES_MAP.pop(filename, None)
            _FAST_GETSOURCELINES_DEPTH -= 1
            if _FAST_GETSOURCELINES_DEPTH == 0:
                inspect.getsourcelines = _ORIG_GETSOURCELINES


def _bytecode_cache_path(filename: str, raw: bytes) -> Path:
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    tag = f"py{sys.version_info.major}{sys.version_info.minor}_{sys.version_info.micro}"
    digest = hashlib.blake2b(digest_size=16)
    digest.update(filename.encode("utf-8"))
    digest.update(b"\0")
    digest.update(raw)
    key = digest.hexdigest()
    return cache_home / "flagtree" / "flagmega-program-bytecode" / tag / key[:2] / f"{key}.bc"


def _compile_cached_source(source: Path, raw: bytes):
    filename = str(source)
    cache_path = _bytecode_cache_path(filename, raw)
    try:
        code = marshal.loads(cache_path.read_bytes())
        if getattr(code, "co_filename", None) == filename:
            return code
    except (OSError, EOFError, ValueError, TypeError):
        pass
    code = compile(raw, filename, "exec")
    with suppress(OSError, ValueError, TypeError):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(marshal.dumps(code))
        os.replace(tmp, cache_path)
    return code


def load(path: str | Path, *, device: str | None = None, shared_rdata=None, diagnostic_resources=None,
         frozen_native=None, expert_bank_pins=None, trust_verified: bool = False, worker_count=None):
    return load_runtime_host().load(
        path, device=device, shared_rdata=shared_rdata, diagnostic_resources=diagnostic_resources,
        frozen_native=frozen_native, expert_bank_pins=expert_bank_pins, trust_verified=trust_verified,
        worker_count=worker_count,
    )


def _load_cpp_bundle(artifact, manifest, module, package, packages, resolve_hal, *, device, trust_verified):
    if "host_staging" not in manifest:
        raise ArtifactError("C++ multi-program serve bundles currently require host-staged decode/prefill entries.")
    from flagmega.runtime.programs.cpp_bundle_runtime import HostStagedCppBundleRuntime

    shared_host = {"host_staging": manifest["host_staging"]}
    children = tuple(
        (
            program.tokens,
            _create_runtime(
                artifact,
                {**program.manifest, **shared_host},
                program.module,
                None,
                packages,
                resolve_hal,
                trust_verified=trust_verified,
            ),
        )
        for program in package.programs
    )
    leading_nbytes = int(manifest["shared_leading_rdata"]["nbytes"])
    result = HostStagedCppBundleRuntime(
        artifact, manifest, module, children, leading_nbytes=leading_nbytes,
    )
    if trust_verified:
        result._trust_verified = True
    return result.load(device) if device is not None else result


def load_with_registry(path, packages, resolve_hal, *, device=None, shared_rdata=None,
                       diagnostic_resources=None, frozen_native=None, expert_bank_pins=None,
                       trust_verified: bool = False, worker_count=None):
    artifact = Path(path).resolve()
    if frozen_native is not None:
        from flagmega.runtime.backends.triton.frozen_native import FrozenNativeSpecializations
        if type(frozen_native) is not FrozenNativeSpecializations:
            raise ArtifactError("frozen_native requires typed FrozenNativeSpecializations.")
    if diagnostic_resources is not None:
        from flagmega.runtime.profiling.diagnostic_resources import DiagnosticResourceContract
        if type(diagnostic_resources) is not DiagnosticResourceContract:
            raise ArtifactError("diagnostic_resources requires a typed DiagnosticResourceContract.")
    # The runtime adapter digests rdata while mapping its chip segment and
    # expert images while copying the resident tier and registering the cold tier.
    manifest, module, package = load_artifact(
        artifact, verify_rdata_payload=False, expert_bank_pins=expert_bank_pins,
        trust_verified=trust_verified,
    )
    if isinstance(package, VerifiedCppProgramBundle):
        if any(value is not None for value in (shared_rdata, diagnostic_resources, frozen_native)):
            raise ArtifactError("C++ serve bundles own their shared pools and program contracts.")
        return _load_cpp_bundle(
            artifact, manifest, module, package, packages, resolve_hal,
            device=device, trust_verified=trust_verified,
        )
    if isinstance(package, VerifiedMultiBucketPackage):
        if any(value is not None for value in (shared_rdata, diagnostic_resources, frozen_native)):
            raise ArtifactError("Multi-bucket artifacts own their shared pools and program contracts.")
        from flagmega.runtime.programs.multi_bucket_runtime import (
            HostStagedMultiBucketRuntime,
            MultiBucketCallGraphRuntime,
        )

        shared = {"rdata": manifest["shared_readonly"]}
        for key in ("host_staging", "expert_bank", "host_kernels"):
            if key in manifest:
                shared[key] = manifest[key]
        host_staged = "host_staging" in shared

        from flagmega.runtime.backends.triton.precompiled_cubins import artifact_semantic_hash_of

        root_hash = artifact_semantic_hash_of(manifest)
        host_adapter_id = next((bucket.spec.id for bucket in package.buckets
                                if bucket.spec.ranges.get("tokens") == (1, 1)), manifest["anchor_bucket_id"])
        children = tuple(
            (bucket.spec, _create_runtime(
                artifact, {**bucket.manifest, **shared}, bucket.module, bucket.package, packages, resolve_hal,
                multi_bucket=not (host_staged and bucket.spec.id == host_adapter_id),
                trust_verified=trust_verified,
                root_semantic_hash=root_hash,
            ))
            for bucket in package.buckets
        )
        runtime = HostStagedMultiBucketRuntime if host_staged else MultiBucketCallGraphRuntime
        result = runtime(artifact, manifest, module, package.abi, children)
        if trust_verified:
            result._trust_verified = True
        return result.load(device) if device is not None else result
    result = _create_runtime(
        artifact, manifest, module, package, packages, resolve_hal,
        diagnostic_resources=diagnostic_resources, frozen_native=frozen_native,
        trust_verified=trust_verified,
    )
    if worker_count is not None:
        codegen = manifest.get("codegen")
        target = str(manifest.get("target", ""))
        contract = codegen.get("cpu_execution") if isinstance(codegen, Mapping) else None
        maximum = contract.get("worker_count") if isinstance(contract, Mapping) else None
        if (
            device is None or target != "cpu-aarch64"
            or not isinstance(contract, Mapping)
            or contract.get("execution_policy") != "cpu-worker/v1"
        ):
            raise ArtifactError("Runtime worker_count requires a loaded cpu-worker/v1 Artifact.")
        if type(worker_count) is not int or type(maximum) is not int or not 1 <= worker_count <= maximum:
            raise ArtifactError(
                f"Runtime worker_count must be between 1 and the Artifact maximum {maximum}."
            )
        if shared_rdata is not None:
            return result.load(device, shared_rdata=shared_rdata, worker_count=worker_count)
        return result.load(device, worker_count=worker_count)
    if shared_rdata is not None:
        if device is None:
            raise ArtifactError("Shared readonly loading requires a device and a TIR call graph.")
        return _bind_context(result, "load_with_shared_rdata", device, shared_rdata)
    return result.load(device) if device is not None else result


def _create_runtime(artifact, manifest, module, package, packages, resolve_hal, *,
                    multi_bucket=False, diagnostic_resources=None, frozen_native=None,
                    trust_verified=False, root_semantic_hash=None):
    codegen = manifest.get("codegen")
    if manifest.get("status") != "executable" or not isinstance(codegen, Mapping):
        raise ArtifactError("FlagMega artifact does not contain an executable package.")
    kind = str(codegen.get("kind", ""))
    target = str(manifest.get("target", ""))
    diagnostic_context = None
    frozen_context = None if frozen_native is None else frozen_native.bind(artifact, manifest)
    if diagnostic_resources is not None:
        # Bind source/config/evidence bytes before source import or device load.
        diagnostic_context = diagnostic_resources.bind(artifact, manifest)
    adapter = packages.resolve(f"multi_bucket.{kind}" if multi_bucket else kind, target)
    if module is not None and module.metadata.get("expert_bank") is not None and (
            not adapter.supports_specializations or manifest.get("expert_bank") is None):
        raise ArtifactError("Expert bank requires a verified Triton artifact and its packed assets.")
    if frozen_context is not None and not adapter.supports_specializations:
        raise ArtifactError("Frozen native selection requires the normal TIR call-graph adapter.")
    if diagnostic_context is not None and not adapter.supports_specializations:
        raise ArtifactError("This adapter does not support diagnostic resource contracts.")
    options = {}
    if adapter.configure_host:
        hal = resolve_hal(target)
        hal.prepare_process_environment(target)
        hal.validate_artifact_storage(manifest, target)
        options = {"hal": hal, "package_descriptor": package}
        if trust_verified:
            options["trust_verified"] = True
    if not adapter.python_source:
        kernel = None
    else:
        kernel = None
        if frozen_context is None and diagnostic_context is None:
            from flagmega.runtime.backends.triton.precompiled_cubins import PrecompiledCubinBundle

            kernel = PrecompiledCubinBundle.try_build_direct_proxies(
                artifact,
                root_semantic_hash or str(manifest.get("semantic_hash") or ""),
                manifest,
            )
        if kernel is None:
            source = resolve_artifact_path(artifact, str(codegen.get("source", "")))
            module_name = f"_flagmega_artifact_{manifest['semantic_hash'][:16]}"
            records = program_source_records(codegen)
            if records:
                generated = _load_program_sources(artifact, codegen, records, module_name)
            else:
                generated = _import_source(source, module_name)
            kernel = _resolve_kernel(generated, codegen, source)
    result = adapter.factory(artifact, manifest, module, kernel, **options)
    if trust_verified:
        result._trust_verified = True
    if frozen_context is not None:
        _bind_context(result, "bind_frozen_native", frozen_context)
    if diagnostic_context is not None:
        _bind_context(result, "bind_diagnostic_resources", diagnostic_context)
    return result


def _bind_context(runtime, hook, *args):
    bind = getattr(runtime, hook, None)
    if bind is None:
        raise ArtifactError(f"Runtime package adapter does not support {hook}.")
    return bind(*args)


def _import_source(source, module_name, *, registered_lines=None, use_bytecode_cache=False):
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ArtifactError(f"Cannot import generated kernel source {source}.")
    generated = importlib.util.module_from_spec(spec)
    try:
        raw = source.read_bytes()
        filename = str(source)
        if registered_lines is not None:
            lines = raw.decode("utf-8").splitlines(keepends=True)
            linecache.cache[filename] = (len(raw), None, lines, filename)
            _SOURCE_LINES_MAP[filename] = lines
            registered_lines.append(filename)
        code = _compile_cached_source(source, raw) if use_bytecode_cache else compile(raw, filename, "exec")
        exec(code, vars(generated))
    except Exception as error:
        raise ArtifactError(f"Cannot import generated kernel source {source}: {error}.") from error
    return generated


def _load_program_sources(artifact, codegen, records, module_name):
    entries = {}
    with _fast_program_source_lines() as registered:
        for record in records:
            source = resolve_artifact_path(artifact, record["source"])
            generated = _import_source(
                source, f"{module_name}_{record['symbol']}",
                registered_lines=registered, use_bytecode_cache=True,
            )
            for symbol in record["symbols"]:
                try:
                    entries[symbol] = getattr(generated, symbol)
                except AttributeError as error:
                    raise ArtifactError(f"Program source {source} has no entry {symbol!r}.") from error
    aliases = codegen.get("program_entry_aliases", {})
    for symbol in aliases:
        target = symbol
        while target in aliases:
            target = aliases[target]
        entries[symbol] = entries[target]
    return SimpleNamespace(**entries)


def _resolve_kernel(generated, codegen: Mapping[str, object], source: Path):
    """Resolve a manifest's entry kernel(s) from the generated module.

    Every artifact today has a single top-level `codegen["symbol"]` and
    resolves to one JITFunction, exactly as before. Artifacts that opt in
    to a kernel sequence (kernel-launch boundaries instead of in-kernel
    grid barriers -- see perf-iteration/ITERATION.md Trial 31-32) describe
    it via `codegen["kernels"]`, a list of `{"symbol": ...}` entries in
    launch order; this resolves each and returns a tuple instead of a
    single JITFunction, which `GeneratedTirCallGraphModule.__init__`
    distinguishes via `isinstance(kernel, tuple)`.
    """
    raw_kernels = codegen.get("kernels")
    if raw_kernels is None:
        symbol = str(codegen.get("symbol", ""))
        try:
            return getattr(generated, symbol)
        except AttributeError as error:
            raise ArtifactError(f"Generated source has no entry symbol {symbol!r}.") from error
    symbols = tuple(str(spec["symbol"]) for spec in raw_kernels)
    resolved = []
    for symbol in symbols:
        try:
            resolved.append(getattr(generated, symbol))
        except AttributeError as error:
            raise ArtifactError(
                f"Generated source {source} has no entry symbol {symbol!r} "
                f"(from codegen['kernels'])."
            ) from error
    return tuple(resolved)


__all__ = ["load"]
