# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validated artifact-to-runtime-module loader."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.artifacts.program_sources import program_source_records
from flagmega.artifacts.reader import _read_artifact as load_artifact
from flagmega.contracts.runtime import load_runtime_host
from flagmega.errors import ArtifactError
from flagmega.runtime.core.registry import package_registry as package_registry


def load(path: str | Path, *, device: str | None = None, shared_rdata=None, diagnostic_resources=None,
         frozen_native=None, expert_bank_pins=None):
    return load_runtime_host().load(
        path, device=device, shared_rdata=shared_rdata, diagnostic_resources=diagnostic_resources,
        frozen_native=frozen_native, expert_bank_pins=expert_bank_pins,
    )


def load_with_registry(path, packages, resolve_hal, *, device=None, shared_rdata=None,
                       diagnostic_resources=None, frozen_native=None, expert_bank_pins=None):
    artifact = Path(path).resolve()
    if frozen_native is not None:
        from flagmega.runtime.memory.frozen_native import FrozenNativeSpecializations
        if type(frozen_native) is not FrozenNativeSpecializations:
            raise ArtifactError("frozen_native requires typed FrozenNativeSpecializations.")
    if diagnostic_resources is not None:
        from flagmega.runtime.profiling.diagnostic_resources import DiagnosticResourceContract
        if type(diagnostic_resources) is not DiagnosticResourceContract:
            raise ArtifactError("diagnostic_resources requires a typed DiagnosticResourceContract.")
    # The runtime adapter digests rdata while mapping its chip segment and
    # expert images while copying the resident tier and registering the cold tier.
    manifest, module, package = load_artifact(artifact, verify_rdata_payload=False, expert_bank_pins=expert_bank_pins)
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
    adapter = packages.resolve(kind, target)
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
        options = {"hal": hal, "package_descriptor": package}
    if not adapter.python_source:
        kernel = None
    else:
        source = resolve_artifact_path(artifact, str(codegen.get("source", "")))
        module_name = f"_flagmega_artifact_{manifest['semantic_hash'][:16]}"
        records = program_source_records(codegen)
        if records:
            generated = _load_program_sources(artifact, codegen, records, module_name)
        else:
            generated = _import_source(source, module_name)
        kernel = _resolve_kernel(generated, codegen, source)
    result = adapter.factory(artifact, manifest, module, kernel, **options)
    if frozen_context is not None:
        _bind_context(result, "bind_frozen_native", frozen_context)
    if diagnostic_context is not None:
        _bind_context(result, "bind_diagnostic_resources", diagnostic_context)
    if shared_rdata is not None:
        if device is None:
            raise ArtifactError("Shared readonly loading requires a device and a TIR call graph.")
        return _bind_context(result, "load_with_shared_rdata", device, shared_rdata)
    return result.load(device) if device is not None else result


def _bind_context(runtime, hook, *args):
    bind = getattr(runtime, hook, None)
    if bind is None:
        raise ArtifactError(f"Runtime package adapter does not support {hook}.")
    return bind(*args)


def _import_source(source, module_name):
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ArtifactError(f"Cannot import generated kernel source {source}.")
    generated = importlib.util.module_from_spec(spec)
    try:
        exec(compile(source.read_bytes(), str(source), "exec"), vars(generated))
    except Exception as error:
        raise ArtifactError(f"Cannot import generated kernel source {source}: {error}.") from error
    return generated


def _load_program_sources(artifact, codegen, records, module_name):
    entries = {}
    for record in records:
        source = resolve_artifact_path(artifact, record["source"])
        generated = _import_source(source, f"{module_name}_{record['symbol']}")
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
