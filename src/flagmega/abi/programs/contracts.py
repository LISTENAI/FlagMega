# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch and source identities for execution programs."""

import re
from collections.abc import Mapping
from pathlib import PurePath

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.errors import ArtifactError, CodegenError
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T

PROGRAM_SOURCE_LAYOUT = "flagmega.triton-program-sources/v2"


KERNEL_PROGRAM_SCHEMA = "flagmega.kernel-programs/v1"

KERNEL_PROGRAM_DAG_SCHEMA = "flagmega.kernel-programs/v2-dag"

KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA = "flagmega.kernel-programs/v3-dag-completion"

KERNEL_PROGRAM_MESH_SCHEMA = "flagmega.kernel-programs/v5-mesh"

KERNEL_PROGRAM_MESH_DAG_SCHEMA = "flagmega.kernel-programs/v7-mesh-dag"

ASCEND_PROGRAM_OPTIONS = (
    "num_stages", "set_workspace_multibuffer", "enable_hivm_auto_cv_balance", "unit_flag",
    "enable_ubuf_saving", "multibuffer",
)

def ascend_launch_options(spec, *, error_type=CodegenError):
    """Validate the Ascend fields shared by packaging and runtime preparation."""
    options = {key: spec[key] for key in ASCEND_PROGRAM_OPTIONS if key in spec}
    for key, value in options.items():
        if key == "num_stages":
            valid = type(value) is int and 1 <= value <= 8
        elif key == "set_workspace_multibuffer":
            valid = type(value) is int and value in (2, 4)
        elif key == "unit_flag":
            valid = value is None or type(value) is bool
        else:
            valid = type(value) is bool
        if not valid:
            raise error_type(f"Invalid Ascend launch option {key}={value!r}.")
    return options


KERNEL_PROGRAM_FUNCTION_SCHEMA = "flagmega.kernel-programs/v4-functions"


KERNEL_PROGRAM_STRUCTURED_SCHEMA = 'flagmega.kernel-programs/v6-structured'


def is_bounded_pdl_bucket(metadata):
    binding = metadata.get(BINDING_KEY, {})
    token_range = binding.get("ranges", {}).get("tokens")
    return (binding.get("role") == SPECULATIVE_VERIFY_ROLE
            and token_range is not None and token_range[1] <= MAX_SMALL_T)


def pdl_ordered_entries(launches):
    """All invocations of a PDL entry must use ordinary same-stream program edges."""
    # A shared-expert fork records its event before this launch. The forked
    # branch reads inputs already published by the preceding program.
    entries = {launch["entry_symbol"] for launch in launches}
    entries.difference_update(
        launch["entry_symbol"] for launch in launches
        if (launch.get("program_kind") != "ordinary"
            or launch.get("invocation_kind") != "program"
            or launch.get("requires_grid_wide_sync") or launch.get("stream_index", 0)
            or any(value for key, value in launch.items()
                   if key != "fork_shared" and key.startswith(("fork_", "join_"))))
    )
    return entries


def program_source_records(codegen):
    if "program_source_layout" not in codegen:
        if "program_sources" in codegen or "program_entry_aliases" in codegen:
            raise ArtifactError("Program sources require a declared source layout.")
        return ()
    if codegen["program_source_layout"] != PROGRAM_SOURCE_LAYOUT:
        raise ArtifactError("Unsupported Triton program source layout.")
    records = codegen.get("program_sources")
    aliases = codegen.get("program_entry_aliases", {})
    if not isinstance(records, (tuple, list)) or not records or not isinstance(aliases, Mapping):
        raise ArtifactError("Program source layout requires source records and entry aliases.")
    entries, exports, paths = set(), set(), set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ArtifactError("Program source record must be an object.")
        entry, names, path = record.get("symbol"), record.get("symbols"), record.get("source")
        if (not isinstance(entry, str) or not entry.isidentifier()
                or not isinstance(names, (tuple, list)) or entry not in names
                or any(not isinstance(name, str) or not name.isidentifier() for name in names)
                or len(set(names)) != len(names) or entries.intersection({entry})
                or exports.intersection(names) or not isinstance(path, str) or not path or path in paths
                or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("source_sha256", "")))):
            raise ArtifactError("Invalid or duplicated program source exports or identity.")
        entries.add(entry)
        exports.update(names)
        paths.add(path)
    if any(not isinstance(name, str) or not name.isidentifier()
           or not isinstance(target, str) or not target.isidentifier()
           or name in exports for name, target in aliases.items()):
        raise ArtifactError("Invalid program source entry alias.")
    for name in aliases:
        active = set()
        target = name
        while target in aliases:
            if target in active:
                raise ArtifactError("Cyclic program source entry aliases.")
            active.add(target)
            target = aliases[target]
        if target not in exports:
            raise ArtifactError("Program source entry alias has no definition.")
    kernels = codegen.get("kernels")
    required = ({spec["symbol"] for spec in kernels} if kernels is not None else {codegen["symbol"]})
    if not required <= exports | set(aliases):
        raise ArtifactError("Program source files do not cover the declared entries.")
    return tuple(records)


def verify_source_program_literals(codegen, raw, kernels):
    records = program_source_records(codegen)
    scoped = bool(records)
    exports = {name: record for record in records for name in record["symbols"]}
    aliases = codegen.get("program_entry_aliases", {})

    def record_for(symbol):
        while symbol in aliases:
            symbol = aliases[symbol]
        return exports[symbol]

    by_source = {}
    if scoped:
        for spec in raw:
            path = record_for(spec["symbol"])["source"]
            by_source.setdefault(path, []).append(spec)

    def matches(filename, relative):
        parts = PurePath(relative).parts
        return bool(parts) and PurePath(filename).parts[-len(parts):] == parts

    for spec, kernel in zip(raw, kernels, strict=True):
        function = getattr(kernel, "fn", kernel)
        expected = raw
        if scoped:
            filename = getattr(getattr(function, "__code__", None), "co_filename", "")
            if not matches(filename, codegen["source"]):
                record = record_for(spec["symbol"])
                if not matches(filename, record["source"]):
                    raise ArtifactError("Kernel program does not resolve its declared source file.")
                expected = by_source[record["source"]]
        literal = getattr(function, "__globals__", {}).get("FLAGMEGA_KERNEL_PROGRAMS")
        if plain_package_value(literal) != plain_package_value(expected):
            raise ArtifactError("Kernel program launch resources differ from the verified source.")


def ascend_program_options(platform, calls):
    if platform != "ascend":
        return {}
    options = {}
    for call in calls:
        parameters = call["parameters"]
        selected = ascend_launch_options({
            key: parameters[f"ascend_{key}"] for key in ASCEND_PROGRAM_OPTIONS
            if f"ascend_{key}" in parameters
        })
        for key, value in selected.items():
            if key in options and options[key] != value:
                raise CodegenError(f"Ascend program has conflicting {key} selections.")
            options[key] = value
    return options



PROGRAM_SOURCE_KIND = "codegen.triton-program/v1"


def program_source_section_name(record):
    return f"codegen.program.{record['symbol']}"


def verify_program_source_sections(codegen, sections, *, supported):
    records = program_source_records(codegen)
    expected = {program_source_section_name(record): record for record in records}
    actual = {name: section for name, section in sections.items()
              if name.startswith("codegen.program.") or section.kind == PROGRAM_SOURCE_KIND}
    if actual.keys() != expected.keys():
        raise ArtifactError("Artifact program source sections do not match its declared source files.")
    if records and not supported:
        raise ArtifactError("Program source layout requires the Triton codegen backend.")
    for name, record in expected.items():
        section = actual[name]
        if (section.kind != PROGRAM_SOURCE_KIND or section.path != record["source"]
                or section.sha256 != record["source_sha256"]):
            raise ArtifactError("Artifact program source descriptor does not match its source section.")
    return records
