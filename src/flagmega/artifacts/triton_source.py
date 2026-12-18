# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read generated launch literals without importing the device compiler."""

import ast

from flagmega.abi.programs.shared_validation import SharedProgramBindings
from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError

_Q8_VECTOR_TILE = "_flagmega_q8_0_k256_local_tile"


def _assignments(tree):
    return {
        target.id: statement.value
        for statement in tree.body if isinstance(statement, ast.Assign)
        for target in statement.targets if isinstance(target, ast.Name)
    }


def _literal(assignments, name, expected):
    try:
        value = ast.literal_eval(assignments[name]) if name in assignments else None
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"Invalid generated source launch literal {name}.") from error
    if value != expected:
        raise ArtifactError(f"Generated source {name} differs from the verified launch resources.")


def _entry_definitions(tree):
    top = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, builder in tuple(top.items()):
        if not name.startswith("_flagmega_build_"):
            continue
        symbol = name.removeprefix("_flagmega_build_")
        returned = builder.body[-1]
        if isinstance(returned, ast.Return) and isinstance(returned.value, ast.Name) and returned.value.id == symbol:
            top.update((node.name, node) for node in builder.body
                       if isinstance(node, ast.FunctionDef) and node.name == symbol)
    return top


def _entry(symbol, assignments, definitions):
    visited = set()
    while symbol not in visited:
        visited.add(symbol)
        value = assignments.get(symbol)
        if isinstance(value, ast.Name):
            symbol = value.id
            continue
        definition = definitions.get(symbol)
        if definition is not None:
            return definition
        break
    raise ArtifactError(f"Generated source has no definition for entry {symbol!r}.")


def _verify_signature(entry, expected):
    args = entry.args
    parameters = (*args.posonlyargs, *args.args, *args.kwonlyargs)
    names = [arg.arg for arg in parameters]
    if args.vararg or args.kwarg or (expected is not None and names != expected):
        raise ArtifactError(f"Generated entry {entry.name!r} differs from the verified runtime signature.")


def _verify_q8_literals(codegen, tree, launches):
    schedule = codegen.get("q8_schedule")
    if schedule is None:
        return
    selected = set(schedule["vectorized_calls"])
    has_vector_tile = any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                          and node.func.id == _Q8_VECTOR_TILE for node in ast.walk(tree))
    expected = any(selected.intersection(launch["calls"]) for launch in launches)
    if expected != has_vector_tile:
        raise ArtifactError("Artifact Q8_0 source differs from the resolved schedule.")


def _read_source(artifact, path):
    try:
        return ast.parse(resolve_artifact_path(artifact, path).read_bytes(), filename=path)
    except (OSError, SyntaxError, ValueError) as error:
        raise ArtifactError(f"Cannot parse generated source {path!r}.") from error


def _verify_source(tree, codegen, launches, *, local=None, shared=None):
    assignments = _assignments(tree)
    definitions = _entry_definitions(tree)
    tables = codegen.get("function_offset_tables") or None
    _literal(assignments, "FLAGMEGA_FUNCTION_OFFSET_TABLES", tables)
    if launches is None:
        entry = _entry(codegen["symbol"], assignments, definitions)
        _verify_signature(entry, codegen["signature_arguments"])
        return
    _literal(assignments, "FLAGMEGA_KERNEL_PROGRAMS", launches)
    _literal(assignments, "FLAGMEGA_PROGRAM_EXECUTION", codegen.get("program_execution"))
    for launch in launches if local is None else local:
        symbol = launch["symbol"]
        aliases = codegen.get("program_entry_aliases", {})
        lookup = launch["entry_symbol"] if local is not None and symbol in aliases else symbol
        entry = _entry(lookup, assignments, definitions)
        if entry.name != launch.get("entry_symbol", symbol):
            raise ArtifactError(f"Generated program {symbol!r} resolves a different physical entry.")
        if "argument_bindings" not in launch:
            _verify_signature(entry, codegen["signature_arguments"])
        else:
            _verify_signature(entry, None)
            formals = [arg.arg for arg in entry.args.args]
            if len(formals) != len(launch["argument_bindings"]):
                raise ArtifactError(f"Generated program {symbol!r} has a different physical argument count.")
            if shared is not None:
                shared.verify(launch, formals)
    _verify_q8_literals(codegen, tree, launches)


def verify_triton_source(artifact, codegen, records, module, abi):
    launches = codegen.get("kernels") or None
    shared = None
    if launches and any("entry_function" in spec for spec in launches):
        shared = SharedProgramBindings(module, abi, codegen)
    _verify_source(_read_source(artifact, codegen["source"]), codegen, launches, shared=shared)
    for record in records:
        local = None if launches is None else [
            spec for spec in launches if spec.get("entry_symbol", spec["symbol"]) == record["symbol"]
        ]
        tree = _read_source(artifact, record["source"])
        _verify_source(tree, codegen, local, local=local)
