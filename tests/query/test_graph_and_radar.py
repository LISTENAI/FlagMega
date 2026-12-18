# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess

from flagmega.query import build_codebase_graph, query_deps, query_radar, query_symbols


def _write(root, relative, text=""):
    path = root / "src/flagmega" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_graph_symbols_and_dependency_edges(tmp_path):
    _write(tmp_path, "__init__.py")
    _write(tmp_path, "ir/__init__.py")
    _write(tmp_path, "ir/schema.py")
    module = _write(tmp_path, "contracts/example.py", '''\
"""Module summary.

More details.
"""
from dataclasses import dataclass as record
from typing import Protocol as Contract
from ..ir import schema
from ..ir.schema import Shape

class Provider(Contract):
    def run(self, value: int) -> int: ...

@record
class Result:
    value: int = 2

    async def test(self, x, /, *, y: int = 1) -> int:
        if x and y or x:
            return y if x else 0
        return 0
''')
    graph = build_codebase_graph(tmp_path)
    source = graph.modules["flagmega.contracts.example"]
    assert source.layer == "L1"
    assert source.subsystem == "contracts"
    assert source.docstring == "Module summary."
    assert source.internal_imports == ("flagmega.ir.schema",)
    assert source.external_imports == ("dataclasses", "typing")
    assert source.fan_out == 1
    assert graph.modules["flagmega.ir.schema"].fan_in == 1
    assert source.max_complexity == 2
    provider, result = source.classes
    assert provider.is_protocol and provider.bases == ("Contract",)
    assert result.is_dataclass and result.fields == ("value: int = 2",)
    assert result.methods[0].signature == "async test(self, x, /, *, y: int=1) -> int"
    assert source.loc == len(module.read_text().splitlines())

    for reference in (module, str(module), source.path, source.module, "contracts.example", "contracts"):
        assert query_symbols(graph, reference)["modules"][0]["module"] == source.module
    assert query_deps(graph, "ir.schema")["incoming"] == [source.module]
    assert query_deps(graph, source.path)["outgoing"] == {"L1": {"ir": ["flagmega.ir.schema"]}}
    internal = query_deps(graph, "flagmega")["internal_edges"]
    assert [(edge["source"], edge["target"]) for edge in internal] == list(graph.edges)
    assert internal[0]["source_line"] == 7
    assert not (tmp_path / ".ruff_cache").exists()


def test_radar_ranks_methods_scopes_and_near_cap_directories(tmp_path):
    _write(tmp_path, "query/__init__.py")
    for i in range(13):
        _write(tmp_path, f"query/file_{i:02}.py")
        _write(tmp_path, f"runtime/file_{i:02}.py")
    _write(tmp_path, "runtime/__init__.py")
    _write(tmp_path, "runtime/backends/example.py")
    _write(tmp_path, "ir/__init__.py")
    path = _write(tmp_path, "query/branching.py", """\
from flagmega import ir

async def score(xs):
    async for x in xs:
        async with x:
            pass
    for x in xs:
        with x:
            pass
    while False:
        try:
            pass
        except ValueError:
            pass
        else:
            pass
    match xs:
        case []:
            return 0
        case (1 | _) as value:
            pass
    def nested():
        if True:
            return 1
    async def nested_async():
        if True:
            return 1
    class Nested:
        if True:
            value = 1
    return [x for x in xs if x if x > 0]
""")
    graph = build_codebase_graph(tmp_path)
    report = query_radar(graph, 1)
    assert report == query_radar(build_codebase_graph(tmp_path), 1)
    assert report["top_fan_out"][0]["module"] == "flagmega.query.branching"
    assert report["top_fan_in"][0]["module"] == "flagmega.ir"
    ruff = subprocess.run([
        "ruff", "check", "--no-cache", "--select", "C901", "--config", "lint.mccabe.max-complexity=1",
        "--output-format", "json", str(path),
    ], capture_output=True, text=True, check=False)
    score_line = report["top_complexity"][0]["line"]
    diagnostic, = (item for item in json.loads(ruff.stdout) if item["location"]["row"] == score_line)
    assert ruff.returncode == 1 and diagnostic["code"] == "C901"
    assert diagnostic["message"] == "`score` is too complex (12 > 1)"
    assert report["top_complexity"][0]["complexity"] == 12
    assert report["top_complexity"][0]["name"] == "score"
    assert [(item["path"], item["file_count"]) for item in report["near_flat_cap_dirs"]] == [
        ("src/flagmega/query", 14),
    ]
    assert report["cross_subdomain_hotspots"][0]["target_subsystem"] == "ir"


def test_complexity_counts_branches_inside_contexts_and_guarded_match_cases(tmp_path):
    _write(tmp_path, "query/branching.py", """\
async def score(value):
    async with value:
        with value:
            if value:
                pass
    match value:
        case 1:
            pass
        case _ if value and value:
            pass
""")
    graph = build_codebase_graph(tmp_path)
    assert graph.modules["flagmega.query.branching"].functions[0].complexity == 4
