# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production layer policy, including imports in lazy scopes."""

from pathlib import Path

from flagmega.lint import evaluate_lint_gate
from flagmega.lint.layers import LAYER_DAG, classify_module
from flagmega.lint.sources import PythonSource

REPO = Path(__file__).resolve().parents[2]
KNOWN_LEGACY_VIOLATIONS = frozenset()


def test_layer_dag_has_no_legacy_violations():
    assert KNOWN_LEGACY_VIOLATIONS == frozenset()
    assert classify_module("flagmega.lint") == ("L6", "lint")
    assert classify_module("flagmega.query.graph") == ("L6", "query")
    evidence = evaluate_lint_gate(REPO, rules=(LAYER_DAG,))
    assert evidence["ok"], evidence["findings"]


def test_import_scanner_includes_relative_lazy_and_type_checking_imports(tmp_path):
    source_root = tmp_path / "flagmega"
    source_root.mkdir()
    path = source_root / "sample.py"
    path.write_text("""
if TYPE_CHECKING:
    from flagmega import importer

def method():
    from . import rules
    import flagmega.passes.core.rewriter
""", encoding="utf-8")
    source = PythonSource.read(path, source_root)
    modules = {"flagmega.importer", "flagmega.rules"}
    assert {edge.resolve(modules) for edge in source.imports} == {
        "flagmega.importer", "flagmega.rules", "flagmega.passes.core.rewriter",
    }
