# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from flagmega.cli import main
from flagmega.lint import evaluate_lint_gate

REPO = Path(__file__).resolve().parents[2]


def test_cli_clean(monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    assert main(["lint", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "flagmega.cli/v1"
    assert report["command"] == "lint"
    assert report["ok"] is True
    assert report["findings"] == []
    assert len(report["rules"]) == 16

    assert main(["lint", "--pack", "taxonomy", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["findings"] == []
    assert len(report["rules"]) == 7


@pytest.mark.parametrize(
    ("path", "source", "rule", "message"),
    [
        ("ir/probe.py", "from flagmega.stages import stage_names\n", "arch/layer-dag", "upward-layer"),
        ("stages.py", 'if target == "sm90":\n    pass\n', "arch/core-purity", "sm90"),
        ("io/probe.py", "x = 1; y = 2\n", "style/ruff", "E702"),
        ("contracts/probe.py", "from typing import Protocol\nclass P(Protocol):\n    def work(self, x): ...\n",
         "static/stubs-and-types", "work"),
        ("codegen/triton/probe.jinja", '{% include "missing.jinja" %}', "static/jinja-ast", "missing.jinja"),
    ],
)
def test_lint_failure(tmp_path, monkeypatch, capsys, path, source, rule, message):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text("# SPDX-License-Identifier: Apache-2.0\n" + source if file.suffix == ".py" else source)
    (tmp_path / "pyproject.toml").write_bytes((REPO / "pyproject.toml").read_bytes())
    monkeypatch.chdir(tmp_path)

    assert main(["lint", "--rule", rule, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["error"]["code"] == "lint_error"
    matches = [item for item in report["findings"] if message in item["message"]]
    assert matches
    assert all(item["rule"] == rule and item["path"] == f"src/flagmega/{path}" and item["line"] > 0
               for item in matches)


def test_jinja_accepts_a_symlinked_source_root(tmp_path):
    checkout = tmp_path / "checkout"
    source = tmp_path / "source"
    templates = source / "flagmega/codegen/triton"
    templates.mkdir(parents=True)
    checkout.mkdir()
    (checkout / "src").symlink_to(source, target_is_directory=True)
    (templates / "entry.jinja").write_text('{% include "fragment.jinja" %}')
    (templates / "fragment.jinja").write_text("body")

    result = evaluate_lint_gate(checkout, rules=("static/jinja-ast",))
    assert result["ok"], result["findings"]


@pytest.mark.parametrize(
    ("path", "source", "rule", "message"),
    [
        ("codegen/probe.py", '__import__("flagmega.codegen.triton.renderer")',
         "arch/layer-dag", "plugin-isolation"),
        ("codegen/probe.py", 'import importlib as il\nil.import_module("flagmega.codegen.triton.renderer")',
         "arch/layer-dag", "plugin-isolation"),
        ("codegen/probe.py", 'from importlib import import_module as load\nload(".triton.renderer", __package__)',
         "arch/plugin-isolation", "flagmega.codegen.triton.renderer"),
        ("runtime/probe.py", 'from importlib import import_module\nimport_module("flagmega.targets.ftt.ftt")',
         "arch/runtime-isolation", "flagmega.targets.ftt.ftt"),
        ("runtime/probe.py", "from flagmega.abi.platforms.listenai import typed_pool_views\n",
         "arch/runtime-isolation", "another vendor's ABI platform package"),
        ("runtime/probe.py",
         "def load():\n    from flagmega.abi.platforms.ascend.geometry import ascend_npu_options\n    return None\n",
         "arch/runtime-isolation", "another vendor's ABI platform package"),
        ("ir/probe.py", 'from importlib import import_module\nimport_module(f"flagmega.{name}")',
         "arch/layer-dag", "Dynamic import"),
        ("targets/probe.py", "target.for_module(module)", "arch/plugin-isolation", "target build context"),
        ("runtime/probe.py", "import sys as system\nsystem.meta_path.insert(0, finder)",
         "arch/module-hygiene", "Do not mutate sys.meta_path"),
        ("probe.py", "import sys\nsys.meta_path[:] = []", "arch/module-hygiene", "Do not mutate sys.meta_path"),
        ("_module_relocations.py", "", "arch/module-hygiene", "Module relocation hooks are forbidden"),
        ("abi/probe.py", "import triton.language", "arch/layer-dag", "abi-triton-dependency"),
        ("ir/probe.py", 'VARIANTS = {"initial": ("sm90",)}', "arch/core-purity", "sm90"),
        ("contracts/probe.py", "class Example:\n    sm90_catalog: str",
         "arch/core-purity", "sm90_catalog"),
    ],
)
def test_architecture_imports_and_declarations(tmp_path, path, source, rule, message):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(source + "\n")
    result = evaluate_lint_gate(tmp_path, rules=(rule,))
    assert any(message in finding["message"] for finding in result["findings"])


@pytest.mark.parametrize(
    "path",
    [
        "runtime/hal/listenai/probe.py",
        "runtime/hal/ascend/probe.py",
        "runtime/backends/triton/kernels/nvidia/sm120/probe.py",
    ],
)
def test_vendor_runtime_reads_its_own_abi_platform_facts(tmp_path, path):
    """Vendor-owned runtime code may import its own platform ABI package."""
    vendor = next(part for part in Path(path).parts if part in {"listenai", "ascend", "nvidia"})
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(f"from flagmega.abi.platforms.{vendor}.geometry import rules\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    assert result["ok"], result["findings"]


@pytest.mark.parametrize(
    ("path", "imported_vendor", "should_report"),
    [
        ("runtime/hal/listenai/ascend/x.py", "ascend", True),
        ("runtime/hal/listenai/ascend/x.py", "listenai", False),
        ("runtime/backends/triton/kernels/nvidia/sm120/x.py", "nvidia", False),
        ("runtime/backends/triton/kernels/nvidia/sm120/x.py", "ascend", True),
        ("runtime/programs/nvidia_helper.py", "nvidia", True),
    ],
)
def test_runtime_abi_ownership_uses_the_vendor_ownership_prefix(
    tmp_path, path, imported_vendor, should_report,
):
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(f"from flagmega.abi.platforms.{imported_vendor}.geometry import rules\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    reported = any("another vendor's ABI platform package" in message for message in messages)
    assert reported is should_report, messages


@pytest.mark.parametrize(
    "path",
    [
        "runtime/nvidia/shared_helper.py",
        "runtime/programs/listenai/__init__.py",
    ],
)
def test_a_directory_named_after_a_vendor_is_not_ownership(tmp_path, path):
    """Ownership comes from an ownership root, not from any path segment.

    A shared runtime module that merely happens to sit in a directory called
    ``nvidia`` must not be allowed to import NVIDIA's ABI package.
    """
    vendor = "nvidia" if "nvidia" in path else "listenai"
    file = tmp_path / "src" / "flagmega" / path
    file.parent.mkdir(parents=True)
    file.write_text(f"from flagmega.abi.platforms.{vendor}.geometry import rules\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("another vendor's ABI platform package" in message for message in messages), messages


def test_abi_platform_dispatcher_is_not_itself_a_vendor_import(tmp_path):
    """Importing the dispatcher package names no vendor, so the rule stays silent."""
    file = tmp_path / "src" / "flagmega/runtime/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.abi.platforms import pool_function_arguments_for_platform\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    assert result["ok"], result["findings"]


def test_missing_platform_submodule_import_from_dispatcher_is_reported(tmp_path):
    dispatcher = tmp_path / "src" / "flagmega/abi/platforms/__init__.py"
    dispatcher.parent.mkdir(parents=True)
    dispatcher.write_text('__all__ = ["pool_function_arguments_for_platform"]\n')
    file = tmp_path / "src" / "flagmega/runtime/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.abi.platforms import future_vendor\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("future_vendor" in message for message in messages), messages


def test_foreign_vendor_abi_import_is_reported_exactly_once(tmp_path):
    """A vendor HAL importing another vendor's ABI facts is one finding, not two.

    The generic vendor check and the NVIDIA-HAL _OTHER_HAL probe both match this
    line; reporting it twice would double-count a single defect.
    """
    file = tmp_path / "src" / "flagmega/runtime/hal/nvidia/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.abi.platforms.ascend.geometry import ascend_npu_options\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    assert len(result["findings"]) == 1, result["findings"]


def test_non_platform_foreign_hal_import_still_reports(tmp_path):
    """Suppressing the duplicate must not hide the HAL-specific check."""
    file = tmp_path / "src" / "flagmega/runtime/hal/nvidia/probe.py"
    file.parent.mkdir(parents=True)
    file.write_text("from flagmega.runtime.hal.ascend.hal import hal\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/runtime-isolation",))
    messages = [finding["message"] for finding in result["findings"]]
    assert any("Non-NVIDIA import in NVIDIA HAL" in message for message in messages), messages


def test_style_checks_unchanged_files_outside_former_strict_directories(tmp_path):
    from flagmega.lint import style

    path = Path("src/flagmega/runtime/probe.py")
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text("message = " + repr("too long " * 15) + "\n")
    (tmp_path / "pyproject.toml").write_bytes((REPO / "pyproject.toml").read_bytes())

    findings = list(style.check_style(tmp_path, changed=set()))
    assert len(findings) == 1
    assert findings[0].path == path.as_posix()
    assert findings[0].line == 1
    assert findings[0].message.startswith("E501 ")


def test_style_has_no_legacy_baseline():
    assert not (REPO / "src/flagmega/lint/legacy_style.json").exists()


def test_layer_dag_reports_core_subpackage_cycle(tmp_path):
    root = tmp_path / "src" / "flagmega"
    for package, target in (("ir", "contracts"), ("contracts", "ir")):
        file = root / package / "probe.py"
        file.parent.mkdir(parents=True)
        file.write_text(f"import flagmega.{target}.probe\n")
    result = evaluate_lint_gate(tmp_path, rules=("arch/layer-dag",))
    assert any("Layer import cycle" in finding["message"] and "L1.ir" in finding["message"]
               and "L1.contracts" in finding["message"] for finding in result["findings"])


@pytest.mark.parametrize(
    ("rel_path", "content", "rule", "expected_fragment"),
    [
        ("codegen/triton/kernels/matmul/dense_matmul/platforms/corex/bi_v150/probe.py.jinja",
         "", "platform-vocab", "corex"),
        ("targets/unknown_vendor/x1/target.py", "", "platform-vocab", "unknown_vendor"),
        ("codegen/triton/renderers/norm/norm_sm120.py", "", "platform-placement", "sm120"),
        ("runtime/core/nvidia_helper.py", "", "platform-placement", "nvidia"),
        ("codegen/triton/renderers/norm/probe_renderer.py", "", "no-redundant-affix", "redundant"),
        ("evaluator/providers/nn/probe_providers.py", "", "no-redundant-affix", "redundant"),
        ("codegen/triton/catalogs/norm/probe_implementations.py", "", "no-redundant-affix", "redundant"),
        ("targets/nvidia/sm120/sm120_policy.py", "", "no-redundant-affix", "redundant"),
        ("abi/formats/iq4_q8_extra.py", "", "dtype-vocab", "iq4_q8"),
        ("codegen/triton/kernels/quantized/block_fp8/_iq4_xs_probe.py.jinja", "", "dtype-vocab", "block_fp8"),
        ("abi/package", None, "max-flat-files", "21"),
        ("abi/package", None, "max-flat-files", "20"),
        ("codegen/triton/renderers/quantized/bad.cu", "", "file-extension-and-partials", ".cu"),
        ("ir/core/_private_helper.py", "", "file-extension-and-partials", "leading underscore"),
        ("codegen/triton/kernels/matmul/dense_matmul/README-extra.md", "", "file-extension-and-partials", "README.md"),
        ("codegen/triton/kernels/norm/norm_apply/_orphan_partial.py.jinja", "", "file-extension-and-partials",
         "unreferenced"),
        ("passes/graph/matmul/routed_widget.py", "", "transform-verb-prefix", "verb"),
        ("rules/neutral/algebraic/widget_rule.py", "", "transform-verb-prefix", "verb"),
    ],
)
def test_taxonomy_rules_reject_violations(tmp_path, rel_path, content, rule, expected_fragment):
    rule = f"taxonomy/{rule}"
    path = tmp_path / "src" / "flagmega" / rel_path
    if content is None:
        path.mkdir(parents=True)
        for index in range(21):
            (path / f"m{index:02}.py").write_text("")
    else:
        path.parent.mkdir(parents=True)
        path.write_text(content)

    report = evaluate_lint_gate(tmp_path, rules=(rule,))
    assert report["rules"] == [rule]
    assert report["ok"] is False
    finding_path = "targets/unknown_vendor" if rel_path.startswith("targets/unknown_vendor/") else rel_path
    assert any(
        item["rule"] == rule
        and item["path"] == f"src/flagmega/{finding_path}"
        and item["line"] == 1
        and expected_fragment in item["message"]
        for item in report["findings"]
    )


def test_taxonomy_partial_references_are_scoped_to_the_template_root(tmp_path):
    root = tmp_path / "src/flagmega/codegen"
    triton = root / "triton"
    cpp = root / "cpp/templates"
    triton.mkdir(parents=True)
    cpp.mkdir(parents=True)
    (triton / "_fragment.py.jinja").write_text("body")
    (triton / "wrapper.py.jinja").write_text(
        '{% set fragment = "_fragment.py.jinja" %}{%- include fragment %}'
    )
    (cpp / "_fragment.cpp.jinja").write_text(
        '{% include "_fragment.cpp.jinja" %}'
    )
    (triton / "cross_root.py.jinja").write_text(
        '{% include "../cpp/templates/_fragment.cpp.jinja" %}'
    )
    rule = "taxonomy/file-extension-and-partials"
    report = evaluate_lint_gate(tmp_path, rules=(rule,))
    assert [(item["path"], item["message"]) for item in report["findings"]] == [
        ("src/flagmega/codegen/cpp/templates/_fragment.cpp.jinja", "Template partial is unreferenced"),
    ]
