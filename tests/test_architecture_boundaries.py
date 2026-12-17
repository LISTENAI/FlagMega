# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import ast
import os
import re
import shutil
import subprocess
import sys
from importlib import import_module
from importlib.util import resolve_name
from inspect import signature
from pathlib import Path
from types import ModuleType

import pytest
from jinja2 import Environment, meta

from tests.artifacts.test_materialized_source_rdata import example as materialized_source_example


REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src" / "flagmega"
_PREEXISTING_IR_CALLABLE_EXPORTS = {
    "flagmega.ir.dim_expr",
    "flagmega.ir.execution_mesh",
    "flagmega.ir.fusion",
    "flagmega.ir.memory_effect",
    "flagmega.ir.types.data_type",
}

# Persist the contract from f530fa8a2dccc845a49f179b15b52d555e53ab10 so
# this checks compatibility even after the repository's HEAD changes.
_PRE_RELOCATION_NUMERICAL_CONTRACT = {
    "byteorder": "little",
    "files": {
        "evaluator/numpy_backend.py": "620d51bf3ed6767226f2559b6b94c13cde5ed27c04c971364d12f59b43a3e6ee",
        "evaluator/recipe_scope.py": "46facfa01d7caa2c3184cb1a3db0eeacd2f272dd7f381d96c109fd8f6a23e620",
        "evaluator/torch_backend.py": "3c0dc67523de42f306e48100989d20478be4c802eca15188b69e3e7a3753261c",
        "evaluator/context.py": "dc24a2bd41e7fe036bd6bcd3f9dc8eb8ca3886f4562021e7f9f25619d561e0f0",
        "ir/ops/core.py": "059b47052944ecbf3a0c417832eb9b4c7a66bcfe85af05c455e5ee780bcf9c79",
        "ir/distributed_inference.py": "88a4b58daba5eecf9003de30bc5df38f8d5bde8ae483abed6b37d6e3896e3720",
        "ir/distributed_type.py": "e54fa1fdabd391d7dfe54ffd1bccda83cf9a2361ea6f8dba62fe077b1d723d07",
        "ir/ops/builtin/weight.py": "e29c07ce7fdc51856495038b720411ce9f4a24bcd1c7fc10d24e810db303dd42",
        "ir/ops/builtin/splat_const.py": "0bc836126c7510bee9d772006ad9b9a7ecc945e2522063495360fc08734a3728",
        "ir/ops/distributed/sharded_view.py": "1181de15695904cd08874cce808e779d210e7ac38f9f36798eca25391b2a7c9d",
        "ir/ops/distributed/boxing.py": "eaeae95e9a9f4ab389b4fca8ba080a0502fec09e806a4a7c2c756a981576f054",
        "ir/ops/math/vectorized_binary.py": "5cd23bcd6529a4252eb87d7fb1e0bb364d05983dc8195249f68e50d3a46836ef",
        "ir/ops/tensors/bitcast.py": "aad67cf50d4e789dcbbb805ca80dc9220e0725373eec0595f0e1747ae29260b8",
        "ir/ops/tensors/pack.py": "070cf3ed4b6c8048449a695653cc7c9f5b4018eee104af6c391cf6d7f187fb6b",
    },
    "writer_functions": {
        "_write_chip_sharded_buffer": "40006ff1da51dd33b7749cf4a412acb6135042ae08ab18958428008ab84b6d13",
        "_extract_local_shard": "7e00eca10cdc6e25a44ae11be37ddf2fd652deb1224c56b6a680c1db9c6782d9",
        "_as_numpy_array": "cefe0707075875b4423be8aba3b44e5a59b51c5f799d25c6f88bb7045ea3765a",
        "_range_numpy_array": "023a9c410c0caa35454bb512a26fde05f4fa8b677dc6f50ed87cbe7ee60c6a28",
        "_write_rdata_entry": "de68ee499930b30a3987c6f3fd865b806de556adfc8e0fdf6fbe90af677597d0",
        "_write_rdata_range": "670b9beaae7fb808d98c4c96b8c8f390cd0de0d1b2f2a0cf7ec7fb46f9dfcd75",
        "_tensor_buffer": "ef4e0d3c153cc48e75822a200b48814e728ded07cb63c87e0f042e6db2157e18",
    },
}


def _imports(file, source=None):
    package = ".".join(("flagmega", *file.relative_to(SOURCE).parts[:-1]))
    if source is None:
        source = file.read_text()
    for node in ast.walk(ast.parse(source, filename=str(file))):
        if isinstance(node, ast.Import):
            yield node.lineno, None, tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                parent = resolve_name("." * node.level + parent, package)
            yield node.lineno, parent, tuple(f"{parent}.{alias.name}" for alias in node.names)


def test_reviewed_relocations_import_without_disk_shims():
    from flagmega._module_relocations import RELOCATED_MODULE_ALIASES

    assert len(RELOCATED_MODULE_ALIASES) == len(set(RELOCATED_MODULE_ALIASES.values()))
    assert sum(name.startswith("flagmega.ir.ops.nn.") for name in RELOCATED_MODULE_ALIASES) == 87
    for old, new in RELOCATED_MODULE_ALIASES.items():
        old_path = SOURCE.joinpath(*old.split(".")[1:])
        assert not old_path.with_suffix(".py").exists(), old
        if not new.startswith(old + "."):
            assert not (old_path / "__init__.py").exists(), old
        canonical = import_module(new)
        legacy = import_module(old)
        assert legacy is not canonical
        assert legacy.__name__ == legacy.__spec__.name == old
        assert canonical.__name__ == canonical.__spec__.name == new


def test_all_source_modules_are_reachable_through_package_attributes():
    modules = []
    for path in sorted(SOURCE.rglob("*.py")):
        name = ".".join(path.relative_to(SOURCE.parent).with_suffix("").parts).removesuffix(".__init__")
        __import__(name)
        modules.append(name)

    assert _PREEXISTING_IR_CALLABLE_EXPORTS <= set(modules)
    for name in modules:
        parts = name.split(".")
        module = sys.modules[parts[0]]
        for index, part in enumerate(parts[1:], start=2):
            parent = module
            module = vars(parent).get(part)
            prefix = ".".join(parts[:index])
            if prefix in _PREEXISTING_IR_CALLABLE_EXPORTS:
                assert callable(vars(parent)[part]) and isinstance(sys.modules[prefix], ModuleType), prefix
                module = sys.modules[prefix]
            else:
                assert isinstance(module, ModuleType) and module is sys.modules[prefix], (name, prefix, module)


@pytest.fixture
def _isolated_xdg_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


@pytest.mark.requires_reflink
def test_numerical_contract_matches_head_and_verifies_materialized_artifact(
    _isolated_xdg_cache, tmp_path, monkeypatch, materialized_source_example,
):
    import json

    from flagmega.artifacts import materialized_source, write_artifact

    checkpoint, old, current, _, lineage_pin, prior_manifest_pin = materialized_source_example
    artifact = tmp_path / "historical-contract"
    # Stamp the historical contract during fixture creation. The verifier runs in a fresh process.
    with monkeypatch.context() as historical_writer:
        historical_writer.setattr(
            materialized_source, "numerical_contract", lambda root=None: _PRE_RELOCATION_NUMERICAL_CONTRACT,
        )
        source = materialized_source.verify_materialized_source(
            old, checkpoint, lineage_pin=lineage_pin, prior_manifest_pin=prior_manifest_pin,
        )
        write_artifact(
            current, artifact, target="nvidia-sm120", checkpoint=checkpoint, readonly_source=source,
            rdata_cache_dir=tmp_path / "historical-cache",
        )

    index = json.loads((artifact / "assets" / "rdata.index.json").read_text())
    [table] = index["materialized_sources"]
    assert table["numerical_contract"] == _PRE_RELOCATION_NUMERICAL_CONTRACT
    result = subprocess.run([
        sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json",
    ], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert result.returncode == 0, result.stdout + result.stderr
    from copy import deepcopy

    current_contract = materialized_source.numerical_contract()
    assert materialized_source.compatible_numerical_contract(_PRE_RELOCATION_NUMERICAL_CONTRACT, current_contract)
    changed = deepcopy(_PRE_RELOCATION_NUMERICAL_CONTRACT)
    changed["writer_functions"]["_tensor_buffer"] = "0" * 64
    assert not materialized_source.compatible_numerical_contract(changed, current_contract)
    current = materialized_source.numerical_contract()
    changed = {**current, "writer_functions": {**current["writer_functions"], "_tensor_buffer": "0" * 64}}
    assert not materialized_source.compatible_numerical_contract(_PRE_RELOCATION_NUMERICAL_CONTRACT, changed)


def test_relocated_module_names_preserve_callable_package_exports():
    from flagmega._module_relocations import _SHADOWED_MODULE_RELOCATIONS

    for package, aliases in _SHADOWED_MODULE_RELOCATIONS.items():
        facade = import_module(f"flagmega.{package}")
        for name in aliases:
            legacy_module = import_module(f"{facade.__name__}.{name}")
            function = vars(facade)[name]
            assert callable(function) and function is getattr(legacy_module, name)


def test_relocated_package_loader_preserves_child_modules(monkeypatch):
    from flagmega._module_relocations import _RelocatedModuleLoader

    package = ModuleType("example")
    child = ModuleType("example.child")
    child.child = object()
    monkeypatch.setitem(sys.modules, child.__name__, child)

    class PackageLoader:
        def exec_module(self, module):
            module.child = child

    _RelocatedModuleLoader(child.__name__, PackageLoader()).exec_module(package)
    assert package.child is child


def test_legacy_split_renderer_exports():
    prefix = "flagmega.codegen.triton."
    iq4_q8 = import_module(prefix + "iq4_q8_renderer")
    dispatch = import_module(prefix + "renderers.quantized.iq4_q8_dispatch")
    for name in ("register", "q8_program_options", "_dispatch", "_dispatch_validate"):
        assert getattr(iq4_q8, name) is getattr(dispatch, name)

    streaming = import_module(prefix + "iq4_streaming_renderer")
    assert streaming.interleaved is import_module(
        prefix + "renderers.matmul.interleaved_projection_renderer",
    ).interleaved

    misc = import_module(prefix + "renderers.misc")
    common = import_module(prefix + "renderers.common")
    boxing = import_module(prefix + "renderers.distributed.boxing")
    assert misc._local_domain is common._local_domain
    assert misc._next_power_of_two is common._next_power_of_two
    assert misc._canonical_writer_active is boxing._canonical_writer_active
    assert misc._chip_local_owner_group is boxing._chip_local_owner_group
    assert misc._mesh_coordinate is boxing._mesh_coordinate


def test_legacy_iq4_streaming_register():
    from flagmega.codegen.triton import iq4_streaming_renderer as streaming
    from flagmega.codegen.triton.renderers.common import _FAMILY_ENCODERS, _LOCAL_FAMILY_ENCODERS

    assert str(signature(streaming.register)) == "()"
    encoders = _FAMILY_ENCODERS.copy()
    local_encoders = _LOCAL_FAMILY_ENCODERS.copy()
    try:
        streaming.register()
        for family, encoder in zip(streaming.FAMILIES, (streaming.projection, streaming.glu, streaming.interleaved)):
            assert family in _FAMILY_ENCODERS
            assert _LOCAL_FAMILY_ENCODERS[family] == (encoder, streaming.SCHEMA, streaming.validate_raw)
    finally:
        _FAMILY_ENCODERS.clear()
        _FAMILY_ENCODERS.update(encoders)
        _LOCAL_FAMILY_ENCODERS.clear()
        _LOCAL_FAMILY_ENCODERS.update(local_encoders)


def test_legacy_iq4_streaming_encode_default(monkeypatch):
    from flagmega.codegen.triton import iq4_streaming_renderer as streaming
    from flagmega.codegen.triton.renderers.matmul import interleaved_projection_renderer

    raw = {
        "family": "iq4_streaming_interleaved",
        "parameters": {"tile_n": 4, "num_warps": 4},
        "semantic_attrs": {"weight_encoding": "IQ4_XS"},
    }

    def encode_interleaved(value):
        assert value is raw
        return {"output_lanes": [[8], [8]]}

    monkeypatch.setattr(interleaved_projection_renderer, "interleaved_projection_call", encode_interleaved)
    assert str(signature(streaming.encode_default)) == "(raw)"
    assert streaming.encode_default(raw) == {
        "schema": "flagmega.iq4-streaming-native/v4", "output_lanes": [[8], [8]],
    }


def test_legacy_simple_candidates_star_import_keeps_its_exports():
    from flagmega.codegen.triton.abi import vectorization
    from flagmega.codegen.triton.candidates.simple import ELEMENTWISE_OP_NAMES

    assert ELEMENTWISE_OP_NAMES is vectorization.ELEMENTWISE_OP_NAMES
    legacy = import_module("flagmega.codegen.triton.candidates.simple")
    assert legacy.__all__ == [
        "BlockFp8CandidateProvider",
        "ElementwiseCandidateProvider",
        "EmbeddingCandidateProvider",
        "GdnCandidateProvider",
        "GreedySampleCandidateProvider",
        "MatmulGluCandidateProvider",
        "RmsNormCandidateProvider",
    ]
    for name in legacy.__all__:
        assert hasattr(legacy, name)


def test_legacy_sparse_experts_star_import_keeps_its_original_exports():
    namespace = {}
    exec("from flagmega.codegen.triton.renderers.sparse_experts import *", namespace)
    namespace.pop("__builtins__")
    moe = import_module("flagmega.codegen.triton.renderers.moe")
    assert namespace == {
        "routed_bank_down_call": moe.routed_bank_down_call,
        "routed_bank_gate_up_call": moe.routed_bank_gate_up_call,
        "routing_call": moe.routing_call,
        "sparse_experts_down_call": moe.sparse_experts_down_call,
        "sparse_experts_gate_up_call": moe.sparse_experts_gate_up_call,
        "sparse_experts_routes_call": moe.sparse_experts_routes_call,
    }
    assert set(moe.__all__) == {*namespace, "fp32_router_logits_call"}


def test_legacy_attention_star_import_uses_the_relocated_modules_exports():
    namespace = {}
    exec("from flagmega.codegen.triton.renderers.attention import *", namespace)
    namespace.pop("__builtins__")
    target = import_module("flagmega.codegen.triton.renderers.attention.attention")
    assert namespace == {name: value for name, value in vars(target).items() if not name.startswith("_")}
    assert import_module("flagmega.codegen.triton.renderers.attention").attention is target


@pytest.mark.parametrize(("legacy_name", "symbols"), [
    ("flagmega.codegen.triton.candidates.routing", ("KdaCandidateProvider", "MhcCandidateProvider")),
    ("flagmega.codegen.triton.candidates.shared_expert_and_inject", ("GatedResidualInjectCandidateProvider",)),
    ("flagmega.codegen.triton.iq4_q8_renderer", ("register", "q8_program_options")),
    ("flagmega.codegen.triton.iq4_streaming_renderer", ("interleaved", "register", "encode_default")),
    ("flagmega.targets.nvidia.shared_expert_and_inject", ("INJECT_IMPLEMENTATIONS",)),
    ("flagmega.codegen.triton.renderers.misc", ("Mapping",)),
])
def test_legacy_split_exports_are_available_through_star_import(legacy_name, symbols):
    namespace = {}
    exec(f"from {legacy_name} import *", namespace)
    legacy = import_module(legacy_name)
    for name in symbols:
        assert namespace[name] is getattr(legacy, name)
    assert all(not name.startswith("_") for name in namespace if name != "__builtins__")


def test_all_split_exports_resolve_to_the_destination_symbol():
    from flagmega._module_relocations import RELOCATED_MODULE_ALIASES, _SPLIT_EXPORTS

    assert _SPLIT_EXPORTS.keys() <= RELOCATED_MODULE_ALIASES.keys()
    for legacy_name, exports in _SPLIT_EXPORTS.items():
        legacy = import_module(legacy_name)
        for name, destination in exports.items():
            assert getattr(legacy, name) is getattr(import_module(destination), name), (legacy_name, name)


_TEMPLATE_IMPORT = re.compile(
    r"^[ \t]*((?:from[ \t]+[\w.]+[ \t]+import|import)[ \t]+(?:\([^)]*\)|(?:\\\n|[^\n;#])+))",
    re.MULTILINE,
)
_JINJA_TAG = re.compile(r"(?P<expression>\{\{.*?\}\})|\{%.*?%\}|\{#.*?#\}", re.DOTALL)


def test_compiler_and_templates_only_import_canonical_relocation_paths():
    from flagmega._module_relocations import RELOCATED_MODULE_ALIASES, _SHADOWED_MODULE_RELOCATIONS

    violations = []
    files = list(_live_files_under(SOURCE))
    canonical_modules = {
        ".".join(("flagmega", *file.relative_to(SOURCE).with_suffix("").parts)).removesuffix(".__init__")
        for file in files if file.suffix == ".py"
    }
    for file in files:
        if file.suffix == ".py":
            imports = _imports(file)
        elif file.suffix == ".jinja":
            source = _JINJA_TAG.sub(
                lambda tag: ("_template_expression" if tag["expression"] else "") + "\n" * tag[0].count("\n"),
                file.read_text(),
            )
            imports = (
                (source.count("\n", 0, match.start()) + lineno, parent, names)
                for match in _TEMPLATE_IMPORT.finditer(source)
                for lineno, parent, names in _imports(file, match[1].strip())
            )
        else:
            continue
        for lineno, parent, names in imports:
            for imported in names:
                if parent is not None and imported.rsplit(".", 1)[-1] in _SHADOWED_MODULE_RELOCATIONS.get(
                    parent.removeprefix("flagmega."), {},
                ):
                    # A from-import of a facade callable does not import the legacy module.
                    continue
                # A from-import can resolve to a canonical child of a legacy package.
                if imported in RELOCATED_MODULE_ALIASES:
                    name = imported
                elif parent in RELOCATED_MODULE_ALIASES and imported not in canonical_modules:
                    name = parent
                else:
                    continue
                violations.append((str(file.relative_to(SOURCE)), lineno, name))
    assert not violations


def test_relocation_loader_delegates_lazy_attributes_and_installs_once(monkeypatch):
    from flagmega._module_relocations import install_relocation_finder

    finders = sys.meta_path.copy()
    install_relocation_finder()
    install_relocation_finder()
    assert sys.meta_path == finders

    legacy = import_module("flagmega.ir.ops.nn.softmax")
    canonical = import_module("flagmega.ir.ops.nn.elementwise.softmax")
    symbol = object()
    def lazy_attribute(name):
        if name == "lazy":
            return symbol
        raise AttributeError(name)

    monkeypatch.setattr(canonical, "__getattr__", lazy_attribute, raising=False)
    assert legacy.lazy is canonical.lazy is symbol


def test_verify_checkpoint_with_legacy_softmax_import(tmp_path):
    from flagmega import IRBuilder, emit_module
    from flagmega.ir import tensor_type

    builder = IRBuilder(dialect="high_level", stage="imported")
    value_type = tensor_type("float32", [8])
    value = builder.var("value", value_type, id="value")
    result = builder.call("nn.softmax", [value], value_type, id="result", attrs={"axis": -1})
    builder.function("main", [value], [result])
    checkpoint = emit_module(builder.build(entry="main"), tmp_path / "softmax.py")
    with checkpoint.open("a", encoding="utf-8") as handle:
        handle.write("\nfrom flagmega.ir.ops.nn.softmax import Softmax\n")

    result = subprocess.run([
        sys.executable, "-m", "flagmega", "verify", str(checkpoint),
        "--expect-stage", "imported", "--expect-dialect", "high_level", "--json",
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    legacy = import_module("flagmega.ir.ops.nn.softmax")
    canonical = import_module("flagmega.ir.ops.nn.elementwise.softmax")
    assert legacy.Softmax is canonical.Softmax
    assert legacy.__name__ == legacy.__spec__.name == "flagmega.ir.ops.nn.softmax"
    assert canonical.__name__ == canonical.__spec__.name == "flagmega.ir.ops.nn.elementwise.softmax"


@pytest.mark.parametrize(("paths", "forbidden"), [
    (("targets",), "flagmega.importer"),
    (("runtime",), "flagmega.optimize"),
    (("passes/tir/bufferize",), "flagmega.ir.ops.nn"),
    ((
        "passes/g3_adapter_inventory.py",
        "passes/tir/fuse_packed_accumulator_cast.py",
        "passes/tir/plan_storage_alignments.py",
        "passes/auto_distributed/independent_task_domain.py",
    ), "flagmega.codegen"),
    (("passes/graph",), "flagmega.codegen"),
])
def test_layer_imports(paths, forbidden):
    violations = []
    for path in paths:
        entry = SOURCE / path
        files = sorted(entry.rglob("*.py")) if entry.is_dir() else [entry]
        assert files
        for file in files:
            for lineno, parent, names in _imports(file):
                for name in (parent, *names):
                    if name and (name == forbidden or name.startswith(forbidden + ".")):
                        violations.append((str(file.relative_to(SOURCE)), lineno, name))
    assert not violations


def test_cli_is_model_independent():
    source = (SOURCE / "cli.py").read_text().lower()
    forbidden = (
        "qwen4", "qwen3", "llama", "glm5", "result_kind",
        "host_staged_logits_token_state", "composite_logits_token_state",
        "convolution_state", "recurrent_state", "ple_history", "kv_caches",
    )
    assert not [name for name in forbidden if name in source]


class ModuleScopeEnvironmentReads(ast.NodeVisitor):
    def __init__(self):
        self.lines = []

    def visit_FunctionDef(self, node):
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr == "environ":
            self.lines.append(node.lineno)
        self.generic_visit(node)


def test_module_scope_does_not_read_the_environment():
    violations = []
    for root in ("codegen", "targets"):
        for file in sorted((SOURCE / root).rglob("*.py")):
            visitor = ModuleScopeEnvironmentReads()
            visitor.visit(ast.parse(file.read_text(), filename=str(file)))
            violations.extend((file.relative_to(SOURCE), line) for line in visitor.lines)
    assert not violations


_FORBIDDEN_NTT_TOKEN = re.compile(
    r"(?<![A-Za-z])(?:py)?ntt(?![a-z])"
    r"|(?<![A-Za-z])(?:Py)?Ntt(?=[A-Z0-9_\W]|$)"
    r"|(?<![A-Za-z])(?:PY)?NTT(?![A-Z])"
    r"|(?<=[a-z0-9])(?:Py)?Ntt(?=[A-Z0-9_\W]|$)"
)
_SCAN_ROOTS = ("src", "tests", "docs", "examples", "skills")
_SCAN_FILES = ("README.md", "llms.txt")
_TEXT_SUFFIXES = frozenset({
    ".py", ".pyi", ".jinja", ".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh",
    ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".il", ".script",
})
_IGNORED_PARTS = frozenset({".git", ".local", "__pycache__", ".pytest_cache", ".mypy_cache", "build"})


def _live_files_under(path: Path):
    for directory, dirs, files in os.walk(path):
        dirs[:] = sorted(set(dirs) - _IGNORED_PARTS)
        for name in sorted(files):
            file = Path(directory) / name
            if _has_live_files(file):
                yield file


def _has_live_files(path: Path) -> bool:
    if _IGNORED_PARTS.intersection(path.parts):
        return False
    if path.is_file():
        return path.suffix.lower() not in {".pyc", ".pyo"}
    return path.is_dir() and next(_live_files_under(path), None) is not None


def _repository_paths():
    for root_name in _SCAN_ROOTS:
        yield from _live_files_under(REPO / root_name)


def test_no_ntt_paths_exist():
    forbidden_paths = [
        SOURCE / "ir" / "ops" / "ntt",
        SOURCE / "rules" / "ntt",
        SOURCE / "ir" / "backend.py",
        SOURCE / "targets" / "ntt.py",
        SOURCE / "targets" / "ntt_options.py",
        SOURCE / "targets" / "pyntt.py",
        SOURCE / "targets" / "pyntt_split.py",
        SOURCE / "codegen" / "cpp" / "ftt" / "NTT-LICENSE",
    ]
    assert not [str(path.relative_to(REPO)) for path in forbidden_paths if _has_live_files(path)]
    assert (SOURCE / "codegen" / "cpp" / "ftt" / "THIRD-PARTY-LICENSE").is_file()
    relative_paths = (path.relative_to(REPO) for path in _repository_paths())
    assert not [
        str(path) for path in relative_paths
        if any(_FORBIDDEN_NTT_TOKEN.search(part) for part in path.parts)
    ]


def test_no_ntt_traces_in_repository():
    self_path = Path(__file__).resolve()
    violations = []

    def scan_file(path):
        if path.resolve() == self_path:
            return
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "ntt" not in text.lower():
            return
        for lineno, line in enumerate(text.splitlines(), 1):
            if "ntt" not in line.lower():
                continue
            match = _FORBIDDEN_NTT_TOKEN.search(line)
            if match:
                violations.append((str(path.relative_to(REPO)), lineno, match.group()))

    for name in _SCAN_FILES:
        path = REPO / name
        if path.is_file():
            scan_file(path)
    for path in _repository_paths():
        if path.suffix in _TEXT_SUFFIXES or path.name == "THIRD-PARTY-LICENSE":
            scan_file(path)
    assert not violations, f"Forbidden ntt traces found: {violations[:20]}"


@pytest.mark.parametrize("live_name", ["kernel.py", "notes.txt"])
def test_repository_paths_ignore_bytecode_only_directories(tmp_path, monkeypatch, live_name):
    monkeypatch.setitem(globals(), "REPO", tmp_path)
    removed = tmp_path / "src" / "removed"
    cache = removed / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "foo.cpython-310.pyc").touch()
    (removed / "legacy.pyo").touch()
    assert not list(_repository_paths())
    assert not _has_live_files(removed)

    live = removed / live_name
    live.touch()
    assert list(_repository_paths()) == [live]
    assert _has_live_files(removed)
    assert _has_live_files(live)


def test_no_eval_or_exec_in_codegen():
    violations = []
    for path in sorted((SOURCE / "codegen").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        modules = {"builtins"}
        operators = {"eval", "exec"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.asname or alias.name for alias in node.names if alias.name == "builtins")
            if isinstance(node, ast.ImportFrom) and node.module == "builtins":
                operators.update(alias.asname or alias.name for alias in node.names if alias.name in {"eval", "exec"})
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if (isinstance(target, ast.Name) and target.id in operators
                    or isinstance(target, ast.Attribute) and target.attr in {"eval", "exec"}
                    and isinstance(target.value, ast.Name) and target.value.id in modules):
                violations.append((path.relative_to(SOURCE), node.lineno))
    assert not violations


def test_op_categorized_directory_taxonomy():
    from flagmega.codegen.categories import KERNEL_FAMILY_CATEGORIES, OP_CATEGORY_SET

    def contents(path):
        entries = [entry for entry in (SOURCE / path).iterdir() if _has_live_files(entry)]
        return (
            {entry.name for entry in entries if entry.is_dir()},
            {entry.name for entry in entries if entry.is_file()},
        )

    def categorized(path, allowed_files, *, allowed_dirs=OP_CATEGORY_SET):
        dirs, files = contents(path)
        assert dirs <= allowed_dirs, (path, dirs - allowed_dirs)
        assert files == allowed_files, (path, files ^ allowed_files)
        return dirs

    triton = "codegen/triton"
    dirs = categorized(
        triton,
        set("""__init__.py cost_model.py implementation.py kernel_call_renderers.py lowering.py
        module.py.jinja package_plan.py portable_implementations.py programs.py.jinja
        registry.py renderer.py selection.py templates.py tir_package.py""".split()),
        allowed_dirs=set("abi candidates descriptors entrypoints families formats kernels layout microkernels programs renderers".split()),
    )
    assert len(dirs) == 11

    triton_kernels = f"{triton}/kernels"
    cpp_kernels = "codegen/cpp/templates/kernels"
    assert not _has_live_files(SOURCE / "codegen/cpp/kernels")
    families = {}
    for root, root_files in ((triton_kernels, {"__init__.py"}), (cpp_kernels, set())):
        categories = categorized(root, root_files, allowed_dirs=OP_CATEGORY_SET | {"_shared"})
        for category in categories - {"_shared"}:
            family_dirs, files = contents(f"{root}/{category}")
            assert files <= {"__init__.py"}, (root, category, files)
            for family in family_dirs:
                assert KERNEL_FAMILY_CATEGORIES.get(family) == category, (root, category, family)
                if root == triton_kernels:
                    families[family] = category
    assert families == KERNEL_FAMILY_CATEGORIES

    categorized(f"{triton}/renderers", {"__init__.py", "common.py"})
    categorized(f"{triton}/candidates", {"__init__.py", "core.py"})
    categorized(f"{triton}/microkernels", {"__init__.py", "core.py", "materialization.py", "selection.py"})
    categorized("ir/ops/nn", {"__init__.py"})
    dirs, files = contents("targets/nvidia")
    assert dirs == {"ops"}
    assert files == {
        "__init__.py", "capability.py", "launch.py", "machine.py", "memory.py",
        "package.py", "shared_layout.py", "verifier.py", "workspaces.py",
    }
    categorized("targets/nvidia/ops", {"__init__.py"})
    categorized("passes/graph", {"__init__.py"})
    _, files = contents("passes")
    assert not {name for name in files if name.startswith(("form_", "fuse_", "routed_bank_"))}
    assert files.isdisjoint({
        "gated_delta_net.py", "insert_iq4_q8_preparation.py", "interleaved_projection.py",
        "norm_stats.py", "packed_qkv_combine.py",
    })


def test_op_categorized_directory_taxonomy_ignores_bytecode_only_directory(tmp_path, monkeypatch):
    source = tmp_path / "flagmega"
    shutil.copytree(SOURCE, source, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(sys.modules[__name__], "SOURCE", source)
    removed = source / "codegen/triton/sparse_experts"
    cache = removed / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "foo.cpython-310.pyc").touch()
    test_op_categorized_directory_taxonomy()

    (removed / "foo.py").touch()
    with pytest.raises(AssertionError, match="sparse_experts"):
        test_op_categorized_directory_taxonomy()


def test_all_jinja_template_includes_resolve():
    environment = Environment(extensions=("jinja2.ext.do",))
    missing = []
    for root in (SOURCE / "codegen/triton", SOURCE / "codegen/cpp/templates"):
        for file in sorted(root.rglob("*.jinja")):
            tree = environment.parse(file.read_text(), filename=str(file))
            for reference in meta.find_referenced_templates(tree):
                if reference is not None and not (root / reference).is_file():
                    missing.append((file.relative_to(root), reference))
    assert not missing


def test_kernel_call_renderers_is_a_thin_facade():
    from flagmega.codegen.triton import kernel_call_renderers as facade

    root = SOURCE / "codegen/triton"
    assert len((root / "kernel_call_renderers.py").read_text().splitlines()) < 250
    levels = {
        category: level
        for level, categories in enumerate((
            ("common",),
            ("distributed",),
            ("tensor", "elementwise"),
            ("quantized", "norm"),
            ("matmul", "attention", "recurrent", "moe", "residual", "embedding", "sampling"),
        ))
        for category in categories
    }
    prefix = "flagmega.codegen.triton.renderers"
    files = {}
    for file in sorted((root / "renderers").rglob("*.py")):
        parts = file.relative_to(root / "renderers").with_suffix("").parts
        module_parts = parts[:-1] if file.name == "__init__.py" else parts
        files[".".join((prefix, *module_parts))] = file

    def category(name):
        return name.removeprefix(prefix + ".").split(".", 1)[0]

    dependencies = {module: set() for module in files}
    for module, file in files.items():
        for lineno, parent, names in _imports(file):
            for name in (parent, *names):
                assert name != "flagmega.codegen.triton.kernel_call_renderers", (file, lineno)
            for name in names:
                # Resolve imported submodules first, then symbol imports from a module.
                target = name if name in files or parent is None else parent
                if target == prefix:
                    continue
                if target.startswith(prefix + "."):
                    assert target in files, (file, lineno, target)
                    assert module != prefix, (file, lineno, target)
                    caller, callee = category(module), category(target)
                    assert (caller == callee and caller != "common"
                            or levels[callee] < levels[caller]), (file, lineno, target)
                    dependencies[module].add(target)

    checked = set()

    def visit(module, path):
        assert module not in path, (*path, module)
        if module not in checked:
            for target in dependencies[module]:
                visit(target, (*path, module))
            checked.add(module)

    for module in dependencies:
        visit(module, ())
    required = """
        prepare_kernel_calls register_family_encoder supports_vectorized_q8
        _FAMILY_ENCODERS _MAX_OWNER_LOCAL_ROWS _access_in_result_domain
        _bind_transfer_pipeline_parameters _buffer _buffers _call_runtime_arguments
        _next_power_of_two _parameter _pointer _same_suffix_local_mapping
        _scalar_expression _scalar_last_axis_domain _scalar_local_domain _static_shape
        _triton_dtype _unflattened_coordinates _canonical_writer_active
        _compact_source_coordinates _cross_chip_partial_source _distributed_unique_writer_active
        _exclusive_participation_active _linear_owner_expression _mesh_coordinate
        _partial_group_owner_expression _partial_group_owner_expression_for_axes
        _physical_component_owner _block_fp8_call _dense_matmul_call _dense_matmul_glu_call
        _dense_matmul_norm_stats_call _iq4_projection_alignment _iq4_schedule_context
        _k_major_n8_k16_k_contiguity _matmul_glu_call _qkv_parallel_linear_call
        _scaled_accumulation_mode _add_norm_stats_call _elementwise_call _encode_qkv_rope_with_cache
        _gather_reduce_add_norm_apply_call _gather_reduce_add_norm_stats_call _norm_stats_call
        _paged_attention_combine_call _paged_attention_gated_combine_call
        _paged_attention_partial_call _repack_vector_coordinates
    """.split()
    assert not [name for name in required if not hasattr(facade, name)]


def test_functional_and_pattern_match_match_op_definitions():
    from flagmega.ir.functional import F as constructors
    from flagmega.ir.ops.core import definitions
    from flagmega.pattern_match.functional import F as patterns

    functional = {(d.namespace, d.functional_name): d for d in definitions()
                  if d.namespace is not None and d.functional_name is not None}
    assert len(functional) >= 165
    for facade, prefix, composites in (
        (constructors, "", {("math", "silu_mul"), ("tensors", "get_items")}),
        (patterns, "is_", {("math", "is_add_commutative"), ("math", "is_mul_commutative"),
                            ("math", "is_silu_mul"), ("tensors", "is_get_item_at")}),
    ):
        for (namespace, name), definition in functional.items():
            assert not _FORBIDDEN_NTT_TOKEN.search(f"{namespace}.{name}")
            entry = getattr(getattr(facade, namespace), prefix + name)
            assert getattr(entry, "__flagmega_op_definition__", None) is definition
        for namespace in {namespace for namespace, _ in functional}:
            owner = getattr(facade, namespace)
            for name in vars(owner):
                entry = getattr(owner, name)
                if name.startswith("_") or not callable(entry):
                    continue
                definition = getattr(entry, "__flagmega_op_definition__", None)
                if (namespace, name) in composites:
                    assert definition is None
                else:
                    assert definition is functional[(namespace, name.removeprefix(prefix))]


def test_no_nvidia_ptx_in_portable_triton_amd_renders():
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    from flagmega.targets import get_target
    from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model
    from tests.targets.test_amd_gguf_compilation import assert_rdna_source

    target = get_target("amd-gfx1100")
    registry = TritonTemplateRegistry()
    seen = set()
    context = dict(platform="amd", target_architecture="gfx1100", render_calls=(), use_tle=False, tn=16, mesh_size=1)
    for implementation in portable_triton_implementation_model().implementations:
        if not (implementation.facts.get("portable_triton") and set(implementation.requires) <= target.capability.features):
            continue
        spec = KernelTemplateSpec(implementation.family, implementation.variant, "amd", "gfx1100")
        template = registry.resolve(spec)
        if template in seen:
            continue
        seen.add(template)
        source = registry.render(template, {**context, **implementation.parameters})
        assert_rdna_source(source)
    key_families = {
        "quantized/block_fp8/simt", "quantized/matmul_glu/simt", "quantized/gated_block_fp8/simt",
        "recurrent/kda_gated_recurrent_core/local", "moe/staged_routing/local", "residual/hyper_inject/local",
        "attention/rotary_embedding/decode", "attention/qsa_indexer/decode", "embedding/embedding/decode",
    }
    assert {
        registry.resolve(KernelTemplateSpec(*family.split("/")[-2:], "amd", "gfx1100"))
        for family in key_families
    } <= seen
