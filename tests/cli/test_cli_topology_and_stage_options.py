# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from flagmega.cli import _options, _parser
from flagmega.codegen.triton.candidates import default_triton_candidate_registry
from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.compiler import Compiler
from flagmega.errors import StageError
from flagmega.ir import Placement
from flagmega.options import CompileOptions
from flagmega.targets.nvidia.sm89.target import NvidiaSm89Target
from flagmega.targets.nvidia.sm90.target import NvidiaSm90Target
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Target
from flagmega.targets.core.topology import (
    H20_SXM_78SM, H800_SXM_132SM, RTX_4090_128SM, RTX_5060TI_36SM, RTX_5090_170SM,
)
from tests.passes.test_form_dsa_attention import attention_graph


def _parse(command, *flags):
    return _parser().parse_args([*command.split(), "--input", "in.py", "--output", "out", *flags])


@pytest.mark.parametrize("command", ["compile", "resume", "replay", "stage propose-tir"])
@pytest.mark.parametrize("topology", ["auto", "nvidia-h20-sxm"])
def test_cli_topology_option(command, topology):
    options = _options(_parse(command, "--topology", topology))
    assert options.topology == topology
    assert options.codegen_backend == (None if command.startswith("stage ") else "triton")


@pytest.mark.parametrize("placement", [None, Placement((2, 4), "yx", "bb")])
def test_compiler_topology_and_placement(placement):
    target = Compiler(CompileOptions(topology="nvidia-h20-sxm", placement=placement)).target
    assert target.machine.topology is H20_SXM_78SM
    assert target.options.placements == (placement or Placement((4, 16), "yx", "bb"),)


def test_cli_h20_topology_sizes_gqa_split_kv_workspaces():
    options = _options(_parse("compile", "--target", "nvidia-sm90", "--topology", "nvidia-h20-sxm"))
    graph, _ = attention_graph(width=4096)
    module = Compiler(options).compile(graph).module
    attention = next(item.dispatch for item in module.kernel_definitions
                     if item.dispatch.semantic_op == "nn.dsa_paged_attention_gated")
    workspace = next(item for item in attention.workspaces if item.name == "partial_max")
    assert workspace.type.shape[1].fixed_value == 39


@pytest.mark.parametrize("target_cls", [
    NvidiaSm90Target, NvidiaSm120Target, NvidiaSm89Target,
])
def test_topology_and_placement_commute(target_cls):
    target = target_cls()
    configured = target.with_topology("nvidia-h20-sxm")
    assert configured.bufferization_policy is target.bufferization_policy
    p = Placement((2, 4), "yx", "bb")
    for changed, placement in (
        (configured, Placement((4, 16), "yx", "bb")),
        (target.with_placement(p).with_topology("nvidia-h20-sxm"), p),
        (configured.with_placement(p), p),
    ):
        assert changed.machine.topology is H20_SXM_78SM
        assert changed.options.placements == (placement,)
        assert changed.operation_cost_model.physical_sm_count == H20_SXM_78SM.sm_count
        assert changed.tir_selection_policy.workspace_annotator == changed.machine.annotate_workspaces
        assert changed.tir_selection_policy.registry is target.tir_selection_policy.registry


def test_reconfiguration_preserves_custom_workspace_policy_and_registry():
    placement = Placement((2, 4), "yx", "bb")
    target = NvidiaSm90Target()
    registry = default_triton_candidate_registry()
    target.tir_selection_policy = TritonTirSelectionPolicy(target.machine.annotate_workspaces, registry)
    configured = target.with_topology("nvidia-h20-sxm").with_placement(placement)
    assert configured.tir_selection_policy.workspace_annotator == configured.machine.annotate_workspaces
    assert configured.tir_selection_policy.registry is registry

    def custom_annotator(node, candidates, module, *, mesh_hierarchy):
        return candidates

    custom = TritonTirSelectionPolicy(custom_annotator)
    target = NvidiaSm90Target(tir_selection_policy=custom)
    assert target.with_placement(placement).with_topology("nvidia-h20-sxm").tir_selection_policy is custom


def _mock_device(monkeypatch, major, minor, sm_count, name="Unknown GPU"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)

    def properties(device):
        assert device == 0
        return SimpleNamespace(name=name, major=major, minor=minor, multi_processor_count=sm_count, L2_cache_size=1024)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)


@pytest.mark.parametrize(("target", "cc", "name", "preset"), [
    ("nvidia-sm90", (9, 0), "NVIDIA H20", H20_SXM_78SM),
    ("nvidia-sm90", (9, 0), "NVIDIA H800 SXM5", H800_SXM_132SM),
    ("nvidia-sm89", (8, 9), "NVIDIA GeForce RTX 4090", RTX_4090_128SM),
    ("nvidia-sm120", (12, 0), "NVIDIA GeForce RTX 5060 Ti", RTX_5060TI_36SM),
    ("nvidia-sm120", (12, 0), "NVIDIA GeForce RTX 5060Ti", RTX_5060TI_36SM),
    ("nvidia-sm120", (12, 0), "NVIDIA GeForce RTX 5090", RTX_5090_170SM),
])
def test_auto_uses_calibrated_preset(monkeypatch, target, cc, name, preset):
    _mock_device(monkeypatch, *cc, preset.sm_count, name)
    assert Compiler(CompileOptions(target=target, topology="auto")).target.machine.topology is preset


def test_auto_distinguishes_h100_from_h800_with_same_sm_count(monkeypatch):
    options = CompileOptions(target="nvidia-sm90", topology="auto")
    _mock_device(monkeypatch, 9, 0, 132, "NVIDIA H100 80GB HBM3")
    topology = Compiler(options).target.machine.topology
    assert (topology.profile_id, topology.sm_count, topology.l2_cache_bytes) == ("auto-nvidia-sm90-132sm", 132, 1024)

    _mock_device(monkeypatch, 9, 0, 132, "NVIDIA H800 SXM5")
    assert Compiler(options).target.machine.topology is H800_SXM_132SM


def test_auto_unknown_device_inherits_target_defaults(monkeypatch):
    _mock_device(monkeypatch, 12, 0, 80)
    target = Compiler(CompileOptions(target="nvidia-sm120", topology="auto")).target
    topology = target.machine.topology
    assert (topology.profile_id, topology.sm_count, topology.l2_cache_bytes) == ("auto-nvidia-sm120-80sm", 80, 1024)
    assert topology.dram_bandwidth_gbps == NvidiaSm120Target().machine.topology.dram_bandwidth_gbps


@pytest.mark.parametrize(("target", "major", "minor"), [
    ("nvidia-sm90", 12, 0), ("nvidia-sm89", 8, 6), ("nvidia-sm120", 12, 1),
])
def test_auto_rejects_wrong_architecture(monkeypatch, target, major, minor):
    _mock_device(monkeypatch, major, minor, 80)
    with pytest.raises(StageError, match="compute capability .* does not match target"):
        Compiler(CompileOptions(target=target, topology="auto"))


def test_auto_requires_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(StageError, match="requires an available CUDA device"):
        Compiler(CompileOptions(topology="auto"))


@pytest.mark.parametrize("target", ["amd-gfx1100", "iluvatar-bi-v150"])
def test_target_without_topology_support(target):
    with pytest.raises(StageError, match="does not support explicit device topologies"):
        Compiler(CompileOptions(target=target, topology="nvidia-h20-sxm"))


@pytest.mark.parametrize("value", ["unknown", 1])
def test_topology_option_validation(value):
    with pytest.raises(ValueError, match="registered preset"):
        Compiler(CompileOptions(topology=value))


@pytest.mark.parametrize("backend", [None, "triton", "cpp"])
def test_stage_codegen_backend(backend):
    flags = () if backend is None else ("--codegen-backend", backend)
    options = _options(_parse("stage propose-tir", "--target", "nvidia-sm90", *flags))
    assert options.codegen_backend == backend
    target = Compiler(options).target
    assert getattr(target, "codegen_backend", None) == backend
    graph, _ = attention_graph(width=4096)
    rewritten = target.form_dsa_attention(graph)
    assert any(node.op == "nn.dsa_paged_attention_gated" for node in rewritten.nodes) == (backend != "cpp")


def test_stage_codegen_backend_help_describes_target_defaults(capsys):
    with pytest.raises(SystemExit) as error:
        _parser().parse_args(["stage", "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Omitting this option leaves codegen_backend unset (None) and preserves target-defined stage defaults." in help_text


@pytest.mark.parametrize(("option", "value"), [
    ("--cpp-max-registers", "128"), ("--cpp-operator-profile", "cta-globaltimer-v1"),
])
def test_stage_rejects_executable_only_options(option, value):
    with pytest.raises(SystemExit) as error:
        _parse("stage propose-tir", option, value)
    assert error.value.code == 2
