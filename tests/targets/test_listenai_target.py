# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.ir.bufferization import MemorySharingScope
from flagmega.targets import get_target


def test_listenai_nebula_target_is_registered():
    target = get_target("listenai-nebula")

    assert target.name == "listenai-nebula"
    assert target.codegen_platform == "listenai"
    assert target.codegen_architecture == "nebula"
    assert target.backend_name == "pyftt"


def test_listenai_catalog_only_uses_capability_supported_implementations():
    target = get_target("listenai-nebula")

    assert target.triton_implementation_model is not None
    assert target.triton_implementation_model.name == "listenai-nebula/v1"
    assert all(target.machine.capability.supports(item.requires)
               for item in target.triton_implementation_model.implementations)


def test_listenai_catalog_has_greedy_sampling_candidate():
    target = get_target("listenai-nebula")

    assert any(
        item.id == "tir.greedy_sample.listenai_argmax"
        and item.family == "greedy_sample"
        and item.variant == "distributed_argmax"
        and item.contract.get("tie_break") == "lowest_index"
        for item in target.triton_implementation_model.implementations
    )


def test_listenai_catalog_has_single_core_paged_attention_combine():
    target = get_target("listenai-nebula")

    assert any(
        item.id == "tir.paged_attention_combine.listenai_single_core"
        and item.family == "paged_attention_combine"
        and item.variant == "decode"
        and not item.requires
        and item.facts.get("single_core") is True
        for item in target.triton_implementation_model.implementations
    )


def test_listenai_catalog_has_single_core_partial_norm_reduction():
    target = get_target("listenai-nebula")

    assert any(
        item.id == "tir.gather_reduce_add_norm_stats.listenai_single_core_sum_rms"
        and item.family == "gather_reduce_add_norm_stats"
        and item.variant == "sum_rms"
        and "cooperative_grid" not in item.requires
        and "grid_sync" not in item.requires
        for item in target.triton_implementation_model.implementations
    )


def test_listenai_workspace_is_visible_across_sequential_native_programs():
    target = get_target("listenai-nebula")
    options = target.machine.bufferization_options()
    workspace = options.memory_space_map[options.workspace]

    assert workspace.sharing_scope is MemorySharingScope.CHIP
    assert options.block_local is None


def test_listenai_machine_attaches_workspace_abi_for_greedy_sampling():
    target = get_target("listenai-nebula")
    logits = fm.Node("logits", "builtin.var", (), fm.tensor_type("float32", (1, 151936)))
    sample = fm.Node("sample", "nn.greedy_sample", (logits.id,), fm.tensor_type("int32", (1,)))
    module = fm.IRModule("semantic_tir", "target_proposed", (logits, sample), (), "main")
    candidate = fm.Candidate(
        "tir.greedy_sample.listenai_argmax",
        {"family": "greedy_sample", "variant": "distributed_argmax", "vocab_tile": 1024},
        {},
    )

    annotated, = target.machine.annotate_workspaces(sample, (candidate,), module, mesh_hierarchy=(1,))

    assert tuple(value["name"] for value in annotated.parameters["workspaces"]) == (
        "partial_max",
        "partial_index",
    )


def test_listenai_target_pins_only_unannotated_greedy_sample_to_single_core():
    target = get_target("listenai-nebula")
    logits = fm.Node("logits", "builtin.var", (), fm.tensor_type("float32", (1, 151936)))
    sample = fm.Node("next_token", "nn.greedy_sample", (logits.id,), fm.tensor_type("int32", (1,)))
    module = fm.IRModule("semantic_tir", "target_proposed", (logits, sample), (), "main")

    prepared = target.prepare_distribution_domains(module)

    assert dict(prepared.node_map["next_token"].metadata["execution_mesh"]) == {
        "schema": "flagmega.execution-mesh/v1",
        "kind": "fixed",
        "scope": "device",
        "shape": (1,),
        "axes": ("b",),
        "mapping": "row_major",
    }
    assert "execution_mesh" not in prepared.node_map["logits"].metadata
    assert "execution_mesh" not in module.node_map["next_token"].metadata


def test_listenai_target_preserves_explicit_greedy_execution_mesh():
    target = get_target("listenai-nebula")
    logits = fm.Node("logits", "builtin.var", (), fm.tensor_type("float32", (1, 151936)))
    explicit = fm.ExecutionMesh.fixed((2,), axes=("b",)).to_data()
    sample = fm.Node(
        "next_token", "nn.greedy_sample", (logits.id,), fm.tensor_type("int32", (1,)),
        metadata={"execution_mesh": explicit},
    )
    module = fm.IRModule("semantic_tir", "target_proposed", (logits, sample), (), "main")

    prepared = target.prepare_distribution_domains(module)

    assert dict(prepared.node_map["next_token"].metadata["execution_mesh"]) == {
        **explicit,
        "shape": (2,),
        "axes": ("b",),
    }


def test_listenai_single_core_pin_does_not_change_unannotated_greedy_on_nvidia():
    target = get_target("nvidia-sm90")
    logits = fm.Node("logits", "builtin.var", (), fm.tensor_type("float32", (1, 151936)))
    sample = fm.Node("next_token", "nn.greedy_sample", (logits.id,), fm.tensor_type("int32", (1,)))
    module = fm.IRModule("semantic_tir", "target_proposed", (logits, sample), (), "main")

    prepared = target.prepare_distribution_domains(module)

    assert "execution_mesh" not in prepared.node_map["next_token"].metadata
