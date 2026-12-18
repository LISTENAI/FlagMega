# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.errors import IRVerificationError
from flagmega.passes.tir import find_projection_logits_argmax_matches
from flagmega.targets import NvidiaSm90Target


def _selected_output_vectorization(module):
    nodes = tuple(
        replace(
            node,
            metadata={
                **dict(node.metadata),
                "selected_vectorization": (
                    "vectorization.matmul.n" if node.id == "projection" else "vectorization.last_axis"),
                "selected_vector_axes": (1, ),
                "selected_vector_lanes": ((8, ) if node.id == "projection" else (4, )),
            },
        ) if node.id in {"projection", "logits"} else node for node in module.nodes)
    return replace(module, nodes=nodes)


def _projection_boundary(*, extra_projection_user: bool = False, public_logits: bool = True):

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="distributed", entry="main")

        def forward(self):
            # The selected SM90 pipeline consumes complete BLOCK_K tiles; use
            # a valid physical reduction extent while testing the epilogue
            # fusion rule itself.
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 1024)), id="lhs")
            rhs = self.input("rhs", fm.tensor_type("bfloat16", (1024, 64)), id="rhs")
            projection = fm.F.math.matmul(lhs, rhs, name="projection")
            logits = fm.F.tensors.cast(projection, fm.DType.FLOAT32, name="logits")
            token = fm.F.nn.greedy_sample(logits, name="token")
            outputs = [token]
            if public_logits:
                outputs.insert(0, logits)
            if extra_projection_user:
                outputs.append(fm.F.math.add(projection, projection, name="extra"))
            self.function("main", (lhs, rhs), tuple(outputs))

    return _selected_output_vectorization(Graph().build())


def _packed_projection_boundary():

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="distributed", entry="main")

        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 512)), id="lhs")
            weight = self.input("weight", fm.tensor_type("bfloat16", (32, 1024, 2, 64)), id="weight")
            projection = fm.F.math.packed_dense_matmul(lhs, weight, name="projection")
            logits = fm.F.tensors.cast(projection, fm.DType.FLOAT32, name="logits")
            token = fm.F.nn.greedy_sample(logits, name="token")
            self.function("main", (lhs, weight), (logits, token))

    return _selected_output_vectorization(Graph().build())


def _mesh_interleaved_packed_projection_boundary():

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="distributed", entry="main")

        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 512)), id="lhs")
            weight = self.input(
                "weight",
                fm.tensor_type("bfloat16", (32, 149, 128, 2, 64)),
                id="weight",
            )
            projection = fm.F.math.packed_dense_matmul(
                lhs,
                weight,
                packed_layout="k_major_mesh_interleaved_n8_k16",
                logical_n=151936,
                name="projection",
            )
            logits = fm.F.tensors.cast(projection, fm.DType.FLOAT32, name="logits")
            token = fm.F.nn.greedy_sample(logits, name="token")
            self.function("main", (lhs, weight), (logits, token))

    return _selected_output_vectorization(Graph().build())


def test_projection_logits_argmax_match_does_not_fabricate_an_unimplemented_epilogue():
    module = _projection_boundary()
    match = find_projection_logits_argmax_matches(module)["projection"]

    assert match.logits == "logits"
    assert match.sampler == "token"
    assert match.adapters == ()

    proposed = NvidiaSm90Target().propose_tir(module)
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    selected = proposed.selection_map[point.id]
    implementation = next(candidate for candidate in point.candidates if candidate.id == selected.candidate_id)
    assert implementation.id == "tir.dense_matmul.gemv"
    assert all(candidate.parameters.get("epilogue") != "cast_logits_argmax" for candidate in point.candidates)


def test_projection_logits_argmax_match_rejects_another_projection_reader():
    assert find_projection_logits_argmax_matches(_projection_boundary(extra_projection_user=True)) == {}


def test_projection_logits_argmax_match_requires_public_logits():
    assert find_projection_logits_argmax_matches(_projection_boundary(public_logits=False)) == {}


def test_scalar_agent_choice_on_cast_disables_vector_fused_epilogue():
    module = _projection_boundary()
    module = replace(
        module,
        nodes=tuple(replace(node, metadata={}) if node.id == "logits" else node for node in module.nodes),
    )

    proposed = NvidiaSm90Target().propose_tir(module)
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    assert all(candidate.parameters.get("epilogue") != "cast_logits_argmax" for candidate in point.candidates)


def test_packed_large_n_projection_separates_compute_tiles_from_packing():
    module = _packed_projection_boundary()
    match = find_projection_logits_argmax_matches(module)["projection"]
    assert match.logits == "logits"

    proposed = NvidiaSm90Target().propose_tir(module)
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    selected = proposed.selection_map[point.id]
    implementation = next(candidate for candidate in point.candidates if candidate.id == selected.candidate_id)

    assert implementation.id == "tir.dense_matmul.packed_k_major_gemv_tn64_bk256"
    assert implementation.parameters["tile_n"] == 64
    assert implementation.parameters["block_k"] == 256
    assert implementation.parameters["packed_layout"] == "k_major_n8_k16"
    assert implementation.parameters.get("epilogue") is None


def test_mesh_interleaved_projection_fails_instead_of_selecting_a_fake_kernel():
    module = _mesh_interleaved_packed_projection_boundary()
    target = NvidiaSm90Target()
    proposed = target.propose_tir(module)

    assert "tir.projection" not in {point.id for point in proposed.selection_points}
    with pytest.raises(
            IRVerificationError,
            match="No reviewed Triton TIR candidate.*math.packed_dense_matmul",
    ):
        target.lower_to_tir(proposed)


def test_cast_folded_projection_matches_public_bitcast_logits():
    class Graph(fm.Module):
        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 512)))
            weight = self.input("weight", fm.tensor_type(fm.VectorType(fm.DType.BFLOAT16, (8, 2, 8)), (32, 8)))
            absent = fm.F.builtin.none()
            projection = fm.F.ftt.packed_matmul(lhs, weight, absent, absent, name="projection")
            logits = fm.F.tensors.bitcast(projection, dtype="float32", name="logits")
            token = fm.F.nn.greedy_sample(logits, name="token")
            self.function("main", (lhs, weight), (logits, token))

    match = find_projection_logits_argmax_matches(Graph(dialect="high_level", stage="distributed", entry="main").build())["projection"]
    assert (match.logits, match.sampler, match.adapters) == ("logits", "token", ("logits",))


@pytest.mark.parametrize(("partial", "explicit_cast"), ((False, False), (True, False), (False, True)))
def test_packed_projection_candidate_stages_normalization_and_publishes_both_results(partial, explicit_cast):
    from flagmega.ir import kernel_dispatch_of

    placement = fm.Placement((8, 16), "yx", "bb")
    b = fm.SBP.broadcast()
    n = fm.SBP.split_block_cyclic((0, 1), 1)

    def distributed(dtype, shape, policies, **kwargs):
        return fm.DistributedType(fm.tensor_type(dtype, shape), policies, placement, **kwargs)

    class Graph(fm.Module):
        def forward(self):
            lhs = self.input("lhs", distributed("bfloat16", (1, 2048), (b, b)), id="lhs")
            scale = self.input("scale", distributed("bfloat16", (2048,), (b,)), id="scale")
            rhs = self.input("rhs", distributed(fm.vector_type("bfloat16", (8, 2, 8)), (128, 16032), (b, n)), id="rhs")
            absent = fm.F.builtin.none()
            if partial:
                materialized = distributed("float32", (1, 1, 1), (b, b, b))
                stats = self.input("stats", replace(materialized, partial=fm.SBP.partial((0, 1))), id="stats")
                norm = fm.F.ftt.gather_reduce_norm_apply(
                    stats, lhs, scale, scale, materialized_stats_type=materialized,
                    axis=-1, epsilon=1e-5, use_mean=False, has_bias=False, name="norm",
                )
            else:
                norm = fm.F.nn.rms_norm(lhs, scale, epsilon=1e-5, weight_bias=0, name="norm")
            dtype = "bfloat16" if explicit_cast else "float32"
            projection = fm.F.ftt.packed_matmul(
                norm, rhs, absent, absent, output_data_type=dtype, name="projection",
            )
            view = fm.F.tensors.bitcast(projection, dtype=dtype, name="projection_view")
            logits = fm.F.tensors.cast(view, "float32", name="logits") if explicit_cast else view
            token = fm.F.nn.greedy_sample(logits, name="token")
            public_logits = fm.F.distributed.sharded_view(
                logits, replace(logits.type, axis_policies=(b, b)), name="public_logits",
            )
            self.function("main", (lhs, scale, rhs, *((stats,) if partial else ())), (public_logits, token))

    module = _selected_output_vectorization(Graph(
        dialect="high_level", stage="distributed", entry="main",
        metadata={"auto_distribution": {"placement": placement.to_data()}},
    ).build())
    match = find_projection_logits_argmax_matches(module)["projection"]
    assert match.public_logits == "public_logits"
    target = NvidiaSm90Target()
    proposed = target.propose_tir(module)
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    fused = [candidate for candidate in point.candidates if candidate.parameters.get("epilogue") == "cast_logits_argmax"]
    assert len(fused) == 3
    assert all(candidate.parameters["lhs_norm"] == "norm" for candidate in fused)
    lowered = target.lower_to_tir(proposed)
    call = lowered.node_map["projection" if explicit_cast else "projection.argmax"]
    dispatch = kernel_dispatch_of(lowered.kernel_callable_map[call.attrs["callee"]])
    assert dispatch.semantic_attrs["norm"]["kind"] == ("partial" if partial else "direct")
    assert dispatch.semantic_attrs["round_logits"] is explicit_cast
    assert dispatch.microkernel.shared_workspaces[1].type.shape == fm.tensor_type("bfloat16", (1, 2048)).shape
    assert [workspace.name for workspace in dispatch.workspaces] == ["partial_max", "partial_index"]
    assert lowered.function_map["main"].outputs == ("public_logits", "token")
    assert lowered.node_map["token"].op == "builtin.get_item"
    assert "norm" not in lowered.node_map
