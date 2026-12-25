# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for CoreX BI-V150 two-phase ordinary QSA decode."""

import ast
import re

from flagmega import ir as fm
from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.types.dim_expr import DimVar
from flagmega.targets import IluvatarBiV150Target
from tests.compiler_host import compiler_for_target


def _qsa_module(
    *,
    tokens=1,
    num_blocks=16,
    num_layers=1,
    token_budget=2048,
    compress_ratio=4,
    pooled_ratio=None,
    selection_order="score",
    metadata=None,
):
    state_config = PagedAttentionStateConfig(
        num_layers=num_layers,
        num_kv_heads=1,
        head_dim=128,
        block_size=256,
        num_blocks=num_blocks,
        pooled_ratio=pooled_ratio,
    )

    class Graph(fm.Module):
        def forward(self):
            query = self.input("query", fm.tensor_type("bfloat16", (tokens, 4, 128)), id="query")
            state = self.input("index_state", state_config.ref_type, id="index_state")
            key_norm = self.input("key_norm", fm.tensor_type("bfloat16", (128,)), id="key_norm")
            layer_id = fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0, name="layer_0")
            indices = fm.F.nn.qsa_indexer(
                query,
                state,
                layer_id,
                key_norm,
                compress_ratio=compress_ratio,
                token_budget=token_budget,
                rotary_dim=64,
                theta=10000000.0,
                epsilon=1e-6,
                selection_order=selection_order,
                name="qsa_indices",
            )
            self.function("main", (query, state, key_norm), (indices,))

    return Graph(dialect="high_level", stage="imported", entry="main", metadata=metadata or {}).build()


def _reusable_qsa_module(*, num_blocks=16, num_layers=2):
    state_config = PagedAttentionStateConfig(
        num_layers=num_layers,
        num_kv_heads=1,
        head_dim=128,
        block_size=256,
        num_blocks=num_blocks,
    )
    query_type = fm.tensor_type("bfloat16", (1, 4, 128))
    norm_type = fm.tensor_type("bfloat16", (128,))
    result_type = fm.tensor_type("int32", (1, 2051))

    class Graph(fm.Module):
        def forward(self):
            fn_query = self.input(
                "query", query_type, id="decode_qsa_query", metadata={"function_parameter": "decode_qsa"},
            )
            fn_state = self.input(
                "index_state",
                state_config.ref_type,
                id="decode_qsa_index_state",
                metadata={"function_parameter": "decode_qsa"},
            )
            fn_layer = self.input(
                "layer_id",
                fm.tensor_type("int32", ()),
                id="decode_qsa_layer_id",
                metadata={"function_parameter": "decode_qsa"},
            )
            fn_norm = self.input(
                "key_norm", norm_type, id="decode_qsa_key_norm", metadata={"function_parameter": "decode_qsa"},
            )
            fn_out = fm.F.nn.qsa_indexer(
                fn_query,
                fn_state,
                fn_layer,
                fn_norm,
                compress_ratio=4,
                token_budget=2048,
                rotary_dim=64,
                theta=10000000.0,
                epsilon=1e-6,
                name="decode_qsa_qsa_indices",
            )
            self.function(
                "decode_qsa",
                (fn_query, fn_state, fn_layer, fn_norm),
                (fn_out,),
                attrs={"calling_convention": "device", "noinline": True, "reusable": True},
            )

            query = self.input("query", query_type, id="query")
            state = self.input("index_state", state_config.ref_type, id="index_state")
            key_norm = self.input("key_norm", norm_type, id="key_norm")
            layer_0 = fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0, name="layer_0_id")
            layer_1 = fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 1, name="layer_1_id")
            out_0 = fm.F.builtin.call(
                query,
                state,
                layer_0,
                key_norm,
                callee="decode_qsa",
                result_type=result_type,
                effect=fm.effect("read", "paged_attention_kv_cache"),
                name="layer_0_call",
            )
            out_1 = fm.F.builtin.call(
                query,
                state,
                layer_1,
                key_norm,
                callee="decode_qsa",
                result_type=result_type,
                effect=fm.effect("read", "paged_attention_kv_cache"),
                name="layer_1_call",
            )
            self.function("main", (query, state, key_norm), (out_0, out_1))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _qsa_microkernels(compiled):
    return [
        definition.dispatch.microkernel
        for definition in compiled.kernel_definitions
        if definition.dispatch.semantic_op == "nn.qsa_indexer"
    ]


def _program_bodies(source):
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    return dict(zip(builds[1::2], builds[2::2], strict=True))


def test_iluvatar_catalog_registers_and_prefers_decode_phased():
    model = IluvatarBiV150Target().triton_implementation_model
    impl = model.implementation("tir.qsa_indexer.decode_phased")
    assert impl is not None
    assert (impl.family, impl.variant) == ("qsa_indexer", "decode_phased")
    assert impl.parameters == {"groups_per_tile": 2, "score_tasks": 64, "compute_num_warps": 4}
    assert impl.contract == {"mode": "decode", "single_owner_ordinary": True}
    assert impl.requires == ()
    assert impl.facts == {
        "internal_grid_barriers": 0,
        "phased_qsa": True,
        "required_codegen_backend": "triton",
    }
    prefs = model.preferences["qsa_indexer"]
    assert prefs[0] == "tir.qsa_indexer.decode_phased"
    assert "tir.qsa_indexer.decode" in prefs


def test_corex_single_owner_qsa_decode_emits_two_ordinary_launches(tmp_path):
    target = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))
    compiled = compiler_for_target(target).compile(_qsa_module(num_blocks=16)).module

    microkernels = _qsa_microkernels(compiled)
    assert len(microkernels) == 1
    assert microkernels[0].implementation == "tir.qsa_indexer.decode_phased"
    assert microkernels[0].parameters["groups_per_tile"] == 2
    assert microkernels[0].parameters["score_tasks"] == 64
    assert microkernels[0].parameters["compute_num_warps"] == 4

    descriptor = describe_tir_package(compiled)
    launches = descriptor["kernels"]
    assert len(launches) == 2
    score_launch, merge_launch = launches
    assert score_launch["calls"] == ["qsa_indices"]
    assert merge_launch["calls"] == ["qsa_indices"]
    assert score_launch["entry_symbol"] == f"{merge_launch['entry_symbol']}_score"
    assert score_launch["grid"] == [64, 1, 1]
    assert merge_launch["grid"] == [1, 1, 1]
    assert score_launch["num_warps"] == 4
    assert merge_launch["num_warps"] == 4
    assert score_launch["program_kind"] == "ordinary"
    assert merge_launch["program_kind"] == "ordinary"
    assert score_launch["requires_grid_wide_sync"] is False
    assert merge_launch["requires_grid_wide_sync"] is False

    artifact = write_artifact(compiled, tmp_path / "artifact", target="iluvatar-bi-v150", emit_executable=True)
    verify_artifact(artifact)

    source = (artifact / "generated_kernels.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "tle." not in source
    assert "tl.inline_asm_elementwise" not in source

    bodies = _program_bodies(source)
    score_entry = score_launch["entry_symbol"]
    merge_entry = merge_launch["entry_symbol"]
    score_ns = bodies[score_entry]
    merge_ns = bodies[merge_entry]

    for entry, namespace in ((score_entry, score_ns), (merge_entry, merge_ns)):
        callee = re.search(
            r"# tir.call qsa_indices -> qsa_indexer/decode_phased [^\n]*\n +(_flagmega_\w+)\(",
            namespace.split(f"    def {entry}(", 1)[1],
        )[1]
        helper = namespace.split(f"    def {callee}__score(", 1)[1].split("\n    @", 1)[0]
        assert "group_offsets = tl.arange(0, 2)" in helper
        assert "exponent = -(d % 32).to(tl.float64) / 32" in helper
        assert "inv_freq = libdevice.pow(tl.full((), 10000000.0, tl.float64), exponent).to(tl.float32)" in helper
        assert "rotated = key * libdevice.cos(angle) + signed_pair * libdevice.sin(angle)" in helper
        assert "high = score.to(tl.uint32, bitcast=True).to(tl.uint64) << 32" in helper
        assert "code = high | (1024 - groups).to(tl.uint64)" in helper
        callee_body = namespace.split(f"    def {callee}(", 1)[1].split(f"\n    def {entry}(", 1)[0]
        if entry == score_entry:
            assert f"{callee}__score(" in callee_body
            assert ", tl.program_id(0), 64)" in callee_body
            assert f"{callee}__merge(" not in callee_body
            assert f"{callee}__emit(" not in callee_body
        else:
            assert f"{callee}__score(" not in callee_body
            assert f"{callee}__merge(" in callee_body
            assert "tl.debug_barrier()" in callee_body
            assert f"{callee}__emit(" in callee_body


def test_corex_reusable_qsa_decode_orders_score_before_merge_per_layer(tmp_path):
    target = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))
    compiled = compiler_for_target(target).compile(_reusable_qsa_module()).module
    artifact = write_artifact(compiled, tmp_path / "artifact", target="iluvatar-bi-v150", emit_executable=True)
    verify_artifact(artifact)

    launches = describe_tir_package(compiled)["kernels"]
    assert len(launches) == 4
    assert [launch["call_path"] for launch in launches] == [
        ["layer_0_call"],
        ["layer_0_call"],
        ["layer_1_call"],
        ["layer_1_call"],
    ]
    for score_launch, merge_launch in zip(launches[0::2], launches[1::2], strict=True):
        assert score_launch["entry_symbol"] == f"{merge_launch['entry_symbol']}_score"
        assert score_launch["grid"] == [64, 1, 1]
        assert merge_launch["grid"] == [1, 1, 1]
        assert score_launch["num_warps"] == 4
        assert merge_launch["num_warps"] == 4
        assert score_launch["program_kind"] == "ordinary"
        assert merge_launch["program_kind"] == "ordinary"
        assert score_launch["requires_grid_wide_sync"] is False
        assert merge_launch["requires_grid_wide_sync"] is False


def test_corex_qsa_decode_can_rank_false_emits_single_merge_launch(tmp_path):
    target = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))
    compiled = compiler_for_target(target).compile(_qsa_module(num_blocks=8, token_budget=2048)).module
    microkernels = _qsa_microkernels(compiled)
    assert len(microkernels) == 1
    assert microkernels[0].implementation == "tir.qsa_indexer.decode_phased"

    launches = describe_tir_package(compiled)["kernels"]
    assert len(launches) == 1
    assert launches[0]["grid"] == [1, 1, 1]
    assert launches[0]["num_warps"] == 4
    assert launches[0]["program_kind"] == "ordinary"
    assert launches[0]["requires_grid_wide_sync"] is False
    assert not launches[0]["entry_symbol"].endswith("_score")

    artifact = write_artifact(compiled, tmp_path / "artifact", target="iluvatar-bi-v150", emit_executable=True)
    verify_artifact(artifact)


def test_corex_qsa_isolation_preserves_multi_cta_prefill_and_fallbacks():
    # Multi-CTA (4, 4) keeps cooperative tir.qsa_indexer.decode.
    multi_cta = IluvatarBiV150Target()
    compiled_multi = compiler_for_target(multi_cta).compile(_qsa_module(num_blocks=16)).module
    assert [mk.implementation for mk in _qsa_microkernels(compiled_multi)] == ["tir.qsa_indexer.decode"]

    # 2D single-CTA (1, 1) safely falls back to tir.qsa_indexer.decode without rank mismatch.
    single_2d = IluvatarBiV150Target().with_placement(fm.Placement((1, 1), "yx", "bb"))
    compiled_2d = compiler_for_target(single_2d).compile(_qsa_module(num_blocks=16)).module
    assert [mk.implementation for mk in _qsa_microkernels(compiled_2d)] == ["tir.qsa_indexer.decode"]

    # Prefill symbolic tokens [2, 2048] keeps tir.qsa_indexer.corex_prefill.
    single_1d = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))
    prefill = _qsa_module(tokens=DimVar("tokens", 2, 2048), num_blocks=16)
    compiled_prefill = compiler_for_target(single_1d).compile(prefill).module
    assert [mk.implementation for mk in _qsa_microkernels(compiled_prefill)] == ["tir.qsa_indexer.corex_prefill"]

    # Pooled index cache is excluded from decode_phased domain marking.
    pooled = _qsa_module(num_blocks=16, pooled_ratio=4)
    prepared_pooled = single_1d.prepare_distribution_domains(pooled)
    assert fm.node_execution_mesh(prepared_pooled.node_map["qsa_indices"]) is None

    # Module-level persistent kind is respected and excluded from decode_phased domain marking.
    persistent = _qsa_module(num_blocks=16, metadata={"kernel_program_kind": "persistent"})
    prepared_persistent = single_1d.prepare_distribution_domains(persistent)
    assert fm.node_execution_mesh(prepared_persistent.node_map["qsa_indices"]) is None
