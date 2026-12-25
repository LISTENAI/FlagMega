# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from flagmega import ir
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.decode_geometry import entry_token_dimension
from flagmega.ir.schemas.shape_bucket import (
    DECLARATION_SCHEMA_V2,
    REFINEMENT_SCHEMA,
    SPECULATIVE_VERIFY_ROLE,
    ShapeBucketSpec,
    bucket_cost_bindings,
    bucket_index_for,
    module_dimension_symbols,
    parse_shape_bucket,
    shape_bucket_segments,
    shape_bucket_specs,
)
from flagmega.passes import bind_shape_buckets, refine_shape_bucket
from tests.compiler.test_ordinary_decode_regressions import _cli


@pytest.fixture
def declaration():
    return {
        "schema": DECLARATION_SCHEMA_V2,
        "enable": True,
        "variables": {
            "tokens": {"min": 1, "max": 2048},
            "logits_rows": {"min": 1, "max": 64},
            "num_seqs": {"min": 1, "max": 64},
        },
        "fix_var_map": {"width": 3},
        "buckets": [
            {"id": "decode", "ranges": {"tokens": [1, 1], "logits_rows": [1, 1], "num_seqs": [1, 1]},
             "execution_mode": "cuda_graph"},
            {"id": "small", "ranges": {"tokens": [2, 16], "logits_rows": [1, 4], "num_seqs": [1, 8]},
             "execution_mode": "eager_dynamic"},
            {"id": "medium", "ranges": {"tokens": [65, 256], "logits_rows": [1, 64], "num_seqs": [1, 64]}},
            {"id": "large", "ranges": {"tokens": [257, 2048], "logits_rows": [1, 64], "num_seqs": [1, 64]}},
        ],
    }


def _broadcast_module(declaration, *, metadata=None):
    class Broadcast(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 2048)
            width = ir.DimVar("width", 1, 8)
            rows = self.input("rows", ir.tensor_type("float32", (tokens, 1)), id="rows")
            tile = self.input("tile", ir.tensor_type("float32", (ir.ceil_div(tokens, 16), width)), id="tile")
            broadcast = ir.F.tensors.broadcast_to(rows, shape=(tokens, width), name="broadcast")
            self.function("main", (rows, tile), (broadcast, tile))

    metadata = {} if metadata is None else dict(metadata)
    if declaration is not None:
        metadata["shape_bucket"] = declaration
    return Broadcast(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()


def test_singleton_dimension_expression_intervals_fold():
    tokens = ir.DimVar("tokens", 2, 16)

    assert ir.ceil_div(tokens, 16) == ir.DimConst(1)
    assert ir.floor_div(tokens, 17) == ir.DimConst(0)
    assert ir.dim_min(tokens, 2) == ir.DimConst(2)
    assert ir.dim_max(tokens, 16) == ir.DimConst(16)

    tiles = ir.ceil_div(ir.DimVar("tokens", 17, 64), 16)
    assert isinstance(tiles, ir.DimExpr)
    assert (tiles.minimum, tiles.maximum) == (2, 4)


def test_dimension_folding_uses_sound_bounds_for_clamp_and_index_normalization():
    clamp = ir.dim_clamp(ir.DimVar("value", 1, 9), 4, ir.DimVar("upper", 1, 4))
    assert clamp.evaluate({"value": 9, "upper": 2}) == 2
    index = ir.dim_positive(ir.DimVar("index", -2, 0), ir.DimVar("extent", 0, 0))
    assert index.evaluate({"index": -2, "extent": 0}) == -2


def test_parse_interval_declaration_and_specs(declaration):
    parsed = parse_shape_bucket({**declaration, "bucket": "small"})
    assert parsed["bucket"] == "small"
    assert parsed["cost_point_policy"] == "geomean"
    assert parse_shape_bucket(parsed) == parsed
    decode, small, medium, large = shape_bucket_specs(parsed)
    assert decode.is_static_point
    assert decode.execution_mode == "cuda_graph"
    assert small == ShapeBucketSpec(
        1, "small", {"tokens": (2, 16), "logits_rows": (1, 4), "num_seqs": (1, 8)},
        {"width": 3}, "eager_dynamic",
    )
    assert not small.is_static_point
    assert medium.index == 2 and medium.execution_mode is None
    assert large.ranges["tokens"] == (257, 2048)


@pytest.mark.parametrize(("changes", "error"), [
    ({"enable": 1}, "enable"),
    ({"variables": []}, "variables"),
    ({"variables": {"tokens": {"min": 1}}}, "min and max"),
    ({"variables": {"tokens": {"min": 0, "max": 1}}}, "positive integer"),
    ({"fix_var_map": {"width": False}}, "positive integer"),
    ({"fix_var_map": {"": 3}}, "non-empty variable names"),
    ({"cost_point_policy": "lower"}, "cost_point_policy"),
    ({"bucket": True}, "index"),
    ({"bucket": 4}, "index"),
    ({"bucket": "absent"}, "Unknown shape-bucket id"),
    ({"buckets": []}, "non-empty sequence"),
    ({"buckets": ["small"]}, "must be a mapping"),
    ({"buckets": [{"id": "", "ranges": {}}]}, "id"),
    ({"buckets": [{"id": "same", "ranges": {}}] * 2}, "unique"),
    ({"buckets": [{"id": "bad", "ranges": {"tokens": [2]}}]}, "exactly two"),
    ({"buckets": [{"id": "bad", "ranges": {"tokens": [2, 1]}}]}, "exceeds"),
    ({"buckets": [{"id": "bad", "ranges": {"tokens": [True, 2]}}]}, "positive integer"),
    ({"buckets": [{"id": "bad", "ranges": {"tokens": [1, 2049]}}]}, "outside its declared bounds"),
    ({"buckets": [{"id": "bad", "ranges": {"unknown": [1, 2]}}]}, "undeclared variable"),
    ({"buckets": [{"id": "bad", "ranges": {}, "execution_mode": 1}]}, "execution_mode"),
])
def test_reject_invalid_interval_declarations(declaration, changes, error):
    with pytest.raises(IRSchemaError, match=error):
        parse_shape_bucket({**declaration, **changes})


def test_v1_segments_convert_to_per_variable_intervals_without_losing_fixes():
    declaration = {"range_info": {"tokens": (1, 16), "other": (3, 24)},
                   "segments_count": 3, "fix_var_map": {"other": 4}}
    specs = shape_bucket_specs(declaration)
    assert tuple(spec.id for spec in specs) == ("segment_0", "segment_1", "segment_2")
    assert [spec.ranges for spec in specs] == [
        {"tokens": (1, 1), "other": (3, 3)},
        {"tokens": (2, 6), "other": (4, 10)},
        {"tokens": (7, 16), "other": (11, 24)},
    ]
    assert bucket_cost_bindings(specs[1], policy="upper") == {"tokens": 6, "other": 4}
    segments = shape_bucket_segments({"range_info": {"tokens": (1, 16)}, "segments_count": 3})
    assert bucket_index_for(segments, value=7) == 2
    assert bucket_index_for(shape_bucket_specs({"range_info": {"tokens": (1, 16)}}), value=2) == 1
    with pytest.raises(IRSchemaError, match="above the declared maximum"):
        bucket_index_for(segments, value=17)


@pytest.mark.parametrize(("policy", "expected"), [
    ("geomean", {"tokens": 6, "logits_rows": 2, "num_seqs": 3, "width": 3}),
    ("upper", {"tokens": 16, "logits_rows": 4, "num_seqs": 8, "width": 3}),
    ("midpoint", {"tokens": 9, "logits_rows": 2, "num_seqs": 4, "width": 3}),
])
def test_bucket_cost_bindings(declaration, policy, expected):
    small = shape_bucket_specs(declaration)[1]
    assert bucket_cost_bindings(small, policy=policy) == expected


@pytest.mark.parametrize(("tokens", "logits_rows", "num_seqs", "expected"), [
    (1, 1, 1, 0), (2, 2, 2, 1), (16, 4, 8, 1), (65, 2, 32, 2),
    (256, 64, 1, 2), (257, 1, 1, 3), (2048, 64, 64, 3),
])
def test_dispatches_on_all_dimensions(declaration, tokens, logits_rows, num_seqs, expected):
    specs = shape_bucket_specs(declaration)
    dims = {"tokens": tokens, "logits_rows": logits_rows, "num_seqs": num_seqs}
    assert bucket_index_for(specs, values=dims) == expected
    assert bucket_index_for(specs, dims) == expected


def test_dispatch_uses_first_match_and_rejects_out_of_range_or_missing_values(declaration):
    specs = shape_bucket_specs(declaration)
    dims = {"tokens": 7, "logits_rows": 2, "num_seqs": 3}
    earlier_overlap = replace(specs[1], index=4)
    assert bucket_index_for((earlier_overlap, *specs), values=dims) == 4
    for change in ({"tokens": 17}, {"tokens": 2049}, {"logits_rows": 5}, {"num_seqs": 9}):
        with pytest.raises(IRSchemaError, match="out of range"):
            bucket_index_for(specs, values={**dims, **change})
    with pytest.raises(IRSchemaError, match="Missing.*num_seqs"):
        bucket_index_for(specs, values={"tokens": 7, "logits_rows": 2})


@pytest.mark.parametrize("legacy", [False, True])
def test_transactional_bucket_dispatch(legacy):
    verify = {"id": "transaction", "ranges": {"tokens": [8, 8] if legacy else [1, 16]},
              "execution_mode": "cuda_graph", "role": SPECULATIVE_VERIFY_ROLE}
    prefill = {"id": "prefill", "ranges": {"tokens": [2 if legacy else 17, 2048]}}
    decode = {"id": "decode", "ranges": {"tokens": [1, 1]}}
    specs = shape_bucket_specs({
        "schema": DECLARATION_SCHEMA_V2, "enable": True,
        "buckets": [verify, decode, prefill] if legacy else [verify, prefill],
    })
    expected = {1: 1, 8: 2, 16: 2, 17: 2, 2048: 2} if legacy else {1: 0, 8: 0, 16: 0, 17: 1, 2048: 1}
    for tokens, index in expected.items():
        assert bucket_index_for(specs, tokens) == index


def test_dynamic_cuda_graph_bucket_requires_bounded_tokens():
    declaration = {"schema": DECLARATION_SCHEMA_V2, "enable": True, "buckets": [
        {"id": "oversized", "ranges": {"tokens": [1, 65]}, "execution_mode": "cuda_graph"},
    ]}
    with pytest.raises(IRSchemaError, match="CUDA Graph"):
        parse_shape_bucket(declaration)


def test_refinement_narrows_symbols_and_folds_only_static_extents(declaration):
    source = _broadcast_module({**declaration, "bucket": "small"}, metadata={"tokens_per_call": 2048})
    dynamic = bind_shape_buckets(source)
    tokens = dynamic.node_map["rows"].type.shape[0]
    assert isinstance(tokens, ir.DimVar)
    assert (tokens.minimum, tokens.maximum) == (2, 16)
    assert dynamic.node_map["broadcast"].attrs["shape"] == (tokens, 3)
    assert dynamic.node_map["tile"].type.shape == (ir.DimConst(1), ir.DimConst(3))
    assert "tokens_per_call" not in dynamic.metadata
    assert dynamic.metadata["shape_bucket_binding"] == {
        "schema": REFINEMENT_SCHEMA,
        "bucket_id": "small",
        "segment": 1,
        "ranges": {"tokens": (2, 16), "logits_rows": (1, 4), "num_seqs": (1, 8)},
        "fix_var_map": {"width": 3},
        "is_static_point": False,
        "cost_bindings": {"tokens": 6, "logits_rows": 2, "num_seqs": 3, "width": 3},
    }
    assert refine_shape_bucket(dynamic, bucket=1) is dynamic
    with pytest.raises(IRSchemaError, match="already bound"):
        refine_shape_bucket(dynamic, bucket="decode")

    static = refine_shape_bucket(source, bucket="decode")
    assert static.node_map["rows"].type.shape[0] == ir.DimConst(1)
    assert static.node_map["broadcast"].attrs["shape"] == (1, 3)
    assert static.metadata["tokens_per_call"] == 1
    assert static.metadata["shape_bucket_binding"]["is_static_point"] is True
    assert bind_shape_buckets(source, segment="decode") == static


def test_refinement_preserves_nested_type_structure(declaration):
    def nested(tokens):
        tensor = ir.tensor_type("float32", (tokens,))
        distributed = ir.DistributedType(tensor, (ir.SBP.broadcast(),), ir.Placement((1,), "x", "b"))
        state = ir.RefType("state", (("value", distributed),))
        return ir.CallableType(ir.TupleType((state, tensor)), (distributed,))

    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata={"shape_bucket": declaration})
    value = builder.var("value", nested(ir.DimVar("tokens", 1, 2048)), id="value")
    builder.function("main", (value,), (value,))
    refined = refine_shape_bucket(builder.build(entry="main"))
    assert refined.node_map["value"].type == nested(ir.DimVar("tokens", 257, 2048))


def test_refinement_folds_static_broadcasts_and_identity_reshape(declaration):
    class Broadcasts(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 2048)
            x = self.input("x", ir.tensor_type("float32", (1, 3)), id="x")
            view = ir.F.tensors.broadcast_to(x, shape=(tokens, 3), name="view")
            same = ir.F.tensors.reshape(view, (tokens, 3), name="same")
            reverse = ir.F.tensors.slice(same, starts=(None,), ends=(None,), axes=(1,), steps=(-1,))
            const = ir.F.builtin.splat_const(ir.tensor_type("float32", (1, 1)), 2.0)
            repeat = ir.F.tensors.broadcast_to(
                const, shape=(tokens, 3), name="repeat", metadata={"defer_constant_materialization": True})
            converted = ir.F.tensors.broadcast_to(const, shape=(tokens, 3), output_dtype="bfloat16")
            self.function("main", (x,), (same, repeat, converted, reverse))

    source = Broadcasts(dialect="high_level", stage="imported", entry="main",
                        metadata={"shape_bucket": declaration}).build()
    static = ir.verify_module(refine_shape_bucket(source, bucket="decode"))
    first, second, third, fourth = static.function_map["main"].outputs
    assert first == "x"
    assert static.node_map[second].op == "builtin.splat_const"
    assert static.node_map[second].attrs["value"] == 2.0
    assert static.node_map[second].type == ir.tensor_type("float32", (1, 3))
    assert static.node_map[third].op == "tensors.broadcast_to"
    assert static.node_map[fourth].op == "tensors.slice"
    assert static.node_map[fourth].inputs == ("x",)
    assert "view" not in static.node_map and "same" not in static.node_map

    dynamic = ir.verify_module(refine_shape_bucket(source, bucket="small"))
    assert dynamic.node_map["view"].op == "tensors.broadcast_to"
    assert dynamic.node_map["repeat"].op == "tensors.broadcast_to"


def test_refinement_requires_coverage_and_preserves_disabled_declaration(declaration):
    with pytest.raises(IRSchemaError, match="no shape-bucket declaration"):
        refine_shape_bucket(_broadcast_module(None))
    source = _broadcast_module({**declaration, "fix_var_map": {}})
    with pytest.raises(IRSchemaError, match="does not bind symbolic dimensions.*width"):
        refine_shape_bucket(source, bucket="small")
    disabled = _broadcast_module({**declaration, "enable": False}, metadata={"tokens_per_call": 2048})
    assert refine_shape_bucket(disabled, bucket="small") is disabled
    assert bind_shape_buckets(disabled) is disabled


def test_refinement_accepts_fixed_only_bindings_and_undeclared_static_modules():
    source = _broadcast_module({
        "schema": DECLARATION_SCHEMA_V2,
        "enable": True,
        "fix_var_map": {"tokens": 7, "width": 3},
        "buckets": [{"id": "fixed", "ranges": {}}],
    })
    refined = refine_shape_bucket(source)
    assert refined.node_map["rows"].type.shape[0] == ir.DimConst(7)
    assert refined.metadata["shape_bucket_binding"]["fix_var_map"]["tokens"] == 7
    assert entry_token_dimension(refined) == ir.DimConst(7)
    assert refined.metadata["shape_bucket_binding"]["is_static_point"] is True
    static = replace(refined, metadata={})
    assert refine_shape_bucket(static) is static


def test_legacy_static_binding_and_explicit_interval_refinement():
    source = _broadcast_module(
        {"range_info": {"tokens": [1, 16]}, "fix_var_map": {"width": 3}, "segment": 1},
        metadata={"tokens_per_call": 2048},
    )
    static = bind_shape_buckets(source)
    assert static.node_map["rows"].type.shape[0] == ir.DimConst(16)
    assert static.metadata["tokens_per_call"] == 16
    refined = refine_shape_bucket(source)
    assert refined.node_map["rows"].type.shape[0] == ir.DimVar("tokens", 2, 16)


def test_interval_python_ir_round_trip_and_torch_evaluation(declaration, tmp_path):
    refined = refine_shape_bucket(_broadcast_module(declaration), bucket="small")
    path = ir.emit_module(refined, tmp_path / "refined.py")
    loaded = ir.load_module(path)
    assert ir.verify_module(loaded, expected_stage="imported", expected_dialect="high_level") is loaded
    assert loaded.node_map["rows"].type.shape[0] == ir.DimVar("tokens", 2, 16)
    assert loaded.semantic_hash == refined.semantic_hash
    assert refine_shape_bucket(loaded, bucket="small") is loaded

    evaluator = TorchEvaluator(DictWeightResolver({}))
    tile = torch.arange(3, dtype=torch.float32).reshape(1, 3)
    for count in (2, 7, 16):
        rows = torch.arange(count, dtype=torch.float32).reshape(count, 1)
        broadcast, tile_output = evaluator.run(loaded, {"rows": rows, "tile": tile})
        torch.testing.assert_close(broadcast, rows.repeat(1, 3), rtol=0, atol=0)
        torch.testing.assert_close(tile_output, tile, rtol=0, atol=0)


@pytest.mark.parametrize(("bucket", "expected_tokens", "expected_symbols"), [
    ("small", ir.DimVar("tokens", 2, 16), ("num_seqs", "tokens")),
    ("decode", ir.DimConst(1), ()),
])
def test_refinement_rewrites_dimension_and_logical_attributes(declaration, tmp_path, bucket,
                                                              expected_tokens, expected_symbols):
    class ShapeScalars(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 2048)
            num_seqs = ir.DimVar("num_seqs", 1, 64)
            single_token = ir.DimCompare(tokens, 1, ir.DimCompareOp.EQUAL)
            predicate = single_token & ~ir.DimCompare(num_seqs, 2, ir.DimCompareOp.EQUAL)
            count = ir.F.shapes.dim_as_tensor(ir.tensor_type("int64", ()), tokens, name="count")
            compare = ir.F.shapes.dim_as_tensor(ir.tensor_type("bool", ()), single_token, name="compare")
            nested = ir.F.shapes.dim_as_tensor(ir.tensor_type("bool", ()), predicate, name="nested")
            self.function("main", (), (count, compare, nested))

    source = ShapeScalars(dialect="high_level", stage="imported", entry="main",
                          metadata={"shape_bucket": declaration}).build()
    assert module_dimension_symbols(source) == ("num_seqs", "tokens")
    refined = refine_shape_bucket(source, bucket=bucket)
    assert module_dimension_symbols(refined) == expected_symbols
    loaded = ir.load_module(ir.emit_module(refined, tmp_path / "shape_scalars.py"))
    ir.verify_module(loaded, expected_stage="imported", expected_dialect="high_level")
    assert loaded.semantic_hash == refined.semantic_hash
    assert loaded.node_map["count"].type == source.node_map["count"].type
    assert loaded.node_map["count"].attrs["expression"] == expected_tokens
    if bucket == "decode":
        assert loaded.node_map["compare"].attrs["expression"] == ir.BoolConst(True)
        assert loaded.node_map["nested"].attrs["expression"] == ir.BoolConst(True)
    else:
        expected_compare = ir.DimCompare(expected_tokens, 1, ir.DimCompareOp.EQUAL)
        assert loaded.node_map["compare"].attrs["expression"] == expected_compare
        assert loaded.node_map["nested"].attrs["expression"] == (
            expected_compare & ~ir.DimCompare(ir.DimVar("num_seqs", 1, 8), 2, ir.DimCompareOp.EQUAL))


def test_compile_cli_selects_v2_interval_by_index(declaration, tmp_path):
    source = _broadcast_module({**declaration, "bucket": "decode", "cost_point_policy": "upper"})
    checkpoint = ir.emit_module(source, tmp_path / "imported.py")
    output = tmp_path / "compile"
    _cli("compile", "--input", checkpoint, "--target", "nvidia-sm90", "--shape-bucket-segment", "1",
         "--stop-after", "bind-shape-buckets", "--output", output)
    path = output / "ir" / "final.py"
    _cli("verify", path, "--expect-stage", "shape_buckets_bound", "--expect-dialect", "high_level")
    compiled = ir.load_module(path)
    assert compiled.node_map["rows"].type.shape[0] == ir.DimVar("tokens", 2, 16)
    assert compiled.metadata["shape_bucket_binding"]["bucket_id"] == "small"
    assert compiled.metadata["shape_bucket_binding"]["cost_bindings"]["tokens"] == 16
