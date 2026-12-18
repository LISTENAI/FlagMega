# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import EvaluationError
from flagmega.ir.functional import construction_scope
from flagmega.evaluator import (
    DictWeightResolver,
    TorchEvaluator,
    inspect_evaluation_support,
)


def _call_module():
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("float32", [2])
    callee_arg = builder.var("callee_arg", value_type, id="callee_arg")
    callee_result = builder.call("math.silu", [callee_arg], value_type, id="callee_result")
    builder.function("layer", [callee_arg], [callee_result])
    main_arg = builder.var("main_arg", value_type, id="main_arg")
    main_result = builder.call(
        "builtin.call",
        [main_arg],
        value_type,
        id="main_result",
        attrs={"callee": "layer"},
    )
    builder.function("main", [main_arg], [main_result])
    return builder.build(entry="main")


def _unsupported_tir_module():
    builder = fm.IRBuilder(dialect="tir", stage="tir-lowered")
    value_type = fm.tensor_type("float32", [2])
    source = builder.var("source", value_type, id="source")
    output = builder.call(
        "tir.kernel",
        [source],
        value_type,
        id="kernel",
        attrs={
            "semantic_op": "math.silu",
            "candidate": "unit_test",
            "parameters": {},
            "facts": {},
            "semantic_attrs": {},
        },
    )
    builder.function("main", [source], [output])
    return builder.build(entry="main")


def test_completeness_distinguishes_op_handler_from_visitor_call_dispatch():
    module = _call_module()
    support = inspect_evaluation_support(module)
    assert support.is_complete
    assert support.visitor_handled_ops == ("builtin.call", )
    assert {"builtin.var", "math.silu"}.issubset(support.supported_ops)

    value = torch.tensor([1.0, -1.0])
    output = TorchEvaluator(DictWeightResolver({})).run(module, {"main_arg": value})[0]
    torch.testing.assert_close(output, torch.nn.functional.silu(value))


def test_missing_live_handler_is_reported_before_execution():
    module = _unsupported_tir_module()
    support = inspect_evaluation_support(module)
    assert not support.is_complete
    assert support.gaps[0].node_id == "kernel"
    assert support.gaps[0].op == "tir.kernel"

    with pytest.raises(EvaluationError, match="kernel:tir.kernel"):
        TorchEvaluator(DictWeightResolver({})).run(
            module,
            {"source": torch.ones(2)},
        )


def test_q6_k_prepare_provider_preserves_codes_and_scale_layout():
    value = torch.zeros((1, 512), dtype=torch.float32)
    value[0, :6] = torch.tensor([127.0, -127.0, 63.5, -63.5, 0.5, -0.5])
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    source = builder.var("source", fm.tensor_type("float32", [1, 512]), id="source")
    with construction_scope(builder):
        prepared = fm.F.math.q6_k_q8_1_prepare(source, k=512)
    builder.function("main", (source,), (prepared,))
    module = builder.build(entry="main")

    assert inspect_evaluation_support(module).is_complete
    result = TorchEvaluator(DictWeightResolver({})).run(module, {"source": value})[0]
    expected_codes = torch.zeros((1, 512), dtype=torch.int8)
    expected_codes[0, :6] = torch.tensor([127, -127, 64, -64, 1, -1], dtype=torch.int8)
    expected_scales = torch.zeros((1, 16), dtype=torch.float32)
    expected_scales[0, 0] = 1.0
    assert result.dtype == torch.uint8
    torch.testing.assert_close(result[:, :512].view(torch.int8), expected_codes)
    torch.testing.assert_close(result[:, 512:].view(torch.float32), expected_scales)
