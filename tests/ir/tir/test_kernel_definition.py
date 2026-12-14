# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from flagmega import ir as fm
from flagmega.cli import main
from flagmega.errors import CheckpointError, IRSchemaError, IRVerificationError


def _definition():
    tensor = fm.tensor_type("float32", (16, ))
    return fm.T.kernel_definition(
        "silu", "triton", (
            fm.T.prim_parameter("source", tensor),
            fm.T.prim_parameter("result", tensor, fm.PrimParameterRole.OUTPUT),
        ),
        fm.T.kernel_dispatch("math.silu", arguments=("source", ), outputs=("result", ), reads=("source", ),
                             writes=("result", )),
        fm.T.return_((fm.T.return_binding(fm.T.value_ref("result", tensor), "result"), )))


def _checkpoint_module():
    builder = fm.IRBuilder(dialect="tir", stage="lowered_tir")
    value = builder.var("value", fm.tensor_type("float32", (16, )))
    builder.function("main", (value,), (value,))
    builder.kernel_definition(_definition())
    return builder.build(entry="main")


def _write_data_checkpoint(checkpoint, data):
    checkpoint.write_text(
        "from flagmega import ir\n"
        f"FLAGMEGA_IR_VERSION = {data['ir_version']!r}\n"
        f"DIALECT = {data['dialect']!r}\n"
        f"STAGE = {data['stage']!r}\n"
        f"MODULE = ir.IRModule.from_data({data!r})\n",
        encoding="utf-8",
    )


def test_verify_rejects_retired_gdn_request_metadata(tmp_path, capsys):
    key = "r004_native_model_request"
    module = _checkpoint_module()
    with pytest.raises(IRVerificationError, match=key):
        fm.verify_module(replace(module, metadata={key: None}))

    data = module.to_data()
    data["metadata"][key] = None
    checkpoint = tmp_path / "final.py"
    _write_data_checkpoint(checkpoint, data)
    with pytest.raises(IRVerificationError, match=key):
        fm.load_module(checkpoint)
    assert main(["verify", str(checkpoint), "--json"]) == 10
    assert key in json.loads(capsys.readouterr().out)["error"]["message"]


@pytest.mark.parametrize("nested", [True, False], ids=["semantic_attrs", "dispatch_field"])
def test_load_rejects_retired_gdn_phase_plan(tmp_path, capsys, nested):
    data = _checkpoint_module().to_data()
    dispatch = data["kernel_definitions"][0]["dispatch"]
    attrs = dispatch["semantic_attrs"] if nested else dispatch
    attrs["phase_plan"] = {"schema": "flagmega.r004-gdn-phase-plan/v1"}
    checkpoint = tmp_path / "final.py"
    _write_data_checkpoint(checkpoint, data)
    with pytest.raises(CheckpointError, match="KernelDispatch.*phase_plan"):
        fm.load_module(checkpoint)
    assert main(["verify", str(checkpoint), "--json"]) == 10
    assert "phase_plan" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_kernel_dispatch_rejects_retired_gdn_phase_plan_in_python_ir():
    with pytest.raises(IRSchemaError, match="phase_plan"):
        replace(_definition().dispatch, semantic_attrs={"phase_plan": {}})


def test_kernel_contract_is_not_a_function_or_region():
    definition = _definition()
    assert not isinstance(definition, fm.PrimFunction)
    assert "body" not in definition.to_data()
    assert fm.tir_from_data(definition.to_data()) == definition
    body = fm.T.sequential((fm.T.pipeline_stage("stage", definition.dispatch), ))
    region = fm.T.producer_consumer_region(body, body)
    with pytest.raises(IRSchemaError, match="exactly one KernelDispatch"):
        replace(definition, dispatch=region)


@pytest.mark.parametrize("key", ["calling_convention", "noinline"])
def test_kernel_contract_cannot_own_a_function_calling_convention(key):
    with pytest.raises(IRSchemaError, match="calling convention"):
        replace(_definition(), attrs={key: True})


def test_kernel_signature_preserves_parameter_order_and_return_storage_validation():
    definition = _definition()
    with pytest.raises(IRSchemaError, match="ordered inputs"):
        replace(definition, parameters=tuple(reversed(definition.parameters)))
    with pytest.raises(IRSchemaError, match="not an input/output"):
        replace(
            definition, results=fm.T.return_((fm.T.return_binding(
                fm.T.value_ref("result", definition.parameters[1].type),
                "missing",
            ), )))


def test_kernel_invoke_has_actual_buffer_effects_but_no_memory_pool_frame():
    invoke = fm.T.kernel_invoke("op", "silu", arguments=(fm.T.prim_call_binding("source", "x"), ),
                                results=(fm.T.prim_call_binding("result", "y"), ), reads=("x", ), writes=("y", ))
    assert not isinstance(invoke, fm.PrimFunctionCall)
    assert fm.tir_from_data(invoke.to_data()) == invoke
    assert "callee" not in invoke.to_data()
    assert "memory_pools" not in invoke.to_data()
    with pytest.raises(TypeError, match="memory_pools"):
        replace(invoke, memory_pools=(fm.T.memory_pool_frame("workspace", None, 0, 32), ))
    with pytest.raises(IRSchemaError, match="effects must reference"):
        replace(invoke, writes=("unbound", ))
