# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.contracts.target import ModuleProfile
from flagmega.codegen.cpp import renderer
from flagmega.codegen.cpp.package import cpp_runtime_metadata
from flagmega.abi.native.program_abi import identity
from flagmega.codegen.cpp.program_profile import MODE as CPP_PROGRAM_PROFILE
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import (
    continuous_stream as continuous_iq4_stream,
    dispatch as iq4_q8_dispatch,
    projection as iq4_q8_renderer,
    transport as iq4_q8_transport_renderer,
)
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, CodegenError
from flagmega.options import CompileOptions
from flagmega.runtime.programs.cpp_programs import verified_cpp_programs
from flagmega.targets.iluvatar.bi_v150.target import IluvatarBiV150Target
from tests.codegen.test_iq4_xs_q8_1_mlp_down_renderer import binding
from tests.compiler.test_structured_execution_programs import mixed_calls_module


def test_cpp_config_and_package_read_environment_per_call(monkeypatch):
    from flagmega.codegen.cpp import CppCodegenConfig

    knobs = {
        "BLOCK_THREADS": "128", "TILED_DEPTH": "4", "SME": "0", "SME_SLOTS": "6",
        "SME_PAD": "16", "QKV_TILED": "1", "QKV_HOIST": "1", "QKV_PAIR": "0",
        "NARROW_LOADS": "1",
    }
    for name in knobs:
        monkeypatch.delenv(f"FLAGMEGA_CPP_{name}", raising=False)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value_type = ir.tensor_type("bfloat16", (1, 128))
    x = builder.var("x", value_type, id="x")
    output = builder.call("math.silu", (x,), value_type, id="output")
    builder.function("main", (x,), (output,))
    options = CompileOptions(target="iluvatar-bi-v150", codegen_backend="cpp")
    module = Compiler(options).compile(builder.build(entry="main")).module
    baseline = renderer.describe_cpp_package(module)
    for name, value in knobs.items():
        monkeypatch.setenv(f"FLAGMEGA_CPP_{name}", value)
    explicit = CppCodegenConfig.from_env_or_defaults()
    assert explicit == CppCodegenConfig(
        block_threads=128, tiled_depth=4, use_sme=False, sme_slots=6, sme_pad=16,
        qkv_tiled=True, qkv_hoist=True, qkv_pair=False, narrow_loads=True,
    )
    changed = renderer.describe_cpp_package(module)
    expected = {
        "block_threads": 128, "tiled_depth": 4, "sme": False, "sme_slots": 6, "sme_pad": 16,
        "qkv_tiled": True, "qkv_hoist": True, "qkv_pair": False, "run_load": "load_run_narrow",
    }
    assert {key: changed[key] for key in expected} == expected
    assert changed != baseline
    assert renderer.describe_cpp_package(module, config=CppCodegenConfig()) == baseline
    monkeypatch.setenv("FLAGMEGA_CPP_BLOCK_THREADS", "invalid")
    with pytest.raises(CodegenError, match="must be an integer"):
        renderer.describe_cpp_package(module)
    assert renderer.describe_cpp_package(module, config=explicit) == changed


@pytest.mark.parametrize("profile", [None, CPP_PROGRAM_PROFILE])
def test_serial_cpp_verifies_with_recorded_config(monkeypatch, tmp_path, profile):
    for name in tuple(os.environ):
        if name.startswith("FLAGMEGA_CPP_"):
            monkeypatch.delenv(name)

    module = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(mixed_calls_module()).module
    default = renderer.describe_cpp_package(module)
    assert {entry["block_threads"] for entry in default["cpp_programs"]["entries"]} == {128}
    package = renderer.render_cpp_source_package(
        module, tmp_path, config=renderer.CppCodegenConfig(block_threads=256), cpp_operator_profile=profile,
    )
    codegen = json.loads(json.dumps(cpp_runtime_metadata(package)))
    programs = codegen["cpp_programs"]
    assert {entry["block_threads"] for entry in programs["entries"]} == {256}
    assert verified_cpp_programs(codegen, module) == programs
    from flagmega.abi.package.launch_attestation import DIGEST_FIELD, launch_identity

    defaults = {"cpp_programs": default["cpp_programs"]}
    with pytest.raises(ArtifactError, match="manifest differs from authoritative typed TIR"):
        verified_cpp_programs(defaults, module)
    defaults[DIGEST_FIELD] = launch_identity(defaults, module.semantic_hash)
    assert verified_cpp_programs(defaults, module) == default["cpp_programs"]

    monkeypatch.setenv("FLAGMEGA_CPP_BLOCK_THREADS", "invalid")
    assert verified_cpp_programs(codegen, module) == programs

    programs["entries"][0]["block_threads"] = 128
    programs["plan_sha256"] = identity({key: value for key, value in programs.items() if key != "plan_sha256"})
    with pytest.raises(ArtifactError, match="manifest differs from authoritative typed TIR"):
        verified_cpp_programs(codegen, module)


@pytest.mark.parametrize("target_cls", [IluvatarBiV150Target])
def test_iluvatar_config_is_per_compile_and_explicit_config_wins(monkeypatch, target_cls):
    from flagmega.targets import IluvatarTargetConfig

    options = CompileOptions(target="iluvatar-bi-v150", codegen_backend="triton")
    compiler = Compiler(options)
    default = compiler.target.machine.config
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1,)), id="x")
    builder.function("main", (x,), (x,))
    module = builder.build(entry="main")

    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE_STAGES", "4")
    monkeypatch.setenv("FLAGMEGA_QKV_BLOCK_N", "16")
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "1")
    active = compiler.host.create_session(compiler.options, module).target
    assert active.machine.config == IluvatarTargetConfig(4, 16, True)
    assert active.codegen_backend == "triton"
    assert compiler.target.machine.config == default
    model = active.triton_implementation_model
    pipeline_id = "tir.qkv_parallel_linear.packed_gemv_async_smem_pipeline"
    pipeline = next(implementation for implementation in model.implementations if implementation.id == pipeline_id)
    assert pipeline.parameters["num_stages"] == 4
    assert pipeline.parameters["block_n"] == 16
    assert model.preferences["qkv_parallel_linear"][0] == pipeline_id
    explicit = target_cls(config=IluvatarTargetConfig(2, 64, False))
    assert explicit.for_profile(ModuleProfile.from_module(module)) is explicit
    assert explicit.machine.config == IluvatarTargetConfig(2, 64, False)
    supplied_model = target_cls(triton_implementation_model=explicit.triton_implementation_model)
    assert supplied_model.for_profile(ModuleProfile.from_module(module)) is supplied_model
    assert target_cls().for_profile(ModuleProfile.from_module(module)).machine.config == IluvatarTargetConfig(4, 16, True)


def test_import_ignores_invalid_transport_environment():
    probe = subprocess.run(
        [sys.executable, "-c", """
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import transport
from flagmega.errors import CodegenError
try:
    transport.Iq4TransportConfig.from_env_or_defaults()
except CodegenError as error:
    assert "TRANSPORT_STAGE" in str(error)
else:
    raise AssertionError("invalid stage was accepted")
"""],
        env={**os.environ, "TRANSPORT_STAGE": "99"}, capture_output=True, text=True,
    )
    assert probe.returncode == 0, probe.stderr


def test_explicit_transport_config_is_independent_of_environment(monkeypatch):
    transport = iq4_q8_transport_renderer
    explicit = transport.Iq4TransportConfig(stage=2, grid=72)
    family = explicit.family
    parameters = transport.parameters(family, config=explicit)
    implementations = transport.implementations(config=explicit)
    assert parameters["num_stages"] == 8
    assert parameters["transport_whole_row"]
    assert implementations[0].parameters == parameters

    monkeypatch.setenv("TRANSPORT_STAGE", "3")
    monkeypatch.setenv("ADDRESS_SINGLE", "1")
    monkeypatch.setenv("WARP_GRID", "36")
    monkeypatch.delenv("WARP_CAPACITY", raising=False)
    assert transport.parameters(family)["transfer_schema"].endswith("/t3")
    assert transport.parameters(family, config=explicit) == parameters
    assert transport.implementations(config=explicit) == implementations


def test_transport_t3_rejects_segmented_staging():
    with pytest.raises(CodegenError, match="Transport t3 requires a whole-row carrier"):
        iq4_q8_transport_renderer.Iq4TransportConfig(stage=3, single=0)


def _transport_call(implementation, n, k, *, rows=1):
    pipeline = implementation.transfer_pipeline
    inputs = [binding("q8", "uint8", (rows, k // 32, 36))]
    for formal in ("gate_weight", "up_weight"):
        inputs.extend((
            binding(formal, "uint8", (n, k // 256 * 136), "rdata"),
            binding(f"{formal}_scale", "float32", (n, k // 256), "rdata"),
        ))
    return dict(
        family=implementation.family, variant=implementation.variant, facts=dict(implementation.facts),
        parameters={**implementation.parameters, "task_mapping": implementation.parameters["persistent_row_protocol"]},
        semantic_attrs=dict(
            graph_schema=iq4_q8_renderer.GRAPH_SCHEMA, plan_hash=iq4_q8_renderer.PLAN_SHA256,
            numerical_profile="H003-N-v2", numerical_profile_hash=iq4_q8_renderer.NUMERICAL_SUBJECT_SHA256,
            native_interface=iq4_q8_renderer.NATIVE_INTERFACE, q8_abi=iq4_q8_renderer.Q8_ABI,
            logical_n=n, logical_k=k, padded_k=k, group_size=32, group_count=k // 32, record_bytes=36,
            source_dtype="bfloat16", source_version_key="value", activation="silu",
            weight_block_n=1, weight_block_k=256, gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS",
            output_data_type="bfloat16", output_lanes=(),
        ),
        execution_kind="local_shard", inputs=inputs, outputs=[binding("result", "bfloat16", (rows, n))],
        transfer_pipeline=dict(
            capacity=pipeline.capacity, producer_read_argument_indices=pipeline.producer_read_argument_indices,
            consumer_shared_workspace_indices=pipeline.consumer_shared_workspace_indices, auxiliary_consumer=None,
            channels=[dict(
                name=channel.name, source_argument_indices=channel.source_argument_indices,
                shared_workspace_indices=channel.shared_workspace_indices,
                source_alignment_bytes=channel.source_alignment_bytes,
            ) for channel in pipeline.channels],
        ),
        shared_workspaces=[dict(
            shape=[dim.fixed_value for dim in workspace.type.shape], dtype=workspace.type.dtype.value,
            matrix_compatible=workspace.matrix_compatible,
        ) for workspace in implementation.shared_workspaces],
    )


@pytest.mark.parametrize("stage", [2, 3])
def test_transport_dispatch_uses_candidate_config(monkeypatch, stage):
    transport = iq4_q8_transport_renderer
    for name in ("TRANSPORT_STAGE", "WARP_GRID", "WARP_CAPACITY"):
        monkeypatch.delenv(name, raising=False)
    assert transport.Iq4TransportConfig.from_env_or_defaults().stage == 1

    explicit = transport.Iq4TransportConfig(stage=stage, grid=72, single=1 if stage == 3 else 0)
    implementation, = transport.implementations(config=explicit)
    raw = json.loads(json.dumps(_transport_call(implementation, explicit.n, explicit.k)))

    iq4_q8_dispatch._dispatch_validate(raw)
    rendered = iq4_q8_dispatch._dispatch(raw)
    assert rendered["schema"] == iq4_q8_renderer.SCHEMA
    assert rendered["transfer_schema"] == explicit.schema
    assert rendered["grid"] == [72, 1, 1]
    assert rendered["num_stages"] == 8
    assert rendered["transport_whole_row"] is True

    if stage == 2:
        legacy_raw = {**raw, "parameters": {key: value for key, value in raw["parameters"].items()
                                            if key != transport.TRANSPORT_CONFIG_KEY}}
        monkeypatch.setenv("TRANSPORT_STAGE", "2")
        monkeypatch.setenv("WARP_GRID", "72")
        iq4_q8_dispatch._dispatch_validate(legacy_raw)
        assert iq4_q8_dispatch._dispatch(legacy_raw) == rendered
    else:
        multirow = _transport_call(implementation, explicit.n, explicit.k, rows=2)
        with pytest.raises(CodegenError, match="requires one token row"):
            iq4_q8_dispatch._dispatch_validate(multirow)

    monkeypatch.setenv("TRANSPORT_STAGE", "invalid")
    raw["parameters"]["num_stages"] = 17
    with pytest.raises(CodegenError, match="transport parameter mismatch num_stages"):
        iq4_q8_dispatch._dispatch(raw)


@pytest.mark.parametrize("render", [iq4_q8_transport_renderer.validate_raw, iq4_q8_transport_renderer.materialize])
def test_transport_t3_rejects_segmented_staging_in_recorded_config(render):
    transport = iq4_q8_transport_renderer
    config = transport.Iq4TransportConfig(stage=2, grid=72, single=0)
    implementation, = transport.implementations(config=config)
    raw = _transport_call(implementation, config.n, config.k)
    raw["variant"] = "r006_glu_transport_t3"
    raw["parameters"]["transfer_schema"] = "flagmega.iq4-q8-transport-fix/t3"
    raw["parameters"][transport.TRANSPORT_CONFIG_KEY]["stage"] = 3

    with pytest.raises(CodegenError, match="Transport t3 requires a whole-row carrier"):
        render(raw)


def test_continuous_stream_uses_one_config_across_layers(monkeypatch):
    stream = continuous_iq4_stream
    config = stream.ContinuousIq4StreamConfig(cross_layers=2, cross_layerwise=True, down_pair_pack=True)
    monkeypatch.setenv("CROSS_LAYERS", "1")
    monkeypatch.setenv("DOWN_PAIR_PACK", "0")
    seen = []

    def fuse_single(module, part, *, config):
        seen.append(config)
        return {**part, "continuous_stream_contract": {"down_pair_pack": config.down_pair_pack}}

    monkeypatch.setattr(stream, "fuse_single", fuse_single)
    result = stream.fuse_programs(None, {"programs": [{}] * 8, "kernels": [{}] * 8}, config=config)
    assert len(seen) == 2 and all(item is config for item in seen)
    assert result["continuous_stream_contract"] == {"down_pair_pack": True}
    assert stream.ContinuousIq4StreamConfig.from_env_or_defaults().down_pair_pack is False
