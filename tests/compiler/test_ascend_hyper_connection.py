# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify Ascend HC formation, package structure and device numerics."""

import json
import subprocess
import sys
from types import SimpleNamespace
import pytest

from flagmega import ir
from flagmega.importer.models.qwen4_moe.decoder import hyper_inject


TARGET = "ascend-910"
TOPOLOGY = "ascend-910c-24aic"


def _cli(*args):
    result = subprocess.run([sys.executable, "-m", "flagmega", *map(str, args), "--json"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def _injection_module():
    class Injection(ir.Module):
        def forward(self):
            streams = self.input("streams", ir.tensor_type("float32", (1, 8192)))
            value = self.input("value", ir.tensor_type("float32", (1, 2048)))
            gate = self.input("gate", ir.tensor_type("float32", (1, 4)))
            result = hyper_inject(streams, value, gate, SimpleNamespace(hc_count=4, hidden_size=2048))
            self.function("main", (streams, value, gate), (result,))

    return Injection(dialect="high_level", stage="dense_routing_formed", entry="main").build()


def test_ascend_forms_hyper_inject(tmp_path):
    source = ir.emit_module(_injection_module(), tmp_path / "source.py")
    formed = tmp_path / "formed.py"
    _cli("verify", source, "--expect-stage", "dense_routing_formed", "--expect-dialect", "high_level")
    _cli("stage", "form-hyper-inject", "--target", TARGET, "--input", source, "--output", formed)
    _cli("verify", formed, "--expect-stage", "hyper_inject_formed", "--expect-dialect", "high_level")
    ops = {node.op for node in ir.load_module(formed).nodes}
    assert "nn.hyper_inject" in ops
    assert not {"tensors.concat", "math.mul", "math.add"} & ops
    artifact = tmp_path / "artifact"
    _cli("resume", "--target", TARGET, "--topology", TOPOLOGY, "--input", formed, "--emit-executable", "--output", artifact,
         "--dump-stages", "none")
    verified = _cli("artifact", "verify", artifact)["artifact"]
    launch, = verified["codegen"]["kernels"]
    assert launch["grid"][0] == 48
    analysis = _cli("analyze", "--artifact", artifact, "--pack", "kernel-v1")
    assert not {"kernel/concat", "kernel/standalone-elementwise"} & {
        finding["rule"] for finding in analysis["analysis"]["findings"]
    }


@pytest.mark.parametrize(("target_name", "expected"), [(TARGET, "sharded_view"), ("nvidia-sm90", "boxing")])
def test_stream_parameter_reshard_regroups_unit_block_axes(target_name, expected):
    from flagmega.passes.distributed.materialize.realization import (
        DistributedReshardRealization,
        DistributedReshardRealizationContext,
        DistributedReshardSourceKind,
        DistributedReshardUsageKind,
    )
    from flagmega.targets import get_target

    tensor = ir.tensor_type("float32", (1, 8192))
    policies = (ir.SBP.broadcast(),) * 2
    source = ir.DistributedType(tensor, policies, ir.Placement((1, 1), "yx", "bb"))
    destination = ir.DistributedType(tensor, policies, ir.Placement((1,), "a", "b"))
    context = DistributedReshardRealizationContext(source, destination, DistributedReshardSourceKind.FUNCTION_PARAMETER,
                                                   DistributedReshardUsageKind.INTERNAL)
    policy = get_target(target_name).distributed_reshard_realization_policy()
    assert policy.classify(context) is DistributedReshardRealization(expected)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens,count,width", [(1, 4, 2048), (4, 3, 2048)])
def test_c220_hyper_connection_device_parity(tmp_path, tokens, count, width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Ascend c220 device required")
    from flagmega.runtime import load

    packed = count * width
    rank = 256
    task = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary"}

    class HyperConnection(ir.Module):
        def forward(self):
            f = ir.F
            streams = self.input("streams", ir.tensor_type("float32", (tokens, packed)))
            weight = self.input("affine", ir.tensor_type("bfloat16", (packed,)))
            down = self.input("down", ir.tensor_type("float32", (tokens, rank + count)))
            up = self.input("up", ir.tensor_type("float32", (tokens, packed)))
            norm = f.nn.hc_pre_norm(streams, None, weight, hc_count=count, epsilon=1e-6, weight_bias=1.0,
                                    metadata=task)
            head, gate = f.tensors.get_items(f.nn.hc_pre_down_gate(down, up_rank=rank), 0, 1)
            value = f.nn.hc_pre_collapse(norm, up, hc_count=count, stream_scale=1 / count, metadata=task)
            result = f.nn.hyper_inject(streams, value, gate)
            self.function("main", (streams, weight, down, up), (norm, head, gate, value, result))

    module = HyperConnection(dialect="high_level", stage="hc_pre_formed", entry="main").build()
    source = ir.emit_module(module, tmp_path / "source.py")
    artifact = tmp_path / "artifact"
    _cli("verify", source, "--expect-stage", "hc_pre_formed", "--expect-dialect", "high_level")
    _cli("resume", "--target", TARGET, "--topology", TOPOLOGY, "--input", source, "--emit-executable", "--output", artifact,
         "--dump-stages", "none")
    _cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    verified = _cli("artifact", "verify", artifact)["artifact"]
    assert [entry["grid"][0] for entry in verified["codegen"]["kernels"]] == [
        tokens * count, 1, min(48, tokens * width // 128), 48,
    ]

    rng = torch.Generator().manual_seed(485)
    streams = torch.randn((tokens, packed), generator=rng)
    weight = torch.randn((packed,), generator=rng).bfloat16()
    down = torch.randn((tokens, rank + count), generator=rng)
    up = torch.randn((tokens, packed), generator=rng)
    x = streams.reshape(tokens, count, width)
    norm = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (
        weight.float().reshape(1, count, width) + 1.0
    )
    head = torch.nn.functional.silu(down[:, :rank] * 0.25)
    gates = 2 * torch.sigmoid(down[:, rank:] * 0.25)
    mixed = (norm * torch.sigmoid(up).reshape_as(norm)).sum(1) * (1 / count)
    result = streams + (mixed[:, None, :] * gates[:, :, None]).reshape_as(streams)
    expected = (norm.reshape_as(streams), head, gates, mixed, result)

    device = "npu:0"
    inputs = [value.to(device) for value in (streams, weight, down, up)]
    outputs = [torch.empty_like(value, device=device, memory_format=torch.contiguous_format) for value in expected]
    runtime = load(artifact, device=device)
    try:
        entry = next(fn for fn in verified["abi"]["functions"] if fn["name"] == "main")
        parameters = {record["node"]: value for record, value in zip(entry["parameters"], inputs, strict=True)}
        results = iter(outputs)
        args = [next(results) if spec["role"] == "result" else parameters[spec["value"]]
                for spec in runtime.external_arguments]
        runtime.prepare(*args)
        runtime.run_into(*args)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            runtime.run_into(*args)
        graph.replay()
        torch.npu.synchronize()
        for actual, reference in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual.cpu(), reference, atol=1e-5, rtol=0)
    finally:
        runtime.close()
