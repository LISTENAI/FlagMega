# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The sequence ABI binds static views and dynamic pools without patching live launches."""

from types import SimpleNamespace

import pytest
import torch

from flagmega.abi.package.launch_attestation import launch_identity
from flagmega.abi.programs.sequence_launch import SequenceLaunchPlan
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.core.prepared import PreparedKernel, ResourceContract
from flagmega.runtime.programs.program_arguments import BoundProgram, project_arguments


def _package():
    package = {
        "signature_arguments": ["state", "scratch", "out", "readonly", "rank"],
        "runtime_binding": {"arguments": [
            {"name": "state", "buffer": "history", "role": "parameter"},
            {"name": "out", "buffer": "logits", "role": "result"},
        ]},
        "dynamic_argument_indices": [2, 0],
        "pool_arguments": {"scratch": "workspace", "readonly": "rdata", "rank": "qsa_rank_workspace"},
        "kernels": [{
            "calls": ["step"], "entry_symbol": "dispatch",
            "argument_bindings": [
                {"kind": "argument", "source": 3},
                {"kind": "pointer", "source": 1, "byte_offset": 512, "dtype": "bfloat16"},
                {"kind": "immediate", "value": 123},
                {"kind": "argument", "source": 4},
                {"kind": "argument", "source": 0},
            ],
        }],
    }
    package["sequence_launch_plan"] = SequenceLaunchPlan.derive(package).to_data()
    return package


def test_independent_launches_preserve_views_constants_and_dynamic_bindings():
    package = _package()
    plan = SequenceLaunchPlan.verified(package)
    assert {r.buffer: r.dynamic_position for r in plan.roots if r.dynamic_position is not None} == {
        "logits": 0, "history": 1,
    }
    roots = [torch.zeros(4), torch.zeros(576, dtype=torch.uint8), torch.zeros(4), torch.zeros(4), torch.zeros(8)]
    bindings = package["kernels"][0]["argument_bindings"]
    args = project_arguments(bindings, roots)
    compiled = SimpleNamespace(name="test", metadata=SimpleNamespace(), run=lambda: None)
    prepared = PreparedKernel(compiled, args, (3, 4), grid=(1,), contract=ResourceContract(4, 1))
    first = BoundProgram(prepared, bindings, (3, 4), (2, 0), static_roots={4: roots[4]})
    lane = {1: roots[1].clone(), 4: roots[4].clone()}
    second = first.for_sequence(plan.entries[0], lane)
    assert second.prepared.compiled_kernel is compiled
    assert second.prepared is not first.prepared
    assert first.prepared._arguments[1].data_ptr() == roots[1].data_ptr() + 512
    other = second.prepared._arguments
    assert other[1].data_ptr() == lane[1].data_ptr() + 512
    assert other[1].shape == (32,) and other[1].dtype == torch.bfloat16
    assert other[0] is roots[3] and other[2] == 123
    launches = []
    first.prepared.launch = lambda *a, **kw: launches.append(a)
    second.prepared.launch = lambda *a, **kw: launches.append(a)
    second.launch_sequence(roots[2], roots[0], stream=1)
    first.launch_sequence(roots[2], roots[0], stream=1)
    assert launches[0][0] is lane[4] and launches[1][0] is roots[4]
    assert launches[0][1] is launches[1][1] is roots[0]
    with pytest.raises(RuntimeContractError):
        prepared.with_static_arguments({3: lane[4]})
    with pytest.raises(RuntimeContractError):
        first.for_sequence(plan.entries[0], {1: roots[1][:128], 4: lane[4]})


@pytest.mark.parametrize("fault", ["missing", "role", "pointer", "symbol", "order", "duplicate", "source"])
def test_sequence_plan_is_attested_and_checked_against_launches(fault):
    package = _package()
    before = launch_identity(package, "test")
    plan = package["sequence_launch_plan"]
    if fault == "missing":
        del package["sequence_launch_plan"]
    elif fault == "role":
        plan["roots"][1]["role"] = "readonly"
    elif fault == "pointer":
        plan["entries"][0]["views"][0]["byte_offset"] += 2
    elif fault == "symbol":
        plan["entries"][0]["symbol"] = "other"
    elif fault == "order":
        package["dynamic_argument_indices"].reverse()
    elif fault == "duplicate":
        package["dynamic_argument_indices"] = [0, 0]
    else:
        package["kernels"][0]["argument_bindings"][0]["source"] = -1
    assert launch_identity(package, "test") != before
    with pytest.raises(ArtifactError):
        SequenceLaunchPlan.verified(package)


def test_native_sequence_binding_survives_launch_failure():
    from flagmega.runtime.backends.triton.mr100_adapters.common import _CudaBuffer
    from flagmega.runtime.backends.triton.mr100_adapters.sequence import NativeSequencePeer, SequenceKind

    class Probe(NativeSequencePeer):
        sequence_kind = SequenceKind.QSA

        def __init__(self, wrapped, adapter, op):
            self._wrapped, self._adapter, self._op = wrapped, adapter, op

        def launch(self, *args, stream):
            seen.append(self._adapter._static[1].ptr)
            assert adapter._static[1].ptr == first.data_ptr()
            if stream == 2:
                raise RuntimeError("launch failed")

    first = torch.zeros(64)
    other = first.clone()
    original = _CudaBuffer(first.data_ptr(), first.nbytes, "float32", first.device, first)
    adapter = SimpleNamespace(_static={1: original})
    seen = []
    peer = Probe(SimpleNamespace(for_sequence=lambda entry, pools: None), adapter, "test")
    entry = SequenceLaunchPlan.verified(_package()).entries[0]
    second = peer.for_sequence(entry, {1: other})
    with pytest.raises(RuntimeError, match="launch failed"):
        second.launch_sequence(stream=2)
    peer.launch_sequence(stream=1)
    assert seen == [other.data_ptr(), first.data_ptr()]
    assert adapter._static[1] is original
    with pytest.raises(RuntimeError, match="allocation"):
        peer.for_sequence(entry, {1: other[:32]})
