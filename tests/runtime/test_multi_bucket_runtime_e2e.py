# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from flagmega.errors import RuntimeContractError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.runtime import MultiBucketCallGraphRuntime, load
from tests.artifacts.test_multi_bucket_artifact_v3 import compiled_buckets, multi_bucket_artifact  # noqa: F401
from tests.runtime.test_dynamic_shape_triton_e2e import HIDDEN


def test_multi_bucket_cpu_dispatch_contract(multi_bucket_artifact):
    artifact, _, _ = multi_bucket_artifact
    with load(artifact) as runtime:
        assert isinstance(runtime, MultiBucketCallGraphRuntime)
        assert runtime.bucket_ids == ("decode", "small", "medium")
        for size, bucket in [(1, "decode"), (2, "small"), (16, "small"), (17, "medium"), (64, "medium")]:
            assert runtime.bucket_for_inputs(torch.arange(size, dtype=torch.int64)) == bucket
        with pytest.raises(RuntimeContractError, match="outside"):
            runtime.bucket_for_inputs(torch.arange(65, dtype=torch.int64))
        with pytest.raises(RuntimeContractError, match="conflicting"):
            runtime.run_into(torch.arange(5), torch.empty((4, HIDDEN), dtype=torch.bfloat16))


def test_eager_bucket_prepares_raw_arguments_when_it_also_stages_host_state():
    events = []
    child = SimpleNamespace(
        prepared=False,
        _prepare_external=lambda args: events.append(("prepare", args)),
        _launch_external_eager=lambda args: events.append(("launch", args)),
    )
    descriptor = {"id": "prefill", "ranges": {"tokens": [17, 2048]}, "execution_mode": "eager_dynamic"}
    runtime = MultiBucketCallGraphRuntime(
        None, {"buckets": [descriptor]}, None, {"arguments": [], "dim_bounds": {}},
        [(SimpleNamespace(id="prefill", index=1), child)],
    )
    runtime._mark_loaded("cpu")
    arguments = (object(), object(), object())
    runtime._submit("prefill", arguments, cuda_graph=False)
    assert events == [("prepare", arguments), ("launch", arguments)]


@pytest.mark.gpu
def test_multi_bucket_rtx_5060_ti(multi_bucket_artifact):
    if not torch.cuda.is_available():
        pytest.skip("Requires NVIDIA GeForce RTX 5060 Ti (SM120)")
    if torch.cuda.get_device_capability(0) != (12, 0) or "RTX 5060 Ti" not in torch.cuda.get_device_name(0):
        pytest.skip("Acceptance hardware is the RTX 5060 Ti on cuda:0")

    artifact, module, weights = multi_bucket_artifact
    reference = TorchEvaluator(DictWeightResolver(weights))

    def check(ids, actual):
        expected, = reference.run(module, {"input_ids": ids.cpu()})
        assert actual.shape == (ids.numel(), HIDDEN)
        assert actual.untyped_storage().nbytes() == ids.numel() * HIDDEN * 2
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.cpu(), expected, atol=0.03125, rtol=0.015625)

    with load(artifact, device="cuda:0") as runtime:
        assert runtime.shared_rdata_nbytes == runtime.manifest["shared_readonly"]["segment_nbytes"]
        assert runtime.shared_workspace_nbytes == max(b["workspace_nbytes"] for b in runtime.manifest["buckets"])
        children = [runtime.bucket_runtime(bucket) for bucket in runtime.bucket_ids]
        readonly = [child.memory_pool("rdata") for child in children]
        assert len({tensor.data_ptr() for tensor in readonly}) == 1
        assert {tensor.untyped_storage().nbytes() for tensor in readonly} == {runtime.shared_rdata_nbytes}
        workspaces = [
            runtime.bucket_runtime(bucket["id"]).memory_pool(pool)
            for bucket in runtime.manifest["buckets"] for pool in bucket["workspace_pools"]
        ]
        assert len({tensor.untyped_storage().data_ptr() for tensor in workspaces}) == 1
        assert {tensor.untyped_storage().nbytes() for tensor in workspaces} == {runtime.shared_workspace_nbytes}

        ids = torch.tensor([7], device="cuda:0", dtype=torch.int64)
        decoded = torch.empty((1, HIDDEN), device="cuda:0", dtype=torch.bfloat16)
        decode = children[0]
        for _ in range(2):
            runtime.run_into(ids, decoded)
            assert runtime.last_bucket_id == "decode"
            check(ids, decoded)
        assert decode.captured_graph_count == 1
        assert decode.graph_replay_count == 1

        for bucket_id, sizes in (("small", (5, 13)), ("medium", (33, 64))):
            child = runtime.bucket_runtime(bucket_id)
            cache_entries = None
            for count in sizes:
                ids = torch.arange(count, device="cuda:0", dtype=torch.int64)
                output, = runtime.run(ids)
                assert runtime.last_bucket_id == bucket_id
                check(ids, output)
                current = tuple(tuple(kernel.device_caches[0][0]) for kernel in child.kernels)
                assert all(len(entries) == 1 for entries in current)
                if cache_entries is not None:
                    assert cache_entries == current
                cache_entries = current
            assert child.prepare_count == 1
            assert child.captured_graph_count == 0

        with pytest.raises(RuntimeContractError, match="tokens.*65.*outside"):
            runtime.run(torch.arange(65, device="cuda:0", dtype=torch.int64))
