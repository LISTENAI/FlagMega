# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import pytest

from flagmega.serving import backend as serving
from flagmega.serving.backend import ArtifactBackend, _bind_pcie_local_cpu_affinity, _parse_cpulist
from flagmega.serving.sampling import SamplingConfig


def test_eager_abi_warmup_reset_append_sample_rewind_and_close(torch_model):
    backend = ArtifactBackend(torch_model, cuda_graph=False)
    assert backend.length == backend.state.sequence_length == 0
    assert not backend.state.kv_caches.count_nonzero()
    assert torch_model.prepares == 1
    with pytest.raises(ValueError, match="logits"):
        backend.sample()
    backend.append(3)
    assert backend.sample() == 4
    backend.append(5)
    assert backend.sample() == 7
    assert backend.length == backend.state.sequence_length == 2
    backend.rewind(1)
    with pytest.raises(ValueError, match="logits"):
        backend.sample()
    backend.append(2)
    assert backend.sample() == 4
    backend.reset()
    assert not backend.state.kv_caches.count_nonzero()
    assert backend.info()["prefill"] == "compiled_token_scan"
    backend.close()
    backend.close()
    assert torch_model.closed
    with pytest.raises(ValueError, match="closed"):
        backend.append(1)


def test_capacity_and_token_bounds_are_checked_before_execution(torch_model):
    backend = ArtifactBackend(torch_model, cuda_graph=False, warmups=0)
    for token in (-1, 16, True):
        with pytest.raises(ValueError, match="Token ID"):
            backend.append(token)
    for _ in range(backend.capacity):
        backend.append(1)
    with pytest.raises(ValueError, match="capacity"):
        backend.append(1)
    assert backend.state.sequence_length == backend.capacity


def test_dflash2_bundle_rejects_sampling_without_changing_the_greedy_configuration(torch_model):
    sampling = SamplingConfig(temperature=0.7)
    baseline = ArtifactBackend(torch_model, cuda_graph=False, sampling=sampling)
    assert baseline.sampling is sampling

    torch_model.manifest["speculative_decoding"] = {"method": "dflash2"}
    with pytest.raises(ValueError, match="requires temperature=0"):
        ArtifactBackend(torch_model, cuda_graph=False, sampling=sampling)

    backend = ArtifactBackend(torch_model, cuda_graph=False)
    with pytest.raises(ValueError, match="requires temperature=0"):
        backend.set_sampling(sampling)
    assert backend.sampling.temperature == 0


def test_layer_hidden_output_is_not_treated_as_vocabulary_logits(torch_model):
    torch_model.ir_module.metadata["vocab_size"] = 8
    with pytest.raises(ValueError, match="vocabulary logits"):
        ArtifactBackend(torch_model, cuda_graph=False)


@pytest.mark.parametrize(("text", "expected"), [
    (" 7 ", {7}),
    ("2-4, 7, 9", {2, 3, 4, 7, 9}),
    ("0-47,96-143\n", set(range(48)) | set(range(96, 144))),
    ("", set()),
])
def test_parse_cpulist(text, expected):
    assert _parse_cpulist(text) == expected


def test_parse_cpulist_rejects_reversed_range():
    with pytest.raises(ValueError, match="Invalid CPU range"):
        _parse_cpulist("4-2")


@pytest.fixture
def pcie_affinity(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    online = tmp_path / "devices/system/cpu/online"
    online.parent.mkdir(parents=True)
    online.write_text("0-7\n")
    local = tmp_path / "bus/pci/devices/0001:ab:02.0/local_cpulist"
    local.parent.mkdir(parents=True)
    local.write_text("0-3\n")
    calls = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, cpus)), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(pci_domain_id=1, pci_bus_id=0xab, pci_device_id=2))
    return torch.device("cuda:0"), online, local, calls


@pytest.mark.parametrize(("node_text", "expected"), [
    ("0", [0]), ("2", [2]), ("-1", []), (None, []), ("unknown", []),
])
def test_pcie_affinity_binds_gpu_local_cpus(pcie_affinity, monkeypatch, node_text, expected):
    device, online, local, calls = pcie_affinity
    if node_text is not None:
        local.with_name("numa_node").write_text(node_text)
    nodes = []
    monkeypatch.setattr(serving, "_bind_numa_memory", nodes.append)
    assert _bind_pcie_local_cpu_affinity(device, sysfs_root=online.parents[3])
    assert calls == [(0, {0, 1, 2, 3})]
    assert nodes == expected


@pytest.mark.parametrize("case", ["restricted", "all_local", "disjoint", "empty_online", "cpu", "missing_pci",
                                  "missing_online", "missing_local", "invalid_local", "missing_api"])
def test_pcie_affinity_skips_unavailable_or_unsuitable_binding(case, pcie_affinity, monkeypatch):
    import torch

    device, online, local, calls = pcie_affinity
    local.with_name("numa_node").write_text("0")
    monkeypatch.setattr(serving, "_bind_numa_memory", lambda node: pytest.fail("NUMA binding must be skipped"),
                        raising=False)
    if case == "restricted":
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 2})
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: pytest.fail("restricted affinity"))
    elif case == "all_local":
        local.write_text("0-7")
    elif case == "disjoint":
        local.write_text("8-11")
    elif case == "empty_online":
        online.write_text("")
    elif case == "cpu":
        device = torch.device("cpu")
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: pytest.fail("CPU device"))
    elif case == "missing_pci":
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace())
    elif case == "missing_online":
        online.unlink()
    elif case == "missing_local":
        local.unlink()
    elif case == "invalid_local":
        local.write_text("3-0")
    elif case == "missing_api":
        monkeypatch.delattr(os, "sched_setaffinity")
    assert not _bind_pcie_local_cpu_affinity(device, sysfs_root=online.parents[3])
    assert calls == []


def test_pcie_affinity_ignores_setaffinity_failure(pcie_affinity, monkeypatch):
    device, online, _, calls = pcie_affinity

    def reject(pid, cpus):
        calls.append((pid, cpus))
        raise OSError("affinity unavailable")

    monkeypatch.setattr(os, "sched_setaffinity", reject)
    assert not _bind_pcie_local_cpu_affinity(device, sysfs_root=online.parents[3])
    assert calls == [(0, {0, 1, 2, 3})]


def test_backend_binds_before_allocating_state_and_cpu_token(torch_model, monkeypatch):
    torch = torch_model.torch
    calls = []
    create_state = torch_model.create_state
    empty = torch.empty

    def tracked_state():
        calls.append("state")
        return create_state()

    def tracked_empty(*args, **kwargs):
        if "pin_memory" in kwargs:
            calls.append("cpu_token")
        return empty(*args, **kwargs)

    def bind(device):
        calls.append("bind")
        assert device == torch.device(torch_model.device)
        return False

    assert not _bind_pcie_local_cpu_affinity(torch.device(torch_model.device))
    monkeypatch.setattr("flagmega.serving.backend._bind_pcie_local_cpu_affinity", bind)
    monkeypatch.setattr(torch_model, "create_state", tracked_state)
    monkeypatch.setattr(torch, "empty", tracked_empty)
    backend = ArtifactBackend(torch_model, cuda_graph=False)
    assert calls == ["bind", "state", "cpu_token"]
    assert type(backend.input_ids) is torch.Tensor
    assert not hasattr(serving, "_StreamScalarInt32Tensor")
    assert not hasattr(serving, "_get_cu_stream_write_value32")
    assert backend.input_ids.device == backend.device
    assert backend.input_ids.dtype == torch.int32


def test_backend_load_binds_before_runtime_load(torch_model, monkeypatch):
    torch = torch_model.torch
    calls = []

    def bind(device):
        calls.append("bind")
        assert device == torch.device(torch_model.device)
        return False

    def load(artifact, *, device):
        calls.append("load")
        assert device == torch_model.device
        return torch_model

    monkeypatch.setattr("flagmega.serving.backend._bind_pcie_local_cpu_affinity", bind)
    monkeypatch.setattr("flagmega.runtime.load", load)
    result = ArtifactBackend.load(torch_model.artifact, device=torch_model.device, cuda_graph=False)
    assert calls == ["bind", "load", "bind"]
    result.close()


@pytest.fixture
def libnuma(monkeypatch):
    from unittest.mock import Mock

    library = SimpleNamespace(
        numa_available=Mock(return_value=0),
        numa_max_node=Mock(return_value=2),
        numa_set_preferred=Mock(),
        numa_allocate_nodemask=Mock(side_effect=[17, 23]),
        numa_bitmask_free=Mock(),
        numa_bitmask_setall=Mock(),
        numa_bitmask_clearbit=Mock(),
        numa_bitmask_setbit=Mock(),
        numa_migrate_pages=Mock(return_value=0),
    )

    def load(name):
        assert name == "libnuma.so.1"
        return library

    monkeypatch.setattr(serving.ctypes, "CDLL", load)
    return library


@pytest.mark.parametrize(("node", "migrate_result"), [(0, 0), (2, 0), (2, -1), (2, None)])
def test_bind_numa_memory_migrates_and_frees_masks(libnuma, node, migrate_result):
    from unittest.mock import call

    if migrate_result is None:
        libnuma.numa_migrate_pages.side_effect = OSError("migration unavailable")
    else:
        libnuma.numa_migrate_pages.return_value = migrate_result
    assert serving._bind_numa_memory(node) is (migrate_result is not None)
    libnuma.numa_set_preferred.assert_called_once_with(node)
    libnuma.numa_bitmask_setall.assert_called_once_with(17)
    libnuma.numa_bitmask_clearbit.assert_called_once_with(17, node)
    libnuma.numa_bitmask_setbit.assert_called_once_with(23, node)
    libnuma.numa_migrate_pages.assert_called_once_with(0, 17, 23)
    assert libnuma.numa_bitmask_free.call_args_list == [call(17), call(23)]


@pytest.mark.parametrize("failure", ["unavailable", "out_of_range", "negative", "missing_library"])
def test_bind_numa_memory_fails_open(libnuma, monkeypatch, failure):
    node = 0
    if failure == "unavailable":
        libnuma.numa_available.return_value = -1
    elif failure == "out_of_range":
        node = 3
    elif failure == "negative":
        node = -1
    else:
        def missing_library(name):
            raise OSError(name)

        monkeypatch.setattr(serving.ctypes, "CDLL", missing_library)
    assert not serving._bind_numa_memory(node)
    libnuma.numa_set_preferred.assert_not_called()
    libnuma.numa_migrate_pages.assert_not_called()


@pytest.mark.parametrize("multi_bucket", [False, True])
@pytest.mark.parametrize("warmups", [0, 3])
def test_host_staged_backend_supports_token_scan_and_batched_prefill(tmp_path, multi_bucket, warmups):
    torch = pytest.importorskip("torch")
    from flagmega.serving.engine import TextGenerationEngine

    (tmp_path / "generated_kernels.py").write_text("# kernel\n")

    class FakeHostStagedModel:
        result_kind = "host_staged_logits_token_state"
        device = "cpu"
        _capacity = 16
        resource_report = {}

        def __init__(self, *, with_prefill=False):
            self.artifact = tmp_path
            self.manifest = {
                "codegen": {"source": "generated_kernels.py"},
                "semantic_hash": "abc",
            }
            self.ir_module = SimpleNamespace(metadata={"vocab_size": 16, "num_hidden_layers": 4})
            self.closed = False
            self.reset_calls = []
            self.prefill_calls = []
            self.run_calls = []
            if with_prefill:
                self.prefill_into = self._prefill_into

        def create_state(self):
            return SimpleNamespace(
                paged=SimpleNamespace(config=SimpleNamespace(num_layers=1)),
                gdn=SimpleNamespace(convolution=torch.zeros((3, 1))),
                length=0,
                tokens=[],
            )

        def create_outputs(self):
            return torch.zeros((1, 16), dtype=torch.float32), torch.zeros((1,), dtype=torch.int32)

        def prepare(self, input_ids, state, *, logits=None, next_token=None):
            return self

        def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True):
            token = int(input_ids.item())
            self.run_calls.append((token, capture_graph))
            state.tokens.append(token)
            state.length += 1
            predicted = (token + state.length) % 16
            logits.zero_()
            logits[0, predicted] = 1.0
            next_token.fill_(predicted)

        def _prefill_into(self, logits, next_token, tokens, state):
            assert state.length == 0
            self.prefill_calls.append(tuple(tokens))
            state.tokens.extend(tokens)
            state.length += len(tokens)
            predicted = (tokens[-1] + state.length) % 16
            logits.zero_()
            logits[0, predicted] = 1.0
            next_token.fill_(predicted)

        def read_next_token(self, token, state):
            return int(token.item())

        def reset_state(self, state, *, preserve_graphs=False):
            self.reset_calls.append(preserve_graphs)
            state.tokens.clear()
            state.length = 0

        def close(self):
            self.closed = True

    scan_model = FakeHostStagedModel(with_prefill=False)
    scan_backend = ArtifactBackend(scan_model, cuda_graph=False, warmups=1)
    assert scan_backend.num_layers == 4
    assert not scan_backend.supports_incremental_prefill
    assert not scan_backend.supports_prefix_reuse
    assert scan_backend.info()["prefill"] == "compiled_token_scan"
    engine = TextGenerationEngine(scan_backend)
    scan_res = engine.generate([2, 3, 4], max_new_tokens=3)
    assert scan_res.token_ids == (7, 11, 0)
    scan_backend.rewind(2)
    assert scan_backend.length == 2
    assert scan_model.state if hasattr(scan_model, "state") else True
    scan_backend.close()
    assert scan_model.closed

    prefill_model = FakeHostStagedModel(with_prefill=True)
    if multi_bucket:
        decode = SimpleNamespace(
            _capacity=prefill_model._capacity, manifest=prefill_model.manifest, captured_graph_count=2,
        )
        prefill_model.manifest = {"buckets": [{"id": "decode"}, {"id": "prefill"}]}
        prefill_model.bucket_runtime = {"decode": decode}.__getitem__
        prefill_model._capacity = None
    prefill_backend = ArtifactBackend(prefill_model, cuda_graph=False, warmups=warmups)
    warmup_calls = [(0, 0)] if warmups else []
    assert prefill_model.prefill_calls == warmup_calls
    assert prefill_model.reset_calls == ([False, True] if warmups else [False])
    assert prefill_backend.state.length == prefill_backend.length == 0
    assert prefill_backend.state.tokens == []
    assert prefill_backend.supports_incremental_prefill
    info = prefill_backend.info()
    assert info["prefill"] == "chunked_prefill"
    assert info["capacity"] == 16
    assert not info["cuda_graph"]
    if multi_bucket:
        prefill_backend._use_cuda_graph = True
        assert prefill_backend.info()["cuda_graph"]
        prefill_backend._use_cuda_graph = False
    prefill_engine = TextGenerationEngine(prefill_backend)
    prefill_res = prefill_engine.generate([2, 3, 4], max_new_tokens=3)
    assert prefill_res.token_ids == scan_res.token_ids
    assert prefill_model.prefill_calls == [*warmup_calls, (2, 3, 4)]
    prefill_backend.close()


def test_host_staged_multi_bucket_uses_host_staged_serving():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime
    from flagmega.serving.ragged import is_ragged_runtime

    runtime = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    assert not is_ragged_runtime(runtime)
