# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch

from flagmega import cli
from flagmega.runtime.memory.host_staging import GeneratedHostStagedDecodeModule
from flagmega.runtime.core.module import (
    GeneratedTirCompositeModelModule,
    GeneratedTirGatedDeltaNetModule,
    GeneratedTirPagedAttentionLayerModule,
    GeneratedTirPagedAttentionModelModule,
)


@pytest.mark.parametrize(("values", "steps", "expected_code"), [
    ([4], 3, 0), ([4, 5, 6], 3, 0), ([4, 5], 3, 60),
])
def test_cli_delegates_stateful_steps(monkeypatch, tmp_path, capsys, values, steps, expected_code):
    closed = []

    def run_cli_steps(inputs):
        assert [int(value) for value in inputs] == (values * steps if len(values) == 1 else values)
        return {"custom_output": torch.stack(inputs)}

    runtime = SimpleNamespace(
        run_cli_steps=run_cli_steps, ir_module=SimpleNamespace(semantic_hash="test"),
        prepare_count=1, resource_report={}, close=lambda **kw: closed.append(kw),
    )
    monkeypatch.setattr(cli, "load_runtime", lambda *a, **kw: runtime)
    output = tmp_path / "output.pt"
    args = ["artifact", "run", "stub", "--output", str(output), "--device", "cpu", "--steps", str(steps), "--json"]
    for index, value in enumerate(values):
        source = tmp_path / f"input-{index}.pt"
        torch.save(torch.tensor(value), source)
        args += ["--input", str(source)]

    assert cli.main(args) == expected_code
    result = json.loads(capsys.readouterr().out)
    if expected_code == 0:
        assert result["command"] == "artifact.run"
        assert result["prepare_count"] == 1
        assert torch.load(output, weights_only=True)["custom_output"].tolist() == (values * steps if len(values) == 1 else values)
    else:
        assert "one reusable input tensor" in result["error"]["message"]
        assert not output.exists()
    assert closed == [{"synchronize": False}]


def test_cli_rejects_stateful_runtime_without_cli_steps(monkeypatch, tmp_path, capsys):
    source = tmp_path / "input.pt"
    torch.save(torch.tensor(4), source)
    runtime = SimpleNamespace(create_state=lambda: None, close=lambda **kw: None)
    monkeypatch.setattr(cli, "load_runtime", lambda *a, **kw: runtime)
    args = ["artifact", "run", "stub", "--input", str(source), "--output",
            str(tmp_path / "output.pt"), "--device", "cpu", "--json"]

    assert cli.main(args) == 60
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "runtime_contract_error"
    assert "does not implement run_cli_steps()" in error["message"]


PAGED_KEYS = {"kv_caches", "query_start_loc", "seq_lens", "slot_mapping", "block_table"}
GDN_KEYS = {"convolution_state", "recurrent_state"}
MODEL_KEYS = {"logits", "next_token"}


@pytest.mark.parametrize(("runtime_cls", "output_count", "keys"), [
    (GeneratedTirGatedDeltaNetModule, 1, {"hidden"} | GDN_KEYS),
    (GeneratedTirPagedAttentionLayerModule, 1, {"hidden"} | PAGED_KEYS),
    (GeneratedTirPagedAttentionModelModule, 2, MODEL_KEYS | PAGED_KEYS),
    (GeneratedTirPagedAttentionModelModule, 3, MODEL_KEYS | PAGED_KEYS | {"hidden"}),
    (GeneratedTirCompositeModelModule, 2, MODEL_KEYS | PAGED_KEYS | {"kda_states"}),
    (GeneratedHostStagedDecodeModule, 2, MODEL_KEYS | GDN_KEYS | {
        "kv_caches", "index_caches", "ple_history", "seq_lens",
    }),
])
def test_runtime_serializes_its_state(monkeypatch, runtime_cls, output_count, keys):
    runtime = object.__new__(runtime_cls)
    runtime._device = "cpu"
    sample = torch.tensor(9.0, requires_grad=True)
    outputs = tuple(torch.tensor(float(i), requires_grad=True) for i in range(output_count))
    paged = SimpleNamespace(**dict.fromkeys(PAGED_KEYS, sample))
    gdn = SimpleNamespace(convolution=sample, recurrent=sample)
    state = SimpleNamespace(
        **vars(paged), **vars(gdn), paged=paged, gdn=gdn,
        index=SimpleNamespace(kv_caches=sample), history=(sample,),
        tensor_states={2: (sample, sample)},
    )
    steps = [torch.tensor(17), torch.tensor(18)]
    calls = []

    def prepare(x, actual_state, **kwargs):
        assert x is steps[0]
        assert actual_state is state
        assert tuple(kwargs.values()) == outputs
        calls.append("prepare")

    def run_into(*args, **kwargs):
        prefix = outputs[:min(2, output_count)]
        assert args[:len(prefix)] == prefix
        assert args[-1] is state
        assert kwargs == ({"hidden": outputs[2]} if output_count == 3 else {})
        calls.append(int(args[-2]))

    def synchronize(device):
        pytest.fail(f"Unexpected CUDA synchronization on {device}")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    runtime.create_state = lambda: state
    runtime.create_outputs = lambda: outputs[0] if output_count == 1 else outputs
    runtime.prepare = prepare
    runtime.run_into = run_into

    result = runtime.run_cli_steps(steps)
    assert calls == ["prepare", 17, 18]
    assert set(result) == keys
    for key, value in result.items():
        if key == "kda_states":
            assert set(value) == {2}
            value = value[2]
        for tensor in value if isinstance(value, tuple) else (value,):
            assert tensor.device.type == "cpu"
            assert not tensor.requires_grad
    if output_count == 3:
        assert torch.equal(result["hidden"], outputs[2])
