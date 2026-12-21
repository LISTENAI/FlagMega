# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from io import StringIO
import json
from queue import Queue
from types import SimpleNamespace

import pytest

import benchmark_prefill as prefill
import benchmark_sota_basalt as basalt


class TokenBuffer:
    def copy_(self, tokens):
        self.value, = tokens


class ScanRuntime:
    def run_into(self, logits, output, input_token, state):
        assert output is not input_token
        state.append(input_token.value)
        output.value = input_token.value + 1

    def read_next_token(self, output, state):
        assert len(state) >= 3
        return output.value


class BatchedRuntime(ScanRuntime):
    def prefill_into(self, logits, output, prompt, state):
        state.extend(prompt)
        output.value = prompt[-1] + 1


@pytest.mark.parametrize("runtime", [ScanRuntime(), BatchedRuntime()])
def test_flagmega_prefill_then_63_decode_steps(monkeypatch, runtime):
    times = iter([0, 2_000_000, 65_000_000])
    monkeypatch.setattr(prefill, "perf_counter_ns", lambda: next(times))
    state = []
    prompt = [10, 20, 30]
    run = prefill.generate(runtime, prompt, state, None, (TokenBuffer(), TokenBuffer()))

    assert state == prompt + list(range(31, 94))
    assert run["token_ids"] == list(range(31, 95))
    assert run["ttft_ms"] == 2
    assert run["prefill_tokens_per_s"] == 1500
    assert run["decode_tokens_per_s"] == 1000


@pytest.mark.parametrize("reused", [0, 1])
def test_basalt_gen_token_and_done_protocol(monkeypatch, reused):
    monkeypatch.setattr(basalt, "perf_counter_ns", lambda: 0)
    prompt = [7, 8, 9]
    stdin = StringIO()
    events = Queue()
    for token in range(64):
        events.put(((token + 2) * 1_000_000, f"T {token}"))
    events.put((100_000_000, f"DONE 64 3 1.5 90.0 length 0 0 {reused} 0 0 0 0 0.0 3 0 64"))

    if reused:
        with pytest.raises(RuntimeError, match="Unexpected Basalt completion"):
            basalt.generate(stdin, events, prompt, 1)
    else:
        run = basalt.generate(stdin, events, prompt, 1)
        assert run["token_ids"] == list(range(64))
        assert run["prefill_ms"] == 1.5
        assert run["ttft_ms"] == 2
        assert run["prefill_tokens_per_s"] == 1500
        assert run["decode_tokens_per_s"] == 1000
    assert stdin.getvalue() == "GEN 64 7,8,9\n"



def test_failed_determinism_retains_all_measurements(monkeypatch, tmp_path):
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text("{}")
    args = SimpleNamespace(
        prompts=prompts_file, runs=3, output=tmp_path / "report.json", runs_json=tmp_path / "runs.json",
    )
    monkeypatch.setattr(prefill, "track_vram", lambda device: nullcontext([100]))
    first_ids = iter([0, 0, 1, 0])

    def generate(prompt, *, warmup):
        tokens = [next(first_ids)] + [0] * (prefill.GEN_LEN - 1)
        return {"token_ids": tokens, **prefill.timing_metrics(len(prompt), 0, 2_000_000, 65_000_000)}

    with pytest.raises(RuntimeError, match="greedy determinism"):
        prefill.benchmark(args, {1024: [0] * 1024}, {"environment": {"gpu_uuid": "test"}}, generate, 2)

    report = json.loads(args.output.read_text())
    assert report["numerics"] == "fail"
    assert [run["token_ids"][0] for run in report["prompts"]["1024"]["runs"]] == [0, 1, 0]
    assert json.loads(args.runs_json.read_text())["runs"] == [512_000] * 3
