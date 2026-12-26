# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the DFlash2 benchmark inputs and measurement protocols."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import pytest

from _benchmark_common import (
    LONGCTX_LENGTHS, LONGCTX_PROMPTS, LONGCTX_WORKLOADS,
    PROMPTS, WORKLOADS, add_options, aggregate_runs, exact_match, parse_args, read_prompts, read_references,
)
from benchmark_sota_basalt_dflash2 import parse_done
from benchmark_sota_llamacpp_dflash2 import read_completion, stream_events


def test_load_prompt_fixture():
    prompts = read_prompts(PROMPTS)
    assert tuple(prompts) == WORKLOADS
    assert tuple(len(prompts[f"p{length}"]) for length in (1024, 32, 128, 2048)) == (1024, 32, 128, 2048)
    original = Path(__file__).parents[1] / "benchmark" / "prompts.json"
    prefill = json.loads(original.read_text())
    assert all(prompts[f"p{length}"] == prefill[str(length)] for length in (1024, 32, 128, 2048))
    assert read_prompts(PROMPTS, ["p128", "prose", "p128"]) == {
        "p128": prompts["p128"], "prose": prompts["prose"],
    }


def test_load_longctx_prompt_fixture(monkeypatch):
    prompts = read_prompts(LONGCTX_PROMPTS, LONGCTX_WORKLOADS)
    assert tuple(prompts) == LONGCTX_WORKLOADS
    assert {name: len(tokens) for name, tokens in prompts.items()} == LONGCTX_LENGTHS
    parser = argparse.ArgumentParser()
    add_options(parser)
    monkeypatch.setattr("sys.argv", ["benchmark", "--suite", "longctx", "--output", "out.json"])
    args = parse_args(parser)
    assert args.prompts == LONGCTX_PROMPTS
    assert args.workload == list(LONGCTX_WORKLOADS)


@pytest.mark.parametrize("tokens", [[], [True], [1.0], [-1]])
def test_reject_malformed_prompt(tmp_path, tokens):
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps({"conv": tokens}))
    with pytest.raises(ValueError, match="conv"):
        read_prompts(path, ["conv"])


def test_aggregate_means_by_run_index():
    workloads = {
        name: {"runs": [{"decode_tokens_per_s": value}, {"decode_tokens_per_s": 2 * value}]}
        for name, value in zip(WORKLOADS, (10, 20, 30, 40, 500, 600, 700), strict=True)
    }
    assert aggregate_runs(workloads) == [25, 50]
    assert aggregate_runs({name: workloads[name] for name in ("conv", "p32")}, subset=True) == [255, 510]


def test_basalt_dflash2_done():
    line = "DONE 128 39 16.2 841.0 length 83 147 3 0 0 0 0 0.0 36 4 42"
    assert parse_done(line, prompt_len=39, gen_len=128) == {
        "prefill_ms": 16.2,
        "server_decode_ms": 841.0,
        "accepted": 83,
        "drafted": 147,
        "rejected_or_other": 3,
        "rounds": 42,
        "done_line": line,
    }
    with pytest.raises(RuntimeError, match="completion"):
        parse_done(line.replace("length", "stop"), prompt_len=39, gen_len=128)


def test_flagmega_reference_requires_all_tokens_in_order(tmp_path):
    reference = list(range(128))
    wrong_last = [*reference[:-1], 0]
    wrong_type = [False, *reference[1:]]
    assert exact_match(reference, reference.copy(), 128, 128)
    assert not exact_match(wrong_last, reference, 128, 128)
    assert not exact_match(reference[::-1], reference, 128, 128)
    assert not exact_match(reference[:-1], reference, 128, 128)
    assert not exact_match(wrong_type, reference, 128, 128)
    assert not exact_match(reference, reference, 128, 127)
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"conv": reference}))
    assert read_references(path, ["conv"], 128, 128) == {"conv": reference}
    with pytest.raises(ValueError, match="prose"):
        read_references(path, ["conv", "prose"], 128, 128)


def test_single_run_requires_reference_smoke(monkeypatch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-tokens", type=Path)
    add_options(parser)
    args = ["benchmark", "--workload", "conv", "--runs", "1", "--output", "result.json"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        parse_args(parser, reference_smoke=True)
    args.extend(("--reference-tokens", "reference.json"))
    assert parse_args(parser, reference_smoke=True).runs == 1
    with pytest.raises(SystemExit):
        parse_args(parser)
    args.extend(("--runs-json", "timings.json"))
    with pytest.raises(SystemExit):
        parse_args(parser, reference_smoke=True)


def test_llama_sse_uses_token_events_for_timing():
    timings = {"draft_n": 8, "draft_n_accepted": 1, "prompt_per_second": 30, "predicted_per_second": 20}
    events = [
        (1_500_000, {"tokens": [], "stop": False}),
        (2_000_000, {"tokens": [41], "stop": False}),
        (6_000_000, {"tokens": [42], "stop": False}),
        (90_000_000, {"tokens": [], "stop": True, "stop_type": "limit", "tokens_predicted": 2,
                      "tokens_evaluated": 3, "timings": timings}),
    ]
    run = read_completion(events, prompt_len=3, gen_len=2, start=1_000_000)
    assert run["token_ids"] == [41, 42]
    assert run["ttft_ms"] == 1.0
    assert run["decode_ms"] == 4.0
    assert run["decode_tokens_per_s"] == 250.0
    assert run["timings"] == timings


def test_llama_sse_framing_and_missing_token():
    response = BytesIO(
        b': keepalive\r\n\r\n'
        b'data: {"tokens": [41], "stop": false}\r\n\r\n'
        b'data: {"tokens": [], "stop": true, "stop_type": "limit",\n'
        b'data:  "tokens_predicted": 2, "tokens_evaluated": 3}\n\n'
        b'data: [DONE]\n\n'
    )
    events = list(stream_events(response))
    assert len(events) == 2
    with pytest.raises(RuntimeError, match="after 1 streamed token IDs"):
        read_completion(events, prompt_len=3, gen_len=2, start=events[0][0] - 1)


def test_explicit_single_run_preserves_raw_timing_output(monkeypatch):
    parser = argparse.ArgumentParser()
    add_options(parser, allow_single_run=True)
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--runs", "1", "--single-run", "--output", "result.json", "--runs-json", "timings.json",
    ])

    args = parse_args(parser)

    assert args.runs == 1
    assert args.runs_json == Path("timings.json")
