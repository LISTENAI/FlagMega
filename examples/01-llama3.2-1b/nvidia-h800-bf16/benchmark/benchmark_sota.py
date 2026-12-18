#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the pinned Hazy BF16 reference and local vLLM on one leased H800."""

import argparse
import hashlib
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT = os.getenv("FLAGMEGA_LLAMA_CHECKPOINT", "/root/models/Llama-3.2-1B-Instruct")
HAZY_REPO = Path(os.getenv("HAZY_MEGAKERNELS_DIR", "/root/repos/hazy-pristine"))
HAZY_PYTHON = Path(os.getenv("HAZY_PYTHON", "/root/miniconda3/envs/hazy/bin/python"))
HAZY_COMMIT = "7309cec801537b61fea3b50d7dfe454a6cde578e"
PROMPT_TEXT = "Explain why the sky is blue, and how sunlight interacts with air. "
NATIVE_PROMPT_TEXT = (
    "tell me a funny joke about cookies that I can share with my friends."
)
ISL = 32
OSL = 256
WARMUPS = 3
BOUNDARY = (
    "host-visible batch-1 greedy decode on 1x NVIDIA H800, ISL 32 -> OSL 256 "
    "(255 timed decode steps after prefill and first output token, CUDA Graph enabled, "
    "token D2H delivery and stream sync included; load/JIT/capture/warmup/prefill excluded)"
)


def command_output(*command):
    return subprocess.check_output(command, text=True).strip()


def write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prompt_ids(tokenizer):
    ids = tokenizer.encode(PROMPT_TEXT, add_special_tokens=False)
    return (ids * ((ISL + len(ids) - 1) // len(ids)))[:ISL]


def timing_stats(elapsed_ms, steps):
    runs = [steps * 1000.0 / elapsed for elapsed in elapsed_ms]
    return {
        "runs": runs,
        "median_tokens_per_s": statistics.median(runs),
        "elapsed_ms": elapsed_ms,
        "mean_elapsed_rate_tokens_per_s": steps * 1000.0 / statistics.mean(elapsed_ms),
    }


def gpu_environment(torch):
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise RuntimeError("Run with one leased CUDA_VISIBLE_DEVICES device")
    torch.cuda.set_device(0)
    if (
        torch.cuda.get_device_name() != "NVIDIA H800"
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        raise RuntimeError("The leased device must be an NVIDIA H800 (SM90)")
    uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    fields = command_output(
        "nvidia-smi",
        "-i",
        uuid,
        "--query-gpu=driver_version,clocks.applications.graphics,clocks.applications.memory,power.limit",
        "--format=csv,noheader,nounits",
    ).split(", ")
    driver, graphics_clock, memory_clock, power_limit = fields
    return {
        "gpu": torch.cuda.get_device_name(),
        "gpu_uuid": uuid,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "target": "nvidia-sm90",
        "driver": driver,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "application_graphics_clock_mhz": graphics_clock,
        "application_memory_clock_mhz": memory_clock,
        "power_limit_w": power_limit,
        "python": sys.executable,
    }


def verify_tokens(tokens, vocab_size, count):
    if len(tokens) != count or not all(0 <= token < vocab_size for token in tokens):
        raise RuntimeError(f"Expected {count} valid vocabulary IDs")


def run_hazy(runs, runs_path, detail_path, command):
    import torch
    import transformers

    sys.path.insert(0, str(HAZY_REPO))
    from megakernels.dispatch import make_mk_interpreter, make_schedule_builder
    from megakernels.generators import MK_Generator
    from megakernels.llama import LlamaForCausalLM
    from megakernels.model_types import BatchState, ExtraModelConfig
    from megakernels.scheduler import assign_to_sms, tensorize_instructions

    commit = command_output("git", "-C", str(HAZY_REPO), "rev-parse", "HEAD")
    if commit != HAZY_COMMIT:
        raise RuntimeError(f"Expected Hazy {HAZY_COMMIT}, found {commit}")
    environment = gpu_environment(torch)
    environment.update(hazy_commit=commit, transformers=transformers.__version__)

    torch.set_num_threads(1)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        CHECKPOINT, local_files_only=True
    )
    ids = prompt_ids(tokenizer)
    short_ids = tokenizer.encode(NATIVE_PROMPT_TEXT, add_special_tokens=True)
    if len(short_ids) != 16:
        raise RuntimeError("Expected a 16-token prompt for the short native workload")
    demo = HAZY_REPO / "demos" / "low-latency-llama"
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        model = LlamaForCausalLM.from_pretrained(
            CHECKPOINT,
            device="cuda:0",
            dtype=torch.bfloat16,
            extra_config=ExtraModelConfig(
                interleave_rope=True, max_len_override=16384, max_batch_size=1
            ),
        ).eval()
        if any(parameter.dtype != torch.bfloat16 for parameter in model.parameters()):
            raise RuntimeError("Expected BF16 checkpoint parameters")
        schedule = make_schedule_builder("latency").build(model)
        tensorize_instructions(schedule.globs, assign_to_sms("rr", schedule=schedule))
        generator = MK_Generator(model, make_mk_interpreter("latency", demo), schedule)
        extension_path = Path(sys.modules["mk_llama"].__file__).resolve()
        if extension_path.parent != demo:
            raise RuntimeError(
                f"Expected the pinned checkout's extension, found {extension_path}"
            )
        logits = schedule.globs.logits

        inputs = {
            len(tokens): BatchState(
                input_ids=torch.tensor([tokens], device="cuda"),
                position_ids=torch.arange(len(tokens), device="cuda").unsqueeze(0),
            )
            for tokens in (short_ids, ids)
        }
        output = torch.empty((1, OSL), dtype=torch.long, device="cuda")
        device_tokens = [output[:, step : step + 1] for step in range(OSL)]
        host_tokens = torch.empty_like(output, device="cpu", pin_memory=True)
        host_slots = list(host_tokens.split(1, dim=1))
        host_values = host_tokens.numpy()[0]

        def prefill(length, check_finite=False):
            # Start each request with clean KV, including the masked tail of the
            # final attention tile. Reset stays outside the measured interval.
            for cache in model.stacked_kv_cache:
                cache.zero_()
            # Hazy's BF16 torch prefill and LM head, with logits exposed for the gate.
            hidden = model.model(inputs[length]).hidden_states
            scores = model.lm_head.lm_head(model.lm_head.input_norm(hidden))
            if check_finite and not torch.isfinite(scores).all().item():
                raise RuntimeError(f"Non-finite prefill logits at ISL {length}")
            device_tokens[0].copy_(scores[:, -1:].argmax(dim=-1))
            host_slots[0].copy_(device_tokens[0], non_blocking=True)
            stream.synchronize()
            return int(host_values[0])

        print(
            f"Hazy {commit} on {environment['gpu_uuid']}, prompt IDs {ids}", flush=True
        )
        prefill(ISL, check_finite=True)
        finite = torch.empty(OSL - 1, dtype=torch.bool, device="cuda")
        for step in range(1, OSL):
            logits.fill_(float("nan"))
            generator.generate(output, ISL, 1, ntok_already_generated=step)
            finite[step - 1] = torch.isfinite(logits).all()
        if not finite.all().item():
            step = finite.tolist().index(False) + 1
            raise RuntimeError(f"Non-finite eager decode logits at step {step}")
        eager_tokens = output[0].tolist()
        verify_tokens(eager_tokens, model.config.vocab_size, OSL)

        # The extension accepts a host position scalar. Each graph captures one
        # position and retains the same KV and device token buffers across requests.
        graphs = []
        pool = torch.cuda.graph_pool_handle()
        for step in range(1, OSL):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                generator.generate(output, ISL, 1, ntok_already_generated=step)
            graphs.append(graph)

        token = prefill(ISL, check_finite=True)
        graph_tokens = [token]
        for step, graph in enumerate(graphs, 1):
            logits.fill_(float("nan"))
            graph.replay()
            finite[step - 1] = torch.isfinite(logits).all()
            host_slots[step].copy_(device_tokens[step], non_blocking=True)
            stream.synchronize()
            graph_tokens.append(int(host_values[step]))
        if not finite.all().item():
            step = finite.tolist().index(False) + 1
            raise RuntimeError(f"Non-finite graph decode logits at step {step}")
        verify_tokens(graph_tokens, model.config.vocab_size, OSL)
        if graph_tokens != eager_tokens:
            raise RuntimeError("Graph and native eager greedy continuations differ")

        # Gate the short native workload as well.
        prefill(16, check_finite=True)
        for step in range(1, 100):
            logits.fill_(float("nan"))
            generator.generate(output, 16, 1, ntok_already_generated=step)
            finite[step - 1] = torch.isfinite(logits).all()
        if not finite[:99].all().item():
            raise RuntimeError("Non-finite short native decode logits")
        short_tokens = output[0, :100].tolist()
        verify_tokens(short_tokens, model.config.vocab_size, 100)
        print(
            "Numerical gate passed for eager and graph logits and greedy tokens",
            flush=True,
        )

        def host_request():
            tokens = [prefill(ISL)]
            start_ns = time.perf_counter_ns()
            for step, graph in enumerate(graphs, 1):
                graph.replay()
                host_slots[step].copy_(device_tokens[step], non_blocking=True)
                stream.synchronize()
                tokens.append(int(host_values[step]))
            elapsed = (time.perf_counter_ns() - start_ns) / 1e6
            if tokens != graph_tokens:
                raise RuntimeError(
                    "Host-delivered tokens differ from the numerical gate"
                )
            return elapsed

        def native_request(length, count, expected):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            prefill(length)
            start.record(stream)
            generator.generate(output, length, count - 1)
            end.record(stream)
            end.synchronize()
            elapsed = start.elapsed_time(end)
            actual = output[0, :count].tolist()
            verify_tokens(actual, model.config.vocab_size, count)
            if expected is not None and actual != expected:
                step = next(
                    i
                    for i, (a, b) in enumerate(zip(actual, expected, strict=True))
                    if a != b
                )
                raise RuntimeError(
                    f"Native {length}->{count} token at step {step} differs from the gate "
                    f"(expected {expected[step]}, got {actual[step]})"
                )
            return elapsed

        def graph_device_request():
            prefill(ISL)
            for graph, start, end in zip(graphs, starts, ends, strict=True):
                start.record(stream)
                graph.replay()
                end.record(stream)
            stream.synchronize()
            if output[0].tolist() != graph_tokens:
                raise RuntimeError(
                    "Device-timed graph tokens differ from the numerical gate"
                )
            return [
                start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)
            ]

        def measure(label, request, warmups, repeats):
            for _ in range(warmups):
                request()
            elapsed = []
            for run in range(1, repeats + 1):
                measurement = request()
                elapsed.append(measurement)
                total_ms = (
                    sum(measurement) if isinstance(measurement, list) else measurement
                )
                print(f"{label} run {run}: {total_ms!r} ms", flush=True)
            return elapsed

        matched_ms = measure(
            "Hazy 32->256 graph host delivery", host_request, WARMUPS, runs
        )
        matched = timing_stats(matched_ms, OSL - 1)
        run_values = matched["runs"]
        write_json(
            runs_path,
            {
                "command": command,
                "runs": run_values,
                "runs_ms": [1000.0 / value for value in run_values],
                "unit": "tokens/s",
                "environment": environment,
            },
        )

        starts = [torch.cuda.Event(enable_timing=True) for _ in graphs]
        ends = [torch.cuda.Event(enable_timing=True) for _ in graphs]
        device_step_ms = measure(
            "Hazy 32->256 graph device", graph_device_request, WARMUPS, runs
        )
        native_32_ms = measure(
            "Hazy native 32->256",
            lambda: native_request(ISL, OSL, eager_tokens),
            WARMUPS,
            runs,
        )

        short_request_checks = []

        def measure_short_request():
            elapsed = native_request(16, 100, None)
            tokens = output[0, :100].tolist()
            mismatch = next(
                (
                    index
                    for index, (actual, expected) in enumerate(
                        zip(tokens, short_tokens, strict=True)
                    )
                    if actual != expected
                ),
                None,
            )
            short_request_checks.append(
                {
                    "tokens_match_initial_gate": mismatch is None,
                    "first_mismatch_index": mismatch,
                    "token_ids": tokens,
                }
            )
            if mismatch is not None:
                print(
                    f"Hazy native 16->100 continuation differs from the initial gate "
                    f"at token {mismatch}: gate={short_tokens[mismatch]}, run={tokens[mismatch]}",
                    flush=True,
                )
            return elapsed

        native_16_ms = measure(
            "Hazy native 16->100",
            measure_short_request,
            5,
            10,
        )
        with extension_path.open("rb") as extension:
            extension_sha256 = hashlib.file_digest(extension, "sha256").hexdigest()
        detail = {
            "command": command,
            "checkpoint": CHECKPOINT,
            "precision": "BF16",
            "batch": 1,
            "sampling": "greedy, fixed length (ignore EOS)",
            "prompt_text": PROMPT_TEXT,
            "prompt_token_ids": ids,
            "environment": environment,
            "hazy_build": {
                "extension": str(extension_path),
                "extension_sha256": extension_sha256,
                "arch": "-gencode arch=compute_90a,code=sm_90a",
                "method": "existing GPU=H100 Python 3.12 extension from the local demo Makefile",
                "thunderkittens_commit": command_output(
                    "git",
                    "-C",
                    str(HAZY_REPO / "ThunderKittens"),
                    "rev-parse",
                    "HEAD",
                ),
            },
            "numerics": {
                "status": "pass",
                "prefill_logits_finite": True,
                "all_eager_and_graph_decode_logits_finite": True,
                "graph_and_eager_tokens_identical": True,
                "generated_token_ids": graph_tokens,
                "generated_text": tokenizer.decode(graph_tokens),
            },
            "matched_32_to_256": dict(
                matched,
                boundary=BOUNDARY,
                warmups=WARMUPS,
                cuda_graphs=len(graphs),
                timed_decode_steps=OSL - 1,
                delivery="one async copy into pinned host memory, stream sync and host read per token",
            ),
            "graph_device_32_to_256": dict(
                timing_stats([sum(steps) for steps in device_step_ms], OSL - 1),
                per_step_ms=device_step_ms,
                warmups=WARMUPS,
                boundary="sum of per-step CUDA event intervals across 255 graph replays, excluding D2H",
            ),
            "native_32_to_256": dict(
                timing_stats(native_32_ms, OSL - 1),
                warmups=WARMUPS,
                boundary="CUDA event interval around upstream eager MK_Generator.generate, excluding D2H",
            ),
            "native_16_to_100": dict(
                timing_stats(native_16_ms, 99),
                warmups=5,
                prompt_token_ids=short_ids,
                boundary="CUDA event interval around upstream eager MK_Generator.generate, excluding D2H",
                prompt_text=NATIVE_PROMPT_TEXT,
                prompt_source="extended upstream demo text to reach 16 tokens with BOS",
                warmup_token_checks=short_request_checks[:5],
                measured_token_checks=short_request_checks[5:],
                numerical_gate="finite logits at all positions of the untimed gate; valid IDs in every request",
                gate_token_ids=short_tokens,
            ),
            "tkcc": {
                "source": "https://arxiv.org/html/2611.14681v1#S5.F6",
                "tokens_per_s": 1137,
                "gpu": "NVIDIA H100",
                "batch": 1,
                "isl": ISL,
                "osl": OSL,
                "locally_measured": False,
                "matched_boundary": False,
            },
        }
        write_json(detail_path, detail)
    return detail


def run_vllm(runs, detail_path):
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    environment = gpu_environment(torch)
    expected_uuid = os.environ.get("FLAGMEGA_VLLM_GPU_UUID")
    if expected_uuid and environment["gpu_uuid"] != expected_uuid:
        raise RuntimeError("vLLM CUDA ordinal does not resolve to the leased GPU UUID")
    environment["vllm"] = vllm.__version__
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    ids = prompt_ids(tokenizer)
    llm = LLM(
        model=CHECKPOINT,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=ISL + OSL,
        max_num_seqs=1,
        gpu_memory_utilization=0.3,
        enable_prefix_caching=False,
        async_scheduling=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1],
        },
    )
    engine = llm.llm_engine
    params = SamplingParams(
        temperature=0.0,
        max_tokens=OSL,
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )

    def request(index, timed):
        engine.add_request(str(index), {"prompt_token_ids": ids}, params)
        first = engine.step()
        if len(first) != 1 or len(first[0].outputs[0].token_ids) != 1:
            raise RuntimeError("Expected exactly one first token from vLLM prefill")
        tokens = list(first[0].outputs[0].token_ids)
        start_ns = time.perf_counter_ns() if timed else None
        for step in range(1, OSL):
            outputs = engine.step()
            if len(outputs) != 1 or len(outputs[0].outputs[0].token_ids) != 1:
                raise RuntimeError(
                    f"Expected one host-visible vLLM token at step {step}"
                )
            tokens.extend(outputs[0].outputs[0].token_ids)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6 if timed else None
        if not outputs[0].finished or engine.has_unfinished_requests():
            raise RuntimeError("vLLM request did not finish after 256 tokens")
        verify_tokens(tokens, llm.llm_engine.model_config.get_vocab_size(), OSL)
        return tokens, elapsed_ms

    reference, _ = request("gate", timed=False)
    for index in range(WARMUPS):
        tokens, _ = request(f"warmup-{index}", timed=False)
        if tokens != reference:
            raise RuntimeError("vLLM warmup generated different tokens from the gate")
    elapsed = []
    for index in range(runs):
        tokens, elapsed_ms = request(f"run-{index}", timed=True)
        if tokens != reference:
            raise RuntimeError(
                "vLLM timed run generated different tokens from the gate"
            )
        elapsed.append(elapsed_ms)
        print(
            f"vLLM 32->256 host delivery run {index + 1}: {elapsed_ms!r} ms", flush=True
        )
    write_json(
        detail_path,
        dict(
            timing_stats(elapsed, OSL - 1),
            status="measured",
            environment=environment,
            boundary=BOUNDARY,
            delivery="synchronous engine.step() returns one D2H token per step",
            cuda_graph="FULL_DECODE_ONLY, capture size 1",
            warmups=WARMUPS,
            prompt_token_ids=ids,
            generated_token_ids=reference,
        ),
    )


def local_vllm(runs, job_dir, gpu_uuid):
    environments = Path(os.getenv("CONDA_ENVS_DIR", "/root/miniconda3/envs"))
    if not environments.is_dir():
        return {"status": "unavailable", "searched": str(environments)}
    interpreters = [
        env / "bin" / "python"
        for env in sorted(environments.iterdir())
        if (env / "bin" / "python").is_file()
        and any((env / "lib").glob("python*/site-packages/vllm-*.dist-info"))
    ]
    if not interpreters:
        return {"status": "unavailable", "searched": str(environments)}

    # These vLLM builds parse CUDA_VISIBLE_DEVICES as an integer NVML index.
    # With PCI order, verify CUDA's resolved UUID again in the worker.
    ordinal = command_output(
        "nvidia-smi",
        "-i",
        gpu_uuid,
        "--query-gpu=index",
        "--format=csv,noheader,nounits",
    )
    attempts = []
    for interpreter in interpreters:
        worker_detail = job_dir / f"vllm-{interpreter.parent.parent.name}.json"
        worker_log = worker_detail.with_suffix(".log")
        cache = job_dir / "vllm-cache"
        env = dict(
            os.environ,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=ordinal,
            FLAGMEGA_VLLM_GPU_UUID=gpu_uuid,
            PYTHONDONTWRITEBYTECODE="1",
            XDG_CACHE_HOME=str(cache),
            VLLM_CACHE_ROOT=str(cache / "vllm"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
            FLASHINFER_WORKSPACE_BASE=str(cache),
            CUDA_CACHE_PATH=str(cache / "cuda"),
            TMPDIR=str(job_dir),
            HF_HUB_OFFLINE="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
        )
        argv = [
            str(interpreter),
            str(Path(__file__).resolve()),
            "--vllm-worker",
            "--runs",
            str(runs),
            "--detail-json",
            str(worker_detail),
        ]
        print(f"Running {shlex.join(argv)} (log: {worker_log})", flush=True)
        with worker_log.open("w") as log:
            process = subprocess.run(
                argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        attempts.append(
            {
                "command": shlex.join(argv),
                "exit_code": process.returncode,
                "log": str(worker_log),
            }
        )
        if process.returncode == 0:
            return dict(json.loads(worker_detail.read_text()), attempts=attempts)
    return {"status": "failed", "attempts": attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--detail-json", required=True, type=Path)
    parser.add_argument("--vllm-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    if args.vllm_worker:
        run_vllm(args.runs, args.detail_json)
        return
    if args.runs_json is None:
        parser.error("--runs-json is required")
    if Path(sys.executable).resolve() != HAZY_PYTHON.resolve():
        os.execv(str(HAZY_PYTHON), [str(HAZY_PYTHON), *sys.argv])

    command = shlex.join([sys.executable, *sys.argv])
    detail = run_hazy(args.runs, args.runs_json, args.detail_json, command)
    detail["vllm"] = local_vllm(
        args.runs,
        args.detail_json.resolve().parent,
        detail["environment"]["gpu_uuid"],
    )
    write_json(args.detail_json, detail)
    print(
        f"Hazy matched runs (tokens/s): {detail['matched_32_to_256']['runs']}",
        flush=True,
    )
    print(f"vLLM status: {detail['vllm']['status']}", flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
