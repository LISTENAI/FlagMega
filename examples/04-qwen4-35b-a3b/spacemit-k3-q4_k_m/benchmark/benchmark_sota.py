# SPDX-License-Identifier: Apache-2.0
"""Measure the installed K3 llama.cpp builds over SSH using the board's GGUF.

Run with --job-dir (or FLAGMEGA_JOB_DIR). Each invocation keeps the original
llama-bench JSON and stderr, plus a timestamped onboard thermal trace.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import time


SSH = ["ssh", "-o", "BatchMode=yes", "baai-k3"]
HERE = Path(__file__).resolve().parent
MODEL = (
    "/mnt/nvme/models/ggml-org-Q4_K_M/"
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
)
OFFICIAL_REVISION = "a6d4a241a9e875d96d299738b2e7bb471d520a7b"
STACKS = {
    "spacemit": (
        "/mnt/nvme/mtmd-a6d4a241/build/bin",
        None,
        f"spacemit-com/llama.cpp@{OFFICIAL_REVISION} (SPACEMIT0)",
    ),
    "flagos": (
        "/mnt/nvme/ggml-flagos-qwen4/build-spacemit/bin",
        "libggml-flagos.so",
        "ggml-flagos-qwen4 + llama.cpp (FlagOS:SpacemiT:0)",
    ),
    "flagos-fb09cbc": (
        "/home/baai/p55-checkpoint/build-A-fb09cbc/bin",
        "libggml-flagos.so",
        "ggml-flagos checkpoint A (fb09cbc) + llama.cpp (FlagOS:SpacemiT:0)",
    ),
}
TEMP = "/sys/class/thermal/thermal_zone0/temp"
CORPUS = "/home/baai/ppl.txt"
PPL_LOG = "/mnt/nvme/k3_2b_accept_q4km.log"
PPL_BUILD = STACKS["flagos"][0]
CPU_STATE = (
    "for p in /sys/devices/system/cpu/cpufreq/policy*; do "
    "for f in related_cpus scaling_governor scaling_min_freq scaling_max_freq "
    'scaling_cur_freq; do printf "%s " "$p/$f"; cat "$p/$f"; done; done'
)
MONITOR = r"""
import json
import pathlib
import re
import subprocess
import sys
import threading
import time

thermal = pathlib.Path(sys.argv[1])
command = sys.argv[2:]
start = time.monotonic_ns()

def sample(event):
    temp = int(thermal.read_text())
    record = {"elapsed_ns": time.monotonic_ns() - start, "temp_millic": temp, "event": event}
    print("THERMAL " + json.dumps(record), file=sys.stderr, flush=True)

sample("before")
with subprocess.Popen(command, stderr=subprocess.PIPE, text=True, errors="replace") as run:
    def copy_progress():
        for line in run.stderr:
            progress = re.fullmatch(r"llama-bench: benchmark (\d+/\d+): (?:prompt|generation) run (\d+/\d+)\n", line)
            if progress:
                sample(line.strip())
            sys.stderr.write(line)
            sys.stderr.flush()

    reader = threading.Thread(target=copy_progress)
    reader.start()
    while True:
        try:
            status = run.wait(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            sample("periodic")
    sample("after")
    reader.join()
sys.exit(status)
"""
REFERENCE = r"""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

corpus = Path(sys.argv[1])
command = sys.argv[2:]
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
command += ["--port", str(port)]
address = f"http://127.0.0.1:{port}"

def request(endpoint, payload=None, timeout=600):
    body = None if payload is None else json.dumps(payload).encode()
    query = Request(address + endpoint, body, {"Content-Type": "application/json"})
    with urlopen(query, timeout=timeout) as response:
        return json.load(response)

tokenizer_options = {"add_special": False, "parse_special": False}

def tokenize(text):
    return request("/tokenize", {"content": text, **tokenizer_options})["tokens"]

def prompt_prefix(text, length):
    tokens = tokenize(text)[:length]
    prefix = request("/detokenize", {"tokens": tokens})["content"]
    if len(tokens) != length or tokenize(prefix) != tokens or not text.startswith(prefix):
        raise ValueError(f"could not round-trip the {length}-token source prefix")
    return prefix, tokens

def greedy(tokens, count):
    params = {
        "prompt": tokens,
        "n_predict": count,
        "temperature": 0,
        "seed": 0,
        "samplers": ["temperature"],
        "cache_prompt": False,
        "return_tokens": True,
        "stream": False,
    }
    responses = [request("/completion", params) for _ in range(2)]
    output = responses[0]["tokens"]
    for response in responses:
        if (response["tokens"] != output or len(output) != count
                or response["tokens_evaluated"] != len(tokens)):
            raise RuntimeError(
                f"invalid or nondeterministic completion for {len(tokens)} input IDs: "
                f"{len(response['tokens'])} output IDs, stop_type={response.get('stop_type')}"
            )
    return {"request": params, "responses": responses, "tokens": output}

with subprocess.Popen(command, stdout=sys.stderr) as server:
    try:
        deadline = time.monotonic() + 600
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"llama-server exited: {server.returncode}")
            try:
                if request("/health", timeout=2).get("status") == "ok":
                    break
            except (URLError, TimeoutError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("llama-server never became healthy")
            time.sleep(1)

        corpus_bytes = corpus.read_bytes()
        short_source = (
            "Here is a list of the most important scientific discoveries in history, "
            "in chronological order:"
        )
        cases = {}
        for length, count, source in (
            (16, 32, short_source),
            (512, 128, corpus_bytes.decode("utf-8")[:8192]),
        ):
            text, tokens = prompt_prefix(source, length)
            cases[length] = {"text": text, "prompt_tokens": tokens, **greedy(tokens, count)}
        print(json.dumps({"server_command": command, "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
                          "tokenizer_options": tokenizer_options, "cases": cases}))
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
"""


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def remote(command):
    return subprocess.check_output([*SSH, command], text=True).strip()


def bench_command(stack, options, *, cpu_only=False):
    directory, backend, _ = STACKS[stack]
    env = ["env", "-u", "GGML_BACKEND_PATH"]
    if backend:
        env.append(f"GGML_BACKEND_PATH={directory}/{backend}")
    else:
        enabled = "0" if cpu_only else "1"
        env.append(f"GGML_SPACEMIT_BACKEND={enabled}")
    return [*env, f"{directory}/llama-bench", *options]


def scenarios(path, expected, repetitions):
    rows = json.loads(path.read_text())
    by_shape = {(row["n_prompt"], row["n_gen"]): row for row in rows}
    if len(rows) != len(expected) or set(by_shape) != set(expected):
        raise ValueError(f"{path}: unexpected llama-bench scenarios")
    results = {}
    for shape, name in expected.items():
        row = by_shape[shape]
        ns = row["samples_ns"]
        ts = row["samples_ts"]
        if len(ns) != repetitions or len(ts) != repetitions or any(value <= 0 for value in ns):
            raise ValueError(f"{path}: incomplete samples for {name}")
        runs = [sum(shape) * 1e9 / value for value in ns]
        if not all(math.isclose(raw, measured, rel_tol=1e-5) for raw, measured in zip(ts, runs)):
            raise ValueError(f"{path}: mismatched sample durations and rates for {name}")
        results[name] = {
            "runs": runs,
            "median": median(runs),
            "samples_ns": ns,
            "samples_ts": ts,
        }
    return results


def run_bench(job, name, stack, options, expected, repetitions, device):
    args = bench_command(
        stack, ["-m", MODEL, "-lm", "mmap", "-lzm", "on", "-t", "8",
                "-r", str(repetitions), "-o", "json", "-v", "--progress", *options],
        cpu_only=device is None,
    )
    command = [*SSH, shlex.join(["python3", "-c", MONITOR, TEMP, *args])]
    attempt = 1
    stem = name
    while (job / f"{stem}.stderr.log").exists():
        attempt += 1
        stem = f"{name}-attempt{attempt}"
    output_path = job / f"{stem}.stdout.json"
    log_path = job / f"{stem}.stderr.log"
    print(f"{name}: {shlex.join(args)}", flush=True)
    with output_path.open("w") as output, log_path.open("w") as log:
        status = subprocess.run(command, stdout=output, stderr=log, check=False).returncode
    if status:
        raise RuntimeError(f"{name}: benchmark exited {status}. See {log_path}")
    log = log_path.read_text()
    if device and f"using device {device}" not in log:
        raise RuntimeError(f"{name}: expected active device {device}. See {log_path}")
    if device:
        buffer = "SPACEMIT" if stack == "spacemit" else "FlagOS:SpacemiT"
        allocated = re.findall(rf"{buffer} model buffer size\s*=\s*(\d+\.\d+) MiB", log)
        if not any(float(size) > 0 for size in allocated):
            raise RuntimeError(f"{name}: no model weights on {device}. See {log_path}")
    if not device and "using device SPACEMIT0" in log:
        raise RuntimeError(f"{name}: accelerator active in CPU-only check")
    thermal = [json.loads(line.removeprefix("THERMAL ")) for line in log.splitlines()
               if line.startswith("THERMAL ")]
    return scenarios(output_path, expected, repetitions), {
        "command": shlex.join([*SSH, shlex.join(args)]),
        "raw_json": output_path.name,
        "stderr_log": log_path.name,
        "temperature_before_millic": thermal[0]["temp_millic"],
        "temperature_after_millic": next(item["temp_millic"] for item in thermal
                                        if item["event"] == "after"),
        "temperature_peak_millic": max(item["temp_millic"] for item in thermal),
        "thermal_trace": thermal,
    }


def repetition_temperatures(record, job):
    invocation, = record["invocations"]
    trace = sorted(invocation["thermal_trace"], key=lambda sample: sample["elapsed_ns"])
    progress = {}
    for sample in trace:
        match = re.fullmatch(
            r"llama-bench: benchmark (\d+)/\d+: (?:prompt|generation) run (\d+)/\d+",
            sample["event"],
        )
        if match:
            progress.setdefault(tuple(map(int, match.groups())), sample)
    rows = json.loads((job / invocation["raw_json"]).read_text())
    names = {(512, 0): "pp512", (0, 128): "tg128", (512, 128): "pp512+tg128"}
    for index, row in enumerate(rows, start=1):
        scenario = record["scenarios"][names[row["n_prompt"], row["n_gen"]]]
        pairs = []
        for repetition, duration in enumerate(scenario["samples_ns"], start=1):
            before = progress[index, repetition]
            estimated_end = before["elapsed_ns"] + duration
            after = next((sample for sample in trace if sample["elapsed_ns"] >= estimated_end), trace[-1])
            pairs.append({"start_progress_read": before, "first_read_near_end": after})
        scenario["temperature_per_repetition"] = pairs


def stack_identity(stack):
    directory, backend, label = STACKS[stack]
    version = remote(shlex.join(bench_command(stack, ["--version"])) + " 2>&1")
    help_output = remote(shlex.join(bench_command(stack, ["--help"])) + " 2>&1")
    devices = remote(shlex.join(bench_command(stack, ["--list-devices"])) + " 2>&1")
    backend_libs = f"{backend} libflagos-provider-spacemit.so" if backend else "libggml-spacemit.so"
    hashes = remote(
        f"cd {shlex.quote(directory)} && "
        "sha256sum llama-bench libllama-bench-impl.so libllama-common.so "
        "libllama.so libggml.so libggml-base.so libggml-cpu.so " + backend_libs
    )
    cmake = remote(
        f"cd {shlex.quote(directory)}/.. && "
        "grep -E '^(CMAKE_(HOME_DIRECTORY|CXX_COMPILER|BUILD_TYPE)|GGML_(SPACEMIT|FLAGOS|NATIVE)):' CMakeCache.txt"
    )
    source_revision = None
    if stack == "spacemit":
        source_revision = remote("git -C /mnt/nvme/mtmd-a6d4a241 rev-parse HEAD")
        if source_revision != OFFICIAL_REVISION or f"commit {OFFICIAL_REVISION[:7]})" not in version:
            raise RuntimeError(f"unexpected official build version: {version}")
    bench_hash = hashes.split()[0]
    software = f"{label}, {directory}/llama-bench (SHA-256 {bench_hash})"
    return {"software": software, "version": version, "source_revision": source_revision,
            "help": help_output, "devices": devices, "sha256sum": hashes, "cmake": cmake}


def benchmark(job, repetitions, stacks, ubatch):
    environment = {
        "host": SSH[-1],
        "uname": remote("uname -a"),
        "cpu_topology": remote("LC_ALL=C lscpu && LC_ALL=C lscpu -e"),
        "boot_id": remote("cat /proc/sys/kernel/random/boot_id"),
        "cpu_frequency_before": remote(CPU_STATE),
        "model_shards": remote(f"stat -c '%n %s %y' {shlex.quote(str(Path(MODEL).parent))}/*.gguf"),
        "temperature_sensor": TEMP,
        "cooldown_seconds": 15,
        "clock": "K3 system monotonic clock for temperature trace. llama-bench samples_ns for rates.",
        "temperature_alignment": "Progress marker at repetition start, then first thermal reading "
                                 "at or beyond marker time plus samples_ns; traces sampled every ~250 ms",
    }
    all_stacks = {}
    for index, stack in enumerate(stacks):
        identity = stack_identity(stack)
        if index or any((job / f"{other}-record.json").exists() for other in STACKS if other != stack):
            time.sleep(environment["cooldown_seconds"])
        device = "SPACEMIT0" if stack == "spacemit" else "FlagOS:SpacemiT:0"
        config = ["-ngl", "99", "-dev", device, "-ub", str(ubatch or (128 if stack == "spacemit" else 512))]
        measured, invocation = run_bench(
            job, f"{stack}-bench", stack, [*config, "-p", "512", "-n", "128", "-pg", "512,128"],
            {(512, 0): "pp512", (0, 128): "tg128", (512, 128): "pp512+tg128"}, repetitions, device,
        )
        record = {**identity, "scenarios": measured, "invocations": [invocation],
                  "boot_id": environment["boot_id"]}
        write_json(job / f"{stack}-record.json", record)
        print(f"{stack}: {measured}", flush=True)

    all_stacks = {stack: json.loads((job / f"{stack}-record.json").read_text())
                  for stack in STACKS if (job / f"{stack}-record.json").is_file()}
    if set(all_stacks) != set(STACKS):
        return
    for record in all_stacks.values():
        if any(len(scenario["runs"]) != repetitions for scenario in record["scenarios"].values()):
            raise ValueError("previous stack measurements use a different repetition count")
        repetition_temperatures(record, job)
    environment["stack_invocations"] = {
        stack: {
            "software": record["software"],
            "version": record["version"],
            "sha256sum": record["sha256sum"],
            **{key: value for key, value in record["invocations"][0].items() if key != "thermal_trace"},
        }
        for stack, record in all_stacks.items()
    }
    time.sleep(environment["cooldown_seconds"])
    try:
        cpu, cpu_run = run_bench(job, "spacemit-cpu-check", "spacemit",
                                ["-ngl", "0", "-dev", "none", "-p", "0", "-n", "8"],
                                {(0, 8): "tg8"}, 1, None)
        environment["cpu_sanity_check"] = {"scenarios": cpu, "invocation": cpu_run, "status": "passed"}
    except (RuntimeError, ValueError) as error:
        environment["cpu_sanity_check"] = {"status": "failed", "error": str(error)}
    environment["cpu_frequency_after"] = remote(CPU_STATE)
    if (job / "spacemit-ub512-reboot.stderr.log").is_file():
        environment["interrupted_attempt"] = {
            "stderr_log": "spacemit-ub512-reboot.stderr.log",
            "system_log": "k3-reboot.log",
            "observation": "SSH disconnected during official pp512 warmup and K3 boot ID changed. "
                           "Completed SPACEMIT0 timings use ubatch 128.",
            "command": shlex.join(bench_command("spacemit", [
                "-m", MODEL, "-lm", "mmap", "-lzm", "on", "-t", "8", "-r", "3", "-o", "json",
                "-v", "--progress", "-ngl", "99", "-dev", "SPACEMIT0", "-p", "512", "-n", "128",
            ])),
        }
    winner = max(all_stacks, key=lambda key: all_stacks[key]["scenarios"]["tg128"]["median"])
    selected = all_stacks[winner]
    runs = selected["scenarios"]["tg128"]["runs"]
    write_json(job / "runs.json", {
        "hardware": "SpacemiT K3 (baai-k3)",
        "model": MODEL,
        "mtp": False,
        "metric": "tokens_per_s",
        "unit": "tokens/s",
        "boundary": "llama-bench tg128, 128 batch-one decode iterations at depth 0, "
                    "excluding model load, warmup and prompt prefill",
        "software": selected["software"],
        "selected_stack": winner,
        "rate_source": "Timed token count divided by each samples_ns duration. Original samples_ts retained.",
        "runs": runs,
        "runs_ms": [1000.0 / rate for rate in runs],
        "scenarios": selected["scenarios"],
        "environment": environment,
        "all_stacks": all_stacks,
    })


def cached_perplexity(job):
    log = remote(f"cat {shlex.quote(PPL_LOG)}")
    (job / "cpu-ppl-acceptance.log").write_text(log + "\n")
    match = re.search(r"cache hit \(([^/)]+\.json)\): CPU PPL = (\d+\.\d+)", log)
    if match is None:
        return None
    cache_name, reported_ppl = match.groups()
    cache = f"/home/baai/ci-cache/ppl/{cache_name}"
    data = json.loads(remote(f"cat {shlex.quote(cache)}"))
    if data["model"] != Path(MODEL).name or data["cpu_ppl"] != float(reported_ppl):
        raise ValueError("CPU perplexity cache does not match its acceptance log")
    producer_log = str(Path(PPL_BUILD).parent / f"logs-{Path(MODEL).stem}" / "ppl-disabled.err")
    producer = remote(f"cat {shlex.quote(producer_log)}")
    (job / "cpu-ppl-producer.log").write_text(producer + "\n")
    if f"Final estimate: PPL = {reported_ppl}" not in producer:
        raise ValueError("CPU perplexity cache does not match its producer log")
    return {
        "value": data["cpu_ppl"],
        "display_value": reported_ppl,
        "chunks": data["chunks"],
        "acceptance_log": PPL_LOG,
        "producer_log": producer_log,
        "cache": cache,
        "command": shlex.join([
            "env", "-u", "GGML_BACKEND_PATH", f"{PPL_BUILD}/llama-perplexity",
            "-m", MODEL, "--load-mode", "mmap", "--lazy-mode", "on", "-fit", "off",
            "-f", CORPUS, "-c", "512", "--chunks", str(data["chunks"]), "-lv", "4",
            "-t", "8", "-fa", "on", "--kl-divergence-base",
            cache.removesuffix(".json") + ".kld-base.bin.tmp",
        ]),
        "command_source": "Reconstructed from spacemit_check.py and the matching CPU producer log",
    }


def capture_reference(job, stack):
    directory, backend_library, _ = STACKS[stack]
    binary = f"{directory}/llama-server"
    device = "FlagOS:SpacemiT:0" if backend_library else "SPACEMIT0"
    backend_env = (f"GGML_BACKEND_PATH={directory}/{backend_library}" if backend_library
                   else "GGML_SPACEMIT_BACKEND=1")
    server = [
        "env", "-u", "GGML_BACKEND_PATH", backend_env, binary,
        "-m", MODEL, "-ngl", "99", "-dev", device, "-lm", "mmap", "-lzm", "on",
        "-fit", "off", "-t", "8", "-b", "512", "-ub", "128", "-c", "1024", "-np", "1",
        "-lv", "4", "--temp", "0", "--seed", "0",
        "--spec-type", "none", "--host", "127.0.0.1", "--no-webui",
    ]
    command = [*SSH, shlex.join(["python3", "-c", REFERENCE, CORPUS, *server])]
    output_path = job / f"{stack}-greedy-reference.stdout.json"
    log_path = job / f"{stack}-greedy-reference.stderr.log"
    print(f"Collecting greedy token IDs with {shlex.join(server)}", flush=True)
    with output_path.open("w") as output, log_path.open("w") as log:
        subprocess.run(command, stdout=output, stderr=log, check=True)
    write_reference(job, stack)


def write_reference(job, stack):
    directory, backend_library, label = STACKS[stack]
    binary = f"{directory}/llama-server"
    device = "FlagOS:SpacemiT:0" if backend_library else "SPACEMIT0"
    output_path = job / f"{stack}-greedy-reference.stdout.json"
    log_path = job / f"{stack}-greedy-reference.stderr.log"
    placement = (f"using device {device} (", f"is assigned to device {device} but")
    backend_evidence = [line for line in log_path.read_text().splitlines()
                        if any(marker in line for marker in placement)]
    if not backend_evidence:
        raise RuntimeError(f"reference did not use {device}. See {log_path}")
    capture = json.loads(output_path.read_text())
    cases = capture["cases"]
    commands = {
        "server": shlex.join(capture["server_command"]),
        "tokenize": {"endpoint": "/tokenize", **capture["tokenizer_options"]},
        "complete": {length: {"endpoint": "/completion", **case["request"]}
                     for length, case in cases.items()},
    }
    prompts = {
        **{length: case["prompt_tokens"] for length, case in cases.items()},
        "prompt_text": {length: case["text"] for length, case in cases.items()},
        "tokenizer": f"{label} /tokenize",
        "tokenizer_options": capture["tokenizer_options"],
        "long_prompt_source": {
            "path": CORPUS, "sha256": capture["corpus_sha256"], "selection": "first 512 tokens",
        },
    }
    reference = {
        "llama_cpp_revision": OFFICIAL_REVISION if stack == "spacemit" else None,
        "software": label,
        "llama_server_sha256": remote(f"sha256sum {shlex.quote(binary)}").split()[0],
        "host": SSH[-1],
        "backend": device,
        "backend_evidence": backend_evidence,
        "checkpoint": MODEL,
        "temperature": 0,
        "seed": 0,
        "mtp": False,
        "identical_cold_prompt_completions_per_case": 2,
        "commands": commands,
        **{length: {"first_token": case["tokens"][0], "tokens": case["tokens"]}
           for length, case in cases.items()},
    }
    ppl = cached_perplexity(job)
    if ppl is not None:
        reference["cpu_perplexity"] = ppl
    write_json(HERE / "prompts.json", prompts)
    write_json(HERE / "reference_tokens.json", reference)


def publish_result(job):
    runs = json.loads((job / "runs.json").read_text())
    reference = json.loads((HERE / "reference_tokens.json").read_text())
    stack_notes = []
    for key, stack in runs["all_stacks"].items():
        scenarios = stack["scenarios"]
        pp = scenarios["pp512"]["median"]
        tg = scenarios["tg128"]["median"]
        pg = scenarios["pp512+tg128"]["median"]
        stack_notes.append(
            f"{key} ({stack['software']}) measured medians pp512={pp:.6f}, tg128={tg:.6f}, "
            f"combined pp512+tg128={pg:.6f} tokens/s. All repetitions are in runs.json."
        )
    ppl = reference.get("cpu_perplexity")
    if ppl:
        stack_notes.append(f"Cached CPU PPL {ppl['display_value']} from {ppl['acceptance_log']}.")
    stack_notes.append(
        "The primary tg128 row times synthetic batch-one decode at depth 0. "
        "The combined row includes both prompt evaluation and decode."
    )
    if "interrupted_attempt" in runs["environment"]:
        stack_notes.append(runs["environment"]["interrupted_attempt"]["observation"])
    changed = [HERE / filename for filename in ("benchmark_sota.py", "prompts.json", "reference_tokens.json")]
    repo = HERE.parents[3]
    write_json(job / "result.json", {
        "status": "succeeded",
        "summary": f"S0 K3 llama.cpp reference measured. Selected {runs['selected_stack']} by median "
                   f"tg128. The {reference['backend']} greedy fixtures matched on both captures.",
        "notes": "\n".join(stack_notes),
        "metrics": {"tg128_tokens_per_s": runs["scenarios"]["tg128"]["median"],
                    "pp512_tokens_per_s": runs["scenarios"]["pp512"]["median"]},
        "files_changed": [str(path.relative_to(repo)) for path in changed],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=os.environ.get("FLAGMEGA_JOB_DIR"))
    parser.add_argument("-r", "--repetitions", type=int, default=3)
    parser.add_argument("--phase", choices=("all", "benchmark", "reference"), default="all",
                        help="reference also writes result.json when runs.json is available")
    parser.add_argument("--stack", choices=STACKS, action="append",
                        help="measure the named stack only (repeat to select several)")
    parser.add_argument("--ubatch", type=int, help="override the selected stack's microbatch size")
    parser.add_argument("--reference-stack", choices=("spacemit", "flagos"), default="spacemit",
                        help="select the llama-server build for greedy reference capture")
    args = parser.parse_args()
    if args.job_dir is None or args.repetitions < 3:
        parser.error("provide a job directory and at least three repetitions")
    args.job_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "benchmark"):
        benchmark(args.job_dir, args.repetitions,
                  args.stack or ("flagos", "flagos-fb09cbc", "spacemit"), args.ubatch)
    if args.phase in ("all", "reference"):
        capture_reference(args.job_dir, args.reference_stack)
        if (args.job_dir / "runs.json").exists():
            publish_result(args.job_dir)


if __name__ == "__main__":
    main()
