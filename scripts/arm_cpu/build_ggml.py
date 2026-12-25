# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One command from the Qwen3.5-35B-A3B Q4_0 GGUF to a FlagMega build the ggml-flagos cpu-aarch64 provider loads
(llama.cpp is the process and owns the weights, the KV cache and the GDN state):

    python build_ggml.py --out OUT [--context 2048] [--prefill-sizes 512,128,32,8] [--all-logits]
    python build_ggml.py --model qwen4 --out OUT [--context 2048]   # qwen4exp (HC+PLE), compile_program.py backend

1. OUT/decode and OUT/prefill<N>: FlagMega CPU artifacts (cpu-worker/v1, int8 activations) with llama.cpp's KV
   layout, one block of --context cells (prefill_probe.py compile). The prefill artifacts' rdata.bin is the decode
   artifact's (same image SHA-256): they are hard-linked to it, one copy on disk.
2. OUT/share.map: where llama.cpp's GGUF tensors live in that image (flagmega.export.shared_weights map).
3. OUT/ggml-cpu.manifest: the programs, their arguments and roles (flagmega.export.ggml_cpu).

Run llama.cpp with FLAGOS_CPU_AARCH64_FM_MANIFEST=OUT/ggml-cpu.manifest FLAGOS_CPU_AARCH64_SHARE_MAP=OUT/share.map,
-c <= --context, -fa on, -ctk bf16 -ctv bf16, -np 1 (see the provider's README). --all-logits: every prefill row's
logits (llama-perplexity).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QWEN4_RECIPE = HERE.parents[1] / "examples/04-qwen4-35b-a3b/radxa-orion-o6n-q4_0/compile_program.py"
GGUF = Path(os.environ.get("FLAGMEGA_GGUF", Path.home() / "models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf"))


def compile_program(out: Path, tokens: int, context: int, all_logits: bool, model: str = "qwen35",
                    fused_hc_norm: bool = False, ple_table_input: bool = False, workers: int = 8,
                    rdata_cache: Path | None = None):
    work = out / ".work"
    name = "decode" if tokens == 1 else f"prefill{tokens}"
    started = time.time()
    if model == "qwen4":
        # Qwen4 (qwen4exp) compiles through compile_program.py: Qwen4GgufImporter, verify_module,
        # int8 activations and a shared rdata cache so the 29.5 GiB image is packed once.
        cmd = [sys.executable, str(QWEN4_RECIPE), "--gguf", str(GGUF),
               "--phase", "decode" if tokens == 1 else "prefill", "--tokens", str(tokens),
               "--num-blocks", "1", "--block-size", str(context), "--int8-activations",
               "--workers", str(workers),
               "--rdata-cache", str(rdata_cache or work / "rdata-cache"), "--out", str(work / name)]
        if fused_hc_norm:
            cmd.append("--fused-hc-norm")
        if ple_table_input:
            cmd.append("--ple-table-input")
        if all_logits and tokens > 1:
            cmd.append("--all-logits")
        proc = subprocess.run(cmd, env=dict(os.environ), capture_output=True, text=True)
        if proc.returncode != 0 or "COMPILE DONE" not in proc.stdout:
            raise SystemExit(proc.stdout[-4000:] + proc.stderr[-4000:])
        src = work / name
    else:
        env = dict(os.environ, FLAGMEGA_GGUF=str(GGUF), FLAGMEGA_NUM_BLOCKS="1",
                   FLAGMEGA_BLOCK_SIZE=str(context),
                   FLAGMEGA_WORKERS=str(workers))
        env.pop("PROBE_ALL_LOGITS", None)
        if tokens > 1:
            env["PROBE_ONLY_PREFILL"] = "1"
            env.pop("PROBE_ONLY_DECODE", None)
            if all_logits:
                env["PROBE_ALL_LOGITS"] = "1"
        else:
            env["PROBE_ONLY_DECODE"] = "1"
            env.pop("PROBE_ONLY_PREFILL", None)
        # prefill_probe compiles decode and prefill-N into <work>/full/{decode,prefill<N>}; one at a time here
        proc = subprocess.run([sys.executable, str(HERE / "prefill_probe.py"), "compile", str(work), "--layer", "-1",
                               "--tokens", str(max(tokens, 2))], env=env, capture_output=True, text=True)
        if proc.returncode != 0 or "FAILED" in proc.stdout:
            raise SystemExit(proc.stdout[-4000:] + proc.stderr[-4000:])
        src = work / "full" / name
    dst = out / name
    if dst.exists():
        raise SystemExit(f"{dst} exists; remove it first")
    src.rename(dst)
    print(f"   {name}: {time.time() - started:.0f} s", flush=True)
    return dst


def link_rdata(decode: Path, prefill: Path):
    a = json.loads((decode / "artifact/assets/rdata.index.json").read_text())
    b = json.loads((prefill / "artifact/assets/rdata.index.json").read_text())
    if a["sha256"] != b["sha256"] or a["nbytes"] != b["nbytes"]:
        raise SystemExit(f"{prefill}: its rdata image differs from {decode}'s")
    target = prefill / "artifact/assets/rdata.bin"
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        linked = Path(staging) / target.name
        os.link(decode / "artifact/assets/rdata.bin", linked)
        linked.replace(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context", type=int, default=2048, help="KV cells (a multiple of 256)")
    ap.add_argument("--prefill-sizes", default="512,128,32,8", help="tokens per prefill call, largest first")
    ap.add_argument("--rdata-cache", type=Path, help="reuse packed readonly weights for Qwen4 builds")
    ap.add_argument("--all-logits", action="store_true")
    ap.add_argument("--skip-compile", action="store_true", help="steps 2-3 on an existing OUT")
    ap.add_argument("--model", choices=("qwen35", "qwen4"), default="qwen35",
                    help="qwen35: Qwen3.5 MoE hybrid (prefill_probe.py); qwen4: qwen4exp HC+PLE (compile_program.py)")
    ap.add_argument("--gguf", type=Path, default=None, help="checkpoint GGUF (default: the model's Q4_0 GGUF)")
    ap.add_argument("--fused-hc-norm", action="store_true", help="qwen4: opt-in hc_norm + hc_gate_scale fusion (k15)")
    ap.add_argument("--ple-table-input", action="store_true",
                    help="qwen4: keep the PLE n-gram table in the GGUF (host-gathered), not in rdata")
    ap.add_argument("--workers", type=int, default=8,
                    help="cpu-worker/v1 team size baked into the artifact (default 8 = the A720 big cores; "
                         "manifest policy must match the run's FLAGOS_CPU_AARCH64_FM_WORKERS)")
    args = ap.parse_args()
    global GGUF
    if args.gguf is not None:
        GGUF = args.gguf.expanduser()
    elif args.model == "qwen4" and "FLAGMEGA_GGUF" not in os.environ:
        GGUF = Path(os.environ.get("FLAGMEGA_QWEN4_GGUF", Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf"))
    if args.context < 256 or args.context % 256:
        ap.error("--context must be a positive multiple of 256")
    if args.rdata_cache is not None and args.model != "qwen4":
        ap.error("--rdata-cache is supported for Qwen4 builds")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sizes = [int(n) for n in args.prefill_sizes.split(",") if n]
    if any(not 1 < size <= args.context for size in sizes) or len(sizes) != len(set(sizes)):
        ap.error("--prefill-sizes must contain distinct token counts between 2 and --context")
    programs = [out / "decode"] + [out / f"prefill{n}" for n in sizes]
    if not args.skip_compile:
        print(f"== 1. FlagMega artifacts (llama.cpp KV layout, {args.model})", flush=True)
        compile_program(out, 1, args.context, False, model=args.model,
                        fused_hc_norm=args.fused_hc_norm, ple_table_input=args.ple_table_input,
                        workers=args.workers, rdata_cache=args.rdata_cache)
        for n in sizes:
            compile_program(out, n, args.context, args.all_logits, model=args.model,
                            fused_hc_norm=args.fused_hc_norm, ple_table_input=args.ple_table_input,
                            workers=args.workers, rdata_cache=args.rdata_cache)
    for program in programs:
        subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(program / "artifact")], check=True)
    if not args.skip_compile:
        for prefill in programs[1:]:
            link_rdata(programs[0], prefill)
    print("== 2. share map", flush=True)
    from flagmega.export.shared_weights import build_share_map, write_share_map
    write_share_map(build_share_map(programs[0] / "artifact", GGUF), out / "share.map")
    print("== 3. manifest", flush=True)
    from flagmega.export.ggml_cpu import export
    lines = export(programs, out / "share.map", out / "ggml-cpu.manifest")
    print("\n".join(line for line in lines if not line.startswith("arg ")))
    print("BUILD_GGML_DONE", flush=True)


if __name__ == "__main__":
    main()
