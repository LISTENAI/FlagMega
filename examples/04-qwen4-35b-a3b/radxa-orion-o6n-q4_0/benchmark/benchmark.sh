#!/bin/bash
# In-process Qwen4-35B-A3B Q4_0 llama-bench, the target measurement configuration
# (k15 = int8 activations +
# --fused-hc-norm + --ple-table-input). Build the artifact first with build_ggml.py
# (--model qwen4 --fused-hc-norm --ple-table-input --workers 8), then run this.
#
# External dependencies (NOT in this repo; provision them on the board):
#   B          build-kai llama-bench bin dir (llama.cpp built clang-19 + KleidiAI, unmodified)
#   PROVIDER   ggml-flagos cpu-aarch64 provider DSO (libggml-flagos.so, separate repo)
#   RT_LIB     libflagmega_rt.so (FlagMega runtime, from the artifact build)
#   GGUF       Qwen4-35B-A3B-Q4_0.gguf (llama.cpp qwen4exp, 29.95 GiB)
#   OUT        build_ggml.py output dir holding ggml-cpu.manifest + share.map + programs
#
# Hard run conditions (deviating from these invalidates the measurement):
#   * WORKERS=8 and CORES=0,1,6-11: the 8 Cortex-A720 big cores, avoiding the 4 A520 little
#     cores. FLAGOS_CPU_AARCH64_FM_WORKERS=8 selects an 8-worker team at runtime (valid on any
#     artifact compiled with --workers >= 8); top_k=8 % 8 == 0 enables the MoE slot-local fast
#     path. worker=12 oversubscribes the 8 cores AND disables slot-local (8 % 12 != 0): ~10x slower.
#   * POOL=file + RDATA_POPULATE=1: the 18.74 GiB rdata pool is MADV_POPULATE_READ fully resident.
#   * pp WILLNEED=1 / tg WILLNEED=0 (N8); tg FTT_CPU_TRACE=1 (P4, steady64 launch median).
#   * OMP_WAIT_POLICY=passive: ggml-cpu threads sleep between graphs so FM launches own the cores.
#   * 1 pp512 warmup (discarded) + ROUNDS rounds of pp512/tg128 alternating, each -r REPS.
#
# Override any path/parameter via the environment, e.g.:
#   OUT=~/q4_0-real/pr33-ggml4k15 B=~/clean/llama.cpp-qwen4/build-kai/bin \
#   PROVIDER=~/clean/ggml-flagos-fm/build/bin/libggml-flagos.so \
#   RT_LIB=~/q4_0-real/pr33-libflagmega_rt.so \
#   GGUF=~/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf bash benchmark/benchmark.sh
set -euo pipefail
OUT=${OUT:-$HOME/q4_0-real/pr33-ggml4k15}
B=${B:-$HOME/clean/llama.cpp-qwen4/build-kai/bin}
GGUF=${GGUF:-$HOME/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf}
PROVIDER=${PROVIDER:-$HOME/clean/ggml-flagos-fm/build/bin/libggml-flagos.so}
RT_LIB=${RT_LIB:-$HOME/q4_0-real/pr33-libflagmega_rt.so}
LOG=${LOG:-$HOME/q4_0-real/pr33-bench-logs}
WORKERS=${WORKERS:-8}
CORES=${CORES:-0,1,6-11}
ROUNDS=${ROUNDS:-3}
REPS=${REPS:-3}

for f in "$B/llama-bench" "$PROVIDER" "$RT_LIB" "$GGUF" "$OUT/ggml-cpu.manifest" "$OUT/share.map"; do
  [ -e "$f" ] || { echo "missing dependency: $f" >&2; exit 1; }
done

export GGML_BACKEND_PATH=$PROVIDER
export FLAGMEGA_RT_LIBRARY=$RT_LIB
export FLAGOS_CPU_AARCH64_FM_MANIFEST=$OUT/ggml-cpu.manifest
export FLAGOS_CPU_AARCH64_SHARE_MAP=$OUT/share.map
export FLAGOS_CPU_AARCH64_POOL=file FTT_MOE_SCHEDULE=slot FTT_PREFILL_RELAXED=1
export OMP_WAIT_POLICY=passive FLAGOS_CPU_AARCH64_RDATA_POPULATE=1 FTT_PF_BYTES=32768
export FTT_MOE_TAIL=15 FTT_CPU_BALANCE_TAIL=15
export FLAGOS_CPU_AARCH64_FM_WORKERS=$WORKERS
mkdir -p "$LOG"
common=(-m "$GGUF" -ngl 99 -ot ".*=FlagOS:CPU-AArch64:0" -fa on -ctk bf16 -ctv bf16 -t "$WORKERS" -o md)

# A non-zero llama-bench exit, or the provider's "FM_MANIFEST is set but unusable"
# fallback to llama.cpp kernels, invalidates the measurement: report and stop rather
# than silently continuing to BENCH_DONE with bad numbers.
check_bench_log() {  # $1 = log file, $2 = label, $3 = llama-bench exit code
  if [ "$3" -ne 0 ]; then
    echo "$2: llama-bench failed (exit $3)" >&2
    tail -n 20 "$1" >&2
    exit "$3"
  fi
  if grep -q "FM_MANIFEST is set but unusable" "$1"; then
    echo "$2: provider fell back to llama.cpp kernels (FM_MANIFEST unusable); result invalid" >&2
    exit 1
  fi
}

echo "=== warmup pp512 (discarded) ==="
rc=0
FLAGOS_CPU_AARCH64_PLE_WILLNEED=1 taskset -c "$CORES" "$B/llama-bench" "${common[@]}" -r 1 -p 512 -n 0 > "$LOG/warmup_pp512.log" 2>&1 || rc=$?
check_bench_log "$LOG/warmup_pp512.log" "warmup pp512" "$rc"
tail -3 "$LOG/warmup_pp512.log"
for r in $(seq 1 "$ROUNDS"); do
  echo "=== round $r pp512 (WILLNEED=1, -r $REPS) ==="
  rc=0
  FLAGOS_CPU_AARCH64_PLE_WILLNEED=1 taskset -c "$CORES" "$B/llama-bench" "${common[@]}" -r "$REPS" -p 512 -n 0 > "$LOG/r${r}_pp512.log" 2>&1 || rc=$?
  check_bench_log "$LOG/r${r}_pp512.log" "round $r pp512" "$rc"
  tail -4 "$LOG/r${r}_pp512.log"
  echo "=== round $r tg128 (WILLNEED=0, TRACE=1, -r $REPS) ==="
  rc=0
  FLAGOS_CPU_AARCH64_PLE_WILLNEED=0 FTT_CPU_TRACE=1 taskset -c "$CORES" "$B/llama-bench" "${common[@]}" -r "$REPS" -p 0 -n 128 > "$LOG/r${r}_tg128.log" 2>&1 || rc=$?
  check_bench_log "$LOG/r${r}_tg128.log" "round $r tg128" "$rc"
  tail -4 "$LOG/r${r}_tg128.log"
done
echo "BENCH_DONE"