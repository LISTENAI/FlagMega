# Qwen4-35B-A3B Q4_K_M Prefill + Decode (`pp512 / tg128`, No MTP) on SpacemiT K3

Dual-bucket (`ShapeBucket/v2`: `decode [1, 1]` eager static + `prefill [2, 512]` eager dynamic) native **C++/FTT** (`--target spacemit-k3 --codegen-backend cpp`) executable `flagmega.artifact/v3` for **Qwen4-35B-A3B-Q4_K_M** (30.63 GiB across 3 GGUF shards) on a single **SpacemiT K3** board (`31.3 GiB` RAM + NVMe SSD offloading for `11.5 GiB` `IQ4_NL` PLE tables and `540 MiB` `Q8_0` `token_embd`), **without MTP**.

- **Decode (`tg128` after 512-token prompt, greedy, no MTP)**: **`8.5094 tok/s`** median (**`117.52 ms/tok`**, `runs = [8.5094, 8.5171, 8.4868] tok/s`, clean main-checkout rebuild `winner-artifact` `c66166a78f907080`; Sprint 13 `5cc64539`: **`8.5127 tok/s`**, `117.47 ms/tok`, `[8.5156, 8.5052, 8.5127]`) — **`+21.90%`** over the previous S2 published winner (`6.9804 tok/s`), **`9.47x`** over S0 (`0.898 tok/s`), beating **all three `llama.cpp` stacks** on `baai-k3`: `ggml-flagos@fb09cbc` (`6.9037 tok/s`, **`+23.26%`**), `ggml-flagos-qwen4` (`6.7351 tok/s`, **`+26.34%`**), and official `spacemit-com/llama.cpp@a6d4a24` (`6.4664 tok/s`, **`+31.59%`**).
- **Decode Bandwidth Utilization on `baai-k3` (measured cold DRAM->TCM copy peak `31.27 GB/s`; single-op `k3_q8_0_linear` peak `32.23 GB/s`)**:
  - **Original Q4_K_M checkpoint active bytes (`3,363.60 MB/tok`, weights + FP16 GDN state + KV@avg576)**: **`28.62 GB/s`** (**`91.53%`** of `31.27 GB/s`; `88.81%` of `32.23 GB/s`).
  - **Actual packed DRAM bytes after load-time Q8 compaction (`3,131.10 MB/tok`)**: **`26.64 GB/s`** (**`85.21%`** of `31.27 GB/s`; `82.67%` of `32.23 GB/s`).
- **Prefill (`pp512`, greedy, no MTP)**: **`80.01 tok/s`** median (`runs = [80.10, 80.01, 79.96] tok/s`, `winner-artifact` `c66166a78f907080`; Sprint 13 `5cc64539`: **`80.02 tok/s`**, `[80.02, 80.02, 80.03]`) — **`79.5x`** over S0 (`1.006 tok/s`), **`+12.5%`** over `ggml-flagos-qwen4 + llama.cpp` (`71.13 tok/s`), **`+16.7%`** over `ggml-flagos@fb09cbc + llama.cpp` (`68.58 tok/s`), and **`2.40x`** over official `spacemit-com/llama.cpp@a6d4a24` (`33.39 tok/s`).
- **Numerics & Verification**: Under the user-relaxed PPL-only numerical gate (`finite_logits == true` and 128-token teacher-forced `relative_perplexity_delta <= 1.0%`), **`PASS`** on `baai-k3` — `native PPL = 1.079292` vs canonical CPU `llama.cpp` `1.077687` (**`relative_perplexity_delta = 0.1490%`**, `first_logit_cosine = 0.9886`, finite logits on all steps; note: does not re-certify the strict 32/32 exact greedy token / scan parity gate from S2 due to load-time Q8 compaction of F32 router + 4 BF16 projections and FP16 GDN state). `flagmega artifact verify` exit `0`, `flagmega lint --json` **`0` findings across `16` rules**, `ruff` / op stubs / docs links all green, **187 passed / 17 skipped** targeted K3/C++ tests, and protected `benchmark/*` files verified `6/6` SHA-256 unchanged by the independent GPT Verifier.

![Prefill backend comparison across prompt lengths](./figures/comparison-prefill.svg)

![Decode backend comparison across context depths](./figures/comparison-decode.svg)

![Optimization history](./figures/history.svg)

---

## 1. Hardware, Environment & Measurement Boundary

| Item | Value |
| --- | --- |
| **Board & SoC** | SpacemiT K3 (`baai-k3`), 8× X100 (`policy0`, locked `2.20 GHz`, `userspace`) + 8× A100 with IME2 & 384 KiB TCM/core (`policy8`, locked `1.80 GHz`, `userspace`), `32,828,820 KiB` (`31.3 GiB`) LPDDR5, 931 GB NVMe SSD |
| **OS & Toolchain** | Linux `6.18.3-generic #1.0.5.4 SMP PREEMPT_DYNAMIC riscv64`, `riscv64-linux-gnu-g++-15` (`Bianbu 15.2.0`), `-O3 -march=rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb -ffp-contract=off` (no fast-math), `libspert` resident A100 spin-pool |
| **FlagMega Revision** | `b99980ec98c92d76a1ba92f73833d89102cf9380` (`--target spacemit-k3 --codegen-backend cpp`) |
| **Checkpoint** | `Qwen4-35B-A3B-Q4_K_M` (3 GGUF shards at `/mnt/nvme/models/ggml-org-Q4_K_M`, `30.63 GiB` total; 40 layers = 30 GDN + 10 QSA, 256 routed `Q4_K` experts Top-8 + shared `Q8_0` expert, 4-stream HC, `IQ4_NL` PLE + `Q8_0` `token_embd` staged from NVMe SSD) |
| **Published Artifact** | Clean main-checkout rebuild `winner-artifact` (`flagmega.artifact/v3`, `decode [1,1]` + `prefill [2,512]`, `artifact_sha256: c66166a78f9070808ec572b0eff5bfe120e4371ec99a10329f62c5785128a702`, byte-identical libraries/runner to Sprint 13 `5cc64539`, pinned in [artifacts/published.json](./artifacts/published.json)) |
| **Boundary** | Warm batch-1 greedy `pp512 / tg128` (no MTP) on idle `baai-k3` with NVMe SSD staging enabled, excluding model load, compilation, and 1 warmup run (`>= 3` measured runs). Note: historical `llama-bench` `tg128` rows run with `n_prompt = 0` (`KV = 0..128`), whereas FlagMega's `benchmark/benchmark.py` times `tg128` **after the 512-token prompt** (`KV = 512..640`, strictly heavier attention context). |

---

## 2. Measured Performance vs `llama.cpp` Stacks on `baai-k3`

### 2.1 Multi-Scenario Prefill & Decode Comparison (`baai-k3`, Locked Clocks `[2.20, 1.80] GHz`, 3 Warm Runs Each)

Measured on the same `baai-k3` board, same checkpoint (`/mnt/nvme/models/ggml-org-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`), and locked clocks (`policy0 = 2.20 GHz`, `policy8 = 1.80 GHz`, `userspace`) across all 4 prompt lengths (`pp64`, `pp128`, `pp256`, `pp512`) and all 4 decode context depths (`tg128@d64`, `tg128@d128`, `tg128@d256`, `tg128@d512`). These exact measurements back [comparison-prefill.svg](./figures/comparison-prefill.svg) and [comparison-decode.svg](./figures/comparison-decode.svg).

#### Prefill Throughput (`tokens/s`, Median of 3 Warm Runs)

| Backend | `pp64` | `pp128` | `pp256` | `pp512` |
| :--- | ---: | ---: | ---: | ---: |
| **FlagMega (`winner-artifact`, `c66166a7`)** | **`64.39`** | **`73.11`** | **`78.80`** | **`80.20`** |
| `ggml-flagos@fb09cbc` (`llama-bench`, `-ub 512`) | `62.46` | `67.18` | `71.62` | `72.21` |
| `ggml-flagos-qwen4` (`llama-bench`, `-ub 512`) | `62.84` | `66.79` | `70.32` | `70.28` |
| `spacemit/llama.cpp` (`llama-bench`, `-ub 128`) | `28.81` | `34.28` | `33.97` | `33.96` |
| **FlagMega vs best `ggml-flagos`** | **`+2.5%`** | **`+8.8%`** | **`+10.0%`** | **`+11.1%`** |
| **FlagMega vs `spacemit/llama.cpp`** | **`2.24x`** | **`2.13x`** | **`2.32x`** | **`2.36x`** |

#### Decode Throughput (`tokens/s`, Median of 3 Warm Runs, `tg128` at Context Depth `d`)

| Backend | `tg128@d64` | `tg128@d128` | `tg128@d256` | `tg128@d512` |
| :--- | ---: | ---: | ---: | ---: |
| **FlagMega (`winner-artifact`, `c66166a7`)** | **`8.5595`** | **`8.5700`** | **`8.5292`** | **`8.4813`** |
| `ggml-flagos@fb09cbc` (`llama-bench`) | `6.7791` | `6.7634` | `6.9760` | `6.9558` |
| `ggml-flagos-qwen4` (`llama-bench`) | `6.9477` | `6.9226` | `6.8829` | `6.8752` |
| `spacemit/llama.cpp` (`llama-bench`) | `6.8364` | `6.8076` | `6.8315` | `6.7999` |
| **FlagMega vs best `ggml-flagos`** | **`+23.2%`** | **`+23.8%`** | **`+22.3%`** | **`+21.9%`** |
| **FlagMega vs `spacemit/llama.cpp`** | **`+25.2%`** | **`+25.9%`** | **`+24.9%`** | **`+24.7%`** |

### 2.2 End-to-End `pp512 / tg128` Audit History (No MTP, 3 Measured Runs Each)

| Stack / Run | `pp512` Median (`tok/s`) | `pp512` Runs (`tok/s`) | `tg128` Median (`tok/s`) | `tg128` Runs (`tok/s`) | `tg128` (`ms/tok`) | Numerics |
| :--- | ---: | :--- | ---: | :--- | ---: | :---: |
| Official `spacemit-com/llama.cpp@a6d4a24` (`SPACEMIT0`) | `33.39` | `[33.24, 33.39, 33.43]` | `6.4664` | `[6.469, 6.466, 6.453]` | `154.65` | Ref |
| `ggml-flagos-qwen4 + llama.cpp` (`FlagOS:SpacemiT:0`) | `71.13` | `[71.11, 71.13, 71.22]` | `6.7351` | `[6.735, 6.727, 6.739]` | `148.48` | Ref |
| `ggml-flagos@fb09cbc + llama.cpp` (`sota_e2e-8fed19`) | `68.58` | `[68.58, 68.55, 68.61]` | `6.9037` | `[6.9202, 6.9037, 6.6587]` | `144.85` | Ref |
| FlagMega S0 Native Baseline (`baseline-156681`) | `1.006` | `[1.006, 1.006]` | `0.8981` | `[0.8999, 0.8964]` | `1113.40` | `pass` |
| **FlagMega S1 Winner (`candidate-682c3e`, `g003-smash-7toks`)** | **`80.53`** | `[80.40, 80.55, 80.53]` | **`6.9804`** | `[6.9804, 6.9814, 6.9756]` | **`143.26`** | **`pass`** |
| **Independent GPT Verifier v1 (`g003-verifier`, `f7e5857a`)** | **`80.35`** | `[80.17, 80.35, 80.42]` | **`6.9695`** | `[6.9695, 6.9712, 6.9481]` | **`143.48`** | **`pass`** |
| **Independent GPT Verifier v2 (`g003-verifier-v2`, `27d42901`)** | **`80.33`** | `[78.90, 80.33, 80.57]` | **`6.9872`** | `[6.9867, 6.9872, 6.9880]` | **`143.12`** | **`pass`** |
| **Independent GPT Verifier v3 (`g003-verifier-v3`, `7f0c752a`)** | `80.33` | `[80.52, 80.33, 80.31]` | `6.9696` | `[6.9376, 6.9702, 6.9696]` | `143.48` | `pass` (strict) |
| **FlagMega BW90 Sprint 13 (`5cc64539`)** | **`80.02`** | `[80.02, 80.02, 80.03]` | **`8.5127`** | `[8.5156, 8.5052, 8.5127]` | **`117.47`** | **`pass` (PPL 0.149%)** |
| **FlagMega BW90 Final Main Rebuild (`c66166a7`, published)** | **`80.01`** | `[80.10, 80.01, 79.96]` | **`8.5094`** | `[8.5094, 8.5171, 8.4868]` | **`117.52`** | **`pass` (PPL 0.149%)** |

### 2.3 Optimization Progression Across Loops (`S0 -> g001 -> g002 -> g003 -> g004`)

| Stage / Milestone | `pp512` (`tok/s`) | `tg128` (`tok/s`) | Numerics | Primary Architectural Wins |
| :--- | ---: | ---: | :---: | :--- |
| **S0 Baseline** (`baseline-156681`) | `1.006` | `0.898` | `pass` | Native C++/FTT dual-bucket + NVMe SSD offloading (`15.3 GiB` RSS) |
| **Loop 1 (`g001`)** (`candidate-04b6fd`) | `25.53` | `3.973` | `fail` | `Q8PanelV2`, lossless `Q4PanelV2`, `BF16PanelV2`, 8×A100 IME2+TCM via `libspert` |
| **Loop 2 (`g002`)** (`candidate-e5e7a4`) | `47.26` | `5.657` | `fail` | Resident A100 spin-pool (`1.04 µs`), 4-row paged QSA, F32 router IME2, power-safe `M>=64` |
| **Loop 3 Arena (`g003`)** | `49.68` | `5.600` | `fail` | 20.94 GiB 2 MiB `MAP_ANONYMOUS+MADV_HUGEPAGE` weight arena (`Peak RSS 21.2 GiB`) |
| **Loop 3 Prefill Breakthrough** | **`79.44`** | `5.775` | `fail` | Subnormal-safe BF16/F32 IME2 `single_f16` (`math.matmul 2911 -> 304 ms`, `9.57x`) + F1–F6 fusions (`-2,508` prefill / `-1,609` decode ops, `-24.3 GB` workspace) |
| **Loop 3 TCM Decode + A100 GDN + Numerics** | **`80.50`** | `6.518` | **`pass`** | TCM-staged staggered `Q8_0` (`0.8296 ms` vs `0.894 ms` SOTA, `32.2 GB/s`), `Q4_K` & `BF16` TCM (`X100_SHARE=0` cold DRAM), pure-A100 `GDN_A100_HEADS=32` (`-20.6 ms/tok` coherency fix), PLE scan parity (`cos=1.0`) + `Q8_ACTIVATIONS=1` |
| **Loop 3 Final (`g003-smash-7toks` & Verifiers)** | `80.53` (`80.33` V3) | `6.9804` (`6.9696–6.9872` V2/V3) | `pass` | Paired GQA decode (`dsa_paged_attention_gated 7.95 -> 3.65 ms`), fused `shared_gate+up+silu_mul`, fused QSA `k+v`, inline CPU0 routing/`hc_post_inject_add`, structural `_hc_projection` & multi-bucket `unused_readonly` liveness |
| **BW90 Sprints 5–13 (Published `c66166a7`)** | **`80.01`** | **`8.5094`** (`117.52 ms/tok`, **91.53%** ckpt / **85.21%** packed BW) | **`pass` (PPL 0.149%)** | 40/40 `moe_super_block` + `attn_hc_pre_block` + `mlp_hc_pre_block`, 30/30 `gdn_conv_recurrent_out` (FP16 state), 10/10 `qsa_bf16_pair_cached`, `BindingCache` flat slots, 2-tile shared-`pa` `q4_ime2_dot2_tcm_prepacked`, load-time Q8 compaction (`panels-v9`) with BF16 IME2 dual panels (`panels-v8`) for prefill, `vle8` `u2` TCM copy, `100 KiB` Q8 burst budget |

---

## 3. Execution Graph & Kernel Profiles

![Per-operator device time](./figures/operator-latency.svg)

![Execution graph trace](./figures/graph-trace.svg)

![Q8_0 dense linear microbenchmark](./figures/kernel-k3_q8_0_linear.svg)

![Q8_0 dense linear swimlane](./figures/kernel-swimlane-k3_q8_0_linear.svg)

![Q4_K MoE routed GEMV microbenchmark](./figures/kernel-k3_q4k_moe.svg)

![Q4_K MoE swimlane](./figures/kernel-swimlane-k3_q4k_moe.svg)

![GDN and QSA sequence swimlane](./figures/kernel-swimlane-k3_gdn_qsa_seq.svg)

### Key SpacemiT K3 Engineering Takeaways
1. **Even/Odd 4-Stream TCM Staging (`q8_kernels.h`, `q4_kernels.h`, `bf16_kernels.h`)**: On K3 LPDDR5, 16 concurrent memory streams thrash row buffers (`17–25 GB/s`). Staging weights into each A100 core's 384 KiB TCM using 2×-unrolled `RVV e8, m8` loads with 4-stream pair staggering (`pair_turn[4]`) hides 100% of compute behind DRAM transfers, sustaining **`31.0–32.2 GB/s`** (`k3_q8_0_linear`: **`0.8296 ms`**, beating `ggml-flagos` `0.894 ms` by **`-7.2%`** with `max_abs = 0.0`).
2. **Eliminating X100-to-A100 Dirty-State Coherency Thrashing (`-20.6 ms/tok`)**: Running `gdn_recurrent` on X100 (`2.1 MiB` state/layer) penalized every downstream A100 GEMV in all 30 linear layers by `25–64%`. Moving all 32 GDN heads onto A100 (`FLAGMEGA_K3_GDN_A100_HEADS=32`) eliminated the cross-cluster coherency stall immediately, while tiny scalar/streaming ops (`staged_routing`, `hc_post_inject_add`) run inline on caller CPU 0 (`2.2 GHz`) with zero dispatch overhead.
3. **Subnormal-Safe BF16/F32 IME2 Prefill (`panels.h`, `bf16_kernels.h`)**: Removing overly strict subnormal rejection guards and adding dynamic per-K-slice activation scaling (`Prefill::single_f16`) cut prefill `math.matmul` from `2,911 ms` to `304 ms` (`9.57x`).
4. **Structural Emitter Fusions & Liveness (`fusions.py`, `package.py`, `fused_kernels.h`)**: Fusing `hc_post_inject_add`, `rms_norm_mul`, `hc_pre_mix_reduce`, `silu_mul`, `sigmoid_scale_add`, `slice_scale_silu`, `hc_projection`, `quantized_matmul_gate_up_silu`, strided `norm_rope` query views, and QSA `k+v` projections eliminated 2,508 prefill / 1,609 decode ops and `24.3 GB` of workspace traffic, while structural physical-buffer liveness elides unused constant recipes across buckets.

---

## 4. Reproducing Compilation, Verification & Benchmarks

```bash
export PATH="$PWD/.venv/bin:$PATH"
WORK_DIR="examples/04-qwen4-35b-a3b/spacemit-k3-q4_k_m"
OUT_DIR="$WORK_DIR/.local/repro-artifact"

# When compiling/running from a non-RISC-V host, point to your SpacemiT K3 SSH host:
export FLAGMEGA_K3_BUILD_HOST="<your-k3-ssh-host>"
export FLAGMEGA_K3_HOST="<your-k3-ssh-host>"

# 1. Compile self-contained dual-bucket C++/FTT executable targeting SpacemiT K3
#    (packs all K3 hardware panels into assets/rdata.bin and PLE/token_embd into assets/host_tables/*.bin)
python "$WORK_DIR/compile.py" --checkpoint "/mnt/nvme/models/ggml-org-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" --output "$OUT_DIR"

# 2. Verify executable artifact integrity (assets/rdata.bin, host_tables, and IR buffer plan)
flagmega artifact verify "$OUT_DIR" --json

# 3a. Exact-precision default mode (strict 32/32 greedy & scan parity; ~6.98 tok/s decode, ~80.5 tok/s pp512):
python "$WORK_DIR/benchmark/numerics.py" \
  --artifact "$OUT_DIR" \
  --output "$WORK_DIR/.local/repro-numerics.json"
python "$WORK_DIR/benchmark/benchmark.py" \
  --artifact "$OUT_DIR" \
  --runs 3 --warmup 1 \
  --output "$WORK_DIR/.local/repro-bench"

# 3b. Opt-in bandwidth-maximized mode (PPL-verified 0.149% delta vs canonical CPU llama.cpp;
#     8.51 tok/s decode @d512, 80.20 tok/s pp512):
#     Enable compile-time Q8 compaction for F32 router + BF16 decode projections and runtime FP16 GDN state:
FLAGMEGA_K3_Q8_BF16_PANELS=1 FLAGMEGA_K3_Q8_ROUTER_PANEL=1 \
  python "$WORK_DIR/compile.py" --checkpoint "/mnt/nvme/models/ggml-org-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" --output "$OUT_DIR"
FLAGMEGA_K3_GDN_FP16_STATE=1 \
  "$OUT_DIR/k3_runner" "$OUT_DIR" "<prompt-token-ids>" --steps 128 --runs 3 --warmup 1

# 4. Serve directly via FlagMega's unified serving CLI on the SpacemiT K3 board:
python -m flagmega.serving.chat_cli \
  --artifact "$OUT_DIR" \
  --checkpoint "/mnt/nvme/models/ggml-org-Q4_K_M" \
  --device cpu --no-cuda-graph --fast-load
```
