# Qwen4-35B-A3B NVFP4 on NVIDIA GeForce RTX 5060 Ti 16GB (`decode-1`, Pure Triton-TLE SM120 + Host/PCIe Offloading)

End-to-end and per-operator batch-1 autoregressive decode optimization of sparse hybrid **Qwen4-35B-A3B (`qwen4_moe`, 40 layers = 30 Gated DeltaNet + 10 QSA/DSA Paged Attention layers, 4-stream `8,192`-wide Hyper-Connections, `256` routed experts with Top-8 active + 1 shared expert + `51.2B`-parameter Per-Layer Embeddings `PLE`, ModelOpt `NVFP4`)** on a single **NVIDIA GeForce RTX 5060 Ti 16GB (`nvidia-sm120`, `36` SMs, `448 GB/s` peak GDDR7 bandwidth, `PCIe 4.0 x8` @ `14.1 GB/s` pinned H2D + `AMD Ryzen 9 5900X`)** using FlagMega's pure **Triton-TLE** compiler (`--target nvidia-sm120 --topology nvidia-rtx5060ti --placement x=1/b --codegen-backend triton`, zero `.cu`/C++ runtime extensions, zero cooperative grid barriers) and two-phase whole-step CUDA Graph runtime with tiered GPU/CPU/PCIe offloading.

- **End-to-End Batch-1 Greedy Decode (`Prompt 128`, `64` generated tokens = `63` timed host-visible intervals, no MTP)**: Starting from the out-of-the-box FlagMega pure Triton-TLE baseline (**`4.3734 tokens/s`**, `228.6535 ms/token`, `baseline-f21a56`), staged `flagmega opt` optimization (`S1`: `g002`; `S2`: `g003`) under exact tensor-for-tensor `Basalt base-q8ple` precision alignment reached a 6-run median of **`120.1040 tokens/s`** (`8.3261 ms/token`, `runs = [120.1530, 120.2566, 120.0800, 120.0796, 120.1127, 120.0954] tokens/s`, `candidate-927b8a`; Independent GPT Verifier 6-run hardware rerun **`120.2991 tokens/s`**, `runs = [120.3299, 120.3000, 120.2982, 120.3820, 120.1789, 120.2934] tokens/s`, `+0.1624%`) — **`27.46x` faster than the initial FlagMega baseline**, **`13.53x` faster than `SGLang PR #55182` 16GB paged-experts** (`8.8801 tokens/s`), **`2.14x` faster than official `llama.cpp` `nvfp4-auto`** (`56.0942 tokens/s`), **`+42.80%` (`1.43x`) faster than official `llama.cpp` `nvfp4-q6k`** (`84.1079 tokens/s`), **`+14.10%` faster than `Basalt i8-iq4ple`** (`105.2677 tokens/s`), and **`109.49%` of the fastest reference SOTA `Basalt base-q8ple@8a71034`** (`109.6894 tokens/s`, `sota_e2e-6f8e2f`, exceeding the `>= 105.0%` / `115.1739 tokens/s` goal).
- **Multi-Context Throughput (`Prompts 32 / 128 / 1024 / 2048`)**: Sustains 6-run medians of **`119.3839 / 120.1040 / 115.8010 / 109.4491 tokens/s`** across prompt lengths `32`, `128`, `1024`, and `2048` (`1,089` scheduled launches/step across `494` compiled programs, down from `1,349` launches/step across `658` programs in `S1`, with `15,510.0 MiB` peak PyTorch reserved VRAM).
- **Zero-Waiver Verification, Tensor-Exact Precision Audit & Numerical Fidelity**: `flagmega artifact verify` exit `0`; **`0` static analyzer findings** and **`0` `ttgir/convert-layout` findings** across all `494` compiled SM120 TTGIR dumps; **`0` source hygiene violations** (`6/6` heterogeneous compiler cases, `3/3` topology checks); **`0` tensor format mismatches** against `qwen4-35b-a3b-nvfp4-base-q8ple.basalt` across all `250 Q6_K`, `242 hc8`, `3 Q8_0`, `162 BF16`, and `10,240 NVFP4` expert entries (`ple_ngram_q8_0.bin` `21,760,487,424 B` SHA-256 `20c0df9770fe...` byte-for-byte identical); `64/64` exact token parity between eager execution and two-phase CUDA-Graph replay; `4/4` exact first-token greedy agreement; `3,484/3,484` finite FP32 self-argmax steps; and Teacher-Forced Perplexity delta vs pinned baseline **`+0.1101%` aggregate** (`1.434922 -> 1.436501` across `1,181` target tokens; `32`: `+0.4539%`, `128`: `-0.1076%`, `1024`: `+0.1267%`, all well inside `<= +1.0%` aggregate / `<= +2.0%` per-prompt).

![Backend comparison (`Prompt 128`, batch-1 greedy decode, no MTP)](./figures/comparison.svg)

![Optimization milestone history](./figures/history.svg)

---

## 1. Environment, Precision Alignment & Measurement Boundaries

| Item | Value |
| --- | --- |
| **GPU & Host** | NVIDIA GeForce RTX 5060 Ti 16GB (`nvidia-sm120` / compute capability `12.0`, `36` SMs, `16,311 MiB` GDDR7, `448 GB/s` peak DRAM bandwidth, UUID `GPU-0427b8bc-de76-f285-2e6b-c4f4ff1b4531`); `PCIe 4.0 x8` (`14.1 GB/s` measured pinned H2D); `AMD Ryzen 9 5900X` 12-Core / 24-Thread CPU (`125 GiB` DDR4 @ `29.5 GB/s` measured host read) |
| **Driver / PyTorch / FlagTree** | NVIDIA Driver `580.178.04`, PyTorch `2.8.0+cu128`, FlagTree `649f646c0dc5ef4c563f153425113215be359304` (`triton 3.6.0`), FlagMega `--target nvidia-sm120 --topology nvidia-rtx5060ti --placement x=1/b --codegen-backend triton` |
| **Checkpoint** | `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103d041` (`config.json` SHA-256 `a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7`; 40 layers = 30 GDN + 10 QSA layers, `d_model=2048`, 4-stream `8,192` Hyper-Connections, `256` routed experts / Top-8 active, `d_expert=512`, `vocab=248,320`, `51.2B` FP8 E4M3FN PLE n-gram table) |
| **Tensor-Exact Precision Audit (`0` mismatches vs `Basalt base-q8ple`)** | Verified by `benchmark/audit_basalt_precision.py`: **`250` `Q6_K`** dense projections (`GDN in_proj_qkvz/out_proj`, `QSA qkv_proj/o_proj`, `shared_expert gate_up/down`); **`242` `hc8`** (`block_k=32` FP16-scaled INT8 hyper-connections); **`3` `Q8_0`** (`block_k=32`: GPU `lm_head` `540,344,320 B`, host-staged `embed_tokens` `540,344,320 B`, host-staged `ple.ngram_embedding` `21,760,487,424 B`); **`162` `BF16`** small projections (`in_proj_ba`, `indexer.index_qk_proj`, `mlp.gate`, `mlp.shared_expert_gate`, `ple.key/value_proj`); **`10,240` native `NVFP4`** routed experts (`7,830 / 10,240 = 76.46%` GPU-resident + `24` 2nd-Chance Clock dynamic slots/layer + `5.36 GB` cold mapped host pool) |
| **Reference SOTA Stacks** | 1) **`Basalt@8a71034`** (`base-q8ple.basalt` & `i8-iq4ple.basalt`, `--serve --spec 0 --suffix-draft 0 --max-context 4096 --prompt-cache 0 --greedy --ple-io direct --expert-profile qwen4exp-40x256.prof`); 2) **`llama.cpp@e0c4891`** (native `CMAKE_CUDA_ARCHITECTURES=120a` SM120a `GGML_TYPE_NVFP4` + ClassLRU GPU MoE cache: `convert_hf_to_gguf.py --outtype auto --no-mtp --fuse-gate-up-exps` for `nvfp4-auto` + `llama-quantize --tensor-type "_exps\\.weight=nvfp4" --tensor-type "per_layer_token_embd\\.weight=f8_e4m3" --output-tensor-type q8_0 --token-embedding-type q8_0 ... Q6_K` for Basalt-matched `nvfp4-q6k`, `llama-server -c 4096 -np 1 --cache-ram 0 -fa on -t 12 --lazy-mode auto -ngl 99 --fit off --cpu-moe --no-repack --moe-cache-mib {9500,12600} -ot token_embd.weight=CPU`); 3) **`SGLang@pr55182-0fb274f`** (`--enable-paged-experts --paged-experts-num-resident 32 --paged-experts-host-memory-gb 24.0 --ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 --cuda-graph-max-bs-decode 1 --disable-flashinfer-autotune`); 4) **`Strata@379f0950` (`v0.2.3`)** (evaluated for support boundaries; see Section 2.1) |
| **E2E Timing Boundary** | Host-visible batch-1 greedy decode without MTP (`temperature=0`, no speculative/suffix drafting), `64` generated tokens = `63` timed decode intervals after prefill (`(last_token_ns - first_token_ns) / 63`), excluding model load, JIT, CUDA-graph capture, warmup, and prefill; primary scoring workload `prompt_len = 128`, with `32 / 1024 / 2048` reported separately |
| **Numerical & Codegen Gate** | `flagmega artifact verify` exit `0`; `0` static and `0` `ttgir/convert-layout` findings across all `494` programs (zero waivers); `0` cooperative grid barriers; `64/64` `CUDAGraph` == eager token parity; `4/4` first-token greedy agreement; Wave-1 full-vocab FP32 logit cosine `0.9529 >= 0.95` with exact top-1 agreement; `3,484/3,484` finite FP32 self-argmax steps; Teacher-Forced Perplexity increase vs pinned `baseline` (`1.434922`) `<= +1.0%` aggregate and `<= +2.0%` per-prompt |

---

## 2. SOTA Comparison & End-to-End Decode Progression

### 2.1 Cross-Engine SOTA Comparison & Stage Progression (`Prompt 128`, Batch-1 Greedy Decode, No MTP, All Recorded Runs)

| Engine / Stage | Measurement / Job ID | Throughput Median (`tokens/s`) | All Recorded Throughput Runs (`tokens/s`) | Latency Median (`ms/tok`) | Peak VRAM (`MiB`) | Ratio vs Fastest SOTA (`Basalt base-q8ple`) | Agg. PPL Delta |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`Strata v0.2.3` (`379f0950`)** | unsupported | — | Fixed `Qwen3.8-Flash-Next` geometry (`H=2560, FF=640` in `expert_source.hpp:18`); cannot load `Qwen4-35B-A3B` (`H=2048, FF=512`) | — | — | — | — |
| **FlagMega Out-of-the-Box Baseline** | `baseline-f21a56` (`j1797267711-a951`) | `4.3734` | `[4.0431, 4.7626]` | `228.6535` | `14,311` | `4.01%` (`1.00x`) | ref (`0.00%`) |
| **`SGLang@pr55182-0fb274f` (16GB Paged-32 + PLE Offload)** | `j1797399306-b3f6` | `8.8801` | `[5.6516, 8.8801, 36.7688]` | `112.6117` | `13,749` | `8.10%` (`2.03x`) | — |
| **`llama.cpp@e0c4891` (`nvfp4-auto`, `BF16` Dense + `9.5 GiB` GPU MoE Cache)** | `j1797411375-5ced` | `56.0942` | `[6.5346, 56.0942, 56.2228]` *(default `--fit on` without `--moe-cache-mib` runs CPU AVX2 NVFP4 at `~2.22 tok/s`)* | `17.8272` | `14,723` | `51.14%` (`12.83x`) | — |
| **`llama.cpp@e0c4891` (`nvfp4-q6k`, `Q6_K` Dense + `12.6 GiB` GPU MoE Cache)** | `j1797411713-cff6` | `84.1079` | `[2.9475, 84.1901, 84.1079]` | `11.8895` | `15,353` | `76.68%` (`19.23x`) | — |
| **`Basalt@8a71034` (`i8-iq4ple` 16GB Tuned Pack)** | `j1797266539-1caa` | `105.2677` | `[103.0992, 105.2677, 106.4125]` | `9.4996` | `15,171` | `95.97%` (`24.07x`) | — |
| **`Basalt@8a71034` (`base-q8ple`, Fastest Reference SOTA)** | `sota_e2e-6f8e2f` (`j1797266272-310c`) | **`109.6894`** | `[106.6499, 113.3166, 109.6894]` | **`9.1167`** | `15,157` | **`100.00%`** (`25.08x`) | — |
| **FlagMega Stage 1 (`g002`, `wave13-basalt-exact`, `S1` Pass)** | `candidate-75e46e` (`j1797397863-3bc7`) | `111.3962` | `[111.4817, 112.3599, 112.2521, 110.8990, 111.3108, 109.8573]` *(verifier `j1797399481-9b96` rerun: **`112.6861`**)* | `8.9770` | `15,799` | **`101.56%`** (`25.47x`) | `+0.1101%` |
| **FlagMega Stage 2 Final (`g003`, `wave14-basalt-fused`, `DONE`)** | **`candidate-927b8a`** (`j1797405315-4b76`) | **`120.1040`** | **`[120.1530, 120.2566, 120.0800, 120.0796, 120.1127, 120.0954]`** | **`8.3261`** | **`15,510`** | **`109.49%` (`27.46x`)** | **`+0.1101%`** |
| **FlagMega Stage 2 Independent GPT Verifier Rerun** | `j1797405938-4557` | **`120.2991`** | **`[120.3299, 120.3000, 120.2982, 120.3820, 120.1789, 120.2934]`** | **`8.3126`** | **`15,510`** | **`109.67%` (`+0.16%` vs recorded)** | **`+0.1101%`** |

### 2.2 Multi-Context Performance & Teacher-Forced Perplexity (`g003` Final `candidate-927b8a` vs Reference Engines)

| Prompt Length | `FlagMega` All 6 Runs (`tok/s`) | **`FlagMega` Median (`tok/s`)** | **`FlagMega` Interval (`ms/tok`)** | `Basalt base-q8ple` Median (`tok/s`) | `Basalt i8-iq4ple` Median (`tok/s`) | `llama.cpp nvfp4-q6k` Median (`tok/s`) | `llama.cpp nvfp4-auto` Median (`tok/s`) | `SGLang Paged-32` Median (`tok/s`) | Baseline PPL | **`g003` Candidate PPL (`Rel. Delta`)** | Gate Limit |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`32`** | `[116.7401, 119.3780, 119.3669, 119.4340, 119.3897, 120.0301]` | **`119.3839`** | **`8.3763`** | `113.6020` | `106.8853` | `82.7487` | `55.8410` | `9.2494` | `44.0772` | `44.2773` (**`+0.4539%`**) | `<= +2.0%` |
| **`128`** *(primary)* | `[120.1530, 120.2566, 120.0800, 120.0796, 120.1127, 120.0954]` | **`120.1040`** | **`8.3261`** | `109.6894` | `105.2677` | `84.1079` | `56.0942` | `8.8801` | `3.2965` | `3.2930` (**`-0.1076%`**) | `<= +2.0%` |
| **`1024`** | `[112.9375, 115.8417, 115.8453, 115.6373, 115.7602, 115.8959]` | **`115.8010`** | **`8.6355`** | `107.9772` | `105.0330` | `82.8942` | `54.9681` | `11.4668` | `1.1666` | `1.1680` (**`+0.1267%`**) | `<= +2.0%` |
| **`2048`** | `[109.1607, 109.6848, 109.4378, 109.4208, 109.4603, 109.5894]` | **`109.4491`** | **`9.1367`** | `110.6187` | `103.8115` | `82.1863` | `54.6559` | `11.5830` | — | finite (`2111/2111` steps) | — |
| **Aggregate (`32+128+1024`, `1,181` target tokens)** | — | — | — | — | — | — | — | — | `1.434922` | `1.436501` (**`+0.1101%`**) | **`<= +1.0%`** |

![Final `g003` per-operator device time breakdown](./figures/operator-latency.svg)

![Recorded single-step execution timeline (`g003`, `1,089` launches across `494` programs)](./figures/graph-trace.svg)

---

## 3. Architectural & SM120 Triton-TLE Kernel Highlights

### 3.1 Tiered Memory Placement & Exact `Basalt base-q8ple` Storage Layout on 16 GB GDDR7

Fitting `Qwen4-35B-A3B-NVFP4` (`~18.16 GB` routed NVFP4 experts + `21.76 GB` `Q8_0` PLE n-gram table + `~2.72 GB` dense/HC/head/embedding weights = **`~42.6 GB` packed footprint**) inside **`16,311 MiB` GDDR7** without sacrificing batch-1 CUDA-Graph replay required co-designing compiler weight layout and host/PCIe staging:

1. **Exact `Basalt base-q8ple` Tensor Formats (`2,181,248,000 B` GPU `rdata.bin`)**:
   - **`250` `Q6_K` Dense Projections**: Warp-shuffled SM120 `DP4A` `Q6_K x Q8_1` GEMV (`_flagmega_q6_k_dp4a_q8_tile`) over pre-quantized `Q8_1` activations (`GDN in_proj_qkvz [12288, 2048]`, `GDN out_proj [2048, 4096]`, `QSA qkv_proj [9216, 2048]`, `QSA o_proj [2048, 4096]`, `shared_expert gate_up_proj [1024, 2048]`, `shared_expert down_proj [2048, 512]`).
   - **`242` `hc8` Block-32 Hyper-Connections**: Coalesced 16-byte K128 SM120 INT8 GEMV with 4-subblock FP16 scale broadcast across `[260, 8192]` (`down+inject`) and `[8192, 256]` (`up+collapse`), measured at **`0.008998 ms`** per fused pair (`kernel_result-da929e`, `max_abs_err = 4.77e-7`).
   - **Lossless 4+2+2 Bit-Plane Cascade-Screened `Q8_0` `lm_head` (`[248320, 2048]`, `540.34 MB`)**: Screens the top 4 bit-planes across all `248,320` vocabulary rows to compute exact upper/lower integer bounds before refining surviving candidates, cutting `lm_head` DRAM traffic by ~50% (`~0.80 ms/step`) while guaranteeing bit-exact greedy `argmax` parity.
2. **Profile-Ranked `NVFP4` Expert Cache + Two-Stream In-Graph Cold-Expert PCIe Overlap**:
   - Retains **`7,830 / 10,240` (`76.46%`)** frequency-ranked `NVFP4` routed experts in GPU GDDR7 (`12.80 GB` base bank + `613` extra resident experts) plus `24` 2nd-Chance Clock evictable dynamic slots per layer, mapping the remaining cold experts (`5.36 GB`) in pinned/mapped host RAM and overlapping PCIe 4.0 x8 cold-expert gathers (`14.1 GB/s`) with shared-expert compute inside the captured CUDA Graph.
3. **Two-Phase Whole-Step CUDA Graph + Pre-Decoded / Batch-Miss Host `Q8_0` Staging**:
   - Pre-decodes the verified `540,344,320-byte` `Q8_0` `token_embd` table once at `load()` time into unpinned host RAM (`970 MiB` BF16), reducing per-token host embedding gather on Ryzen 9 5900X from `12.60 us` (`[12.79, 12.53, 12.53, 12.63, 12.62, 12.58] us`) to **`0.262 us`** (`[0.271, 0.262, 0.262, 0.263, 0.264, 0.260] us`, **`48x` faster**), while batch-vectorizing uncached `Q8_0` row decodes across the `21.76 GB` `mmap`ed PLE table (`SHA-256 20c0df9770fe...`).

### 3.2 Stage 1 (`g002`) & Stage 2 (`g003`) Kernel Qualifications and Swimlane Timelines

| Kernel Unit | Loop | Median Latency (`ms`) | Measurement ID | All 6 Recorded Runs (`ms`) | Key Transformation & Impact |
| --- | :---: | ---: | --- | --- | --- |
| `sm120-hc8-hyper-connections` (`hc8` block-32 `[260, 8192]` + `[8192, 256]`) | `g002` (`S1`) | **`0.008998`** | `kernel_result-da929e` | `[0.009649, 0.009640, 0.009194, 0.008802, 0.008793, 0.008674]` | 16-byte K128 vector loads + 4-subblock FP16 scale broadcast, `0` `ttg.convert_layout`, `max_abs_err = 4.77e-7`; enabled `101.56%` `S1` pass (`111.40 tok/s`) |
| `sm120-q8-epilogue-and-bf16-gate-fusion` (`hc_collapse+q8_1`, `gdn_norm+q8_1`, `in_proj_ba`, BF16 `GatedResidualInject`) | `g003` (`S2`) | **`0.007521`** | `kernel_result-888e85` | `[0.007488, 0.007530, 0.007523, 0.007522, 0.007514, 0.007520]` | **`-27.7%` vs unfused `0.010400 ms`** (`0` parity error); **eliminated `260` launches/step** (`1,349 -> 1,089`, `658 -> 494` programs) + host `Q8_0` batching, lifting E2E **`111.40 -> 120.10 tok/s` (`+7.82%`, `109.49%` of Basalt SOTA)** |

![`sm120-hc8-hyper-connections` kernel latency](./figures/kernel-sm120-hc8-hyper-connections.svg)

![`sm120-hc8-hyper-connections` single-step device swimlane](./figures/kernel-swimlane-sm120-hc8-hyper-connections.svg)

![`sm120-q8-epilogue-and-bf16-gate-fusion` kernel latency](./figures/kernel-sm120-q8-epilogue-and-bf16-gate-fusion.svg)

![`sm120-q8-epilogue-and-bf16-gate-fusion` single-step device swimlane](./figures/kernel-swimlane-sm120-q8-epilogue-and-bf16-gate-fusion.svg)

---

## 4. Reproducing Compilation, Verification & Benchmarks

All compiler actions use the FlagMega CLI (`python -m flagmega`) targeting `nvidia-sm120` with `--codegen-backend triton`. Keep multi-GB build outputs, host tables, and caches on a volume with `>= 45 GB` free space.

```bash
export CUDA_VISIBLE_DEVICES=0
WORK_DIR="examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4"
CHECKPOINT="/path/to/RadixArk-Qwen4-35B-A3B-NVFP4"
EXPERT_PROFILE="/path/to/qwen4exp-40x256.prof"
OUT_ROOT="/path/to/scratch-volume"

# 1. Compile & verify the hybrid Q6_K/hc8/Q8_0/NVFP4 SM120 Triton-TLE executable
FLAGMEGA_HOST_Q8_CACHE_DIR="$OUT_ROOT/host-q8-tables" \
  python "$WORK_DIR/compile.py" \
  --checkpoint "$CHECKPOINT" \
  --expert-profile "$EXPERT_PROFILE" \
  --hybrid-q6k-q8 \
  --output "$OUT_ROOT/qwen4-sm120-hybrid"

python -m flagmega artifact verify "$OUT_ROOT/qwen4-sm120-hybrid" --json

# 2. (Optional) Audit tensor-for-tensor storage formats against a Basalt base-q8ple pack
python "$WORK_DIR/benchmark/audit_basalt_precision.py" \
  "$OUT_ROOT/qwen4-sm120-hybrid" \
  /path/to/qwen4-35b-a3b-nvfp4-base-q8ple.basalt \
  --output "$OUT_ROOT/precision-audit.json"

# 3. Run the 5-gate numerical acceptance check (artifact verify, Teacher-Forced Perplexity,
#    4/4 first-token agreement, Wave-1 FP32 cosine + top-1, 64/64 eager==CUDAGraph, 3484-step self-argmax)
python "$WORK_DIR/benchmark/numerics.py" \
  "$OUT_ROOT/qwen4-sm120-hybrid" \
  --device cuda:0 \
  --output "$OUT_ROOT/numerics.json"

# 4. Run the 6-round host-visible batch-1 greedy decode benchmark across Prompts 128 / 32 / 1024 / 2048
python "$WORK_DIR/benchmark/benchmark.py" \
  "$OUT_ROOT/qwen4-sm120-hybrid" \
  --prompts "$WORK_DIR/benchmark/prompts.json" \
  --device cuda:0 \
  --runs 6 \
  --output "$OUT_ROOT/benchmark.json" \
  --runs-json "$OUT_ROOT/runs.json"

# 5. (Optional) Measure reference SOTA engines under the identical host-visible streaming boundary
python "$WORK_DIR/benchmark/benchmark_sota.py" \
  --engine llamacpp \
  --binary /path/to/llama.cpp/build/bin/llama-server \
  --model "$OUT_ROOT/qwen4-35b-a3b-nvfp4-q6k.gguf" \
  --runs 3 \
  --output "$OUT_ROOT/sota-llamacpp-q6k.json" \
  -- -t 12 --lazy-mode auto -ngl 99 --fit off --cpu-moe --no-repack \
     --moe-cache-mib 12600 -ot token_embd.weight=CPU
```

---

## 5. Directory Layout

- `compile.py` — Standalone `decode-1` `nvidia-sm120` Triton-TLE compiler entrypoint (`--hybrid-q6k-q8` selects `Q6_K + hc8 + Q8_0 + BF16 + NVFP4` packing, profile-ranked `NVFP4` GPU expert residency with `24` dynamic slots/layer, and `flagmega artifact verify`).
- `benchmark/benchmark.py` — Multi-prompt (`128 / 32 / 1024 / 2048`) host-visible batch-1 greedy decode benchmark (`64` generated tokens = `63` timed decode intervals per run, two-phase CUDA-Graph replay verification).
- `benchmark/benchmark_sota.py` — Matched host-visible batch-1 greedy decode harness for reference engines (`llamacpp`, `sglang`, `basalt`).
- `benchmark/numerics.py` — Official Example-04 5-gate numerical acceptance harness (Teacher-Forced Perplexity vs pinned baseline, `4/4` first-token greedy agreement, Wave-1 FP32 logit cosine & top-1 check, `64/64` eager vs two-phase CUDA-Graph parity, and `3,484`-step finite FP32 self-argmax).
- `benchmark/audit_basalt_precision.py` — Tensor-by-tensor format, shape, and byte-size verifier against `qwen4-35b-a3b-nvfp4-base-q8ple.basalt`.
- `benchmark/prompts.json` — Fixed benchmark & perplexity token ID suite (`32`, `128`, `1024`, `2048` input tokens).
- `benchmark/kernels/` — Standalone SM120 Triton-TLE per-operator parity and CUDA-Graph microbenchmarks (`bench_sm120_hc8.py`, `bench_sm120_q8_epilogue_fusion.py`, `bench_int8_head_planes.py`).
- `artifacts/` — Reviewable weight-free compiler outputs (`ir/distribution_candidates/final.{py,il}`, `ir/distributed/final.{py,il}`, `ir/bufferized_tir/final.script`, `generated/generated_kernels.py`) published by `flagmega opt artifact publish` and SHA-256 pinned in `artifacts/published.json`.
- `figures/` — Single-snapshot provenance-pinned SVG charts (`comparison.svg`, `history.svg`, `operator-latency.svg`, `graph-trace.svg`, `kernel-*.svg`, `kernel-swimlane-*.svg`) and JSON sources published by `flagmega opt figures publish`.
