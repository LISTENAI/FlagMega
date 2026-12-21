# Qwen4-35B-A3B NVFP4 Prefill + Decode (1K–256K) on NVIDIA GeForce RTX 5060 Ti 16 GB

Unified tri-bucket (`ShapeBucket/v2`: `decode [1, 1]` two-phase CUDA Graph + `prefill_short [2, 256]` + `prefill [257, 8192]` dynamic eager) shared `flagmega.artifact/v3` compiled with pure **Triton-TLE** (`--target nvidia-sm120 --topology nvidia-rtx5060ti --placement x=1/b --codegen-backend triton`, zero `.cu` kernels) for **RadixArk/Qwen4-35B-A3B-NVFP4** up to **262,400** context tokens on a single 16 GB **NVIDIA GeForce RTX 5060 Ti**.

- **Primary Prefill (`P=1024`, `gen_len=64`, greedy, no MTP / no prompt cache)**: **`4,662.61 tok/s`** median prefill (`runs = [4374.88, 4662.61, 4721.02] tok/s`, TTFT `219.62 ms`, job `j-g019-all4`, `candidate-d4752b`) — **`39.13x`** faster than the FlagMega single-token scan baseline (`119.17 tok/s`, `baseline-6d2c95`) and **`+35.51%`** faster than `Basalt@8a71034` (`3,440.68 tok/s`, `sota_e2e-a9c050`, `j-sota-basalt-all4`), while sustaining **`117.92–121.84 tok/s`** batch-1 greedy decode across `P=32 / 128 / 1024 / 2048` (vs Basalt `110.72–115.42 tok/s`).
- **Interactive (`6/6` wins) & `4K -> 1K` (`4/4` wins) & `1K–256K` Long Context**: Beats `Basalt@8a71034` (256K INT8 KV, `--spec 0 --prompt-cache 0 --greedy --ple-io direct`) on all 6 interactive decode runs, all 4 `4K -> 1K` runs (TTFT, decode, and end-to-end throughput), and 1K / 64K / 128K / 256K prefill + decode with **8/8 bit-exact greedy parity** at 64K–256K.
- **Verification & Generalization**: `flagmega artifact verify` exit `0` (`artifact_sha256: d2092943672d3be4eee113b32a1e8061788a60b9f6e1782c52abcbf97413ea5a`), `flagmega lint --json` `0` findings across 16 rules, generalization gate `0` source hygiene violations (`10/10` compiler cases, `5/5` topology checks).

![Backend comparison](./figures/comparison.svg)

![Optimization history](./figures/history.svg)

---

## 1. Environment & Measurement Boundary

| Item | Value |
| --- | --- |
| **GPU & Host** | NVIDIA GeForce RTX 5060 Ti 16 GB (`nvidia-sm120`, `36` SMs, `16,311 MiB` GDDR7, `448 GB/s`), `PCIe 4.0 x8` |
| **Software** | NVIDIA Driver `580.178.04`, PyTorch `2.8.0+cu128`, FlagTree `649f646c0dc5ef4c563f153425113215be359304` (Triton `3.6.0`), FlagMega `--target nvidia-sm120 --topology nvidia-rtx5060ti --placement x=1/b --codegen-backend triton` |
| **Checkpoint** | `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103d041` (40 layers = 30 GDN + 10 QSA, 256 routed NVFP4 experts Top-8 + 1 shared expert, 4-stream `8,192` HC, Layer-2 `Q8_0` PLE, `256K` INT8-g64 paged KV) |
| **Published Artifact** | `g019-sm120-sota-256k-champion` (`flagmega.artifact/v3`, buckets `decode [1,1]`, `prefill_short [2,256]`, `prefill [257,8192]`, `artifact_sha256: d2092943672d3be4eee113b32a1e8061788a60b9f6e1782c52abcbf97413ea5a`, pinned in [artifacts/published.json](./artifacts/published.json)) |
| **Boundary** | Host-visible batch-1 greedy prefill + decode without MTP or prompt cache, excluding model load, JIT, graph capture, and warmup. The primary workload uses `prompt_len = 1024` and `gen_len = 64`. Prefill measures from prefill start to first token (`prefill_tokens_per_s = 1000 * prompt_len / ttft_ms`). Decode measures from first to last token (`decode_tokens_per_s = 1000 * (gen_len - 1) / decode_ms`). |

---

## 2. Measured Performance vs Basalt SOTA

### 2.1 Primary 4-Scenario Suite (`benchmark/benchmark_prefill.py` vs `benchmark/benchmark_sota_basalt.py`, `gen_len=64`, 3 Measured Runs)

| Prompt (`P`) | FlagMega Prefill (`j-g019-all4`) | Basalt SOTA Prefill (`j-sota-basalt-all4`) | Prefill Delta | FlagMega Decode | Basalt Decode | Peak VRAM | Numerics / Deterministic |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`32`** | **`313.87 tok/s`** (`101.95 ms`) | `200.15 tok/s` (`159.88 ms`) | **`+56.82%`** | **`121.24 tok/s`** | `115.25 tok/s` | `15,805 MiB` | `pass` / `True` |
| **`128`** | `1,212.18 tok/s` (`105.59 ms`) | **`1,262.44 tok/s`** (`101.39 ms`) | `-3.98%` | **`121.84 tok/s`** | `115.42 tok/s` | `15,805 MiB` | `pass` / `True` |
| **`1024`** *(primary)* | **`4,662.61 tok/s`** (`219.62 ms`) | `3,440.68 tok/s` (`297.62 ms`) | **`+35.51%`** | **`117.92 tok/s`** | `113.11 tok/s` | `15,781 MiB` | `pass` / `True` |
| **`2048`** | `4,577.49 tok/s` (`447.41 ms`) | **`5,159.64 tok/s`** (`396.93 ms`) | `-11.28%` | **`118.42 tok/s`** | `110.72 tok/s` | `15,805 MiB` | `pass` / `True` |

- **FlagMega `P=1024` runs** (`candidate-d4752b`): `[4374.88, 4662.61, 4721.02] tok/s` (`runs_ms = [234.06, 219.62, 216.90] ms`).
- **Basalt SOTA `P=1024` runs** (`sota_e2e-a9c050`, `basalt@8a71034 --serve --spec 0 --prompt-cache 0 --greedy --ple-io direct`): `[3440.68, 3444.18, 3438.95] tok/s` (`runs_ms = [297.62, 297.31, 297.77] ms`).
- **FlagMega pre-refactor `token_scan` baseline at `P=1024`** (`baseline-6d2c95`): median **`119.17 tok/s`** (`[119.31, 119.17, 118.57] tok/s`, TTFT `8593.00 ms`).

### 2.2 `4K in -> 1K out` End-to-End Comparison (4096 Prompt + 1024 Output = 5120 Tokens)

| Workload | Prefill (`4096 / TTFT`) | Decode (`1023 / dec`) | E2E Total (`5120 / total`) | E2E Output (`1024 / total`) |
| :--- | ---: | ---: | ---: | ---: |
| `doc_4k_out1k` Run 1 (FM vs Basalt) | **4,472.1** vs 3,882.1 tok/s (+15.20%) | **115.50** vs 115.15 tok/s (+0.30%) | **524.1** vs 515.1 tok/s (`9.77s` vs `9.94s`, +1.74%) | **104.81** vs 103.02 tok/s |
| `doc_4k_out1k` Run 2 (FM vs Basalt) | **5,290.6** vs 5,129.3 tok/s (+3.15%) | **117.29** vs 115.08 tok/s (+1.92%) | **538.9** vs 528.4 tok/s (`9.50s` vs `9.69s`, +2.00%) | **107.79** vs 105.68 tok/s |
| `bench_4k_out1k` Run 1 (FM vs Basalt) | **6,496.4** vs 5,343.1 tok/s (+21.59%) | **118.62** vs 116.47 tok/s (+1.85%) | **553.5** vs 536.1 tok/s (`9.25s` vs `9.55s`, +3.24%) | **110.70** vs 107.23 tok/s |
| `bench_4k_out1k` Run 2 (FM vs Basalt) | **6,540.0** vs 5,537.8 tok/s (+18.10%) | **122.12** vs 117.60 tok/s (+3.84%) | **568.9** vs 542.4 tok/s (`9.00s` vs `9.44s`, +4.89%) | **113.78** vs 108.47 tok/s |

### 2.3 Interactive 6/6 Decode Regression & Long Context (1K–256K vs Basalt SOTA)

- **Interactive Decode (128 tokens, 2 runs each)**: `zh_nihao` **`107.24 / 119.32`** vs `106.79 / 117.89 tok/s`; `zh_tech` **`114.68 / 120.45`** vs `112.96 / 118.48 tok/s`; `en_tech` **`117.62 / 120.94`** vs `115.64 / 116.59 tok/s` (`6/6` wins).
- **`serving/chat_cli` 512-token streaming**: **`115.18 tok/s`** (Run 1, median `8.62 ms`) / **`122.26 tok/s`** (Run 2, median `8.19 ms`).
- **Long Context (`1K / 64K / 128K / 256K` vs `Basalt@8a71034 --kv int8 --max-context 262272`, `gen_len=32`, 2 runs)**:
  - `64K`: Prefill **`6,447.6`** vs `6,125.3 tok/s` (`+5.3%`), Decode **`103.38`** vs `79.75 tok/s` (`+29.6%`)
  - `128K`: Prefill **`6,242.5`** vs `6,014.8 tok/s` (`+3.8%`), Decode **`96.33`** vs `78.20 tok/s` (`+23.2%`)
  - `256K`: Prefill **`5,896.5`** vs `5,760.3 tok/s` (`+2.4%`), Decode **`85.98`** vs `74.05 tok/s` (`+16.1%`)
  - `64K / 128K / 256K` greedy output `first_8_tokens = [760, 14367, 26565, 1472, 279, 32469, 13, 8618]` is **8/8 bit-exact** with Basalt SOTA.

![Per-operator latency profile](./figures/operator-latency.svg)

![Execution graph trace](./figures/graph-trace.svg)

---

## 3. Prefill Kernel Suites & Optimizations

| Kernel Suite (`T=1024`) | Median Latency (`ms`) | All 5 Runs (`ms`) | Highlights |
| --- | ---: | --- | --- |
| `prefill-gdn-chunked-wy` (30 layers) | `18.33` | `[18.09, 18.50, 18.33, 18.32, 18.37]` | `sm120_chunked_wy` `tl.dot` + `num_stages=3`, zero register spills |
| `prefill-qsa-flash-attn` (10 layers) | `4.91` | `[4.89, 4.93, 4.93, 4.91, 4.90]` | 128B-stride pooled INT8 QSA indexer + 128-bin packed radix top-K + register-cached `QPT=4` union FlashAttention |
| `prefill-q6k-mma` (40 layers, 160 proj) | `70.63` | `[71.18, 70.66, 70.63, 70.57, 70.56]` | Affine INT8 `Q6_K` Tensor Core MMA (`tile_n` tuned, 0 spills) |
| `prefill-hc8-residual-mma` (40 layers) | `76.96` | `[76.95, 76.94, 76.96, 76.96, 76.96]` | Outer-`g` `hc8` MMA + fused `hyper_inject + hc_pre_norm` + batched `MADV_WILLNEED` PLE host staging |
| `prefill-nvfp4-moe-and-dual-bucket` (40 layers) | `63.60` | `[63.50, 63.53, 63.63, 63.65, 63.60]` | Grouped NVFP4 MoE (`SPLIT_M=4, BN=64` gate/up + hoisted `K=512` down) + `4x32` async `ColdExpertPrefillStager` + tail-slot workspace/KV borrowing |

![GDN Chunked WY kernel](./figures/kernel-prefill-gdn-chunked-wy.svg)

![Q6_K MMA kernel](./figures/kernel-prefill-q6k-mma.svg)

![HC8 Residual MMA kernel](./figures/kernel-prefill-hc8-residual-mma.svg)

![NVFP4 MoE kernel](./figures/kernel-prefill-nvfp4-moe-and-dual-bucket.svg)

![QSA FlashAttention kernel](./figures/kernel-prefill-qsa-flash-attn.svg)

---

## 4. Reproducing Compilation, Benchmarks & Interactive Chat

All compiler actions use the FlagMega CLI (`python -m flagmega`) targeting `nvidia-sm120` with `--codegen-backend triton`.

```bash
export CUDA_VISIBLE_DEVICES=0
WORK_DIR="examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4"
CHECKPOINT="/path/to/RadixArk-Qwen4-35B-A3B-NVFP4"
EXPERT_PROFILE="/path/to/qwen4exp-40x256.prof"
OUT_ROOT="/path/to/scratch-volume"

# 1. Compile & verify the tri-bucket Artifact/v3 executable (decode + prefill_short + prefill, 256K INT8 KV)
FLAGMEGA_QWEN4_KV_QUANT=int8_g64 \
FLAGMEGA_QWEN4_MAX_CONTEXT=262400 \
FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS=8192 \
FLAGMEGA_HOST_Q8_CACHE_DIR="$OUT_ROOT/host-q8-tables" \
  python3 "$WORK_DIR/compile.py" \
  --checkpoint "$CHECKPOINT" \
  --expert-profile "$EXPERT_PROFILE" \
  --hybrid-q6k-q8 \
  --enable-prefill \
  --prefill-short-max 256 \
  --screen-dp4a3 \
  --output "$OUT_ROOT/qwen4-sm120-256k"

python3 -m flagmega artifact verify "$OUT_ROOT/qwen4-sm120-256k" --json

# 2. Measure prefill + decode across P=1024 / 32 / 128 / 2048
FLAGMEGA_EXPERT_PROFILE="$EXPERT_PROFILE" \
  python3 "$WORK_DIR/benchmark/benchmark_prefill.py" \
  "$OUT_ROOT/qwen4-sm120-256k" \
  --device cuda:0 \
  --runs 3 \
  --output "$OUT_ROOT/benchmark.json" \
  --runs-json "$OUT_ROOT/runs.json"

# 3. Interactive CLI chat with --fast-load
FLAGMEGA_EXPERT_PROFILE="$EXPERT_PROFILE" \
  python3 -m flagmega.serving.chat_cli \
  --artifact "$OUT_ROOT/qwen4-sm120-256k" \
  --checkpoint "$CHECKPOINT" \
  --device cuda:0 \
  --fast-load \
  -n 512
```

---

## 5. Directory Layout

- `compile.py` — Unified `nvidia-sm120` Triton-TLE compiler entrypoint (`--hybrid-q6k-q8 --enable-prefill --prefill-short-max 256 --screen-dp4a3`).
- `benchmark/benchmark_prefill.py` — Host-visible batch-1 greedy prefill + decode harness (`P=1024 / 32 / 128 / 2048`, `gen_len=64`).
- `benchmark/benchmark_sota_basalt.py` — Matched Basalt stdin-server prefill + decode benchmark harness.
- `benchmark/test_benchmarks.py` — CPU unit tests for both prefill/decode benchmark harnesses.
- `benchmark/prompts.json` — Fixed token-ID prompt suite (`32`, `128`, `1024`, `2048`).
- `benchmark/kernels/` — Standalone SM120 dynamic-shape Triton-TLE prefill microbenchmarks (`gdn_chunked_wy`, `qsa_flash_attn`, `q6k_mma`, `hc8_residual_mma`, `nvfp4_moe`).
- `artifacts/` — Weight-free published `Artifact/v3` compiler outputs (`ir/bufferized_tir/final.script`, per-bucket `ir/buckets/{decode,prefill_short,prefill}/bufferized_tir/final.script`, and `artifacts/published.json`).
- `figures/` — Provenance-pinned SVG figures published by `flagmega opt figures publish`.
