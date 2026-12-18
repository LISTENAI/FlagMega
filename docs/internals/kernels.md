# Kernel families

> **Implementation notes, not a tutorial.** The contracts these kernels must preserve are in
> [Compiler contracts](compiler-contracts.md). This page maps the optional implementations
> under `src/flagmega/codegen/` to the trade-off each one makes. The source and its tests are
> the authority.

Most kernels are ordinary Triton templates selected by the generic catalog. The variants
below are **optional**: a target policy or workload profile registers them, and the normal
propose → select path chooses them before lowering. Registering a factory never changes a
target's defaults.

| Family | Variant | Idea |
| --- | --- | --- |
| Dense matmul | `packed_k_major_mma_prefetch` | XOR-swizzled shared prefetch, same K32 MMA order |
| Dense matmul | `packed_k_major_mma_accumulator` | split-K partitions merged with FP32 `add_rn` |
| Block FP8 | `cooperative_wgmma` | grid-wide raw dots, ordered scale merge |
| Partitioned linear | `mma`, `wgmma_local` | one BF16 rounding per K part, FP32 sum |
| Partitioned block-scaled linear | `local` | K128 parts rounded independently; `P` stays visible |
| Matmul GLU | `cooperative_wgmma` | two-phase barrier, ordered merge |
| Sparse experts gate/up | `cooperative_wgmma` | distributed K128 raw dots, preserved merge |
| Sparse experts gate/up | `complete_k_wgmma` | quantize once, one full-K accumulator |
| KDA input projection | `wgmma_local`, `wgmma`, `mma` | six projections, 64-row tasks, TMA double buffer |
| mHC pre | `cooperative_stream_fma`, `cooperative_contiguous_tf32` | three phases, two grid barriers |
| FTT | `<ftt/ftt.h>` | Static-shape and vector API for C++ codegen |

## Dense matmul

**Prefetch.** `packed_k_major_mma_prefetch` keeps the existing M16/N16, K32 MMA sequence and
one FP32 accumulator; only operand movement changes. Weights are staged in XOR-swizzled
shared rows (`vec=8`, `perPhase=1`, `maxPhase=8`) because plain 2048-byte rows conflicted at
N16/K1024. The default budget is 16384 BF16 weight elements, `PK ≤ 2048`, two private buffers
capped at 36864 bytes. The GLM profile selects single rows with at most 16 outputs and
K ≥ 1024; the kernel itself also accepts multiple N tiles and masked K/N tails.

**Accumulator.** `packed_k_major_mma_accumulator` has an FP32 semantic accumulator and
supports `ftt.packed_matmul` vector packets. `accumulation_splits` is a positive power of two
and K must be divisible by `splits * block_k`; each partition starts at zero and merges with
`libdevice.add_rn` in ascending partition order. `weight_load_layout="coalesced"` gives the
N8/K16 packet a coalesced global-load layout; `"mma"` retains the older direct layout for
comparison.

## Block FP8

`cooperative_wgmma` parallelizes the independent raw dots of a dynamically quantized FP8
projection while preserving the original ordered FP32 recurrence, including the rounded
`A_scale * B_scale`. It requires one token, complete K128 blocks, BF16 scalar activations,
N-major FP8 weights, FP32 scales, and a single contiguous N owner. Raw dots write declared
FP32 scratch, one grid barrier separates the phases, then each owner performs one FP32 FMA
per real K block in order. Private scratch, split-K, multistage, and dynamic views are
rejected.

## Partitioned linear

`nn.partitioned_linear` computes BF16 `[1,K] × [N,K]` over equal contiguous K partitions.
Each part uses an FP32 accumulator, rounds to BF16, and the partials are summed in FP32
before the final BF16 rounding. A single final rounding is not equivalent. K may be
chip-sharded only when each owner holds one whole semantic partition; FP8 weights are not
supported. On SM90, `mma` masks incomplete K tiles and `wgmma_local` requires complete K512
tiles. Each output tile stays in one CTA, so no global scratch or cross-CTA reduction is
needed.

`nn.partitioned_block_scaled_linear` is the FP8 counterpart: BF16 `[T,K]`, scalar E4M3FN
`[N,K]`, FP32 block scales, and a BF16 `[P,T,N]` result. Each K part ends on a K128 boundary
and rounds independently; `P` remains observable, so there is no implicit partial sum. The
SM90 kernel assigns complete `(partition, token, N tile)` tasks to CTAs.
`dynamic_fp8_sm90` uses the rounded combined scale; `dynamic_fp8` keeps separate scale
products and compensated addition.

## Matmul GLU

Optional SM90 `cooperative_wgmma` for FP8 gate/up with broadcast BF16 activation and FP32
scales. Each `(chip N64, K128)` raw product is computed once across the grid; gate/up FP32
partials and the activation scale are published, one grid barrier follows, and each original
owner merges its real K blocks in order with `fma(raw, A_scale * B_scale, acc)`. The caller
provides the three FP32 workspaces. BF16 projection, clamp, SiLU, and final multiply
boundaries are unchanged.

## Sparse experts gate/up

`cooperative_wgmma` distributes K128 raw dots across the chip and preserves the ordered
scale merge. It requires fixed extents, K divisible by 128, BF16 activations, FP8 E4M3
weights, and FP32 128×128 block scales. Two FP32 workspaces (`projection_partials`,
`activation_scales`) are declared before selection; every CTA reaches the grid barrier.

`complete_k_wgmma` instead quantizes each `(token, route, K128)` once, publishes FP8
activations and FP32 scales, then lets each output task accumulate every K block in order —
no partials and no final K merge. N32 uses M64 and N64 uses M128 to retain the native FP8
WGMMA method. `num_stages` controls one to four weight-prefetch stages. It is not installed in
the accepted full-model profile; isolate and measure before selecting it.

## KDA input projection

`nn.kda_input_projection` covers six BF16 projections of one decode input: `q, k, v,
beta_logits, forget_a, output_a`. Each dot accumulates in FP32 and rounds once to BF16.
Convolution, gate activations, second low-rank projections, normalization, and mutable state
stay explicit consumers. K remains complete; Q/K/V and beta shard by head, while the two
low-rank matrices stay replicated. The SM90 WGMMA variants require complete K512 tiles and
use typed double-buffered storage. `wgmma_local` keeps both transfers and compute inside the
entry's eight compute warps; `wgmma` adds four producer warps (a 384-thread CTA) and is an
explicit warp-specialized choice. `mma` covers other positive K with masked K32 tails.

## mHC pre

`cooperative_stream_fma` and `cooperative_contiguous_tf32` implement the existing
`nn.mhc_pre` contracts `stream_fma_128` and `contiguous_tf32`. Three storage-separated
phases: grid-strided projection partials, one CTA per token merges splits and computes the
existing RMS/sigmoid/Sinkhorn expressions, then grid-strided output collapse. Two grid
barriers separate the phases; a single-CTA launch uses CTA barriers instead. The workspace
holds `(C + 1) * S + hc` FP32 elements per token, where `C = hc * (hc + 2)` and `S` is the
logical split count. Inputs must be complete logical replicas in canonical, chip-shared
storage.

## FTT

The C++ backend uses FTT headers. Adapted files keep Canaan's Apache-2.0 notices in
`src/flagmega/codegen/cpp/ftt/THIRD-PARTY-LICENSE`. Include `<ftt/ftt.h>`. The common API
supports C++17, CUDA host/device compilation, and a freestanding RISC-V toolchain. Shapes,
dimensions, and strides are fixed or runtime values; vectors support multidimensional and
partial indexing, broadcasting, unaligned loads/stores, arithmetic, reductions, and `vmma`.
`cast_elem` keeps shape for equal-width and boolean casts, adds an axis when widening, and
removes it when narrowing. Tensor views use caller-owned memory; native vector storage is
owned by the value.

## Shared rules

- Optional variants never change generic defaults; selection is explicit and happens before
  lowering, allocation, and synchronization planning.
- Every variant preserves its operation's numerical contract: ordered FP32 merges and
  explicit BF16 roundings. A reassociated sum is a different kernel, not a faster variant.
- Workspaces, barriers, and memory effects are declared before bufferization. Undeclared
  scratch, private peer storage, and partial CTAs at a grid barrier are rejected by the
  renderer.
- A kernel-level pass is not a full-model result. Correctness, spill, and performance gates
  are separate, and every timing claim carries its hardware and boundary.

Triton templates live under `src/flagmega/codegen/triton/kernels/<category>/<family>/`
(with target-specific variants under `platforms/<vendor>/<arch>/`), and C++ templates live
under `src/flagmega/codegen/cpp/templates/kernels/<category>/<family>/`.
Both backends keep cross-family template partials in `kernels/_shared/` (for example
`kernels/_shared/ggml/`). Triton uses the same categories for `renderers/<category>/`
(with quantized formats grouped under `renderers/quantized/<format>/`),
`candidates/<category>/`, and `microkernels/<category>/`. Native CUDA helper sources live
outside Python packages under `src/flagmega/codegen/triton/assets/cuda/<vendor>/<arch>/`,
and L5 runtime `@triton.jit` kernels live under
`src/flagmega/runtime/backends/triton/kernels/{portable,ascend/c220,nvidia/{common,sm90,sm120}}/`.

Filenames follow the 5-axis taxonomy in
[Architecture and design philosophy](../concepts/architecture.md): directories carry role
and platform, so modules omit redundant `_renderer`/`_implementations` suffixes and chip
prefixes inside `<vendor>/<arch>/`.

The canonical categories in `flagmega.codegen.categories` are `attention`, `recurrent`,
`matmul`, `quantized`, `moe`, `norm`, `residual`, `elementwise`, `tensor`, `embedding`,
`sampling`, and `distributed`. Renderers may use modules in their own category
if the imports remain acyclic. In order from lowest to highest, the import levels are
`common`, `distributed`, `tensor` and `elementwise`, `quantized` and `norm`, then
`matmul`, `attention`, `recurrent`, `moe`, `residual`, `embedding`, and `sampling`.
Across categories, imports point to a lower level.

Tests live under `tests/codegen/triton/kernels/` and `tests/runtime/`. FTT headers are in
`src/flagmega/codegen/cpp/ftt/include/ftt/`.
