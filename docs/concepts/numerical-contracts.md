# Numerical contracts

FlagMega has two kinds of numerical promise, and they are easy to confuse:

1. **A profile** names the source runtime whose numerical behavior the importer reproduces.
2. **The compiler** preserves declared rounding boundaries through fusion and lowering, but
   it may also perform explicitly relaxed optimizations.

Neither is a blanket claim of bitwise equality with another framework. Token identity against
a stated reference is the practical check; cross-backend floating-point equivalence is not
claimed.

## Import profiles

Select a profile at import time with `--numerical-profile`. It is recorded in the module
metadata (`numerical_contract`) and cannot be changed later by passing a different value to
`compile --input`; the CLI rejects the mismatch.

| Profile | Value | Available for | Meaning |
| --- | --- | --- | --- |
| Default | `nncase` | All importers | The default contract; the importer's own rounding boundaries. |
| vLLM level 3 | `vllm-493bd8323-inductor-level3` | `llama3`, `qwen3` | Matches the vLLM/Inductor level-3 numerical behavior at the pinned revision. |
| vLLM AE10 level 3 | `vllm-ae10e855a-inductor-level3` | `qwen3.5_moe` | The corresponding contract for the MoE family. |

The values are intentionally versioned. "vLLM" alone is not a contract; the revision and
level are part of the name.

```sh
flagmega import --model "$CHECKPOINT" --full-model --mode decode-1 \
  --numerical-profile vllm-493bd8323-inductor-level3 \
  --output "$WORK_DIR/imported.py"
```

If you compare against a reference implementation, use the profile that matches that
reference, and keep it fixed across the whole comparison. Mixing profiles invalidates a
token-level diff.

## Rounding boundaries

A rounding boundary is a point where a value is stored in a narrower type and the result is
observable. FlagMega preserves these through fusion, packing, and lowering:

- **RoPE** promotes inputs and tables independently to FP32, computes the products and sum in
  FP32, and rounds only the result back to the input dtype — the nncase behavior.
  `F.nn.rope(..., rotary_dim=N)` represents partial rotation directly, without Slice/Concat
  nodes; the tail is copied unchanged. `F.nn.rotary_embedding(..., output_dtype="bfloat16")`
  expresses a rounded table at its producer's store boundary, avoiding a surrounding Cast.
- **Normalization** keeps its separate rounding boundaries; a RoPE profile change does not
  move them.
- **Fusions** preserve the producer's rounding boundary. A fused cast/activation around a
  kernel changes where the conversion lives, not whether it rounds.
- **Reductions** keep their reduction tree where the contract requires it. The C++ backend
  may reduce in a different order from Triton, which is visible in the low bits of a bf16
  statistic; the rounding boundary itself is preserved.

The full set of source-runtime numerical contracts is in
[Compiler contracts](../internals/compiler-contracts.md).

## Relaxed optimizations

Some transformations deliberately discard an intermediate rounding. They are labeled
**relaxed** in the code and in this documentation.

`FoldCast` eliminates identity casts and floating `A → B → A` round trips, including
narrowing round trips. Integer/boolean conversions and non-round-trip chains are not covered.
PreOps/PostOps do not perform this simplification.

Consequence: **selecting an import profile does not, by itself, promise full-sequence token
equality** after relaxed optimization. If your acceptance criterion is token identity, keep
relaxed passes out of the path or validate the exact workload you ship. If your criterion is
a numerical tolerance, state the metric and the threshold.

## Activation quantization

Quantizing a projection's activations is a numerical choice, so it is an attribute of the
projection in the typed IR (`activation_quantization` on `math.block_scaled_matmul` and
`nn.matmul_glu`), part of the semantic hash, kept by every checkpoint and resume, and sealed
in the artifact's IR. Templates implement the choice the IR makes; they do not make it.

| Value | Weights | Contract |
| --- | --- | --- |
| `dynamic_fp8` (default) | FP8 E4M3 | Per-block dynamic FP8 activations |
| `dynamic_fp8_sm90` | FP8 E4M3 | SM90 reciprocal FP8 quantization, BF16 input |
| `none` | FP8 E4M3 | Original activations |
| `q8_1_rne` | native IQ4_XS | Per group of 32 BF16 activations: `inverse = fl32(127 / amax)` (correctly rounded FP32 quotient), `q = rne(fl32(x * inverse))` (the product rounded to FP32, then half to even, as INT8), `scale = fp16(fl32(amax / 127))`; llama.cpp's MMVQ `q8_1` activation format. Native weight scales are unchanged. |

The CPU evaluator and the RDNA kernels follow the same arithmetic (IEEE FP32 division and multiplication, no fused multiply-add), so they agree at every rounding tie; the CPU evaluator applies the round trip before the native IQ4_XS dot, so the IR's
reference result follows the selected contract. `q8_1_rne` is implemented by the RDNA
native IQ4_XS templates of the [AMD Qwen3.8 example](https://github.com/flagos-ai/FlagMega/blob/main/examples/03-qwen3.8-27b/amd-rdna-iq4/README.md);
code generation rejects a `q8_1_rne` call that no installed template implements, and those
templates reject IQ4_XS calls that do not request it. The example records its acceptance
criteria next to the choice, in the module's `numerical_acceptance` metadata: greedy tokens
equal a llama.cpp HIP golden on the same GGUF, with the near-tie rule described there, and
finite logits.

## What to compare

| Check | What it proves | What it does not |
| --- | --- | --- |
| Token identity over N steps | The end-to-end path agrees with the stated reference on that prompt and profile | Bitwise equality of intermediates |
| Logit cosine / max absolute difference | Numerical closeness at a chosen boundary | Future-token identity after argmax ties |
| Finite logits + top-1 match | The run is healthy and the decision agrees | Distributional equality |
| Cross-backend token identity | The two codegen paths agree on this model and workload | Performance or universal equivalence |

The Qwen3.8 example uses a numerical gate before timing: generated tokens must match a fresh
`llama.cpp` golden, all logits must be finite, and eager/graph/reset trajectories must agree.
Its MTP draft is explicitly **not** bitwise equal to a single K = 10240 dot product because
the projection is split into two halves; the measured maximum logit difference against FP32
is reported, and top-1 matches. That is the level of honesty a numerical contract deserves.

## Practical rules

- Fix the profile at import; do not compare runs with different profiles.
- Record the reference implementation and its revision in any result you publish.
- Treat relaxed optimizations as a separate decision from the profile.
- Validate the workload you ship: prompt template, token count, sampling, and context length
  all affect token identity.
- When a mismatch appears, diff the IR first (`flagmega diff`), then the stage dumps
  (`--work-dir`, `--dump-flags`), then the reference.

## Next

- [Artifacts](../guides/artifacts.md) — how to run and verify a compiled result.
- [Benchmarking](../guides/benchmarking.md) — how to measure without lying to yourself.
- [Compiler contracts](../internals/compiler-contracts.md) — the precise numerical rules.
