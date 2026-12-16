# Qwen4-35B-A3B Q4_0 on Ascend 910

Compile a batch-one Qwen4 decoder to a verified Triton artifact for Ascend 910.
Compilation time depends on the checkpoint size and the rdata cache.

## Requirements

- Ascend 910 with CANN, PyTorch, and torch-npu.
- An Ascend FlagTree build and FlagMega with the GGUF extra. See the
  [installation guide](../../../docs/start/installation.md). The backend needs
  the public TLE mesh API from [FlagTree PR #1968](https://github.com/flagos-ai/FlagTree/pull/1968).
- A Qwen4-35B-A3B Q4_0 GGUF checkpoint. Keep any remaining shards and the Q8_0 PLE
  companion beside its first shard.

## Compile and verify

Run from the repository root. Set `CHECKPOINT` to the first shard and set
`ARTIFACT` to the output directory.

```sh
python examples/04-qwen4-35b-a3b/ascend-910-q4_0/compile.py \
  --checkpoint "$CHECKPOINT" --output "$ARTIFACT" --topology ascend-910c-24aic
```

The script uses target `ascend-910` and verifies the emitted artifact. Pass
`--topology auto` to resolve the visible device or choose a documented
[Ascend topology](../../../docs/concepts/targets.md#device-topology).

## Decode

With the intended device visible as `npu:0`, save a valid input token ID in a
one-element `torch.int32` tensor. Run a step and inspect the saved logits.

```sh
flagmega artifact run "$ARTIFACT" --input "$INPUT" --device npu:0 --output "$OUTPUT"
```

For longer runs, the [benchmark guide](../../../docs/guides/benchmarking.md) explains
the numerical gate and timing boundary. The [benchmark script](benchmark/benchmark.py)
and [prompt fixtures](benchmark/prompts.json) are available in this example.
