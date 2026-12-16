# Import

Import turns a checkpoint into typed Python IR. It is the only stage that reads model
weights, and the only place where a source-runtime numerical profile is chosen.

## What a checkpoint can be

| Format | How it is passed | Extra |
| --- | --- | --- |
| `safetensors` directory | `--model /path/to/model-dir` (contains `config.json` and weights) | `.[safetensors]` |
| Single `safetensors` component | `--model /path/to/component.safetensors` | `.[safetensors]` |
| GGUF file | `--model /path/to/model.gguf` | `.[gguf]` |

The importer reads `config.json` for directory checkpoints and GGUF metadata for GGUF files.
It resolves the model family from `architectures` and `model_type`; there is no `--arch`
flag. Configless ComfyUI component files are recognized by tensor keys.

For a split Qwen4 checkpoint, pass the first `.gguf` shard as `--model` and keep the
remaining numbered shards in the same directory. FlagMega verifies the split order from GGUF metadata.

For Qwen4 checkpoints with a separate per-layer embedding (PLE) table, FlagMega looks in
the same directory for `ple-<model>.gguf` or `ple-<model>-<quant>.gguf`. `<model>` is the backbone
filename stem with the shard numbering and quantization suffix removed. For example,
`Model-IQ4_XS-00001-of-00003.gguf` prefers `ple-Model-IQ4_NL.gguf`, the legacy pairing.
FlagMega next checks for a sidecar with the same quantization suffix as the backbone.
If neither preferred file exists, FlagMega uses a single matching sidecar and reports an
error when there are multiple matches or no matches. PLE tables support `IQ4_NL`, `Q4_0`,
and `Q8_0` packed rows.

The Qwen4 and Qwen3.5 dense importers accept `Q4_0` and `Q8_0` GGUF weights for
embeddings and projections. Torch evaluation can decode both formats in the imported IR.
Triton code generation rejects `Q4_0` embeddings and matmuls.

The decode graph quantizes activations in 32-element Q8_1 groups for the native IQ4_XS,
Q4_K, Q5_K, and Q6_K projections. The executable stores the weights in their GGUF encodings.
IQ4_XS projections retain FP32 activation scales. Q5_K projections use the DS4 layout,
which stores two independently rounded FP16 fields for the activation scale and group sum.
The decoder activations and recurrent convolution state are FP32. The attention K/V cache is FP16.

## Supported families

| Family | Importer | Config keys | Modes |
| --- | --- | --- | --- |
| Llama 3.x | `llama3` | `LlamaForCausalLM` / `llama` | decode-1, prefill |
| Qwen3 | `qwen3` | `Qwen3ForCausalLM` / `qwen3` | decode-1, prefill |
| Qwen3.5 dense | `qwen3.5` | `Qwen3_5ForConditionalGeneration` / `qwen3_5` | decode-1, layer 0 only |
| Qwen3.5 / Qwen3.8 MoE | `qwen3.5_moe` | `Qwen3_5MoeForConditionalGeneration`, `Qwen3_5MoeForCausalLM` / `qwen3_5_moe` | decode-1, prefill |
| Qwen4 MoE | `qwen4_moe` | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` / GGUF `qwen4exp` | decode-1 |
| GLM5 MoE | `glm5_moe` | `Glm5NextForConditionalGeneration` / `glm5_next_text` | decode-1 |
| Qwen3-VL text conditioning | `qwen3_vl` | `Qwen3VLForConditionalGeneration` / `qwen3_vl` | prefill |
| Qwen Image 2.1 transformer | `qwen_image_21_dit` | `QwenImage21Transformer2DModel` / `qwen_image_21_dit` | prefill, denoise-step |
| Qwen Image 2.1 RGBA decoder | `qwen_image_21_vae` | `AutoencoderKLQwenImage21` / `qwen_image_21_vae` | vae-decode |
| DFlash | `dflash` | `DFlashForCausalLM` / `dflash` | decode-1 |

Dispatch must be unique. Two matching specs raise `Importer dispatch is ambiguous`; no match
raises `FlagMega has no ... importer for architectures=...`.

On `nvidia-sm120`, Qwen Image 2.1 executes all four compiled phases through the generated
Triton programs. Prefill uses native NVFP4 quantization and GEMMs. For up to 128 query tokens,
sequence attention keeps softmax probabilities and value accumulation in FP32.

## Whole model or one layer

```sh
# Layer 0 only: fast bring-up and backend probes
flagmega import --model "$CHECKPOINT" --layer 0 --output layer0.py

# The complete decoder
flagmega import --model "$CHECKPOINT" --full-model --output full.py
```

`--layer` defaults to 0. A layer import is a real graph, not a stub; it is useful for
checking a new target or a numerical change without paying for the full model. Some
importers only implement layer import (Qwen3.5 dense); `--full-model` then fails explicitly.

## Execution mode

```sh
# Batch-one, single-token decode
flagmega import --model "$CHECKPOINT" --full-model --mode decode-1 --output decode.py

# Static prompt of N tokens
flagmega import --model "$CHECKPOINT" --full-model --mode prefill --num-tokens 512 \
  --output prefill.py
```

The mode and token extent become module metadata. They are selected **at import**, not at
compile: `compile --input` with a mismatched `--mode` or `--num-tokens` raises an
`IRSchemaError`. This prevents silently compiling a graph for the wrong execution phase.

Prefill in this compiler is a static-token causal scan, not a batched continuous-batching
prefill. If you need a different prompt length, import another graph.

## Text-to-image components

Use `--full-model` for each component. The text encoder's `prefill` mode takes the full
formatted text token count. The transformer's `prefill` and `denoise-step` modes both take
the conditioning prefix length as `--num-tokens`. The released image grid uses 4096 tokens
and the VAE decodes the resulting latent grid into BF16 RGBA.

Build the batch-one pipeline with `--target nvidia-sm120 --codegen-backend triton`. The script
`examples/05-qwen-image-2.1-nvfp4/nvidia-rtx5060ti/t2i/build_t2i_suite.py` in the
repository imports and verifies all four artifacts.

## Numerical profile

```sh
flagmega import --model "$CHECKPOINT" --full-model --mode decode-1 \
  --numerical-profile vllm-493bd8323-inductor-level3 \
  --output imported.py
```

The default is `nncase`. The profile is recorded and cannot be changed on a later
`compile --input`. See [Numerical contracts](../concepts/numerical-contracts.md) for what a
profile promises.

## Integrity reports

A directory checkpoint is hashed once per source file during its first snapshot. If you have
already audited a checkpoint, reuse the result:

```sh
flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
  --checkpoint-integrity-report /path/to/report.json \
  --target nvidia-sm90 --emit-executable --output "$WORK_DIR/artifact"
```

The report must name the same checkpoint and contain successful SHA-256 records. Files
changed after the report are rejected. Digest reuse is bound to device, inode, size, mtime,
and ctime; a copied or replaced file is not treated as the audited one.

Integrity reports apply to safetensors **directories**. A GGUF file is covered by its own
hash check where the example requires one.

## What import writes

`flagmega import` writes two files:

| File | Contents |
| --- | --- |
| `imported.py` | The executable Python checkpoint |
| `imported.script` (or the companion suffix for the dialect) | The readable text form |

The pair is the same module. Use the Python file for edits and resume; use the text file for
reading and review.

## Common failures

| Error | Cause | Fix |
| --- | --- | --- |
| `config.json` not found | `--model` points at a parent or a weights file | Point at the directory that contains `config.json`. |
| `has no layer importer` | Unsupported family | Check the table above; file an issue with the config keys if it should be supported. |
| `has no full-model importer` | Importer implements only layer import | Use `--layer` on that family, or choose a family with a full-model importer. |
| `Importer dispatch is ambiguous` | Overlapping registry entries | Report it; this is a compiler bug, not a checkpoint problem. |
| `--mode does not match the saved IR` | Passed a different mode to `compile --input` | Select the mode at import; do not override it later. |
| `--numerical-profile does not match the saved IR` | Same, for the profile | Re-import with the intended profile. |

## Next

- [Edit and resume](edit-and-resume.md) — the first thing to do with the imported IR.
- [First model](../start/first-model.md) — the same path with a complete run.
- [Artifacts](artifacts.md) — what the compile produces.
