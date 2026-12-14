# Llama 3.2 1B BF16 on NVIDIA H800

The shortest end-to-end path: compile a real decoder for SM90, verify the artifact, and run
one batch-one decode step.

**Hardware:** NVIDIA H800 (or another SM90 card). **Model:** Llama 3.2 1B Instruct BF16,
safetensors. **Time:** ~10 minutes after the first compile.

## What you will learn

- How `compile --model` turns a checkpoint into an executable artifact.
- What `artifact verify` checks.
- What a decode step returns: logits, the greedy next token, and the paged KV state.

## Prerequisites

- FlagTree with TLE for NVIDIA, then FlagMega — [Installation](../../../docs/start/installation.md).
- A local Llama 3.2 1B Instruct BF16 safetensors checkpoint containing `config.json` and the
  weights. Obtain it from the publisher under its terms.
- A free H800-class GPU. Set `CUDA_VISIBLE_DEVICES` explicitly.

Run these commands from the **repository root**.

## Run

```sh
export CUDA_VISIBLE_DEVICES=0
CHECKPOINT=/path/to/Llama-3.2-1B-Instruct
WORK_DIR="$(mktemp -d)"

flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
    --target nvidia-sm90 --emit-executable --output "$WORK_DIR/artifact"
flagmega artifact verify "$WORK_DIR/artifact"

python - "$WORK_DIR/input.pt" <<'PYTHON'
import sys

import torch

torch.save(torch.tensor([128000], dtype=torch.int32), sys.argv[1])
PYTHON

flagmega artifact run "$WORK_DIR/artifact" --input "$WORK_DIR/input.pt" \
    --device cuda:0 --output "$WORK_DIR/output.pt"

python - "$WORK_DIR/output.pt" <<'PYTHON'
import sys

import torch

output = torch.load(sys.argv[1], weights_only=True)
assert torch.isfinite(output["logits"]).all()
print("Next token ID:", output["next_token"].item())
PYTHON
```

## What just happened

| Step | What it did |
| --- | --- |
| `compile --model` | Imported the full 16-layer decoder, rewrote it, selected a distribution and kernels for SM90, lowered to TIR, planned buffers, and emitted kernels plus packed weights. |
| `artifact verify` | Checked the manifest, the final IR, and every recorded section's digest. |
| `artifact run` | Loaded the runtime, created the KV state, ran one token, and saved logits, the greedy next token, and the KV cache. |

The saved output contains logits, the greedy next token, and the paged KV cache after that
step. The next token is computed on the device; the host only reads the scalar.

## What to check

- `artifact verify` exits 0.
- `torch.isfinite(output["logits"]).all()` is true.
- The next token is a plausible continuation for the prompt you chose. This example uses a
  bare token id (128000 is the beginning-of-text token for Llama 3), so the "prompt" is
  deliberately minimal.
- The compile printed no target or adapter warnings. If it did, read them before timing.

The first compile is slower because FlagTree compiles kernels once. Reusing the same
`WORK_DIR` does not speed it up; use `--rdata-cache-dir` to reuse the packed weight image
across builds.

## Common issues

| Symptom | Cause | Fix |
| --- | --- | --- |
| `No full-model importer` | Wrong checkpoint or unsupported family | Check `config.json` has `LlamaForCausalLM` / `llama`. |
| OOM during compile | Packing plus source weights exceed RAM | Use `--rdata-cache-dir`, or try `--layer 0` first. |
| `artifact run` fails on a non-H800 | Target mismatch | Compile for the actual card's target. |
| Empty or nonsensical token | This is a bare token id, not a chat prompt | Use the chat CLI or a real prompt for a meaningful continuation. |

## Next

- [Qwen3 1.7B on AMD RDNA](../../02-qwen3-1.7b/amd-rdna-bf16/README.md) — the AMD path.
- [Qwen3.8 27B IQ4_XS on RTX 5060 Ti](../../03-qwen3.8-27b/nvidia-rtx5060ti-iq4/README.md) —
  quantized streaming and MTP.
- [First model](../../../docs/start/first-model.md) — the same path with more explanation.
- [Artifacts](../../../docs/guides/artifacts.md) — what is inside the directory.
