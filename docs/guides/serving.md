# Serving

FlagMega serves full-vocabulary text decoder artifacts directly. The chat CLI loads the
tokenizer and config from the checkpoint and uses the weights packed into the artifact.
Multi-bucket `flagmega.artifact/v3` executables support chunked prefill, single-token CUDA
Graph decode, and continuous batching. Legacy single-token artifacts still serve prompts
through the compiled causal token scan.

## Run

```sh
python -m flagmega.serving.chat_cli \
  --artifact "$ARTIFACT" \
  --checkpoint "$CHECKPOINT" \
  --n-predict 128 \
  --metrics-file .local/chat.jsonl
```

Compile and verify a multi-bucket executable for an RTX 5060 Ti with these commands.

```sh
flagmega compile --model "$CHECKPOINT" --full-model --target nvidia-sm120 \
  --buckets 1,2-16,17-64 --max-num-seqs 8 --emit-executable --output "$ARTIFACT"
flagmega artifact verify "$ARTIFACT"
```

With these intervals, the chat CLI consumes a prompt in chunks of up to 64 tokens. The
runtime dispatches each actual chunk length to its matching bucket. A 20-token prompt
uses `[17, 64]` with one selected logit row, and each subsequent decode step uses the
`[1, 1]` CUDA Graph bucket on CUDA. An attention-only model reuses the exact cached
prefix of the next turn and prefills its remaining suffix. Hybrid models replay the
prompt to rebuild recurrent state. Use `--bucket decode` when compiling a single-token
artifact.

## Flags

| Flag | Meaning |
| --- | --- |
| `--artifact PATH` | Compiled artifact directory. |
| `--checkpoint PATH` | Checkpoint used for tokenizer/config files. |
| `--n-predict N` | Maximum tokens to generate. |
| `--prompt TEXT` | Run one turn with this prompt, then exit unless `--interactive`. |
| `--interactive` | Continue after the first turn. |
| `--metrics-file PATH` | Append per-response metrics as JSONL. |
| `--no-cuda-graph` | Use eager execution instead of CUDA Graph (default: CUDA Graph). |

Sampling follows the conventions of the llama.cpp CLI: greedy by default, or a seeded
temperature/top-k/top-p configuration. EOS handling and explicit context limits are
supported. There is **no implicit history truncation or context shifting**; if the context is
full, the run stops rather than silently rewriting your conversation.

## Interactive mode

| Command | Action |
| --- | --- |
| `/reset` | Clear the conversation state. |
| `/stats` | Print the current session statistics. |
| `/help` | Show the command list. |
| `/exit` | Leave the session. |

Multiline input ends with a backslash (`\`). System prompts and the checkpoint's chat
template are honored.

```text
> /help
Commands: /reset, /stats, /help, /exit
Multiline input ends with \
> Explain paged attention in one paragraph.
...
```

## Metrics

Each response can append a JSONL record with:

| Group | Fields |
| --- | --- |
| Preparation | Loading, JIT, and graph preparation time |
| Prompt | Prompt evaluation time, cached tokens, time to first token (TTFT) |
| Decode | Mean, median, and p95 per-token latency; decode throughput |
| Total | Total generation time and output throughput |
| Context | Memory usage, artifact and serving-source identities |

Two conventions matter when comparing numbers:

- **Decode counts exclude the first output token** produced by prefill. It is a prefill
  result, not a decode step.
- **Interactive callback time is included; human input wait and setup are not.**

The metrics file is JSONL, one record per response, so it can be appended across a session
and analyzed without parsing stdout.

## Continuous batching

Use `ContinuousBatchEngine` with a loaded Ragged text runtime to serve multiple token
prompts from one host loop. Each step packs decode tokens first, then fits prefill
chunks into the remaining budget. The runtime receives compact token and sequence
metadata and computes logits only for sequences that emit in that step. A batch made
entirely of intermediate prefill chunks selects one logit row to meet the artifact's
lower bound and discards that row.

```python
from flagmega.runtime import load
from flagmega.serving import ContinuousBatchEngine

with load(artifact_path, device="cuda:0") as runtime:
    engine = ContinuousBatchEngine(runtime, max_batched_tokens=64)
    first = engine.submit(first_prompt_ids, max_new_tokens=32, on_token=print)
    second = engine.submit(second_prompt_ids, max_new_tokens=16)
    results = engine.run_until_complete()
    print(results[first].token_ids, results[second].metrics)
```

`step()` runs one batch and returns the token IDs emitted by request ID. Queue further
requests between steps, or use `generate_batch()` for a list of prompts with the same
generation settings. Callbacks run synchronously. Set `chunk_size` to cap total tokens
per step below the compiled token limit.

The engine shares one KV pool and, where present, one recurrent state pool across
requests. Attention-only models reuse full matching KV pages, with the final prompt
token evaluated to produce logits. Recurrent models allocate a separate state slot per
active request. `buckets_used` counts dispatches and `prefix_cache_hits` counts reused
pages. Completed requests release their pages and recurrent slots. Cached pages are
evicted as space is needed, and `reset()` clears requests and the prefix cache.

## A sane first session

```sh
ARTIFACT=.local/trials/full64/artifact
CHECKPOINT=/path/to/model

python -m flagmega.serving.chat_cli \
  --artifact "$ARTIFACT" --checkpoint "$CHECKPOINT" \
  --prompt "Write one sentence about compiler IRs." \
  --n-predict 32 --metrics-file .local/chat.jsonl

python -m json.tool .local/chat.jsonl | tail -40
```

Start short. A 32-token sample is enough to see the path work; it is not enough to judge
throughput. For a performance number, use the matched method in
[Benchmarking](benchmarking.md).

## Next

- [Benchmarking](benchmarking.md) — measure decode without fooling yourself.
- [Artifacts](artifacts.md) — verify the artifact before serving it.
- [Example 03](https://github.com/flagos-ai/FlagMega/blob/main/examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/README.md) — a served
  quantized model with MTP.
