# Serving

FlagMega ships a small standalone text-serving path. It is not vLLM and it does not run a
Transformers model forward. It loads the tokenizer and config from the checkpoint and
executes a full-vocabulary, single-token paged-attention artifact for both prompt ingestion
and generation.

That makes it useful for seeing the compiled artifact behave as a model, with honest
per-response timings, without adding a serving framework to the dependency graph.

## Run

```sh
python -m flagmega.serving.chat_cli \
  --artifact "$ARTIFACT" \
  --checkpoint "$CHECKPOINT" \
  --n-predict 128 \
  --metrics-file .local/chat.jsonl
```

The artifact must be an executable decode artifact for the model. The checkpoint supplies
the tokenizer and configuration; it does not supply weights to the runtime, because the
weights are already packed into the artifact.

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

## What this path is not

- It is not batched serving. Prefill is a compiled-token causal scan, not continuous
  batching, and the graph is for a fixed token extent.
- It does not import vLLM, Transformers' model classes, or a third-party inference engine.
  `transformers` is only an optional extra for the tokenizer helper.
- It does not promise cross-framework token equality. See
  [Numerical contracts](../design/05-numerics-and-gates.md).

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
