# FlagMega documentation

This is the map. Pick the path that matches what you are doing; every page states its
prerequisites, what you will have at the end, and where to go next.

The [FlagMega documentation site](https://flagos-ai.github.io/FlagMega/) includes the
[Design Review Hub](design/index.md) and a [Code Atlas](atlas/index.md) generated from
the source checkout at build time. For local source lookup, use
[`flagmega query`](reference/cli.md#query).

## Choose a path

| You are… | Read this, in order | You will end with |
| --- | --- | --- |
| **Running a model** | [Installation](start/installation.md) → [Quickstart](start/quickstart.md) → [First model](start/first-model.md) | A verified artifact and one decode step on a real checkpoint |
| **Understanding the compiler** | [Architecture](concepts/architecture.md) → [Pipeline](concepts/pipeline.md) → [IR](concepts/ir.md) → [Targets](concepts/targets.md) → [Numerical contracts](concepts/numerical-contracts.md) | A mental model of layers, taxonomy, stages, decisions, and artifacts |
| **Reviewing a design change** | [Design Review Hub](design/index.md) → [Code Atlas](atlas/index.md) → [Review Radar](atlas/radar.md) | The owning boundary, source dependencies, and symbols to inspect |
| **Changing compiler decisions** | [Import](guides/import.md) → [Edit and resume](guides/edit-and-resume.md) → [Artifacts](guides/artifacts.md) | A hand-edited IR checkpoint that compiles and verifies |
| **Serving text** | [Serving](guides/serving.md) → [Benchmarking](guides/benchmarking.md) | A chat CLI run with per-response metrics |
| **Driving it with an agent** | [Agent guide](agents/README.md) → [Prompts](agents/prompts.md) → [Skill](agents/skill.md) → [`AGENTS.md`](https://github.com/flagos-ai/FlagMega/blob/main/AGENTS.md) | An agent that compiles, edits, verifies, and measures without hand-holding |
| **Extending the compiler** | [Architecture](concepts/architecture.md) → [Compiler contracts](internals/compiler-contracts.md) → [`CONTRIBUTING.md`](https://github.com/flagos-ai/FlagMega/blob/main/CONTRIBUTING.md) → [Stages reference](reference/stages.md) | A new pass, target, or backend that passes all lint and test gates |

## Full map

### Start

- [Installation](start/installation.md) — FlagTree, FlagMega, extras, backends, and the install check.
- [Quickstart](start/quickstart.md) — build, verify, inspect, and diff IR with no GPU and no weights.
- [First model](start/first-model.md) — compile a real checkpoint, verify the artifact, run one decode step.

### Concepts

- [Architecture](concepts/architecture.md) — L0–L6 layer DAG, zero-legacy boundary contracts, 5-axis directory taxonomy, and `flagmega lint` gates.
- [Pipeline](concepts/pipeline.md) — stage groups, where the editable boundaries are, and how resume works.
- [IR](concepts/ir.md) — typed Python IR, builders, dialects, semantic hashes, and text dumps.
- [Targets](concepts/targets.md) — the target matrix, what a target owns, placement, and selection points.
- [Numerical contracts](concepts/numerical-contracts.md) — import profiles, rounding boundaries, and relaxed transforms.

### Design review and Code Atlas

- [Design Review Hub](design/index.md) — layer overview, review paths, and measured figures.
- [System layering and taxonomy](design/00-architecture.md) — layers, host composition, and source placement.
- [Core IR, fusion, and dialects](design/01-ir-and-dialects.md) — typed operators and extension isolation.
- [Staged pipeline, rewrites, and selection](design/02-pipeline-and-selection.md) — editable boundaries and decisions.
- [Targets, codegen, and microkernels](design/03-targets-and-codegen.md) — capabilities, policies, catalogs, and backend emission.
- [ABI, artifacts, and runtime](design/04-abi-artifacts-and-runtime.md) — verification and compiler-free execution.
- [Numerical contracts, lint, and query](design/05-numerics-and-gates.md) — numerical evidence, optimization gates, and source lookup.
- [Code Atlas](atlas/index.md) · [Review Radar](atlas/radar.md) — live module graphs, symbol inventories, and source metrics.

### Guides

- [Import](guides/import.md) — supported checkpoints, importer dispatch, modes, and integrity reports.
- [Edit and resume](guides/edit-and-resume.md) — the flagship workflow: stop, edit, verify, resume, diff.
- [Artifacts](guides/artifacts.md) — layout, manifest, verification, execution, and provenance.
- [Serving](guides/serving.md) — the standalone chat CLI, sampling, metrics, and CUDA Graph.
- [Benchmarking](guides/benchmarking.md) — matched baselines, numerical gates, and honest reporting.
- [Distributed](guides/distributed.md) — multi-GPU placement, FlagCX/NCCL, and the multi-gpu test markers.

### Agents

- [Agent guide](agents/README.md) — the CLI contract, integration levels, and guardrails.
- [Prompt library](agents/prompts.md) — copy-paste goals for compile, optimize, debug, and review.
- [Developer skill](agents/skill.md) — the `flagmega-developer` optimization workflow on `flagmega opt`.

### Reference

- [CLI](reference/cli.md) — every command, option, JSON envelope, and exit code.
- [Stages](reference/stages.md) — all 46 stages with input/output states and purpose.
- [Artifact format](reference/artifact-format.md) — directory layout, manifest fields, and section kinds.
- [Environment](reference/environment.md) — stable environment variables and test knobs.

### Community

- [QQ group](community/qq.md) — 1085142103, how to ask, and what to include.
- [Contributing](https://github.com/flagos-ai/FlagMega/blob/main/CONTRIBUTING.md) — setup, tests, documentation rules, and review.

### Help

- [FAQ](faq.md) — short answers to the questions that come up first.
- [Troubleshooting](troubleshooting.md) — install, import, compile, codegen, and runtime failures.

### Internals

- [Compiler contracts](internals/compiler-contracts.md) — the long-form engineering reference moved
  from the package README: IR semantics, packing, distribution, FTT, numerical behavior, and
  validated state. It is precise, dense, and not the first thing to read.
- [Kernel families](internals/kernels.md) — optional Triton and C++ kernel variants, category
  import ordering, and template/runtime-kernel layout.

## Documentation conventions

- **Every command is meant to be run.** Blocks assume the repository root unless a page says
  otherwise. Examples that need a checkpoint name it explicitly.
- **Every page has a job.** Start pages get you to a result. Concepts explain a mechanism.
  Reference is exhaustive and may be skimmed. Internals are for people changing the compiler.
- **Numbers carry their method.** A performance number is only published with its hardware,
  software revision, measurement boundary, and comparison. If a result is a tie, it says tie.
- **The docs are checked.** Cross-links are link-checked, and the IR snippet in the README and
  quickstart is executed as a test. A doc change that breaks a command is a bug.

## Version

The package version is `0.1.0.dev0`. The FlagTree revision is pinned in
[`ci/flagtree-ref.txt`](https://github.com/flagos-ai/FlagMega/blob/main/ci/flagtree-ref.txt). Commands in this documentation target that
pair; a different FlagTree revision may change target behavior or generated source.
