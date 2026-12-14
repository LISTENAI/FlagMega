# Workflow and state machine

The run is one append-only event log (`optimize/state/events.jsonl`) and one
repaired snapshot (`optimize/state/run.json`). Every command appends an event
through one lock; a command that the current state forbids exits 1 and writes
nothing. Read the state with `flagmega opt status --json`; never edit it.

## Phases

| Phase | Entered by | Leaves by |
| --- | --- | --- |
| `BASELINE` | `opt init --apply` | `opt start` once the s0 gate passes |
| `S1` | `opt start` | `s1_pass` → `S2`; `s1_blocked` → a question from `decide`; `finish` |
| `S2` | an `s1_pass` close | `s2_done`, `s2_stalled`, `s2_budget`, `finish` |
| `BLOCKED_USER` | `opt block` (or a gate the run cannot pass) | `opt unblock` |
| `DONE` | the closing decision or `finish` | — |

A blocked run accepts only the answer, bookkeeping for jobs that were already
running, and an asynchronous verifier. Time spent paused is recorded and is
not charged to the stage budget.

## A big loop

`opt loop start` → `PROFILE` → `GRAPH_PLAN` → `KERNEL_LOOPS` → `INTEGRATE` →
`VERIFY_MEASURE` → `DECIDE` → `opt loop close --outcome ... --rationale ...`.

| Stage | You record | The state refuses to advance until |
| --- | --- | --- |
| `PROFILE` | `opt profile capture` in a `--kind command` job, then `opt profile --file <profile.json> --job <job>` | a succeeded job recorded a valid `flagmega.profile/v1` |
| `GRAPH_PLAN` | `opt plan --file plan.json` | every hotspot is planned or has an `unplanned` reason |
| `KERNEL_LOOPS` | `opt loop attempt --kernel X`, then `opt measure --kind kernel_result` (including for `no_sota` kernels); for each accepted kernel, run `opt kernel trace --kernel X` in a `--kind command` job, then `opt kernel record --file <trace> --job <job>` | every kernel is qualified, `no_sota`, or replanned/waived, and every accepted kernel pins its swimlane (or the user waives it) |
| `INTEGRATE` | `opt loop artifact --path <artifact dir>` | the artifact verified (the CLI runs `flagmega artifact verify`) |
| `VERIFY_MEASURE` | `opt measure --kind candidate ...` | at least one verified candidate for this loop |
| `DECIDE` | `opt loop close` | the outcome matches what `opt decide` reports |

After `opt loop close`, run `flagmega opt figures collect` (the orchestrator runs
it directly, or through the collector role) and report the figures and the
dashboard line that moved. `opt report` refreshes the figures from the state
before it records, so a recorded report cannot lack current figures.

`opt decide` prints the outcome and why; `opt loop close` refuses an outcome
that contradicts it. Outcomes: `s1_pass`, `s1_blocked`, `continue`,
`s2_done`, `s2_stalled`, `s2_budget`.

## The plan file

[`../assets/examples/plan.json`](../assets/examples/plan.json) is a complete
plan the CLI accepts (a CPU test records it). Each kernel has an `id`, a
one-line `spec`, the profiled hotspots it `covers`, and either a pinned
`sota_per_op` measurement — taken on the task device at the kernel's boundary,
with its runs — or `"no_sota": true` with a `no_sota_reason` that names the
projects searched. Pinning a SOTA and claiming `no_sota` at once is refused.
`unplanned` maps every hotspot the plan deliberately leaves alone to the
reason. A later plan moves earlier kernels to `kernel_archive`, where their
records stay.

## Jobs & Fast-Iteration Policy

`opt dispatch` starts a detached worker that leases its cards by UUID, runs the
command in its own process group, writes `done.json`, and appends
`job_finished`. Kinds:

- `--kind codex` takes `--prompt`/`--prompt-file`; the model defaults to
  `gpt-6.2-sol` and executor dispatches should use `--effort high` (reserving
  `xhigh` for open-ended root-cause debugging). A codex job must write
  `result.json` in its job directory (see [roles](roles.md)) or it is recorded
  as failed.
- Use `--kind command` for deterministic runs that need no edits, including
  `opt profile capture`, `opt kernel trace`, and existing harnesses under
  `DIR/benchmark/` or `DIR/benchmark/kernels/` (`benchmark/benchmark.py`,
  `benchmark/numerics.py`, or SOTA harnesses). Pass the command's argv after
  `--`, as in
  `opt dispatch --kind command -- python benchmark/kernels/bench_op.py --out r.json`.

### Work-directory script layout

Keep the top level of `DIR/` limited to `README.md`, an optional top-level
entrypoint (`compile.py`), and curated subdirectories:

- `DIR/benchmark/` — end-to-end measurement harnesses (`benchmark.py`,
  `measure_e2e.py`), SOTA end-to-end and per-operator harnesses
  (`benchmark_sota*.py`, `sota_per_op*.py`), `numerics.py`, and prompt/reference
  token fixtures (`prompts.json`, `reference_tokens.json`).
- `DIR/benchmark/kernels/` — standalone per-operator microbenchmarks and parity
  scripts (`bench_<kernel>.py`).
- `DIR/<mode>/` (for example `DIR/mtp/`) — mode-specific multi-artifact builders,
  transactional numerics gates, and mode benchmarks (`build_mtp_suite.py`,
  `numerics_mtp.py`, `benchmark_mtp.py`).
- `DIR/artifacts/` and `DIR/figures/` — tool-published lightweight checkpoints
  (`opt artifact publish`) and derived figures (`opt figures publish`).
  Keep Python checkpoints, generated kernels, and figure JSON in the local
  publication. Keep the rendered SVGs with the versioned report.

Never dump `bench_*.py`, `benchmark*.py`, `numerics*.py`, or `sota_*.py` flat
into the root of `DIR/`.

`--gpu auto` leases free cards matching the task device; `--gpus N` requests
more than one. `--timeout` kills a job that overruns. `opt wait --any` blocks
until the first job ends and wakes you — run it in the background and end your
turn. `opt devices` shows cards, free/busy state, and whether each matches the
task device. `max_parallel_jobs` bounds running jobs.

Dispatched workers execute their assigned task and write
`$FLAGMEGA_JOB_DIR/result.json`. They can use `opt profile capture`,
`opt kernel trace`, and `opt devices`. The orchestrator can cancel a job with
`opt job cancel <job-id> --reason "<reason>"`.

Use `opt wait --any --follow-state` to wait through a gap between jobs.
`opt wait --since-revision <revision>` lets a session observe the next state
change while the run is idle. When another live session holds the orchestrator
lease, `opt brief` identifies it. Use `--takeover` on `opt brief` or `opt wait`
to claim the lease.

An S2 plan can pin a previously verified per-operator SOTA for the same kernel
by measurement ID in its `sota` field. An inline S2 SOTA measurement can cite
the succeeded benchmark job from the earlier loop.

### Mandatory Fast-Iteration Discipline (`KERNEL_LOOPS`)

To prevent multi-hour single-kernel turns while keeping every verification gate
100% intact:

1. **Parallel Isolated Worktrees (`--worktree`)**: When `max_parallel_jobs >= 2`
   and multiple task GPUs are free, run independent kernel small loops in
   parallel across isolated `git worktree` checkouts (`opt dispatch --worktree
   <wt> --gpu auto --effort high ...`), ensuring `<wt>/src` precedes the main
   checkout on `PYTHONPATH`. Merge verified kernel diffs once at `INTEGRATE`.
2. **Standalone GPU Parity & Micro-Bench First — Full-Model Build Once**:
   Validate standalone operator numerical parity (`<= 1e-5` vs reference/SIMT)
   and run standalone micro-benchmark geometry sweeps (`tile / warps / maxnreg`,
   zero spills) in seconds *before* building a full-model executable artifact.
   Build the full-model executable **once** for the winning configuration.
3. **Reuse `rdata`, Integrity, and Triton Cubin Caches**: Do not pass
   `--no-rdata-cache` unless debugging weight-packing layout itself. Reuse the
   job's `FLAGMEGA_OPT_RDATA_CACHE_DIR` default or a shared `--rdata-cache-dir`,
   reuse `--checkpoint-integrity-report`, and pre-seed
   `$FLAGMEGA_JOB_DIR/triton-cache` (e.g. via `cp -al`) from a shared warmed
   cubin seed cache so unmodified background programs do not cold-compile.
4. **Scoped Small-Loop Testing & Conditional Heavy Profiling**: Run targeted
   unit tests (`< 5s`) during iteration. Run the full non-GPU CPU `pytest` suite
   once on the final `INTEGRATE` diff, and only if it changes `src/flagmega/`.
   Jobs limited to `examples/` and intermediate `KERNEL_LOOPS` attempts use
   targeted tests. Do not re-measure baseline E2E inside `KERNEL_LOOPS`. Run
   heavy `ncu --set full` only when a kernel misses its target and needs
   hardware stall counters to guide the next attempt; keep `report.md` concise
   (`<= 100` lines of key tables and log paths).

## Gates and waivers

`opt gate --stage s0|s1|s2|done` evaluates a stage without changing anything;
`--record` stores the evaluation as a diagnostic. `opt gate --json` lists every
check by id with its detail — typically `profile`, `baseline`, `best`,
`e2e_ratio`, `kernels`, `plan`, `artifact`, `hardware`, `target`. `best`,
`artifact`, `hardware`, and `completion` can never be waived.

A waiver is granted only while the run is blocked, only for the gate of the
paused phase, and only for named checks that are failing *now*:

```sh
flagmega opt block --question "accept the e2e gap?" --option "waive ratio" --option "keep working"
flagmega opt waive --gate s1 --check e2e_ratio --reason "user accepts 93% of SOTA for this card"
flagmega opt unblock --answer "waive ratio"
```

`--check kernels` covers only the kernel ids that were failing when it was
granted; a new failing kernel reopens the gate.

A missing kernel swimlane is not a gate check: it is waived only by the user's
answer at KERNEL_LOOPS, `opt unblock --answer ... --waive-trace K`, which is
scoped to the loop and to the accepted kernels that were missing a trace then.
See [kernel traces](kernel-trace-method.md).

## Stopping and `DONE` closure

`opt finish --reason "<what the user decided>"` stops the run and records
`stop_kind: manual`; a gate verdict is not a reason. The run also stops on the
task's target, three consecutive no-gain loops, or budget.

Before finishing a completed (`s2_done` / `s2_stalled` / `s2_budget`) run in `DONE`:

1. **Profile the final winning artifact** if the closing loop produced a new
   `best` digest (`profile.artifact_sha256 != best.artifact_sha256`): dispatch a
   `--kind command` job running `flagmega opt profile capture --artifact <best>
   --input <input.pt>`, then record it with `flagmega opt profile --file
   <profile.json> --job <job>` so `graph-trace.svg` and `operator-latency.svg`
   describe the final build rather than the previous loop's baseline.
2. **Publish lightweight reviewable artifacts**: run
   `flagmega opt artifact publish` (adding `--subdir <name>` and
   `--stage-checkpoint <stage>=<path.py>` for multi-artifact suites) so
   `DIR/artifacts/` holds up-to-date IR/TIR checkpoints and
   `generated_kernels.py` pinned in `published.json`, with no `.bin` weights,
   `.gitkeep`, or `__pycache__`.
3. **Record the report and clean published figures**: run
   `flagmega opt report --file README.md`, which records the report sha256,
   rebuilds `.local/optimize/figures/`, cleans and re-publishes `DIR/figures/`
   to a single state snapshot, and validates every embedded `figures/*.svg` link.
4. **Verify the `done` gate**: `flagmega opt gate --stage done --json` checks
   `s2_gate`, `final_profile`, `published_artifacts`, and `report` (file hash +
   figure bundle provenance).

## Commands at a glance

```sh
flagmega opt init [--answers @answers.json] [--apply]
flagmega opt brief | status [--json] | check --action <a> --payload <json>
flagmega opt measure --kind baseline|sota_e2e|candidate|sota_per_op|kernel_result ...
flagmega opt start | loop start|advance|attempt|replan|artifact|close
flagmega opt profile capture --artifact <dir> --input <slot0.pt>  # repeat --input once per prepare() slot
flagmega opt profile --file <profile.json> --job <job id>
flagmega opt kernel trace --kernel <id> --artifact <dir> --input <slot0.pt>  # repeat --input once per prepare() slot
flagmega opt kernel record --file <job>/kernel-trace.json --job <job id>
flagmega opt plan --file <plan.json>
flagmega opt gate --stage <s> [--record] | decide | block | unblock | waive
flagmega opt verify-measurement --id <id> --status verified|disputed [--note ...]
flagmega opt dispatch ... | wait [--any] [--timeout s] | devices
flagmega opt job record|finish|cancel ... | figures collect|render|publish | artifact publish | finish | report
```
