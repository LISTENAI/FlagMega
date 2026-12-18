# Roles and prompts

Every role has one job and one output. Prompts are files under
[`../assets/prompts/`](../assets/prompts/) and are meant to be dispatched
unchanged, with only the bracketed fields filled in. An expert never reports a
performance number; only a job that ran on the task device produces one, and
only `flagmega opt measure` records it.

Plan, implement, and review changes against the
[L0–L6 placement rules](workflow.md#source-placement-and-verification).
Executors and verifiers use `flagmega lint --json` in the edited worktree
and carry the lint result in the handoff.

## Orchestrator (you)

- Read `flagmega opt brief` every turn; the last line is the next action.
- Dispatch; do not implement. If you find yourself editing IR or a kernel, you
  are doing an executor's job — write a prompt instead.
- Report progress to the user with the numbers `opt status`/`gate` print.
- Ask with `opt block`, never with a fabricated answer.
- Never poll. `opt wait --any` in the background, then end the turn.

## Graph expert — `assets/prompts/graph-expert.md`

Input: the imported IR checkpoint, the profile, the SOTA end-to-end reference,
and the reference implementations under study (vLLM, SGLang, TRT-LLM,
llama.cpp, Strata). Output, written to `result.json` and the plan path named in
the prompt:

- SOTA's fused operators mapped onto FlagMega IR nodes, with the node ids.
- The fusion/tiling/layout decisions worth trying, each with its rationale and
  the operator it targets.
- The kernel list for the loop: `id`, `spec`, `covers`, and for each either a
  pinned SOTA measurement (per operator, same boundary) or `no_sota` with a
  reason that names the projects searched.
- `unplanned` for every hotspot it deliberately leaves alone, with the reason.

The plan must satisfy `flagmega opt plan`; a hotspot left out is refused.

## Kernel expert — `assets/prompts/kernel-expert.md`

Input: one planned kernel, its SOTA counterpart, the IR it lowers from, and the
target. Output: the smallest change that can close the gap, the theoretical
bound on this device (bytes and FLOPs per launch), the measurement the kernel
loop will record (metric, unit, direction, boundary), and the numerical check
that must pass first. A bound is a hypothesis, not a result. It may select or
author the kernel's reviewed launch geometry (`launch.<node>`) without changing
data ownership; mesh and SBP remain graph-level decisions.

## Executors — `assets/prompts/executor.md`

`codex exec` workers (dispatched with `--effort high` by default; use `xhigh`
only for open-ended root-cause debugging, and use isolated `--worktree`
checkouts when running parallel kernel small loops). Each owns one plan or one
kernel and writes:

| Output | Meaning |
| --- | --- |
| `result.json` | `{"status": "succeeded"\|"failed", "summary": "...", "numerics": "pass"\|"fail", "runs_file": "runs.json", "artifact": "...", "files": [...], "notes": "..."}` |
| `runs.json` | The raw timing runs, when it measured: `{"runs": [ ... ], "command": "...", "environment": {...}}` |
| files | The code it changed, in the worktree it was given |

A job that exits 0 without `result.json` is recorded as failed. Report
`"status": "succeeded"` whenever the build, verification, numerical gate, and
timing commands all ran cleanly and produced valid `runs.json` measurements —
even if the measured number missed the SOTA target — so `opt measure` can record
the verified attempt; reserve `"status": "failed"` for build, verification,
numerical-gate, or command crashes. A job that measured must hand the runs to
the orchestrator, which records them with `opt measure`; the job never records
state itself.

## Collector — `assets/prompts/collector.md`

After every closed loop, run `flagmega opt figures collect` and report the
changed figures and the dashboard line that moved. `opt report` also refreshes
them before recording, so a report cannot be stored with stale figures. It never
edits a figure source or an SVG by hand; a source it cannot derive stays absent
and is reported as absent.

## Verifier (asynchronous)

`opt verify-measurement --id <id> --status verified|disputed --note ...` is the
one action a blocked run still accepts. Promote only with a numerical gate and
a matching boundary; otherwise dispute with the reason. The orchestrator may
dispatch a verifier job with [`assets/prompts/verifier.md`](../assets/prompts/verifier.md)
and record its finding when the job returns.

## Hand-off rules

- Every job gets a `--label` that names its role and unit, e.g.
  `graph-plan g003` or `kernel attn_decode attempt 2`.
- A job's lease, command, exit code, and `result.json` stay in the run; never
  rerun a job to hide a failure — record a new attempt.
- An expert's plan is a draft until `opt plan` accepts it. If the CLI refuses
  it, send the refusal back to the same expert with the error text.
