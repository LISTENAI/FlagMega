# Staged Pipeline, Rewrites & Selection

**Outcome and time.** In 14 minutes you will be able to locate a stage contract, distinguish
rewriting from committing a selection, and review an edited checkpoint before resuming.

**Prerequisites.** Read [Core IR and dialects](01-ir-and-dialects.md). For the hands-on
commands, use the [edit and resume guide](../guides/edit-and-resume.md) to set up a trusted
checkpoint and work directory.

```mermaid
flowchart LR
  I["Imported typed SSA"] --> R["Decompose, rewrite, pack"]
  R --> P["Propose compatible candidates"]
  P --> C["Candidate checkpoint"]
  C -->|"choose and record rationale"| S["Commit selection"]
  C -->|"edit Python, verify boundary"| C
  S --> T["Lower to TIR"]
  T --> B["Plan buffers and verify final IR"]
  B --> A["Emit executable package"]
```

The registry contains 46 shared named stages and nine target-extension stages at this
revision. A target resolves the path applicable to its compile. Consult the
[stage reference](../reference/stages.md) or `flagmega query stage` for the current order,
states, and dialects.

## Owns and non-goals

| Owner | Owns | Does not own |
| --- | --- | --- |
| Stage registry | Named input and output states, compatible inputs, and pass entry points | Backend launch implementation |
| Rewrite engines | Pattern legality, equivalence classes, extraction, and diagnostics | Reviewer approval or benchmark evidence |
| Target extensions | Hardware-specific transformations at declared insertion points | The generic pipeline's core import direction |
| Selection | Candidate identity, default or explicit decision, and rationale | Rewriting checkpoint source on the user's behalf |

## Key trade-offs and invariants

### Equivalence and extraction

Typed rewrite rules can add equivalent forms to an e-graph. Saturation explores those
forms and CP-SAT extraction can choose an acyclic graph according to the declared cost
model. This is one tool within the pipeline. Ordered dataflow rewrites also apply where
edits must preserve region effects or act on multiple outputs together.

When reviewing a rule, check equivalence under the active numerical contract before
checking the cost model. For extraction, the selected graph must remain well typed and
acyclic even if several equivalent choices share a subexpression.

### Propose, review, commit

Vectorization, packing, distribution, TIR variants, and microkernels have named proposal
points. Proposals carry candidate data and identifiers. A consuming stage commits
compatible choices to a new checkpoint. Review an override against the original point,
its compatibility, and the evidence recorded in the selection plan.

`--require-review` stops at a selection point with exit code 30. Hand off the candidate
checkpoint for a decision before running the consuming stage. With a preselected boundary
in hand, the compatible stage state is what makes a later resume possible.

### Stop, edit, and resume

Given a trusted model path in `CHECKPOINT` and a writable `WORK_DIR`, stop at distribution
proposal and inspect the resulting boundary.

```sh
flagmega compile --model "$CHECKPOINT" --full-model --mode decode-1 \
  --target nvidia-sm120 --stop-after propose-distribution --output "$WORK_DIR/candidates"
flagmega candidates "$WORK_DIR/candidates/ir/final.py" --json
```

To record a decision, use `flagmega select` with the point and candidate IDs shown by
`candidates`, then pass the resulting plan to `flagmega stage auto-distributed --decisions`.
For a structural change, copy and edit the emitted Python checkpoint. Verify the edited
state and dialect before handing it back to the compiler.

```sh
flagmega verify "$WORK_DIR/edited.py" \
  --expect-stage distribution_candidates --expect-dialect high_level
flagmega diff "$WORK_DIR/candidates/ir/final.py" "$WORK_DIR/edited.py"
flagmega resume --input "$WORK_DIR/edited.py" --checkpoint "$CHECKPOINT" \
  --target nvidia-sm120 --emit-executable --output "$WORK_DIR/artifact"
flagmega artifact verify "$WORK_DIR/artifact"
```

Review the semantic diff before accepting the new artifact. Keep any changes to the graph
in Python IR, where the compiler can validate them and recompute dependent decisions.

## Code-enforced guardrails

```sh
flagmega lint --rule arch/layer-dag --rule taxonomy/transform-verb-prefix --json
flagmega query stage --json
flagmega query stage propose-distribution --json
flagmega query deps passes --json
```

The stage query reports input and output states, dialects, target extensions, and source
locations. Use those fields to test the boundary where the change takes effect.

## Drill down

- [Passes and stages](../atlas/subsystems/passes.md#module-inventory) for the stage and pass definitions.
- [Rewrite engines](../atlas/subsystems/engines.md#subpackage-dependencies) for rule and extractor dependencies.
- [Review Radar](../atlas/radar.md#highest-complexity-functions) to locate dense pass logic for review.

## Next

Read [Targets and codegen](03-targets-and-codegen.md) to see where the candidates come from
and how a selected implementation becomes source.
