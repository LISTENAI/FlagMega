# Numerical Contracts, Lint Gates & Agent Query

**Outcome and time.** In 12 minutes you will be able to distinguish numerical, structural,
and performance evidence and route an agent to the source and checks for a proposed change.

**Prerequisites.** Read the [numerical contracts guide](../concepts/numerical-contracts.md)
and [artifact review](04-abi-artifacts-and-runtime.md). For `opt gate`, use the work
directory of an existing [optimization run](../agents/skill.md).

```mermaid
flowchart LR
  I["Import profile"] --> IR["IR rounding and quantization choices"]
  IR --> M["Versioned materialization"]
  IR --> L["Lowering and buffer plan"]
  M --> A["Verified artifact"]
  L --> A
  A --> N["Numerical comparison against fixed reference"]
  N --> B["Matched baseline and candidate timing"]
  G["Source and generalization checks"] --> O["Optimization gate"]
  A --> O
  B --> O
```

Each input to the optimization gate answers a different review question. Use the
[benchmarking guide](../guides/benchmarking.md) to fix the reference, workload, hardware,
and timing boundary before collecting runs.

## Owns and non-goals

| Contract or tool | Owns | Does not own |
| --- | --- | --- |
| Import profile | Source-runtime behavior, profile revision, and observable numerical choices recorded in IR | Bitwise identity across every backend and relaxed rewrite |
| `MaterializationContract/v2` | Versioned storage representation and numerical preparation of readonly values | Inference-time sampling choices |
| `flagmega lint` | Architecture, taxonomy, static checks, and coding style | Model-level numerical acceptance |
| `flagmega opt gate` | Required verified evidence and recorded decisions for an optimization run | Replacing evidence with a measured-looking summary |
| `flagmega query` | Read-only source and registry lookup with paths and line numbers | Executing a pass, applying a selection, or certifying correctness |

## Key trade-offs and invariants

### Keep numerics visible at the boundary

Import profiles name their reference behavior. The default `nncase` profile and the
revision-qualified vLLM profiles carry their rounding conventions in module metadata.
Keep the profile fixed across comparisons. A conversion can move into a fused emitter
while the observable rounding point remains explicit in IR. A relaxed transform that
drops a rounding point requires acceptance evidence for the actual workload.

The `flagmega.materialization-contract/v2` schema pins the writer version, byte order,
dtypes, and numerical versions for operators used to prepare constants. This ties reusable
packed data to the semantics that created it. Review format and layout changes against the
recorded contract before reusing any previously materialized data.

### Use the evidence at the boundary it measures

| Evidence | What to review |
| --- | --- |
| Numerical acceptance | Reference checkpoint and profile, metric and threshold, finite outputs, and required token or state comparisons |
| Artifact integrity | The verified artifact digest matches the one measured |
| Matched runs | Hardware, software revisions, checkpoint, prompt, sampling, clocks, context, and timing window match the baseline |
| Optimization gate | Architecture, generalization, artifact integrity, and the other unwaivable checks have evidence recorded in the run |

The architecture and generalization checks are unwaivable. The artifact admission step
checks source hygiene and compiles synthetic projection shapes on CPU for SM90 and SM120.
A passing source gate supports a structural claim. A performance claim comes from the
actual hardware and stated workload, including repeated runs and results inside the noise band.

## Code-enforced guardrails

```sh
flagmega lint --json
flagmega lint --pack arch --pack taxonomy --pack static --pack style --json
flagmega opt gate --work-dir "$RUN" --stage done --json
```

The full lint command runs 16 rules in four packs. `arch` checks layers and isolation
(5 rules), `taxonomy` checks placement and names (7), `static` checks templates, stubs,
and safety (3), and `style` runs the repository's Ruff gate (1). The optimization gate
evaluates recorded evidence for the existing run at `RUN`.

### Progressive disclosure for agents

Start with the domain question. Query dependencies and symbols after the first response
has narrowed the relevant module. Use the JSON envelope to retain exact source references.

```sh
flagmega query op nn.rms_norm --json
flagmega query recipe add-op --json
flagmega query deps ir.ops.nn --json
flagmega query symbols ir.ops.nn --json
flagmega query radar --top 15 --json
```

The radar uses Ruff C901 complexity. Each nested function adds one point to the
enclosing score, which also counts branches in nested function and class bodies. Directory rankings count
direct `.py` files excluding `__init__.py` and identify where the taxonomy cap applies.

## Drill down

- [Hosts and tooling](../atlas/subsystems/tooling.md#module-inventory) for lint, optimization, and query implementation.
- [ABI](../atlas/subsystems/abi.md#module-inventory) for materialization and execution contracts.
- [Review Radar](../atlas/radar.md) for import coupling, branch counts, and package width.

## Next

Use the [query reference](../reference/cli.md#query) to build a source lookup for your change
or the [design hub](index.md#published-benchmark-gallery) to inspect published evidence.
