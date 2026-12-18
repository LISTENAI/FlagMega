# Core IR, Fusion & Dialects

**Outcome and time.** In 12 minutes you will be able to follow an operator declaration
into a typed checkpoint and review a fusion or dialect change at its ownership boundary.

**Prerequisites.** Read [System layering](00-architecture.md) and the
[IR concept guide](../concepts/ir.md). Use the [quickstart](../start/quickstart.md) to obtain
a small trusted checkpoint for the verification command below.

```mermaid
flowchart LR
  Core["L1 · Neutral operator declarations"]
  Dialect["L4 · Dialect operator declarations"]
  Registry["Typed operator registry"]
  Stub["Generated constructor and matcher stubs"]
  Build["IRBuilder and typed SSA"]
  Fusion["Closed typed Fusion bodies"]
  Check["Verified Python checkpoint"]
  Eval["L2 · Reference evaluator providers"]

  Core --> Registry
  Dialect --> Registry
  Registry --> Stub & Build
  Fusion --> Build
  Build --> Check
  Eval -->|"implements reference behavior"| Registry
```

Operators describe typed semantics. A verifier can inspect an imported graph before the
compiler selects a target, and a backend can consume a later checkpoint with explicit
placement and launch decisions.

## Owns and non-goals

| Owner | Owns | Does not own |
| --- | --- | --- |
| L1 `ir/` | Typed SSA, builders, verification, neutral ops, and checkpoint source | Chip backends, kernel scheduling policy, and reference evaluator dispatch implementations |
| `pattern_match/` | Typed matching against the operator vocabulary | Selection cost and rewrite scheduling |
| L4 `dialects/` | FTT, hardware, and quantized operator extensions using the shared schema | Edges from L1 into plugin packages |
| L2 evaluator providers | Reference behavior for registered operations | Which hardware candidate will implement a call |

## Key trade-offs and invariants

### One operator declaration

`@op_definition` ties the typed operator to its registry name and arguments. The stubs
generated from those definitions expose constructors and patterns to editors and type
tools. Review an operator change against the declaration, its reference behavior, and its
call sites. The stub check catches a declaration whose generated surface was left behind.

A dialect can add a typed extension when the operation represents semantics specific to
its vector or hardware vocabulary. Dialect operator modules can use the neutral IR and
compose operators within their own dialect. L1 stays independent of the extension by
exposing registration contracts. Concrete dialect installation happens at composition.

Partitioning the vocabulary this way makes a neutral operator reusable across importers,
evaluator paths, and backends. A dialect operator still has a precise type and verifier
contract, so a downstream consumer can reject a form it cannot implement.

### Fusion is a typed value

A `Fusion` is a closed unary SSA body. PreOps attach to a specific input and PostOps to a
specific result field. That binding carries the placement of casts or activations through
the checkpoint, so a reviewer can follow an observable rounding boundary to the producer
or consumer that implements it.

```mermaid
flowchart LR
  X["Typed input"] --> Pre["PreOp · typed conversion"]
  Pre --> Op["Registered operator"]
  Op --> Post["PostOp · typed activation"]
  Post --> Y["Typed result"]
```

| Review focus | Invariant |
| --- | --- |
| Region scope | Every value used by a fusion body resolves inside that body's closed scope. |
| Rewrite eligibility | Rules that operate across fusion boundaries declare `supports_fusion=True`. |
| Identity | The body participates in inference caching, e-graph identity, and cost accounting. |
| Serialization | `@fm.fusion` definitions and `F.with_ops` calls preserve the body in Python checkpoints. |

If an op gains a new fusion, review both the semantic behavior and the supported lowering
path. A type-correct body can still require explicit support from the boundary emitter.

## Code-enforced guardrails

```sh
flagmega lint --rule arch/core-purity --rule arch/plugin-isolation --json
flagmega lint --rule static/stubs-and-types --json
python scripts/generate_op_stubs.py --check
flagmega query op nn.rms_norm --json
flagmega query recipe add-op --json
```

`query op` starts with the declaration and related source. Follow the evaluator or rewrite
entries to review behavior and the Atlas dependencies to check package ownership.

Verify a trusted quickstart checkpoint with both its stage and dialect.

```sh
flagmega verify silu.py --expect-stage imported --expect-dialect high_level
```

## Drill down

- [Core IR](../atlas/subsystems/ir.md#core-types) for types and registry definitions.
- [Dialects](../atlas/subsystems/dialects.md#file-placement) for extension placement.
- [Review Radar](../atlas/radar.md#cross-subdomain-dependency-hotspots) for cross-package dependencies.

## Next

Read [Staged pipeline, rewrites, and selection](02-pipeline-and-selection.md) to follow an
operator through rewrite, selection, and lowering.
