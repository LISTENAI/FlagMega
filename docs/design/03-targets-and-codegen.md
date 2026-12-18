# Targets, Codegen Backends & Microkernels

**Outcome and time.** In 12 minutes you will be able to trace a kernel choice from target
capabilities through a catalog and renderer to the execution package.

**Prerequisites.** Read [Pipeline and selection](02-pipeline-and-selection.md) and
[Targets](../concepts/targets.md). Use a source checkout for the `flagmega query` commands.

```mermaid
flowchart LR
  H["CompilerHost"] --> T["Target · compile policy"]
  M["TargetMachine · capabilities and topology"] --> T
  T --> C["Backend implementation catalog"]
  C --> P["Propose and select implementation"]
  P --> ABI["Bufferized TIR and execution package"]
  ABI --> TR["Triton · TLE kernels"]
  ABI --> CPP["C++ · FTT source and library"]
  TR --> A["Verified artifact"]
  CPP --> A
```

The target name and codegen backend describe different choices. A target can place and
prepare an operation for a device. A backend can emit it when its catalog and lowering
support the selected implementation.

## Owns and non-goals

| Owner | Owns | Does not own |
| --- | --- | --- |
| `TargetMachine` | Capability facts, topology, architecture, and hardware-derived planning constraints | The suite of policies for a particular workload |
| `Target` | Placement, eligible programs, policy hooks, and target extension passes | Template source and runtime admission |
| Implementation catalog | Backend-specific implementation IDs, families, and lookup filters | Graph rewrite ordering |
| Renderer and template | Concrete emission from selected bindings and launch facts | Implicit candidate selection or numerical policy changes |
| Runtime kernel | Device work owned by the runtime adapter, such as a runtime data movement helper | Compiler template expansion |

## Key trade-offs and invariants

### Backend choice through a shared package

Triton emits Python kernels using Triton Language Extensions (TLE). The C++ backend emits
source using FTT and builds a native library. Both consume the same buffer-plan and call
ABI vocabulary, with backend-specific bindings, launch facts, and source sections. Review
a backend change against the execution package that supplies its buffers and schedule.

Hardware capability is a condition for a candidate, and the catalog must also supply an
implementation for the selected backend. An optional variant enters compilation through
the normal proposal and selection path. Declared workspace and synchronization
requirements must reach bufferization before a renderer consumes them.

### A 12-category import hierarchy

Read the levels from shared helpers upward. Cross-category renderer imports point down
the levels, and imports within a category must remain acyclic.

```mermaid
flowchart TD
  H["matmul · attention · recurrent · moe · residual · embedding · sampling"]
  Q["quantized · norm"]
  E["tensor · elementwise"]
  D["distributed"]
  C["common helpers"]
  H --> Q --> E --> D --> C
```

The canonical list and concrete template locations are in
[Kernel families](../internals/kernels.md#shared-rules).

### Three kinds of device code

| Kind | Placement | Reviewer checks |
| --- | --- | --- |
| Microkernel | `codegen/triton/microkernels/<category>/`, with platform variants | Selected family, admissible shapes and formats, and declared resources |
| Template | `codegen/triton/kernels/` or `codegen/cpp/templates/kernels/` | Explicit binding parameters and launch assumptions, canonical family, and valid Jinja AST |
| Runtime kernel | Backend runtime kernel package under `runtime/backends/` | The runtime owns the operation and can execute it with compiler imports blocked |

When reviewing a quantized variant, follow the data type from the IR declaration and
catalog conditions into the template. A change to scale rounding belongs in the explicit
numerical contract. The template implements that contract using the available device
instructions.

## Code-enforced guardrails

```sh
flagmega lint --rule arch/plugin-isolation --rule arch/layer-dag --json
flagmega lint --rule taxonomy/platform-placement --rule static/jinja-ast --json
flagmega query target nvidia-sm120 --json
flagmega query where --role microkernel --platform nvidia/sm120 --category quantized --json
flagmega query ext CodegenBackend --json
```

Start at the target query to see the machine, policies, catalogs, and HAL in one place.
Review the implementation under the backend that actually emits it.

## Drill down

- [Targets](../atlas/subsystems/targets.md#core-types) for machine and policy declarations.
- [Triton codegen](../atlas/subsystems/codegen-triton.md#file-placement) for renderers, candidates, and templates.
- [C++ codegen](../atlas/subsystems/codegen-cpp.md#module-inventory) for FTT emission and native entries.
- [Review Radar](../atlas/radar.md#highest-fan-out) for dependency-heavy modules worth inspecting.

## Next

Read [ABI, artifacts, and runtime](04-abi-artifacts-and-runtime.md) to review what the
emitter must hand to the standalone runtime.
