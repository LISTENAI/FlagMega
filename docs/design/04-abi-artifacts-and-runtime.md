# ABI, Self-Verifying v2 Artifacts & Runtime Isolation

**Outcome and time.** In 13 minutes you will be able to follow the execution ABI from
bufferized TIR through artifact verification to backend selection and device admission.

**Prerequisites.** Read [Targets and codegen](03-targets-and-codegen.md) and the
[artifact guide](../guides/artifacts.md). The verification command assumes you have the path
to a locally built, trusted artifact.

```mermaid
flowchart LR
  IR["Bufferized TIR"] --> P["abi.package/v1 · calls, buffers, schedule"]
  IR --> L["abi.programs/v1 · backend launch facts"]
  L --> D["launch_contract_sha256"]
  P --> V["v2 artifact reader checks sections and typed ABI"]
  D --> V
  V --> R["BaseCallGraphRuntime"]
  R --> T["TritonCallGraphRuntime"]
  R --> C["CppCallGraphRuntime"]
  T --> H["DeviceHal"]
  C --> H
```

The manifest names the backend and runtime-readable sections. The reader verifies their
paths, sizes, and digests and checks the execution contract against the final Python IR.
The [artifact format](../reference/artifact-format.md) lists the sections and schemas.

## Owns and non-goals

| Owner | Owns | Does not own |
| --- | --- | --- |
| L2 package ABI | Call schedule, argument projections, buffers, resources, and the typed model of execution | Triton JIT and native library loading |
| Artifact reader | v2 manifest validation, section integrity, and IR/ABI consistency | Recompilation or candidate repair |
| `BaseCallGraphRuntime` | Call-graph binding, allocation, validation, and lifecycle | Renderer contracts and target heuristics |
| Peer Triton and C++ adapters | Backend-specific launch preparation and invocation | Compiling a missing program from model IR |
| `DeviceHal` | Device and resource admission through the runtime host | Model selection or compiler policy |

## Key trade-offs and invariants

### Bind the schedule to its implementation

| Field or section | Review invariant |
| --- | --- |
| `abi.package/v1` | The persisted package descriptor agrees with the schedule, bindings, and buffers derived from final IR. |
| `abi.programs/v1` | Backend launch facts carry the IR semantic hash and agree with declared program geometry and bindings. |
| `codegen.launch_contract_sha256` | The digest binds canonical launch facts to the final IR semantic hash. |
| Backend source or library | Every runtime-readable payload has a manifest section. Triton checks source declarations, and the C++ adapter checks the native program table before using invocation slots. |
| Read-only data | Packed bytes or source snapshots follow an explicit index and digest scheme. |

The duplication between IR and ABI gives the reader an independent consistency check.
Build the artifact again from verified IR when a binding or schedule changes so the
packaged contract and emitted code are generated together.

### Runtime hosts compose peers

```mermaid
classDiagram
  class BaseCallGraphRuntime
  class TritonCallGraphRuntime
  class CppCallGraphRuntime
  class DeviceHal {
    <<Protocol>>
  }
  BaseCallGraphRuntime <|-- TritonCallGraphRuntime
  BaseCallGraphRuntime <|-- CppCallGraphRuntime
  BaseCallGraphRuntime --> DeviceHal
```

`RuntimeHost` registers adapters and HALs independently of compiler composition. Runtime
loading uses the restricted artifact reader modules, core schemas, and the ABI. The
runtime layer has no dependency on compiler, target, pass, codegen, or importer modules.

This keeps deployment focused on the emitted package and the prerequisites of the selected
adapter and device. Inspect the exact source and library named in the manifest when
reviewing deployment behavior.

## Code-enforced guardrails

```sh
flagmega lint --rule arch/runtime-isolation --rule arch/layer-dag --json
flagmega query deps runtime --json
flagmega query symbols runtime.programs.call_graph_runtime --json
flagmega query ext DeviceHal --json
flagmega artifact verify "$ARTIFACT" --json
```

Set `ARTIFACT` to the local artifact directory before verifying it. The source gate checks
the runtime import surface. The runtime architecture test also exercises verified artifact
loading with compiler imports blocked.

```sh
python -m pytest tests/architecture/test_runtime_compiler_isolation.py -q
```

## Drill down

- [ABI](../atlas/subsystems/abi.md#core-types) for package, program, and resource descriptors.
- [Artifacts](../atlas/subsystems/artifacts.md#module-inventory) for manifest and reader checks.
- [Runtime](../atlas/subsystems/runtime.md#core-types) for base runtime, peers, and HALs.
- [Review Radar](../atlas/radar.md#highest-fan-in) for stability-sensitive shared modules.

## Next

Read [Numerical contracts, lint, and query](05-numerics-and-gates.md) for the checks that
connect structural correctness to numerical and optimization evidence.
