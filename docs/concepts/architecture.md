# Architecture and design philosophy

> For a visual review with source drill-downs, start at the
> [Design Review Hub](../design/index.md) and the live [Code Atlas](../atlas/index.md).

> **Outcome:** You will understand FlagMega's L0–L6 layered architecture, strong-contract
> boundary rules, 5-axis directory and filename taxonomy, and the code-enforced lint and
> verification gates that keep the codebase coherent.
> **Time:** ~12 minutes.
> **Prerequisites:** Read [Pipeline](pipeline.md) and [IR](ir.md) first if you want the
> compilation workflow before the package architecture.

FlagMega is organized around four architectural principles adapted from `nncase`:

1. **Strict layering.** Dependencies form a single unidirectional acyclic DAG from L0
   storage primitives up to L6 application hosts. Lower layers never import higher layers,
   and the runtime never imports the compiler.
2. **Clear responsibility.** Every layer, package, and module owns one job. Execution ABI
   schemas live apart from codegen templates; target policies live apart from generic passes;
   device HALs live apart from runtime call-graph orchestration.
3. **Core stability.** The typed IR (`ir/`), extension contracts (`contracts/`), execution
   ABI (`abi/`), and generic pass infrastructure (`passes/`) stay hardware-agnostic and
   backend-agnostic. Adding a new chip, model family, or kernel variant does not edit core
   dispatch tables.
4. **Peripheral extensibility.** Hardware dialects, model importers, target policies,
   codegen backends, runtime adapters, and device HALs register through typed hosts
   (`CompilerHost` and `RuntimeHost`) instead of mutating shared globals.

## Layer DAG (L0–L6)

```mermaid
flowchart TD
  L6["L6 · Application & Hosting<br/>hosting/ · compiler.py · cli.py · lint/ · optimize/ · analyze/ · serving/"]
  L5["L5 · Runtime<br/>runtime/ (BaseCallGraphRuntime · backends/ · hal/ · artifacts reader)"]
  L4["L4 · Plugins & Backends<br/>dialects/ · importer/ · targets/ · codegen/ · artifacts/"]
  L3["L3 · Common Pipeline<br/>passes/ · stages.py · selection/"]
  L2["L2 · ABI, Eval & Rewrite Engines<br/>abi/ · evaluator/ · rules/ · egraph/ · diagnostics/"]
  L1["L1 · Core IR & Contracts<br/>ir/ · pattern_match/ · contracts/"]
  L0["L0 · Foundation<br/>io/"]

  L6 --> L5
  L6 --> L4
  L5 --> L2
  L5 --> L0
  L4 --> L3
  L4 --> L2
  L3 --> L2
  L2 --> L1
  L1 --> L0
```

| Layer | Packages | Responsibility |
| --- | --- | --- |
| **L0** | `io/` | Checkpoint storage, byte ranges, hashing, and atomic writes. |
| **L1** | `ir/`, `pattern_match/`, `contracts/` | Typed SSA IR, `@op_definition` registry, pattern matchers, and extension protocols. |
| **L2** | `abi/`, `evaluator/`, `rules/`, `egraph/`, `diagnostics/` | Execution package ABI (`abi.package/v1`, `abi.programs/v1`), `MaterializationContract/v2`, reference evaluation providers, rewrite engines, and diagnostics. |
| **L3** | `passes/`, `stages.py`, `selection/` | Target-independent pass groups, named stage boundaries, and selection mechanics. |
| **L4** | `dialects/`, `importer/`, `targets/`, `codegen/`, `artifacts/` | Concrete dialects, model importers, target machine/policy plugins, Triton/C++ backends, and artifact codecs. |
| **L5** | `runtime/` | Standalone artifact loading, `BaseCallGraphRuntime`, peer `TritonCallGraphRuntime` and `CppCallGraphRuntime`, and `DeviceHal` plugins. |
| **L6** | `hosting/`, `compiler.py`, `cli.py`, `lint/`, `optimize/`, `analyze/`, `serving/` | `CompilerHost`, frozen `CompileSession`, `RuntimeHost`, CLI commands, lint checks, optimization state machine, and serving. |

Key isolation invariants:

- **Host composition over globals.** `CompilerHost` assembles dialects, importers, targets,
  and `CodegenBackendRegistry` into a frozen `CompileSession` per compilation. `RuntimeHost`
  independently assembles package adapters and `DeviceHal` implementations.
- **Compiler-free runtime.** Loading and executing an artifact through `runtime/` requires
  zero imports from `compiler`, `targets`, `passes`, `codegen`, or `importer`. Architecture
  tests verify artifact loading with compiler modules blocked from `sys.modules`.
- **Peer runtime backends.** `BaseCallGraphRuntime` owns call-graph allocation, ABI
  validation, and lifecycle. `TritonCallGraphRuntime` and `CppCallGraphRuntime` sit as
  sibling backend adapters under `runtime/backends/` and consume the same verified ABI.

## Strong contracts and zero legacy

FlagMega enforces explicit, versioned contracts at every boundary rather than keeping
compatibility fallbacks or silent migration layers:

- **Self-verifying v2 artifacts.** Every executable artifact declares its explicit
  `codegen_backend`, `abi.package/v1`, `abi.programs/v1`, `launch_contract_sha256`, and
  per-program source layout (`flagmega.triton-program-sources/v2` for Triton or a hashed
  shared library with immutable program table for C++). Verification anchors the runtime ABI
  back to bufferized TIR. See [Artifact format](../reference/artifact-format.md).
- **Versioned materialization.** `flagmega.materialization-contract/v2` pins byte order,
  writer version, dtypes, and per-operator numerical versions for readonly weight packing.
  Mismatched contracts fail loudly instead of silently reusing stale buffers.
- **No import-hook shims.** There is no `sys.meta_path` relocation layer or module aliasing
  shim. Imports always use canonical package paths.
- **Zero style grandfathering.** Ruff checks the entire `src/flagmega/` tree directly
  (`C901 <= 18`, `E501 <= 120`) with no legacy baseline file and no `# noqa: C901` or
  `# noqa: E501` escapes.
- **Generated operator stubs.** `@op_definition` declarations are the single source of truth
  for constructors and matchers; `python scripts/generate_op_stubs.py --check` rejects drift.

## 5-axis orthogonal taxonomy

Files and directories under `src/flagmega/` are organized along five orthogonal axes so
any module has one unambiguous home:

```text
Layer × Role × Platform (<vendor>/<arch>) × OpCategory × DataType/Format
```

### Canonical platform vocabulary

Hardware-specific code lives under `<vendor>/<arch>/` inside platform containers
(`targets/`, `runtime/hal/`, `runtime/backends/triton/kernels/`, `dialects/hardware/`,
`codegen/cpp/ftt/include/ftt/arch/`, and `platforms/` under kernel families).

| Vendor directory | Allowed arch / shared directories | CLI `--target` names |
| --- | --- | --- |
| `nvidia` | `sm89`, `sm90`, `sm120`, `common` | `nvidia-sm89`, `nvidia-sm90`, `nvidia-sm120` |
| `amd` | `gfx1100`, `gfx1201`, `common` | `amd-gfx1100`, `amd-gfx1201` |
| `ascend` | `c220`, `common` | `ascend-910` |
| `iluvatar` | `bi_v150`, `common` | `iluvatar-bi-v150` |
| `riscv64` | `rvv` | *(FTT native arch headers)* |

Internal source paths never use deprecated aliases such as `corex` or `ascend_910`.
Cross-platform Triton runtime helpers live under `runtime/backends/triton/kernels/portable/`.

### Canonical operator categories and quantization formats

Codegen modules share the 12 canonical operator categories declared in
`flagmega.codegen.categories`: `attention`, `recurrent`, `matmul`, `quantized`, `moe`,
`norm`, `residual`, `elementwise`, `tensor`, `embedding`, `sampling`, and `distributed`.
See [Kernel families](../internals/kernels.md) for the exact cross-category import order.

Quantization code is grouped by canonical format name (`iq4_xs_q8_1`, `block_fp8`, `nvfp4`,
`q4_0`, `q5_k`, `q6_k`, `q8_0`, `q8_1`) under `codegen/triton/renderers/quantized/<format>/`
and `codegen/triton/kernels/quantized/`.

### Naming and structural hygiene

- **No redundant affixes.** Directories already express role and platform: files inside
  `renderers/` omit `_renderer`/`_renderers`/`_implementations`; files inside `providers/`
  omit `_provider`/`_providers`; files inside `catalogs/` omit `_implementations`/`_model`;
  files inside `<vendor>/<arch>/` omit redundant vendor/arch prefixes.
- **Verb-first transforms.** Pass and rewrite rule modules start with a canonical action
  verb (`absorb`, `bind`, `canonicalize`, `combine`, `commute`, `decompose`, `eliminate`,
  `fold`, `form`, `fuse`, `hoist`, `insert`, `lift`, `lower`, `materialize`, `outline`,
  `pack`, `plan`, `prepare`, `promote`, `propagate`, `rewrite`, `route`, `sink`,
  `specialize`, `split`, `thread`).
- **Bounded directory width.** Non-op-enum packages stay at most 20 direct `.py` modules
  (`taxonomy/max-flat-files`), split by role rather than accumulating flat grab-bags.
- **Native assets and partials.** Native C++/CUDA source files (`.cu`, `.cuh`, `.cpp`, `.h`,
  `.hpp`) live under `codegen/triton/assets/`, `codegen/cpp/ftt/`, or `optimize/assets/`,
  never mixed into Python packages. Leading underscores are reserved for Jinja
  `include`/`import` partials (such as `kernels/_shared/`) plus `__init__.py`,
  `__main__.py`, and `_version.py`.

## Code-enforced guardrails

Every architectural rule above is checked automatically by `flagmega lint`:

```sh
# Full 16-rule architecture, taxonomy, static, and style check
flagmega lint --json

# Check a single pack while iterating
flagmega lint --pack arch --json
flagmega lint --pack taxonomy --json

# Operator stubs and documentation link integrity
python scripts/generate_op_stubs.py --check
python scripts/check_docs_links.py
```

| Pack | Rules | What it enforces |
| --- | --- | --- |
| `arch` (5) | `arch/layer-dag`, `arch/core-purity`, `arch/plugin-isolation`, `arch/runtime-isolation`, `arch/module-hygiene` | Unidirectional L0–L6 imports, hardware/backend-free core, plugin and runtime isolation, module size and cleanliness. |
| `taxonomy` (7) | `taxonomy/platform-vocab`, `taxonomy/platform-placement`, `taxonomy/no-redundant-affix`, `taxonomy/dtype-vocab`, `taxonomy/max-flat-files`, `taxonomy/file-extension-and-partials`, `taxonomy/transform-verb-prefix` | 5-axis directory placement, canonical vendor/arch and dtype names, affix/verb naming, flat-file cap (`<= 20`), native assets, and Jinja partials. |
| `static` (3) | `static/jinja-ast`, `static/stubs-and-types`, `static/safety` | Valid Jinja template ASTs, up-to-date op stubs and type contracts, and static safety invariants. |
| `style` (1) | `style/ruff` | Zero-baseline Ruff checks (`C901 <= 18`, `E501 <= 120`) across all of `src/flagmega/`. |

During optimization runs, `flagmega opt loop artifact` and `flagmega opt gate` execute
`flagmega lint` as the unwaivable `architecture` gate alongside the `generalization` gate,
preventing model- or device-specific hacks from leaking into core compiler layers. See
[CLI reference: lint](../reference/cli.md#lint) for flags and exit codes.

## Next

- [Compiler contracts](../internals/compiler-contracts.md) — detailed IR, packing,
  distribution, and runtime ABI contracts.
- [Kernel families](../internals/kernels.md) — codegen categories, optional variants, and
  template/runtime-kernel placement.
- [CLI reference](../reference/cli.md#lint) — `flagmega lint` options and JSON output schema.
- [`CONTRIBUTING.md`](https://github.com/flagos-ai/FlagMega/blob/main/CONTRIBUTING.md) —
  development setup, test markers, and PR review checklist.
