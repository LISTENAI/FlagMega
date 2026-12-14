# Environment

Only the variables below are user-facing. Everything else under `FLAGMEGA_*` is an internal
development or tuning knob; it is not a compatibility surface, and a specific name may change
without a deprecation.

## Install and backend

| Variable | Values | Effect |
| --- | --- | --- |
| `FLAGTREE_BACKEND` | `nvidia` (default), `amd` | Selects the FlagTree backend at build/install time. |
| `FLAGTREE_TLE` | `1` | Builds FlagTree with Triton Language Extensions, which FlagMega's generated kernels use. |
| `FLAGTREE_FLAGMEGA` | `0` | Disables FlagTree's `flagmega` console entry point and its extra installation dependencies. |
| `PYTHONPATH` | `src` | Development only: run from the checkout without installing. Do not use in CI or reports. |

Example NVIDIA build (the `env -u` keeps a leftover AMD setting out of the build):

```sh
env -u FLAGTREE_BACKEND FLAGTREE_TLE=1 python -m pip install ./FlagTree
```

Example AMD build:

```sh
FLAGTREE_BACKEND=amd FLAGTREE_TLE=1 python -m pip install ./FlagTree
```

## Device visibility

| Variable | Platform | Effect |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | NVIDIA | Restricts visible CUDA devices. `0` means the first visible GPU. |
| `HIP_VISIBLE_DEVICES` | AMD | Restricts visible ROCm devices. |

Set these explicitly in scripts. A test or benchmark that runs on "whatever GPU is free" is
not reproducible.

## CUDA Graph replay

| Variable | Value | Effect |
| --- | --- | --- |
| `FLAGMEGA_DISABLE_CUDA_GRAPH` | `1` | Uses direct kernel submission for eligible NVIDIA Triton decode artifacts. |

Otherwise the runtime can capture a whole decode step when the prepared launches use
ordinary single-device execution and eligible scratch storage. The first `run_into()`
with a buffer binding submits kernels directly. Reusing that binding allows CUDA Graph
capture and replay. `run()` submits kernels directly with freshly allocated outputs.

## CPU test reproducibility

The CPU suite is run with GPUs hidden and single-threaded math libraries:

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -n 32 --dist worksteal -m 'not gpu and not multi_gpu'
```

| Variable | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=` (empty) | Hides GPUs so CPU tests cannot accidentally use one. |
| `OMP_NUM_THREADS=1` | Avoids oversubscription with `-n 32`. |
| `MKL_NUM_THREADS=1` | Same, for MKL-backed NumPy. |
| `OPENBLAS_NUM_THREADS=1` | Same, for OpenBLAS-backed NumPy. |

## Agent skill

| Variable | Default | Effect |
| --- | --- | --- |
| `CODEX_HOME` | `~/.codex` | Where Codex looks for skills; the developer skill goes under `$CODEX_HOME/skills`. |
| `FLAGMEGA_CODEX_SANDBOX` | `danger-full-access` | Sandbox mode passed to `codex exec -s` for `flagmega opt dispatch --kind codex`. An empty value uses the default. |

## Internal knobs

`FLAGMEGA_*` variables fall into a few groups:

- solver controls (`FLAGMEGA_LAYOUT_SOLVE_*`, `FLAGMEGA_AD_SOLVE_*`) for allocation and
  distribution search;
- codegen/ABI controls (`FLAGMEGA_CPP_*`, `FLAGMEGA_IR_VERSION`, `FLAGMEGA_CPP_ABI_VERSION`);
- program and grid controls (`FLAGMEGA_KERNEL_PROGRAMS`, `FLAGMEGA_GRID_MESH`,
  `FLAGMEGA_PROGRAM_EXECUTION`);
- target-specific tuning (`FLAGMEGA_QKV_*`, `FLAGMEGA_FUNCTION_OFFSET_TABLES`).

The C++ renderer reads its `FLAGMEGA_CPP_*` tuning knobs through `CppCodegenConfig` at
render time. The package records that configuration in `codegen.cpp_codegen_config`,
which the runtime uses to verify serial programs. The BI-V150 target reads
`FLAGMEGA_QKV_*` through `IluvatarTargetConfig` for each compile or stage invocation.
An explicitly supplied config takes precedence over the environment.

Other knobs are read where the associated feature is implemented. Do not set one because a search
result suggested it; use the documented CLI option when one exists. If a knob is needed to
reproduce a published result, the page that publishes the result names it.

## Next

- [Installation](../start/installation.md) — the full install matrix.
- [Troubleshooting](../troubleshooting.md) — when an environment variable is not the problem.
- [CLI reference](cli.md) — the supported way to change behavior.
