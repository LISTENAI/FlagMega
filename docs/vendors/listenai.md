# ListenAI Nebula

FlagMega's `listenai-nebula` target integrates the ListenAI backend supplied by the FlagTree
Nebula repository. The adapter keeps vendor code in the FlagMega ListenAI directories and
consumes FlagTree's Triton compiler and runtime interfaces.

## Source locations

| Concern | FlagMega path |
| --- | --- |
| Target, capability, and machine policy | `src/flagmega/targets/listenai/nebula/` |
| TIR implementation catalog | `src/flagmega/codegen/triton/catalogs/platforms/listenai/nebula.py` |
| Runtime device contract | `src/flagmega/runtime/hal/listenai/` |
| Typed pool ABI helpers | `src/flagmega/abi/platforms/listenai/typed_pool_views.py` |
| FP32 NormApply and GEMV templates | `src/flagmega/codegen/triton/kernels/{norm/norm_apply,matmul/dense_matmul}/platforms/listenai/nebula/` |
| Target tests | `tests/targets/test_listenai_target.py` |
| Runtime tests | `tests/runtime/test_listenai_hal.py` |

FlagTree sources remain in the FlagTree checkout. The FlagMega target uses the `listenai`
Triton platform and the `listenai-nebula` target identity. The current catalog starts from
FlagMega's portable Triton implementations and removes entries whose declared hardware
requirements are not present in the ListenAI capability profile.

## Revisions and build used for this integration

The FlagMega checkout used for the current artifact is at commit
`84cd47fd16a9b017019a0d3189815001d587c50c`. The FlagTree environment checkout used for the
run is at `4887d791d9ac00176f9b035ae58c713ae9539814`.
Its nested `third_party/flagtree` and `third_party/nebula_llvm` repositories are at
`ff968be2554bd48f6de18011fd4d7fd53b2e0338` and
`4a483f74dbc92d7e1da889935d9779f6dbd5d242` respectively. The staged FlagTree Python package
used for the run was

```text
/workspace/dwwang/workspace/git/iflyos/nebula/flagos_nebula/build/flagtree-listenai-flagmega-476d82dc/staged-python
```

The local environment was prepared with `build/listenai/env.sh`, followed by

```sh
export PYTHONPATH=/workspace/dwwang/workspace/git/github/FlagMega/src:${PYTHONPATH:-}
export LISTENAI_USE_FLIR=0
export LISTENAI_FRONTEND_MODE=dsa
```

The target is intentionally conservative while the backend is being brought up. It models
one core, one owner, warp size one, and a 2 MiB SRAM budget. Tensors are staged through the
CPU runtime path. There is no performance claim for this configuration.

## Runtime boundary

The ListenAI FlagTree driver stages PyTorch tensors through host memory for its simulator.
Use `--device cpu` with `LISTENAI_NPU_RUNTIME_LIBRARY` and `NPU_SIMULATOR` configured. The
runtime contract rejects
CUDA graph capture and cooperative-grid launches. The NPU compiler owns native SRAM planning
and target lowering.

For a local FlagTree checkout, source its ListenAI environment script after building that
checkout's backend and runtime. Confirm that `LISTENAI_RUNTIME_LIBRARY`, the simulator
executable, and the staged FlagTree Python package all come from compatible builds. The
FlagTree development guide documents its `build.sh` and `test.sh` workflows.

## Current validation scope

The current Qwen3-0.6B experiment artifact is
`build/listenai/qwen3-0.6b/artifact-fp32-t1-argmaxscalar`. Its compile and artifact verification
passed for target `listenai-nebula`, stage `bufferized_tir`, with executable status. ListenAI
programs 0 through 16 passed the individual NPU lowering gate. The scalar argmax program 16
generated 774 assembly lines in 3.24 seconds with a measured peak RSS of 306,192 KB. This is
kernel lowering evidence and does not establish full-model execution.

The full artifact run did not reach simulator execution. It returned
`[Errno 12] lsrt_malloc: Cannot allocate memory` after 285.24 seconds with a measured peak RSS
of 5,190,304 KB. The artifact's packed `rdata` image is 2,384,204,288 bytes. The runtime selected
by `build/listenai/env.sh` is the x86 `liblistenai_runtime.so` under the FlagOS release tree. Its
simulator driver defines `SIM_DATA_BASE` as `0x1200100000` and `SIM_MO_BASE` as `0x1200400000`,
leaving a 3,145,728-byte allocation window. `simulator_malloc` returns `-ENOMEM` when an
allocation exceeds the remaining range. The rdata image is about 758 times larger than this
window.

The FlagTree runtime API inspected at the pinned checkout exposes `malloc`, host-to-device copy,
and `from_torch`. `from_torch` allocates the complete contiguous tensor and then copies it. The
driver's generated simulator configuration uses `load_ddr_bins` for the parameter image, kernel
image, and runtime-allocated blocks. The pinned host runtime does not expose a method for mapping
an external artifact weight file into the simulator DDR address space or paging model weights by
layer. Although the simulator configuration format supports DDR preload files, the current
FlagTree host driver only emits entries for its allocated blocks. Resolving this requires a
supported external-DDR backing or weight-paging interface in the runtime path. No FlagTree code
was changed. Full Qwen runtime execution and model-level logits comparison remain unverified.

The original BF16 checkpoint path previously failed in FlagTree BF16 lowering. The current
experiment converts all 311 checkpoint tensors to FP32 and retains FP16 KV cache storage. A BF16
round-trip check of converted weights found zero differing elements, but FP32 intermediate
arithmetic and FP16 cache storage change the model execution path. The primitive `rsqrt`
comparison and kernel fixtures do not replace a model-level reference comparison. Standard BF16
Qwen3-0.6B support is not established.

The current targeted ListenAI selection passed `42 passed` across target, HAL, typed-pool,
template, and scalar-kernel tests. The 16-rule lint, Ruff, generated op stubs, and documentation
link checks also passed. The full CPU suite reported `11,377 passed, 62 failed, 118 skipped,
1 xfailed, 1 error`; the same 62 failed nodeids and one error reproduced at the detached base
commit `84cd47fd`. The failures therefore match the observed baseline. The complete suite has not
been rerun after the latest ListenAI-only argmax change.

The typed pool ABI and implementation details are recorded in
[the typed-pool design](listenai-typed-pool-design.md). A production FP32 profile would still
need a supported simulator weight-backing path and end-to-end logit comparison against an
explicit reference model.

## Shared diff review

The shared source changes fall into three groups.

| Group | Current paths | Decision |
| --- | --- | --- |
| Required seam | target and HAL registration, taxonomy, source package, ABI validation, typed-root call projection, artifact ABI checks, and runtime typed-pool binding | Keep for the ListenAI source ABI extension. The vendor-specific dtype and alias logic remains in `abi/platforms/listenai/typed_pool_views.py`. |
| Capability-scoped seam | singleton distribution, singleton mesh coordinates, and barrier rendering | Keep with defaults matching the base behavior. ListenAI opts in through `singleton_mesh_axis_is_static` and `supports_device_barrier`. Generic mesh/barrier source retains the base hash and regression coverage. |
| Independent review candidates | linear offset remapping, embedding output dtype forwarding, rotary `log2_theta`, and CPU namespace handling | The current Qwen path consumes these seams. Linear remapping is restricted to declared ListenAI typed roots. The remaining changes preserve their old defaults for other platforms and have focused regression coverage. They can move to separate provider interfaces in a later cleanup once that interface can carry the same Qwen ABI and CPU simulator contract. |

The current tracked diff is 78 files with 3,220 added and 64 deleted lines. The source-path
breakdown is 27 ListenAI-private and 30 shared/core files, with 18 test files and 3 documentation
files. `.codebuddy/` remains untracked and is excluded from this count. This is a compile and
codegen stage PR candidate. It is not a PR-ready full-model runtime result because the simulator
cannot stage the artifact's 2.38 GB rdata image.
