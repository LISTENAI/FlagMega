# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contiguous one-owner BF16 call ABI and two-phase vocabulary reduction."""

from functools import lru_cache
import importlib.util
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError


_RELEASE_MODES = ("early", "final_tile", "mid_k", "k5", "k6", "penultimate_k", "late", "post_fma")


def _shape(buffer):
    abi = buffer["abi"]
    shape = _static_shape(abi, "local_capacity_shape")
    strides = tuple(prod(shape[axis + 1:]) for axis in range(len(shape)))
    if (abi["owner_count"] != 1 or tuple(abi["scalar_storage_strides"]) != strides
            or tuple(abi.get("logical_shape", shape)) != shape):
        raise CodegenError("SM90 PDL GEMV requires contiguous, complete, single-owner storage.")
    return shape


def sm90_pdl_gemv_call(raw):
    params = raw["parameters"]
    release_mode = params.get("release_mode", "late")
    if release_mode not in _RELEASE_MODES:
        raise CodegenError(f"Invalid SM90 PDL GEMV release mode {release_mode!r}.")
    final_release_mode = params.get("final_release_mode")
    if final_release_mode is not None and final_release_mode not in _RELEASE_MODES:
        raise CodegenError(f"Invalid SM90 PDL GEMV final release mode {final_release_mode!r}.")
    work_queue_reserve = params.get("work_queue_reserve", 1)
    if type(work_queue_reserve) is not int or work_queue_reserve < 0:
        raise CodegenError("SM90 PDL GEMV work_queue_reserve must be a nonnegative integer.")
    single_round_norm = params.get("single_round_norm", False)
    if type(single_round_norm) is not bool:
        raise CodegenError("SM90 PDL GEMV single_round_norm must be a boolean.")
    variant = raw["variant"]
    value = _buffer(raw, "inputs", "value")
    out = _buffer(raw, "outputs", "result_0" if variant == "rms_lm_head_argmax" else "result")
    _, k = _shape(value)
    _, n = _shape(out)
    fields = {
        key: params[key] for key in ("tile_n", "block_k", "num_warps", "collaborative",
                                     "prefetch_k", "unroll", "register_norm")
    }
    fields.update(n=n, k=k, x=_pointer(value), out=_pointer(out), use_pdl=True,
                  prefetch_residual=params.get("prefetch_residual", False),
                  warp_norm=params.get("warp_norm", False), persistent=params.get("persistent", False),
                  cache_mode=params.get("cache_mode", "evict_first"),
                  norm_mode=params.get("norm_mode", "smem_4bar"),
                  release_mode="early" if params.get("release_early", False) else release_mode,
                  final_release_mode=final_release_mode,
                  work_queue_reserve=work_queue_reserve, single_round_norm=single_round_norm,
                  split_mid_k=params.get("split_mid_k", True),
                  work_queue=params.get("work_queue", False)
                  and (variant == "rms_lm_head_argmax" or params.get("persistent", False)))

    def bind(group, formal, name, shape, index=0):
        buffer = _buffer(raw, group, formal, index)
        if _shape(buffer) != shape:
            raise CodegenError(f"Invalid SM90 PDL GEMV shape for {formal!r}.")
        fields[name] = _pointer(buffer)

    if fields["work_queue"] and variant != "rms_lm_head_argmax":
        bind("workspaces", "tile_counter", "tile_counter", (2,))
    if variant != "matmul_residual":
        bind("inputs", "norm_weight", "norm_weight", (k,))
        fields.update(epsilon=params["epsilon"], weight_bias=params["weight_bias"])
    if variant == "rms_dense_matmul_glu":
        for formal in ("gate_weight", "up_weight"):
            bind("inputs", formal, formal, (n, k))
        fields.update(round_activation=params.get("round_activation", True),
                      gate_clamp_max=params.get("gate_clamp_max"), up_clamp=params.get("up_clamp"))
    else:
        bind("inputs", "weight", "weight", (n, k))
        if variant == "matmul_residual":
            bind("inputs", "residual", "residual", (1, n))
        else:
            partials, = _shape(_buffer(raw, "workspaces", "partial_max"))
            bind("workspaces", "partial_max", "partial_max", (partials,))
            bind("workspaces", "partial_index", "partial_index", (partials,))
            fields["inline_merge"] = fields["work_queue"] and params.get("inline_merge", False)
            if fields["work_queue"]:
                bind("workspaces", "tile_counter", "tile_counter", (1,))
            if fields["inline_merge"]:
                bind("workspaces", "head_arrival", "head_arrival", (1,))
            if any(p["formal"] == "norm_sum_sq_shards" for p in raw.get("workspaces", ())):
                scratch = _buffer(raw, "workspaces", "norm_sum_sq_shards")
                abi = scratch["abi"]
                if (_shape(scratch) != (64,) or abi["scalar_dtype"] != "float32"
                        or abi.get("pool_scope_stride_bytes", 0) or abi.get("view_byte_offset") is not None):
                    raise CodegenError("Invalid SM90 PDL norm shard workspace.")
                fields["norm_shards_workspace"] = (scratch["runtime_argument"], abi["pool_byte_offset"])
            bind("outputs", "result_1", "token", (1,))
            fields.update(partials=params.get("persistent_tasks", partials), phase="body")
    tile_n = fields["tile_n"]
    tiles = (n + tile_n - 1) // tile_n
    tasks = fields.get("partials", params.get("persistent_tasks", tiles))
    if not 1 <= tasks <= tiles:
        raise CodegenError("SM90 PDL GEMV has an invalid CTA write partition.")
    fields["partials"] = tasks
    fields["sharded_tasks"] = params.get("sharded_tasks")
    fields["sharded_maxnreg"] = params.get("sharded_maxnreg")
    if tasks > 1:
        task_extent = ((tiles + tasks - 1) // tasks) * tile_n
        fields["task_partition"] = {"tasks_per_owner": tasks, "disjoint_writes": True,
                                    "owner_extent": tasks * task_extent, "task_extent": task_extent}
    return fields


def expand_rms_lm_head_argmax_phases(program, launch):
    calls = program["render_calls"]
    matches = [call for call in calls if call.get("family") == "sm90_pdl_gemv"]
    if not matches:
        yield program, launch
        return
    if (len(calls) != 1 or program["pipeline_schedule"] is not None
            or launch["requires_grid_wide_sync"] or launch.get("program_kind") != "ordinary"):
        raise CodegenError("SM90 PDL GEMV requires an isolated ordinary program.")
    call, = matches
    program = {**program, "launch_pdl": True, "handles_pdl": True, "single_owner_cta_tasks": True,
               "mesh_context": {**program.get("mesh_context", {}), "single_owner_cta_tasks": True}}
    launch = {**launch, "launch_pdl": True}
    if call["variant"] != "rms_lm_head_argmax":
        yield program, launch
        return
    parent = program["symbol"]
    if launch["grid"][0] != call["partials"]:
        raise CodegenError("SM90 PDL head launch and partial workspaces have different CTA counts.")
    yield {**program, "phased_parent": parent}, launch
    if call.get("inline_merge", False):
        return
    geometry = {"symbol": f"{parent}_merge", "grid": [1, 1, 1], "num_warps": 4}
    merge = {**program, **geometry, "phased_parent": parent, "tasks_per_owner": 1,
             "render_calls": [{**call, "phase": "merge"}]}
    merge_launch = {**launch, **geometry}
    for field in ("maxnreg", "task_owner_partition"):
        merge.pop(field, None)
        merge_launch.pop(field, None)
    yield merge, merge_launch


@lru_cache(maxsize=None)
def render_kernel(variant, phase="body", *, round_activation=True,
                  gate_clamp_max=None, up_clamp=None, warp_norm=False, persistent=False, release_early=False,
                  cache_mode="evict_first", norm_mode="smem_4bar", release_mode="late", work_queue=False,
                  sharded_sum_input=False, sharded_sum_output=False, clear_shards=True, split_mid_k=True,
                  inline_merge=False, work_queue_reserve=1, single_round_norm=False):
    root = Path(__file__).resolve().parents[2]
    env = Environment(loader=FileSystemLoader(root), trim_blocks=True,
                      lstrip_blocks=True, undefined=StrictUndefined)
    kernel_names = {
        "matmul_residual": "x weight residual out",
        "rms_dense_matmul_glu": "x norm_weight gate_weight up_weight out",
        "rms_lm_head_argmax": (
            "partial_max partial_index token" if phase == "merge"
            else "x norm_weight weight out partial_max partial_index"
        ),
    }
    operands = kernel_names[variant].split()
    work_queue = work_queue and (variant == "rms_lm_head_argmax" or persistent)
    if work_queue:
        operands.append("tile_counter")
    inline_merge = inline_merge and variant == "rms_lm_head_argmax" and phase == "body" and work_queue
    if inline_merge:
        operands.extend(("head_arrival", "token"))
    if sharded_sum_input:
        operands.append("sum_sq_input")
    if sharded_sum_output:
        operands.append("sum_sq_output")
    options = dict(n="V_N", k="V_K", tile_n="V_TN", block_k="V_BK", num_warps="V_W",
                   use_pdl="V_PDL", collaborative="V_COLLAB", register_norm="V_REG",
                   epsilon="V_EPS", weight_bias="V_BIAS", partials="V_P",
                   prefetch_k="V_PREFETCH", prefetch_residual="V_RES",
                   unroll="V_UNROLL")
    call = dict(family="sm90_pdl_gemv", variant=variant, phase=phase, symbol=variant,
                signature=", ".join((*operands, *(f"{name}: tl.constexpr" for name in options.values()))),
                round_activation=round_activation, gate_clamp_max=gate_clamp_max,
                up_clamp=up_clamp, warp_norm=warp_norm, persistent=persistent, cache_mode=cache_mode,
                norm_mode=norm_mode, release_mode="early" if release_early else release_mode,
                work_queue=work_queue, inline_merge=inline_merge,
                work_queue_reserve=work_queue_reserve, single_round_norm=single_round_norm,
                sharded_sum_input=sharded_sum_input, sharded_sum_output=sharded_sum_output,
                split_mid_k=split_mid_k,
                **options, **{name: name for name in operands})
    if variant == "rms_lm_head_argmax":
        call["clear_merge_shards"] = clear_shards
    template = f"kernels/matmul/sm90_pdl_gemv/{variant}.py.jinja"
    source = env.get_template(template).render(render_calls=[call])
    with TemporaryDirectory(prefix="flagmega-pdl-") as temporary:
        path = Path(temporary) / f"{variant}_{phase}.py"
        path.write_text(
            "import triton\nimport triton.language as tl\n"
            "import triton.experimental.tle.language as tle\n\n" + source,
            encoding="utf-8",
        )
        spec = importlib.util.spec_from_file_location(f"_flagmega_{variant}_{phase}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, variant)


__all__ = ["sm90_pdl_gemv_call", "expand_rms_lm_head_argmax_phases", "render_kernel"]
