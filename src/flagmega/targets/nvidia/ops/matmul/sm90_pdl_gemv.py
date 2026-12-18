# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 ordinary PDL projection candidates and launch geometry."""

from dataclasses import asdict, dataclass
from math import prod

from flagmega.codegen.triton.candidates.core import _proposal
from flagmega.codegen.triton.implementation import TaskProgramCut, TritonImplementation
from flagmega.ir import DistributedType, TupleType, local_tensor_type, tensor_type


FAMILY = "sm90_pdl_gemv"
VARIANTS = ("matmul_residual", "rms_dense_matmul_glu", "rms_lm_head_argmax")


@dataclass(frozen=True)
class Geometry:
    tile_n: int
    block_k: int
    num_warps: int = 4
    maxnreg: int | None = None
    collaborative: bool = False
    register_norm: bool = False
    prefetch_k: int = 1
    unroll: int = 1
    ctas_per_sm: int = 8
    warp_norm: bool = False
    persistent: bool = False
    release_early: bool = False
    cache_mode: str = "evict_first"
    norm_mode: str = "smem_4bar"
    release_mode: str = "late"
    final_release_mode: str | None = None
    work_queue: bool = False
    sharded_ctas_per_sm: int | None = None
    sharded_maxnreg: int | None = None
    prefetch_residual: bool = False
    split_mid_k: bool = True
    balance_grid: bool = False
    inline_merge: bool = False
    work_queue_reserve: int = 1
    single_round_norm: bool = False
    round_activation: bool = True


# Starting geometries shared by the compiler and the direct-launch benchmark.
DEFAULT_GEOMETRIES = {
    "residual_short": Geometry(
        8, 512,
        num_warps=4,
        maxnreg=144,
        prefetch_k=4,
        unroll=4,
        release_mode='early',
        prefetch_residual=True,
        cache_mode='no_alloc_128b',
        sharded_maxnreg=128,
    ),
    "rms_dense_matmul_glu": Geometry(
        8, 256,
        num_warps=8,
        maxnreg=80,
        prefetch_k=2,
        unroll=2,
        ctas_per_sm=3,
        persistent=False,
        cache_mode='no_alloc_ef_128b',
        norm_mode='smem_1bar',
        release_mode='k6',
        sharded_ctas_per_sm=4,
        sharded_maxnreg=64,
        balance_grid=False,
        work_queue=False,
    ),
    "residual_long": Geometry(
        2, 1024,
        maxnreg=64,
        collaborative=True,
        prefetch_k=3,
        unroll=2,
        cache_mode='no_alloc_128b',
        release_mode='mid_k',
        final_release_mode=None,
        prefetch_residual=True,
    ),
    "rms_lm_head_argmax": Geometry(
        8, 256,
        maxnreg=80,
        prefetch_k=3,
        unroll=2,
        ctas_per_sm=6,
        cache_mode='no_alloc_ef_128b',
        norm_mode='smem_1bar',
        release_mode='final_tile',
        work_queue=True,
        sharded_ctas_per_sm=6,
        sharded_maxnreg=80,
        balance_grid=True,
        num_warps=4,
    ),
}


def _local(value):
    return local_tensor_type(value) if isinstance(value, DistributedType) else value


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def rms_lm_head_argmax_grid(n, tile_n, sm_count, ctas_per_sm, *, balance=False):
    tiles = _ceil_div(n, tile_n)
    tasks = min(tiles, sm_count * ctas_per_sm)
    if balance and tasks:
        tasks = _ceil_div(tiles, _ceil_div(tiles, tasks))
    return tasks


def rms_lm_head_argmax_workspaces(n, parameters, topology):
    ctas_per_sm = max(parameters["ctas_per_sm"], parameters.get("sharded_ctas_per_sm") or 0)
    partials = rms_lm_head_argmax_grid(
        n, parameters["tile_n"], topology.sm_count, ctas_per_sm, balance=parameters.get("balance_grid", False),
    )
    workspaces = tuple(
        {"name": name, "type": tensor_type(dtype, (partials,)), "alignment": 128,
         "memory_space": "workspace", "lifetime": "invocation"}
        for name, dtype in (("partial_max", "float32"), ("partial_index", "int32"))
    )
    if parameters.get("work_queue", False):
        workspaces += ({"name": "tile_counter", "type": tensor_type("int32", (1,)), "alignment": 128,
                        "memory_space": "workspace", "lifetime": "persistent_zeroed"},)
        if parameters.get("inline_merge", False):
            workspaces += ({"name": "head_arrival", "type": tensor_type("int32", (1,)), "alignment": 128,
                            "memory_space": "workspace", "lifetime": "persistent_zeroed"},)
    return workspaces


def sm90_pdl_gemv_workspaces(variant, n, parameters, topology):
    if variant == "rms_lm_head_argmax":
        return rms_lm_head_argmax_workspaces(n, parameters, topology)
    if parameters.get("persistent", False) and parameters.get("work_queue", False):
        return ({"name": "tile_counter", "type": tensor_type("int32", (2,)), "alignment": 128,
                 "memory_space": "workspace", "lifetime": "persistent_zeroed"},)
    return ()


def _implementation_parameters(geometry):
    parameters = asdict(geometry)
    parameters["allow_prefetch_residual"] = parameters.pop("prefetch_residual")
    parameters["allow_round_activation"] = parameters.pop("round_activation")
    parameters["allow_single_round_norm"] = parameters.pop("single_round_norm")
    return parameters


def sm90_pdl_gemv_implementations():
    return tuple(
        TritonImplementation(
            f"tir.{FAMILY}.{key}", FAMILY, variant, _implementation_parameters(geometry),
            contract={"mode": "decode", "operation": variant},
            requires=("ptx", "pdl"),
            facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
                   "launch_pdl": True, "single_owner": True},
        )
        for key, geometry in DEFAULT_GEOMETRIES.items()
        for variant in ("matmul_residual" if key.startswith("residual_") else key,)
    )


class Sm90PdlGemvCandidateProvider:
    op_names = frozenset(f"nn.{variant}" for variant in VARIANTS)

    def propose(self, node, context):
        if context.codegen_backend not in (None, "triton"):
            return None
        variant = node.op.split(".", 1)[1]
        implementations = context.implementations(FAMILY, node=node, operation=variant)
        if not implementations:
            return None
        value = _local(context.module.node_map[node.inputs[0]].type)
        k = value.shape[-1].fixed_value
        result = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
        n = _local(result).shape[-1].fixed_value
        key = ("residual_short" if k <= max(2048, n) else "residual_long") if variant == "matmul_residual" else variant
        selected = tuple(impl for impl in implementations if impl.id == f"tir.{FAMILY}.{key}")
        if not selected:
            return None
        strict_fp = context.module.metadata.get("floating_point_contract") == "strict"
        candidates = []
        for impl in selected:
            semantic = dict(node.attrs)
            if variant == "matmul_residual":
                semantic["prefetch_residual"] = bool(semantic.get("prefetch_residual", False)) and bool(
                    impl.parameters.get("allow_prefetch_residual", False)
                )
            if variant == "rms_dense_matmul_glu":
                semantic["round_activation"] = bool(semantic.get("round_activation", True)) and (
                    strict_fp or bool(impl.parameters.get("allow_round_activation", True))
                )
            if variant in ("rms_dense_matmul_glu", "rms_lm_head_argmax"):
                semantic["single_round_norm"] = not strict_fp and bool(
                    impl.parameters.get("allow_single_round_norm", False)
                )
            if impl.parameters["persistent"] or variant == "rms_lm_head_argmax":
                result = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
                n = _local(result).shape[-1].fixed_value
                sm_count = context.target.machine.topology.sm_count
                tile_n = impl.parameters["tile_n"]
                balance = impl.parameters.get("balance_grid", False)
                semantic["persistent_tasks"] = rms_lm_head_argmax_grid(
                    n, tile_n, sm_count, impl.parameters["ctas_per_sm"], balance=balance,
                )
                sharded_ctas = impl.parameters.get("sharded_ctas_per_sm")
                if sharded_ctas is not None:
                    semantic["sharded_tasks"] = rms_lm_head_argmax_grid(
                        n, tile_n, sm_count, sharded_ctas, balance=balance,
                    )
            candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
        candidates = tuple(candidates)
        return _proposal(candidates, candidates[0].id)


def plan_sm90_pdl_gemv_task_launch(
    implementation, *, semantic_attrs, resolved_parameters, result_type, input_types, capability, topology,
    requested_warps=None, q8_vectorized=False, workspaces=(),
):
    if implementation.family != FAMILY:
        return None
    fields = result_type.fields if isinstance(result_type, TupleType) else (result_type,)
    for value in (*fields, *input_types):
        if isinstance(value, DistributedType) and prod(value.placement.hierarchy) != 1:
            return None
    n = _local(fields[0]).shape[-1].fixed_value
    params = {**implementation.parameters, **resolved_parameters}
    warps, tile_n = params["num_warps"], params["tile_n"]
    if n is None or requested_warps not in (None, warps):
        return None
    if implementation.variant == "rms_lm_head_argmax" or params.get("persistent", False):
        tasks = rms_lm_head_argmax_grid(
            n, tile_n, topology.sm_count, params["ctas_per_sm"], balance=params.get("balance_grid", False),
        )
    else:
        tasks = _ceil_div(n, tile_n)
    return TaskProgramCut(tasks, warps, "sm90_pdl_gemv", params["maxnreg"], False)


__all__ = [
    "sm90_pdl_gemv_implementations", "Sm90PdlGemvCandidateProvider", "plan_sm90_pdl_gemv_task_launch",
    "rms_lm_head_argmax_grid", "rms_lm_head_argmax_workspaces", "sm90_pdl_gemv_workspaces",
]
