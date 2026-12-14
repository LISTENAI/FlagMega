# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The SM120 warp-row schedule, selected independently of the Q8_1 byte ABI."""
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from flagmega.errors import CodegenError
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.ir.ops.math._iq4_q8 import OPS

from . import iq4_q8_renderer as accepted

VARIANT = "warp_row_v1"
MULTIROW_VARIANT = "warp_row_m_v1"
VARIANTS = (VARIANT, MULTIROW_VARIANT)
JIT_MODULE = "flagmega.codegen.triton.renderers.quantized.iq4_q8_warp_row"
FAMILIES = ("q8_1_prepare", "iq4_q8_projection", "iq4_q8_interleaved")
PTX_OPTIONS = "--minnctapersm=1"
# (num_warps, rows_per_warp, maxnreg, cache_mode, pipelined)
PROJECTION_CONFIGS = {
    (10240, 5120, 0): (4, 1, 56, 0, False),
    (6144, 5120, 0): (4, 1, 48, 1, False),
    (5120, 6144, 0): (2, 1, 64, 4, False),
    (12288, 5120, 2): (2, 1, 48, 1, False),
    (1024, 5120, 0): (2, 2, 48, 0, True),
    (5120, 10240, 0): (4, 1, 80, 4, True),
}
PREPARE_WARPS = {5120: 4, 6144: 4, 10240: 8}
WARP_COUNTS = (2, 4, 8)
REGISTER_BUDGETS = (48, 56, 64, 80)
MULTIROW_REGISTER_BUDGETS = (48, 56, 64, 80, 96, 112, 128)


def _shape(family, attrs):
    k = attrs["logical_k"]
    if family == "q8_1_prepare":
        return k
    return attrs["logical_n"], k, 2 if family == "iq4_q8_interleaved" else 0


@dataclass(frozen=True)
class MultirowConfig:
    algorithm: str
    num_warps: int
    maxnreg: int
    cache_mode: int
    rows_per_warp: int = 1
    pipelined: bool = False
    k_split: int = 1
    load_mode: int = 0
    k_order: int = 0
    min_ctas: int = 1
    unroll: int = 0
    stream_store: bool = False
    packed_store: bool = True
    q_evict_last: bool = True

    @property
    def ptx_options(self):
        return f"--minnctapersm={self.min_ctas}"

    @property
    def tile(self):
        return (16 * (self.num_warps // self.k_split) if self.algorithm == "mma"
                else self.num_warps * self.rows_per_warp)

    @property
    def shared_bytes(self):
        return (self.num_warps // self.k_split) * (self.k_split - 1) * 128 * 4

    @property
    def entry(self):
        return "iq4_q8_gemm_mma" if self.algorithm == "mma" else "iq4_q8_gemm_warp_row"

    def constexprs(self):
        if self.algorithm == "prepare":
            return dict(NUM_WARPS=self.num_warps, PACKED_STORE=self.packed_store)
        common = dict(NUM_WARPS=self.num_warps, CACHE_MODE=self.cache_mode)
        if self.algorithm == "mma":
            return dict(**common, K_SPLIT=self.k_split, LOAD_MODE=self.load_mode, K_ORDER=self.k_order)
        return dict(**common, ROWS_PER_WARP=self.rows_per_warp, PIPELINED=self.pipelined,
                    Q_EVICT_LAST=self.q_evict_last, UNROLL=self.unroll, STREAM_STORE=self.stream_store)


# Selected by the 336-launch M=6 graph sweep on SM120. The MTP shape is timed separately.
MULTIROW_PROJECTION_CONFIGS = {
    (10240, 5120, 0): MultirowConfig('dp4a', 2, 128, 4, rows_per_warp=2, unroll=1),
    (6144, 5120, 0): MultirowConfig("dp4a", 2, 128, 4, rows_per_warp=2, pipelined=True, unroll=1,
                                    stream_store=True, q_evict_last=False),
    (5120, 6144, 0): MultirowConfig('dp4a', 2, 128, 4, rows_per_warp=2, pipelined=True, unroll=1),
    (12288, 5120, 2): MultirowConfig('dp4a', 2, 128, 4, rows_per_warp=2, unroll=1),
    (1024, 5120, 0): MultirowConfig('dp4a', 8, 128, 1, rows_per_warp=2, pipelined=True, min_ctas=2, unroll=1),
    (5120, 10240, 0): MultirowConfig('dp4a', 2, 112, 1, rows_per_warp=2, min_ctas=2, q_evict_last=False),
}
MULTIROW_PREPARE_CONFIGS = {
    5120: MultirowConfig('prepare', 4, 48, 0, min_ctas=4, packed_store=False),
    6144: MultirowConfig('prepare', 8, 32, 0, min_ctas=4, packed_store=False),
    10240: MultirowConfig('prepare', 4, 80, 0, min_ctas=4, packed_store=False),
}


def variant_for(family, rows):
    if family in FAMILIES and type(rows) is int and 1 <= rows <= 6:
        return VARIANT if rows == 1 else MULTIROW_VARIANT
    return None


def token_rows(raw):
    family = raw["family"]
    q = (accepted._results(raw)[0] if family == "q8_1_prepare"
         else accepted._bindings(raw, "inputs", "q8")[0])
    return accepted._shape(q["abi"], "logical_shape")[0]


def supports_projection_shape(n, k, mode, *, rows=1, head_dim=256):
    return (
        type(rows) is int and 1 <= rows <= 6
        and type(n) is int and n > 0 and type(k) is int and k > 0 and k % 1024 == 0
        and (mode == 0 or mode == 2 and type(head_dim) is int and head_dim > 0
             and head_dim % 8 == 0 and n % (2 * head_dim) == 0)
    )


def supports_shape(family, n, k, dtype=None, *, rows=1, head_dim=256):
    if variant_for(family, rows) is None:
        return False
    if family == "q8_1_prepare":
        return type(k) is int and k > 0 and k % 32 == 0
    if family == "iq4_q8_projection":
        return (dtype in (None, "bfloat16") and type(n) is int and n < 65536
                and supports_projection_shape(n, k, 0, rows=rows))
    return dtype in (None, "bfloat16") and supports_projection_shape(n, k, 2, rows=rows, head_dim=head_dim)


def _config(family, shape, variant, *, head_dim=256):
    if family == "q8_1_prepare" and shape in PREPARE_WARPS:
        if variant == MULTIROW_VARIANT:
            return MULTIROW_PREPARE_CONFIGS[shape]
        return MultirowConfig("prepare", PREPARE_WARPS[shape], 48, 0)
    if family in FAMILIES[1:] and shape in PROJECTION_CONFIGS:
        if variant == MULTIROW_VARIANT:
            return MULTIROW_PROJECTION_CONFIGS[shape]
        warps, rpw, cap, cache, pipeline = PROJECTION_CONFIGS[shape]
        return MultirowConfig("dp4a", warps, cap, cache, rows_per_warp=rpw, pipelined=pipeline)
    if family == "q8_1_prepare" and supports_shape(family, None, shape):
        warps = 8 if shape >= 8192 else 4
        if variant == MULTIROW_VARIANT:
            return MultirowConfig("prepare", warps, 48, 0, min_ctas=4, packed_store=False)
        return MultirowConfig("prepare", warps, 48, 0)
    if family in FAMILIES[1:] and supports_projection_shape(*shape, head_dim=head_dim):
        n, _, _ = shape
        if variant == VARIANT:
            warps = 4 if n >= 4096 else 2
            rpw = 2 if n < 2048 and n % 2 == 0 else 1
            return MultirowConfig("dp4a", warps, 64, 0, rows_per_warp=rpw)
        rpw = 2 if n % 2 == 0 else 1
        warps = 4 if 512 <= n < 2048 else 2
        return MultirowConfig("dp4a", warps, 128, 4, rows_per_warp=rpw, unroll=1)
    raise CodegenError(f"{variant} has no qualified shape for {family}: {shape}")


def _warp_counts(config, variant):
    if config.algorithm == "prepare":
        return (4, 8) if variant == VARIANT else WARP_COUNTS
    if config.algorithm == "mma":
        return tuple(w for w in WARP_COUNTS if w >= config.k_split)
    paired_gemv = variant == VARIANT and config.rows_per_warp == 2
    return (2, 4) if paired_gemv or config.rows_per_warp == 4 else WARP_COUNTS


def _register_budgets(family, variant):
    if variant == VARIANT:
        return REGISTER_BUDGETS
    if family == "q8_1_prepare":
        return (32, *MULTIROW_REGISTER_BUDGETS)
    return MULTIROW_REGISTER_BUDGETS


def parameters(family, attrs, *, rows=1, variant=None, num_warps=None, maxnreg=None):
    selected = variant_for(family, rows)
    if selected is None or (variant is not None and variant != selected):
        raise CodegenError("Inconsistent warp-row variant or token row count.")
    config = _config(family, _shape(family, attrs), selected, head_dim=attrs.get("feature_shape", (0, 256))[1])
    warps = config.num_warps if num_warps is None else num_warps
    registers = config.maxnreg if maxnreg is None else maxnreg
    if (type(warps) is not int or warps not in _warp_counts(config, selected)
            or type(registers) is not int or registers not in _register_budgets(family, selected)):
        raise CodegenError(f"Invalid {selected} launch geometry.")
    config = replace(config, num_warps=warps, maxnreg=registers)
    work = rows * attrs["group_count"] if family == "q8_1_prepare" else attrs["logical_n"]
    recipe = TaskLaunchRecipe(work, config.tile, "ordinary")
    params = dict(num_warps=warps, maxnreg=registers, num_ctas=1, num_stages=1,
                  enable_fp_fusion=False, enable_static_shared=bool(config.shared_bytes), ptx_options=PTX_OPTIONS,
                  rows_per_warp=config.rows_per_warp, cache_mode=config.cache_mode, pipelined=config.pipelined,
                  task_mapping=recipe.to_data())
    if selected == MULTIROW_VARIANT:
        params.update(token_rows=rows, algorithm=config.algorithm, k_split=config.k_split,
                      load_mode=config.load_mode, k_order=config.k_order, ptx_options=config.ptx_options,
                      unroll=config.unroll, stream_store=config.stream_store,
                      packed_store=config.packed_store, q_evict_last=config.q_evict_last)
    return params


def _accepted_view(raw):
    family = raw["family"]
    params = {**raw["parameters"], **accepted.implementation_parameters(family)}
    return {**raw, "variant": accepted.VARIANT, "parameters": params}


def validate_raw(raw):
    family = raw.get("family")
    variant = raw.get("variant")
    if variant not in VARIANTS or family not in FAMILIES or raw.get("shared_workspaces"):
        raise CodegenError("Invalid warp-row family, variant or shared workspace.")
    accepted._validate_abi(_accepted_view(raw))
    p, a = raw["parameters"], raw["semantic_attrs"]
    expected = parameters(family, a, rows=token_rows(raw), variant=variant,
                          num_warps=p.get("num_warps"), maxnreg=p.get("maxnreg"))
    for name, value in expected.items():
        if type(p.get(name)) is not type(value) and name != "task_mapping":
            raise CodegenError(f"Invalid {variant} parameter type: {name}")
        if accepted._canonical(p.get(name)) != accepted._canonical(value):
            raise CodegenError(f"Inconsistent {variant} parameter: {name}")
    results = accepted._results(raw)
    if family != "q8_1_prepare":
        weight = accepted._bindings(raw, "inputs", "weight")[0]
        if weight["abi"]["alignment_bytes"] % 8 or weight["abi"]["pool_byte_offset"] % 8:
            raise CodegenError("warp_row_v1 needs eight-byte aligned IQ4_XS records.")
        if p["rows_per_warp"] in (2, 4) and a["output_data_type"] == "bfloat16":
            if any(b["abi"]["alignment_bytes"] % 4 or b["abi"]["pool_byte_offset"] % 4 for b in results):
                raise CodegenError("warp_row_v1 needs four-byte aligned packed BF16 results.")


def materialize(raw):
    validate_raw(raw)
    previous = accepted._materialize(_accepted_view(raw))
    family, attrs, p = (raw[key] for key in ("family", "semantic_attrs", "parameters"))
    k, warps = attrs["logical_k"], p["num_warps"]
    rows = token_rows(raw)
    config = replace(_config(family, _shape(family, attrs), raw["variant"], head_dim=attrs.get("feature_shape", (0, 256))[1]), num_warps=warps)
    if family == "q8_1_prepare":
        constants = dict(K=k, ROWS=rows, NUM_WARPS=warps)
        entry, pointers = "q8_prepare_warp_row", previous["pointers"]
        if raw["variant"] == MULTIROW_VARIANT:
            entry = "q8_prepare_warp_row_m"
            constants.update(config.constexprs())
    else:
        q, w, _, y, z = previous["pointers"]
        pointers = [q, w, y, z]
        constants = dict(N=attrs["logical_n"], K=k, MODE=2 if family == "iq4_q8_interleaved" else 0,
                         OUT_FP32=attrs["output_data_type"] == "float32")
        if family == "iq4_q8_interleaved" and attrs["feature_shape"][1] != 256:
            constants["HEAD_DIM"] = attrs["feature_shape"][1]
        if raw["variant"] == VARIANT:
            constants.update(NUM_WARPS=warps, ROWS_PER_WARP=p["rows_per_warp"],
                             CACHE_MODE=p["cache_mode"], PIPELINED=p["pipelined"])
            entry = "iq4_q8_gemv_warp_row"
        else:
            constants.update(ROWS=rows, **config.constexprs())
            entry = config.entry
    recipe = TaskLaunchRecipe.from_data(p["task_mapping"])
    return {**previous, "jit_module": JIT_MODULE, "jit_entry": entry,
            "jit_source_sha256": sha256(Path(__file__).with_name("iq4_q8_warp_row.py").read_bytes()).hexdigest(),
            "constexprs": constants, "pointers": pointers, "grid": list(recipe.grid_upper_bound),
            "compile_options": {key: p[key] for key in previous["compile_options"]},
            "logical_static_shared_bytes": config.shared_bytes}


def propose(node, context):
    """Select a direct implementation for the opt-in shared-preparation path."""
    from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

    family = OPS.get(node.op)
    if (family not in FAMILIES or node.metadata.get("iq4_q8_sharing") != "same-source"
            or context.codegen_backend not in (None, "triton") or context.target.codegen_architecture != "sm120"):
        return None
    from flagmega.ir.distributed_inference import tensor_of

    rows = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0].fixed_value
    variant = variant_for(family, rows)
    if variant is None:
        return None
    implementation = context.implementation_model.implementation(f"tir.{family}.{variant}")
    if implementation is None:
        raise CodegenError(f"SM120 {variant} was not installed for this compilation.")
    params = parameters(family, node.attrs, rows=rows, variant=variant)
    candidate = context.configure_implementation(implementation, semantic_parameters=params)
    return TritonCandidateProposal((candidate,), candidate.id)


def implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation

    return tuple(TritonImplementation(
        f"tir.{family}.{variant}", family, variant,
        requires=("ptx",), facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"},
    ) for family in FAMILIES for variant in VARIANTS)


def launch_geometries(candidate):
    from flagmega.ir import LaunchGeometry

    p = candidate.parameters
    if p.get("variant") not in VARIANTS:
        return ()
    variant = p["variant"]
    warps = _warp_counts(MultirowConfig(
        p.get("algorithm", "prepare" if p["family"] == "q8_1_prepare" else "dp4a"),
        p["num_warps"], p["maxnreg"], p["cache_mode"],
        rows_per_warp=p["rows_per_warp"], k_split=p.get("k_split", 1),
    ), variant)
    budgets = _register_budgets(p["family"], variant)
    return (
        *(LaunchGeometry(num_warps=w, base_candidate=candidate.id) for w in warps if w != p["num_warps"]),
        *(LaunchGeometry(maxnreg=r, base_candidate=candidate.id) for r in budgets if r != p["maxnreg"]),
    )


def register_distribution(registry):
    """Use the existing complete, single-chip ownership for the opt-in nodes."""
    from flagmega.ir.distributed_inference import broadcast_ir_type
    from flagmega.passes.auto_distributed.candidates import (
        DistributedCandidate,
        DistributedCandidateProviderBase,
    )

    class WarpRowProvider(DistributedCandidateProviderBase):
        allows_partial_inputs = False
        is_exhaustive = True

        def _enumerate_candidates(self, context):
            node = context.source_call
            if (node.metadata.get("iq4_q8_sharing") != "same-source"
                    or context.placement.physical_level_size("b") != 1):
                raise CodegenError("warp_row_v1 requires opt-in shared preparation and one complete owner.")
            return (DistributedCandidate(
                "warp-row-full-owner",
                broadcast_ir_type(node.type, context.placement),
                tuple(broadcast_ir_type(context.module.node_map[i].type, context.placement)
                      for i in node.inputs),
                0, "complete input and result ownership", node.op,
            ),)

    provider = WarpRowProvider()
    provider.op_names = frozenset(op for op, family in OPS.items()
                                  if family in FAMILIES and registry.try_get(op) is None)
    registry.add(provider)
