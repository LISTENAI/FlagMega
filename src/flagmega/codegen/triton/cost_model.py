# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic roofline estimates for applicable Triton implementations."""

from dataclasses import dataclass
from math import ceil, inf, isfinite, prod, sqrt

from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.contracts.requirements import candidate_requirements
from flagmega.ir import (
    Candidate,
    IRModule,
    LaunchGeometry,
    Node,
    RefType,
    TensorType,
    TupleType,
    local_tensor_type,
    logical_type,
)
from flagmega.ir.schemas.decode_geometry import entry_token_dimension
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import interval_cost_point
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of
from flagmega.ir.tir.kernels.microkernel_registry import MicroKernelCostContext


@dataclass(frozen=True)
class CostContext:
    module: IRModule
    target: object
    node: Node
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Workload:
    read_bytes: int
    write_bytes: int
    macs: int
    rows: int = 1
    width: int = 1
    reduction: int = 1
    routes: int = 1
    activation_bytes: int = 0
    weight_bytes: int = 0


def _shape(value, default_rows=1):
    value = logical_type(value)
    if not isinstance(value, TensorType):
        return ()
    shape = tuple(dim.fixed_value if dim.is_fixed else default_rows for dim in value.shape)
    lanes = getattr(value.dtype, "lane_count", 1)
    return (*shape[:-1], shape[-1] * lanes) if shape else ()


def _bytes(value, rows):
    value = logical_type(value)
    if isinstance(value, TupleType):
        return sum(_bytes(field, rows) for field in value.fields)
    if not isinstance(value, TensorType):
        return 0
    dtype = getattr(value.dtype, "elem_type", value.dtype)
    return prod(_shape(value, rows)) * dtype.itemsize


def _workload(context, family):
    axis = entry_token_dimension(context.module)
    rows = 1 if axis is None or axis.maximum is None else interval_cost_point(axis.minimum or 1, axis.maximum)
    if isinstance(context, CostContext):
        node = context.node
        inputs = tuple(context.module.node_map[name].type for name in node.inputs)
        outputs = (node.type,)
        attrs = node.attrs
    else:
        dispatch = kernel_dispatch_of(context.function)
        params = context.function.parameter_map
        inputs = tuple(params[name].type for name in dispatch.arguments)
        outputs = tuple(params[name].type for name in dispatch.outputs)
        attrs = dispatch.semantic_attrs
    read_bytes = sum(_bytes(value, rows) for value in inputs)
    write_bytes = sum(_bytes(value, rows) for value in outputs)
    shape = _shape(outputs[0], rows) if outputs else ()
    width = shape[-1] if shape else max(1, write_bytes // 4)
    if family in ("block_fp8", "gated_block_fp8", "interleaved_projection", "dense_matmul",
                  "dense_matmul_glu", "swiglu_block_scaled_matmul", "qkv_parallel_linear",
                  "partitioned_linear", "partitioned_block_scaled_linear", "kda_input_projection",
                  "routed_bank_gate_up", "routed_bank_down") and len(inputs) >= 2:
        lhs = _shape(inputs[0], rows)
        weight = _shape(inputs[1], rows)
        reduction = (lhs[-2] if attrs.get("transpose_a") else lhs[-1]) if lhs else 1
        rows = prod(lhs[:-1]) if lhs else 1
        routes = 1
        activation = _bytes(inputs[0], rows)
        weight_bytes = _bytes(inputs[1], rows)
        if family.startswith("routed_bank") and len(shape) >= 2:
            gate_up = family == "routed_bank_gate_up"
            routes = shape[0] if gate_up else (lhs[0] if lhs else 1)
            rows = 1
            banks = _shape(inputs[2], rows)[0]
            bank_weights = inputs[2:4] if gate_up else inputs[2:3]
            weight_bytes = sum(_bytes(value, rows) for value in bank_weights) * routes // max(1, banks)
            read_bytes = weight_bytes + activation
        elif attrs.get("weight_encoding") and len(weight) >= 2:
            width = weight[-2]
        elif family == "dense_matmul_glu" and len(inputs) > 2:
            weight_bytes += _bytes(inputs[2], rows)
        projections = 2 if (
            family in ("routed_bank_gate_up", "dense_matmul_glu", "swiglu_block_scaled_matmul")
            or attrs.get("paired_swiglu")
        ) else 1
        return Workload(read_bytes, write_bytes, rows * width * reduction * routes * projections,
                        rows, width, reduction, routes, activation, weight_bytes)
    if family == "gdn_recurrent" and inputs and isinstance(inputs[0], RefType):
        recurrent = dict(inputs[0].fields).get("recurrent")
        if recurrent is not None:
            state = _bytes(recurrent, rows)
            return Workload(read_bytes + state, write_bytes + state, state * 3 // 4, width=width)
    if family == "greedy_sample" and inputs:
        width = _shape(inputs[0])[-1]
    return Workload(read_bytes, write_bytes, max(1, (read_bytes + write_bytes) // 4), width=width)


def static_shared_memory_bytes(implementation):
    return sum(workspace.maximum_nbytes for workspace in implementation.shared_workspaces)


def shared_memory_legal_candidates(target, candidates):
    """Keep oversize choices only when needed for the existing diagnostics."""
    model = implementation_catalog_for(target)
    limit = getattr(target.capability, "max_shared_memory_bytes", inf)
    legal = tuple(candidate for candidate in candidates
                  if (impl := model.implementation(candidate.id)) is None
                  or static_shared_memory_bytes(impl) <= limit)
    return legal or tuple(candidates)


def _fidelity_tier(implementation, candidate, candidates):
    params = candidate.parameters
    if candidate.facts.get("activation_requantization") == "lossy_q8_1":
        return 2
    if implementation.family == "routed_bank_down" and implementation.variant.startswith("dp4a_iq4_xs"):
        return 2
    for key in ("iq4_exact_div", "exact_div", "iq4_round_to_even"):
        if params.get(key) is not False:
            continue
        if key == "exact_div" and implementation.variant == "dp4a_q5_k_v4":
            continue
        # Division and rounding alternatives share execution tiles.
        geometry = ("tile_n", "dp4a_tile_n", "dp4a_warps", "compute_num_warps", "pre_load", "weight_cache")
        if any(other.parameters.get(key) is True
               and all(other.parameters.get(field) == params.get(field) for field in geometry)
               for other in candidates):
            return 2
    # Reviewed rounded activation schedules compete with unrounded schedules.
    return 0


def _grid(context, impl, params, work, topology, geometry):
    mapping = geometry.task_mapping if geometry and geometry.task_mapping else params.get("task_mapping")
    if mapping and "work_size" in mapping:
        recipe = TaskLaunchRecipe.from_data(mapping)
        if isinstance(recipe.task_count, int) or recipe.task_count.is_fixed:
            return prod(recipe.resolve(sm_count=topology.sm_count))
        upper = recipe.grid_upper_bound[0]
        return min(upper, topology.sm_count * recipe.ctas_per_sm) if recipe.program_kind == "persistent" else upper
    if impl.facts.get("whole_head_cta"):
        tasks = impl.facts.get("tasks_per_owner")
        if tasks is not None:
            return int(tasks)
        node = getattr(context, "node", None)
        if node is not None:
            op, attrs = node.op, node.attrs
            value = context.module.node_map[node.inputs[0]].type
        else:
            function = getattr(context, "function", None)
            dispatch = kernel_dispatch_of(function) if function is not None else None
            if dispatch is None:
                return 1
            op, attrs = dispatch.semantic_op, dispatch.semantic_attrs
            value = function.parameter_map[dispatch.arguments[0]].type
        if op == "nn.rms_norm_rope":
            shape = _shape(value)
            if len(shape) >= 2:
                return shape[-2]
        heads = int(attrs.get("num_value_heads", attrs.get("num_heads", 1)))
        if impl.facts.get("packed_head_projection"):
            return heads * (attrs["value_head_dim"] // params["tile_state"][1])
        return heads
    if params.get("inject_ctas"):
        return params["inject_ctas"]
    if impl.family == "greedy_sample" and params.get("single_owner"):
        return min(topology.sm_count, ceil(work.width / params["vocab_tile"]))
    if isinstance(context, CostContext):
        mesh = effective_execution_mesh(context.module, context.node)
        owners = mesh.fixed_size if mesh is not None else None
        if params.get("int8_reuse_rows") and owners in (None, 1):
            from flagmega.codegen.triton.programs.kernel_programs import int8_gemv_task_geometry

            tasks = int8_gemv_task_geometry(work.rows, work.width, work.reduction,
                                           reuse_rows=True, shape_tuning=params.get("int8_shape_tuning", False),
                                           block_k=context.node.attrs.get("weight_block_k", 128))
            if tasks is not None:
                return tasks[0]
        tile = params.get("dp4a_tile_n") or (params["tile_n"] if params.get("q6_k_dp4a") else None)
        if tile and owners in (None, 1):
            return ceil(work.width / tile) * work.routes
        elements = params.get("elements_per_program")
        if elements and owners in (None, 1):
            return max(1, ceil(work.width / elements))
        if owners:
            return owners
    placements = context.target.options.placements
    return max(prod(placement.hierarchy) for placement in placements)


def _fusion_credit(context, params, work, l2_bandwidth, launch):
    if not isinstance(context, CostContext) or not params.get("hc_epilogue_fusion"):
        return 0.0
    node = context.node
    if (node.op != "math.block_scaled_matmul" or work.rows != 1
            or logical_type(node.type).dtype.value != "float32"
            or node.id in {value for fn in context.module.functions for value in fn.outputs}):
        return 0.0
    exposed = {value for function in context.module.functions for value in function.outputs}
    value = node.id
    while True:
        uses = [user for user in context.module.nodes for operand in user.inputs if operand == value]
        if value in exposed or len(uses) != 1:
            return 0.0
        user, = uses
        if user.op not in ("distributed.sharded_view", "tir.buffer_view"):
            break
        value = user.id
    iq4 = node.attrs.get("weight_encoding") == "IQ4_XS" and params.get("iq4_schedule") == "fp32_simt"
    q5 = node.attrs.get("weight_encoding") == "Q5_K" and params.get("q5_k_dp4a_v4")
    if user.op == "nn.hc_pre_down_gate" and user.inputs[0] == value and (iq4 or q5):
        return launch + 2 * work.write_bytes / l2_bandwidth
    if user.op == "nn.hc_pre_collapse" and user.inputs[1] == value and iq4 and work.reduction == 256:
        count = user.attrs["hc_count"]
        if params["dp4a_tile_n"] % count == 0:
            return launch + 2 * work.write_bytes / l2_bandwidth
    return 0.0


def _topology(target):
    machine = getattr(target, "machine", None)
    return getattr(machine, "topology", None) or getattr(machine, "roofline_topology", None)


def score_implementation(context, implementation, *, candidate=None, geometry=None, workload=None):
    """Estimate cycles for one implementation and optional launch geometry."""
    target = context.target
    capability = target.capability
    topology = _topology(target)
    if candidate is None:
        candidate = next((value for value in context.candidates if value.id == implementation.id), None)
    requires = tuple(dict.fromkeys((*implementation.requires,
                                   *(candidate_requirements(candidate) if candidate is not None else ()))))
    shared = static_shared_memory_bytes(implementation)
    if not capability.supports(requires) or shared > capability.max_shared_memory_bytes:
        return inf
    if topology is None:
        return inf
    params = implementation.parameters if candidate is None else {**implementation.parameters, **candidate.parameters}
    facts = implementation.facts
    work = workload or _workload(context, implementation.family)
    sm_count = topology.sm_count
    amd = getattr(target, "codegen_platform", None) == "amd"
    hopper = getattr(capability, "compute_capability", ()) == (9, 0)
    max_ctas = 16 if amd else 32 if hopper else 24
    dp4a = (any("dp4a" in key and key not in ("dp4a_tile_n", "dp4a_warps")
                and value is True for key, value in params.items())
            or "dp4a" in implementation.variant)
    dp4a = dp4a and not (params.get("fp32_simt") or params.get("iq4_schedule") == "fp32_simt")
    tc = "mma" in implementation.variant or "mma" in implementation.id or "wmma" in requires
    pipelined = (any(params.get(key) for key in ("pre_load", "pipeline", "dp4a_pipeline"))
                 or str(params.get("iq4_schedule")).startswith("pipelined_"))
    q6_prepared = params.get("prequantize_q8_1")
    warps = (geometry.num_warps if geometry is not None else None) or (
        params.get("consumer_warps", 0) + params.get("producer_warps", 0)
        or (4 if q6_prepared else params.get("compute_num_warps"))
        or params.get("num_warps")
        or params.get("dp4a_warps")
        or 4
    )
    threads = warps * capability.warp_size
    if threads > capability.max_threads_per_block:
        return inf
    tile = params.get("dp4a_tile_n", params.get("tile_n", 1))
    floor = min(64, 24 + 4 * ceil(tile / warps) + 8 * pipelined) if dp4a else 32
    if params.get("q6_k_dp4a"):
        floor = 64 if q6_prepared and warps <= 2 else 48
    if implementation.family == "routed_bank_gate_up" and params.get("v4"):
        floor = 40
    if implementation.family == "routed_bank_down" and implementation.variant == "simt_iq4_xs_v4":
        floor = 48
    registers = ((geometry.maxnreg if geometry is not None else None)
                 or facts.get("default_maxnreg") or params.get("maxnreg")
                 or (48 if dp4a else 160 if facts.get("phased_whole_head")
                     and implementation.family == "gdn_recurrent" else 96 if facts.get("whole_head_cta") else 64))
    spill = 1 + 0.35 * max(0, floor - registers) / 8
    allocated = ceil(registers / 8) * 8
    if params.get("pre_load") and dp4a:
        shared += ceil(work.reduction / 32) * 36
    if shared > capability.max_shared_memory_bytes:
        return inf
    resident = max(1, min(max_ctas, capability.max_threads_per_sm // threads,
                          capability.max_registers_per_sm // (allocated * threads),
                          capability.max_shared_memory_bytes // shared if shared else max_ctas))
    grid = _grid(context, implementation, params, work, topology, geometry)
    capacity = sm_count * resident
    waves = ceil(grid / capacity)
    wave_efficiency = grid / (waves * capacity)
    coverage = min(1, grid * min(warps, 8) / (sm_count * 4))
    occupancy = min(1, sqrt(min(resident * warps, grid * warps / sm_count) / 12))
    active = min(grid, sm_count)
    if (facts.get("phased_whole_head") and implementation.family == "gdn_recurrent"
            or implementation.family == "routed_bank_gate_up"):
        # These grids are sized near one wave. Credit the additional
        # occupancy headroom without counting unscheduled CTA slots as read
        # or compute work for the first wave.
        wave_efficiency *= resident / min(resident, ceil(grid / sm_count))

    mem, l2, streaming = _estimate_memory_cycles(
        topology,
        work,
        tc,
        grid,
        params,
        implementation,
        requires,
        pipelined,
        q6_prepared,
        coverage,
        occupancy,
        wave_efficiency,
        spill,
        sm_count,
        warps,
        waves,
        context,
    )

    compute = _estimate_compute_cycles(
        topology,
        tc,
        amd,
        capability,
        implementation,
        hopper,
        work,
        dp4a,
        params,
        grid,
        sm_count,
        context,
        active,
        wave_efficiency,
        spill,
    )
    mem, compute = _adjust_family_cycles(
        params, mem, warps, compute, implementation, facts, topology, dp4a, tile, streaming, registers, floor, work
    )
    sync = facts.get("internal_grid_barriers", 0) + ("grid_sync" in requires) + bool(params.get("split_k"))
    phases = (
        2
        if facts.get("phased_whole_head")
        else 1
        if q6_prepared or params.get("single_owner") or implementation.variant in ("gqa_split_kv", "ordinary_split_kv")
        else 0
    )
    fusion = _fusion_credit(context, params, work, l2, topology.ordinary_launch_cycles)
    return (max(mem, compute) + 0.15 * min(mem, compute)
            + sync * topology.grid_sync_cycles + phases * 0.15 * topology.ordinary_launch_cycles - fusion)


def _estimate_memory_cycles(
    topology,
    work,
    tc,
    grid,
    params,
    implementation,
    requires,
    pipelined,
    q6_prepared,
    coverage,
    occupancy,
    wave_efficiency,
    spill,
    sm_count,
    warps,
    waves,
    context,
):
    dram = topology.dram_bandwidth_gbps * 1000 / topology.clock_mhz
    l2 = 4 * dram
    read_bytes = work.read_bytes
    if work.rows > 1 and not tc:
        read_bytes += (work.rows - 1) * work.weight_bytes
    working_set = read_bytes + work.write_bytes
    reused_activation = work.activation_bytes * (grid - 1)
    cache = (params.get("cache") or params.get("weight_cache") or params.get("cache_modifier")
             or params.get("dp4a_cache") or params.get("iq4_weight_cache") or params.get("state_load_modifier"))
    evict = (cache in (".cs", 1) or params.get("eviction_policy") == "evict_first"
             or params.get("iq4_schedule") == "pipelined_cs")
    streaming = evict or cache == ".L2::256B"
    l2_fraction = (0.85 if working_set <= topology.l2_cache_bytes / 2 and not evict
                   else 0.35 if topology.l2_cache_bytes / 2 < working_set <= topology.l2_cache_bytes else 0.0)
    if implementation.family.startswith("routed_bank") or params.get("iq4_schedule"):
        # Routed populations and layer-local streaming projections rotate
        # their weights between steps. Repeated activation reads still hit L2.
        l2_fraction = 0
    elif params.get("dp4a_pipeline"):
        l2_fraction *= 0.15

    cache_factor = 0.94 if streaming and working_set > topology.l2_cache_bytes / 4 else 1
    bandwidth = l2_fraction * l2 + (1 - l2_fraction) * dram
    efficiency = (
        0.96
        if "tma" in requires and "warp_specialize" in requires
        else 0.92
        if pipelined
        else 0.82
        if params.get("prefetch")
        or tc
        or params.get("coalesced128")
        or params.get("iq4_schedule")
        or params.get("iq4_int8_dp4a")
        or q6_prepared
        or implementation.variant == "split_n_gemv"
        else 0.55
    )
    bandwidth_factor = coverage * occupancy * efficiency * wave_efficiency
    mem = cache_factor * working_set / (bandwidth * bandwidth_factor) * spill
    if work.activation_bytes and work.activation_bytes <= topology.l2_cache_bytes:
        # Per-CTA activation reads come from L2 once the first tile has
        # populated it. Hopper also coalesces operand reads within each tile.
        mem += reused_activation / (l2 * bandwidth_factor)
    if q6_prepared:
        # Q6 applies one reduction per output row. An additional warp level
        # requires a shared-memory exchange and a CTA barrier for each tile.
        mem += ceil(grid / sm_count) * 80 * (warps.bit_length() - 1)
    if implementation.variant == "split_n_gemv":
        # Each warp issues its share of a reduction tile. Spread the fixed
        # instruction and reduction cost over the N rows owned by that CTA.
        mem += waves * ceil(work.reduction / params["block_k"]) * (32 + 4 * warps)
    if implementation.family == "paged_attention_gated_combine" and isinstance(context, MicroKernelCostContext):
        dispatch = kernel_dispatch_of(context.function)
        out = local_tensor_type(context.function.parameter_map[dispatch.outputs[0]].type)
        extent = prod(_shape(out))
        tile = params["elements_per_program"]
        mem *= ceil(extent / tile) * tile / extent
    if implementation.family == "staged_routing":
        # The single-warp tile avoids CTA-wide reductions over sorted routes.
        if implementation.variant == "warp":
            mem /= max(1, 4 / warps) * 4
        mem *= params["elements_per_program"]
    return mem, l2, streaming


def _estimate_compute_cycles(
    topology,
    tc,
    amd,
    capability,
    implementation,
    hopper,
    work,
    dp4a,
    params,
    grid,
    sm_count,
    context,
    active,
    wave_efficiency,
    spill,
):
    simt = topology.simt_fma_per_sm_cycle
    throughput = simt
    dequant = quantize = 0
    if tc:
        tensor_macs = 512 if amd else 2048 if getattr(capability, "supports_mma_v3", False) else 1024
        if implementation.family == "block_fp8" and hopper:
            tensor_macs *= 2
        throughput = tensor_macs * min(1, work.rows / 16)
    elif dp4a:
        throughput *= 4
        if not params.get("prequantize_q8_1"):
            quantize = grid * work.reduction * 3 / (sm_count * simt)
    elif implementation.contract.get("weight_encoding") or (isinstance(context, CostContext)
            and context.node.attrs.get("weight_encoding") in ("IQ4_XS", "Q5_K", "Q6_K")):
        dequant = 1.5 if params.get("iq4_schedule") == "fp32_simt" or "v4" in implementation.variant else 6
    compute = work.macs * (1 + dequant) / (active * throughput * wave_efficiency) * spill + quantize
    return compute


def _adjust_family_cycles(
    params, mem, warps, compute, implementation, facts, topology, dp4a, tile, streaming, registers, floor, work
):
    if params.get("dp4a_vector_header"):
        # Four vector lanes share each scale and minimum load. The aligned
        # header pipeline also overlaps decode with the next K block load.
        mem *= 0.55 if params.get("dp4a_tile_n", 0) >= warps else 1
        compute *= 0.8
    if implementation.family == "gdn_recurrent" and facts.get("whole_head_cta"):
        # The direct entries duplicate the input preparation and output
        # normalization across state tiles. Phased entries materialize both.
        if not facts.get("phased_whole_head"):
            compute *= 4
            # Direct kernels join state tiles inside a head through global
            # scratch, even when there is no grid-wide barrier.
            compute += 2 * topology.grid_sync_cycles
        elif warps == 1:
            # Warp-only state slices issue twice as many loads and stores for
            # their narrow value columns and share fewer contiguous sectors.
            compute *= 4
            mem *= 1.3
    if implementation.variant == "wgmma" and implementation.family in ("kda_input_projection", "partitioned_linear"):
        # A dedicated producer warpgroup reserves CTA resources in every
        # stage of the fused entry, including the unrelated SIMT stages.
        mem += topology.grid_sync_cycles
    if implementation.family == "gated_block_fp8" and dp4a:
        if warps > tile:
            # Split-K adds a CTA reduction and rereads the activation tile.
            compute *= warps / tile
            mem *= warps / tile
        if params.get("iq4_int8_dp4a"):
            compute *= 0.75
        if warps > 16:
            mem *= warps / 16
            compute *= warps / 16
    if implementation.family in ("routed_bank_gate_up", "routed_bank_down"):
        # Staging amortizes activation/header loads over the output tile.
        # Streaming weights leave cache capacity available for that staging.
        if params.get("pre_load"):
            if streaming:
                mem *= 0.86
        else:
            mem *= 1.18
        if warps > 16:
            compute *= warps / 16
            mem *= warps / 16
        if registers >= floor:
            mem *= 1 + (registers - floor) / 256
    if implementation.family == "gated_residual_inject" and warps > 4:
        penalty = (warps / 4) ** 2
        compute *= penalty
        mem *= penalty
    if implementation.family == "dense_matmul" and implementation.variant == "mma" and work.rows > 1:
        # Unpacked tiled TC loads reuse the same K tile over the local rows.
        compute *= 0.75
    return mem, compute


def choose_best_implementation(model, family, available, context):
    rank = {candidate: index for index, candidate in enumerate(model.preferences.get(family, ()))}
    workload = _workload(context, family)
    scored = []
    preferences = []
    has_prepared_q6 = any(candidate.parameters.get("prequantize_q8_1") for candidate in context.candidates)
    for candidate in context.candidates:
        if candidate.id not in available:
            continue
        impl = model.implementation(candidate.id)
        if impl is None or candidate.facts.get("explicit_only"):
            continue
        cost = score_implementation(context, impl, candidate=candidate, workload=workload)
        declaration = candidate.facts.get("launch_geometry", {})
        if (candidate.parameters.get("dp4a_vector_header") or candidate.facts.get("phased_whole_head")
                or family == "routed_bank_gate_up") and isinstance(context, CostContext):
            options = tuple(
                score_implementation(context, impl, candidate=candidate, workload=workload,
                                     geometry=LaunchGeometry(maxnreg=cap))
                for cap in declaration.get("maxnreg", ())
            )
            cost = min((cost, *options))
        if isfinite(cost):
            tier = _fidelity_tier(impl, candidate, context.candidates)
            # Hoisting the Q6 activation is the reviewed schedule for
            # encodings that provide it. Preserve the inline explicit path.
            if has_prepared_q6 and not candidate.parameters.get("prequantize_q8_1"):
                cost += 2 * _topology(context.target).ordinary_launch_cycles
            if candidate.parameters.get("prequantize_q8_1") and workload.rows == 1:
                # Paired SwiGLU Q6_K (shared_gate_up, N=512) benefits from 4-row tiles
                # to eliminate 64-CTA wave tails; wider projections stay at 8 rows.
                paired = isinstance(context, CostContext) and context.node.attrs.get("paired_swiglu", False)
                want_tile = 4 if paired else 8
                if candidate.parameters.get("tile_n") == want_tile:
                    cost *= 0.92
            if family == "gdn_recurrent" and candidate.facts.get("whole_head_cta"):
                cost *= 0.9 if candidate.facts.get("phased_whole_head") else 1
            if family == "gdn_recurrent" and impl.variant.startswith("sm120_v4_split"):
                cost -= _topology(context.target).grid_sync_cycles

            scored.append((tier, round(cost, 2), rank.get(candidate.id, inf), candidate.id))
            if candidate.id in rank:
                preferences.append((tier, rank[candidate.id], candidate.id))
    if not scored:
        return None
    tier, fastest, _, _ = min(scored)
    if family in ("staged_routing", "gdn_recurrent") and preferences:
        native = [
            entry for entry in preferences
            if model.implementation(entry[-1]).variant in ("warp", "sm120_v4_split")
        ]
        if native:
            return min(native)[-1]
    if (family in ("block_fp8", "matmul_glu", "sparse_experts_gate_up", "sparse_experts_down",
                   "partitioned_sparse_experts_down")
            and preferences and isinstance(context, CostContext)
            and (family != "block_fp8" or not context.node.attrs.get("weight_encoding"))):
        return min(preferences)[-1]
    # Keep the reviewed cooperative descriptor sequence. Their transport and
    # producer/consumer overlap are already tuned for the persistent entry.
    if (family in ("dense_matmul", "dense_matmul_glu", "qkv_parallel_linear")
            and preferences and isinstance(context, CostContext)
            and (context.node.op in ("math.packed_dense_matmul", "ftt.packed_matmul",
                                     "ftt.matmul_norm_stats")
                 or any(c.parameters.get("packed_layout") for c in context.candidates))):
        return min(preferences)[-1]
    within_tie = (score for score in scored if score[0] == tier
                  and score[1] <= fastest + abs(fastest) * 0.01)
    return min(within_tie, key=lambda score: (score[2], score[3]))[-1]


def choose_best_launch_geometry(module, node, target, base_candidate, candidates):
    """Change the implementation launch only for a material modeled gain."""
    impl = implementation_catalog_for(target).implementation(base_candidate.id)
    if impl is None:
        return "default"
    context = CostContext(module, target, node, (base_candidate,))
    workload = _workload(context, impl.family)
    default = score_implementation(context, impl, workload=workload)
    alternatives = []
    for candidate in candidates[1:]:
        geometry = LaunchGeometry.from_data(candidate.parameters["geometry"])
        if (geometry.base_candidate in (None, base_candidate.id)
                and all(value is None or node.metadata.get(key, value) == value for key, value in (
                    ("kernel_num_warps", geometry.num_warps), ("kernel_maxnreg", geometry.maxnreg),
                ))):
            cost = score_implementation(context, impl, geometry=geometry, workload=workload)
            if isfinite(cost):
                if (module.metadata.get("dense_projection_encoding") == "Q6_K"
                        and base_candidate.parameters.get("prequantize_q8_1")
                        and (geometry.num_warps, geometry.maxnreg) == (4, 64)):
                    # Two-warps at 64 registers spills in the QSA call frame.
                    return candidate.id
                alternatives.append((cost, candidate.id))
    if alternatives:
        cost, winner = min(alternatives)
        if default - cost >= 0.02 * abs(default) and cost < default:
            return winner
    return "default"
