# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose one buffer owner for kernels that launch independent CTA tasks."""

from collections import defaultdict
from dataclasses import replace
from functools import cache
from math import prod

from flagmega.ir import DType, IRModule, RefType, TensorType, TupleType, VectorType, logical_type
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.formats.block_formats import (
    get_block_format_trait,
    iq4_schedule_supports_k,
    q5_v4_geometry_supports_k,
)
from flagmega.ir.formats.quantized import supports_batched_q6_k
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.ops.math.block_scaled_matmul import is_batched_hc8_projection
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_STAGES
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    effective_execution_mesh,
    node_execution_mesh,
    with_execution_mesh,
)
from flagmega.ir.schemas.paged_attention_layout import (
    ordinary_paged_attention_domain as ordinary_paged_attention_domain,
)
from flagmega.ir.schemas.paged_attention_layout import ordinary_paged_attention_supported
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type, is_singleton_ragged_gdn
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.ir.types.dim_expr import dim_upper_bound, is_bounded_rows

_STANDALONE_MESHES = {
    "nn.swiglu_block_scaled_matmul": ExecutionMesh.dynamic(),

    # Routed kernels choose their own CTA grids and address one shared buffer per tensor.
    **dict.fromkeys(ROUTED_STAGES, ExecutionMesh.dynamic()),
}

_ATTENTION_FAMILIES = {
    "nn.dsa_paged_attention": "dsa_paged_attention",
    "nn.dsa_paged_attention_gated": "dsa_paged_attention",
    "nn.rms_norm_rope": "rms_norm_rope",
}

_ROW_TASK_FAMILIES = {
    "math.block_scaled_matmul": "block_fp8",
    "nn.gated_block_scaled_matmul": "gated_block_fp8",
    "nn.interleaved_projection": "interleaved_projection",
}
_ROW_TASK_MODES = {
    "IQ4_XS": "ggml_q8_1_fp32",
    "Q4_0X8": "ggml_q8_1",
    "Q4_K": "ggml_q8_1",
    "Q5_K": "ggml_q8_1_ds4",
    "Q6_K": "ggml_q8_1",
}


def _row_task_mode(attrs):
    """Return whether the activation form has a row-task kernel for this weight encoding."""
    encoding, mode = attrs.get("weight_encoding"), attrs.get("activation_quantization")
    return mode is not None and (mode == _ROW_TASK_MODES.get(encoding) or (encoding, mode) == ("Q4_0X8", "none"))


_PREFILL_TRANSFORM_OPS = frozenset({
    "tensors.slice", "tensors.slice_to_shape", "tensors.pad", "tensors.concat",
    "tensors.broadcast_to", "math.reduce_sum",
})


_HC_PRE_FAMILIES = {
    "nn.hc_pre_norm": "hc_pre_norm",
    "nn.hc_pre_down_gate": "hc_pre_down_gate",
    "nn.hc_pre_collapse": "hc_pre_collapse",
    "nn.hc8_up_collapse": "hc_pre_collapse",
}
_PREFILL_TASK_OPS = frozenset({
    *_HC_PRE_FAMILIES, "nn.hyper_inject",
    "nn.ple_short_conv", "nn.ple_gated_short_conv", "nn.ple_grouped_gate", "nn.ple_gate",
})
_SYMBOLIC_ROW_TASK_OPS = frozenset({
    "tensors.slice", "tensors.slice_to_shape", "tensors.concat", "tensors.broadcast_to", "nn.staged_routing",
})
_FIXED_ROW_TASK_OPS = (_SYMBOLIC_ROW_TASK_OPS - {"nn.staged_routing"}) | ELEMENTWISE_OP_NAMES | {"tensors.pad"}
_ONE_OWNER = ExecutionMesh.fixed((1,))
_DYNAMIC = ExecutionMesh.dynamic()
_HC_DYNAMIC_OPS = frozenset({"nn.hc_pre_norm", "nn.hc_pre_collapse", "nn.hc8_up_collapse"})


def _ordinary(node, *, dynamic: bool = False, axes=None):
    mesh = _DYNAMIC if dynamic else ExecutionMesh.fixed((1,), axes=axes) if axes else _ONE_OWNER
    node = with_execution_mesh(node, mesh)
    return replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"})


def _task_domain_beats_cooperative(weight_bytes, rows, tile_n, sm_waves, topology, cost_model,
                                  *, connected=False, isolated=False):
    waves = max(1, sm_waves // 2) if connected else sm_waves
    if rows < tile_n * waves and not (connected and tile_n == 2):
        return False
    bandwidth = cost_model.chip_global_read_bytes_per_cycle
    grid_sync = cost_model.grid_synchronization_cycles
    # The existing persistent region still pays its barrier after the cut.
    # Charge one additional ordinary launch and compare the two DRAM paths.
    coop_cycles = weight_bytes * 3.5 / bandwidth + grid_sync
    if connected:
        coop_cycles += grid_sync
    launch = 0 if isolated else topology.ordinary_launch_cycles
    task_cycles = weight_bytes * 1.15 / bandwidth + grid_sync + launch
    return coop_cycles > task_cycles


def _matrix_extents(value_type, *, known_rows=None):
    tensor = logical_type(value_type)
    if not isinstance(tensor, TensorType) or tensor.rank != 2 or not tensor.shape[1].is_fixed:
        return None
    rows, width = tensor.shape
    count = rows.fixed_value if rows.is_fixed else known_rows
    return (count, width.fixed_value) if type(count) is int else None


def _row_task_tile(implementation, node, rows, k):
    attrs = node.attrs
    encoding = attrs["weight_encoding"]
    if implementation.contract.get("weight_encoding") != encoding:
        return None
    params = implementation.parameters
    if encoding == "IQ4_XS":
        if not params.get("iq4_xs_dp4a") or not iq4_schedule_supports_k(params, k):
            return None
    elif encoding == "Q5_K":
        if not any(params.get(key) for key in ("q5_k_dp4a", "q5_k_dp4a_v2", "q5_k_dp4a_v3", "q5_k_dp4a_v4")):
            return None
        if params.get("q5_k_dp4a_v2") and k % 512:
            return None
        if params.get("q5_k_dp4a_v3") and k not in (512, 2048):
            return None
        if params.get("q5_k_dp4a_v4") and not q5_v4_geometry_supports_k(params, k):
            return None
    elif encoding in ("Q4_K", "Q4_0X8"):
        if not params.get("amd_q4_k_dp4a") or k % 256:
            return None
    elif encoding == "Q6_K" and params.get("amd_q6_k_dp4a"):
        if k % 256:
            return None
    elif not params.get("q6_k_dp4a") or k % 512:
        return None

    tile = params.get("dp4a_tile_n", 8)
    min_n = implementation.contract.get("min_n")
    max_n = implementation.contract.get("max_n")
    if (min_n is not None and rows < min_n) or (max_n is not None and rows > max_n):
        return None
    if rows <= tile or rows % tile:
        return None
    if node.op == "nn.interleaved_projection" and (k != 2048 or attrs["feature_shape"][-1] % tile):
        return None
    return tile


def _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed):
    activation = node.inputs[0]
    users = consumers[node.id]
    return (node.id not in exposed and activation in fixed_non_persistent_ids and bool(users)
            and all(user.id in fixed_non_persistent_ids for user in users))


def _select_row_tasks(
    node, module, implementations, topology, cost_model, sm_waves, *, connected=False, isolated=False
):
    if node.metadata.get("kernel_program_kind") not in (None, "ordinary"):
        return False
    attrs = node.attrs
    encoding = attrs.get("weight_encoding")
    trait = get_block_format_trait(encoding)
    if (trait is None or not _row_task_mode(attrs)
            or (attrs.get("weight_block_n"), attrs.get("weight_block_k")) != (1, trait.superblock_k)):
        return False
    activation, weight = (module.node_map[value].type for value in node.inputs[:2])
    activation_shape = _matrix_extents(activation, known_rows=(1 if is_exact_single_token(module) else None))
    weight_shape = _matrix_extents(weight)
    if activation_shape is None or weight_shape is None or logical_type(weight).dtype != DType.UINT8:
        return False
    tokens, k = activation_shape
    rows, row_bytes = weight_shape
    if tokens != 1 or k < 256 or k % 256 or not trait.supports_shape(rows, k) or row_bytes != trait.row_bytes(k):
        return False
    tiles = (tile for impl in implementations if (tile := _row_task_tile(impl, node, rows, k)) is not None)
    if not connected:
        tiles = (tile for tile in tiles if tile >= 4)
    return any(_task_domain_beats_cooperative(rows * row_bytes, rows, tile, sm_waves, topology, cost_model,
                                              connected=connected, isolated=isolated) for tile in tiles)


_QSA_EPILOGUES = ELEMENTWISE_OP_NAMES | {
    "nn.norm_stats",
    "nn.norm_apply",
    "nn.rope",
    "ftt.vectorized_rope",
    "tensors.reshape",
    "tensors.cast",
    "tensors.pack",
    "tensors.unpack",
    "tensors.bitcast",
    "builtin.get_item",
    "builtin.tuple",
}


def _scalar_elements(value):
    value = logical_type(value)
    if isinstance(value, TupleType):
        return sum(_scalar_elements(field) for field in value.fields)
    if not isinstance(value, TensorType) or any(not dim.is_fixed for dim in value.shape):
        return float("inf")
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    return lanes * prod(dim.fixed_value for dim in value.shape)


def _qsa_domains(module, row_impls, catalog):
    """Find short projection tails ending at the indexer or its attention cache."""
    if not any(impl.facts.get("phased_qsa") for impl in catalog.find("qsa_indexer")):
        return set()
    by_id = module.node_map
    supported_updates = any(impl.variant == "decode_local" for impl in catalog.find("update_paged_attention_kv_cache"))
    ordinary = set()
    row_tiles = tuple(impl for impl in row_impls["math.block_scaled_matmul"]
                      if (impl.parameters.get("dp4a_tile_n"), impl.parameters.get("dp4a_warps")) == (4, 4)
                      and (impl.parameters.get("iq4_schedule") or impl.parameters.get("q5_k_dp4a_v4")))

    def open_domain(node):
        return (node.metadata.get("execution_mesh") is None
                and node.metadata.get("kernel_program_kind") in (None, "ordinary"))

    def projection_tail(node_id):
        node = by_id[node_id]
        if not open_domain(node):
            return set()
        if node.op == "math.matmul" and node.attrs.get("round_product"):
            return {node_id}
        if node.op == "math.block_scaled_matmul":
            x, w = (module.node_map[value].type for value in node.inputs[:2])
            x_shape, w_shape = _matrix_extents(x), _matrix_extents(w)
            if (
                x_shape is not None
                and w_shape is not None
                and x_shape[0] == 1
                and logical_type(x).dtype == DType.FLOAT32
                and logical_type(w).dtype == DType.UINT8
                and node.attrs.get("activation_quantization") == _ROW_TASK_MODES.get(node.attrs.get("weight_encoding"))
                and any(_row_task_tile(impl, node, w_shape[0], x_shape[1]) for impl in row_tiles)
            ):
                return {node_id}
        if node.op in _QSA_EPILOGUES and _scalar_elements(node.type) <= 1024:
            sources = set().union(*(projection_tail(value) for value in node.inputs))
            if sources:
                return sources | {node_id}
        return set()

    def add_cache_updates(value):
        node = by_id[value]
        while (supported_updates and node.op == "nn.update_paged_attention_kv_cache"
               and open_domain(node) and _scalar_elements(by_id[node.inputs[0]].type) <= 1024):
            slots = logical_type(by_id[node.inputs[0]].type)
            token_extent = slots.shape[node.attrs["layout"].index("seq")]
            if not token_extent.is_fixed or token_extent.fixed_value != 1:
                break
            ordinary.add(node.id)
            ordinary.update(projection_tail(node.inputs[0]))
            node = by_id[node.inputs[1]]

    for node in module.nodes:
        if node.op == "nn.qsa_indexer" and open_domain(node):
            ordinary.add(node.id)
            ordinary.update(projection_tail(node.inputs[0]))
            add_cache_updates(node.inputs[1])
    for node in module.nodes:
        if node.op in {"nn.dsa_paged_attention", "nn.dsa_paged_attention_gated"} and node.inputs[1] in ordinary:
            add_cache_updates(node.inputs[2])
    return ordinary



_ORDINARY_DECODE_DTYPES = frozenset({DType.BFLOAT16, DType.FLOAT16})
_DENSE_TASK_FAMILIES = {"math.matmul": "dense_matmul", "nn.dense_matmul_glu": "dense_matmul_glu"}
_LOCAL_FAMILIES = {
    "nn.paged_attention": "paged_attention_split",
    "nn.greedy_sample": "greedy_sample",
    "nn.rms_norm": "rms_norm",
    "nn.update_paged_attention_kv_cache": "update_paged_attention_kv_cache",
    "nn.update_paged_attention_kv_cache_pair": "update_paged_attention_kv_cache_pair",
}


def _zero_barrier(impl):
    return not impl.facts.get("internal_grid_barriers") and not {"grid_sync", "cooperative_grid"}.intersection(
        impl.requires
    )


def _dense_task_legal(node, module, implementations):
    if node.op not in _DENSE_TASK_FAMILIES or node.attrs.get("transpose_a") or node.attrs.get("round_product"):
        return False
    if node.attrs.get("reduction_order", "relaxed") != "relaxed":
        return False
    lhs, rhs, result = (logical_type(value) for value in (
        *(module.node_map[operand].type for operand in node.inputs[:2]), node.type))
    transpose_b = node.op != "math.matmul" or node.attrs.get("transpose_b", False)
    return _dense_task_geometry_legal(lhs, rhs, result, transpose_b, (1 if is_exact_single_token(module) else None),
                                      implementations)


def _dense_task_geometry_legal(lhs, rhs, result, transpose_b, tokens, implementations, *, logical_kn=False):
    dtypes = _ORDINARY_DECODE_DTYPES | {DType.FLOAT32}
    if (not all(isinstance(value, TensorType) and value.dtype in dtypes for value in (lhs, rhs, result))
            or lhs.dtype != rhs.dtype or result.dtype not in (lhs.dtype, DType.FLOAT32)):
        return False
    source = _matrix_extents(lhs, known_rows=tokens)
    weight = _matrix_extents(rhs)
    output = _matrix_extents(result, known_rows=tokens)
    if weight is None:
        return False
    n, k = weight if transpose_b and not logical_kn else weight[::-1]
    if source != (1, k) or output != (1, n):
        return False
    if lhs.dtype == DType.FLOAT32 and (n < 16 or k < 256):
        return False
    return k >= 64 and any(
        _zero_barrier(impl)
        and impl.contract.get("transpose_b", transpose_b) == transpose_b
        and impl.contract.get("required_input_dtype", lhs.dtype.value) == lhs.dtype.value
        and impl.contract.get("required_output_dtype", result.dtype.value) == result.dtype.value
        and (not impl.contract.get("requires_full_reduction_tiles") or k % impl.parameters["block_k"] == 0)
        and n >= impl.parameters["tile_n"]
        for impl in implementations
    )


def _is_transposed_qkv_weight(weight):
    return weight.op == "tensors.permute" and tuple(weight.attrs["axes"]) == (1, 0)


def _qkv_tasks_legal(node, module, implementations):
    lhs, *weights = (module.node_map[value] for value in node.inputs[:4])
    lhs_type = logical_type(lhs.type)
    if (lhs_type.dtype not in _ORDINARY_DECODE_DTYPES
            or node.attrs.get("reduction_order", "relaxed") != "relaxed"
            or node.attrs.get("native_compute_profile", "f32") != "f32"
            or any(module.node_map[value].op != "builtin.none" for value in node.inputs[4:])):
        return False
    return all(
        _dense_task_geometry_legal(
            lhs_type, logical_type(weight.type), logical_type(result),
            weight.op == "builtin.weight" or _is_transposed_qkv_weight(weight),
            (1 if is_exact_single_token(module) else None), implementations, logical_kn=True,
        )
        for weight, result in zip(weights, logical_type(node.type).fields, strict=True)
    )


def supports_ordinary_dense_decode(module, target):
    """Require a legal zero-barrier implementation across the decode graph."""
    placements = getattr(getattr(target, "options", None), "placements", ())
    if (not placements or any(placement.physical_level_size("c") * placement.physical_level_size("d") != 1
                              for placement in placements)
            or not is_exact_single_token(module)
            or module.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    catalog = target.implementation_catalog()
    if catalog is None:
        return False
    capability = target.capability
    blocked_ops = {"math.block_scaled_matmul", "nn.gdn_recurrent_core", "nn.kda_recurrent_core",
                   "nn.gated_delta_state_step", "nn.dsa_paged_attention", "nn.dsa_paged_attention_gated"}
    local = {
        op: tuple(impl for impl in catalog.find(family)
                  if _zero_barrier(impl) and capability.supports(impl.requires))
        for op, family in _LOCAL_FAMILIES.items()
    }
    dense = {
        op: tuple(impl for impl in catalog.find(family, input_kind="logical", supports_task_launch_recipe=True)
                  if capability.supports(impl.requires))
        for op, family in _DENSE_TASK_FAMILIES.items()
    }
    # A single layer embedded in somebody else's decode entry does not
    # own the step-level graph or the final synchronization boundary.
    if (
        (not any((node.op == 'nn.greedy_sample' or node.op == 'nn.embedding' for node in module.nodes)))
        and (module.metadata.get('scope') != 'text-decoder')
    ):
        return False
    if module.metadata.get("layer") is not None:
        return False
    low_precision = False
    for node in module.nodes:
        if node.op in blocked_ops:
            return False
        if (node.op.startswith(("math.", "nn.", "ftt.", "tensors."))
                and node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
            return False
        if node.op in dense:
            if effective_execution_mesh(module, node) is not None or not _dense_task_legal(
                node, module, dense[node.op]
            ):
                return False
            low_precision |= logical_type(module.node_map[node.inputs[0]].type).dtype in _ORDINARY_DECODE_DTYPES
        elif node.op in local:
            if not local[node.op] or (
                node.op == "nn.paged_attention" and not ordinary_paged_attention_supported(node, module)
            ):
                return False
        elif node.op == "nn.qkv_parallel_linear":
            if effective_execution_mesh(module, node) is not None or not _qkv_tasks_legal(
                node, module, dense["math.matmul"]
            ):
                return False
            low_precision = True
    return low_precision


def _decode_launch_count(compute):
    return sum(3 if node.op == "nn.qkv_parallel_linear" else
               2 if node.op in ("nn.paged_attention", "nn.greedy_sample") else 1 for node in compute)


def _packable_bf16_weights(node, module, n_lane, k_lane):
    if node.op == "nn.qkv_parallel_linear":
        weights, transpose_b = node.inputs[1:4], False
    elif node.op == "nn.dense_matmul_glu":
        weights, transpose_b = node.inputs[1:3], True
    elif node.op == "math.matmul":
        weights, transpose_b = node.inputs[1:2], node.attrs.get("transpose_b", False)
    else:
        return
    for value in weights:
        tensor = logical_type(module.node_map[value].type)
        shape = _matrix_extents(tensor)
        if shape is None or tensor.dtype != DType.BFLOAT16:
            continue
        n, k = shape if transpose_b else shape[::-1]
        if n % n_lane == 0 and k % k_lane == 0:
            yield value, n * k * DType.BFLOAT16.itemsize


def _decode_step_work(module, sm_count, *, tma_packing):
    """Account for each reachable function body at its actual call sites."""
    functions = module.function_map
    bodies = {name: function_nodes(module, function) for name, function in functions.items()}

    def constant_backed(value, bindings):
        node = module.node_map[value]
        while node.op in ("tensors.permute", "tensors.reshape"):
            node = module.node_map[node.inputs[0]]
        return node.id in bindings or node.op in {"builtin.weight", "builtin.const_asset"}

    @cache
    def invocation(name, bindings):
        barriers, launches, tail_bytes, weights = local_work[name]
        packed_bytes = sum(size for value, size in weights if constant_backed(value, bindings))
        for call in calls[name]:
            callee = functions[call.attrs["callee"]]
            callee_bindings = frozenset(
                parameter for parameter, argument in zip(callee.parameters, call.inputs, strict=True)
                if tma_packing and constant_backed(argument, bindings)
            )
            child_barriers, child_launches, child_tail, child_packed = invocation(callee.name, callee_bindings)
            barriers += child_barriers
            launches += child_launches
            tail_bytes += child_tail
            packed_bytes += child_packed
        return barriers, launches, tail_bytes, packed_bytes

    calls = {name: tuple(node for node in body if node.op == "builtin.call") for name, body in bodies.items()}
    local_work = {
        name: _decode_function_work(module, body, sm_count, tma_packing)
        for name, body in bodies.items()
    }
    return invocation(module.entry, frozenset())


def _decode_function_work(module, body, sm_count, tma_packing):
    compute = tuple(node for node in body if node.op.startswith(("math.", "nn.", "ftt.")))
    work = {node.id for node in compute}
    barriers = sum(any(operand in work for operand in node.inputs) for node in compute)
    # Count fused operators once. Only split the ordinary launch estimate
    # for operators that expand into separate tasks or phases.
    tail_bytes = sum(
        (-shape[0] % sm_count)
        * shape[1] * logical_type(module.node_map[node.inputs[1]].type).dtype.itemsize
        for node in compute if node.op in _DENSE_TASK_FAMILIES
        and (shape := _matrix_extents(module.node_map[node.inputs[1]].type)) is not None
    )
    weights = ()
    if tma_packing:
        weights = tuple(weight for node in compute for weight in _packable_bf16_weights(node, module, *tma_packing))
    return barriers, _decode_launch_count(compute), tail_bytes, weights


def ordinary_decode_is_profitable(module, target):
    topology = getattr(target.machine, "topology", None)
    costs = target.distributed_operation_cost_model()
    if topology is None or costs is None or costs.grid_synchronization_cycles <= 0:
        return False
    if target.options.placements[0].physical_level_size("b") == 1:
        return True
    tma_packing = None
    vector_bytes = target.options.packing_vector_bytes
    if (target.capability.supports_tma and target.capability.supports_mma_v3
            and vector_bytes % DType.BFLOAT16.itemsize == 0):
        n_lane = vector_bytes // DType.BFLOAT16.itemsize
        tma_packing = (n_lane, n_lane * target.options.packing_k_pack)
    barriers, launches, tail_bytes, packable_bf16_weight_bytes = _decode_step_work(
        module, topology.sm_count, tma_packing=tma_packing,
    )
    cooperative = barriers * costs.grid_synchronization_cycles
    ordinary = (launches * 0.15 * topology.ordinary_launch_cycles
                + tail_bytes / costs.chip_global_read_bytes_per_cycle)
    if any(function.attrs.get("reusable") is True for function in module.functions):
        compute = (node for node in module.nodes if node.op.startswith(("math.", "nn.", "ftt.")))
        ordinary += _decode_launch_count(compute) * topology.ordinary_launch_cycles
    if packable_bf16_weight_bytes:
        # A graph amortizes host submission. Each ordinary GPU launch still
        # drains its waves, and it streams weights without Hopper's packed
        # descriptor pipeline.
        ordinary += (
            0.22 * packable_bf16_weight_bytes / costs.chip_global_read_bytes_per_cycle
            + launches * 0.8 * topology.ordinary_launch_cycles
        )
    return ordinary < cooperative


def prepare_ordinary_decode(module, target):
    """Apply the target's execution-domain policy before vectorization."""
    policy = getattr(target, "execution_domain_policy", None)
    return module if policy is None else policy.prepare_ordinary_decode_graph(module)


def lower_ordinary_decode(module, *, admit):
    """Normalize an ordinary decode graph after the target admits its domain."""
    if (module.metadata.get("single_gpu_ordinary_decode")
            and (module.metadata.get("kernel_program_kind") not in (None, "ordinary")
                 or any(node.op == "nn.paged_attention" and not ordinary_paged_attention_supported(node, module)
                        for node in module.nodes))):
        metadata = dict(module.metadata)
        metadata.pop("single_gpu_ordinary_decode")
        return replace(module, metadata=metadata)
    if module.metadata.get("single_gpu_ordinary_decode") or not admit(module):
        return module

    from flagmega.rules import DataflowRewriter, RewriteResult, RewriteRule
    from flagmega.rules.neutral.helpers.utility import make_node

    def split_qkv(source, current):
        lhs, *weights = (current.node_map[value] for value in source.inputs[:4])
        lhs_dtype = logical_type(lhs.type).dtype
        output_dtype = DType(source.attrs["output_data_type"])
        nodes, outputs = [], []
        for role, weight in zip(("q", "k", "v"), weights, strict=True):
            prefix = f"{source.id}.{role}"
            transpose_b = _is_transposed_qkv_weight(weight)
            if transpose_b:
                weight = current.node_map[weight.inputs[0]]
            elif weight.op == "builtin.weight":
                weight = make_node("tensors.permute", f"{prefix}.weight", (weight,), {"axes": (1, 0)}, {})
                nodes.append(weight)
                transpose_b = True
            result = make_node("math.matmul", prefix, (lhs, weight), {
                "transpose_b": transpose_b, "output_data_type": lhs_dtype,
            }, {})
            result = _ordinary(result, dynamic=True)
            nodes.append(result)
            if output_dtype != lhs_dtype:
                result = make_node(
                    "tensors.cast", f"{prefix}.cast", (result,), {"dtype": output_dtype}, result.metadata,
                )
                nodes.append(result)
            outputs.append(result)
        return RewriteResult(make_node("builtin.tuple", source.id, outputs, {}, source.metadata), tuple(nodes))

    rule = RewriteRule("SplitOrdinaryQKV", lambda node, _module: node.op == "nn.qkv_parallel_linear",
                       split_qkv, root_ops=("nn.qkv_parallel_linear",))
    module = DataflowRewriter((rule,)).rewrite(module)
    nodes = tuple(
        _ordinary(node, dynamic=True) if node.op in _DENSE_TASK_FAMILIES and node_execution_mesh(node) is None else node
        for node in module.nodes
    )
    metadata = {**module.metadata, "single_gpu_ordinary_decode": True}
    return replace(module, nodes=nodes, metadata=metadata)


def _ple_domains(module):
    """Follow the small PLE branches without crossing into the model backbone."""
    seeds = {"nn.ple_grouped_gate", "nn.ple_gated_norm", "nn.ple_short_conv", "nn.ple_gated_short_conv"}
    preludes = _QSA_EPILOGUES | {"nn.rms_norm", "tensors.slice"}
    by_id = module.node_map
    found = set()

    def visit(node):
        if node.id in found:
            return
        if node.op not in seeds and (node.op not in preludes or not node.effect.is_pure
                                    or _scalar_elements(node.type) > 16384):
            return
        found.add(node.id)
        for value in node.inputs:
            visit(by_id[value])

    for node in module.nodes:
        if node.op in seeds:
            visit(node)
    return found

def _ragged_task_domain(node, module):
    if node.op in {"nn.paged_attention", "nn.update_paged_attention_kv_cache",
                   "nn.update_paged_attention_kv_cache_pair"}:
        return is_ragged_paged_type(module.node_map[node.inputs[1]].type)
    if node.op == "nn.rotary_embedding":
        return not isinstance(module.node_map[node.inputs[1]].type, RefType)
    if node.op in {"nn.gdn_convolution", "nn.gdn_recurrent_core"}:
        convolution = node.op == "nn.gdn_convolution"
        state = module.node_map[node.inputs[int(convolution)]].type
        tokens = logical_type(module.node_map[node.inputs[int(not convolution)]].type).shape[0]
        return is_ragged_gdn_type(state) and not (
            len(node.inputs) == (3 if convolution else 9)
            and not module.metadata.get("pinned_readonly") and is_singleton_ragged_gdn(state, tokens)
        )
    if node.op == "tensors.gather":
        value, indices = (logical_type(module.node_map[arg].type) for arg in node.inputs)
        return value.rank > 1 and indices.rank == 1
    return False


def _prefill_task_domain(node, module, *, verify=False):
    from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, verify_reduction_rows

    if (node_execution_mesh(node) is not None
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    if verify and node.op == "nn.staged_routing":
        shape = logical_type(module.node_map[node.inputs[0]].type).shape
        return len(shape) == 2 and is_bounded_rows(shape[0], max_rows=MAX_SMALL_T) and shape[1].is_fixed
    if verify and node.op in ("math.reduce_sum", "nn.norm_stats", "nn.norm_apply"):
        return verify_reduction_rows(node, module.node_map[node.inputs[0]].type) is not None
    if verify and node.op in _FIXED_ROW_TASK_OPS:
        result = logical_type(node.type)
        if (isinstance(result, TensorType) and result.shape
                and is_bounded_rows(result.shape[0], max_rows=MAX_SMALL_T)
                and all(dim.is_fixed for dim in result.shape[1:])):
            return prod(dim.maximum for dim in result.shape) * getattr(result.dtype, "lane_count", 1) >= 2048
    if node.op in ("nn.rms_norm_rope", "nn.fp32_router_logits"):
        rows = logical_type(module.node_map[node.inputs[0]].type).shape[0]
        upper = dim_upper_bound(rows)
        return upper is not None and rows.value != 1 and is_bounded_rows(rows)
    if node.op in _PREFILL_TASK_OPS:
        rows = logical_type(module.node_map[node.inputs[0]].type).shape[0]
        return is_bounded_rows(rows, min_rows=1 if verify else 2)
    if node.op in _SYMBOLIC_ROW_TASK_OPS:
        value = module.node_map[node.inputs[0]] if node.op == "nn.staged_routing" else node
        shape = logical_type(value.type).shape
        if not shape or shape[0].is_fixed or not is_bounded_rows(shape[0], min_rows=1 if verify else 2):
            return False
        return shape[0].maximum is not None and all(dim.is_fixed for dim in shape[1:])
    return is_batched_hc8_projection(node, module)


def _is_amd_prefill_task(node, module: IRModule, head_tasks: bool) -> bool:
    if node.metadata.get("kernel_program_kind") not in (None, "ordinary") or node_execution_mesh(node) is not None:
        return False
    tokens_per_call = module.metadata.get("tokens_per_call")
    if node.op in ("math.block_scaled_matmul", "nn.routed_bank_gate_up", "nn.routed_bank_down"):
        return node.attrs.get("activation_quantization") == "fp16_operands"
    if node.op == "nn.group_routes":
        return True
    if node.op in (
        "nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse", "nn.hc_up_collapse_rows",
        "nn.hc_inject_norm_rows", "nn.hc_inject_routed_rows", "nn.query_norm_rope_rows",
        "nn.gated_attention_rows", "nn.gate_dot_rows",
    ):
        value = module.node_map[node.inputs[0]].type
        return (isinstance(value, TensorType) and value.shape[0].is_fixed and value.shape[0].fixed_value >= 16
                and value.shape[0].fixed_value == tokens_per_call)
    if node.op == "nn.dsa_paged_attention":
        if module.metadata.get("floating_point_contract") == "strict":
            return False
        query = module.node_map[node.inputs[0]].type
        state = module.node_map[node.inputs[2]].type
        cache = (
            logical_type(next(value for _, value in state.fields))
            if hasattr(state, "fields") and not hasattr(state, "shape")
            else logical_type(state)
        )
        return (
            isinstance(query, TensorType)
            and isinstance(cache, TensorType)
            and getattr(cache.dtype, "elem_type", cache.dtype) == DType.FLOAT16
            and query.rank == 3
            and query.shape[0].is_fixed
            and query.shape[0].fixed_value >= 16
            and query.shape[0].fixed_value == tokens_per_call
            and query.shape[-1].is_fixed
            and (query.shape[-1].fixed_value * getattr(query.dtype, "lane_count", 1)) % 32 == 0
        )
    if node.op == "math.matmul":
        from flagmega.ir.formats.split_product import split_wmma_shape

        return head_tasks and split_wmma_shape(node, module) is not None
    if node.op == "nn.gdn_convolution":
        output = node.type.fields[0]
        return (head_tasks and not node.attrs.get("token_states") and not node.attrs["round_products"]
                and not node.attrs["round_before_activation"] and output.rank == 2 and output.shape[0].is_fixed
                and output.shape[1].is_fixed and output.shape[1].fixed_value % 256 == 0
                and output.shape[0].fixed_value >= 16)
    if node.op == "nn.gdn_recurrent_core":
        output = logical_type(node.type.fields[0])
        attrs = node.attrs
        return (
            isinstance(output, TensorType)
            and output.rank == 2
            and output.dtype == DType.FLOAT32
            and output.shape[0].is_fixed
            and output.shape[0].fixed_value >= 16
            and bool(attrs.get("preprojected_gates"))
            and not attrs.get("deferred_updates")
            and attrs.get("b_weight_encoding") is None
            and attrs.get("a_weight_encoding") is None
            and int(attrs.get("key_head_dim", 0)) == 128
            and int(attrs.get("value_head_dim", 0)) == 128
        )
    if node.op == "nn.rms_norm":
        value = module.node_map[node.inputs[0]].type
        return (isinstance(value, TensorType) and value.rank >= 2 and all(d.is_fixed for d in value.shape)
                and (head_tasks or value.shape[-1].fixed_value * getattr(value.dtype, "lane_count", 1) >= 1024)
                and value.shape[0].fixed_value == tokens_per_call)
    if node.op in ("nn.norm_stats", "nn.norm_apply"):
        value = module.node_map[node.inputs[0]].type
        if not isinstance(value, TensorType):
            return False
        axis = int(node.attrs["axis"]) % value.rank
        width = prod(d.fixed_value for d in value.shape[axis:]) * getattr(value.dtype, "lane_count", 1)
        if any(not d.is_fixed for d in value.shape) or (width < 1024 and not head_tasks):
            return False
    if node.op in ("nn.rope", "ftt.vectorized_rope", "nn.hyper_inject"):
        value = module.node_map[node.inputs[0]].type
        return (head_tasks and isinstance(value, TensorType) and value.shape[0].is_fixed
                and value.shape[0].fixed_value >= 16 and value.shape[0].fixed_value == tokens_per_call)
    if node.op in ("nn.staged_routing", "nn.norm_stats", "nn.norm_apply"):
        value = module.node_map[node.inputs[0]].type
        return (isinstance(value, TensorType) and value.rank >= 2 and value.shape[0].is_fixed
                and value.shape[0].fixed_value >= 16 and value.shape[0].fixed_value == tokens_per_call)
    if (node.op in (*ELEMENTWISE_OP_NAMES, *_PREFILL_TRANSFORM_OPS)
            and isinstance(node.type, TensorType) and node.type.rank >= 2):
        rows = node.type.shape[0]
        return rows.is_fixed and rows.fixed_value >= 16 and rows.fixed_value == tokens_per_call
    return False


def _mark_amd_prefill_tasks(module: IRModule, target) -> IRModule:
    if getattr(target, "codegen_architecture", None) != "gfx1151":
        return module
    tiles = tuple(
        _ordinary(node, dynamic=True) if _is_amd_prefill_task(node, module, True) else node
        for node in module.nodes
    )
    return replace(module, nodes=tiles) if tiles != module.nodes else module


def _topology_free_prefill(module, catalog):
    if catalog is None:
        return module
    # Independent prefill tasks do not require an SM count or a wave
    # estimate. Keep topology-dependent decisions unchanged.
    prefill = {impl.contract["prefill_op"]: impl for impl in catalog.implementations
               if impl.facts.get("independent_prefill")}
    if not prefill:
        return module
    return replace(module, nodes=tuple(
        _ordinary(node, dynamic=True)
        if (node.op in prefill and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") is None
            and prefill[node.op].prefill_task_work(node, module) is not None) else node
        for node in module.nodes
    ))


def _annotate_standalone_tasks(module, prefill, batched_q6_k, prefill_tasks, verify_tiles):
    def standalone(node):
        if prefill_tasks and _prefill_task_domain(node, module, verify=verify_tiles):
            return _ordinary(node, dynamic=True)
        impl = prefill.get(node.op)
        is_dynamic = (
            (impl is not None and impl.prefill_task_work(node, module) is not None)
            or (batched_q6_k and node.op == "math.block_scaled_matmul" and supports_batched_q6_k(
                logical_type(module.node_map[node.inputs[0]].type), logical_type(node.type), node.attrs))
            or _ragged_task_domain(node, module)
        )
        mesh = _DYNAMIC if is_dynamic else _STANDALONE_MESHES.get(node.op)
        if node.op == "nn.gated_residual_inject":
            tokens = logical_type(node.type).shape[0]
            mesh = _ONE_OWNER if tokens.is_fixed and tokens.fixed_value == 1 else _DYNAMIC
        if (
            mesh is None
            or node_execution_mesh(node) is not None
            or node.metadata.get("kernel_program_kind") is not None
        ):
            return node
        return with_execution_mesh(replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"}), mesh)

    annotated = tuple(map(standalone, module.nodes))
    return replace(module, nodes=annotated) if annotated != module.nodes else module


def _ordinary_hc_nodes(module: IRModule, catalog, cost_model):
    hc_ops = {op for op, family in _HC_PRE_FAMILIES.items()
              if any(not impl.facts.get("internal_grid_barriers") and "grid_sync" not in impl.requires
                     for impl in catalog.find(family))}
    return {
        node.id: _ordinary(node, dynamic=node.op in _HC_DYNAMIC_OPS) for node in module.nodes
        if node.op in hc_ops and cost_model.grid_synchronization_cycles > 0
        and node.metadata.get("execution_mesh") is None
        and node.metadata.get("kernel_program_kind") in (None, "ordinary")
        and (_matrix_extents(module.node_map[node.inputs[0]].type,
                             known_rows=(1 if is_exact_single_token(module) else None)) or (None,))[0] == 1
    }


def apply_independent_task_domains(module: IRModule, target) -> IRModule:
    if module.metadata.get("kernel_program_kind") not in (None, "ordinary"):
        return module
    module = _mark_amd_prefill_tasks(module, target)
    topology = getattr(getattr(target, "machine", None), "topology", None)
    cost = getattr(target, "distributed_operation_cost_model", None)
    lookup = getattr(target, "implementation_catalog", None)
    catalog = None if lookup is None else lookup()
    if topology is None:
        return _topology_free_prefill(module, catalog)
    if cost is None or catalog is None:
        return module
    cost_model = cost()
    if cost_model is None:
        return module
    row_impls = {op: catalog.find(family) for op, family in _ROW_TASK_FAMILIES.items()}
    task_gemv_impls = catalog.find("dense_matmul", input_kind="logical", supports_task_launch_recipe=True)
    single_owner_argmax = any(impl.contract.get("single_owner") is True and _zero_barrier(impl)
                              for impl in catalog.find("greedy_sample", tie_break="lowest_index"))
    dense_decode = module.metadata.get("single_gpu_ordinary_decode") is True
    ple_ordinary = _ple_domains(module)
    routing_tiles = tuple(impl.parameters["elements_per_program"]
                          for impl in catalog.find("staged_routing", indexing="local"))
    prefill = {impl.contract["prefill_op"]: impl for impl in catalog.implementations
               if impl.facts.get("independent_prefill")}
    qsa_ordinary = _qsa_domains(module, row_impls, catalog)
    warp_gemv = any(impl.variant == "warp_gemv" for impl in catalog.find("dense_matmul"))
    whole_heads = tuple(impl for impl in catalog.find("gdn_recurrent") if impl.facts.get("whole_head_cta") is True)
    attention_impls = {op: catalog.find(family, mode="decode") for op, family in _ATTENTION_FAMILIES.items()}
    placements = getattr(getattr(target, "options", None), "placements", ())
    owners = max((prod(placement.hierarchy) for placement in placements), default=topology.sm_count)
    sm_waves = min(topology.sm_count, owners)

    ordinary = _ordinary_hc_nodes(module, catalog, cost_model)
    batched_q6_k = any(impl.variant == "prefill_mma" for impl in row_impls["math.block_scaled_matmul"])
    prefill_tasks = bool(catalog.find("block_fp8", batched_hc8=True))

    verify_tiles = (getattr(target, "codegen_architecture", None) == "sm120"
                    and module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE)
    module = _annotate_standalone_tasks(module, prefill, batched_q6_k, prefill_tasks, verify_tiles)
    fixed_non_persistent_ids = {
        node.id for node in module.nodes
        if (mesh := node_execution_mesh(node)) is not None
        and node.metadata.get("kernel_program_kind") in (None, "ordinary")
        and mesh.fixed_size in (None, 1)
        and not node.op.startswith("builtin.")
    }
    exposed = {value for function in module.functions for value in (*function.parameters, *function.outputs)}
    consumers = defaultdict(list)
    for node in module.nodes:
        for operand in node.inputs:
            consumers[operand].append(node)

    def is_ordinary_hc(node):
        node = ordinary.get(node.id, node)
        return (node.op in _HC_PRE_FAMILIES and node_execution_mesh(node) in (_ONE_OWNER, _DYNAMIC)
                and node.metadata.get("kernel_program_kind") == "ordinary")

    adjacent_ordinary = _adjacent_hc_domain_predicate(module, is_ordinary_hc, consumers)

    def dense_gemv(node):
        if node.op != "math.matmul" or not _dense_task_legal(node, module, task_gemv_impls):
            return False
        lhs = logical_type(module.node_map[node.inputs[0]].type)
        return (lhs.dtype == DType.FLOAT32 or dense_decode
                or _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed))

    def single_row_routing(node):
        if node.op != "nn.staged_routing":
            return False
        logits = logical_type(module.node_map[node.inputs[0]].type)
        if (not isinstance(logits, TensorType) or logits.rank < 2
                or any(not dim.is_fixed for dim in logits.shape)):
            return False
        *rows, extent = (dim.fixed_value for dim in logits.shape)
        return prod(rows) == 1 and any(tile >= extent for tile in routing_tiles)

    assign = _independent_task_assignment(
        ordinary,
        dense_decode,
        ple_ordinary,
        qsa_ordinary,
        warp_gemv,
        cost_model,
        dense_gemv,
        single_row_routing,
        module,
        whole_heads,
        attention_impls,
        row_impls,
        adjacent_ordinary,
        fixed_non_persistent_ids,
        consumers,
        exposed,
        topology,
        sm_waves,
    )

    nodes = tuple(map(assign, module.nodes))
    if (single_owner_argmax and cost_model.grid_synchronization_cycles > 0
            and (ordinary or fixed_non_persistent_ids or qsa_ordinary
                 or any(node.metadata.get("kernel_program_kind") == "ordinary" for node in nodes))):
        nodes = tuple(
            _ordinary(node) if node.op == "nn.greedy_sample" and node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and (_matrix_extents(module.node_map[node.inputs[0]].type) or (None,))[0] == 1
            else node for node in nodes
        )
    return replace(module, nodes=nodes) if nodes != module.nodes else module


def _adjacent_hc_domain_predicate(module, is_ordinary_hc, consumers):
    def adjacent_ordinary(node):
        # The Q5 row-task implementations require scalar FP32 destinations.
        # A packed projection still uses the existing cooperative crossover.
        if node.attrs.get("weight_encoding") == "Q5_K" and logical_type(node.type).dtype != DType.FLOAT32:
            return False
        source = module.node_map[node.inputs[0]]
        if source.op == "builtin.get_item":
            source = module.node_map[source.inputs[0]]
        return is_ordinary_hc(source) or any(map(is_ordinary_hc, consumers[node.id]))
    return adjacent_ordinary


def _independent_task_assignment(
    ordinary,
    dense_decode,
    ple_ordinary,
    qsa_ordinary,
    warp_gemv,
    cost_model,
    dense_gemv,
    single_row_routing,
    module,
    whole_heads,
    attention_impls,
    row_impls,
    adjacent_ordinary,
    fixed_non_persistent_ids,
    consumers,
    exposed,
    topology,
    sm_waves,
):
    int8_projection = any(impl.parameters.get("int8_chunk_k") for impl in row_impls["math.block_scaled_matmul"])

    def assign(node):
        if node.id in ordinary:
            return ordinary[node.id]
        if node.metadata.get("execution_mesh") is not None or node.metadata.get("kernel_program_kind") not in (
            None,
            "ordinary",
        ):
            return node
        if dense_decode and node.op.startswith(("math.", "nn.", "ftt.", "tensors.")):
            return _ordinary(node)
        if node.id in ple_ordinary:
            return _ordinary(node)
        if (node.metadata.get("kernel_program_kind") in (None, "ordinary")
                and (node.id in qsa_ordinary
                     or (warp_gemv and node.op == "math.matmul" and node.attrs.get("round_product")))):
            return _ordinary(node)
        if (cost_model.grid_synchronization_cycles > 0
                and node.metadata.get("kernel_program_kind") in (None, "ordinary")
                and (dense_gemv(node) or single_row_routing(node))):
            return _ordinary(node, dynamic=True)
        if node.op in ELEMENTWISE_OP_NAMES and isinstance(node.type, TensorType):
            shape = node.type.shape
            if (any(not axis.is_fixed for axis in shape)
                    and all(axis.minimum is not None and axis.minimum > 0 and axis.maximum is not None
                            for axis in shape)):
                return _ordinary(node, dynamic=True)
        if node.op == "nn.gdn_recurrent_core":
            # The whole-head call already exposes independent work on its
            # state. A one-owner launch keeps the same tensor views and does
            # not need a cooperative grid barrier between heads.
            if cost_model.grid_synchronization_cycles > 0 and any(
                    impl.facts.get("internal_grid_barriers") == 0
                    and impl.facts.get("tasks_per_owner", node.attrs["num_value_heads"]) > 0
                    and impl.matches_whole_head_domain(node, module) for impl in whole_heads):
                return _ordinary(node, axes=("b",))
        elif any(impl.matches_whole_head_domain(node, module) for impl in attention_impls.get(node.op, ())):
            return _ordinary(node, axes=("b",))
        elif node.op in row_impls:
            if (int8_projection and node.op == "math.block_scaled_matmul"
                    and node.attrs.get("activation_quantization") == "none"
                    and node.attrs["weight_block_k"] == 128 and node.id in exposed):
                weight = logical_type(module.node_map[node.inputs[1]].type)
                extent = _matrix_extents(weight)
                if (weight.dtype == DType.UINT8 and extent is not None and extent[0] >= 32768
                        and extent[0] % 8 == 0 and extent[1] % 512 == 0
                        and (_matrix_extents(node.type) or (None,))[0] == 1):
                    return _ordinary(node)
            connected = node.op == "math.block_scaled_matmul" and adjacent_ordinary(node)
            isolated = _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed)
            if _select_row_tasks(node, module, row_impls[node.op], topology, cost_model, sm_waves,
                                 connected=connected, isolated=isolated):
                weight = logical_type(module.node_map[node.inputs[1]].type)
                if node.attrs["weight_encoding"] == "Q6_K" or weight.shape[0].fixed_value >= 32768:
                    node = replace(node, metadata={**node.metadata, "record_distribution_selection": True})
                return _ordinary(node)
        return node
    return assign
