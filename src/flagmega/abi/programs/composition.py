# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Access validation for composed execution programs."""

from functools import cache

from flagmega.abi.programs.contracts import ascend_program_options
from flagmega.ir import DistributedType, local_tensor_type

_ASCEND_SIBLING_KERNELS = {
    ("norm_stats", "local"), ("norm_apply", "local"), ("rms_norm", "local"), ("dense_matmul", "warp_gemv"),
}
_ASCEND_SIBLING_OPERAND_BYTES = 48 * 1024


def _ascend_sibling_accesses(module, node, function):
    from flagmega.ir import TensorType, kernel_dispatch_for_call
    from flagmega.ir.ops.core import tensor_nbytes

    dispatch = kernel_dispatch_for_call(module, node)
    if dispatch is None or dispatch.microkernel is None:
        return None
    kernel = dispatch.microkernel
    if ((kernel.family, kernel.variant) not in _ASCEND_SIBLING_KERNELS
            or dispatch.effect_kind != "pure" or not node.effect.is_pure
            or dispatch.workspaces or dispatch.shared_workspace_buffers
            or dispatch.inplace_alias_candidates is None
            or dispatch.resolved_facts.get("internal_grid_barriers") or kernel.requires
            or node.attrs.get("pre_ops") or node.attrs.get("post_ops")):
        return None

    operands = dict(zip(dispatch.arguments, node.inputs, strict=True))
    if not set(dispatch.reads).issubset(operands) or dispatch.writes != dispatch.outputs:
        return None

    # Short-lived input or output allocations can reuse the same pool offset
    # across the two calls, which would require a barrier between them.
    persistent = set(function.parameters) | set(function.outputs)
    if node.id not in persistent:
        return None

    @cache
    def roots(value):
        source = module.node_map[value]
        producer = kernel_dispatch_for_call(module, source)
        if producer is not None:
            if source.id not in persistent or producer.inplace_alias_candidates is None:
                return None
            arguments = dict(zip(producer.arguments, source.inputs, strict=True))
            inherited = [roots(arguments[alias.input]) for alias in producer.inplace_alias_candidates]
        elif source.op in {"distributed.sharded_view", "tir.buffer_view", "builtin.get_item"}:
            inherited = [roots(value) for value in source.inputs]
        elif source.id in persistent or source.metadata.get("constant_recipe"):
            inherited = []
        else:
            return None
        if any(root is None for root in inherited):
            return None
        return {value}.union(*inherited)

    reads = [roots(operands[name]) for name in dispatch.reads]
    writes = [roots(node.id)]
    if any(root is None for root in (*reads, *writes)):
        return None

    size = 0
    for value in (node, *(module.node_map[item] for item in node.inputs)):
        tensor = local_tensor_type(value.type) if isinstance(value.type, DistributedType) else value.type
        nbytes = tensor_nbytes(tensor) if isinstance(tensor, TensorType) else None
        if nbytes is None:
            return None
        size += nbytes
    parameters = dispatch.resolved_parameters
    if parameters.get("persistent_ascend") or "ascend_npu_options" in parameters:
        return None
    tasks = 1
    if (kernel.family, kernel.variant) == ("dense_matmul", "warp_gemv"):
        result = local_tensor_type(node.type) if isinstance(node.type, DistributedType) else node.type
        tasks, tail = divmod(result.shape[-1].fixed_value, parameters["tile_n"])
        if not tasks or tail:
            return None
    options = ascend_program_options("ascend", ({"parameters": parameters},))
    return set().union(*reads), set().union(*writes), size, tasks, options

def ascend_sibling_tasks(module, calls, function):
    """Prove the two calls have independent storage and matching launch options."""
    if len(calls) != 2:
        return None
    a, b = (_ascend_sibling_accesses(module, module.node_map[call], function) for call in calls)
    if a is None or b is None:
        return None
    reads_a, writes_a, bytes_a, tasks_a, options_a = a
    reads_b, writes_b, bytes_b, tasks_b, options_b = b
    if (bytes_a + bytes_b > _ASCEND_SIBLING_OPERAND_BYTES or options_a != options_b
            or writes_a & (reads_b | writes_b) or writes_b & reads_a):
        return None
    return tasks_a, tasks_b
