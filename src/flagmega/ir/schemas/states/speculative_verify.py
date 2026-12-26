# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed auxiliary state buffers for transactional token batches."""

from dataclasses import replace
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import tensor_type

LEGACY_VERIFY_TOKENS = 8
MAX_SMALL_T = 16
DFLASH_TAP_WINDOW = 2048

GDN_TRACE_LAYOUT = {
    "gdn_conv_qkv": ((30, 8, 8192), "float32"),
    "gdn_trace_k": ((30, 8, 32, 128), "float32"),
    "gdn_trace_delta": ((30, 8, 32, 128), "float32"),
    "gdn_trace_decay": ((30, 8, 32), "float32"),
}
INDEX_TRACE_LAYOUT = {
    "index_tail": ((10, 3, 128), "bfloat16"),
    "index_raw": ((10, 8, 128), "float32"),
    "index_base": ((10,), "int32"),
}
VERIFY_TRACE_LAYOUT = {**GDN_TRACE_LAYOUT, "ple_trace": ((8, 8192), "float32"), **INDEX_TRACE_LAYOUT}
_TOKEN_AXES = {"gdn_conv_qkv": 1, "gdn_trace_k": 1, "gdn_trace_delta": 1,
               "gdn_trace_decay": 1, "index_raw": 1, "ple_trace": 0}


def verify_trace_layout(layout, tokens):
    return {
        name: (tuple(tokens if axis == _TOKEN_AXES.get(name) else size
                     for axis, size in enumerate(shape)), dtype)
        for name, (shape, dtype) in layout.items()
    }


def is_transactional_verify(metadata):
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    return (metadata.get("speculative_state_abi") == 1
            and metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE)


def verify_reduction_rows(node, source):
    """Return the independent scalar rows of a bounded suffix reduction."""
    from flagmega.ir.core.model import TensorType, logical_type
    from flagmega.ir.types.dim_expr import is_bounded_rows

    value = logical_type(source)
    if not isinstance(value, TensorType) or value.rank < 3:
        return None
    tokens, *tail = value.shape
    if not is_bounded_rows(tokens, max_rows=MAX_SMALL_T) or not all(axis.is_fixed for axis in tail):
        return None
    if node.op == "math.reduce_sum":
        axes = node.attrs["axes"]
        lane_count = getattr(value.dtype, "lane_count", 1)
    elif node.op in ("nn.norm_stats", "nn.norm_apply"):
        axes = (node.attrs["axis"],)
        lane_count = 1
    else:
        return None
    if tuple(axes) not in ((value.rank - 1,), (-1,)):
        return None
    return tokens * (prod(axis.fixed_value for axis in tail[:-1]) * lane_count)


def verify_uses_external_head(metadata):
    return is_transactional_verify(metadata) and metadata.get("verify_external_head") is True


def compact_shared_expert_regions(module, nodes):
    """Find the compact MLP forks and their common residual consumers."""
    if not is_transactional_verify(module.metadata) or module.metadata.get("compact_shared_expert_overlap") is not True:
        return ()
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    calls = [node for node in nodes if node.op in {"tir.call", "tir.kernel", "builtin.call", "builtin.for"}]
    dispatches = [kernel_dispatch_for_call(module, node) if node.op in {"tir.call", "tir.kernel"} else None
                  for node in calls]
    semantic_ops = [dispatch.semantic_op if dispatch else None for dispatch in dispatches]
    pattern = [
        "nn.fp32_router_logits", "nn.staged_routing", "nn.fp32_router_logits",
        "math.block_scaled_matmul", "math.block_scaled_matmul", "nn.routed_experts_nvfp4_grouped",
        "nn.gated_residual_inject",
    ]
    regions = []
    for index in range(len(calls) - len(pattern) + 1):
        if semantic_ops[index:index + len(pattern)] != pattern:
            continue
        router, routing, logit, gate_up, down, routed, inject = calls[index:index + len(pattern)]
        if (not dispatches[index + 5].semantic_attrs.get("preweighted_parts")
                or router.id not in routing.inputs or logit.id not in inject.inputs
                or down.id not in inject.inputs or routed.id not in inject.inputs):
            continue
        regions.append((router.id, routing.id, (logit.id, gate_up.id, down.id), routed.id, inject.id))
    return tuple(regions)


def trace_fields(layout, *, sliced=False):
    return tuple((name, tensor_type(dtype, (1, *shape[1:]) if sliced else shape))
                 for name, (shape, dtype) in layout.items())


def with_verify_trace(ref, layout):
    return replace(ref, fields=(*ref.fields, *trace_fields(layout)))


def split_verify_trace(ref, layout, *, sliced=False):
    """Return the original state geometry and validate any trace suffix."""
    fields = tuple((name, typ) for name, typ in ref.fields if name not in layout)
    extra = tuple((name, typ) for name, typ in ref.fields if name in layout)
    if not extra:
        return ref, False
    valid = any(extra == trace_fields(verify_trace_layout(layout, tokens), sliced=sliced)
                for tokens in (LEGACY_VERIFY_TOKENS, MAX_SMALL_T))
    if not valid or ref.fields != (*fields, *extra):
        raise IRSchemaError("Speculative trace fields differ from the state ABI.")
    return replace(ref, fields=fields), True
