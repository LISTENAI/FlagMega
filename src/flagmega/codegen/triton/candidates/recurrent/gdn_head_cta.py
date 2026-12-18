# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 decode-one recurrence with one CTA per value head."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DistributedType, DType, RefType, TensorType, TupleType, VectorType
from flagmega.ir.types.distributed_inference import tensor_of

OPT_IN = "gdn_recurrent_head_cta"
SM120_IMPLEMENTATION = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm120_v1",
    "gdn_recurrent",
    "persistent",
    {"tile_state": (128, 4), "projection_tile": 128, "num_warps": 4},
    {},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0, "whole_head_cta": True},
)

# The convolution leaf passes through the existing state alias.
INPUT_VIEWS = ("qkv", "z", "projection_input", "b_weight", "a_weight",
               "a_log", "dt_bias", "norm_weight")


def views_for(attrs, projection_dim):
    kh, vh = attrs["num_key_heads"], attrs["num_value_heads"]
    kd, vd = attrs["key_head_dim"], attrs["value_head_dim"]
    owner_extent = vh * vd
    return {
        "recurrent": (VectorType(DType.FLOAT32, (4,)), (1, vh, kd, vd // 4)),
        "qkv": (DType.BFLOAT16, (1, 2 * kh * kd + owner_extent)),
        "z": (DType.BFLOAT16, (1, owner_extent)),
        "projection_input": (DType.BFLOAT16, (1, projection_dim)),
        "b_weight": (DType.FLOAT32, (vh, projection_dim)),
        "a_weight": (DType.FLOAT32, (vh, projection_dim)),
        "a_log": (DType.FLOAT32, (vh,)),
        "dt_bias": (DType.FLOAT32, (vh,)),
        "norm_weight": (DType.FLOAT32, (vd,)),
        "result": (DType.BFLOAT16, (1, owner_extent)),
        "core_scratch": (DType.FLOAT32, (vh, vd)),
    }


def matches_arithmetic(attrs):
    kh, vh, kd, vd = (attrs.get(name) for name in
                      ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim"))
    if not all(type(d) is int and d > 0 for d in (kh, vh, kd, vd)):
        return False
    if vh % kh or vd % 4 or not 0 < float(attrs.get("epsilon", 0)) < 1:
        return False
    required = {"value_head_order": "tiled"}
    defaults = {
        "qk_norm_mode": "clamp", "qk_norm_epsilon": 1e-12,
        "round_normalized_qk": False, "round_beta": True, "round_core": False,
        "gate_math_mode": "accurate", "norm_math_mode": "fast",
        "b_weight_encoding": None, "a_weight_encoding": None, "phase_plan": None,
    }
    return (all(attrs.get(name) == value for name, value in required.items())
            and all(attrs.get(name, value) == value for name, value in defaults.items()))


def _matches_tensor(value, spec):
    dtype, shape = spec
    tensor = tensor_of(value) if isinstance(value, (TensorType, DistributedType)) else None
    return (
        tensor is not None
        and tensor.dtype == dtype
        and len(tensor.shape) == len(shape)
        and all(dim.is_fixed and dim.fixed_value == extent for dim, extent in zip(tensor.shape, shape, strict=True))
    )


def matches_task_domain(node, module):
    if (node.metadata.get(OPT_IN) is not True
            or module.metadata.get("floating_point_contract") != "strict"
            or not matches_arithmetic(node.attrs) or not isinstance(node.type, TupleType)):
        return False
    output, _ = node.type.fields
    state, *inputs = (module.node_map[value].type for value in node.inputs)
    if len(inputs) != len(INPUT_VIEWS) or not isinstance(state, RefType):
        return False
    projection = tensor_of(inputs[2])
    if projection is None or projection.rank != 2 or not projection.shape[1].is_fixed:
        return False
    views = views_for(node.attrs, projection.shape[1].fixed_value)
    return (_matches_tensor(output, views["result"])
            and _matches_tensor(dict(state.fields).get("recurrent"), views["recurrent"])
            and all(_matches_tensor(typ, views[name])
                    for typ, name in zip(inputs, INPUT_VIEWS, strict=True)))


def applicable(node, context):
    capability = context.target.capability
    if (context.codegen_backend != "triton" or getattr(capability, "compute_major", 0) < 12
            or not matches_task_domain(node, context.module)):
        return False
    output, _ = node.type.fields
    return (isinstance(output, DistributedType) and output.partial is None and output.exclusive is None
            and output.placement.hierarchy == (1,) and output.placement.hierarchy_levels == "b")
