# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape, ownership and arithmetic contracts for the SM120 GDN templates."""

from flagmega.dialects.hardware.nvidia.sm120.ops.gdn_programs import CONVOLUTION
from flagmega.dialects.hardware.nvidia.sm120.ops.gdn_programs import RECURRENT as RECURRENT
from flagmega.dialects.hardware.nvidia.sm120.ops.gdn_programs import VARIANTS as VARIANTS
from flagmega.ir import DistributedType, DType, RefType, TensorType, VectorType
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

HISTORY = (VectorType(DType.BFLOAT16, (8,)), (1, 1280, 3))
STATE = (VectorType(DType.FLOAT32, (4,)), (1, 48, 128, 32))
QKV = (DType.BFLOAT16, (1, 10240))
Z = (DType.BFLOAT16, (1, 6144))
PACKED = (DType.UINT8, (48, 2720))
CONV_WEIGHTS = (
    ((DType.BFLOAT16, DType.FLOAT32), (10240, 4)),
    ((DType.BFLOAT16, DType.FLOAT32), (10240, 1, 4)),
)
RECURRENT_INPUTS = {
    "qkv": QKV, "z": Z, "projection_input": (DType.BFLOAT16, (1, 5120)),
    "b_weight": PACKED, "a_weight": PACKED,
    "a_log": ((DType.FLOAT32, DType.BFLOAT16), (48,)),
    "dt_bias": ((DType.FLOAT32, DType.BFLOAT16), (48,)),
    "norm_weight": ((DType.FLOAT32, DType.BFLOAT16), (128,)),
}


def _matches(value, spec):
    if isinstance(value, DistributedType):
        if (value.partial is not None or value.exclusive is not None
                or value.placement.hierarchy != (1,) or value.placement.hierarchy_levels != "b"):
            return False
        value = value.tensor
    dtype, shape = spec
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    return (isinstance(value, TensorType) and value.dtype in dtypes
            and len(value.shape) == len(shape)
            and all(dim.is_fixed and dim.fixed_value == n for dim, n in zip(value.shape, shape, strict=True)))


def applicable(node, context, variant):
    if context.codegen_backend not in (None, "triton"):
        return False
    if "kernel_program_partition" in context.module.metadata or context.module.metadata.get("mtp_state_snapshots"):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is not None and (mesh.fixed_size != 1 or mesh.mapping != "row_major"):
        return False
    result = node.type.fields[0]
    if not isinstance(result, DistributedType):
        return False
    inputs = tuple(context.module.node_map[value].type for value in node.inputs)
    if variant == CONVOLUTION:
        qkv, state, weight = inputs
        return (node.attrs["conv_kernel_size"] == 4 and _matches(result, QKV) and _matches(qkv, QKV)
                and any(_matches(weight, spec) for spec in CONV_WEIGHTS) and isinstance(state, RefType)
                and _matches(dict(state.fields).get("convolution"), HISTORY))
    state, *tensors = inputs
    return (_matches(result, Z) and isinstance(state, RefType)
            and _matches(dict(state.fields).get("recurrent"), STATE)
            and all(_matches(value, view) for value, view in zip(tensors, RECURRENT_INPUTS.values(), strict=True))
            and matches_recurrent_attrs(node.attrs))


def matches_recurrent_attrs(attrs):
    return (attrs.get("phase_plan") is None
            and not attrs.get("packed_projection_q8_1", False)
            and attrs.get("gate_math_mode", "accurate") == "accurate"
            and attrs.get("norm_math_mode", "fast") == "fast"
            and all(attrs.get(key) == value for key, value in {
                "num_key_heads": 16, "num_value_heads": 48, "key_head_dim": 128, "value_head_dim": 128,
                "b_weight_encoding": "IQ4_XS", "a_weight_encoding": "IQ4_XS",
            }.items()))
