# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Masked owner-row state prefetch profiles for recurrent GDN."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DType, RefType, T, TensorType, TupleType, VectorType, logical_type, tensor_type
from flagmega.ir.formats.block_formats import require_block_format_trait

SM90_DIRECT32 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_direct32_v1", "gdn_recurrent", "whole_head_sm90_direct32",
    {"projection_tile": 256, "num_warps": 8},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True,
           "launch_geometry": {"maxnreg": (96, 112, 128, 168, 255)}},
)
SM90_DIRECT128 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_direct128_v1", "gdn_recurrent", "whole_head_sm90_direct128",
    {"projection_tile": 256, "num_warps": 4},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True,
           "launch_geometry": {"maxnreg": (64, 96, 128)}},
)
SM90_DIRECT_V3 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_direct256_w4_v3", "gdn_recurrent", "whole_head_sm90_direct256_w4_v3",
    {"projection_tile": 256, "num_warps": 4},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True,
           "launch_geometry": {"maxnreg": (96,)}},
)
SM90_DIRECT_IMPLEMENTATIONS = (SM90_DIRECT_V3, SM90_DIRECT32, SM90_DIRECT128)

SM90_PHASED_V4 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_phased_v4", "gdn_recurrent", "whole_head_sm90_phased_v4",
    {"projection_tile": 128, "num_warps": 1,
     "prep_warps": 4, "state_eviction_policy": "evict_last"},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "whole_head_cta": True, "packed_head_projection": True, "phased_whole_head": True,
           "launch_geometry": {"maxnreg": (24, 32, 40)}},
)
SM90_PHASED_V5 = TritonImplementation(
    "tir.gdn_recurrent.head_cta_sm90_phased_v5", "gdn_recurrent", "whole_head_sm90_phased_v5",
    {"projection_tile": 128, "num_warps": 4,
     "prep_warps": 4, "state_load_modifier": ".L2::256B", "state_store_modifier": ".cs"},
    requires=("ptx",),
    facts={**SM90_PHASED_V4.facts, "launch_geometry": {"maxnreg": (32,)}},
)
SM90_PHASED_IMPLEMENTATIONS = (SM90_PHASED_V4, SM90_PHASED_V5)
SM90_WHOLE_HEAD_IMPLEMENTATIONS = (*SM90_DIRECT_IMPLEMENTATIONS, *SM90_PHASED_IMPLEMENTATIONS)

def sm90_direct_views_for(*, key_heads, value_heads, key_dim, value_dim, k,
                          partials=4, lanes=4, weight_encoding="IQ4_XS", preprojected=False):
    output_width = value_heads * value_dim
    qkv_width = 2 * key_heads * key_dim + output_width
    gates = ((DType.FLOAT32, (1, value_heads)) if preprojected else
             (DType.UINT8, (value_heads, require_block_format_trait(weight_encoding).row_bytes(k))))
    return {
        "recurrent": (VectorType(DType.FLOAT32, (lanes,)), (1, value_heads, value_dim, key_dim // lanes)),
        "qkv": (DType.FLOAT32, (1, qkv_width)),
        "z": (DType.FLOAT32, (1, output_width)),
        "projection_input": (DType.FLOAT32, (1, k)),
        "b_weight": gates,
        "a_weight": gates,
        "a_log": (DType.FLOAT32, (value_heads,)),
        "dt_bias": (DType.FLOAT32, (value_heads,)),
        "norm_weight": (DType.FLOAT32, (value_dim,)),
        "result": (DType.FLOAT32, (1, output_width)),
        "core_scratch": (DType.FLOAT32, (value_heads, value_dim)),
        "partial_ss": (DType.FLOAT32, (value_heads, partials)),
        "head_arrival_counter": (DType.INT32, (value_heads,)),
    }


def sm90_phased_scratch_for(*, key_heads, value_heads, key_dim, value_dim):
    return {
        "core_scratch": (DType.FLOAT32, (value_heads, value_dim)),
        "qk_norm_scratch": (DType.FLOAT32, (2 * key_heads, key_dim)),
        "gate_scratch": (DType.FLOAT32, (2, value_heads)),
    }


_SM90_TUNED_HEADS = dict(key_heads=16, value_heads=32, key_dim=128, value_dim=128)
SM90_DIRECT_VIEWS = sm90_direct_views_for(**_SM90_TUNED_HEADS, k=2048)
SM90_PHASED_SCRATCH = sm90_phased_scratch_for(**_SM90_TUNED_HEADS)


def sm90_head_geometry(attrs):
    return dict(key_heads=attrs["num_key_heads"], value_heads=attrs["num_value_heads"],
                key_dim=attrs["key_head_dim"], value_dim=attrs["value_head_dim"])


def sm90_value_tile(implementation, value_dim):
    if implementation.id == SM90_DIRECT32.id:
        return value_dim
    return {
        SM90_DIRECT128.id: 32, SM90_DIRECT_V3.id: 16, SM90_PHASED_V4.id: 4, SM90_PHASED_V5.id: 8,
    }[implementation.id]


def matches_sm90_direct_arithmetic(attrs):
    required = {
        "qk_norm_mode": "add", "b_weight_encoding": "IQ4_XS", "a_weight_encoding": "IQ4_XS",
        "packed_projection_q8_1": True, "round_beta": False, "output_gate": "sigmoid",
        "value_head_order": "tiled", "norm_math_mode": "accurate",
    }
    defaults = {
        "round_normalized_qk": False, "round_core": False, "gate_math_mode": "accurate",
        "phase_plan": None,
    }
    if attrs.get("preprojected_gates"):
        for key in ("b_weight_encoding", "a_weight_encoding", "packed_projection_q8_1", "value_head_order"):
            del required[key]
        required["round_beta"] = True
        defaults.update(b_weight_encoding=None, a_weight_encoding=None, packed_projection_q8_1=False,
                        value_head_order="grouped", qk_norm_epsilon=1e-6)
    return (all(attrs.get(name) == value for name, value in required.items())
            and all(attrs.get(name, value) == value for name, value in defaults.items()))


def matches_sm90_direct(node, module):
    if (node.op != "nn.gdn_recurrent_core" or not isinstance(node.type, TupleType)
            or not matches_sm90_direct_arithmetic(node.attrs)):
        return False
    state, *inputs = (logical_type(module.node_map[value].type) for value in node.inputs)
    if not isinstance(state, RefType) or len(inputs) != 8:
        return False
    projection = inputs[2]
    if not isinstance(projection, TensorType) or projection.rank != 2 or not projection.shape[1].is_fixed:
        return False
    k = projection.shape[1].fixed_value
    if k < 256 or k % 256:
        return False
    geometry = sm90_head_geometry(node.attrs)
    if geometry["key_dim"] % 4 or geometry["value_dim"] % 4:
        return False
    recurrent = dict(state.fields).get("recurrent")
    if recurrent is None:
        return False
    views = (logical_type(recurrent), *inputs, logical_type(node.type.fields[0]))
    expected = sm90_direct_views_for(**geometry, k=k, preprojected=node.attrs.get("preprojected_gates", False))
    for value, name in zip(views, ("recurrent", "qkv", "z", "projection_input", "b_weight", "a_weight",
                                   "a_log", "dt_bias", "norm_weight", "result"), strict=True):
        if value != tensor_type(*expected[name]):
            return False
    return True


def matches_sm90_direct_kernel(node, module, implementation=None):
    if not matches_sm90_direct(node, module):
        return False
    key_heads, value_heads, key_dim, value_dim = sm90_head_geometry(node.attrs).values()
    if (key_heads < 1 or value_heads < 1 or value_heads % key_heads
            or any(dim < 32 or dim & (dim - 1) for dim in (key_dim, value_dim))):
        return False
    if implementation is None:
        return True
    if node.attrs.get("preprojected_gates") and (
            implementation.id != SM90_PHASED_V5.id or (key_heads, value_heads, key_dim) != (16, 32, 128)):
        return False
    tile_v = sm90_value_tile(implementation, value_dim)
    k = logical_type(module.node_map[node.inputs[3]].type).shape[1].fixed_value
    return value_dim % tile_v == 0 and (implementation.id != SM90_PHASED_V5.id or k % 512 == 0)


def gdn_state_pipeline_implementations():
    for columns in (32, 64, 128, 256, 512):
        for rows in (4, 16, 32):
            partition = T.inplace_transfer_partition(("recurrent",), 3, 0, 1, rows)
            yield TritonImplementation(
                f"tir.gdn_recurrent.state_smem_pipeline_k{columns}_v{rows}",
                "gdn_recurrent", "state_smem_pipeline",
                {"tile_state": (columns, rows), "projection_tile": 128, "num_stages": 2,
                 "consumer_warps": 8, "producer_warps": 1, "producer_registers": 24},
                {"owner_row_state_snapshot": True, "required_activation_dtype": "bfloat16"},
                ("cooperative_grid", "grid_sync", "async_copy", "warp_specialize"),
                {"internal_grid_barriers": 1},
                (T.shared_workspace_descriptor("state_stage", tensor_type("float32", (2, rows, columns)), 16),),
                T.transfer_pipeline_contract((T.transfer_pipeline_channel(
                    "state", (0,), (0,), 16, inplace_partition=partition),), capacity=2),
            )


def gdn_large_key_implementations():
    for columns in (256, 512):
        yield TritonImplementation(
            f"tir.gdn_recurrent.persistent_k{columns}", "gdn_recurrent", "persistent",
            {"tile_state": (columns, 4), "projection_tile": 128},
            requires=("cooperative_grid", "grid_sync", "ptx"), facts={"internal_grid_barriers": 1},
        )


def gdn_scalar_head_gate_implementations():
    """Optional CPP scalar-ordered gate publication; never an ordinary default."""
    yield TritonImplementation(
        "tir.gdn_recurrent.persistent_scalar_head_gates_v1", "gdn_recurrent", "persistent",
        {"tile_state": (128, 4), "projection_tile": 128, "head_gate_cache": True,
         "head_cache_slots": 2, "projection_order": "ascending_scalar_C1",
         "cache_contents": ("beta", "decay"), "cache_epoch": "per_GDN_invocation",
         "num_warps": 4},
        {"scalar_head_gates": True, "required_codegen_backend": "cpp"},
        ("cooperative_grid", "grid_sync"),
        {"internal_grid_barriers": 1, "internal_cta_barriers": 1,
         "required_codegen_backend": "cpp"},
        (T.shared_workspace_descriptor("head_gates", tensor_type("float32", (2, 2)), 16),),
    )


def gdn_sm120_implementations():
    facts = {
        "required_codegen_backend": "triton",
        "internal_grid_barriers": 0,
        "launch_geometry": {"num_warps": (2, 4, 8), "maxnreg": (48, 64, 80)},
    }
    yield TritonImplementation(
        "tir.gdn_convolution.sm120_conv_l2", "gdn_convolution", "sm120_conv_l2",
        {"tile_channels": 128, "num_warps": 4, "maxnreg": 64}, facts=facts,
    )
    for rows in (16, 8):
        yield TritonImplementation(
            f"tir.gdn_recurrent.sm120_v4_split_v{rows}", "gdn_recurrent", "sm120_v4_split",
            {"tile_state": (128, rows), "projection_tile": 128, "num_warps": 2, "maxnreg": 80},
            requires=("ptx",), facts=facts,
        )


__all__ = ["gdn_state_pipeline_implementations", "gdn_large_key_implementations",
           "gdn_scalar_head_gate_implementations", "gdn_sm120_implementations"]
