# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate and physical call contracts for staged routed expert programs."""

from math import prod
from types import SimpleNamespace

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir.model import tensor_type
from flagmega.ir.ops.nn.moe.routed_experts import (
    DOWN_ENCODINGS, ENCODING_IDS, GATHER_TILE_BYTES, PACKET_K, PACKET_PROFILE, ROUTED_STAGES,
    gather_extent,
)

SCHEMA = "flagmega.routed-expert-program/v1"
JIT_MODULE = "flagmega.codegen.triton.renderers.moe.routed_kernels"
NATIVE_FAMILIES = {op.removeprefix("nn."): stage for op, stage in ROUTED_STAGES.items()}

PROGRAMS = {
    "routed_experts_hidden_q8": ("cuda_q8_v1", "hidden_q8_cuda_v1"),
    "routed_experts_gather": ("mapped_simt_v1", "gather_mapped_experts"),
    "routed_experts_gate_up": ("dp4a_q8_v1", "routed_project"),
    "routed_experts_swiglu_q8": ("cuda_q8_v1", "swiglu_q8_cuda_v1"),
    "routed_experts_down": ("dp4a_q8_v1", "routed_project"),
    "routed_experts_combine": ("ordered_fp32_v1", "routed_combine"),
}
PROJECTIONS = {
    "routed_experts_gate_up": ("gate_weight_encoding", tuple(ENCODING_IDS)),
    "routed_experts_down": ("down_weight_encoding", DOWN_ENCODINGS),
}


def implementations():
    for family, (variant, _) in PROGRAMS.items():
        encodings = PROJECTIONS[family][1] if family in PROJECTIONS else (None,)
        for encoding in encodings:
            suffix = f".{encoding.lower()}" if encoding else ""
            parameters = {"q8_profile": PACKET_PROFILE, "num_warps": 4, "enable_fp_fusion": False}
            if encoding:
                parameters["weight_encoding"] = encoding
            yield TritonImplementation(
                f"tir.{family}.{variant}{suffix}", family, variant, parameters, {"encoding": encoding},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            )


def encoding_for(family, attrs):
    return attrs[PROJECTIONS[family][0]] if family in PROJECTIONS else None


def _validate(raw):
    family = raw["family"]
    stage = NATIVE_FAMILIES[family]
    variant, _ = PROGRAMS[family]
    parameters = raw["parameters"]
    if (raw["semantic_op"] != stage.op_name or raw["variant"] != variant
            or raw["execution_kind"] != "local_shard"
            or parameters.get("q8_profile") != PACKET_PROFILE
            or parameters.get("num_warps") != 4 or parameters.get("enable_fp_fusion") is not False):
        raise CodegenError(f"{family} requires its versioned SM120 candidate.")
    inputs = [(parameter.name, dtype, alignment) for parameter, (dtype, _, alignment) in
              zip(stage.input_parameters, stage.operands, strict=True)]
    types = _validate_group(raw["inputs"], inputs)
    result, = _validate_group(raw["outputs"], [("result", stage.result_dtype, stage.result_alignment)])
    try:
        attrs = stage.normalize_attrs(raw["semantic_attrs"])
        inferred = stage.infer_type(tuple(SimpleNamespace(type=value) for value in types), attrs)
    except IRSchemaError as error:
        raise CodegenError(f"Invalid {family} operand geometry: {error}") from error
    if result != inferred or parameters.get("weight_encoding") != encoding_for(family, attrs):
        raise CodegenError(f"{family} result or weight encoding disagrees with its typed operands.")
    if raw.get("workspaces"):
        raise CodegenError(f"{family} has no private workspaces.")


def _validate_group(bindings, specs):
    if tuple(arg["formal"] for arg in bindings) != tuple(name for name, _, _ in specs):
        raise CodegenError("Routed experts require the ordered native formals.")
    result = []
    for arg, (name, dtype, alignment) in zip(bindings, specs, strict=True):
        if len(arg.get("buffers", ())) != 1:
            raise CodegenError(f"Routed expert formal {name} requires one buffer.")
        binding, = arg["buffers"]
        abi = binding["abi"]
        shape = tuple(abi["local_capacity_shape"])
        if (not shape or any(type(dim) is not int or dim <= 0 for dim in shape)
                or tuple(abi["logical_shape"]) != shape
                or tuple(str(d) for d in abi["active_shape_expressions"]) != tuple(map(str, shape))
                or abi["scalar_dtype"] != dtype.value or abi["scalar_itemsize"] != dtype.itemsize
                or abi.get("scalar_lane_count") != 1 or abi.get("scalar_lane_shape")
                or tuple(abi["scalar_storage_strides"]) != tuple(prod(shape[i + 1:]) for i in range(len(shape)))
                or abi.get("owner_count", 1) != 1 or abi.get("component_stride_scalar_elements", 0)
                or abi.get("pool_scope_stride_bytes", 0) or abi.get("memory_sharing_scope", "chip") != "chip"
                or "view_byte_offset" in abi or binding.get("address_arguments")
                or abi.get("alignment_bytes", 0) < alignment or abi["alignment_bytes"] % alignment
                or abi.get("pool_byte_offset", 0) % alignment):
            raise CodegenError(f"Invalid routed expert physical ABI for {name}.")
        result.append(tensor_type(dtype, shape))
    return tuple(result)


def _shape(arg):
    return arg["buffers"][0]["abi"]["local_capacity_shape"]


def _launch(family, attrs, inputs, output):
    if family == "routed_experts_hidden_q8":
        return (_shape(inputs["hidden"])[1] // 128, 1, 1), {}
    if family == "routed_experts_swiglu_q8":
        _, top_k, intermediate = _shape(inputs["gate_up"])
        return (intermediate // 128, top_k, 1), dict(TOP_K=top_k, INTERMEDIATE_DIM=intermediate)
    if family == "routed_experts_combine":
        top_k, hidden = _shape(inputs["parts"])
        return ((hidden + 127) // 128, 1, 1), dict(TOP_K=top_k, HIDDEN_DIM=hidden)

    top_k = _shape(inputs["ids"])[1]
    common = dict(LAYER=attrs["layer_id"], NUM_EXPERTS=_shape(inputs["expert_offsets"])[1])
    if family == "routed_experts_gather":
        tiles = (gather_extent(attrs) + GATHER_TILE_BYTES - 1) // GATHER_TILE_BYTES
        return (tiles, top_k, 1), dict(common, STAGE_SLOT_BYTES=attrs["stage_slot_bytes"])

    gate_up = family == "routed_experts_gate_up"
    packed_width = _shape(inputs["packets"])[1] * PACKET_K
    hidden, intermediate = (packed_width, output[2]) if gate_up else (output[1], packed_width)
    grid = (intermediate // 4, top_k, 2) if gate_up else (hidden // 4, top_k, 1)
    return grid, dict(
        common, GATE_UP=gate_up, FORMAT=ENCODING_IDS[encoding_for(family, attrs)], TOP_K=top_k,
        HIDDEN_DIM=hidden, INTERMEDIATE_DIM=intermediate, STAGE_SLOT_BYTES=_shape(inputs["stage_base"])[0] // top_k,
    )


def _encode(raw):
    from flagmega.codegen.triton.renderers.common import _pointer

    family = raw["family"]
    _, entry = PROGRAMS[family]
    attrs = NATIVE_FAMILIES[family].normalize_attrs(raw["semantic_attrs"])
    inputs = {arg["formal"]: arg for arg in raw["inputs"]}
    output, = raw["outputs"]
    grid, constants = _launch(family, attrs, inputs, _shape(output))
    pointers = [_pointer(arg["buffers"][0]) for arg in inputs.values()]
    if family == "routed_experts_down":
        pointers.append("None")
    pointers.append(_pointer(output["buffers"][0]))
    return {"schema": SCHEMA, "jit_module": JIT_MODULE, "jit_entry": entry,
            "pointers": pointers, "constexprs": constants, "routed_grid": list(grid)}


def register():
    from flagmega.codegen.triton.renderers.common import register_family_encoder

    for family in NATIVE_FAMILIES:
        register_family_encoder(family, _encode, schema=SCHEMA, validate_raw=_validate)
