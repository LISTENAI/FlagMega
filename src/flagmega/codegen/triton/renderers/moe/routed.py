# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate and physical call contracts for staged routed expert programs."""

from math import prod
from types import SimpleNamespace

from flagmega.abi.programs.routed_experts import (
    GROUPED_FAMILY,
    NVFP4_COPY_TILE_BYTES,
    NVFP4_TILE_ROWS,
    PROJECTIONS,
    encoding_for,
    routed_launch,
)
from flagmega.abi.programs.routed_experts import (
    NATIVE_FAMILIES as NATIVE_FAMILIES,
)
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.moe.routed_grouped import VARIANT, encode_grouped, validate_grouped
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.nn.moe.routed_experts import (
    PACKET_PROFILE,
)
from flagmega.ir.types import DType

SCHEMA = "flagmega.routed-expert-program/v1"
JIT_MODULE = "flagmega.runtime.backends.triton.kernels.portable.routed_experts"

PROGRAMS = {
    "routed_experts_hidden_q8": ("cuda_q8_v1", "hidden_q8_cuda_v1"),
    "routed_experts_gather": ("mapped_simt_v1", "gather_mapped_experts"),
    "routed_experts_gate_up": ("dp4a_q8_v1", "routed_project"),
    "routed_experts_swiglu_q8": ("cuda_q8_v1", "swiglu_q8_cuda_v1"),
    "routed_experts_down": ("dp4a_q8_v1", "routed_project"),
    "routed_experts_nvfp4_gate_up": ("nvfp4_simt_v1", "routed_project_nvfp4"),
    "routed_experts_nvfp4_down": ("nvfp4_simt_v1", "routed_project_nvfp4"),
    "routed_experts_combine": ("ordered_fp32_v1", "routed_combine"),
}



def implementations():
    yield TritonImplementation(
        f"tir.{GROUPED_FAMILY}.{VARIANT}", GROUPED_FAMILY, VARIANT,
        {"num_warps": 4, "enable_fp_fusion": False}, {"encoding": None},
        facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
    )
    for family, (variant, _) in PROGRAMS.items():
        encodings = PROJECTIONS[family][1] if family in PROJECTIONS else (None,)
        for encoding in encodings:
            suffix = f".{encoding.lower()}" if encoding else ""
            parameters = {"num_warps": 4, "enable_fp_fusion": False}
            if family in NVFP4_TILE_ROWS:
                parameters["vectorized"] = True
            if family == "routed_experts_gather":
                parameters["copy_tile_bytes"] = NVFP4_COPY_TILE_BYTES
            if variant != "nvfp4_simt_v1":
                parameters["q8_profile"] = PACKET_PROFILE
            if encoding:
                parameters["weight_encoding"] = encoding
            yield TritonImplementation(
                f"tir.{family}.{variant}{suffix}", family, variant, parameters, {"encoding": encoding},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            )




def _validate(raw):
    family = raw["family"]
    stage = NATIVE_FAMILIES[family]
    variant, _ = PROGRAMS[family]
    parameters = raw["parameters"]
    vectorized = parameters.get("vectorized")
    copy_tile_bytes = parameters.get("copy_tile_bytes")
    if (raw["semantic_op"] != stage.op_name or raw["variant"] != variant
            or raw["execution_kind"] != "local_shard"
            or parameters.get("q8_profile") != (None if variant == "nvfp4_simt_v1" else PACKET_PROFILE)
            or parameters.get("num_warps") != 4 or parameters.get("enable_fp_fusion") is not False
            or vectorized is not None and (family not in NVFP4_TILE_ROWS or vectorized is not True)
            or copy_tile_bytes is not None
            and (family != "routed_experts_gather" or copy_tile_bytes != NVFP4_COPY_TILE_BYTES)):
        raise CodegenError(f"{family} requires its versioned SM120 candidate.")
    inputs = [(parameter.name, dtype, alignment) for parameter, (dtype, _, alignment) in
              zip(stage.input_parameters, stage.operands, strict=True)]
    symbolic = family == "routed_experts_combine"
    if symbolic and raw["inputs"][0]["buffers"][0]["abi"]["scalar_dtype"] == "bfloat16":
        name, _, alignment = inputs[0]
        inputs[0] = name, DType.BFLOAT16, alignment
    types = _validate_group(raw["inputs"], inputs, symbolic=symbolic)
    result, = _validate_group(raw["outputs"], [("result", stage.result_dtype, stage.result_alignment)],
                              symbolic=symbolic)
    try:
        attrs = stage.normalize_attrs(raw["semantic_attrs"])
        inferred = stage.infer_type(tuple(SimpleNamespace(type=value) for value in types), attrs)
    except IRSchemaError as error:
        raise CodegenError(f"Invalid {family} operand geometry: {error}") from error
    if result != inferred or parameters.get("weight_encoding") != encoding_for(family, attrs):
        raise CodegenError(f"{family} result or weight encoding disagrees with its typed operands.")
    if raw.get("workspaces"):
        raise CodegenError(f"{family} has no private workspaces.")


def _validate_group(bindings, specs, *, symbolic=False):
    from flagmega.codegen.triton.renderers.common import _logical_dimensions, dense_token_abi

    if tuple(arg["formal"] for arg in bindings) != tuple(name for name, _, _ in specs):
        raise CodegenError("Routed experts require the ordered native formals.")
    result = []
    for arg, (name, dtype, alignment) in zip(bindings, specs, strict=True):
        if len(arg.get("buffers", ())) != 1:
            raise CodegenError(f"Routed expert formal {name} requires one buffer.")
        binding, = arg["buffers"]
        abi = binding["abi"]
        shape = tuple(abi["local_capacity_shape"])
        if symbolic:
            dense_token_abi(abi, dtype.value)
        if (not shape or any(type(dim) is not int or dim <= 0 for dim in shape)
                or not symbolic and (tuple(abi["logical_shape"]) != shape
                    or tuple(str(d) for d in abi["active_shape_expressions"]) != tuple(map(str, shape)))
                or abi["scalar_dtype"] != dtype.value or abi["scalar_itemsize"] != dtype.itemsize
                or abi.get("scalar_lane_count") != 1 or abi.get("scalar_lane_shape")
                or tuple(abi["scalar_storage_strides"]) != tuple(prod(shape[i + 1:]) for i in range(len(shape)))
                or abi.get("owner_count", 1) != 1 or abi.get("component_stride_scalar_elements", 0)
                or abi.get("pool_scope_stride_bytes", 0) or abi.get("memory_sharing_scope", "chip") != "chip"
                or "view_byte_offset" in abi or binding.get("address_arguments")
                or abi.get("alignment_bytes", 0) < alignment or abi["alignment_bytes"] % alignment
                or abi.get("pool_byte_offset", 0) % alignment):
            raise CodegenError(f"Invalid routed expert physical ABI for {name}.")
        result.append(tensor_type(dtype, _logical_dimensions(abi) if symbolic else shape))
    return tuple(result)


def _shape(arg):
    return arg["buffers"][0]["abi"]["local_capacity_shape"]






def _encode(raw):
    from flagmega.codegen.triton.renderers.common import _pointer

    family = raw["family"]
    if family == GROUPED_FAMILY:
        return encode_grouped(raw, SCHEMA)
    _, entry = PROGRAMS[family]
    attrs = NATIVE_FAMILIES[family].normalize_attrs(raw["semantic_attrs"])
    inputs = {arg["formal"]: arg for arg in raw["inputs"]}
    output, = raw["outputs"]
    grid, constants = routed_launch(family, attrs, {name: _shape(arg) for name, arg in inputs.items()}, _shape(output),
                              raw["parameters"])
    pointers = [_pointer(arg["buffers"][0]) for arg in inputs.values()]
    if family == "routed_experts_down":
        pointers.append("None")
    pointers.append(_pointer(output["buffers"][0]))
    return {"schema": SCHEMA, "jit_module": JIT_MODULE, "jit_entry": entry,
            "pointers": pointers, "constexprs": constants, "routed_grid": list(grid),
            **({"nvfp4_cache_top_k": _shape(inputs["ids"])[1]}
               if family == "routed_experts_gather" and attrs.get("gate_weight_encoding") == "NVFP4" else {})}


def expert_cache_phases(program, launch, layout, full_k_down, overlap_gather=False, overlap_hits=False,
                        dynamic_slots=None, ranked_victims=False, decode_tuning=False):
    calls = program["render_calls"]
    if full_k_down and len(calls) == 1 and calls[0]["family"] == "routed_experts_nvfp4_down":
        call, = calls
        constants = call["constexprs"]
        if constants.get("BLOCK_K") == 128 and constants["WIDTH"] == 512 and constants["ROWS"] % 16 == 0:
            geometry = {"grid": [constants["ROWS"] // 16, constants["TOP_K"], 1]}
            tuned = dict(call, constexprs=dict(constants, BLOCK_K=512, TILE_ROWS=16))
            program = {**program, **geometry, "render_calls": [tuned]}
            launch = {**launch, **geometry}
            calls = [tuned]
    if overlap_hits and layout is not None and len(calls) == 1 and calls[0]["family"] in NVFP4_TILE_ROWS:
        call, = calls
        parent = program["symbol"]
        if (len(program["entry_events"]) != 1 or program["pipeline_schedule"] is not None
                or program["device_functions"] or launch["requires_grid_wide_sync"]):
            raise CodegenError("NVFP4 cache hit and miss phases require isolated projections.")
        for phase, value in (("hit", 1), ("miss", 2)):
            geometry = {"symbol": f"{parent}_{phase}"}
            constants = dict(call["constexprs"], CACHE_LAYERS=layout["num_layers"], CACHE_PHASE=value)
            if phase == "miss":
                geometry["grid"] = [launch["grid"][0], 1, launch["grid"][2]]
            elif (decode_tuning and constants.get("PREACTIVATED")
                  and constants["WIDTH"] == 512 and constants["TILE_ROWS"] == 16):
                constants["TILE_ROWS"] = 8
                geometry.update(grid=[2 * launch["grid"][0], *launch["grid"][1:]], maxnreg=64)
            elif (decode_tuning and constants.get("PREACTIVATED")
                  and constants["GATE_UP"] and constants["BLOCK_K"] == 512):
                geometry["maxnreg"] = 80
            yield ({**program, **geometry, "phased_parent": parent,
                    "render_calls": [dict(call, constexprs=constants)]},
                   {**launch, **geometry, "expert_projection_phase": phase})
        return
    if layout is None or len(calls) != 1 or not 0 < calls[0].get("nvfp4_cache_top_k", 0) <= 32:
        yield program, launch
        return
    call, = calls
    parent = program["symbol"]
    if (len(program["entry_events"]) != 1 or program["pipeline_schedule"] is not None
            or program["device_functions"] or launch["requires_grid_wide_sync"]):
        raise CodegenError("NVFP4 cache planning requires an isolated gather launch.")
    constants = dict(call["constexprs"], NUM_LAYERS=layout["num_layers"], TOP_K=call["nvfp4_cache_top_k"])
    plan_constants = {key: value for key, value in constants.items() if key != "COPY_TILE_BYTES"}
    if dynamic_slots is not None:
        plan_constants["SLOT_TILE"] = max(32, 1 << (dynamic_slots - 1).bit_length()) if dynamic_slots else 0
    if ranked_victims:
        plan_constants["RANKED_VICTIMS"] = True
    geometry = dict(symbol=f"{parent}_cache_plan", grid=[1, 1, 1], num_warps=1)
    yield ({**program, **geometry, "phased_parent": parent,
            "render_calls": [dict(call, jit_entry="plan_expert_cache", constexprs=plan_constants)]},
           {**launch, **geometry, "expert_cache_phase": "plan"})
    geometry = {"grid": [launch["grid"][0], 1, 1]}
    if overlap_gather:
        geometry = {"grid": [8, 1, 1], "num_warps": 8}
        constants["COPY_CTAS"] = 8
        constants["COPY_TILE_BYTES"] = 8192
    yield ({**program, **geometry, "phased_parent": parent, "render_calls": [dict(call, constexprs=constants)]},
           {**launch, **geometry, "expert_cache_phase": "copy"})


def register():
    from flagmega.codegen.triton.renderers.common import register_family_encoder

    for family in NATIVE_FAMILIES:
        validator = validate_grouped if family == GROUPED_FAMILY else _validate
        register_family_encoder(family, _encode, schema=SCHEMA, validate_raw=validator)
