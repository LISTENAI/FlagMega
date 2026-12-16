# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialize the selected planar Q4_0 layout in readonly data recipes."""

from collections import Counter, defaultdict
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import (
    DistributedType, DType, IRModule, Node, SBP, TensorLayout, TensorType, get_definition,
    kernel_dispatch_of, logical_type, tensor_type,
)
from flagmega.ir.ops.math._quantized import BLOCK_BYTES
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.ops.nn.residual.gated_residual_inject import GatedResidualInject
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import SwigluBlockScaledMatMul
from flagmega.ir.tir.kernel_definition import replace_kernel_callables, replace_kernel_dispatch
from flagmega.passes.constants import ConstantPhase, constant_phase, freeze_constant_islands, thaw_constant_islands
from flagmega.passes.functions.graph import callee_first_functions


_WEIGHT_INDEX = BlockScaledMatMul.weight.input_index
_SHARED_WEIGHTS = {
    SwigluBlockScaledMatMul.op_name: (
        SwigluBlockScaledMatMul.gate_weight.input_index, SwigluBlockScaledMatMul.up_weight.input_index,
    ),
    GatedResidualInject.op_name: (GatedResidualInject.down_projection.input_index,),
}
_FP16_CODES = "tiled_transposed_f16_codes"
_TILED = {"tiled_transposed", _FP16_CODES}
_FP16_CODE_BLOCK_BYTES = 2 * (BLOCK_BYTES["Q4_0"] - 2) + 2


def _parameter_arguments(module):
    callers = defaultdict(list)
    region_names = set()
    for node in module.nodes:
        if node.op in {"builtin.call", "tir.call"} and node.attrs["callee"] in module.function_map:
            callers[node.attrs["callee"]].append(node)
        elif node.op == "control.for":
            region_names.add(node.attrs["callee"])
    return {
        parameter: (function.name, index, tuple(callers[function.name]))
        for function in module.functions
        if function.name != module.entry and function.name not in region_names and callers[function.name]
        for index, parameter in enumerate(function.parameters)
    }


def _is_readonly_weight(module, weight_id, parameters, visiting=frozenset()):
    if weight_id in visiting:
        return False
    node = module.node_map[weight_id]
    definition = get_definition(node.op)
    if definition.constant_source:
        return True
    visiting = visiting | {weight_id}
    if weight_id in parameters:
        _, index, callers = parameters[weight_id]
        return all(_is_readonly_weight(module, caller.inputs[index], parameters, visiting) for caller in callers)
    # A derived value can be repacked where it is defined only if its whole
    # recipe is constant in that scope. Direct parameter bindings are handled above.
    return (
        node.op == "distributed.sharded_view"
        or (node.inputs and node.effect.is_pure and definition.const_evaluable and definition.deterministic)
    ) and all(_is_readonly_weight(module, value, {}, visiting) for value in node.inputs)


def is_planar_q4_weight_candidate(module, weight_id):
    """A projection needs a dense, unsharded or replicated packed RHS."""
    value = module.node_map[weight_id].type
    if isinstance(value, DistributedType) and any(policy != SBP.broadcast() for policy in value.axis_policies):
        return False
    return planar_q4_0_weight_layout(module, weight_id, "matrix") == "matrix"


def planar_q4_0_weight_layout(module, weight_id, preferred_layout="row", tile_n=None, *, parameters=None):
    """Return the storage layout available to a constant-weight candidate."""
    node = module.node_map[weight_id]
    tensor = logical_type(node.type)
    existing = node.metadata.get("planar_q4_0_layout")
    block_bytes = _FP16_CODE_BLOCK_BYTES if existing == _FP16_CODES else BLOCK_BYTES["Q4_0"]
    if (preferred_layout not in {"row", "matrix", *_TILED}
            or not isinstance(tensor, TensorType) or tensor.dtype != DType.UINT8 or tensor.rank != 2
            or tensor.layout != TensorLayout()
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in tensor.shape)
            or tensor.shape[1].fixed_value % block_bytes):
        return None
    layout = preferred_layout
    if layout in _TILED:
        if type(tile_n) is not int or tile_n <= 0:
            return None
        if tensor.shape[0].fixed_value % tile_n:
            layout = "row"
    if isinstance(node.type, DistributedType):
        row_policy, byte_policy = node.type.axis_policies
        if byte_policy != SBP.broadcast() or node.type.partial is not None:
            return None
        if row_policy != SBP.broadcast():
            layout = "row"
    if parameters is None:
        parameters = _parameter_arguments(module) if node.op == "builtin.var" else {}
    return layout if _is_readonly_weight(module, weight_id, parameters) else None


def _storage_layout(layout):
    # Both kernel ABIs use the same byte order within each output tile.
    return "tiled_transposed" if layout == "tiled_k_major" else layout


def _shared_planar_layout(function, dispatch, indices, legacy_matrix, stage):
    parameters = dispatch.microkernel.parameters
    layout = parameters.get("planar_q4_0_layout", function.attrs.get("planar_q4_0_layout"))
    swiglu = dispatch.semantic_op == SwigluBlockScaledMatMul.op_name
    weights = tuple(logical_type(function.runtime_parameters[index].type) for index in indices)
    rows = weights[0].shape[0].fixed_value
    cores = parameters["vector_cores"]
    default_tile = 16 if swiglu else 32
    if swiglu and rows >= 8 * cores:
        default_tile = 32
    if not swiglu and rows >= 32 * cores:
        groups = weights[0].shape[1].fixed_value // BLOCK_BYTES["Q4_0"]
        # A compact tile covers its complete K range within one local code panel.
        fits_panel = groups > 0 and groups & (groups - 1) == 0 and groups * 16 * 32 <= 8192
        default_tile = 32 if fits_panel and rows // 64 < cores else 64
    tile = parameters.get("planar_q4_0_tile_n", function.attrs.get("planar_q4_0_tile_n", default_tile))
    if layout == "matrix" or (layout is None and function.name in legacy_matrix):
        return "matrix", None
    if layout is not None and layout not in _TILED:
        raise IRVerificationError("Unsupported shared planar Q4_0 layout.", stage=stage)
    if type(tile) is not int or tile not in (16, 32, 64):
        raise IRVerificationError("Shared planar Q4_0 tile must have 16, 32 or 64 rows.", stage=stage)
    if layout is None:
        # Matrix rows keep all vector cores busy when tiled work is sub-wave.
        if swiglu and rows < cores * tile:
            return "matrix", None
        layout = _FP16_CODES if swiglu or default_tile == 64 else "tiled_transposed"
    if any(weight.shape[0].fixed_value % tile for weight in weights):
        return "matrix", None
    return layout, tile


def _shared_planar_dispatch(function, dispatch, layout, tile_n, indices, repacked):
    microkernel = dispatch.microkernel
    physical = {**microkernel.parameters, "planar_q4_0_layout": layout}
    if tile_n is None:
        physical.pop("planar_q4_0_tile_n", None)
    else:
        physical["planar_q4_0_tile_n"] = tile_n
    if layout == _FP16_CODES and dispatch.semantic_op == SwigluBlockScaledMatMul.op_name:
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        rows = logical_type(function.runtime_parameters[indices[0]].type).shape[0].fixed_value
        wave_rows = min(rows, tile_n * physical["vector_cores"])
        physical["task_mapping"] = TaskLaunchRecipe(wave_rows, tile_n, "ordinary").to_data()
    semantic = dispatch.semantic_parameters
    parameters = function.parameters
    if layout == _FP16_CODES and repacked:
        types = {}
        for index in indices:
            parameter = function.runtime_parameters[index]
            weight_type = _fp16_code_weight_type(parameter.type)
            types[parameter.name] = weight_type
            physical = _replace_weight_distribution(physical, weight_type, index)
            semantic = _replace_weight_distribution(semantic, weight_type, index)
        parameters = tuple(replace(param, type=types[param.name]) if param.name in types else param
                           for param in parameters)
    dispatch = replace(dispatch, microkernel=replace(microkernel, parameters=physical), semantic_parameters=semantic)
    return replace_kernel_dispatch(function, dispatch, parameters=parameters)


def canonicalize_planar_q4_weights(module: IRModule) -> IRModule:
    """Repack only the consumers whose microkernel declares a planar ABI."""
    layouts = {}
    shared_callees = set()
    # Recognize matrix recipes from checkpoints emitted before this layout
    # decision was recorded on the callable.
    packed_matrix = {node.id for node in module.nodes if node.metadata.get("planar_q4_0_layout") == "matrix"}
    legacy_matrix = {node.attrs["callee"] for node in module.nodes
                     if packed_matrix and node.op == "tir.call" and packed_matrix.intersection(node.inputs)}
    for name, function in module.kernel_callable_map.items():
        dispatch = kernel_dispatch_of(function)
        if (dispatch is None or dispatch.microkernel is None
                or dispatch.microkernel.parameters.get("planar_q4_0") is not True):
            continue
        if dispatch.semantic_op in _SHARED_WEIGHTS:
            shared_callees.add(name)
            indices = _SHARED_WEIGHTS[dispatch.semantic_op]
            layout, tile = _shared_planar_layout(function, dispatch, indices, legacy_matrix, module.stage)
            layouts[name] = layout, tile, indices
        elif (dispatch.semantic_op == "math.block_scaled_matmul"
              and dispatch.semantic_attrs.get("weight_encoding") == "Q4_0"):
            parameters = dispatch.microkernel.parameters
            projection = parameters.get("wide_schedule") == "proj"
            layout = parameters.get("planar_q4_layout", "matrix") if projection else parameters.get("planar_q4_0_layout")
            tile = parameters.get("planar_q4_tile_n") if projection else parameters["tile_n"]
            layouts[name] = _storage_layout(layout), tile, (_WEIGHT_INDEX,)
    if not layouts:
        return module

    parameter_arguments = _parameter_arguments(module)
    calls = {}
    for node in module.nodes:
        if node.op != "tir.call" or node.attrs["callee"] not in layouts:
            continue
        callee = node.attrs["callee"]
        preferred, tile_n, indices = layouts[callee]
        for index in indices:
            source_id = node.inputs[index]
            layout = planar_q4_0_weight_layout(module, source_id, preferred or "row", tile_n,
                                               parameters=parameter_arguments)
            metadata = module.node_map[source_id].metadata
            existing = _storage_layout(metadata.get("planar_q4_0_layout", metadata.get("planar_q4_layout")))
            if (layout is None or preferred not in (None, layout) or existing not in (None, layout)
                    or (existing in _TILED and metadata.get("planar_q4_0_tile_n") != tile_n)):
                raise IRVerificationError(
                    "Planar Q4_0 requires a compatible readonly weight recipe.",
                    stage=module.stage, node_id=node.id,
                )
            layouts[callee] = layout, tile_n, indices
            if existing is None:
                calls[node.id, index] = source_id, layout, tile_n if layout in _TILED else None
    definitions = dict(module.kernel_callable_map)
    repacked_callees = {module.node_map[call_id].attrs["callee"] for call_id, _ in calls}
    for name, (layout, tile_n, indices) in layouts.items():
        if layout is None:
            continue
        function = definitions[name]
        dispatch = kernel_dispatch_of(function)
        parameters = dispatch.microkernel.parameters
        if name in shared_callees:
            definitions[name] = _shared_planar_dispatch(function, dispatch, layout, tile_n, indices,
                                                        repacked=name in repacked_callees)
            continue
        if parameters.get("wide_schedule") != "proj" and parameters.get("planar_q4_0_layout") is None:
            microkernel = replace(dispatch.microkernel, parameters={**parameters, "planar_q4_0_layout": layout})
            dispatch = replace(dispatch, microkernel=microkernel)
            function = replace_kernel_dispatch(function, dispatch)
        if layout == _FP16_CODES and name in repacked_callees:
            weight = function.runtime_parameters[_WEIGHT_INDEX]
            physical_type = _fp16_code_weight_type(weight.type)
            parameters = tuple(replace(param, type=physical_type) if param.name == weight.name else param
                               for param in function.parameters)
            microkernel = dispatch.microkernel
            physical = _replace_weight_distribution(microkernel.parameters, physical_type)
            semantic = _replace_weight_distribution(dispatch.semantic_parameters, physical_type)
            dispatch = replace(dispatch, microkernel=replace(microkernel, parameters=physical),
                               semantic_parameters=semantic)
            function = replace_kernel_dispatch(function, dispatch, parameters=parameters)
        definitions[name] = function
    if not calls:
        return replace_kernel_callables(module, tuple(definitions.values()))
    refreeze = constant_phase(module) == ConstantPhase.FROZEN
    if refreeze:
        module = thaw_constant_islands(module)
    occupied = set(module.node_map)
    materialized = {}
    helpers_before = defaultdict(list)
    parameters_after = defaultdict(list)
    extra_parameters = defaultdict(list)
    extra_arguments = defaultdict(list)
    rewritten_parameters = defaultdict(list)

    def materialize(source_id, layout, tile_n, consumer):
        key = source_id, layout, tile_n
        if key in materialized:
            return materialized[key]
        source = module.node_map[source_id]
        existing = _storage_layout(source.metadata.get("planar_q4_0_layout", source.metadata.get("planar_q4_layout")))
        if existing is not None:
            if (existing, source.metadata.get("planar_q4_0_tile_n")) != (layout, tile_n):
                raise IRVerificationError("Conflicting planar Q4_0 layouts for a readonly argument.",
                                          stage=module.stage, node_id=source_id)
            return source_id
        if source_id in parameter_arguments:
            callee, index, callers = parameter_arguments[source_id]
            identifier = _claim_id(f"{source_id}.planar_q4_0", occupied)
            metadata = _layout_metadata(source, layout, tile_n)
            physical_type = _fp16_code_weight_type(source.type) if layout == _FP16_CODES else source.type
            parameters_after[source_id].append(replace(source, id=identifier, type=physical_type, metadata=metadata))
            extra_parameters[callee].append(identifier)
            rewritten_parameters[source_id].append(identifier)
            for call in callers:
                extra_arguments[call.id].append(materialize(call.inputs[index], layout, tile_n, call.id))
        else:
            packed, helpers = _make_planar_weights(source, layout, tile_n, occupied)
            helpers_before[consumer].extend(helpers)
            identifier = packed.id
        materialized[key] = identifier
        return identifier

    replacements = defaultdict(dict)
    for (call_id, index), spec in calls.items():
        replacements[call_id][index] = materialize(*spec, call_id)
    nodes = []
    for node in module.nodes:
        nodes.extend(helpers_before.get(node.id, ()))
        inputs = list(node.inputs)
        for index, source in replacements.get(node.id, {}).items():
            inputs[index] = source
        inputs.extend(extra_arguments.get(node.id, ()))
        nodes.append(replace(node, inputs=tuple(inputs)) if tuple(inputs) != node.inputs else node)
        nodes.extend(parameters_after.get(node.id, ()))
    functions = tuple(replace(function, parameters=(*function.parameters, *extra_parameters[function.name]))
                      if function.name in extra_parameters else function for function in module.functions)
    # Drop the native argument when its planar replacement is the sole use.
    # Process callees first so forwarded native arguments can also disappear.
    if rewritten_parameters:
        updated = replace_kernel_callables(module, definitions.values(), nodes=tuple(nodes), functions=functions)
        uses = Counter(value for node in nodes for value in node.inputs)
        uses.update(value for function in functions for value in function.outputs)
        callers = defaultdict(list)
        for node in nodes:
            if node.op in {"builtin.call", "tir.call"} and node.attrs["callee"] in module.function_map:
                callers[node.attrs["callee"]].append(node)
        updated_functions = {}
        replacements_by_call = {}
        removed_parameters = set()
        for function in callee_first_functions(updated):
            dead = {p: rewritten_parameters[p][0] for p in function.parameters
                    if p in rewritten_parameters and uses[p] == 0}
            if not dead:
                continue
            removed_parameters.update(dead)
            moved = set(dead.values())
            parameters = tuple(dead.get(p, p) for p in function.parameters if p not in moved)
            updated_functions[function.name] = replace(function, parameters=parameters)
            for node in callers[function.name]:
                bound = dict(zip(function.parameters, node.inputs, strict=True))
                uses.subtract(bound[p] for p in dead)
                replacements_by_call[node.id] = tuple(bound[p] for p in parameters)
        nodes = [replace(node, inputs=replacements_by_call[node.id])
                 if node.id in replacements_by_call else node for node in nodes if node.id not in removed_parameters]
        functions = tuple(updated_functions.get(function.name, function) for function in functions)
    result = replace_kernel_callables(module, definitions.values(), nodes=tuple(nodes), functions=functions)
    return freeze_constant_islands(result) if refreeze else result


def _claim_id(prefix, occupied):
    identifier = prefix
    index = 0
    while identifier in occupied:
        index += 1
        identifier = f"{prefix}.{index}"
    occupied.add(identifier)
    return identifier


def _layout_metadata(source, layout, tile_n):
    metadata = {**source.metadata, "planar_q4_0_layout": layout}
    if tile_n is not None:
        metadata["planar_q4_0_tile_n"] = tile_n
    return metadata


def _fp16_code_weight_type(weight):
    rows, row_bytes = logical_type(weight).shape
    blocks = row_bytes.fixed_value // BLOCK_BYTES["Q4_0"]
    tensor = tensor_type("uint8", (rows, blocks * _FP16_CODE_BLOCK_BYTES))
    return replace(weight, tensor=tensor) if isinstance(weight, DistributedType) else tensor


def _replace_weight_distribution(parameters, weight_type, index=_WEIGHT_INDEX):
    if "distribution" not in parameters:
        return parameters
    distribution = parameters["distribution"]
    inputs = list(distribution["input_types"])
    inputs[index] = weight_type
    return {**parameters, "distribution": {**distribution, "input_types": tuple(inputs)}}


def _make_planar_weights(source, layout, tile_n, occupied):
    helpers = []

    def emit(op, suffix, inputs, **attrs):
        identifier = _claim_id(f"{source.id}.planar_q4_0.{suffix}", occupied)
        definition = get_definition(op)
        prepared = definition.prepare(inputs, attrs)
        node = Node(identifier, op, tuple(value.id for value in inputs), prepared.result_type,
                    prepared.effect, prepared.attrs)
        helpers.append(node)
        return node

    rows, row_bytes = (dim.fixed_value for dim in logical_type(source.type).shape)
    block_bytes = BLOCK_BYTES["Q4_0"]
    blocks = row_bytes // block_bytes
    grouped = emit("tensors.reshape", "blocks", (source,), shape=(rows, blocks, block_bytes))
    codes = emit("tensors.slice", "codes", (grouped,), starts=(2,), ends=(block_bytes,), axes=(2,))
    scales = emit("tensors.slice", "scales", (grouped,), starts=(0,), ends=(2,), axes=(2,))
    code_bytes, scale_bytes = blocks * (block_bytes - 2), blocks * 2
    if layout in _TILED:
        codes = emit("tensors.reshape", "code_tiles", (codes,),
                     shape=(rows // tile_n, tile_n, blocks, block_bytes - 2))
        scales = emit("tensors.reshape", "scale_tiles", (scales,), shape=(rows // tile_n, tile_n, blocks, 2))
        codes = emit("tensors.permute", "transposed_codes", (codes,), axes=(0, 2, 3, 1))
        scales = emit("tensors.permute", "transposed_scales", (scales,), axes=(0, 2, 1, 3))
    if layout == _FP16_CODES:
        codes = emit("tensors.encode_u8_as_f16", "f16_codes", (codes,))
        codes = emit("tensors.bitcast", "f16_code_bytes", (codes,), dtype="uint8")
        code_bytes *= 2
    if layout in {"matrix", *_TILED}:
        codes = emit("tensors.reshape", "code_plane", (codes,), shape=(rows * code_bytes,))
        scales = emit("tensors.reshape", "scale_plane", (scales,), shape=(rows * scale_bytes,))
        packed = emit("tensors.concat", "planes", (codes, scales), axis=0)
        packed = emit("tensors.reshape", "weight", (packed,), shape=(rows, code_bytes + scale_bytes))
    else:
        codes = emit("tensors.reshape", "code_rows", (codes,), shape=(rows, code_bytes))
        scales = emit("tensors.reshape", "scale_rows", (scales,), shape=(rows, scale_bytes))
        packed = emit("tensors.concat", "weight", (codes, scales), axis=1)
    expected = _fp16_code_weight_type(source.type) if layout == _FP16_CODES else source.type
    if packed.type != expected:
        raise IRVerificationError(f"Planar Q4_0 changed the ABI type of {source.id!r}.")
    packed = replace(packed, metadata=_layout_metadata(source, layout, tile_n))
    helpers[-1] = packed
    return packed, helpers
