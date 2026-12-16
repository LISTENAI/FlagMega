# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Make the selected Ascend Q4_0 bank layout part of its readonly recipe."""

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import (
    DType, DistributedType, Node, TensorType, get_definition, kernel_dispatch_for_call, logical_type,
    tensor_type,
)
from flagmega.ir.distributed_type import SBP
from flagmega.ir.ops.math._quantized import BLOCK_BYTES
from flagmega.ir.tir.kernel_definition import replace_kernel_callables, replace_kernel_dispatch
from flagmega.passes.constants import freeze_constant_islands, thaw_constant_islands
from .canonicalize_planar_q4_weights import _replace_weight_distribution


Q4_BLOCK_BYTES = BLOCK_BYTES["Q4_0"]
F16_CODE_BLOCK_BYTES = 2 * (Q4_BLOCK_BYTES - 2) + 2


ROUTED_Q4_WEIGHT_ARGUMENTS = {
    "nn.routed_bank_gate_up": ("gate_weight", "up_weight"),
    "nn.routed_bank_down": ("down_weight",),
}


def routed_planar_tile_n(parameters, rows, width):
    """Use the tiled layout when the row tiles and activation hoist fit."""
    tile_n = parameters.get("planar_q4_0_tile_n")
    return tile_n if tile_n and rows % tile_n == 0 and width <= 8192 else None


def _has_packable_type(node):
    if isinstance(node.type, DistributedType) and (
        node.type.partial is not None
        or any(policy != SBP.broadcast() for policy in node.type.axis_policies)
    ):
        return False
    value = logical_type(node.type)
    block_bytes = F16_CODE_BLOCK_BYTES if node.metadata.get("planar_q4_0_fp16_codes") else Q4_BLOCK_BYTES
    return (isinstance(value, TensorType) and value.rank == 3 and value.dtype == DType.UINT8
            and all(dim.is_fixed for dim in value.shape) and value.shape[-1].fixed_value % block_bytes == 0)


def planar_routed_q4_bindings(module, consumer, index, *, parameters=None):
    """Find the call operands to pack, or return None for runtime weights."""
    value = module.node_map[consumer.inputs[index]]
    if not _has_packable_type(value):
        return None
    if value.op == "builtin.const_asset":
        return ((consumer.id, index),)
    if value.op != "builtin.var":
        return None

    # Outlined layers share a compiled kernel and need the same layout at
    # every invocation. A parameter used by another operation cannot change
    # layouts without also changing that operation's calling convention.
    owners = [function for function in module.functions if value.id in function.parameters]
    if len(owners) != 1 or owners[0].name == module.entry:
        return None
    owner, = owners
    uses = [(node.id, ordinal) for node in module.nodes for ordinal, operand in enumerate(node.inputs)
            if operand == value.id]
    if uses != [(consumer.id, index)] or any(value.id in function.outputs for function in module.functions):
        return None
    ordinal = owner.parameters.index(value.id)
    calls = [node for node in module.nodes if node.attrs.get("callee") == owner.name]
    if not calls or any(node.op not in {"builtin.call", "tir.call"} for node in calls):
        return None
    bindings = []
    for call in calls:
        leaves = planar_routed_q4_bindings(module, call, ordinal, parameters=parameters)
        if leaves is None:
            return None
        bindings.extend(leaves)
    if parameters is not None:
        parameters.add(value.id)
    return tuple(bindings)


def _fp16_bank_type(source_type):
    experts, rows, row_bytes = logical_type(source_type).shape
    blocks = row_bytes.fixed_value // Q4_BLOCK_BYTES
    tensor = tensor_type("uint8", (experts, rows, blocks * F16_CODE_BLOCK_BYTES))
    return replace(source_type, tensor=tensor) if isinstance(source_type, DistributedType) else tensor


def _fp16_dispatch(function, dispatch, indices):
    physical = dispatch.microkernel.parameters
    semantic = dispatch.semantic_parameters
    types = {}
    for index in indices:
        parameter = function.runtime_parameters[index]
        bank_type = _fp16_bank_type(parameter.type)
        types[parameter.name] = bank_type
        physical = _replace_weight_distribution(physical, bank_type, index)
        semantic = _replace_weight_distribution(semantic, bank_type, index)
    parameters = tuple(replace(param, type=types[param.name]) if param.name in types else param
                       for param in function.parameters)
    dispatch = replace(dispatch, microkernel=replace(dispatch.microkernel, parameters=physical),
                       semantic_parameters=semantic)
    return replace_kernel_dispatch(function, dispatch, parameters=parameters)


def canonicalize_planar_routed_q4_weights(module):
    calls = {}
    layouts = {}
    parameter_ids = set()
    definitions = dict(module.kernel_callable_map)
    for node in module.nodes:
        dispatch = kernel_dispatch_for_call(module, node)
        if dispatch is None or dispatch.microkernel is None:
            continue
        names = ROUTED_Q4_WEIGHT_ARGUMENTS.get(dispatch.semantic_op)
        if (names is None or dispatch.semantic_attrs.get("weight_encoding") != "Q4_0"
                or dispatch.microkernel.parameters.get("planar_q4_0") is not True):
            continue
        parameters = dispatch.microkernel.parameters
        fp16 = parameters.get("planar_q4_0_fp16_codes", False)
        indices = tuple(dispatch.arguments.index(name) for name in names)
        retype = False
        for index in indices:
            forwarded = set()
            bindings = planar_routed_q4_bindings(module, node, index, parameters=forwarded)
            if bindings is None:
                raise IRVerificationError(
                    "A planar routed Q4_0 kernel requires a frozen, fully broadcast expert bank.",
                    stage=module.stage, node_id=node.id,
                )
            for call, ordinal in bindings:
                source = module.node_map[module.node_map[call].inputs[ordinal]]
                _, rows, row_bytes = (dim.fixed_value for dim in logical_type(source.type).shape)
                existing_fp16 = bool(source.metadata.get("planar_q4_0_fp16_codes"))
                block_bytes = F16_CODE_BLOCK_BYTES if existing_fp16 else Q4_BLOCK_BYTES
                tile_n = routed_planar_tile_n(parameters, rows, row_bytes // block_bytes * 32)
                layout = tile_n, fp16
                if (layouts.setdefault(source.id, layout) != layout or (fp16 and tile_n is None)
                        or (source.metadata.get("planar_q4_0")
                            and (source.metadata.get("planar_q4_0_tile_n"), existing_fp16) != layout)):
                    raise IRVerificationError(
                        "Routed Q4_0 consumers of the same expert bank require matching planar layouts.",
                        stage=module.stage, node_id=source.id,
                    )
                if not source.metadata.get("planar_q4_0"):
                    calls.setdefault(call, {})[ordinal] = layout
                    if fp16:
                        parameter_ids.update(forwarded)
                        retype = True
        if retype:
            callee = node.attrs["callee"]
            definitions[callee] = _fp16_dispatch(module.kernel_callable_map[callee], dispatch, indices)
    if not calls:
        return module

    opened = thaw_constant_islands(module)
    nodes = []
    packed = {}
    occupied = set(opened.node_map)

    def add(source, suffix, op, inputs, attrs, *, metadata=None):
        stem = f"{source.id}.planar_q4_0.{suffix}"
        identity = stem
        ordinal = 0
        while identity in occupied:
            ordinal += 1
            identity = f"{stem}.{ordinal}"
        occupied.add(identity)
        prepared = get_definition(op).prepare(inputs, attrs)
        new = Node(identity, op, tuple(node.id for node in inputs), prepared.result_type,
                   prepared.effect, prepared.attrs, metadata or {})
        nodes.append(new)
        return new

    def pack(source, tile_n, fp16):
        experts, rows, row_bytes = (dim.fixed_value for dim in logical_type(source.type).shape)
        blocks = row_bytes // Q4_BLOCK_BYTES
        interleaved = add(source, "blocks", "tensors.reshape", (source,), {"shape": (experts, rows, blocks, Q4_BLOCK_BYTES)})
        codes = add(source, "codes", "tensors.slice", (interleaved,), {"axes": (3,), "starts": (2,), "ends": (Q4_BLOCK_BYTES,)})
        scales = add(source, "scales", "tensors.slice", (interleaved,), {"axes": (3,), "starts": (0,), "ends": (2,)})
        metadata = {**source.metadata, "planar_q4_0": True}
        if tile_n is not None:
            codes = add(source, "code_tiles", "tensors.reshape", (codes,),
                        {"shape": (experts, rows // tile_n, tile_n, blocks, 16)})
            scales = add(source, "scale_tiles", "tensors.reshape", (scales,),
                         {"shape": (experts, rows // tile_n, tile_n, blocks, 2)})
            codes = add(source, "tiled_codes", "tensors.permute", (codes,), {"axes": (0, 1, 3, 4, 2)})
            scales = add(source, "tiled_scales", "tensors.permute", (scales,), {"axes": (0, 1, 3, 2, 4)})
            metadata["planar_q4_0_tile_n"] = tile_n
        code_bytes = 16
        if fp16:
            codes = add(source, "f16_codes", "tensors.encode_u8_as_f16", (codes,), {})
            codes = add(source, "f16_code_bytes", "tensors.bitcast", (codes,), {"dtype": "uint8"})
            code_bytes *= 2
            metadata["planar_q4_0_fp16_codes"] = True
        code_plane = add(source, "code_plane", "tensors.reshape", (codes,),
                         {"shape": (experts, rows * blocks * code_bytes)})
        scale_plane = add(source, "scale_plane", "tensors.reshape", (scales,), {"shape": (experts, rows * blocks * 2)})
        planes = add(source, "planes", "tensors.concat", (code_plane, scale_plane), {"axis": 1})
        result = add(source, "bank", "tensors.reshape", (planes,), {"shape": (experts, rows, blocks * (code_bytes + 2))}, metadata=metadata)
        expected_type = _fp16_bank_type(source.type) if fp16 else source.type
        if result.type != expected_type:
            raise IRVerificationError("Planar Q4_0 packing changed the bank ABI.", stage=module.stage,
                                      node_id=source.id)
        return result.id

    for node in opened.nodes:
        if node.id in parameter_ids:
            node = replace(node, type=_fp16_bank_type(node.type),
                           metadata={**node.metadata, "planar_q4_0_fp16_codes": True})
        indices = calls.get(node.id)
        if indices is None:
            nodes.append(node)
            continue
        inputs = list(node.inputs)
        for index in sorted(indices):
            source = opened.node_map[inputs[index]]
            if source.id not in packed:
                packed[source.id] = pack(source, *indices[index])
            inputs[index] = packed[source.id]
        nodes.append(replace(node, inputs=tuple(inputs)))
    return freeze_constant_islands(replace_kernel_callables(opened, definitions.values(), nodes=tuple(nodes)))
