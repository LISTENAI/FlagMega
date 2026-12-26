# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse projection column copies and eight-row activation preparation."""

from collections import defaultdict
from dataclasses import replace

from flagmega.abi.programs.prefill_projection import hc8_collapse_prefill_tile
from flagmega.codegen.triton.programs.q8_epilogue import _call_field
from flagmega.dialects.quantized.q6_k_q8_1.ops.prepare import Q6KQ8_1Prepare
from flagmega.ir import DistributedType, NoneType, TensorType, TupleType, ceil_div, tensor_type
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.data_type import DType, VectorType
from flagmega.ir.types.distributed_inference import all_broadcast
from flagmega.rules.neutral.helpers.utility import make_node


def _semantic(node):
    return node.attrs.get("semantic_op") if node.op == "tir.kernel" else None


from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import is_bounded_rows


def _parameters(node):
    return node.attrs.get("parameters", node.attrs.get("semantic_parameters", {}))


def _configure(node, **updates):
    key = "parameters" if "parameters" in node.attrs else "semantic_parameters"
    params = {**_parameters(node), **updates}
    if "distribution" in params:
        params["distribution"] = {**params["distribution"], "output_type": node.type}
    return replace(node, attrs={**node.attrs, key: params})


def _rows(value_type, *, verify=True):
    if isinstance(value_type, DistributedType) and (
        not all_broadcast(value_type) or value_type.partial is not None
        or any(size != 1 for size in value_type.placement.hierarchy)
    ):
        return None
    value = getattr(value_type, "tensor", value_type)
    if isinstance(value, TensorType) and value.rank == 2 and value.shape[1].is_fixed and (
        is_bounded_rows(value.shape[0], max_rows=MAX_SMALL_T) if verify else (
            value.shape[0].minimum is not None and value.shape[0].minimum >= 2 and value.shape[0].maximum > 8
        )
    ):
        return value


def _is_q6_verify(node):
    params = _parameters(node)
    return params.get("verify_m8") and params.get("variant") == "prefill_mma"


def _q8_producer(source, nodes):
    producer = source
    if source.op == "builtin.get_item" and source.attrs["index"] == 0:
        producer = nodes[source.inputs[0]]
    params = _parameters(producer)
    if (_is_q6_verify(producer) and producer.attrs["semantic_attrs"].get("paired_swiglu")
            and producer is source):
        return producer
    if source.op == "tir.buffer_view" and source.attrs.get("alias_kind") == "reshape":
        attention = nodes[source.inputs[0]]
        value = getattr(attention.type, "tensor", attention.type)
        if (_semantic(attention) == "nn.dsa_paged_attention_gated"
                and _parameters(attention).get("variant") == "sm120_paged_flash"
                and isinstance(value, TensorType) and value.rank == 3
                and is_bounded_rows(value.shape[0], max_rows=MAX_SMALL_T) and value.shape[-1].is_fixed):
            return attention
    if params.get("hc8_verify_m8") or (
        params.get("hc8_pre_mix_rows") and producer is not source
    ) or (params.get("variant") == "sm120_token_scan" and params.get("transactional_verify")
          and producer is not source):
        return producer


def _pack_producer(producer, source, nodes, users, replacements):
    packed_id = producer.id + ".verify_q8"
    fused_id = producer.id + ".verify_epilogue"
    if packed_id in nodes or fused_id in nodes:
        return None
    (selected,) = replacements.get(producer.id, (producer,))
    packed_type = Q6KQ8_1Prepare.infer_type((source,), {"k": _rows(source.type).shape[1].fixed_value})
    fields = producer.type.fields if isinstance(producer.type, TupleType) else (producer.type,)
    if isinstance(producer.type, TupleType):
        if any(user is None or user.op != "builtin.get_item" for user in users[producer.id]):
            return None
        fused_id = producer.id
    retain = (_semantic(producer) != "nn.gdn_recurrent_core"
              or any(user.id != source.id and user.attrs["index"] == 0 for user in users[producer.id])
              or any(user is None or not _is_q6_verify(user) or user.inputs[0] != source.id
                     for user in users[source.id]))
    index = len(fields)
    if not retain:
        # Keep the state field at its existing index and replace the dead float field.
        index = 0
        fields = (packed_type, *fields[1:])
        replacements[source.id] = ()
        result_type = TupleType(fields)
    else:
        result_type = TupleType((*fields, packed_type))
    schedule = {"verify_q8_token_quads": True} if _is_q6_verify(producer) else {}
    fused = _configure(replace(selected, id=fused_id, type=result_type), verify_q8_output=index, **schedule)
    prefix = (fused,)
    if fused_id != producer.id:
        prefix += (make_node("builtin.get_item", producer.id, (fused,), {"index": 0}, producer.metadata),)
    packed = make_node("builtin.get_item", packed_id, (fused,), {"index": index}, {})
    replacements[producer.id] = (*prefix, packed)
    return packed


class _PrepareFusion:
    def __init__(self, nodes, users, functions, entry):
        self.nodes = nodes
        self.users = users
        self.nested = {fn.name: fn for fn in functions if fn.name != entry and "region_kind" not in fn.attrs}
        self.callers = defaultdict(list)
        for node in nodes.values():
            if node.op == "tir.call" and node.attrs["callee"] in self.nested:
                self.callers[node.attrs["callee"]].append(node)
        self.replacements = {}
        self.packed_by_producer = {}
        self.packed_at_call = {}
        self.exports = defaultdict(dict)
        self.imports = defaultdict(dict)

    def pack_source(self, source):
        crossing = _call_field(source, self.nodes, self.nested)
        inner = source
        if crossing is not None:
            call, callee, field = crossing
            inner = self.nodes[callee.outputs[field]]
            if (inner.type != source.type or source.id + ".verify_q8" in self.nodes or any(
                not isinstance(caller.type, TupleType)
                or any(user is None or user.op != "builtin.get_item" for user in self.users[caller.id])
                for caller in self.callers[callee.name]
            )):
                return None
        producer = _q8_producer(inner, self.nodes)
        if producer is None:
            return None
        if producer.id not in self.packed_by_producer:
            if _is_q6_verify(producer) and any(
                user is None or not _is_q6_verify(user) or user.inputs[0] != producer.id
                for user in self.users[producer.id]
            ):
                return None
            packed = _pack_producer(producer, inner, self.nodes, self.users, self.replacements)
            if packed is None:
                return None
            self.packed_by_producer[producer.id] = packed
        packed = self.packed_by_producer[producer.id]
        if crossing is None:
            return packed
        fields = self.exports[callee.name]
        if packed.id not in fields:
            fields[packed.id] = packed, len(callee.outputs) + len(fields)
        if source.id not in self.packed_at_call:
            call_type = TupleType((*call.type.fields, *(item.type for item, _ in fields.values())))
            self.packed_at_call[source.id] = make_node(
                "builtin.get_item", source.id + ".verify_q8", (replace(call, type=call_type),),
                {"index": fields[packed.id][1]}, {},
            )
            self.replacements[source.id] = (source, self.packed_at_call[source.id])
        return self.packed_at_call[source.id]

    def pack_formal(self, source, fn):
        if source.id in self.imports[fn.name]:
            return self.imports[fn.name][source.id][0]
        actuals = self.callers[fn.name]
        if not actuals:
            return None
        slot = fn.parameters.index(source.id)
        packed = [self.pack_source(self.nodes[call.inputs[slot]]) for call in actuals]
        if any(value is None for value in packed) or any(value.type != packed[0].type for value in packed[1:]):
            return None
        name = source.id + ".verify_q8"
        if name in self.nodes:
            return None
        formal = replace(source, id=name, type=packed[0].type, attrs={**source.attrs, "name": name})
        self.replacements[source.id] = (source, formal)
        self.imports[fn.name][source.id] = formal, dict(zip((call.id for call in actuals), packed, strict=True))
        return formal

    def rewrite_functions(self, functions):
        for name, fields in self.exports.items():
            packed = tuple(item for item, _ in fields.values())
            callee = self.nested[name]
            self.nested[name] = replace(callee, outputs=(*callee.outputs, *(item.id for item in packed)))
            for call in self.callers[name]:
                result_type = TupleType((*call.type.fields, *(value.type for value in packed)))
                self.replacements[call.id] = (replace(call, type=result_type),)
        for name, fields in self.imports.items():
            if not fields:
                continue
            callee = self.nested[name]
            self.nested[name] = replace(callee, parameters=(*callee.parameters, *(v.id for v, _ in fields.values())))
            for call in self.callers[name]:
                (rewritten,) = self.replacements.get(call.id, (call,))
                inputs = (*rewritten.inputs, *(actuals[call.id].id for _, actuals in fields.values()))
                self.replacements[call.id] = (replace(rewritten, inputs=inputs),)
        return tuple(self.nested.get(fn.name, fn) for fn in functions)


def _fuse_prepares(nodes, users, functions, entry):
    fusion = _PrepareFusion(nodes, users, functions, entry)
    formal_owners = {value: fn for fn in fusion.nested.values() for value in fn.parameters}
    for node in nodes.values():
        params = _parameters(node)
        if not _is_q6_verify(node):
            continue
        source = nodes[node.inputs[0]]
        value = _rows(source.type)
        if value is None or value.dtype != DType.FLOAT32 or value.shape[1].fixed_value % 512:
            continue
        owner = formal_owners.get(source.id)
        packed = fusion.pack_source(source) if owner is None else fusion.pack_formal(source, owner)
        if packed is None:
            continue
        distribution = params.get("distribution")
        updates = {"verify_q8_input_k": value.shape[1].fixed_value}
        if distribution is not None:
            updates["distribution"] = {**distribution, "input_types": (packed.type, *distribution["input_types"][1:])}
        if "workspaces" in params:
            updates["workspaces"] = tuple(
                workspace for workspace in params["workspaces"]
                if workspace["name"] not in {"q8_words", "q8_scales", "q8_bias"}
            )
        fusion.replacements[node.id] = (_configure(replace(node, inputs=(packed.id, *node.inputs[1:])), **updates),)
    return fusion.replacements, fusion.rewrite_functions(functions)

def _column_slices(node, users, total_width, *, verify):
    value = _rows(node.type, verify=verify)
    if value is None or not users[node.id]:
        return None
    scalar = value.dtype.elem_type if isinstance(value.dtype, VectorType) else value.dtype
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    copies, views = [], []
    for user in users[node.id]:
        if user is not None and user.op == "tir.buffer_view" and user.attrs.get("alias_kind") == "vector_reinterpret":
            views.append(user)
        else:
            copies.append((value, lanes, user))
    for view in views:
        viewed = _rows(view.type, verify=verify)
        if viewed is None:
            return None
        view_scalar = viewed.dtype.elem_type if isinstance(viewed.dtype, VectorType) else viewed.dtype
        view_lanes = viewed.dtype.lane_count if isinstance(viewed.dtype, VectorType) else 1
        if (view_scalar != scalar or viewed.shape[1].fixed_value * view_lanes != total_width
                or not users[view.id]):
            return None
        copies.extend((viewed, view_lanes, user) for user in users[view.id])
    result = []
    for shape, lane_count, copy in copies:
        if copy is None or _semantic(copy) != "tensors.slice" or not copy.effect.is_pure:
            return None
        attrs = copy.attrs["semantic_attrs"]
        output = _rows(copy.type, verify=verify)
        if (output is None or output.shape[0] != value.shape[0]
                or output.dtype != shape.dtype or has_ops(attrs)):
            return None
        ranges = Slice.ranges(shape, attrs)
        if len(ranges) != 1 or ranges[0][0] != 1 or ranges[0][1].step != 1 or not ranges[0][1]:
            return None
        columns = ranges[0][1]
        result.append((copy, columns.start * lane_count, columns.stop * lane_count))
    return result, views


def _split_projections(nodes, users, replacements, *, verify=True):
    for node in nodes.values():
        params = _parameters(node)
        q6 = _is_q6_verify(node) if verify else (
            params.get("variant") == "prefill_mma" and not params.get("verify_m8")
            and not node.attrs["semantic_attrs"].get("paired_swiglu", False)
        )
        router = (verify and _semantic(node) == "nn.fp32_router_logits"
                  and params.get("variant") in {"mma", "warp_fma"})
        if not (q6 or router) or (value := _rows(node.type, verify=verify)) is None:
            continue
        lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
        width = value.shape[1].fixed_value * lanes
        if router and width < 16:
            continue
        match = _column_slices(node, users, width, verify=verify)
        if match is None:
            continue
        copies, views = match
        selected, = replacements.get(node.id, (node,))
        split = _configure(replace(selected, type=TupleType(tuple(copy.type for copy, _, _ in copies))),
                           verify_output_width=width, verify_output_splits=tuple((lo, hi) for _, lo, hi in copies))
        replacements[node.id] = (split,)
        for index, (copy, _, _) in enumerate(copies):
            replacements[copy.id] = (make_node("builtin.get_item", copy.id, (split,), {"index": index}, copy.metadata),)
        for view in views:
            replacements[view.id] = ()


def _hc8_packed_output(producer, source, nodes, users, replacements, width):
    params = _parameters(producer)
    if not params.get("task_mapping") or producer.id + ".packed" in nodes:
        return None
    fields = producer.type.fields if isinstance(producer.type, TupleType) else (producer.type,)
    if isinstance(producer.type, TupleType) and any(
        user is None or user.op != "builtin.get_item" for user in users[producer.id]
    ):
        return None
    source_type = _rows(source.type, verify=False)
    if source_type is None:
        return None
    packed = tensor_type("uint8", (source_type.shape[0], width))
    if isinstance(source.type, DistributedType):
        packed = replace(source.type, tensor=packed)
    index = len(fields)
    # Preserve the field IDs for any callers of the original producer.
    fused_id = producer.id if isinstance(producer.type, TupleType) else producer.id + ".epilogue"
    if fused_id != producer.id and fused_id in nodes:
        return None
    fused = _configure(replace(producer, id=fused_id, type=TupleType((*fields, packed))),
                       hc8_packed_output=index)
    prefix = (fused,)
    if fused_id != producer.id:
        prefix += (make_node("builtin.get_item", producer.id, (fused,), {"index": 0}, producer.metadata),)
    packed_field = make_node("builtin.get_item", producer.id + ".packed", (fused,), {"index": index}, {})
    replacements[producer.id] = (*prefix, packed_field)
    return packed_field


def _use_hc8_inverse_rms(producer, source, projection, nodes, users, replacements):
    """Keep the dense normalized rows in registers once the projection reads packed codes."""
    attrs = producer.attrs["semantic_attrs"]
    streams = nodes[producer.inputs[0]]
    stream_type = getattr(streams.type, "tensor", streams.type)
    if stream_type.dtype != DType.BFLOAT16 or attrs["output_dtype"] != "bfloat16":
        return
    consumers = [user for user in users[source.id] if user is not projection]
    if (len(consumers) != 1 or (collapse := consumers[0]) is None
            or _semantic(collapse) != "nn.hc8_up_collapse" or collapse.inputs[0] != source.id
            or len(collapse.inputs) != 4 or not _parameters(collapse).get("hc8_wide_prefill")):
        return
    has_residual = not isinstance(nodes[producer.inputs[1]].type, NoneType)
    updated_id = producer.id + ".collapse_streams"
    if has_residual and (updated_id in nodes or any(
        user is not source and user.attrs["index"] == 1 for user in users[producer.id]
    )):
        return

    fused, *fields = replacements[producer.id]
    index = int(has_residual)
    inverse_type = tensor_type("float32", (stream_type.shape[0], attrs["hc_count"]))
    if isinstance(source.type, DistributedType):
        inverse_type = replace(source.type, tensor=inverse_type)
    output_types = fused.type.fields
    fused = replace(fused, type=TupleType((*output_types[:index], inverse_type, *output_types[index + 1:])),
                    attrs={**fused.attrs, "semantic_attrs": {**attrs, "emit_inv_rms": True}})
    fused = _configure(fused)
    inverse = make_node("builtin.get_item", source.id, (fused,), {"index": index}, source.metadata)
    if has_residual:
        streams = make_node("builtin.get_item", updated_id, (fused,), {"index": 0}, streams.metadata)
        fields.append(streams)
        replacements[source.id] = (inverse,)
    else:
        fields[0] = inverse
    replacements[producer.id] = (fused, *fields)

    selected, = replacements.get(collapse.id, (collapse,))
    weight = nodes[producer.inputs[2]]
    collapse_attrs = {**selected.attrs["semantic_attrs"], "weight_bias": attrs["weight_bias"]}
    inputs = (streams.id, *selected.inputs[1:], inverse.id, weight.id)
    updated = replace(selected, inputs=inputs, attrs={**selected.attrs, "semantic_attrs": collapse_attrs})
    if distribution := _parameters(selected).get("distribution"):
        types = (streams.type, *distribution["input_types"][1:], inverse.type, weight.type)
        updated = _configure(updated, distribution={**distribution, "input_types": types})
    tokens, packed_width = _rows(source.type, verify=False).shape
    width = packed_width.fixed_value // attrs["hc_count"]
    wide_reconstruction_tile = width == 2048 and _parameters(selected).get("hc8_packed_value_k") == 256
    tile_m, tile_n = (64, 32) if wide_reconstruction_tile else hc8_collapse_prefill_tile(True)
    work = ceil_div(tokens, tile_m) * (-(-width // tile_n))
    recipe = TaskLaunchRecipe(work, 1, "ordinary")
    tuning = {"hc8_wide_reconstruction_tile": True} if wide_reconstruction_tile else {}
    replacements[collapse.id] = (_configure(updated, task_mapping=recipe.to_data(), **tuning),)


def _fuse_hc8_prepares(nodes, users, replacements):
    from flagmega.abi.programs.prefill_projection import hc8_affine_projection

    packed_by_source = {}
    norm_projections = []
    for node in nodes.values():
        params = _parameters(node)
        norm = params.get("variant") == "hc8_mma"
        head = params.get("hc8_wide_prefill") and not params.get("hc8_verify_m8")
        if not (norm or head):
            continue
        slot = 0 if norm else 1
        source = nodes[node.inputs[slot]]
        value = _rows(source.type, verify=False)
        output = _rows(node.type.fields[0] if isinstance(node.type, TupleType) else node.type, verify=False)
        if value is None or output is None:
            continue
        k = value.shape[1].fixed_value
        lanes = output.dtype.lane_count if isinstance(output.dtype, VectorType) else 1
        if ((norm and (value.shape[0].maximum < 256 or not hc8_affine_projection(
                output.shape[1].fixed_value * lanes, k))) or (head and k != 256)):
            continue
        producer = source
        if source.op == "builtin.get_item":
            producer = nodes[source.inputs[0]]
            if source.attrs["index"] != (1 if norm else 0):
                continue
        expected = "nn.hc_pre_norm" if norm else "nn.hc_pre_down_gate"
        if _semantic(producer) != expected or norm and producer.attrs["semantic_attrs"]["hc_count"] != 4:
            continue
        if source.id not in packed_by_source:
            packed_by_source[source.id] = _hc8_packed_output(
                producer, source, nodes, users, replacements, k + (16 if norm else k // 8),
            )
        packed = packed_by_source[source.id]
        if packed is None:
            continue
        inputs = (*node.inputs[:slot], packed.id, *node.inputs[slot + 1:])
        updates = {"hc8_packed_value_k": k}
        if norm:
            unused = {"dense_value"}
            if len(node.inputs) == 4:
                unused.add("dense_weight")
            updates["workspaces"] = tuple(
                workspace for workspace in params["workspaces"] if workspace["name"] not in unused
            )
        if distribution := params.get("distribution"):
            types = distribution["input_types"]
            updates["distribution"] = {**distribution, "input_types": (*types[:slot], packed.type, *types[slot + 1:])}
        replacements[node.id] = (_configure(replace(node, inputs=inputs), **updates),)
        if norm:
            norm_projections.append((producer, source, node))
    for producer, source, projection in norm_projections:
        _use_hc8_inverse_rms(producer, source, projection, nodes, users, replacements)


def _schedule_verify_routing(nodes):
    """Place the pure router and top-k ahead of the shared expert."""
    by_id = {node.id: node for node in nodes}
    order = {node.id: pos for pos, node in enumerate(nodes)}
    before = {}
    moved = set()
    for epilogue in nodes:
        if _semantic(epilogue) != "nn.gated_residual_inject":
            continue
        if len(epilogue.inputs) != 6 or epilogue.attrs["semantic_attrs"].get("gate_reduction") != "precomputed":
            continue
        _, shared_logit, _, down, routed, _ = (by_id[value] for value in epilogue.inputs)
        if _semantic(routed) != "nn.routed_experts_nvfp4_grouped":
            continue
        ids = by_id[routed.inputs[4]]
        if ids.op != "builtin.get_item":
            continue
        route = by_id[ids.inputs[0]]
        if _semantic(route) != "nn.staged_routing":
            continue
        router = by_id[route.inputs[0]]
        if _semantic(router) != "nn.fp32_router_logits":
            continue
        anchor = min((shared_logit.id, down.inputs[0]), key=order.__getitem__)
        pending = [route.id]
        branch = set()
        while pending:
            value = pending.pop()
            if order[value] < order[anchor] or value in branch:
                continue
            node = by_id[value]
            if not node.effect.is_pure or (_semantic(node) or node.op) not in (
                "nn.staged_routing", "nn.fp32_router_logits", "builtin.none", "builtin.const",
                "builtin.const_asset", "tensors.cast", "distributed.sharded_view", "tir.buffer_view",
            ):
                break
            branch.add(value)
            pending.extend(node.inputs)
        else:
            if branch and not branch.intersection(moved):
                before[anchor] = tuple(by_id[value] for value in sorted(branch, key=order.__getitem__))
                moved.update(branch)
    return tuple(item for node in nodes if node.id not in moved for item in (*before.get(node.id, ()), node))


def fuse_projections(nodes, functions, entry, *, verify, hc8_tensor_cores=False):
    by_id = {node.id: node for node in nodes}
    users = defaultdict(list)
    for node in nodes:
        for operand in node.inputs:
            users[operand].append(node)
    for function in functions:
        for output in function.outputs:
            users[output].append(None)
    replacements = {}
    if verify:
        replacements, functions = _fuse_prepares(by_id, users, functions, entry)
    _split_projections(by_id, users, replacements, verify=verify)
    if not verify:
        _fuse_hc8_prepares(by_id, users, replacements)
    lowered = []
    for node in nodes:
        for new in replacements.get(node.id, (node,)):
            params = _parameters(new)
            if params.get("hc8_verify_m8") or params.get("hc8_pre_mix_rows"):
                use_tensor_cores = verify and hc8_tensor_cores
                if "verify_q8_output" in params:
                    packed_mix = params.get("hc8_pre_mix_rows")
                    new = _configure(new, verify_hc8_tile_n=32,
                                     verify_hc8_token_tile=4 if packed_mix and not use_tensor_cores else 8,
                                     **({"verify_hc8_up_tc": True} if use_tensor_cores else {}),
                                     **({"verify_hc8_packed_schedule": True} if packed_mix else {}))
                elif use_tensor_cores:
                    new = _configure(new, verify_hc8_tile_n=32, verify_hc8_up_tc=True)
                else:
                    new = _configure(new, verify_hc8_tile_n=8)
            lowered.append(new)
    return (_schedule_verify_routing(lowered) if verify else tuple(lowered)), functions


def fuse_verify_projections(nodes, functions, entry):
    return fuse_projections(nodes, functions, entry, verify=True, hc8_tensor_cores=True)
