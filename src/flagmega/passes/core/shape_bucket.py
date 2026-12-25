# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Apply shape-bucket interval refinement or legacy static specialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    CallableType,
    DimConst,
    Dimension,
    DimVar,
    DistributedType,
    IRModule,
    IRType,
    LogicalExpr,
    Node,
    RefType,
    TensorType,
    TupleType,
    logical_type,
    substitute_dim,
)
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.ops.core import get_definition
from flagmega.ir.schemas.shape_bucket import (
    BINDING_KEY,
    BINDING_SCHEMA,
    DECLARATION_KEY,
    DECLARATION_SCHEMA,
    DECLARATION_SCHEMA_V2,
    REFINEMENT_SCHEMA,
    SPECULATIVE_VERIFY_ROLE,
    ShapeBucketSegment,
    ShapeBucketSpec,
    _bucket_spec_index,
    _segment_index,
    bucket_cost_bindings,
    bucket_index_for,
    compute_segment_list,
    module_dimension_symbols,
    module_dimension_variables,
    parse_shape_bucket,
    shape_bucket_bindings,
    shape_bucket_declaration,
    shape_bucket_segments,
    shape_bucket_specs,
)
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.ir.types.dim_expr import dim_variable_bounds
from flagmega.rules.neutral.algebraic.fold_tensor_views import fold_tensor_views_rule
from flagmega.rules.rewriter import DataflowRewriter


def _bind_value_type(value_type, bindings: Mapping[str, int | Dimension]):
    if isinstance(value_type, TensorType):
        shape = tuple(substitute_dim(dimension, bindings) for dimension in value_type.shape)
        return value_type if shape == value_type.shape else replace(value_type, shape=shape)
    if isinstance(value_type, DistributedType):
        tensor = _bind_value_type(value_type.tensor, bindings)
        return value_type if tensor is value_type.tensor else replace(value_type, tensor=tensor)
    if isinstance(value_type, TupleType):
        fields = tuple(_bind_value_type(value, bindings)
                       for value in value_type.fields)
        return value_type if fields == value_type.fields else replace(value_type, fields=fields)
    if isinstance(value_type, CallableType):
        return_type = _bind_value_type(value_type.return_type, bindings)
        parameters = tuple(_bind_value_type(value, bindings)
                           for value in value_type.parameters)
        if return_type == value_type.return_type and parameters == value_type.parameters:
            return value_type
        return replace(value_type, return_type=return_type, parameters=parameters)
    if isinstance(value_type, RefType):
        fields = tuple((name, _bind_value_type(value, bindings))
                       for name, value in value_type.fields)
        return value_type if fields == value_type.fields else replace(value_type, fields=fields)
    return value_type


def _enabled_declaration(module: IRModule) -> dict[str, object] | None:
    declaration = shape_bucket_declaration(module)
    if declaration is None:
        missing = module_dimension_symbols(module)
        if missing:
            raise IRSchemaError(
                "Symbolic dimensions "
                f"{list(missing)} have no shape-bucket declaration; add a "
                f"{DECLARATION_KEY!r} metadata entry before compilation.")
        return None
    if not declaration["enable"]:
        return None
    return declaration


def _require_covered_symbols(
    module: IRModule, bindings: Mapping[str, int | Dimension], range_key: str,
) -> None:
    missing = tuple(symbol for symbol in module_dimension_symbols(module) if symbol not in bindings)
    if missing:
        raise IRSchemaError(
            f"Shape-bucket declaration does not bind symbolic dimensions {list(missing)}; "
            f"add them to {range_key} or fix_var_map.")


def _bind_attribute(value: object, bindings: Mapping[str, int | Dimension]) -> object:
    if isinstance(value, (Dimension, LogicalExpr)):
        return value.substitute(bindings)
    if isinstance(value, IRType):
        return _bind_value_type(value, bindings)
    if isinstance(value, Mapping):
        return {name: _bind_attribute(item, bindings) for name, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_bind_attribute(item, bindings) for item in value)
    return value


def _bind_module_types(module: IRModule, bindings: Mapping[str, int | Dimension]) -> IRModule:
    nodes = []
    changed = False
    for node in module.nodes:
        value_type = _bind_value_type(node.type, bindings)
        attrs = {name: _bind_attribute(value, bindings) for name, value in node.attrs.items()}
        if attrs == node.attrs:
            attrs = node.attrs
        if value_type is node.type and attrs is node.attrs:
            nodes.append(node)
            continue
        if node.op == "tensors.reshape":
            attrs = {**attrs, "shape": tuple(
                axis.fixed_value if isinstance(axis, Dimension) and axis.is_fixed else axis for axis in attrs["shape"]
            )}
        if node.op == "tensors.broadcast_to":
            tensor = value_type.tensor if isinstance(value_type, DistributedType) else value_type
            shape = tuple(extent.fixed_value if extent.is_fixed else extent for extent in tensor.shape)
            attrs = {**attrs, "shape": shape}
        nodes.append(replace(node, type=value_type, attrs=attrs))
        changed = True
    if not changed:
        return module
    return DataflowRewriter((fold_tensor_views_rule(),), remove_unused=False, rewrite_constants=False).rewrite(
        replace(module, nodes=tuple(nodes)))


def _inline_single_token_functions(module):
    """Expose singleton layer IDs to the decode expert-cache scheduler."""
    bodies = {
        fn.name: (fn, tuple(node for node in function_nodes(module, fn) if node.id not in fn.parameters))
        for fn in module.functions if fn.attrs.get("inline_single_token")
    }
    if not bodies:
        return module
    owned = {node.id for fn, body in bodies.values() for node in body} | {
        arg for fn, _ in bodies.values() for arg in fn.parameters
    }
    nodes = []
    for call in module.nodes:
        if call.id in owned:
            continue
        callee = call.attrs.get("callee") if call.op == "builtin.call" else None
        if callee not in bodies:
            nodes.append(call)
            continue
        fn, body = bodies[callee]
        ids = dict(zip(fn.parameters, call.inputs, strict=True))
        for node in body:
            if node.id in fn.outputs:
                name = call.id
            elif node.id.startswith(callee + "_"):
                prefix = call.metadata.get("inline_prefix", call.id)
                name = prefix + node.id[len(callee):]
            else:
                name = f"{call.id}.{node.id}"
            nodes.append(replace(node, id=name, inputs=tuple(ids[value] for value in node.inputs)))
            ids[node.id] = name
    return replace(module, nodes=tuple(nodes), functions=tuple(
        fn for fn in module.functions if fn.name not in bodies
    ))


def _restore_singleton_expert_stages(module):
    """Recover the existing routed FP32 decode projections at a one-token point."""
    nodes = []
    values = dict(module.node_map)

    def add(op, name, operands, attrs, metadata):
        definition = get_definition(f"nn.routed_experts_{op}")
        normalized = definition.normalize_attrs(attrs)
        args = tuple(values[value] for value in operands)
        node = Node(name, definition.op_name, operands, definition.infer_call_type(args, normalized),
                    definition.infer_effect(args, normalized), definition.ir_attrs(normalized), metadata)
        nodes.append(node)
        values[name] = node
        return name

    for node in module.nodes:
        if node.op != "nn.routed_experts_nvfp4_grouped" or logical_type(node.type).shape[0] != DimConst(1):
            nodes.append(node)
            continue
        resident, cold, descriptors, offsets, ids, scores, hidden, *layer_inputs = node.inputs
        width = logical_type(node.type).shape[1].fixed_value
        intermediate = node.attrs["intermediate_dim"]
        layout = NVFP4ExpertLayout(1, 1, 1, width, intermediate, 0)
        layer = node.attrs.get("layer_id")
        if layer_inputs:
            (layer_input,) = layer_inputs
            layer_node = values[layer_input]
            if layer_node.op != "builtin.scalar_const":
                raise IRSchemaError("Singleton expert dispatch requires a statically known layer ID.")
            layer = layer_node.attrs["value"]

        def fresh(suffix, identity=node.id):
            name = f"{identity}.{suffix}"
            while name in values:
                name += "_"
            return name

        stage = add("gather", fresh("gather"), (cold, descriptors, offsets, ids), {
            "layer_id": layer, "stage_slot_bytes": layout.slot_bytes, "hidden_dim": width,
            "intermediate_dim": intermediate, "gate_weight_encoding": "NVFP4", "down_weight_encoding": "NVFP4",
        }, node.metadata)
        common = (resident, stage, descriptors, offsets, ids)
        gate_up = add("nvfp4_gate_up", fresh("gate_up"), (*common, hidden), {
            "layer_id": layer, "intermediate_dim": intermediate,
            "preactivated": node.attrs.get("preactivated", False),
        }, node.metadata)
        down = add("nvfp4_down", fresh("down"), (*common, gate_up), {
            "layer_id": layer, "hidden_dim": width,
        }, node.metadata)
        add("combine", node.id, (down, scores), {}, node.metadata)
    return module if len(nodes) == len(module.nodes) else replace(module, nodes=tuple(nodes))


def refine_shape_bucket(module: IRModule, *, bucket: int | str | None = None) -> IRModule:
    """Narrow each symbolic dimension to its selected bucket's inclusive interval."""

    declaration = _enabled_declaration(module)
    if declaration is None:
        return module
    specs = shape_bucket_specs(declaration)
    if bucket is None:
        bucket = declaration.get("bucket", declaration.get("segment"))
    selected = specs[_bucket_spec_index(tuple(spec.id for spec in specs), bucket)]
    substitutions = {
        name: DimConst(low) if low == high else DimVar(name, low, high)
        for name, (low, high) in selected.ranges.items()
    }
    substitutions.update({name: DimConst(value) for name, value in selected.fix_var_map.items()})
    _require_covered_symbols(module, substitutions, "ranges")

    binding = {
        "schema": REFINEMENT_SCHEMA,
        "bucket_id": selected.id,
        **({"role": selected.role} if selected.role is not None else {}),
        "segment": selected.index,
        "ranges": dict(selected.ranges),
        "fix_var_map": dict(selected.fix_var_map),
        "is_static_point": selected.is_static_point,
        "cost_bindings": bucket_cost_bindings(selected, policy=declaration.get("cost_point_policy", "geomean")),
    }
    previous = module.metadata.get(BINDING_KEY)
    if previous is not None:
        if previous == binding:
            return module
        raise IRSchemaError(
            f"Module is already bound to shape bucket {previous.get('bucket_id', previous.get('segment'))!r}; "
            f"refine the original module to select {selected.id!r}.")

    for name, (low, high) in dim_variable_bounds(module_dimension_variables(module)).items():
        requested = substitutions[name]
        if (low is not None and requested.minimum < low or high is not None and requested.maximum > high):
            raise IRSchemaError(f"Shape bucket {selected.id!r} widens the declared interval for {name!r}.")
    metadata = {**module.metadata, BINDING_KEY: binding}
    if "tokens_per_call" in metadata and "tokens" in substitutions:
        tokens = substitutions["tokens"]
        if tokens.is_fixed:
            metadata["tokens_per_call"] = tokens.fixed_value
        else:
            del metadata["tokens_per_call"]
    refined = _bind_module_types(module, substitutions)
    tokens = substitutions.get("tokens")
    if tokens == DimConst(1):
        refined = _restore_singleton_expert_stages(_inline_single_token_functions(refined))
    elif tokens is not None and (is_transactional_verify(metadata) or tokens.minimum >= 2):
        # Grouped expert dispatch reads both tiers directly, without a decode gather.
        metadata.pop("sm120_nvfp4_overlap_gather", None)
        metadata.pop("sm120_nvfp4_overlap_hits", None)
    if "dflash_tap_layers" in metadata and is_transactional_verify(metadata):
        entry = refined.function_map[refined.entry]
        functions = tuple(replace(fn, outputs=fn.outputs[2:]) if fn is entry else fn for fn in refined.functions)
        metadata["verify_external_head"] = True
        refined = DataflowRewriter((), rewrite_constants=False).rewrite(replace(refined, functions=functions))
    elif ("dflash_tap_layers" in metadata and tokens is not None and tokens.minimum >= 2
          and not any(spec.role == SPECULATIVE_VERIFY_ROLE and spec.ranges.get("tokens", (0, 0))[0] == 1
                      for spec in specs)):
        entry = refined.function_map[refined.entry]
        functions = tuple(replace(fn, outputs=fn.outputs[:-1]) if fn is entry else fn for fn in refined.functions)
        metadata["prefill_taps_only"] = True
        refined = replace(refined, functions=functions)
    return replace(refined, metadata=metadata)


def bind_shape_buckets(
    module: IRModule,
    *,
    segment: int | str | None = None,
) -> IRModule:
    """Apply interval refinement for v2 or static specialization for v1."""

    declaration = _enabled_declaration(module)
    if declaration is None:
        return module
    if declaration["schema"] == DECLARATION_SCHEMA_V2:
        return refine_shape_bucket(module, bucket=segment)
    segments = shape_bucket_segments(declaration)
    index = _segment_index(declaration, segments, segment)
    selected = segments[index]
    bindings = dict(selected.bindings)

    _require_covered_symbols(module, bindings, "range_info")

    previous_binding = module.metadata.get(BINDING_KEY)
    if previous_binding is not None:
        previous_values = dict(previous_binding.get("bindings", {}))
        if not module_dimension_symbols(module):
            if previous_values == bindings:
                # Idempotent re-entry of the same specialization.
                return module
            raise IRSchemaError(
                "Module is already specialized to shape bucket "
                f"{previous_values} and its dimensions are fixed; it cannot be "
                f"re-specialized to {bindings}.")

    module = _bind_module_types(module, bindings)
    binding = {
        "schema": BINDING_SCHEMA,
        "segment": index,
        "segments": [value.upper for value in segments],
        "range_info": {name: list(bounds) for name, bounds in declaration["range_info"].items()},
        "fix_var_map": dict(declaration["fix_var_map"]),
        "bindings": bindings,
        "tokens_per_call": bindings.get("tokens"),
    }
    metadata = {**dict(module.metadata), BINDING_KEY: binding}
    if bindings.get("tokens") is not None and "tokens_per_call" in metadata:
        # The imported model uses the conventional token-count key; an
        # artifact must never claim the unbound range after specialization.
        metadata["tokens_per_call"] = bindings["tokens"]
    if previous_binding == binding and metadata.get("tokens_per_call") == module.metadata.get("tokens_per_call"):
        return module
    return replace(module, metadata=metadata)


__all__ = [
    "BINDING_KEY",
    "BINDING_SCHEMA",
    "DECLARATION_KEY",
    "DECLARATION_SCHEMA",
    "DECLARATION_SCHEMA_V2",
    "REFINEMENT_SCHEMA",
    "ShapeBucketSegment",
    "ShapeBucketSpec",
    "bind_shape_buckets",
    "bucket_cost_bindings",
    "bucket_index_for",
    "compute_segment_list",
    "module_dimension_symbols",
    "parse_shape_bucket",
    "refine_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
    "shape_bucket_specs",
]
