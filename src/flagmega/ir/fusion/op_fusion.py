# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared PreOps/PostOps semantics installed by the op-definition decorator."""

from dataclasses import replace
from functools import wraps
from itertools import product

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, Node, TensorType, TupleType, logical_type
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBPPartial


def has_ops(attrs):
    return bool(attrs.get("pre_ops") or attrs.get("post_ops"))


def split_ops(attrs):
    return {key: value for key, value in attrs.items() if key not in {"pre_ops", "post_ops"}}


def normalize_ops(definition, attrs):
    from flagmega.ir.ops.core import ParameterInfo
    pre = {}
    parameters = {parameter.name: parameter for parameter in definition.input_parameters}
    for parameter, body in attrs.get("pre_ops", {}).items():
        if isinstance(parameter, ParameterInfo):
            if parameter.owner is not definition:
                raise IRSchemaError("PreOps ParameterInfo belongs to another operator.")
            parameter = parameter.name
        if parameter not in parameters or parameters[parameter].variadic:
            raise IRSchemaError(f"Invalid PreOps parameter {parameter!r} for {definition.op_name}.")
        if not isinstance(body, Fusion):
            raise IRSchemaError("PreOps must bind typed Fusion functions.")
        pre[parameter] = body
    post = attrs.get("post_ops", ())
    post = (post, ) if isinstance(post, Fusion) else tuple(post)
    if any(body is not None and not isinstance(body, Fusion) for body in post):
        raise IRSchemaError("PostOps must contain Fusion functions or None per result field.")
    return {**({"pre_ops": pre} if pre else {}), **({"post_ops": post} if any(post) else {})}


def semantic_inputs(definition, inputs, attrs):
    pre = attrs.get("pre_ops", {})
    result = list(inputs)
    for parameter in definition.input_parameters:
        body = pre.get(parameter.name)
        if body is not None:
            source = parameter.read(inputs)
            result[parameter.input_index] = replace(source, type=body.infer_type(source.type))
    return tuple(result)


def result_fields(result_type):
    return result_type.fields if isinstance(result_type, TupleType) else (result_type, )


def has_partial_type(value_type):
    """Partial ownership can be encoded in the value or an axis policy."""
    if isinstance(value_type, TupleType):
        return any(has_partial_type(field) for field in value_type.fields)
    return isinstance(value_type, DistributedType) and (
        value_type.partial is not None
        or any(isinstance(policy, SBPPartial) for policy in value_type.axis_policies))


def post_type(result_type, attrs):
    fields = result_fields(result_type)
    post = attrs.get("post_ops", ())
    if post and len(post) != len(fields):
        raise IRSchemaError("PostOps count must equal the number of result fields.")
    types = tuple(body.infer_type(value) if body is not None else value
                  for body, value in zip(post, fields, strict=True)) if post else fields
    if any(not isinstance(value, (TensorType, DistributedType)) for value in (*fields, *types)):
        raise IRSchemaError("PreOps/PostOps require tensor results, not Ref/state/opaque values.")
    return TupleType(types) if isinstance(result_type, TupleType) else types[0]


def _type_node(value):
    return Node("__fusion_type", "builtin.var", (), value, attrs={"name": "__fusion_type"})


def _semantic_choice_maps(definition, choices, attrs):
    bodies = {parameter.input_index: attrs.get("pre_ops", {}).get(parameter.name)
              for parameter in definition.input_parameters}
    maps = []
    for index, values in enumerate(choices):
        by_type = {}
        for value in values:
            try:
                effective = bodies[index].infer_type(value) if bodies.get(index) is not None else value
            except IRSchemaError:
                continue
            by_type.setdefault(effective, []).append(value)
        maps.append(by_type)
    return tuple(maps)


def _inverse_fusion_types(body, output_type):
    """Invert a closed unary type relation, never its numerical values.

    Conversion/packing inverses reuse the original operations' type inference
    and axes, including exact split-grain scaling. Unknown relations remain
    undeclared. Every answer is validated through the unmodified full body.
    """
    from flagmega.ir.ops.core import get_definition
    from flagmega.ir.types import data_type_to_data
    if logical_type(output_type) != logical_type(body.output_type) or has_partial_type(output_type):
        return ()
    path, value_id = [], body.output
    nodes = {node.id: node for node in body.nodes}
    while value_id != body.parameter.id:
        node = nodes[value_id]
        if len(node.inputs) != 1:
            return None
        path.append(node)
        value_id = node.inputs[0]
    values = (output_type,)
    for node in path:
        original_input = nodes[node.inputs[0]].type
        results = []
        for requested in values:
            try:
                if node.op == "tensors.cast":
                    kind = get_definition(node.op).infer_call_type(
                        (_type_node(requested),), {"dtype": data_type_to_data(tensor_of(original_input).dtype)})
                    inverse = ((kind,),)
                elif node.op == 'ftt.vectorized_cast':
                    kind = get_definition(node.op).infer_call_type(
                        (_type_node(requested),), {**node.attrs,
                        "new_type": data_type_to_data(tensor_of(original_input).dtype)})
                    inverse = ((kind,),)
                elif node.op == "tensors.pack":
                    from flagmega.ir.ops.tensors.pack import _pack_axes
                    axes = _pack_axes(node.attrs, len(node.attrs["lanes"]), tensor_of(original_input).rank)
                    kind = get_definition("tensors.unpack").infer_call_type((_type_node(requested),), {"axes": axes})
                    inverse = ((kind,),)
                elif node.op == "tensors.unpack":
                    from flagmega.ir.ops.tensors.unpack import _unpack_axes
                    source = tensor_of(original_input)
                    axes = _unpack_axes(node.attrs, source)
                    kind = get_definition("tensors.pack").infer_call_type(
                        (_type_node(requested),), {"axes": axes, "lanes": source.dtype.lanes[:len(axes)]})
                    inverse = ((kind,),)
                else:
                    inverse = get_definition(node.op).infer_distributed_input_types(
                        requested, (original_input,), node.attrs)
                if inverse is None:
                    return None
                for inputs in inverse:
                    if (len(inputs) == 1 and logical_type(inputs[0]) == logical_type(original_input)
                            and get_definition(node.op).infer_call_type(
                                (_type_node(inputs[0]),), node.attrs) == requested):
                        results.append(inputs[0])
            except IRSchemaError:
                continue
        values = tuple(dict.fromkeys(results))
        if not values:
            return ()
    return tuple(value for value in values if body.infer_type(value) == output_type)


def _inverse_post_types(result_type, attrs):
    fields = result_fields(result_type)
    post = attrs.get("post_ops", ())
    if not post:
        return (result_type,)
    if len(post) != len(fields):
        return ()
    choices = tuple(_inverse_fusion_types(body, field) if body is not None else (field,)
                    for body, field in zip(post, fields, strict=True))
    if any(value is None for value in choices):
        return None
    return tuple(TupleType(values) if isinstance(result_type, TupleType) else values[0]
                 for values in product(*choices))


def _wrap_normalized(normalize):
    @wraps(normalize)
    def normalized(cls, attrs):
        if not has_ops(attrs):
            return normalize(cls, split_ops(attrs) if "pre_ops" in attrs or "post_ops" in attrs else attrs)
        return {**normalize(cls, split_ops(attrs)), **normalize_ops(cls, attrs)}

    return normalized


def _wrap_serialized(ir_attrs):
    @wraps(ir_attrs)
    def serialized(cls, attrs):
        if not has_ops(attrs):
            return ir_attrs(cls, attrs)
        return {**ir_attrs(cls, split_ops(attrs)), **normalize_ops(cls, attrs)}

    return serialized


def _wrap_inferred(infer):
    @wraps(infer)
    def inferred(cls, inputs, attrs):
        if not has_ops(attrs):
            return infer(cls, inputs, attrs)
        operands = semantic_inputs(cls, inputs, attrs)
        bare = split_ops(attrs)
        cls.verify_parameter_types(operands)
        if not cls.infer_effect(operands, bare).is_pure:
            raise IRSchemaError("PreOps/PostOps cannot cross an effectful operator boundary.")
        result = infer(cls, operands, bare)
        if getattr(cls, "supports_materialized_pre_ops_partial_results", False):
            # Explicit operation capability: local preprocessing may precede
            # a new additive partial result, but never transform a partial or
            # apply a PostOp to one. Both storage and effective input types
            # matter because Fusion may change the latter's representation.
            if attrs.get("post_ops") or any(has_partial_type(value.type) for value in (*inputs, *operands)):
                raise IRSchemaError(
                    "Partial-result PreOps require materialized original/effective inputs and no PostOps."
                )
        elif any(
                isinstance(value, DistributedType) and value.partial is not None
                for value in (*[operand.type for operand in inputs], *result_fields(result))):
            raise IRSchemaError("PreOps/PostOps require materialized values, not partial reductions.")
        return post_type(result, attrs)

    return inferred


def _wrap_evaluated(evaluate):
    @wraps(evaluate)
    def evaluated(cls, node, arguments, context):
        if not has_ops(node.attrs):
            return evaluate(cls, node, arguments, context)
        from flagmega.errors import EvaluationError
        from flagmega.ir.ops.core import get_evaluate_dispatcher
        dispatcher = get_evaluate_dispatcher()
        if dispatcher is None:
            raise EvaluationError("No fused operator evaluator is registered.", node_id=node.id)
        return dispatcher.evaluate_fused_op(cls, node, arguments, context)

    return evaluated


def _wrap_costed(cost):
    @wraps(cost)
    def costed(cls, node):
        if not has_ops(node.attrs):
            return cost(cls, node)
        from flagmega.ir.fusion.model import iter_fusions
        from flagmega.ir.ops.core import get_definition, tensor_nbytes
        from flagmega.ir.types.distributed_inference import tensor_of
        post = node.attrs.get("post_ops", ())
        fields = result_fields(node.type)
        base_fields = tuple(body.input_type if body is not None else value
                            for body, value in zip(post, fields, strict=True)) if post else fields
        base_type = TupleType(base_fields) if isinstance(node.type, TupleType) else base_fields[0]
        metric = cost(cls, replace(node, type=base_type, attrs=split_ops(node.attrs)))
        factors = [metric.flops]
        for body in iter_fusions(node.attrs):
            for value in body.nodes[1:]:
                if value.op not in {"builtin.splat_const", "builtin.scalar_const"}:
                    factors.append(get_definition(value.op).cost(replace(value, type=tensor_of(value.type))).flops)
        written = [tensor_nbytes(tensor_of(value)) for value in fields]
        return replace(
            metric, flops=None if None in factors else sum(factors),
            # Mixed input storage types cannot be reconstructed from
            # this result-only cost API. Do not count hidden buffers.
            bytes_read=None if node.attrs.get("pre_ops") else metric.bytes_read,
            bytes_written=None if None in written else sum(written), notes=(*metric.notes, "pre-post-fusion"))

    return costed


def _wrap_materialized(materialize_numpy):
    @wraps(materialize_numpy)
    def materialized(cls, node, arguments, context):
        if has_ops(node.attrs):
            from flagmega.errors import NumpyMaterializationUnsupported
            raise NumpyMaterializationUnsupported(
                "PreOps/PostOps need the semantic constant evaluator, not a byte-layout materializer.")
        return materialize_numpy(cls, node, arguments, context)

    return materialized


def _wrap_factored(cost_factors):
    @wraps(cost_factors)
    def factored(cls, inputs, attrs, return_type):
        if not has_ops(attrs):
            return cost_factors(cls, inputs, attrs, return_type)
        from flagmega.ir.ops.core import _local_cost_type, get_definition, tensor_nbytes
        operands = semantic_inputs(cls, inputs, attrs)
        bare = split_ops(attrs)
        base_type = cls.infer_call_type(operands, bare)
        metric = cost_factors(cls, operands, bare, base_type)
        if metric is None:
            return None
        arithmetic = {
            key: getattr(metric, key)
            for key in ("cpu_cycles", "elementwise_operations", "simt_fma_operations",
                        "tensor_core_mac_operations", "dp4a_mac_operations")
        }
        bodies = [(attrs["pre_ops"][parameter.name], parameter.type_of(inputs))
                  for parameter in cls.input_parameters
                  if parameter.name in attrs.get("pre_ops", {})]
        post = attrs.get("post_ops", ())
        fields = result_fields(base_type)
        count = min(len(post), len(fields))
        bodies.extend((body, value_type)
                      for body, value_type in zip(post[:count], fields[:count], strict=True)
                      if body is not None)
        for body, value_type in bodies:
            nodes = body.specialize(value_type)
            node_map = {node.id: node for node in nodes}
            for node in nodes[1:]:
                if node.op in {"builtin.scalar_const", "builtin.splat_const"}:
                    continue
                factors = get_definition(node.op).cost_factors(tuple(node_map[value] for value in node.inputs),
                                                               node.attrs, node.type)
                if factors is None:
                    return None
                for key in arithmetic:
                    arithmetic[key] += getattr(factors, key)
        # Register bodies have no independent materialized inputs/outputs.
        # The typed candidate API, unlike result-only cost(), can account for
        # the real storage at every external call boundary.
        reads = [tensor_nbytes(_local_cost_type(value.type)) for value in inputs]
        writes = [tensor_nbytes(_local_cost_type(value)) for value in result_fields(return_type)]
        if None in reads or None in writes:
            return None
        return replace(metric, **arithmetic, block_local_memory_load_bytes=sum(reads),
                       block_local_memory_store_bytes=sum(writes))

    return factored


def _wrap_distributed_inputs(input_tuples):
    @wraps(input_tuples)
    def distributed_inputs(cls, choices, attrs):
        if not has_ops(attrs):
            yield from input_tuples(cls, choices, attrs)
            return
        maps = _semantic_choice_maps(cls, choices, attrs)
        for effective in input_tuples(cls, tuple(tuple(values) for values in maps), split_ops(attrs)):
            if len(effective) != len(maps) or any(
                value not in mapping for value, mapping in zip(effective, maps, strict=True)
            ):
                continue
            for storage in product(*(mapping[value] for value, mapping in zip(effective, maps, strict=True))):
                try:
                    cls.infer_call_type(tuple(_type_node(value) for value in storage), attrs)
                except IRSchemaError:
                    continue
                yield tuple(storage)

    return distributed_inputs


def _wrap_distributed_outputs(output_candidates):
    @wraps(output_candidates)
    def distributed_outputs(cls, choices, output_type, attrs):
        if not has_ops(attrs):
            return output_candidates(cls, choices, output_type, attrs)
        maps = _semantic_choice_maps(cls, choices, attrs)
        post = attrs.get("post_ops", ())
        fields = result_fields(output_type)
        if post and len(post) != len(fields):
            return ()
        base_fields = tuple(body.input_type if body is not None else field
                            for body, field in zip(post, fields, strict=True)) if post else fields
        base_type = TupleType(base_fields) if isinstance(output_type, TupleType) else base_fields[0]
        results = []
        for candidate in output_candidates(cls, tuple(tuple(values) for values in maps), base_type, split_ops(attrs)):
            try:
                result = post_type(candidate, attrs) if post else candidate
            except IRSchemaError:
                continue
            if logical_type(result) == logical_type(output_type):
                results.append(result)
        return tuple(dict.fromkeys(results))

    return distributed_outputs


def _wrap_distributed_inverse(inverse_inputs):
    @wraps(inverse_inputs)
    def distributed_inverse(cls, output_type, logical_inputs, attrs):
        if not has_ops(attrs):
            return inverse_inputs(cls, output_type, logical_inputs, attrs)
        try:
            operands = semantic_inputs(cls, tuple(_type_node(value) for value in logical_inputs), attrs)
        except IRSchemaError:
            return ()
        bases = _inverse_post_types(output_type, attrs)
        if bases is None:
            return None
        bodies = {parameter.input_index: attrs.get("pre_ops", {}).get(parameter.name)
                  for parameter in cls.input_parameters}
        results = []
        for base in bases:
            tuples = inverse_inputs(cls, base, tuple(value.type for value in operands), split_ops(attrs))
            if tuples is None:
                return None
            for effective in tuples:
                if len(effective) != len(logical_inputs):
                    continue
                choices = tuple(_inverse_fusion_types(bodies[index], value) if bodies.get(index) is not None
                                else (value,) for index, value in enumerate(effective))
                if any(value is None for value in choices):
                    return None
                for storage in product(*choices):
                    if any(logical_type(value) != logical_type(original)
                           for value, original in zip(storage, logical_inputs, strict=True)):
                        continue
                    try:
                        if cls.infer_call_type(tuple(_type_node(value) for value in storage), attrs) == output_type:
                            results.append(tuple(storage))
                    except IRSchemaError:
                        continue
        return tuple(dict.fromkeys(results))

    return distributed_inverse


def install_op_fusion(definition):
    """Leave the no-fusion path direct; wrap only common op entry points.

    Attributes are stripped before calling each op's normalizer/inference, so
    operators can continue to own strict, closed ParameterInfo schemas.
    """
    normalize = definition.normalize_attrs.__func__
    infer = definition.infer_type.__func__
    evaluate = definition.evaluate.__func__
    ir_attrs = definition.ir_attrs.__func__
    cost = definition.cost.__func__
    cost_factors = definition.cost_factors.__func__
    materialize_numpy = definition.materialize_numpy.__func__
    input_tuples = definition.distributed_input_type_tuples.__func__
    output_candidates = definition.distributed_output_type_candidates.__func__
    inverse_inputs = definition.infer_distributed_input_types.__func__

    definition.distributed_input_type_tuples = classmethod(_wrap_distributed_inputs(input_tuples))
    definition.distributed_output_type_candidates = classmethod(_wrap_distributed_outputs(output_candidates))
    definition.infer_distributed_input_types = classmethod(_wrap_distributed_inverse(inverse_inputs))
    definition.normalize_attrs = classmethod(_wrap_normalized(normalize))
    definition.ir_attrs = classmethod(_wrap_serialized(ir_attrs))
    definition.infer_type = classmethod(_wrap_inferred(infer))
    definition.evaluate = classmethod(_wrap_evaluated(evaluate))
    definition.cost = classmethod(_wrap_costed(cost))
    definition.cost_factors = classmethod(_wrap_factored(cost_factors))
    definition.materialize_numpy = classmethod(_wrap_materialized(materialize_numpy))


__all__ = ["has_ops", "split_ops", "normalize_ops", "semantic_inputs", "install_op_fusion"]
