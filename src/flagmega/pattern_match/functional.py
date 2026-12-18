# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Functional patterns bound from registered op definitions."""

from __future__ import annotations

from collections.abc import Callable
from inspect import Parameter, Signature

from flagmega.ir.core.model import Node
from flagmega.ir.functional import _FunctionalNamespace
from flagmega.ir.ops.core import definitions, register_op_listener
from flagmega.pattern_match.call_pattern import CallPattern
from flagmega.pattern_match.op_pattern import OpPattern
from flagmega.pattern_match.or_pattern import is_alt
from flagmega.pattern_match.pattern import ExprPattern, Pattern, wildcard
from flagmega.pattern_match.vargs_pattern import VArgsPattern

PatternInput = Pattern | Node | None
Condition = Callable[[Node], bool] | None


def _as_pattern(value: PatternInput, parameter) -> Pattern:
    if value is None:
        return wildcard(type_pattern=parameter.type_pattern)
    if isinstance(value, Pattern):
        return value
    if isinstance(value, Node):
        return ExprPattern(lambda candidate: candidate.id == value.id, type_pattern=parameter.type_pattern)
    raise TypeError(f"Pattern parameter {parameter.name!r} must be a Pattern, Node, or None.")


def _call_pattern(definition, operands, attributes, target_name, call_name, condition) -> CallPattern:
    parameters = definition.input_parameters
    variadic = parameters[-1] if parameters and parameters[-1].variadic else None
    fixed_count = len(parameters) - (variadic is not None)
    fields = tuple(
        _as_pattern(operand, parameters[index] if index < fixed_count else variadic)
        for index, operand in enumerate(operands)
    )
    if variadic is not None and len(fields) == fixed_count:
        # An unspecified tail matches any number of operands of its declared type.
        arguments = VArgsPattern(lambda nodes: (*fields, *(
            wildcard(type_pattern=variadic.type_pattern) for _ in nodes[fixed_count:]
        )))
    else:
        arguments = VArgsPattern(fields)
    constraints = {
        name: definition.normalize_pattern_attr(name, value)
        for name, value in attributes.items() if value is not None
    }
    return CallPattern(OpPattern(definition.op_name, condition, target_name, attributes=constraints),
                       arguments, call_name)


class _math(metaclass=_FunctionalNamespace):
    @staticmethod
    def is_add_commutative(
        lhs: PatternInput = None, rhs: PatternInput = None, *,
        target_name: str | None = None, call_name: str | None = None, condition: Condition = None,
    ) -> Pattern:
        """Match add in either operand order, preferring the declared order."""
        options = dict(target_name=target_name, call_name=call_name, condition=condition)
        return is_alt(F.math.is_add(lhs, rhs, **options), F.math.is_add(rhs, lhs, **options))

    @staticmethod
    def is_mul_commutative(
        lhs: PatternInput = None, rhs: PatternInput = None, *,
        target_name: str | None = None, call_name: str | None = None, condition: Condition = None,
    ) -> Pattern:
        """Match multiply in either operand order, preferring the declared order."""
        options = dict(target_name=target_name, call_name=call_name, condition=condition)
        return is_alt(F.math.is_mul(lhs, rhs, **options), F.math.is_mul(rhs, lhs, **options))

    @staticmethod
    def is_silu_mul(
        value: PatternInput = None, multiplier: PatternInput = None, *,
        silu_name: str | None = None, mul_name: str | None = None,
    ) -> CallPattern:
        """Match a SiLU activation followed by multiplication."""
        return F.math.is_mul(F.math.is_silu(value, call_name=silu_name), multiplier, call_name=mul_name)


class _tensors(metaclass=_FunctionalNamespace):
    @staticmethod
    def is_get_item_at(index: int, value: PatternInput = None, *, call_name: str | None = None) -> CallPattern:
        """Match one exact tuple index."""
        return F.tensors.is_get_item(value, index, call_name=call_name)


class F(metaclass=_FunctionalNamespace):
    """Operator and convenience patterns."""

    math = _math
    tensors = _tensors


def _make_op_pattern(definition, name):
    inputs = definition.input_parameters
    attrs = definition.attribute_parameters
    has_variadic = any(parameter.variadic for parameter in inputs)
    parameters = [
        Parameter(parameter.name, Parameter.VAR_POSITIONAL, annotation=PatternInput)
        if parameter.variadic else Parameter(parameter.name, Parameter.POSITIONAL_OR_KEYWORD,
                                            default=None, annotation=PatternInput)
        for parameter in inputs
    ]
    parameters.extend(
        Parameter(parameter.name, Parameter.POSITIONAL_OR_KEYWORD
                  if parameter.positional and not has_variadic else Parameter.KEYWORD_ONLY, default=None)
        for parameter in attrs
    )
    parameters.extend((
        Parameter("target_name", Parameter.KEYWORD_ONLY, default=None, annotation=str | None),
        Parameter("call_name", Parameter.KEYWORD_ONLY, default=None, annotation=str | None),
        Parameter("condition", Parameter.KEYWORD_ONLY, default=None, annotation=Condition),
    ))
    signature = Signature(parameters, return_annotation=CallPattern)

    def pattern(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        operands = tuple(
            operand for parameter in inputs
            for operand in (values[parameter.name] if parameter.variadic else (values[parameter.name],))
        )
        constraints = {parameter.name: values[parameter.name] for parameter in attrs}
        result_type = constraints.pop(definition.pattern_type_parameter, None)
        effect = constraints.pop("effect", None) if definition.pattern_effect_parameter else None
        condition = definition.pattern_condition(constraints, values["condition"])

        def matches(node: Node) -> bool:
            return ((result_type is None or node.type == result_type)
                    and (effect is None or node.effect == effect)
                    and (condition is None or condition(node)))

        return _call_pattern(
            definition, operands, definition.pattern_attributes(constraints),
            values["target_name"], values["call_name"],
            matches if result_type is not None or effect is not None else condition,
        )

    pattern.__name__ = name
    pattern.__qualname__ = f"_{definition.namespace}.{name}"
    pattern.__signature__ = signature
    pattern.__flagmega_op_definition__ = definition
    return staticmethod(pattern)


def _bind_op_pattern(definition):
    namespace, name = definition.namespace, definition.functional_name
    if namespace is None or name is None:
        return
    owner = vars(F).get(namespace)
    if owner is None:
        owner = _FunctionalNamespace(f"_{namespace}", (), {"__module__": __name__})
        setattr(F, namespace, owner)
    name = f"is_{name}"
    setattr(owner, name, _make_op_pattern(definition, name))


register_op_listener(_bind_op_pattern)
for _definition in definitions(load_dialects=False):
    _bind_op_pattern(_definition)


__all__ = ["F"]
