# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Python IR constructors bound from registered op definitions."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import Parameter, Signature
from typing import Any

from flagmega.ir.core.model import Node
from flagmega.ir.ops.core import construction_scope, definitions, register_op_listener

Metadata = Mapping[str, Any] | None


class _FunctionalNamespace(type):
    def __getattr__(owner, name):
        definitions()
        try:
            value = vars(owner)[name]
            return value.__get__(None, owner) if isinstance(value, staticmethod) else value
        except KeyError:
            raise AttributeError(name) from None


class _math(metaclass=_FunctionalNamespace):
    @staticmethod
    def silu_mul(
        value: Node,
        multiplier: Node,
        *,
        silu_name: str | None = None,
        name: str | None = None,
        metadata: Metadata = None,
    ) -> Node:
        """Convenience graph builder for ``mul(silu(value), multiplier)``."""

        activated = F.math.silu(value, name=silu_name, metadata=metadata)
        return F.math.mul(activated, multiplier, name=name, metadata=metadata)


class _tensors(metaclass=_FunctionalNamespace):
    @staticmethod
    def get_items(
        value: Node,
        *indices: int,
        name_prefix: str | None = None,
        metadata: Metadata = None,
    ) -> tuple[Node, ...]:
        """Convenience projection of several tuple fields."""

        return tuple(
            F.tensors.get_item(
                value,
                index,
                name=None if name_prefix is None else f"{name_prefix}_{index}",
                metadata=metadata,
            )
            for index in indices
        )


class F(metaclass=_FunctionalNamespace):
    """Functional namespaces used by editable Python IR."""

    math = _math
    tensors = _tensors

    @staticmethod
    def with_ops(function, *arguments: Node, pre_ops=None, post_ops=(), **attributes) -> Node:
        """Attach typed PreOps and PostOps to an ordinary constructor."""
        definition = getattr(function, "__flagmega_op_definition__", None)
        if definition is None:
            raise TypeError("F.with_ops requires an ordinary F.* op constructor.")
        return definition.construct(*arguments, pre_ops=pre_ops or {}, post_ops=post_ops, **attributes)


def _constructor_signature(definition):
    if definition.functional_signature is not None:
        return definition.functional_signature
    parameters = [
        Parameter(
            parameter.name,
            Parameter.VAR_POSITIONAL if parameter.variadic and parameter.name != definition.functional_optional_operand
            else Parameter.POSITIONAL_OR_KEYWORD,
            default=None if parameter.name == definition.functional_optional_operand else Parameter.empty,
            annotation=Node | None if parameter.name == definition.functional_optional_operand else Node,
        )
        for parameter in definition.input_parameters
    ]
    variadic = any(parameter.variadic for parameter in definition.input_parameters)
    parameters.extend(
        Parameter(parameter.name, Parameter.POSITIONAL_OR_KEYWORD
                  if parameter.positional and not variadic else Parameter.KEYWORD_ONLY,
                  default=Parameter.empty if parameter.required else parameter.default)
        for parameter in definition.attribute_parameters
    )
    parameters.extend((
        Parameter("name", Parameter.KEYWORD_ONLY, default=None, annotation=str | None),
        Parameter("metadata", Parameter.KEYWORD_ONLY, default=None, annotation=Metadata),
    ))
    return Signature(parameters, return_annotation=Node)


def _bind_op_constructor(definition):
    namespace, name = definition.namespace, definition.functional_name
    if namespace is None or name is None:
        return
    owner = vars(F).get(namespace)
    if owner is None:
        owner = _FunctionalNamespace(f"_{namespace}", (), {"__module__": __name__})
        setattr(F, namespace, owner)

    def constructor(*operands, **attributes):
        return definition.construct_functional(*operands, **attributes)

    constructor.__name__ = name
    constructor.__qualname__ = f"{owner.__name__}.{name}"
    constructor.__signature__ = _constructor_signature(definition)
    constructor.__doc__ = definition.__doc__
    constructor.__flagmega_op_definition__ = definition
    setattr(owner, name, staticmethod(constructor))


register_op_listener(_bind_op_constructor)
for _definition in definitions(load_dialects=False):
    _bind_op_constructor(_definition)


__all__ = ["F", "construction_scope"]
