# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Jinja template lookup for C++ kernel implementations.

The resolution rules match ``codegen/triton/templates.py`` exactly -- same
``kernel/variant`` identity, same platform/architecture specialization
fallback -- so a kernel implemented for both backends is named the same way in
both trees. Only the file extension and template root differ.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateError, pass_context

from flagmega.codegen.categories import KERNEL_FAMILY_CATEGORIES
from flagmega.codegen.cpp.expressions import cpp_scalar_type, translate
from flagmega.codegen.cpp.fusion import elementwise_program, ordered_casts
from flagmega.errors import CodegenError

_SNAKE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class CppKernelTemplateSpec:
    """Template identity derived from a selected TIR candidate."""

    kernel: str
    variant: str
    platform: str | None = None
    architecture: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("kernel", "variant", "platform", "architecture"):
            value = getattr(self, field_name)
            if value is not None and not _SNAKE_NAME.fullmatch(value):
                raise CodegenError(
                    f"C++ template {field_name} must be snake_case, got {value!r}."
                )
        if self.architecture is not None and self.platform is None:
            raise CodegenError("A C++ architecture specialization requires a platform.")


class CppTemplateRegistry:
    """Resolve per-kernel C++ implementations with the Triton fallback rules."""

    def __init__(self, root: str | Path | None = None) -> None:
        self._default_root = (Path(__file__).parent / "templates").resolve()
        self.root = Path(root) if root is not None else self._default_root
        self._is_custom_root = self.root.resolve() != self._default_root
        self.environment = Environment(
            loader=FileSystemLoader(str(self.root)),
            undefined=StrictUndefined,
            extensions=("jinja2.ext.do",),
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
            autoescape=False,
        )
        # `cppexpr` is how templates consume the renderer's index/predicate
        # algebra: the strings are Python expressions, and the filter is the
        # only sanctioned path that turns them into C++. A template that
        # interpolates one directly would emit Python `//` into C++.
        from flagmega.codegen.cpp.platforms.amd import fold_layer_calls
        self.environment.filters["fold_layer_calls"] = fold_layer_calls
        self.environment.filters["cppexpr"] = _expression
        self.environment.filters["cpptype"] = cpp_scalar_type
        self.environment.filters["cppargs"] = _argument_list
        self.environment.filters["cppfloat"] = _float_literal
        self.environment.filters["cppfusion"] = elementwise_program
        self.environment.filters["cppcasts"] = ordered_casts

    def candidates(self, spec: CppKernelTemplateSpec) -> tuple[str, ...]:
        spec = CppKernelTemplateSpec(
            spec.kernel,
            spec.variant,
            spec.platform,
            spec.architecture,
        )
        category = KERNEL_FAMILY_CATEGORIES.get(spec.kernel)
        bases = [f"kernels/{category}/{spec.kernel}"] if category is not None else []
        if self._is_custom_root:
            bases.append(f"kernels/{spec.kernel}")
        prefixes: list[str] = []
        if spec.architecture is not None:
            prefixes.append(f"platforms/{spec.platform}/{spec.architecture}/")
        if spec.platform is not None:
            prefixes.append(f"platforms/{spec.platform}/")
        prefixes.append("")
        return tuple(f"{base}/{prefix}{spec.variant}.cpp.jinja" for prefix in prefixes for base in bases)

    def available(self, spec: CppKernelTemplateSpec) -> bool:
        return any(
            (self.root / relative).is_file() for relative in self.candidates(spec)
        )

    def resolve(self, spec: CppKernelTemplateSpec) -> str:
        candidates = self.candidates(spec)
        for relative in candidates:
            if (self.root / relative).is_file():
                return relative
        raise CodegenError(
            f"No C++ template implements {spec.kernel}/{spec.variant}; "
            f"searched {list(candidates)}. Either add the template under "
            f"{self.root}, or compile this model with the Triton backend."
        )

    def render(self, template_name: str, context: Mapping[str, object]) -> str:
        try:
            return self.environment.get_template(template_name).render(**context)
        except TemplateError as error:
            raise CodegenError(
                f"Failed to render C++ template {template_name}: {error}"
            ) from error


def _scalar_types(context) -> dict[str, str]:
    return {name: str(info["type"]) for name, info in context.get("argument_types", {}).items()
            if not info.get("pointer", True)}


@pass_context
def _expression(context, value: object) -> str:
    return translate(
        value,
        scalar_types=_scalar_types(context),
        rdata_chunks=context.get("hexagon_rdata_chunks"),
    )


@pass_context
def _argument_list(context, value: object) -> str:
    """Translate a comma-separated renderer argument list into C++.

    A call event's ``arguments`` is one string holding several expressions, so
    translating it as a single expression would fail on the commas. Split on
    top-level commas only: an argument can itself contain commas inside
    parentheses or brackets.
    """

    text = str(value)
    arguments: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index])
            start = index + 1
    arguments.append(text[start:])
    scalar_types = _scalar_types(context)
    rdata_chunks = context.get("hexagon_rdata_chunks")
    return ", ".join(
        translate(
            argument,
            scalar_types=scalar_types,
            rdata_chunks=rdata_chunks,
            allow_bare_rdata=True,
        )
        for argument in arguments
        if argument.strip()
    )


def _float_literal(value: object) -> str:
    """Spell a renderer constant as a C++ float literal.

    Pad values and reduction neutrals arrive as Python numbers (``0``,
    ``-inf``), and ``0`` would otherwise emit as an int and change the type of
    the conditional expression it sits in.
    """

    number = float(value)
    if math.isnan(number):
        return "__builtin_nanf(\"\")"
    if number == float("inf"):
        return "__builtin_inff()"
    if number == float("-inf"):
        return "(-__builtin_inff())"
    return f"{number!r}f"


__all__ = ["CppKernelTemplateSpec", "CppTemplateRegistry"]
