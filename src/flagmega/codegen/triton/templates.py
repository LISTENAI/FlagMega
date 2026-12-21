# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Jinja template lookup for selected semantic TIR kernels."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateError

from flagmega.codegen.categories import KERNEL_FAMILY_CATEGORIES
from flagmega.errors import CodegenError
from flagmega.ir import IRModule

_SNAKE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_DIGIT_STEM_WORDS = {"2": "two"}


def _require_codegen(condition: bool, message: str) -> None:
    if not condition:
        raise CodegenError(message)


def _arch_template_stems(variant: str, platform: str | None, architecture: str | None) -> tuple[str, ...]:
    """Return ordered template stems for the architecture directory."""
    stems: list[str] = []
    if architecture is not None:
        if variant.startswith(f"{architecture}_"):
            stripped = variant.removeprefix(f"{architecture}_")
            if stripped and stripped[0].isdigit():
                word = _DIGIT_STEM_WORDS.get(stripped[0], f"v{stripped[0]}")
                stripped = f"{word}_{stripped[1:]}"
            stems.append(stripped)
        elif f"_{architecture}_" in variant:
            stems.append(variant.replace(f"_{architecture}_", "_"))
        if platform is not None and variant.startswith(f"{platform}_"):
            stems.append(variant.removeprefix(f"{platform}_"))
    stems.append(variant)
    return tuple(dict.fromkeys(stems))


@dataclass(frozen=True)
class KernelTemplateSpec:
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
                    f"Triton template {field_name} must be snake_case, got {value!r}."
                )
        if self.architecture is not None and self.platform is None:
            raise CodegenError("A Triton architecture specialization requires a platform.")


@dataclass(frozen=True)
class RenderedKernelTemplate:
    spec: KernelTemplateSpec
    template: str
    source: str


COUNTER_SLOT_ARGUMENT = "_flagmega_counters"


class TritonTemplateRegistry:
    """Resolve per-kernel implementations with deterministic specialization fallback."""

    def __init__(self, root: str | Path | None = None) -> None:
        self._default_root = (Path(__file__).parent).resolve()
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
        from .programs.pipeline_geometry import PREFETCH_PROGRESS_SLOTS, phase_alignment

        self.environment.globals.update(require_codegen=_require_codegen, phase_alignment=phase_alignment,
                                        prefetch_slots=PREFETCH_PROGRESS_SLOTS)

    def counter_slots(self, platform: str, architecture: str) -> int:
        """int64 device counters each call of ``counter_families`` may use.

        A positive count gives every such call its own ``counter_slots``
        counters starting at ``call.counter_base`` in ``COUNTER_SLOT_ARGUMENT``,
        and threads that argument through every function on a call path to one.
        A call receives counters only when a grid-wide barrier provably
        separates its executions (``counter_lifetime``); a call without
        ``counter_base`` must not use counters. The runtime allocates the
        counters once and zeroes them when it prepares the kernel; launches and
        graph replays do not clear them, so every execution of a call must
        leave its counters at zero before that barrier.
        """
        return 0

    def counter_families(self, platform: str, architecture: str) -> frozenset[str]:
        """Kernel families whose calls receive the ``counter_slots`` counters."""
        return frozenset()

    def candidates(self, spec: KernelTemplateSpec) -> tuple[str, ...]:
        # Constructing another value applies validation even when callers use
        # dataclasses.replace or deserialize an object without __init__.
        spec = KernelTemplateSpec(
            spec.kernel,
            spec.variant,
            spec.platform,
            spec.architecture,
        )
        category = KERNEL_FAMILY_CATEGORIES.get(spec.kernel)
        bases = [f"kernels/{category}/{spec.kernel}"] if category is not None else []
        if self._is_custom_root:
            bases.append(f"kernels/{spec.kernel}")
        locations: list[tuple[str, tuple[str, ...]]] = []
        if spec.architecture is not None:
            locations.append((
                f"platforms/{spec.platform}/{spec.architecture}/",
                _arch_template_stems(spec.variant, spec.platform, spec.architecture),
            ))
            if (spec.platform == "nvidia" and spec.architecture == "sm120"
                    and (spec.variant.startswith("sm90_") or "_sm90_" in spec.variant)):
                locations.append((
                    "platforms/nvidia/sm90/",
                    _arch_template_stems(spec.variant, "nvidia", "sm90"),
                ))
        if spec.platform is not None:
            platform_stems = tuple(dict.fromkeys((spec.variant.removeprefix(f"{spec.platform}_"), spec.variant)))
            common = f"platforms/{spec.platform}/common/"
            if any((self.root / base / common).is_dir() for base in bases):
                locations.append((common, platform_stems))
            locations.append((f"platforms/{spec.platform}/", platform_stems))
        locations.append(("", (spec.variant,)))
        return tuple(
            f"{base}/{prefix}{stem}.py.jinja" for prefix, stems in locations for stem in stems for base in bases
        )

    def resolve(self, spec: KernelTemplateSpec) -> str:
        candidates = self.candidates(spec)
        for relative in candidates:
            if (self.root / relative).is_file():
                return relative
        raise CodegenError(
            f"No Triton template implements {spec.kernel}/{spec.variant}; "
            f"searched {list(candidates)}."
        )

    def render_kernel(
        self,
        spec: KernelTemplateSpec,
        context: Mapping[str, object],
    ) -> RenderedKernelTemplate:
        template_name = self.resolve(spec)
        return RenderedKernelTemplate(
            spec,
            template_name,
            self.render(template_name, context),
        )

    def prepare(self, template_name: str, context: Mapping[str, object]) -> None:
        """Compose context and loader changes before evaluating the template."""

    def render(self, template_name: str, context: Mapping[str, object]) -> str:
        try:
            self.prepare(template_name, context)
            return self.environment.get_template(template_name).render(**context)
        except TemplateError as error:
            raise CodegenError(
                f"Failed to render Triton template {template_name}: {error}"
            ) from error


def module_template_target(module: IRModule) -> tuple[str, str]:
    """Read the concrete target-owned template namespace from selected TIR."""

    value = module.metadata.get("codegen_template_target")
    if not isinstance(value, Mapping):
        raise CodegenError(
            "Selected TIR has no target-owned codegen_template_target metadata.",
            stage=module.stage,
        )
    platform = str(value.get("platform", ""))
    architecture = str(value.get("architecture", ""))
    # Reuse the public identity validator instead of accepting renderer-local
    # spelling or target-name parsing conventions.
    KernelTemplateSpec("identity", "identity", platform, architecture)
    return platform, architecture


__all__ = [
    "COUNTER_SLOT_ARGUMENT",
    "KernelTemplateSpec",
    "RenderedKernelTemplate",
    "TritonTemplateRegistry",
    "module_template_target",
]
