# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation dispatch and built-in providers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from flagmega.contracts.evaluator import EvaluateProvider
from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.fusion import evaluate_fused_op, evaluate_fusion
from flagmega.ir.ops.core import OpDefinition, get_definition, register_evaluation_helper


class EvaluateProviderRegistry:
    def __init__(self):
        self._providers: dict[str, EvaluateProvider] = {}

    def register(self, provider: EvaluateProvider) -> None:
        duplicate = provider.op_names.intersection(self._providers)
        if duplicate:
            raise ValueError(f"Evaluation providers already registered for {sorted(duplicate)}.")
        self._providers.update(dict.fromkeys(provider.op_names, provider))

    def _inherited_provider(self, op_name: str) -> tuple[_FunctionProvider | None, type[OpDefinition] | None]:
        try:
            definition = get_definition(op_name)
        except KeyError:
            return None, None
        for base in definition.__mro__[1:]:
            provider = self._providers.get(getattr(base, "op_name", None))
            if isinstance(provider, _FunctionProvider):
                return provider, definition
        return None, None

    def supports_op(self, op_name: str) -> bool:
        return op_name in self._providers or self._inherited_provider(op_name)[0] is not None

    def evaluate_op(self, op_name, node, arguments, context):
        provider = self._providers.get(op_name)
        if provider is not None:
            return provider.evaluate(node, arguments, context)
        inherited, definition = self._inherited_provider(op_name)
        if inherited is None:
            raise EvaluationError(f"No evaluation provider for {op_name!r}.", node_id=node.id)
        return inherited.handler(definition, node, arguments, context)

    evaluate_fusion = staticmethod(evaluate_fusion)
    evaluate_fused_op = staticmethod(evaluate_fused_op)


@dataclass(frozen=True)
class _FunctionProvider:
    op_name: str
    handler: Callable

    @property
    def op_names(self) -> frozenset[str]:
        return frozenset({self.op_name})

    def evaluate(self, node, arguments, context):
        return self.handler(get_definition(self.op_name), node, arguments, context)


def register_builtin_providers(registry: EvaluateProviderRegistry) -> None:
    from flagmega.evaluator.providers import builtin, distributed, math, shapes, tensor_helpers, tensors, tir
    from flagmega.evaluator.providers.nn import (
        attention,
        elementwise,
        embedding,
        matmul,
        moe,
        norm,
        quantized,
        recurrent,
        residual,
        sampling,
        tensor,
    )

    for module in (
        builtin, distributed, math, shapes, tensors, tir,
        attention, elementwise, embedding, matmul, moe, norm, quantized, recurrent, residual, sampling, tensor,
    ):
        for op_name, handler in module.HANDLERS.items():
            registry.register(_FunctionProvider(op_name, handler))
    for helper in (
        tensor_helpers.reference_torch,
        tensor_helpers.ue8m0_quantize,
        tensor_helpers.dequantize_e2m1,
        tensor_helpers.norm_stats_value,
        tensor_helpers.scaled_projection,
        attention.paged_attention_scalar_value,
        attention.qwen3_paged_attention,
        recurrent.delta_rule_log_prefix,
        recurrent.gated_delta_net_convolution,
        recurrent.gated_delta_net_recurrent_core,
    ):
        register_evaluation_helper(helper.__name__, helper)


default_evaluate_registry = EvaluateProviderRegistry()
register_builtin_providers(default_evaluate_registry)
