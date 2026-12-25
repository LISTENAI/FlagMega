# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable microkernel contracts for decomposed attention primitives."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

from flagmega.codegen.triton.microkernels.core import TIRMicroKernelContext, TIRMicroKernelProposal
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import get_definition

_FAMILY_BY_OP = {
    "nn.rotary_embedding": "rotary_embedding",
    "nn.rope": "rope",
    "nn.update_paged_attention_kv_cache": "update_paged_attention_kv_cache",
    "nn.update_paged_attention_kv_cache_pair": "update_paged_attention_kv_cache_pair",
    "nn.qsa_indexer": "qsa_indexer",
    "nn.ple_gate": "ple_gate",
    "nn.ple_short_conv": "ple_short_conv",
    "nn.ple_grouped_gate": "ple_grouped_gate",
    "nn.ple_gated_norm": "ple_gated_norm",
    "nn.dsa_indexer": "dsa_indexer",
    "nn.dsa_paged_attention": "dsa_paged_attention",
    "nn.dsa_paged_attention_gated": "dsa_paged_attention",
    "nn.rms_norm_rope": "rms_norm_rope",
    "nn.mla_projection": "mla_projection",
    "ftt.vectorized_rope": "rope"}

_ARITY_BY_OP = {
    "nn.rotary_embedding": (2, 2),
    "nn.rope": (3, 1),
    "nn.update_paged_attention_kv_cache": (4, 1),
    "nn.update_paged_attention_kv_cache_pair": (4, 1),
    "nn.qsa_indexer": (4, 1),
    "nn.ple_gate": (1, 1),
    "nn.ple_short_conv": (3, 2),
    "nn.ple_grouped_gate": (4, 1),
    "nn.ple_gated_norm": (3, 2),
    "nn.dsa_indexer": (10, 1),
    "nn.dsa_paged_attention": (4, 1),
    "nn.dsa_paged_attention_gated": (5, 1),
    "nn.rms_norm_rope": (4, 1),
    "nn.mla_projection": (3, 1),
    "ftt.vectorized_rope": (3, 1)}


class AttentionPrimitiveMicroKernelProvider:
    """Resolve attention semantics through an injected implementation model."""

    op_names = frozenset(_FAMILY_BY_OP)

    def propose(
        self, context: TIRMicroKernelContext
    ) -> TIRMicroKernelProposal | None:
        dispatch = context.dispatch
        operation = dispatch.semantic_op
        family = _FAMILY_BY_OP.get(operation)
        if family is None:
            return None
        _validate_arity(
            operation,
            dispatch.arguments,
            dispatch.outputs,
        )
        _validate_semantic_contract(operation, dispatch.semantic_attrs)
        implementations = context.implementations(family, mode="decode")
        if family == "ple_short_conv":
            # The sharded path has a physical TIR selection and task recipe.
            implementations = tuple(impl for impl in implementations if not impl.facts.get("independent_ple_tasks"))
        if family == "dsa_paged_attention":
            # Phased candidates carry a workspace ABI through physical TIR selection.
            implementations = tuple(
                impl
                for impl in implementations
                if not impl.facts.get("phased_whole_head") and not impl.facts.get("phased_dsa_corex")
            )
        if not implementations:
            raise CodegenError(
                f"Implementation model {context.implementation_model.name!r} has no "
                f"decode implementation for semantic op {operation!r}."
            )
        local = tuple(value for value in implementations if value.contract.get("single_owner_ordinary"))
        if local:
            from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

            callers = tuple(node for node in context.module.nodes
                            if node.op == "tir.call" and node.attrs.get("callee") == context.function.name)
            if callers and all(node.metadata.get("kernel_program_kind") == "ordinary"
                               and (mesh := effective_execution_mesh(context.module, node)) is not None
                               and mesh.fixed_size == 1 and mesh.mapping == "row_major" for node in callers):
                implementations = local
            else:
                implementations = tuple(value for value in implementations if value not in local)
        candidates = tuple(context.candidate(value) for value in implementations)
        return TIRMicroKernelProposal(
            candidates,
            context.choose_default(family, candidates, function=context.function),
        )


def _validate_arity(
    operation: str,
    arguments: tuple[str, ...],
    outputs: tuple[str, ...],
) -> None:
    expected_arguments, expected_outputs = _ARITY_BY_OP[operation]
    argument_count_matches = len(arguments) == expected_arguments
    if operation == "nn.rotary_embedding":
        argument_count_matches = len(arguments) in (2, 3)
    elif operation == "nn.rms_norm_rope":
        argument_count_matches = len(arguments) in (4, 5)
    elif operation == "nn.ple_short_conv":
        argument_count_matches = len(arguments) >= expected_arguments
    if not argument_count_matches or len(outputs) != expected_outputs:
        raise CodegenError(
            f"Semantic op {operation!r} requires {expected_arguments} arguments and "
            f"{expected_outputs} outputs, got {len(arguments)} and {len(outputs)}."
        )


def _validate_semantic_contract(
    operation: str, attrs: Mapping[str, object]
) -> None:
    if operation == "nn.rotary_embedding":
        head_dim = _positive_int(attrs, "head_dim", operation)
        if head_dim % 2:
            raise CodegenError("RotaryEmbedding head_dim must be even.")
        _positive_real(attrs, "theta", operation)
        _positive_real(attrs, "attention_scaling", operation)
        return
    if operation in {"nn.rope", "ftt.vectorized_rope"}:
        try:
            get_definition(operation).normalize_attrs(attrs)
        except IRSchemaError as error:
            raise CodegenError(str(error)) from error
        return
    if operation == "nn.update_paged_attention_kv_cache":
        if attrs.get("cache_kind") not in {"key", "value"}:
            raise CodegenError("Paged-attention cache_kind must be key or value.")
        _attention_layout(attrs, operation)
        return
    if operation == "nn.update_paged_attention_kv_cache_pair":
        try:
            get_definition(operation).normalize_attrs(attrs)
        except IRSchemaError as error:
            raise CodegenError(str(error)) from error
        _attention_layout(attrs, operation)
        return
    if operation in {"nn.dsa_indexer", "nn.dsa_paged_attention", "nn.mla_projection",
                     "nn.qsa_indexer", "nn.ple_gate", "nn.ple_short_conv",
                     "nn.dsa_paged_attention_gated", "nn.rms_norm_rope",
                     "nn.ple_grouped_gate", "nn.ple_gated_norm"}:
        try:
            get_definition(operation).normalize_attrs(attrs)
        except IRSchemaError as error:
            raise CodegenError(str(error)) from error
        if operation in {"nn.dsa_paged_attention", "nn.dsa_paged_attention_gated"}:
            _attention_layout(attrs, operation)
        return
    raise CodegenError(f"Unknown attention semantic op {operation!r}.")


def _attention_layout(
    attrs: Mapping[str, object], operation: str
) -> tuple[str, str, str]:
    value = attrs.get("layout")
    if not isinstance(value, (tuple, list)):
        raise CodegenError(f"Semantic op {operation!r} requires an attention layout.")
    layout = tuple(str(axis) for axis in value)
    if len(layout) != 3 or set(layout) != {"seq", "head", "dim"}:
        raise CodegenError(
            f"Semantic op {operation!r} has invalid attention layout {layout!r}."
        )
    return layout


def _positive_int(
    attrs: Mapping[str, object], name: str, operation: str
) -> int:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CodegenError(
            f"Semantic op {operation!r} requires positive integer {name}."
        )
    return value


def _positive_real(
    attrs: Mapping[str, object], name: str, operation: str
) -> float:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, Real) or value <= 0:
        raise CodegenError(
            f"Semantic op {operation!r} requires positive real {name}."
        )
    return float(value)


__all__ = ["AttentionPrimitiveMicroKernelProvider"]
