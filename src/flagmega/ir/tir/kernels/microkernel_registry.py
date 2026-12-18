# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral registry for selecting implementations of semantic TIR ops."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from flagmega.errors import CodegenError
from flagmega.ir import Candidate, IRModule, KernelDispatch, PrimFunction
from flagmega.ir.tir.memory.shared_workspace_descriptor import TIRSharedWorkspaceDescriptor
from flagmega.ir.tir.pipeline.transfer_pipeline_contract import TIRTransferPipelineContract
from flagmega.ir.tir.pipeline.transfer_pipeline_validation import transfer_dtype_mismatch


class ImplementationLike(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def parameters(self) -> Mapping[str, object]: ...

    @property
    def contract(self) -> Mapping[str, object]: ...

    @property
    def requires(self) -> Sequence[str]: ...

    @property
    def facts(self) -> Mapping[str, object]: ...

    @property
    def shared_workspaces(self) -> Sequence[TIRSharedWorkspaceDescriptor]: ...

    @property
    def transfer_pipeline(self) -> TIRTransferPipelineContract | None: ...


class ImplementationModelLike(Protocol):
    @property
    def name(self) -> str: ...

    def find(self, family: str, **contract: object) -> tuple[ImplementationLike, ...]: ...

    def choose_default(self, family: str, candidate_ids: Sequence[str], **options) -> str: ...


@dataclass(frozen=True)
class TIRMicroKernelProposal:
    """Editable implementation alternatives for one semantic PrimFunction."""

    candidates: tuple[Candidate, ...]
    default_candidate: str

    def __post_init__(self) -> None:
        candidate_ids = tuple(candidate.id for candidate in self.candidates)
        if not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
            raise CodegenError(
                "A TIR microkernel proposal requires non-empty unique candidates."
            )
        if self.default_candidate not in candidate_ids:
            raise CodegenError(
                f"TIR microkernel default {self.default_candidate!r} is not in "
                f"the proposal {candidate_ids}."
            )


@dataclass(frozen=True)
class MicroKernelCostContext:
    module: IRModule
    target: object
    function: PrimFunction
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class TIRMicroKernelContext:
    """Semantic TIR and target catalog visible to a portable provider."""

    module: IRModule
    function: PrimFunction
    dispatch: KernelDispatch
    implementation_model: ImplementationModelLike
    target: object | None = None

    def implementations(
        self, family: str, **contract: object
    ) -> tuple[ImplementationLike, ...]:
        implementations = self.implementation_model.find(family, **contract)
        if not any(implementation.transfer_pipeline for implementation in implementations):
            return implementations
        parameter_map = self.function.parameter_map
        argument_types = tuple(parameter_map[name].type for name in self.dispatch.arguments)
        return tuple(implementation for implementation in implementations
                     if transfer_dtype_mismatch(implementation, argument_types) is None)

    def candidate(self, implementation: ImplementationLike) -> Candidate:
        facts = dict(implementation.facts)
        if implementation.requires:
            facts["requires"] = implementation.requires
        return Candidate(
            implementation.id,
            dict(implementation.parameters),
            facts,
        )

    def choose_default(
        self, family: str, candidates: tuple[Candidate, ...], *, function: PrimFunction | None = None
    ) -> str:
        if (
            function is not None
            and self.target is not None
            and getattr(self.implementation_model, "use_cost_model", False)
        ):
            return self.implementation_model.choose_default(
                family, tuple(candidate.id for candidate in candidates),
                cost_context=MicroKernelCostContext(self.module, self.target, function, candidates),
            )
        if len(candidates) == 1:
            return candidates[0].id
        return self.implementation_model.choose_default(
            family, tuple(candidate.id for candidate in candidates)
        )


class TIRMicroKernelProvider(Protocol):
    op_names: frozenset[str]

    def propose(
        self, context: TIRMicroKernelContext
    ) -> TIRMicroKernelProposal | None: ...


class TIRMicroKernelProviderRegistry:
    """Deterministic semantic-op ownership independent of target vendors."""

    def __init__(self) -> None:
        self._providers: list[TIRMicroKernelProvider] = []
        self._by_op: dict[str, TIRMicroKernelProvider] = {}

    @property
    def op_names(self) -> frozenset[str]:
        return frozenset(self._by_op)

    @property
    def providers(self) -> tuple[TIRMicroKernelProvider, ...]:
        return tuple(self._providers)

    def add(self, provider: TIRMicroKernelProvider) -> None:
        if not provider.op_names:
            raise CodegenError(
                f"TIR microkernel provider {type(provider).__name__} owns no ops."
            )
        duplicates = tuple(sorted(provider.op_names & self._by_op.keys()))
        if duplicates:
            raise CodegenError(
                f"TIR microkernel provider {type(provider).__name__} duplicates "
                f"semantic op ownership {duplicates}."
            )
        self._providers.append(provider)
        for op_name in provider.op_names:
            self._by_op[op_name] = provider

    def provider_for(self, op_name: str) -> TIRMicroKernelProvider | None:
        return self._by_op.get(op_name)


__all__ = [
    "TIRMicroKernelContext",
    "TIRMicroKernelProposal",
    "TIRMicroKernelProvider",
    "TIRMicroKernelProviderRegistry",
]
