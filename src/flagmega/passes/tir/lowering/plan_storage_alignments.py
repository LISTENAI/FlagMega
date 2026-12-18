# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commit semantic TIR operand alignment contracts before storage/view planning."""

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import kernel_dispatch_of, verify_module
from flagmega.ir.tir.kernels.implementation_alignment import implementation_alignments as implementation_alignments
from flagmega.ir.tir.kernels.implementation_alignment import (
    satisfies_alignment_contract as satisfies_alignment_contract,
)
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables
from flagmega.ir.tir.kernels.microkernel_registry import TIRMicroKernelContext


def plan_storage_alignments(module, registry, implementation_model, *, capability=None):
    """Preserve all currently legal implementation interfaces in the planned ABI.

    No selection records/defaults are read or written. Existing explicit
    contracts remain authoritative, including when resuming on another target.
    """
    functions = []
    changed = False
    for function in module.kernel_callable_map.values():
        parameters = tuple(p for p in function.parameters if p.role.value != "metadata")
        dispatch = kernel_dispatch_of(function)
        if dispatch is None or all(p.alignment_bytes is not None for p in parameters):
            functions.append(function)
            continue
        implementations = ()
        if dispatch.microkernel is not None:
            # These are already concrete semantic-TIR operations, not a later
            # microkernel choice. Their interface is part of the incoming IR.
            implementations = (dispatch.microkernel,)
        elif (provider := registry.provider_for(dispatch.semantic_op)) is not None:
            proposal = provider.propose(TIRMicroKernelContext(module, function, dispatch, implementation_model))
            if proposal is not None:
                implementations = tuple(
                    implementation_model.implementation(candidate.id) for candidate in proposal.candidates
                )
                if any(value is None for value in implementations):
                    raise IRVerificationError(
                        f"Alignment planning for @{function.name} references an unknown implementation."
                    )
        legal = tuple(
            value
            for value in implementations
            if satisfies_alignment_contract(function, value)
            and (capability is None or capability.supports(value.requires))
        )
        if implementations and not legal:
            raise IRVerificationError(
                f"No implementation satisfies the declared alignment contract of @{function.name}."
            )
        requirements = {}
        for implementation in legal:
            for name, alignment in implementation_alignments(function, implementation).items():
                requirements[name] = max(requirements.get(name, 1), alignment)
        functions.append(replace(function, parameters=tuple(
            replace(parameter, alignment_bytes=requirements.get(parameter.name, 1))
            if parameter.role.value != "metadata" and parameter.alignment_bytes is None else parameter
            for parameter in function.parameters)))
        changed = True
    return verify_module(replace_kernel_callables(module, functions)) if changed else module


__all__ = ["implementation_alignments", "plan_storage_alignments", "satisfies_alignment_contract"]
