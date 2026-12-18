# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TIR operand alignment contracts used by planning and candidate validation."""

from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of
from flagmega.ir.tir.pipeline.transfer_pipeline_validation import verify_transfer_sources


def implementation_alignments(function, implementation):
    """Read declared interface requirements, independent of candidate preference."""
    dispatch = kernel_dispatch_of(function)
    pipeline = implementation.transfer_pipeline
    requirements = {}
    if pipeline is None:
        return requirements
    verify_transfer_sources(function, dispatch, implementation, check_alignment=False)
    for channel in pipeline.channels:
        for index in channel.source_argument_indices:
            name = dispatch.arguments[index]
            requirements[name] = max(requirements.get(name, 1), channel.source_alignment_bytes)
    return requirements


def satisfies_alignment_contract(function, implementation):
    return all(function.parameter_map[name].alignment_bytes is None
               or required <= function.parameter_map[name].alignment_bytes
               for name, required in implementation_alignments(function, implementation).items())
