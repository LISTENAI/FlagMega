# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution preservation for shape changes on broadcast axes."""

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType


def preserve_unchanged_axes(source, output):
    if not isinstance(source, DistributedType):
        return output
    for axis, (before, after) in enumerate(zip(source.tensor.shape, output.shape, strict=True)):
        if before != after and source.axis_policies[axis] != SBP.broadcast():
            raise IRSchemaError("Shape transforms on split axes require explicit resharding.")
    return replace(source, tensor=output)


def inverse_unchanged_axes(output, source):
    if not isinstance(output, DistributedType):
        return ()
    if any(before != after and policy != SBP.broadcast()
           for before, after, policy in zip(source.shape, output.tensor.shape, output.axis_policies, strict=True)):
        return ()
    return ((replace(output, tensor=source),),)
