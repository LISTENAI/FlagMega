# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for elementwise operators."""

from __future__ import annotations


def evaluate_softmax(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().softmax(dim=node.attrs["axis"]).to(value.dtype)


def evaluate_elu(cls, node, arguments, context):
    from flagmega.evaluator.providers.tensor_helpers import reference_torch

    value = cls.value.read(arguments)
    return reference_torch().nn.functional.elu(value.float()).to(value.dtype)


HANDLERS = {
    "nn.elu": evaluate_elu,
    "nn.softmax": evaluate_softmax,
}
