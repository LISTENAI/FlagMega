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


def _torch_sign(x):
    return (x > 0).to(x.dtype) - (x < 0).to(x.dtype)


def evaluate_ple_gate_arm(cls, node, arguments, context):
    value = cls.value.read(arguments)
    epsilon = float(node.attrs.get("floor_epsilon", 1e-6))
    magnitude = value.float().abs().clamp(min=epsilon)
    return (_torch_sign(value.float()) * magnitude.sqrt()).sigmoid().to(value.dtype)


HANDLERS = {
    "nn.elu": evaluate_elu,
    "nn.ple_gate_arm": evaluate_ple_gate_arm,
    "nn.softmax": evaluate_softmax,
}
