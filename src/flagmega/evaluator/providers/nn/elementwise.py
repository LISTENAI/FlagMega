# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for elementwise operators."""

from __future__ import annotations


def evaluate_softmax(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().softmax(dim=node.attrs["axis"]).to(value.dtype)


HANDLERS = {
    "nn.softmax": evaluate_softmax,
}
