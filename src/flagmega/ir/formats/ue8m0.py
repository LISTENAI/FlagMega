# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Block FP8 quantization with a power-of-two scale rounded upward."""


from flagmega.ir.ops.core import get_evaluation_helper


def ue8m0_quantize(grouped):
    return get_evaluation_helper("ue8m0_quantize")(grouped)
