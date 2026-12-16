# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega.errors import EvaluationError
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements, decode_native_rows


def test_q4_0_decodes_contiguous_halves_in_each_block():
    codes = torch.arange(16, dtype=torch.uint8)
    scales = torch.tensor([[0.125, -0.25], [0.5, 0]], dtype=torch.float16)
    packed = (codes | (codes.flip(0) << 4)).expand(2, 2, 16)
    rows = torch.cat((scales.unsqueeze(-1).view(torch.uint8), packed), dim=-1).reshape(2, 36)
    signed_codes = torch.cat((codes, codes.flip(0))).float() - 8
    expected = (scales.float().unsqueeze(-1) * signed_codes).reshape(2, 64)

    assert BLOCK_BYTES["Q4_0"] == 18
    assert block_elements("Q4_0") == 32
    actual = decode_native_rows(rows, "Q4_0", logical_k=64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(EvaluationError, match="logical K mismatch"):
        decode_native_rows(rows, "Q4_0", logical_k=32)
    with pytest.raises(EvaluationError, match="complete UINT8 rows"):
        decode_native_rows(rows[:, :-1], "Q4_0")
