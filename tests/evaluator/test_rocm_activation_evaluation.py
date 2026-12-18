# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega.evaluator.math_ref.fp_emulation import activation as cuda_activation_math
from flagmega.ir.ops.math.silu import Silu
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.runtime.states.gdn import create_gdn_state
from flagmega.ir.ops.nn.recurrent.delta_rule_gates import DeltaRuleGates
from flagmega.ir.ops.nn.recurrent.gdn_convolution import gated_delta_net_convolution
from tests.ir.ops.primitive_helpers import evaluate


@pytest.fixture
def rocm_dispatch(monkeypatch):
    # Exercise ROCm's CUDA-compatible device flag with real CPU tensor arithmetic.
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))

    def reject_ptx(*args):
        pytest.fail("ROCm must not evaluate NVIDIA inline PTX")

    monkeypatch.setattr(cuda_activation_math, "accurate_silu", reject_ptx)
    monkeypatch.setattr(cuda_activation_math, "fast_silu", reject_ptx)
    monkeypatch.setattr(cuda_activation_math, "fast_sigmoid", reject_ptx)


@pytest.mark.usefixtures("rocm_dispatch")
def test_accurate_silu_uses_torch_on_rocm():
    value = torch.tensor([-2.0, 0.0, 2.0])
    actual = evaluate(Silu, (value, ), math_mode="accurate")
    torch.testing.assert_close(actual, torch.nn.functional.silu(value), rtol=0, atol=0)


@pytest.mark.usefixtures("rocm_dispatch")
def test_delta_rule_sigmoid_uses_torch_on_rocm():
    b = torch.tensor([[-2.0, 0.0, 2.0]])
    bias = torch.zeros(3)
    _, beta = evaluate(DeltaRuleGates, (b, b, bias, bias))
    torch.testing.assert_close(beta, b.sigmoid(), rtol=0, atol=0)


@pytest.mark.usefixtures("rocm_dispatch")
def test_gdn_convolution_silu_uses_torch_on_rocm():
    config = GatedDeltaNetStateConfig(1, 2, 4, 8, 8, 4, 32)
    qkv = torch.linspace(-2, 2, config.conv_dim, dtype=torch.bfloat16).unsqueeze(0)
    weight = torch.zeros((config.conv_dim, 4), dtype=qkv.dtype)
    weight[:, -1] = 1
    result, _ = gated_delta_net_convolution(qkv=qkv, state=create_gdn_state(config), conv_weight=weight,
                                           conv_kernel_size=4)
    expected = torch.nn.functional.silu(qkv.float()).to(qkv.dtype)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
