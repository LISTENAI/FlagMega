# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.targets import NvidiaSm90Target
from tests.compiler_host import compiler_for_target
from tests.codegen.triton.kernels.gdn_recurrent.helpers import execute_recurrent
from tests.codegen.triton.kernels.gdn_recurrent.recurrent_helpers import recurrent_case, recurrent_reference
from tests.devices import is_nvidia_sm90


@pytest.mark.parametrize("dimension,value_dimension,mesh,tile,policy", [
    (8, 6, (1, 2), 4, None),
    (12, 12, (2, 4), 4, None),
    (16, 16, (1, 1), 4, None),
    (128, 128, (2, 4), 32, None),
    (256, 128, (2, 4), 32, None),
    (512, 16, (2, 4), 4, None),
    (8, 8, (4, 4), 4, fm.SBP.split_contiguous((0, 1), granularity=4)),
    (8, 6, (1, 2), 4, fm.SBP.split_block_cyclic((0, 1), 4)),
])
@pytest.mark.gpu
def test_state_pipeline_matches_repeated_recurrence(tmp_path, dimension, value_dimension, mesh, tile, policy):
    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA required")
    key_tile = max(32, 1 << (dimension - 1).bit_length())
    identity = f"tir.gdn_recurrent.state_smem_pipeline_k{key_tile}_v{tile}"
    model = NvidiaSm90Target().triton_implementation_model
    assert model.implementation(identity) is not None
    candidate_model = replace(model, preferences={**model.preferences, "gdn_recurrent": (identity, )})
    compiler = compiler_for_target(NvidiaSm90Target(triton_implementation_model=candidate_model))
    config, attrs, types, values = recurrent_case(dimension=dimension, value_dimension=value_dimension,
                                                  qk_norm_mode="add", qk_norm_epsilon=1e-6, round_core=True)
    values["projection_input"][:, 0] = torch.tensor([1., -2., .5]).bfloat16()
    expected, expected_states = recurrent_reference(values, attrs)
    actual, states = execute_recurrent(tmp_path, torch, config, attrs, types, values, compiler=compiler,
                                       placement=fm.Placement(mesh, "yx", "bb"), split_policy=policy)
    source = (tmp_path / "artifact/generated_kernels.py").read_text()
    assert "gdn_recurrent/state_smem_pipeline" in source
    assert "_fm_state_slot" in source and "is_async=True" in source
    baseline_id = "tir.gdn_recurrent.persistent" + (f"_k{key_tile}" if key_tile > 128 else "")
    reference_impl = model.implementation(baseline_id)
    reference_impl = replace(reference_impl, parameters={**reference_impl.parameters, "tile_state": (key_tile, tile)})
    baseline_model = replace(model, implementations=tuple(reference_impl if impl.id == baseline_id else impl
                                                          for impl in model.implementations))
    baseline = compiler_for_target(NvidiaSm90Target(triton_implementation_model=baseline_model))
    gpu_expected, gpu_states = execute_recurrent(tmp_path / "consumer_reference", torch, config, attrs, types, values,
                                                 compiler=baseline, placement=fm.Placement(mesh, "yx",
                                                                                           "bb"), split_policy=policy)
    torch.testing.assert_close(actual, gpu_expected, rtol=0, atol=0)
    for actual_state, gpu_state in zip(states, gpu_states, strict=True):
        torch.testing.assert_close(actual_state, gpu_state, rtol=0, atol=0)
    # Independent FP32 reductions may straddle a BF16 rounding midpoint.
    # The transport itself is checked bit-for-bit against the same GPU math.
    torch.testing.assert_close(actual, expected, rtol=2**-7, atol=1e-6)
    for actual_state, expected_state in zip(states, expected_states, strict=True):
        torch.testing.assert_close(actual_state, expected_state, rtol=2e-5, atol=1e-7)
