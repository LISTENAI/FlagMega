# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest


def test_draft_policy_uses_prefix_probability_and_remaining_budget():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    assert policy.choose([0.01, *([0.999] * 6)], 8) == 1
    assert policy.choose([0.999] * 7, 8) == 8
    assert policy.choose([0.999] * 7, 3) == 3
    assert policy.choose([0.999] * 7, 1) == 1


def test_draft_policy_updates_only_observed_prefix_and_measured_width():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    for _ in range(30):
        policy.observe([0.6, 0.9, 0.99], accepted=1, elapsed_ms=2.0)
    assert policy.probability(0.6) > 0.6
    assert policy.probability(0.9) < 0.9
    assert policy.probability(0.99) == 0.99
    assert abs(policy.cost_ms[3] - 2.0) < 1e-9
    assert policy.cost_ms[0] < policy.cost_ms[3] < policy.cost_ms[-1]


def test_selector_emits_confidence_for_the_selected_token():
    subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def _check_selector():
    import torch
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.dflash2.selector import candidate_selector_walk

    anchor = torch.tensor([0], dtype=torch.int32)
    ids = torch.arange(16, dtype=torch.int32).repeat(7, 1)
    ids[:, -1] = -1
    logits = torch.linspace(6, -6, 16).repeat(7, 1)
    logits[:, -1] = -torch.inf
    col_of = torch.arange(16, dtype=torch.int32)
    pred = torch.ones(16, 4)
    succ = torch.zeros(16, 4)
    succ[1] = 1
    hidden = torch.ones(7, 4)
    out = torch.empty(7, dtype=torch.int32)
    conf = torch.empty(7, dtype=torch.float32)
    candidate_selector_walk[(1,)](anchor, ids, logits, hidden, col_of, pred, succ, pred, succ, out, conf, RANK=4)
    score = logits.clone()
    score[:, 1] += 4
    assert out.tolist() == [1] * 7
    torch.testing.assert_close(conf, score.softmax(dim=1)[:, 1])


if __name__ == "__main__":
    _check_selector()


def test_draft_policy_reanchors_cost_and_retains_calibration():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=5)
    policy.on_context_change(32, 0)
    for _ in range(12):
        policy.observe([0.9], accepted=1, elapsed_ms=2.0)
    probability = policy.probability(0.9)
    prior = policy.base.copy()
    policy.seed_cost(4, 2.4)
    assert policy.base != prior
    policy.on_context_change(64, 0)
    assert policy.scale is not None
    policy.on_context_change(65536, 0)
    assert policy.scale is None
    assert policy.base == pytest.approx(prior)
    assert policy._samples == [0] * 5
    assert all(not policy._fresh(index) for index in range(5))
    assert policy.probability(0.9) == probability
    policy.observe([0.9], accepted=1, elapsed_ms=12.0)
    assert policy.cost_ms[1] == 12.0

@pytest.mark.parametrize(("fraction", "slope"), [(0.0, 0.05), (0.288, 0.0896), (0.5, 0.105)])
def test_off_card_prior_matches_clock_calibration(fraction, slope):
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    policy.on_context_change(4096, fraction)
    assert policy.base == pytest.approx([1 + slope * index for index in range(8)])


def test_warmup_cost_is_one_observation_and_expires_without_changing_acceptance():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    costs = [11, 11.3, 11.5, 11.7, 15, 15.2, 15.4, 15.8]
    for width, cost in enumerate(costs, 1):
        policy.seed_cost(width, cost)
    assert policy._samples == [1] * 8
    assert policy.probability(0.9) == 0.9
    prior = [costs[0] * policy._shape(index) for index in range(8)]
    assert policy.cost_ms == pytest.approx(
        [base + (sample - base) / (1 + policy._PRIOR_WEIGHT) for base, sample in zip(prior, costs, strict=True)],
    )
    policy.on_new_request()
    for _ in range(policy._STALE_ROUNDS):
        policy.observe([], accepted=0, elapsed_ms=costs[0])
    assert policy.cost_ms == pytest.approx(prior)
    assert policy.choose([0.99] * 7, 8) == 8


def test_probe_checks_joint_probability_and_staleness(monkeypatch):
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    # Width four has higher marginal cost despite the high-confidence prefix.
    monkeypatch.setattr(DraftPolicy, "base", property(lambda self: [1.0, 1.1, 1.2, 1.8]))
    policy = DraftPolicy(max_width=4)
    assert policy.choose([0.99, 0.99, 0.49], 4) == 3
    assert policy.choose([0.99, 0.99, 0.65], 4) == 4
    assert policy.choose([0.99, 0.99, 0.95], 4) == 4
    policy.observe([0.99, 0.99, 0.95], accepted=3, elapsed_ms=1.8)
    assert policy.choose([0.99, 0.99, 0.95], 4) == 3
    for _ in range(64):
        policy.observe([], accepted=0, elapsed_ms=1.0)
    assert policy.choose([0.99, 0.99, 0.95], 4) == 4


def test_cold_spike_updates_scale_without_learning_a_width_cost():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=6)
    policy.observe([], accepted=0, elapsed_ms=1.0)
    before = policy.base
    policy.observe([0.99] * 3, accepted=3, elapsed_ms=100.0)
    assert abs(policy.scale - 1.2) < 1e-9
    assert policy.base == before
    assert not policy._fresh(3)
    assert policy.probability(0.99) > 0.99
    for _ in range(5):
        policy.observe([], accepted=0, elapsed_ms=1.0)
    assert policy.scale < 1.1


def test_draft_policy_extrapolates_unobserved_widths_with_the_calibrated_prior():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    policy.seed_cost(1, 10.0)
    policy.seed_cost(4, 12.0)
    policy.seed_cost(8, 18.0)
    for _ in range(policy._STALE_ROUNDS):
        policy.observe([], accepted=0, elapsed_ms=float("nan"))
    policy.seed_cost(1, 10.0)
    policy.seed_cost(4, 12.0)
    costs = policy.cost_ms
    slope = policy.scale * (policy._shape(1) - policy._shape(0))
    assert costs[7] == pytest.approx(costs[3] + 4 * slope)


def test_draft_policy_interpolates_noisy_widths_monotonically_across_quads():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    policy.on_context_change(128, 0.288)
    policy.seed_cost(1, 10)
    policy.seed_cost(4, 18)
    policy.seed_cost(8, 11)
    costs = policy.base
    assert all(left < right for left, right in zip(costs, costs[1:]))
    assert costs[4:7] == pytest.approx([costs[3] + (costs[7] - costs[3]) * i / 4 for i in range(1, 4)])


def test_cpu_cold_prior_matches_zero_miss_cost():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    policy.on_context_change(16384, 0.288, cpu_cold_enabled=True)
    assert policy.base == pytest.approx([1 + 0.05 * index for index in range(8)])


def test_warmup_spike_does_not_seed_width_cost():
    from flagmega.runtime.programs.draft_policy import DraftPolicy

    policy = DraftPolicy(max_width=8)
    policy.seed_cost(1, 10.0)
    before = policy.base
    policy.seed_cost(4, 100.0)
    assert policy.scale == 10.0
    assert policy.base == before
