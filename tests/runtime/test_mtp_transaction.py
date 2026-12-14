# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("count", [1, 2, 6])
def test_kv_only_commit_skips_the_first_draft_slot(monkeypatch, count):
    from types import SimpleNamespace

    import torch

    example = (Path(__file__).resolve().parents[2]
               / "examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/mtp")
    monkeypatch.syspath_prepend(str(example))
    from numerics_mtp import LENGTH, SLOT, Transaction

    launches = []
    length, slot = torch.tensor([19]), torch.tensor([18])
    kv = SimpleNamespace(values={LENGTH: length}, inputs=torch.empty(count - 1, dtype=torch.int64),
                         hidden_input=torch.empty(count - 1, 2, 2), launch=lambda: launches.append(length.item()))
    transaction = Transaction.__new__(Transaction)
    transaction.kv_only = True
    transaction.session = SimpleNamespace(draft=SimpleNamespace(values={LENGTH: length, SLOT: slot}),
                                          draft_length_backup=torch.tensor([12]), draft_kv={count - 1: kv})
    transaction.verify = SimpleNamespace(inputs=torch.arange(30, 36), hidden=torch.arange(24).reshape(6, 4))

    transaction.commit_draft(count)
    assert length.item() == 13
    if count == 1:
        assert not launches
        assert slot.item() == 12
    else:
        assert launches == [13]
        assert torch.equal(kv.inputs, transaction.verify.inputs[1:count])
        assert torch.equal(kv.hidden_input.reshape(count - 1, 4), transaction.verify.hidden[:count - 1].float())


@pytest.mark.gpu
def test_g001_transaction_matches_full_replay(monkeypatch):
    suite = os.environ.get("FLAGMEGA_TEST_MTP_SUITE")
    if suite is None:
        pytest.skip("Set FLAGMEGA_TEST_MTP_SUITE to the compiled g001 suite.")

    import torch

    example = (Path(__file__).resolve().parents[2]
               / "examples/03-qwen3.8-27b-iq4/nvidia-rtx5060ti/mtp")
    monkeypatch.syspath_prepend(str(example))
    from numerics_mtp import numerical_gate, open_session, seed_triton_cache, verify_suite

    suite = Path(suite)
    config = verify_suite(suite)
    assert config["transactional_commit"]
    seed_triton_cache()
    with torch.cuda.device("cuda:0"), open_session(suite, config, "cuda:0") as (session, shared):
        result = numerical_gate(suite, session, shared, max_steps=8)
    assert result["numerics"] == "pass"
