# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flagmega.abi.native.program_abi import ArgTag
from flagmega.errors import RuntimeContractError
from flagmega.runtime.programs import cpp_programs
from flagmega.runtime.programs.cpp_programs import CppProgramFrame


def _frame(roots):
    signature = [{"tag": ArgTag.POINTER, "min_nbytes": 16, "alignment": 4}, {"tag": ArgTag.I64}]
    manifest = {"entries": [{"signature": signature, "scratch_nbytes": 0}], "invocations": [
        {"entry_id": 0, "argument_bindings": [{"kind": "pointer", "source": 0, "dtype": "f32", "byte_offset": 4},
                                              {"kind": "argument", "source": 1}]}]}
    return CppProgramFrame(SimpleNamespace(manifest=manifest), roots, device=0)


def _payloads(frame):
    return [slot.payload for slot in frame.cells[0]]


def test_alternating_roots_are_bound_once_each(monkeypatch):
    calls = []
    bind = cpp_programs.bind_slots
    monkeypatch.setattr(cpp_programs, "bind_slots", lambda *args: (calls.append(1), bind(*args)))
    first, second = torch.zeros(8), torch.zeros(8)
    frame = _frame((first, 3))
    for root in (second, first, second, first):
        frame.bind((root, 3))
        assert _payloads(frame) == [root.data_ptr() + 4, 3]
        assert frame.roots[0] is root
    assert len(calls) == 2
    frame.bind((first, 4))
    assert _payloads(frame) == [first.data_ptr() + 4, 4] and len(calls) == 3


def test_a_shorter_root_at_the_same_address_is_checked_again():
    root = torch.zeros(8)
    frame = _frame((root, 3))
    with pytest.raises(RuntimeContractError, match="span"):
        frame.bind((root[:4], 3))
    assert _payloads(frame) == [root.data_ptr() + 4, 3]
