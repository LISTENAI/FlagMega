# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys

import pytest

from flagmega.optimize.errors import StateError
from flagmega.runtime.profiling.graph_trace import normalize_trace


def test_runtime_normalization_leaves_optimize_unloaded():
    probe = subprocess.run(
        [sys.executable, "-c", """
import sys
from flagmega.runtime.profiling.graph_trace import GraphTraceError, normalize_trace
try:
    normalize_trace([])
except GraphTraceError as error:
    assert str(error) == "graph trace must be an object"
else:
    raise AssertionError("invalid trace was accepted")
assert "flagmega.optimize" not in sys.modules
"""],
        capture_output=True, text=True,
    )
    assert probe.returncode == 0, probe.stderr


def test_optimize_can_keep_its_error_type():
    with pytest.raises(StateError, match="graph trace must be an object"):
        normalize_trace([], error_cls=StateError)
