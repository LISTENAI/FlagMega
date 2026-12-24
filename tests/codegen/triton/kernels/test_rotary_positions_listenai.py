# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ListenAI rotary position lowering keeps logarithms out of the device AST."""

import math

from flagmega.codegen.triton.templates import TritonTemplateRegistry


def test_rotary_positions_uses_host_constant_for_log_theta():
    call = {
        "family": "rotary_positions", "symbol": "rotary_positions_test",
        "signature": "positions, cos, sin", "positions": "positions", "cos": "cos", "sin": "sin",
        "width": 32, "tile": 32, "theta": "10000.0", "log_theta": repr(math.log(10000.0)),
        "scale": "1.0", "accurate": True, "frequencies": (),
        "log2_theta": repr(math.log2(10000.0)), "table": None,
        "positions_in_table": None,
    }
    registry = TritonTemplateRegistry()
    source = registry.render(
        "kernels/attention/rotary_positions/platforms/listenai/nebula/local.py.jinja",
        {"render_calls": ({"family": "rotary_positions", **call},)},
    )

    assert "tl.log(" not in source
    assert "tl.exp(" not in source
    assert "tl.exp2(" in source
