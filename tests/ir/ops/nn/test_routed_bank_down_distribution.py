# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.errors import IRSchemaError
from flagmega.ir.ops.nn.moe.routed_bank_down import RoutedBankDown


@pytest.mark.parametrize("layout", ("broadcast", "feature", "route", "reduction"))
def test_routed_bank_down_preserves_ordered_fp32_weighted_reduction(layout):
    mesh = ir.Placement((2,), "c", "c")
    broad = ir.SBP.broadcast()
    feature = ir.SBP.split_contiguous((0,), 32) if layout == "feature" else broad
    route = ir.SBP.split_contiguous((0,), 2) if layout == "route" else broad
    k = ir.SBP.split_contiguous((0,), 256) if layout == "reduction" else broad
    packed_k = ir.SBP.split_contiguous((0,), 136) if layout == "reduction" else broad

    def operand(name, dtype, shape, policies):
        return ir.Node(name, "builtin.var", (), ir.DistributedType(ir.tensor_type(dtype, shape), policies, mesh))

    operands = (
        operand("value", "float32", (4, 512), (route, k)),
        operand("ids", "int32", (1, 4), (broad, route)),
        operand("bank", "uint8", (8, 64, 272), (broad, feature, packed_k)),
        operand("scores", "float32", (1, 4), (broad, route)),
    )
    attrs = RoutedBankDown.normalize_attrs({})
    if layout in {"route", "reduction"}:
        with pytest.raises(IRSchemaError):
            RoutedBankDown.infer_type(operands, attrs)
    else:
        out = RoutedBankDown.infer_type(operands, attrs)
        assert out == ir.DistributedType(ir.tensor_type("float32", (1, 64)), (broad, feature), mesh)
        factors = RoutedBankDown.cost_factors(operands, attrs, out)
        assert factors.dp4a_mac_operations == 4 * 512 * (32 if layout == "feature" else 64)
