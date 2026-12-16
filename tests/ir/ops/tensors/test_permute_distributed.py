# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.errors import IRSchemaError
from flagmega.ir.ops.tensors.permute import Permute


@pytest.mark.parametrize("partial", [None, ir.SBP.partial((0,))])
def test_permute_distributed_axes(partial):
    broadcast = ir.SBP.broadcast()
    split = ir.SBP.split_contiguous((0,))
    policies = (broadcast, broadcast, broadcast) if partial else (split, broadcast, broadcast)
    placement = ir.Placement((2,), "x", "b")
    source_type = ir.DistributedType(ir.tensor_type("uint8", (16, 8, 4)), policies, placement, partial)
    value = ir.IRBuilder(dialect="distributed", stage="distributed").var("value", source_type)
    if partial:
        with pytest.raises(IRSchemaError, match="partial"):
            Permute.prepare((value,), {"axes": (1, 2, 0)})
    else:
        result = Permute.prepare((value,), {"axes": (1, 2, 0)})
        assert result.result_type == ir.DistributedType(
            ir.tensor_type("uint8", (8, 4, 16)), (broadcast, broadcast, split), placement,
        )
