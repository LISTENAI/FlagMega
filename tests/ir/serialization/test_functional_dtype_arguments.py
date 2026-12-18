# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.ir.serde.python_ir import _python_value_expr


@pytest.mark.parametrize("dtype", [
    fm.vector_type("bfloat16", (2, 4)),
    fm.PointerType(fm.DType.FLOAT32),
    fm.MaskVectorType(fm.MaskVectorStyle.SLIM, 8, 4)
])
def test_python_call_dtype_values_use_executable_type_constructors(dtype):
    source = _python_value_expr(dtype, {})
    assert eval(source, {"fm": fm}) == dtype
    assert "fm." in source
