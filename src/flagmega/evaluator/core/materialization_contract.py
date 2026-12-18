# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Public evaluator declarations for the numerical materialization contract."""

from collections.abc import Mapping
from typing import Final

from flagmega.abi.package.materialization_contract import MaterializationContract as MaterializationContract
from flagmega.abi.package.materialization_contract import (
    current_materialization_contract as current_materialization_contract,
)

MATERIALIZATION_CONTRACT_SCHEMA: Final[str] = "flagmega.materialization-contract/v2"

MATERIALIZATION_WRITER_VERSION: Final[str] = "rdata.writer/v2-uint8"

MATERIALIZATION_OP_VERSIONS: Final[Mapping[str, str]] = {
    "builtin.weight": "builtin.weight/v1",
    "builtin.splat_const": "builtin.splat_const/v1",
    "distributed.sharded_view": "distributed.sharded_view/v1",
    "distributed.boxing": "distributed.boxing/v1",
    "math.vectorized_binary": "math.vectorized_binary/v1",
    "tensors.bitcast": "tensors.bitcast/v1",
    "tensors.pack": "tensors.pack/v1",
}

MATERIALIZATION_SCALAR_DTYPES: Final[tuple[str, ...]] = (
    "bool", "uint8", "int32", "int64", "float16", "bfloat16", "float32", "float64",
)
