# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Semantic versions for the evaluator and readonly writer used by reuse proofs."""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

MATERIALIZATION_CONTRACT_SCHEMA: Final[str] = "flagmega.materialization-contract/v2"
MATERIALIZATION_WRITER_VERSION: Final[str] = "rdata.writer/v2-uint8"

# Bump these versions when the mathematical or byte encoding behavior changes.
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


@dataclass(frozen=True)
class MaterializationContract:
    schema: str
    byteorder: str
    writer_version: str
    op_versions: Mapping[str, str]
    supported_scalar_dtypes: tuple[str, ...]

    def to_data(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "byteorder": self.byteorder,
            "writer_version": self.writer_version,
            "op_versions": dict(sorted(self.op_versions.items())),
            "supported_scalar_dtypes": list(self.supported_scalar_dtypes),
        }

    def digest(self) -> str:
        return _digest(self.to_data())


def _digest(data: Mapping[str, object]) -> str:
    payload = json.dumps(dict(data), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def current_materialization_contract() -> MaterializationContract:
    return MaterializationContract(
        schema=MATERIALIZATION_CONTRACT_SCHEMA,
        byteorder=sys.byteorder,
        writer_version=MATERIALIZATION_WRITER_VERSION,
        op_versions=dict(MATERIALIZATION_OP_VERSIONS),
        supported_scalar_dtypes=MATERIALIZATION_SCALAR_DTYPES,
    )
