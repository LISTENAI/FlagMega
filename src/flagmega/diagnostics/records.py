# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured records from compiler passes."""

from dataclasses import dataclass

from flagmega.diagnostics.dump import FunctionDump


@dataclass(frozen=True)
class PassExecution:
    index: int
    name: str
    input_semantic_hash: str
    output_semantic_hash: str
    elapsed_ms: float
    before_dump: str | None
    after_dump: str | None
    before_functions: tuple[FunctionDump, ...] = ()
    after_functions: tuple[FunctionDump, ...] = ()

    def to_data(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "input_semantic_hash": self.input_semantic_hash,
            "output_semantic_hash": self.output_semantic_hash,
            "elapsed_ms": self.elapsed_ms,
            "before_dump": self.before_dump,
            "after_dump": self.after_dump,
            "before_functions": [item.to_data() for item in self.before_functions],
            "after_functions": [item.to_data() for item in self.after_functions],
        }
