# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry points for the grouped dataflow fusion rules."""

from dataclasses import dataclass

from flagmega.contracts.ftt_rules import builtin_ftt_rules
from flagmega.ir import IRModule
from flagmega.passes.core.rewriter import DataflowPass


def fuse_gather_reduce_add_norm_apply(module: IRModule) -> IRModule:
    return DataflowPass(
        "fuse_gather_reduce_add_norm_apply",
        (builtin_ftt_rules().fuse_gather_reduce_add_norm_apply_rule(),),
        rewrite_constants=False,
        remove_unused=False,
    ).run(module)


@dataclass(frozen=True)
class FuseGatherReduceAddNormApplyPass:
    name: str = "FuseGatherReduceAddNormApply"
    preserves: frozenset[str] = frozenset()

    def run(self, module: IRModule) -> IRModule:
        return fuse_gather_reduce_add_norm_apply(module)


__all__ = [
    "FuseGatherReduceAddNormApplyPass",
    "fuse_gather_reduce_add_norm_apply",
]
