# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Two ordinary launches for complete logits for up to six tokens."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DistributedType, DType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of

VARIANT = "sm120_two_pass"
IMPLEMENTATION = TritonImplementation(
    f"tir.greedy_sample.{VARIANT}", "greedy_sample", VARIANT,
    {"vocab_tile": 1024, "num_warps": 4}, contract={"tie_break": "lowest_index"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


def applicable(node, context):
    if not getattr(context.target, "ordinary_decode", False):
        return False
    logits = context.module.node_map[node.inputs[0]].type
    tensor = tensor_of(logits)
    batch = tensor.shape[0].fixed_value
    return (isinstance(logits, DistributedType) and all_broadcast(logits)
            and tensor.dtype == DType.FLOAT32 and batch is not None and 1 <= batch <= 6
            and tensor.shape[1].is_fixed)
