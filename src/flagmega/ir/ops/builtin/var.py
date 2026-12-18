# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""builtin.var definition and its local behaviors."""

from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import IRModule, Node
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    context_independent_verifier,
    op_definition,
    tensor_nbytes,
)


@op_definition("builtin.var", display_name="Var")
class Var(OpDefinition):
    name = attribute_parameter()

    @classmethod
    @context_independent_verifier
    def verify(cls, node: Node, module: IRModule) -> None:
        cls.verify_arity(node)
        if set(node.attrs) != {"name"} or not str(node.attrs["name"]):
            raise IRVerificationError("builtin.var requires one non-empty name attribute.", node_id=node.id)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        size = tensor_nbytes(node.type) if hasattr(node.type, "dtype") else None
        return OpCost(bytes_read=size, notes=("caller-input",))
