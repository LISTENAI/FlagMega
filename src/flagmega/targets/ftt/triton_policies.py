# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Graph admission policies backed by the selected implementation catalog."""

from dataclasses import dataclass

from flagmega.contracts.target import Target
from flagmega.passes.distributed.search.independent_task_domain import (
    lower_ordinary_decode,
    ordinary_decode_is_profitable,
    supports_ordinary_dense_decode,
)
from flagmega.passes.graph.moe.form_routed_bank_down import fuse_routed_bank_down
from flagmega.passes.graph.moe.form_routed_bank_gate_up import fuse_routed_bank_gate_up


@dataclass(frozen=True)
class FttExecutionDomainPolicy:
    target: Target

    def supports_ordinary_dense_decode(self, module):
        return supports_ordinary_dense_decode(module, self.target)

    def supports_ordinary_decode(self, module):
        return self.supports_ordinary_dense_decode(module) and ordinary_decode_is_profitable(module, self.target)

    def prepare_ordinary_decode_graph(self, module):
        return lower_ordinary_decode(module, admit=self.supports_ordinary_decode)


def fuse_routed_expert_banks(module, target):
    catalog = target.implementation_catalog()
    if catalog is None:
        return module

    def admit(impl, encoding, routes, width, rows, *, k_alignment):
        contract = impl.contract
        return (contract.get("architecture", target.codegen_architecture) == target.codegen_architecture
                and contract.get("weight_encoding") == encoding
                and contract.get("route_count", routes) == routes
                and width % contract.get("k_alignment", k_alignment) == 0
                and (contract.get("masked_rows") or rows % impl.parameters["tile_n"] == 0))

    backend = getattr(target, "codegen_backend", None) or "triton"
    coop = getattr(target, "codegen_architecture", None) == "gfx1151"
    gate_impls, down_impls = (
        [impl for impl in catalog.find(family) if impl.facts.get("required_codegen_backend", backend) == backend]
        for family in ("routed_bank_gate_up", "routed_bank_down")
    )
    if gate_impls:
        module = fuse_routed_bank_gate_up(module, admit=lambda encoding, routes, width, rows: any(
            rows % impl.contract.get("fusion_row_alignment", 1) == 0
            and admit(impl, encoding, routes, width, rows, k_alignment=1)
            for impl in gate_impls
        ), cooperative=coop)
    if down_impls:
        module = fuse_routed_bank_down(module, admit=lambda encoding, routes, width, rows: any(
            admit(impl, encoding, routes, width, rows, k_alignment=256) for impl in down_impls
        ), cooperative=coop)
    return module
