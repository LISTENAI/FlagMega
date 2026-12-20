# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA package profile for the shared call graph planner."""

from flagmega.targets.core.package import PACKAGE_PLAN_SCHEMA, plan_call_graph_package


def _package_profile(capability) -> str:
    # A capability may name its own package profile (e.g. RDNA, which has no SM
    # compute capability). Fall back to the NVIDIA "nvidia_sm<major><minor>"
    # form for capabilities that only expose a compute_capability.
    profile = getattr(capability, "package_profile", None)
    if profile is not None:
        return profile
    return "nvidia_sm" + "".join(str(value) for value in capability.compute_capability)


def sm90_codegen_package_plan(module, kernel_nodes, capability, options):
    return plan_call_graph_package(module, kernel_nodes, _package_profile(capability), capability)


__all__ = ["PACKAGE_PLAN_SCHEMA", "sm90_codegen_package_plan"]
