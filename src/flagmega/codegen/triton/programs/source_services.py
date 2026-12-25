# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register legacy source encoders shared by executable package renderers."""

from functools import cache

from flagmega.codegen.source_package import SourcePackageServices
from flagmega.codegen.triton.kernel_call_renderers import prepare_kernel_calls
from flagmega.codegen.triton.layout.platforms.amd.prefetch import (
    add_next_invocation_qkv_prefetch,
    add_split_k_weight_tile_prefetch,
)
from flagmega.codegen.triton.layout.platforms.amd.uniform_parameters import amd_uniform_parameters
from flagmega.codegen.triton.layout.platforms.iluvatar.readonly_layout import select_readonly_layouts
from flagmega.codegen.triton.layout.platforms.iluvatar.sme_abi import attach_flat_sme_calls
from flagmega.codegen.triton.layout.platforms.nvidia.readonly_layout import finish_layout_data, plan_readonly_layout
from flagmega.codegen.triton.programs.function_call import emit_function_call_arguments
from flagmega.codegen.triton.programs.kernel_programs import describe_kernel_programs
from flagmega.codegen.triton.programs.pipeline_source import (
    build_pipeline_source_schedule,
    function_call_storage_roots,
)
from flagmega.codegen.triton.programs.trace_config import TracePlan
from flagmega.codegen.triton.templates import TritonTemplateRegistry


def _counter_contract(platform, architecture):
    registry = TritonTemplateRegistry()
    count = int(registry.counter_slots(platform, architecture))
    return count, frozenset(registry.counter_families(platform, architecture)) if count else frozenset()


def _collect_source_roots(platform, bindings):
    """Collect derived source roots for platforms that expose typed pool aliases."""
    if platform != "listenai":
        return ()
    from flagmega.abi.platforms.listenai.source_roots import collect_source_roots

    return collect_source_roots(bindings)


@cache
def builtin_source_services():
    return SourcePackageServices(
        prepare_kernel_calls=prepare_kernel_calls,
        build_pipeline_source_schedule=build_pipeline_source_schedule,
        describe_kernel_programs=describe_kernel_programs,
        function_call_storage_roots=function_call_storage_roots,
        emit_function_call_arguments=emit_function_call_arguments,
        counter_contract=_counter_contract,
        attach_flat_sme_calls=attach_flat_sme_calls,
        add_next_invocation_qkv_prefetch=add_next_invocation_qkv_prefetch,
        add_split_k_weight_tile_prefetch=add_split_k_weight_tile_prefetch,
        amd_uniform_parameters=amd_uniform_parameters,
        trace_plan=TracePlan,
        plan_readonly_layout=plan_readonly_layout,
        finish_layout_data=finish_layout_data,
        select_iluvatar_readonly_layouts=select_readonly_layouts,
        collect_source_roots=_collect_source_roots,
    )
