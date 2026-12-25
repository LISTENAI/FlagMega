# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for generated Triton runtimes."""

from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime as _TritonCallGraphRuntime
from flagmega.runtime.backends.triton.runtime import _requires_grid_wide_sync as _requires_grid_wide_sync
from flagmega.runtime.backends.triton.runtime import _resource_contract as _resource_contract
from flagmega.runtime.backends.triton.runtime import (
    _target_shared_memory_capacity_bytes as _target_shared_memory_capacity_bytes,
)
from flagmega.runtime.backends.triton.runtime import _triton_readonly_device_pool as _triton_readonly_device_pool
from flagmega.runtime.backends.triton.runtime import create_triton_tir_runtime as _compat_create_triton_tir_runtime
from flagmega.runtime.core.prepared import PreparedKernel as PreparedKernel
from flagmega.runtime.core.prepared import ResourceContract as ResourceContract
from flagmega.runtime.core.prepared import prepare_jit_kernel as prepare_jit_kernel
from flagmega.runtime.entries.entry_adapters import GeneratedTirCompositeModelModule as GeneratedTirCompositeModelModule
from flagmega.runtime.entries.entry_adapters import GeneratedTirGatedDeltaNetModule as GeneratedTirGatedDeltaNetModule
from flagmega.runtime.entries.entry_adapters import (
    GeneratedTirPagedAttentionLayerModule as GeneratedTirPagedAttentionLayerModule,
)
from flagmega.runtime.entries.entry_adapters import (
    GeneratedTirPagedAttentionModelModule as GeneratedTirPagedAttentionModelModule,
)
from flagmega.runtime.entries.entry_adapters import (
    GeneratedTirPagedAttentionPrefillModule as GeneratedTirPagedAttentionPrefillModule,
)
from flagmega.runtime.entries.entry_adapters import GeneratedTirSingleTensorModule as GeneratedTirSingleTensorModule
from flagmega.runtime.entries.entry_adapters import _is_host_staged_decode_entry as _is_host_staged_decode_entry
from flagmega.runtime.entries.entry_adapters import entry_interface as entry_interface
from flagmega.runtime.entries.entry_adapters import tir_runtime_type as tir_runtime_type
from flagmega.runtime.entries.tensor_abi import _allocate_tensor as _allocate_tensor
from flagmega.runtime.entries.tensor_abi import _bind_ref_buffers as _bind_ref_buffers
from flagmega.runtime.entries.tensor_abi import _device_core_count as _device_core_count
from flagmega.runtime.entries.tensor_abi import _fixed_shape as _fixed_shape
from flagmega.runtime.entries.tensor_abi import _named_tensor_outputs as _named_tensor_outputs
from flagmega.runtime.entries.tensor_abi import _output_by_dtype as _output_by_dtype
from flagmega.runtime.entries.tensor_abi import _resolve_runtime_device as _resolve_runtime_device
from flagmega.runtime.entries.tensor_abi import _runtime_chip_index as _runtime_chip_index
from flagmega.runtime.entries.tensor_abi import _runtime_tensor_shape as _runtime_tensor_shape
from flagmega.runtime.entries.tensor_abi import _single_tensor_output as _single_tensor_output
from flagmega.runtime.entries.tensor_abi import _torch as _torch
from flagmega.runtime.entries.tensor_abi import _torch_dtype as _torch_dtype
from flagmega.runtime.entries.tensor_abi import _typed_byte_view as _typed_byte_view
from flagmega.runtime.entries.tensor_abi import _validate_artifact_device as _validate_artifact_device
from flagmega.runtime.entries.tensor_abi import _validate_ir_tensor as _validate_ir_tensor
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime as BaseCallGraphRuntime
from flagmega.runtime.programs.call_graph_runtime import _CapturedCallGraph as _CapturedCallGraph
from flagmega.runtime.programs.call_graph_runtime import _ExpertBankCapture as _ExpertBankCapture
from flagmega.runtime.states.composite import (
    CompositeModelState as CompositeModelState,
)
from flagmega.runtime.states.composite import (
    _dsa_state_config_from_entry as _dsa_state_config_from_entry,
)
from flagmega.runtime.states.composite import (
    _dsa_state_values as _dsa_state_values,
)
from flagmega.runtime.states.composite import (
    _materialized_state_type as _materialized_state_type,
)
from flagmega.runtime.states.composite import (
    _paged_state_values as _paged_state_values,
)
from flagmega.runtime.states.entry_configs import (
    _gdn_state_config_from_entry as _gdn_state_config_from_entry,
)
from flagmega.runtime.states.entry_configs import (
    _paged_state_config_from_entry as _paged_state_config_from_entry,
)
from flagmega.runtime.states.recurrent import (
    GatedDeltaNetState as GatedDeltaNetState,
)

GeneratedTirCallGraphModule = _TritonCallGraphRuntime
create_tir_runtime = _compat_create_triton_tir_runtime
from flagmega.ir import verify_buffer_plan as verify_buffer_plan
