# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verification of vectorized Q8_0 launch views and partition requests."""

from collections.abc import Mapping
from math import prod

from flagmega.errors import ArtifactError, CodegenError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.schemas.decode_geometry import is_exact_single_token


def q8_k256_tile(n, k):
    """Resolve the output tile for an admitted native Q8_0 shape."""
    if k is None or k <= 0 or k % 256:
        return None
    if (n, k) == (512, 2048):
        return 8
    if (n, k) in {(2048, 512), (2048, 4096), (4096, 2048), (8192, 2048)}:
        return 16
    return None


def verify_vectorized_q8_views(call, binding, plan, architecture):
    """Check the typed named views before the emitter asserts load alignment."""
    value, = next(group["buffers"] for group in call["inputs"] if group["formal"] == "value")
    weight, = next(group["buffers"] for group in call["inputs"] if group["formal"] == "weight")
    rows, k = value["abi"]["local_capacity_shape"]
    n, _ = weight["abi"]["local_capacity_shape"]
    row_bytes = 34 * (k // 32)
    pools = {pool["name"]: pool["nbytes"] for pool in binding["pools"]}

    def view(side, formal, shape, strides, dtypes):
        binding, = next(group["buffers"] for group in call[side] if group["formal"] == formal)
        abi = binding["abi"]
        buffer = plan.buffer_map[abi["buffer"]]
        allocation = plan.physical_buffer_map[abi["physical_buffer"]]
        offset = abi["pool_byte_offset"]
        nbytes = prod(shape) * abi["scalar_itemsize"] * abi["scalar_lane_count"]
        if (abi["scalar_dtype"] not in dtypes or tuple(abi["logical_shape"]) != shape
                or tuple(abi["local_capacity_shape"]) != shape
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["active_shape_expressions"]) != tuple(map(str, shape))
                or abi.get("owner_count") != 1 or abi.get("placement_owner_count") != 1
                or abi.get("component_stride_scalar_elements") or abi.get("pool_scope_stride_bytes")
                or abi.get("coordinate_space") not in ("local", "canonical_global")
                or ("view_byte_offset" in abi)
                or (abi["coordinate_space"] == "canonical_global"
                    and tuple(abi["logical_coordinate_expressions"]) != ("local_coord_0", "local_coord_1"))
                or not abi.get("pooled") or abi["alignment_bytes"] < 16 or offset % 16
                or buffer.offset != offset or buffer.mem_span.nbytes < nbytes
                or not allocation.offset <= offset <= allocation.offset + allocation.nbytes - nbytes
                or offset + nbytes > pools.get(binding["runtime_argument"], 0)):
            raise CodegenError(f"Vectorized Q8_0 cannot prove the named {formal} view for {call['call']}.")
        return abi

    if (architecture != "sm120" or call["variant"] != "simt"
            or call["semantic_attrs"].get("weight_encoding") != "Q8_0" or rows != 1
            or q8_k256_tile(n, k) is None or row_bytes % 16):
        raise CodegenError(f"Invalid vectorized Q8_0 dispatch for {call['call']}.")
    weight = view("inputs", "weight", (n, row_bytes), (row_bytes, 1), ("uint8",))
    if weight["storage"] != "rdata" or weight["scalar_lane_count"] != 1:
        raise CodegenError(f"Vectorized Q8_0 requires a readonly packed byte view for {call['call']}.")
    floats = ("bfloat16", "float32")
    value = view("inputs", "value", (1, k), (k, 1), floats)
    if value["scalar_lane_count"] != 1:
        raise CodegenError(f"Vectorized Q8_0 requires scalar activations for {call['call']}.")
    result, = next(group["buffers"] for group in call["outputs"] if group["formal"] == "result")
    lanes = result["abi"]["scalar_lane_count"]
    view("outputs", "result", (1, n // lanes), (n, lanes), floats)


def verify_q8_schedule(module, abi, codegen):
    schedule = module.metadata.get("q8_schedule")
    if schedule is None:
        return
    if not isinstance(schedule, Mapping) or set(schedule) != {"requested", "resolved", "vectorized_calls"}:
        raise ArtifactError("Invalid typed Q8_0 schedule.")
    calls = schedule["vectorized_calls"]
    resolved = "vectorized" if calls else "legacy"
    if (not isinstance(calls, (tuple, list)) or any(not isinstance(call, str) for call in calls)
            or len(set(calls)) != len(calls) or schedule["requested"] not in {"legacy", "vectorized"}
            or schedule["resolved"] != resolved or (calls and schedule["requested"] != resolved)):
        raise ArtifactError("The requested and resolved Q8_0 schedules disagree.")
    if not calls:
        return
    if not is_exact_single_token(module):
        raise ArtifactError("Vectorized Q8_0 requires batch-one decode.")
    partition = {tuple(request["calls"]): request for request in module.metadata["kernel_program_partition"]}
    typed = {call["call"]: (call, binding) for binding in abi.runtime_bindings.values()
             for call in binding["call_abi"]["kernel_calls"]}
    launches = {tuple(launch["calls"]) for launch in codegen["kernels"]}
    plan = verify_buffer_plan(module)
    for identity in calls:
        request = partition.get((identity,))
        if (request is None or request.get("tasks_per_owner", 1) <= 1 or "grid" not in request
                or "launch_recipe" in request or (identity,) not in launches or identity not in typed):
            raise ArtifactError("Vectorized Q8_0 requires one explicit task-owner launch per selected call.")
        call, binding = typed[identity]
        verify_vectorized_q8_views(call, binding, plan, abi.target_architecture)
