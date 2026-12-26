# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared writer and reader checks for the multi-bucket executable ABI."""

from pathlib import PurePosixPath

from flagmega.abi.package.launch_attestation import DIGEST_FIELD
from flagmega.errors import ArtifactError
from flagmega.ir import DimConst, Dimension, DimVar, logical_type, verify_buffer_plan
from flagmega.ir.bufferization.leaves import buffer_leaves
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, MAX_CUDA_GRAPH_TOKENS, REFINEMENT_SCHEMA
from flagmega.ir.schemas.states.speculative_verify import verify_uses_external_head
from flagmega.ir.tir import WorkspaceLifetime
from flagmega.ir.types import data_type_to_data
from flagmega.ir.types.dim_expr import dim_min, dim_variable_bounds, iter_dim_vars

MULTI_BUCKET_ABI_SECTION = "abi.multi_bucket"
MULTI_BUCKET_ABI_SCHEMA = "abi.multi-bucket-package/v1"


def bucket_path(bucket_id):
    if (not isinstance(bucket_id, str) or not bucket_id or bucket_id in {".", ".."}
            or "\\" in bucket_id or PurePosixPath(bucket_id).name != bucket_id):
        raise ArtifactError(f"Invalid artifact bucket id {bucket_id!r}.")
    return f"buckets/{bucket_id}"


def bucket_abi_facts(spec, module, codegen):
    binding = codegen["runtime_binding"]
    bounds = {name: list(bounds) for name, bounds in binding.get("dim_bounds", {}).items()}
    symbols = list(binding.get("runtime_dim_symbols", ()))
    expected_bounds = {name: [low, high] for name, (low, high) in spec.ranges.items()
                       if low != high and name not in spec.fix_var_map}
    if symbols != sorted(expected_bounds) or bounds != expected_bounds:
        raise ArtifactError(f"Bucket {spec.id!r} runtime dimension bounds disagree with its ranges.")
    if any(name in spec.fix_var_map and (low, high) != (spec.fix_var_map[name],) * 2
           for name, (low, high) in spec.ranges.items()):
        raise ArtifactError(f"Bucket {spec.id!r} fixed dimension conflicts with its interval.")
    refinement = module.metadata.get(BINDING_KEY, {})
    if refinement.get("schema") == REFINEMENT_SCHEMA and (
        refinement.get("bucket_id") != spec.id or refinement.get("segment") != spec.index
        or refinement.get("ranges") != dict(spec.ranges)
        or refinement.get("fix_var_map") != dict(spec.fix_var_map)
        or refinement.get("role") != spec.role
    ):
        raise ArtifactError(f"Bucket {spec.id!r} ranges or selected id do not match the final IR.")
    mode = spec.execution_mode or ("cuda_graph" if not symbols else "eager_dynamic")
    if symbols and mode == "cuda_graph" and (
            symbols != ["tokens"] or bounds["tokens"][1] > MAX_CUDA_GRAPH_TOKENS):
        raise ArtifactError(f"Dynamic bucket {spec.id!r} exceeds the CUDA Graph token bounds.")
    pools, workspace_bytes = workspace_layout(module, codegen)
    return {
        "id": spec.id,
        "index": spec.index,
        "ranges": {name: list(bounds) for name, bounds in spec.ranges.items()},
        "fix_var_map": dict(spec.fix_var_map),
        "is_static_point": not symbols,
        "execution_mode": mode,
        **({"role": spec.role} if spec.role is not None else {}),
        "runtime_dim_symbols": symbols,
        "dim_bounds": bounds,
        "workspace_nbytes": workspace_bytes,
        "workspace_pools": pools,
        DIGEST_FIELD: codegen[DIGEST_FIELD],
    }


def workspace_layout(module, codegen):
    plan = verify_buffer_plan(module)
    if any(codegen.get(key) for key in (
                "distributed_device_dptr", "device_window_storage", "persistent_window_resources",
                "continuous_stream_contract", "triton_readonly_layout", "triton_readonly_device_layout",
                "readonly_device_layout",
            )):
        raise ArtifactError("Multi-bucket executable requires a canonical readonly image and ordinary device pools.")
    binding = codegen["runtime_binding"]
    if any(call.get("parameters", {}).get("packet_mode") == "global_lut"
           for call in binding["call_abi"]["kernel_calls"]):
        raise ArtifactError("Multi-bucket workspace cannot contain a packet lookup table.")
    sizes = {}
    cursor = 0
    scratch_pools = []
    for pool in binding["pools"]:
        storage, name = pool["storage"], pool["name"]
        if storage == "rdata":
            if pool["nbytes"] != plan.rdata_bytes:
                raise ArtifactError("Bucket readonly binding does not span the shared image segment.")
            continue
        if pool.get("expert_bank") is not None:
            root = None if plan.expert_bank is None else plan.expert_bank.roots.get(storage)
            if root is None or pool["expert_bank"] != root.to_data() or pool["nbytes"] != root.nbytes:
                raise ArtifactError(f"Bucket expert bank pool {name!r} differs from its shared root.")
            continue
        scratch_pools.append(pool)
    # Place fixed-size pools before symbolic affine pools so dynamic runtime
    # borrowing can truncate the slab after the active affine prefix while
    # keeping every pool's base device pointer invariant across token counts.
    scratch_pools.sort(key=lambda pool: pool.get("affine") is not None)
    for pool in scratch_pools:
        storage, name = pool["storage"], pool["name"]
        space = plan.memory_space_map[storage]
        buffers = [buffer for buffer in plan.buffers if buffer.storage == storage]
        if any(buffer.role == WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role for buffer in buffers):
            raise ArtifactError(f"Bucket pool {storage!r} requires persistent zeroed workspace.")
        alignment = max((space.granularity, *(buffer.alignment for buffer in buffers)))
        cursor = (cursor + alignment - 1) // alignment * alignment
        entry = {"offset": cursor, "nbytes": pool["nbytes"], "alignment": alignment}
        if pool.get("affine") is not None:
            entry["affine"] = pool["affine"]
        sizes[name] = entry
        cursor += pool["nbytes"]
    return sizes, cursor


def verify_shared_staging_requests(anchor, module):
    keys = (
        "expert_bank", "host_staging_tables", "host_token_embedding", "host_table_storage",
        "ple_layer_ids", "model_prefix", "nvfp4_extra_resident_experts", "nvfp4_dynamic_slots",
        "nvfp4_cache_victims", "dflash_tap_layers", "dflash_head_key", "speculative_state_abi",
    )
    for key in keys:
        if anchor.metadata.get(key) != module.metadata.get(key):
            raise ArtifactError(f"Bucket {key} differs from the shared asset contract.")


def external_shape_contract(source, module, codegen):
    """Bind source-level symbols to the actual positional entry tensor ABI."""
    shapes = {}
    binding = codegen["runtime_binding"]
    entry = source.function_map[source.entry]
    for role, values in (("parameter", entry.parameters), ("result", entry.outputs)):
        leaves = [logical_type(value_type) for value in values
                  for _, value_type, _ in buffer_leaves(value, source.node_map[value].type)]
        physical = [edge for edge in binding["values"] if edge["role"] == role]
        if len(leaves) != len(physical):
            raise ArtifactError(f"Bucket entry {role} leaves differ from the source contract.")
        for leaf, edge in zip(leaves, physical, strict=True):
            if edge.get("runtime_argument") is not None and not edge.get("alias"):
                shapes[edge["runtime_argument"]] = [axis.to_data() for axis in leaf.shape]
    arguments = bucket_external_arguments(module, codegen)
    return [{**arg, "shape": shapes[binding["arguments"][index]["name"]]}
            for index, arg in enumerate(arguments)]


def bucket_external_arguments(module, codegen):
    buffers = verify_buffer_plan(module).buffer_map
    arguments = []
    for edge in codegen["runtime_binding"]["arguments"]:
        buffer = buffers[edge["buffer"]]
        shape = buffer.logical_shape
        if shape is None:
            shape = (buffer.distributed_type.tensor.shape if buffer.distributed_type is not None
                     else tuple(DimConst(size) for size in buffer.shape))
        arguments.append({
            "role": edge["role"],
            "dtype": data_type_to_data(buffer.dtype),
            "shape": [axis.to_data() for axis in shape],
            "strides": list(buffer.strides),
            "scalar": edge.get("runtime_value_kind") == "scalar",
        })
    return arguments


def external_dim_bounds(arguments):
    bounds = dim_variable_bounds(
        var for argument in arguments for axis in argument["shape"]
        for var in iter_dim_vars(Dimension.from_data(axis))
    )
    return {name: list(bounds[name]) for name in sorted(bounds)}


def verify_external_shape_contract(arguments, spec, module, codegen):
    substitutions = {name: DimConst(low) if low == high else DimVar(name, low, high)
                     for name, (low, high) in spec.ranges.items()}
    substitutions.update({name: DimConst(value) for name, value in spec.fix_var_map.items()})
    global_bounds = external_dim_bounds(arguments)
    for name, (low, high) in spec.ranges.items():
        minimum, maximum = global_bounds.get(name, (None, None))
        if (minimum is not None and low < minimum) or (maximum is not None and high > maximum):
            raise ArtifactError(f"Bucket {spec.id!r} range for {name!r} exceeds the external dimension bounds.")
    input_symbols = {
        expr.symbol for arg in arguments if arg["role"] == "parameter" and not arg["scalar"]
        for axis in arg["shape"] if isinstance(expr := Dimension.from_data(axis), DimVar)
    }
    if set(substitutions) - input_symbols:
        raise ArtifactError(f"Bucket {spec.id!r} has dispatch dimensions without a direct input axis.")
    if verify_uses_external_head(module.metadata):
        head_args = [index for index, arg in enumerate(arguments) if arg["role"] == "result"][:2]
        if len(head_args) != 2:
            raise ArtifactError("External verification head requires two ordinary head results.")
        arguments = [arg for index, arg in enumerate(arguments) if index not in head_args]
    if module.metadata.get("prefill_taps_only") is True:
        head = max(index for index, arg in enumerate(arguments) if arg["role"] == "result")
        arguments = [arg for index, arg in enumerate(arguments) if index != head]
    specialized = [
        {**arg, "shape": [Dimension.from_data(axis).substitute(substitutions).to_data() for axis in arg["shape"]]}
        for arg in arguments
    ]
    if window := module.metadata.get("prefill_tap_window"):
        results = [arg for arg in specialized if arg["role"] == "result"]
        taps = results[-1 if module.metadata.get("prefill_taps_only") else -2]
        rows, *width = taps["shape"]
        taps["shape"] = [dim_min(Dimension.from_data(rows), window).to_data(), *width]
    if specialized != bucket_external_arguments(module, codegen):
        raise ArtifactError(f"Bucket {spec.id!r} external dimensions differ from the shared entry ABI.")
