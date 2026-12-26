# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common call rendering for bufferized Triton."""

from __future__ import annotations

import keyword
import re
from collections.abc import Mapping

from flagmega.abi.package.call_encoding import call_metadata as _compat_call_metadata
from flagmega.abi.package.call_encoding import call_runtime_arguments as _compat_call_runtime_arguments
from flagmega.abi.package.call_encoding import call_symbol as _compat_call_symbol
from flagmega.abi.package.call_encoding import encoder_arguments as _compat_encoder_arguments
from flagmega.codegen.triton.descriptors.descriptor_abi import device_descriptor_request

_call_metadata = _compat_call_metadata
_call_runtime_arguments = _compat_call_runtime_arguments
_call_symbol = _compat_call_symbol
_encoder_arguments = _compat_encoder_arguments
from math import prod

from flagmega.abi.package.dim_format import emit_dimension
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_buffer_pointer,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    simplify_active_predicate,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    Dimension,
    DistributedType,
    is_fully_replicated,
    local_shard_descriptor,
    tensor_type,
    type_from_data,
    vector_type,
)
from flagmega.ir.types.dim_expr import dim, iter_dim_vars

_MAX_OWNER_LOCAL_ROWS = 8


def _bind_explicit_task_recipe(call, raw):
    """Carry the selected independent work domain into the callee launch ABI.

    An explicit work domain can count scalar rows of a packed/tuple result.
    Family operand encoders do not own or reconstruct this compiler recipe.
    Legacy mappings without work_size keep their family-derived contract.
    """
    mapping = raw.get("parameters", {}).get("task_mapping")
    if not isinstance(mapping, Mapping) or "work_size" not in mapping:
        return
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    recipe = TaskLaunchRecipe.from_data(mapping).to_data()
    encoded = call.get("task_launch_recipe")
    if encoded is not None and dict(encoded) != recipe:
        raise CodegenError("Family task coverage differs from the selected explicit launch recipe.")
    call["task_launch_recipe"] = recipe


def _kernel_output_type(raw):
    """Recover the semantic result from the compiler-owned physical formals.

    Materialization preserves a tensor as ``result`` and exposes a tuple as
    ``result_0``, ``result_1``, etc. Reconstruct by field index, independently
    of physical binding-list order, so PreOps validation sees every result.
    """
    from flagmega.ir import TupleType

    outputs = raw.get("outputs", ())
    names = tuple(p.get("formal") if isinstance(p, Mapping) else None for p in outputs)
    if names == ("result",):
        return _tensor_type(_buffer(raw, "outputs", "result")["abi"])
    expected = tuple(f"result_{index}" for index in range(len(names)))
    if (not names or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names) or set(names) != set(expected)):
        raise CodegenError("TIR output formals must be result or contiguous tuple fields result_0, result_1, ... .")
    return TupleType(tuple(_tensor_type(_buffer(raw, "outputs", name)["abi"]) for name in expected))


def _bind_host_tensor_descriptor_parameters(call: dict[str, object]) -> None:
    """Add descriptor formals to one reusable kernel wrapper ABI.

    Family encoders describe descriptor geometry relative to their local
    function binding.  Package expansion later resolves each formal source to
    the root storage of a concrete call instance.  Keeping the two steps
    separate lets one reusable device function receive different descriptors
    at each call site without cloning its generated kernel body.
    """

    raw = call.get("host_tensor_descriptor_requests", ())
    if not isinstance(raw, (tuple, list)):
        raise CodegenError(
            "TIR call host_tensor_descriptor_requests must be a sequence."
        )
    requests = tuple(raw)
    # Packed coordinate renderers access a complete, fixed lane axis. That
    # proof permits backing-resource rebasing without changing zero padding
    # on the (possibly ragged) outer N/K axes. Logical descriptor renderers
    # retain their bounds and only participate in exact-view interning.
    if requests and "descriptor_offsets" in call:
        for request in requests:
            entries = request["entries"] if request["kind"] == "table" else (request,)
            if any(
                int(entry["strides"][-1]) != 1
                or int(entry["shape"][-1]) != int(request["block_shape"][-1])
                for entry in entries
            ):
                raise CodegenError("Packed descriptor rebasing requires a complete stride-one lane axis.")
        requests = tuple({**request, "rebase_axis": -1} for request in requests)
        if len(requests) == 1:
            call["descriptor_offsets"] = (
                *call["descriptor_offsets"][:-1],
                f"({call['descriptor_offsets'][-1]} + {requests[0]['parameter']}__origin_elements)",
            )
    if call.get("transfer_pipeline") is not None:
        requests = tuple(device_descriptor_request(request, call["shared_workspaces"])
                         for request in requests)
    call["descriptor_storage"] = (
        "device" if requests and all(
            request.get("storage") == "device" or request["kind"] == "table"
            for request in requests
        ) else "kernel_parameter"
    )
    parameters: list[str] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise CodegenError(
                "TIR host tensor descriptor requests must be mappings."
            )
        parameter = str(request.get("parameter", ""))
        source = str(request.get("source", ""))
        if not parameter or not source or parameter in parameters:
            raise CodegenError(
                "TIR host tensor descriptor requests require unique non-empty "
                "parameter names and non-empty sources."
            )
        if parameter in call["arguments"]:
            raise CodegenError(
                f"TIR host tensor descriptor parameter {parameter!r} conflicts "
                "with a pointer argument."
            )
        parameters.append(parameter)
        if request.get("rebase_axis") is not None:
            parameters.append(f"{parameter}__origin_elements")
    call["host_tensor_descriptor_requests"] = requests
    call["descriptor_parameters"] = tuple(parameters)
    call["arguments"] = [*call["arguments"], *parameters]
    call["signature"] = ", ".join(call["arguments"])


def _static_pipe_commits(call) -> int:
    """Return commits per invocation when the stage's tile grid is static.

    A counted loop can reuse one pipe instance only if it can advance the
    stage's iteration base by exactly the number of commits a trip issues, so
    a stage whose stream length is decided at run time (paged attention closes
    at a dynamic `sequence`) must report 0 rather than a wrong guess.
    """

    def positive(key):
        value = call.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    explicit_n, explicit_k = positive("num_n_tiles"), positive("num_k_tiles")
    if explicit_n or explicit_k:
        return (explicit_n or 1) * (explicit_k or 1)

    # Tile-descriptor stages walk `tl.range(0, capacity, step)` on each axis,
    # so the commit count is the product of the per-axis trip counts.  Both
    # axis step names appear across templates (`tile_n`/`block_n` and
    # `tile_k`/`block_k`), and an axis is only counted when both its capacity
    # and its step are statically known.
    tiles, known = 1, False
    for capacity_key, step_keys in (
        ("local_n_capacity", ("tile_n", "block_n")),
        ("local_k_capacity", ("tile_k", "block_k")),
    ):
        capacity = positive(capacity_key)
        step = next((positive(key) for key in step_keys if positive(key)), None)
        if capacity is None or step is None:
            continue
        tiles *= -(-capacity // step)
        known = True
    return tiles if known else 0


def _bind_transfer_pipeline_parameters(call: dict[str, object], raw: Mapping[str, object]) -> None:
    """Describe role-local formals from the typed transfer contract.

    Pipe endpoints and consumer-owned Shared buffers are device-function
    values, not entry ABI arguments.  Keeping their formal names on the
    prepared kernel call lets every algorithm template consume the same
    channel/workspace contract without the package planner knowing its family.
    """

    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces", ())
    if pipeline is None:
        call["pipeline_channels"] = ()
        call["pipeline_consumer_workspaces"] = ()
        call["pipeline_consumer_parameters"] = ()
        call["pipeline_producer_parameters"] = ()
        return
    if not isinstance(pipeline, Mapping) or not isinstance(workspaces, (tuple, list)):
        raise CodegenError("A transfer-pipelined TIR call requires typed Shared workspace ABI.")
    channels = pipeline.get("channels")
    consumer_indices = pipeline.get("consumer_shared_workspace_indices", ())
    if not isinstance(channels, (tuple, list)) or not channels:
        raise CodegenError("A transfer pipeline must expose at least one channel.")
    if not isinstance(consumer_indices, (tuple, list)):
        raise CodegenError("Transfer-pipeline consumer Shared workspace indices must be a sequence.")
    parameters = raw.get("parameters", {})
    for name in ("num_stages", "producer_warps", "producer_registers"):
        value = parameters.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CodegenError(f"Transfer-pipeline parameter {name!r} must be a positive integer.")
        call[name] = value

    workspace = _pipeline_workspace_lookup(workspaces)

    encoded_channels = []
    consumer_parameters = []
    producer_parameters = []
    field_overrides = call.get("pipeline_channel_field_names", {})
    if not isinstance(field_overrides, Mapping):
        raise CodegenError("pipeline_channel_field_names must map channel names to field names.")
    for channel in channels:
        if not isinstance(channel, Mapping):
            raise CodegenError("Transfer-pipeline channel must be a mapping.")
        name = str(channel.get("name", ""))
        _require_pipeline_identifier(name, "Transfer-pipeline channel")
        indices = channel.get("shared_workspace_indices")
        if not isinstance(indices, (tuple, list)) or not indices:
            raise CodegenError(f"Transfer-pipeline channel {name!r} owns no Shared workspace.")
        owned = tuple(workspace(index, f"Channel {name!r}") for index in indices)
        raw_fields = field_overrides.get(name)
        if raw_fields is None:
            field_names = ((name, ) if len(owned) == 1 else tuple(str(value["name"]) for value in owned))
        elif isinstance(raw_fields, (tuple, list)):
            field_names = tuple(str(value) for value in raw_fields)
        else:
            raise CodegenError(f"Transfer-pipeline channel {name!r} field override must be a sequence.")
        if len(field_names) != len(owned):
            raise CodegenError(f"Transfer-pipeline channel {name!r} has {len(owned)} workspaces "
                               f"but {len(field_names)} pipe field names.")
        for field_name in field_names:
            _require_pipeline_identifier(field_name, f"Transfer-pipeline channel {name!r} field")
        if len(set(field_names)) != len(field_names):
            raise CodegenError(f"Transfer-pipeline channel {name!r} has duplicate pipe fields.")
        reader = f"pipeline_{name}_reader"
        writer = f"pipeline_{name}_writer"
        encoded_channels.append({
            "name":
            name,
            "reader_parameter":
            reader,
            "writer_parameter":
            writer,
            "workspace_names":
            tuple(str(value["name"]) for value in owned),
            "fields":
            tuple({
                "name": field_name,
                "workspace_name": str(value["name"]),
            } for field_name, value in zip(field_names, owned, strict=True)),
        })
        consumer_parameters.append(reader)
        producer_parameters.append(writer)

    encoded_consumer_workspaces = []
    for index in consumer_indices:
        value = workspace(index, "Consumer")
        name = str(value["name"])
        parameter = f"pipeline_consumer_{name}"
        encoded_consumer_workspaces.append({
            "name": name,
            "parameter": parameter,
        })
        consumer_parameters.append(parameter)

    encoded_auxiliary = _bind_pipeline_auxiliary(
        pipeline, encoded_channels, encoded_consumer_workspaces, workspace, consumer_parameters
    )

    call["pipeline_contract"] = dict(pipeline)
    call["shared_workspaces"] = tuple(workspaces)
    call["pipeline_channels"] = tuple(encoded_channels)
    # A counted loop reuses one pipe instance for every trip, so it must know
    # how many iterations a single invocation consumes to keep the iteration
    # stream gap-free across trips.  Only the renderer knows the tile counts
    # that decide it, so publish the product on the encoded call.
    # Only a stage whose tile counts are known publishes a commit count. A
    # stage whose stream length is decided at run time (paged attention closes
    # at a dynamic `sequence`) must report nothing rather than a wrong guess:
    # a counted loop can only reuse one pipe instance when it can advance the
    # iteration base by exactly the number of commits each trip issues.
    call["pipeline_commits_per_invocation"] = _static_pipe_commits(call)
    call["pipeline_consumer_workspaces"] = tuple(
        encoded_consumer_workspaces
    )
    call["pipeline_consumer_parameters"] = tuple(consumer_parameters)
    call["pipeline_producer_parameters"] = tuple(producer_parameters)
    call["pipeline_auxiliary_consumer"] = encoded_auxiliary


def _pipeline_workspace_lookup(workspaces):
    def workspace(index: object, owner: str) -> Mapping[str, object]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise CodegenError(f"{owner} workspace index must be an integer.")
        try:
            value = workspaces[index]
        except IndexError as error:
            raise CodegenError(f"{owner} workspace index {index} is outside the Shared ABI.") from error
        if not isinstance(value, Mapping):
            raise CodegenError(f"{owner} Shared workspace must be a mapping.")
        name = str(value.get("name", ""))
        _require_pipeline_identifier(name, f"{owner} Shared workspace")
        return value
    return workspace


def _bind_pipeline_auxiliary(pipeline, encoded_channels, encoded_consumer_workspaces, workspace, consumer_parameters):
    auxiliary = pipeline.get("auxiliary_consumer")
    encoded_auxiliary = None
    if auxiliary is not None:
        if not isinstance(auxiliary, Mapping):
            raise CodegenError("Transfer-pipeline auxiliary consumer must be a mapping.")
        channel_indices = auxiliary.get("channel_indices")
        workspace_indices = auxiliary.get("consumer_shared_workspace_indices", ())
        if (not isinstance(channel_indices, (tuple, list)) or not channel_indices
                or not isinstance(workspace_indices, (tuple, list))):
            raise CodegenError("Auxiliary consumer channel/workspace indices must be sequences.")
        try:
            selected_channels = tuple(encoded_channels[int(index)] for index in channel_indices)
        except (IndexError, TypeError, ValueError) as error:
            raise CodegenError("Auxiliary consumer references an invalid transfer channel.") from error
        consumer_by_name = {value["name"]: value for value in encoded_consumer_workspaces}
        selected_workspaces = []
        for index in workspace_indices:
            value = workspace(index, "Auxiliary consumer")
            try:
                selected_workspaces.append(consumer_by_name[value["name"]])
            except KeyError as error:
                raise CodegenError("Auxiliary consumer references a Shared workspace not "
                                   "owned by the primary consumer.") from error
        primary_parameters = (
            "pipeline_auxiliary_start_writer",
            "pipeline_auxiliary_done_reader",
        )
        auxiliary_parameters = (
            *(value["reader_parameter"] for value in selected_channels),
            "pipeline_auxiliary_start_reader",
            "pipeline_auxiliary_done_writer",
            *(value["parameter"] for value in selected_workspaces),
        )
        encoded_auxiliary = {
            "channel_indices": tuple(int(value) for value in channel_indices),
            "consumer_shared_workspace_indices": tuple(int(value) for value in workspace_indices),
            "start_writer_parameter": primary_parameters[0],
            "done_reader_parameter": primary_parameters[1],
            "start_reader_parameter": "pipeline_auxiliary_start_reader",
            "done_writer_parameter": "pipeline_auxiliary_done_writer",
            "primary_parameters": primary_parameters,
            "parameters": auxiliary_parameters,
        }
        consumer_parameters.extend(primary_parameters)
    return encoded_auxiliary


def _require_pipeline_identifier(value: str, owner: str) -> None:
    if not value.isidentifier() or keyword.iskeyword(value):
        raise CodegenError(f"{owner} name {value!r} is not a Python identifier.")






def _parameter(raw, group: str, formal: str) -> Mapping[str, object]:
    values = raw.get(group)
    if not isinstance(values, (tuple, list)):
        raise CodegenError(f"TIR call has no {group!r} parameter list.")
    matched = tuple(
        value
        for value in values
        if isinstance(value, Mapping) and str(value.get("formal")) == formal
    )
    if len(matched) != 1:
        raise CodegenError(
            f"TIR call requires exactly one {group} formal {formal!r}."
        )
    return matched[0]


def _buffer(
    raw,
    group: str,
    formal: str,
    index: int = 0,
) -> Mapping[str, object]:
    parameter = _parameter(raw, group, formal)
    buffers = parameter.get("buffers")
    if not isinstance(buffers, (tuple, list)):
        raise CodegenError(f"TIR call formal {formal!r} has no buffer bindings.")
    try:
        binding = buffers[index]
    except IndexError as error:
        raise CodegenError(
            f"TIR call formal {formal!r} has no buffer field {index}."
        ) from error
    if not isinstance(binding, Mapping) or not isinstance(binding.get("abi"), Mapping):
        raise CodegenError(f"TIR call formal {formal!r} has an invalid buffer ABI.")
    if not isinstance(binding.get("runtime_argument"), str):
        raise CodegenError(f"TIR call formal {formal!r} has no runtime argument.")
    return binding


def _buffer_from_formals(
    raw,
    group: str,
    formals: tuple[str, ...],
    index: int = 0,
) -> Mapping[str, object]:
    """Resolve the one family ABI formal present at a call site.

    A kernel family may implement multiple semantic operations whose
    ``ParameterInfo`` names differ (for example, MatMul uses ``rhs`` while
    PackedDenseMatMul uses ``weight``).  The selected call ABI is authoritative;
    branching on the semantic op duplicates that schema and breaks as soon as
    another operation lowers to the same family.
    """

    values = raw.get(group)
    if not isinstance(values, (tuple, list)):
        raise CodegenError(f"TIR call has no {group!r} parameter list.")
    available = {
        str(value.get("formal"))
        for value in values
        if isinstance(value, Mapping)
    }
    matched = tuple(formal for formal in formals if formal in available)
    if len(matched) != 1:
        raise CodegenError(
            f"TIR call requires exactly one {group} formal from {formals!r}; "
            f"found {matched!r}."
        )
    return _buffer(raw, group, matched[0], index)


def _buffers(raw, group: str, formal: str) -> tuple[Mapping[str, object], ...]:
    parameter = _parameter(raw, group, formal)
    values = parameter.get("buffers")
    if not isinstance(values, (tuple, list)) or not values:
        raise CodegenError(f"TIR call formal {formal!r} has no buffer bindings.")
    result = tuple(values)
    if any(
        not isinstance(binding, Mapping)
        or not isinstance(binding.get("abi"), Mapping)
        or not isinstance(binding.get("runtime_argument"), str)
        for binding in result
    ):
        raise CodegenError(f"TIR call formal {formal!r} has an invalid buffer ABI.")
    return result


def _flattened_buffers(raw, group: str) -> tuple[Mapping[str, object], ...]:
    parameters = raw.get(group)
    if not isinstance(parameters, (tuple, list)) or not parameters:
        raise CodegenError(f"TIR call has no {group!r} buffer bindings.")
    result: list[Mapping[str, object]] = []
    for parameter in parameters:
        if not isinstance(parameter, Mapping):
            raise CodegenError("TIR call parameter binding must be a mapping.")
        values = parameter.get("buffers")
        if not isinstance(values, (tuple, list)) or not values:
            raise CodegenError(
                f"TIR call {group} formal {parameter.get('formal')!r} has no "
                "buffer bindings."
            )
        for binding in values:
            if (
                not isinstance(binding, Mapping)
                or not isinstance(binding.get("abi"), Mapping)
                or not isinstance(binding.get("runtime_argument"), str)
            ):
                raise CodegenError(
                    f"TIR call {group} formal {parameter.get('formal')!r} has "
                    "an invalid buffer ABI."
                )
            result.append(binding)
    return tuple(result)


def _pointer(binding: Mapping[str, object]) -> str:
    return emit_buffer_pointer(
        binding["abi"],
        str(binding["runtime_argument"]),
    )


def _logical_dimensions(abi):
    data = abi.get("logical_shape_data")
    if data is not None:
        return tuple(Dimension.from_data(axis) for axis in data)
    return tuple(dim(axis) for axis in abi["logical_shape"])


def bind_active_shape(abi, names):
    """Project typed active extents into the device wrapper's scalar namespace."""
    data = abi.get("active_shape_data")
    if data is None:
        return abi
    shape = tuple(Dimension.from_data(value) for value in data)
    expressions = []
    for value in shape:
        symbols = {v.symbol: names.get(v.symbol, v.symbol) for v in iter_dim_vars(value)}
        expressions.append(emit_dimension(value, symbols=symbols))
    return {**abi, "active_shape_expressions": tuple(expressions)}


def _active_prefix_size(abi, end, *, scale=1):
    """Loop over the active prefix while retaining compile-time inner strides."""
    capacity = _static_shape(abi, "local_capacity_shape")[:end]
    shape = _logical_dimensions(abi)[:end]
    if not shape or shape[0].is_fixed or any(not axis.is_fixed for axis in shape[1:]):
        return prod(capacity) * scale
    inner = prod(capacity[1:]) * scale
    extent = emit_active_extent(abi, 0)
    return f"({extent}) * {inner}" if inner != 1 else extent


def _static_shape(abi: Mapping[str, object], key: str) -> tuple[int, ...]:
    try:
        values = tuple(int(value) for value in abi[key])
    except (KeyError, TypeError, ValueError) as error:
        raise CodegenError(f"TIR renderer requires a static {key}.") from error
    return values


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _unflattened_coordinates(shape: tuple[int, ...], flat: str) -> tuple[str, ...]:
    result = []
    for axis, extent in enumerate(shape):
        inner = prod(shape[axis + 1 :], start=1)
        coordinate = flat if inner == 1 else f"(({flat}) // {inner})"
        if axis:
            coordinate = f"(({coordinate}) % {extent})"
        result.append(coordinate)
    return tuple(result)


def _flatten_leading_logical_row(
    global_shape: tuple[int, ...], logical_coordinates: tuple[str, ...]
) -> str:
    """Flatten the leading (non-last) logical coordinates into a single global
    row index, matching a token-replicated per-owner partials workspace whose
    row dimension counts the flattened leading extents of the logical shape."""
    leading = global_shape[:-1]
    terms = []
    stride = 1
    for axis in range(len(leading) - 1, -1, -1):
        if leading[axis] != 1:
            terms.append(f"(({logical_coordinates[axis]}) * {stride})")
        stride *= leading[axis]
    return " + ".join(terms) if terms else "0"


def _contiguous_vector_strides(binding):
    abi = binding["abi"]
    *outer, inner = (int(stride) for stride in abi["scalar_storage_strides"])
    lanes = int(abi.get("scalar_lane_count", 1))
    if lanes > 1 and inner != lanes:
        raise CodegenError("Whole-head decode requires contiguous scalar lanes in packed tensors.")
    return (*outer, inner // lanes)


def _semantic_weight_block_shape(
    raw: Mapping[str, object],
    *,
    scales: tuple[Mapping[str, object], ...],
    global_n: int,
    global_k: int,
    owner: str,
) -> tuple[int, int]:
    """Read block-scale geometry from the semantic weight-format contract."""

    attrs = raw.get("semantic_attrs", {})
    if not isinstance(attrs, Mapping):
        raise CodegenError(f"{owner} semantic attributes must be a mapping.")
    values = []
    for name in ("weight_block_n", "weight_block_k"):
        value = attrs.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CodegenError(f"{owner} requires a positive semantic {name}.")
        values.append(value)
    block_n, block_k = values
    expected = (
        (global_n + block_n - 1) // block_n,
        (global_k + block_k - 1) // block_k,
    )
    for scale in scales:
        actual = _static_shape(scale, "logical_shape")
        if actual != expected:
            raise CodegenError(
                f"{owner} block-scale tensor shape {actual} does not match "
                f"semantic groups {expected}."
            )
    return block_n, block_k


def _scalar_logical_axis_extent(abi: Mapping[str, object], axis: int) -> int:
    shape = _logical_dimensions(abi)
    index = axis if axis >= 0 else len(shape) + axis
    if not shape[index].is_fixed:
        raise CodegenError("This renderer requires a fixed scalar feature extent.")
    lane_count = int(abi.get("scalar_lane_count", 1))
    return shape[index].fixed_value * lane_count


def _scalar_last_axis_domain(
    abi: Mapping[str, object],
    scalar_coordinate: str,
    *,
    owner: str,
    row_coordinate: str | None = None,
) -> dict[str, object]:
    """Describe one scalarized row of a possibly-vector physical tensor."""

    shape = _static_shape(abi, "local_capacity_shape")
    if not shape or (row_coordinate is None and prod(shape[:-1], start=1) != 1):
        raise CodegenError(f"{owner} requires exactly one owner-local row.")
    lane_count = int(abi.get("scalar_lane_count", 1))
    if lane_count <= 0:
        raise CodegenError(f"{owner} has an invalid scalar lane count.")
    physical = (
        scalar_coordinate
        if lane_count == 1
        else f"(({scalar_coordinate}) // {lane_count})"
    )
    lane = (
        None
        if lane_count == 1
        else f"(({scalar_coordinate}) % {lane_count})"
    )
    row_coordinates = (tuple("0" for _ in shape[:-1]) if row_coordinate is None else
                       _unflattened_coordinates(shape[:-1], row_coordinate))
    coordinates = (*row_coordinates, physical)
    zero_coordinates = tuple("0" for _ in shape)
    distributed = abi.get("distributed_type")
    if isinstance(distributed, Mapping):
        placement = distributed.get("placement")
        hierarchy = (
            placement.get("hierarchy")
            if isinstance(placement, Mapping)
            else None
        )
        mesh_rank = len(hierarchy) if isinstance(hierarchy, (tuple, list)) else 2
    else:
        mesh_rank = 2
    zero_shards = tuple("0" for _ in range(mesh_rank))
    active_extents = tuple(
        emit_active_extent(abi, axis) for axis in range(len(shape))
    )
    active_terms = [
        f"({coordinate} < ({active_extents[axis]}))"
        for axis, coordinate in enumerate(row_coordinates)
    ]
    active_terms.append(
        f"(({physical}) < ({active_extents[-1]}))"
    )
    logical_physical = emit_logical_coordinate(
        abi, len(shape) - 1, coordinates
    )
    global_scalar = (
        logical_physical
        if lane_count == 1
        else f"(({logical_physical}) * {lane_count} + ({lane}))"
    )
    return {
        "capacity": shape[-1] * lane_count,
        "active": " & ".join(active_terms),
        "owner_active": " & ".join(active_terms[:-1]) or "True",
        "physical_active_extent": active_extents[-1],
        "lane_count": lane_count,
        "offset": emit_local_scalar_offset(
            abi, coordinates, lane_coordinate=lane
        ),
        # Split an affine distributed access into an owner base, computed once
        # by the caller, and an owner-local offset suitable for a value-only
        # inner-stage ABI. Contiguous and block-cyclic SBP coordinate
        # expressions keep shard and local terms additive by contract.
        "owner_base_offset": emit_local_scalar_offset(
            abi,
            zero_coordinates,
            lane_coordinate="0" if lane_count != 1 else None,
        ),
        "local_offset": emit_local_scalar_offset(
            abi,
            coordinates,
            lane_coordinate=lane,
            shard_coordinates=zero_shards,
        ),
        "global_scalar": global_scalar,
    }


def _bounded_vector_tile(value: object, capacity: int, *, name: str) -> int:
    """Fit a power-of-two Triton vector to a statically bounded local domain.

    Implementation parameters describe the largest vector the kernel may use.
    Materializing a larger vector than the entire local domain only increases
    register pressure; transcendental kernels can otherwise spill even when
    all but a handful of lanes are masked.
    """

    if isinstance(value, bool):
        raise CodegenError(f"{name} must be an integer positive power of two.")
    try:
        requested = int(value)
    except (TypeError, ValueError) as error:
        raise CodegenError(f"{name} must be an integer.") from error
    if requested <= 0 or requested & (requested - 1):
        raise CodegenError(f"{name} must be a positive power of two.")
    if capacity <= 0:
        raise CodegenError(f"{name} requires a positive local capacity.")
    capacity_tile = 1 << (int(capacity) - 1).bit_length()
    return min(requested, capacity_tile)


def _scalar_expression(binding: Mapping[str, object]) -> str:
    if str(binding["abi"].get("storage")) != "scalar":
        raise CodegenError(
            f"TIR formal {binding.get('formal')!r} is not a scalar ABI value."
        )
    value = binding.get("runtime_argument")
    if not isinstance(value, str):
        raise CodegenError("TIR scalar binding has no runtime expression.")
    return value


def _triton_dtype(dtype: str) -> str:
    try:
        return {
            "bfloat16": "tl.bfloat16",
            "float16": "tl.float16",
            "float32": "tl.float32",
            "int8": "tl.int8",
            "int16": "tl.int16",
            "int32": "tl.int32",
            "int64": "tl.int64",
            "uint8": "tl.uint8",
            "uint16": "tl.uint16",
            "uint32": "tl.uint32",
            "uint64": "tl.uint64",
        }[dtype]
    except KeyError as error:
        raise CodegenError(
            f"Elementwise cast has unsupported Triton dtype {dtype!r}."
        ) from error


def _local_domain(
    abi: Mapping[str, object], flat_coordinate: str
) -> dict[str, object]:
    """Build one dense owner-local iteration domain from a buffer ABI.

    This is deliberately independent of the concrete SBP.  Split staging only
    changes active bounds and local-to-global address expressions; ordinary
    kernel loops always start at local coordinate zero.
    """

    shape = _static_shape(abi, "local_capacity_shape")
    local_coordinates = _unflattened_coordinates(shape, flat_coordinate)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(abi, axis, local_coordinates)
        for axis in range(len(shape))
    )
    return {
        "capacity": prod(shape),
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
        "active": active,
    }


def _scalar_local_domain(
    abi: Mapping[str, object],
    flat_coordinate: str,
    *,
    row_coordinate: str | None = None,
    reduction_axis: int | None = None,
    bounded: bool = False,
) -> dict[str, object]:
    """Build an owner-local domain whose induction variable counts scalars.

    ``local_capacity_shape`` describes physical vector elements.  Kernels that
    perform scalar arithmetic must additionally iterate the element-type lanes
    and pass the lane coordinate to physical addressing.

    With ``row_coordinate`` the domain splits the leading rows (indexed by the
    caller's ``row_coordinate`` loop variable) from a flattened reduction suffix
    (``capacity`` covers one such suffix). The split falls at ``reduction_axis``
    -- the last axis when unset (single-axis normalization), or an earlier axis
    for suffix normalization, so the whole ``shape[reduction_axis:]`` contributes
    to one row's reduction. ``_unflattened_coordinates`` is the identity on a
    single-axis suffix, so the default stays byte-identical to the last-axis form.
    """

    # Only use the flat capacity as a proof when the caller guards every
    # access with an explicit flat tail mask.
    shape = _static_shape(abi, "local_capacity_shape")
    lane_count = int(abi.get("scalar_lane_count", 1))
    if lane_count <= 0:
        raise CodegenError("A scalar local domain requires positive vector lanes.")
    physical_flat = (
        flat_coordinate
        if lane_count == 1
        else f"(({flat_coordinate}) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"(({flat_coordinate}) % {lane_count})"
    )
    if row_coordinate is not None:
        split = len(shape) - 1 if reduction_axis is None else reduction_axis
        row_coordinates = _unflattened_coordinates(shape[:split], row_coordinate)
        suffix_coordinates = _unflattened_coordinates(shape[split:], physical_flat)
        local_coordinates = (*row_coordinates, *suffix_coordinates)
        active = " & ".join(
            f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
            for axis, coordinate in enumerate(local_coordinates)
        ) or "True"
        logical_coordinates = tuple(
            emit_logical_coordinate(abi, axis, local_coordinates)
            for axis in range(len(shape))
        )
        return {
            "capacity": prod(shape[split:], start=1) * lane_count,
            "local_coordinates": local_coordinates,
            "logical_coordinates": logical_coordinates,
            "lane_coordinate": lane_coordinate,
            "active": active,
        }
    local_coordinates = _unflattened_coordinates(shape, physical_flat)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(abi, axis, local_coordinates)
        for axis in range(len(shape))
    )
    capacity = prod(shape) * lane_count
    bounds = {flat_coordinate: capacity} if bounded else None
    return {
        "capacity": capacity,
        "bounded_vars": bounds,
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
        "lane_coordinate": lane_coordinate,
        "active": simplify_active_predicate(active, bounded_vars=bounds, _truncating=True) if bounded else active,
    }


def _same_local_mapping(
    lhs: Mapping[str, object], rhs: Mapping[str, object]
) -> bool:
    return (
        tuple(lhs["local_capacity_shape"])
        == tuple(rhs["local_capacity_shape"])
        and tuple(lhs["logical_coordinate_expressions"])
        == tuple(rhs["logical_coordinate_expressions"])
    )


def _same_suffix_local_mapping(
    operand: Mapping[str, object], result: Mapping[str, object]
) -> bool:
    """Return whether a broadcast suffix operand shares the result mapping."""

    operand_shape = tuple(operand["local_capacity_shape"])
    result_shape = tuple(result["local_capacity_shape"])
    rank = len(operand_shape)
    if rank > len(result_shape) or operand_shape != result_shape[-rank:]:
        return False
    operand_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(value))
        for value in operand["logical_coordinate_expressions"]
    )
    result_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(value))
        for value in result["logical_coordinate_expressions"][-rank:]
    )
    return operand_mapping == result_mapping


def _same_axis_mapping(
    lhs: Mapping[str, object],
    rhs: Mapping[str, object],
    lhs_axes,
    rhs_axes,
) -> bool:
    lhs_values = tuple(lhs["logical_coordinate_expressions"])
    rhs_values = tuple(rhs["logical_coordinate_expressions"])
    lhs_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(lhs_values[index]))
        for index in lhs_axes
    )
    rhs_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(rhs_values[index]))
        for index in rhs_axes
    )
    return lhs_mapping == rhs_mapping


def _contiguous_local_offset_in_domain(
    operand_abi: Mapping[str, object],
    domain: Mapping[str, object],
    *,
    lane_coordinate: str | None,
) -> str:
    """Address a compact operand using another layout's logical coordinates.

    This is the regular inverse of ``LocalShardDescriptor.map_local_to_global``
    for contiguous shard regions.  It is used by gather/reduce/scatter kernels
    whose work assignment follows the destination, while each partial owner
    still stores a dense compact source component.  Block-cyclic or otherwise
    non-contiguous layouts require a distinct implementation and are rejected
    rather than being treated as dense by accident.
    """

    distributed_data = operand_abi.get("distributed_type")
    if not isinstance(distributed_data, Mapping):
        raise CodegenError(
            "A compact cross-layout access requires a DistributedType ABI."
        )
    operand_type = type_from_data(distributed_data)
    if not isinstance(operand_type, DistributedType):
        raise CodegenError(
            "A compact cross-layout access must describe a distributed tensor."
        )
    descriptor = local_shard_descriptor(
        operand_type, _mesh_coordinates(operand_type.placement.rank)
    )
    region = descriptor.contiguous_region
    if region is None:
        raise CodegenError(
            "Cross-layout partial access requires contiguous source shards; "
            "select a block-cyclic implementation for this distribution."
        )
    logical_coordinates = tuple(domain["logical_coordinates"])
    if len(logical_coordinates) != len(region.offset):
        raise CodegenError(
            "Cross-layout partial access rank differs from its work domain."
        )
    local_coordinates = tuple(
        f"(({logical}) - ({emit_dimension(offset)}))"
        for logical, offset in zip(
            logical_coordinates, region.offset, strict=True
        )
    )
    return emit_local_scalar_offset(
        operand_abi,
        local_coordinates,
        lane_coordinate=lane_coordinate,
    )


def _access_in_result_domain(
    operand_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
    domain: Mapping[str, object],
    *,
    lane_coordinate: str | None = None,
) -> str:
    """Address an elementwise operand from the result's local coordinates."""

    if str(operand_abi["coordinate_space"]) == "canonical_global":
        return emit_global_scalar_offset(
            operand_abi,
            domain["logical_coordinates"],
            lane_coordinate=lane_coordinate,
            bounded_vars=domain.get("bounded_vars"),
        )
    if not _same_local_mapping(operand_abi, result_abi):
        distributed = operand_abi.get("distributed_type")
        if (
            isinstance(distributed, Mapping)
            and distributed.get("kind") == "distributed"
            and tuple(operand_abi["logical_shape"]) == tuple(result_abi["logical_shape"])
            and is_fully_replicated(type_from_data(distributed))
        ):
            # Every owner already contains the complete logical tensor. A
            # consumer's narrower shard therefore indexes this private copy
            # by logical coordinates; it does not require a communication op.
            return emit_local_scalar_offset(
                operand_abi, domain["logical_coordinates"], lane_coordinate=lane_coordinate,
                bounded_vars=domain.get("bounded_vars"),
            )
        raise CodegenError(
            "Elementwise local operands use different owner mappings; insert "
            "an explicit Boxing before code generation."
        )
    return emit_local_scalar_offset(
        operand_abi,
        domain["local_coordinates"],
        lane_coordinate=lane_coordinate,
        bounded_vars=domain.get("bounded_vars"),
    )


def supports_vectorized_q8(descriptor):
    """The native vectorized Q8_0 template is qualified on this architecture."""
    return descriptor["target_architecture"] == "sm120"


def _mesh_coordinates(rank: int) -> tuple[str, ...]:
    if rank <= 0:
        raise CodegenError("Triton distributed ABI requires a positive mesh rank.")
    if rank == 2:
        return ("shard_y", "shard_x")
    return tuple(f"shard_coord{axis}" for axis in range(rank))


def _native_view_bounds(shape, abi, dim_bounds, *, label, name):
    from flagmega.ir.types.dim_expr import Dimension, DimVar

    active_shape = tuple(map(str, shape))
    if shape and isinstance(shape[0], Dimension) and not shape[0].is_fixed:
        logical_shape = tuple(map(dim, shape))
        tokens = shape[0]
        if (
            not isinstance(tokens, DimVar)
            or tokens.minimum is None
            or tokens.maximum is None
            or tokens.minimum < 0
            or tokens.minimum > tokens.maximum
            or any(not axis.is_fixed for axis in logical_shape[1:])
        ):
            raise CodegenError(f"{label} requires the same bounded active token prefix for {name!r}.")
        bounds = (tokens.minimum, tokens.maximum)
        existing = dim_bounds.get(tokens.symbol)
        if existing is not None and existing != bounds:
            raise CodegenError(f"{label} has inconsistent bounds for runtime dimension {tokens.symbol!r}.")
        dim_bounds[tokens.symbol] = bounds
        static_shape = (tokens.maximum, *(axis.fixed_value for axis in logical_shape[1:]))
        if (
            _logical_dimensions(abi) != logical_shape
            or tuple(Dimension.from_data(axis) for axis in abi.get("active_shape_data", ())) != logical_shape
        ):
            raise CodegenError(f"{label} requires the same bounded active token prefix for {name!r}.")
        return static_shape, (emit_active_extent(abi, 0), *active_shape[1:]), tokens.symbol
    static_shape = tuple(axis.fixed_value if isinstance(axis, Dimension) else axis for axis in shape)
    return static_shape, active_shape, None


def _native_view_linear_offset(abi, *, label, name, alignment, has_view):
    linear = abi.get("pool_byte_offset_linear")
    if linear is None:
        return None, 0
    if (
        has_view
        or (abi.get("storage") not in {"rdata", "workspace"} and not abi.get("pooled", False))
        or not isinstance(linear, Mapping)
    ):
        raise CodegenError(f"{label} requires a valid pooled affine byte offset for {name!r}.")
    symbol = linear.get("symbol")
    stride = linear.get("stride_bytes")
    if (
        not isinstance(symbol, str)
        or not symbol.isidentifier()
        or type(stride) is not int
        or stride < 0
        or stride % alignment
    ):
        raise CodegenError(f"{label} requires an aligned non-negative linear byte offset for {name!r}.")
    return (symbol, stride) if stride else (None, 0)


def _native_view_layer_slice(abi, binding, *, label, name, alignment, layer_slices, nbytes, size_symbol):
    from flagmega.ir.types.dim_expr import Dimension, DimVar

    view = abi.get("view_byte_offset")
    if view is None:
        return 0
    variables = tuple(abi.get("offset_bindings", ()))
    expression = Dimension.from_data(view)
    variable = next((term for term in getattr(expression, "operands", ()) if isinstance(term, DimVar)), None)
    address_arguments = binding.get("address_arguments", ())
    if (
        name not in layer_slices
        or abi["storage"] != "parameter"
        or size_symbol is not None
        or variable is None
        or variables != (variable.symbol,)
        or variable.minimum != 0
        or variable.maximum is None
        or expression != variable * nbytes
        or len(address_arguments) != 1
        or nbytes % alignment
    ):
        raise CodegenError(f"{label} requires a complete bounded layer slice for {name!r}.")
    return variable.maximum * nbytes


def _native_views_overlap(lhs, rhs, dim_bounds):
    base, sym_a, s0_a, s1_a, e0_a, e1_a = lhs
    other_base, sym_b, s0_b, s1_b, e0_b, e1_b = rhs
    if base != other_base:
        return False
    if sym_a is None and sym_b is None:
        return s0_a < e0_b and s0_b < e0_a
    if sym_a is not None and sym_b is not None and sym_a != sym_b:
        return True
    symbol = sym_a or sym_b
    bounds = dim_bounds.get(symbol)
    if bounds is None:
        a_before_b = e0_a <= s0_b and e1_a <= s1_b
        b_before_a = e0_b <= s0_a and e1_b <= s1_a
        return not (a_before_b or b_before_a)
    lo, hi = bounds
    a_before_b = e0_a + e1_a * lo <= s0_b + s1_b * lo and e0_a + e1_a * hi <= s0_b + s1_b * hi
    b_before_a = e0_b + e1_b * lo <= s0_a + s1_a * lo and e0_b + e1_b * hi <= s0_a + s1_a * hi
    return not (a_before_b or b_before_a)


def _checked_native_views(raw, specs, *, writable, label, alignment, layer_slices=(), exact_aliases=(),
                          state_aliases=True, state_alias_input="state"):
    """Prove the complete, single-owner physical views used by the native grids."""
    from flagmega.ir import VectorType

    ranges = {}
    pointers = {}
    dim_bounds = {}
    for name, (binding, spec) in specs.items():
        dtype, raw_shape = spec
        abi = binding["abi"]
        shape, active_shape, size_symbol = _native_view_bounds(raw_shape, abi, dim_bounds, label=label, name=name)
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        dtypes = scalar if isinstance(scalar, tuple) else (scalar,)
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        offset = abi["pool_byte_offset"]
        required_alignment = max(alignment, abi["scalar_itemsize"])
        nbytes = prod(shape) * prod(lanes) * abi["scalar_itemsize"]
        view = abi.get("view_byte_offset")
        address_arguments = binding.get("address_arguments", ())
        linear_symbol, linear_stride = _native_view_linear_offset(
            abi, label=label, name=name, alignment=required_alignment, has_view=view is not None,
        )
        last_offset = offset + _native_view_layer_slice(
            abi, binding, label=label, name=name, alignment=alignment,
            layer_slices=layer_slices, nbytes=nbytes, size_symbol=size_symbol,
        )
        if linear_symbol is not None and size_symbol is not None and linear_symbol != size_symbol:
            raise CodegenError(f"{label} has mismatched affine offset and token symbols for {name!r}.")
        if (_static_shape(abi, "local_capacity_shape") != shape or _static_shape(abi, "logical_shape") != shape
                or tuple(map(str, abi["active_shape_expressions"])) != active_shape
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != identity
                or tuple(abi["logical_coordinate_expressions"]) != identity
                or abi["scalar_dtype"] not in {value.value for value in dtypes}
                or tuple(abi["scalar_lane_shape"]) != lanes or abi["scalar_lane_count"] != prod(lanes)
                or abi["memory_sharing_scope"] != "chip" or abi["owner_count"] != 1
                or abi.get("placement_owner_count", 1) != 1 or abi["component_stride_scalar_elements"]
                or abi.get("pool_scope_stride_bytes", 0) or (view is None and address_arguments)
                or type(offset) is not int or offset < 0 or offset % required_alignment):
            raise CodegenError(f"{label} requires a complete contiguous CHIP view for {name!r}.")
        range_symbol = linear_symbol or size_symbol
        if size_symbol is not None:
            row_bytes = prod(shape[1:]) * prod(lanes) * abi["scalar_itemsize"]
            end_base = offset
            end_stride = linear_stride + row_bytes
        else:
            end_base = last_offset + nbytes
            end_stride = linear_stride
        ranges[name] = (binding["runtime_argument"], range_symbol, offset, linear_stride, end_base, end_stride)
        pointers[name] = _pointer(binding)
    if state_aliases:
        for source, destination in zip(_buffers(raw, "inputs", state_alias_input), _buffers(raw, "outputs", "result_1"),
                                       strict=True):
            if (_pointer(source) != _pointer(destination)
                    or source["abi"]["physical_buffer"] != destination["abi"]["physical_buffer"]):
                raise CodegenError(f"{label} requires state fields to retain their input aliases.")
    for name in pointers.keys() & set(writable):
        view_range = ranges[name]
        if any(other != name and _native_views_overlap(view_range, other_range, dim_bounds)
               and not ((name, other) in exact_aliases and view_range == other_range
                        and pointers[name] == pointers[other])
               for other, other_range in ranges.items()):
            raise CodegenError(f"{label} writable view {name!r} overlaps another live view.")
    return pointers


def _norm_apply_stats_offsets(
    stats_abi,
    result_abi,
    axis,
    local_coordinates,
    logical_coordinates,
    use_mean,
) -> tuple[str, ...]:
    result_shape = _static_shape(result_abi, "logical_shape")
    stats_shape = _static_shape(stats_abi, "logical_shape")
    count = 2 if use_mean else 1
    expected = (count, *result_shape[:axis], *(1 for _ in result_shape[axis:]))
    if stats_shape != expected:
        raise CodegenError(
            "TIR NormApply statistics do not match its normalized suffix: "
            f"expected {expected}, got {stats_shape}."
        )
    suffix_zeros = ("0",) * (len(result_shape) - axis)
    if str(stats_abi["coordinate_space"]) == "canonical_global":
        return tuple(
            emit_global_scalar_offset(
                stats_abi,
                (str(component), *logical_coordinates[:axis], *suffix_zeros),
            )
            for component in range(count)
        )
    stats_local = _static_shape(stats_abi, "local_capacity_shape")
    expected_local = (
        count,
        *_static_shape(result_abi, "local_capacity_shape")[:axis],
        *(1 for _ in result_shape[axis:]),
    )
    if stats_local != expected_local or not _same_axis_mapping(
        stats_abi, result_abi, range(1, axis + 1), range(axis)
    ):
        raise CodegenError(
            "NormApply local statistics are not aligned with the result "
            "outer axes; insert an explicit Boxing before code generation."
        )
    return tuple(
        emit_local_scalar_offset(
            stats_abi,
            (str(component), *local_coordinates[:axis], *suffix_zeros),
        )
        for component in range(count)
    )






def _ascend_encoder_arguments(raw):
    # Wide byte-pool views on C220 require a conversion through the address.
    arguments = {**raw, "platform": "ascend"}
    for group in ("inputs", "outputs", "workspaces"):
        if group in raw:
            arguments[group] = [
                {**formal, "buffers": [
                    {**binding, "abi": {**binding["abi"], "address_cast": True}}
                    if binding["abi"]["scalar_dtype"] == "int64" else binding
                    for binding in formal["buffers"]
                ]}
                for formal in raw[group]
            ]
    return arguments


def _bind_rendered_operands(call, raw, family):
    from flagmega.codegen.triton.layout.fusion import decode_fusion_attrs, require_fusion
    from flagmega.ir.fusion.op_fusion import has_ops
    if has_ops(raw.get("semantic_attrs", {})):
        from flagmega.ir import Node, NoneType, get_definition
        attrs = decode_fusion_attrs(raw["semantic_attrs"])
        inputs = []
        for i, parameter in enumerate(get_definition(raw["semantic_op"]).input_parameters):
            binding = _parameter(raw, "inputs", parameter.name)
            if not binding.get("buffers") and parameter.check_type(NoneType()):
                inputs.append(Node(f"arg{i}", "builtin.none", (), NoneType()))
            else:
                inputs.append(Node(f"arg{i}", "builtin.var", (),
                                   _tensor_type(_buffer(raw, "inputs", parameter.name)["abi"])))
        inputs = tuple(inputs)
        output_type = _kernel_output_type(raw)
        require_fusion(Node("call", raw["semantic_op"], tuple(value.id for value in inputs), output_type,
                            attrs=attrs), inputs, family=family)
    _bind_host_tensor_descriptor_parameters(call)
    _bind_transfer_pipeline_parameters(call, raw)


def _checked_encoder(family, encoder, schema, validate_raw):
    def checked(raw):
        import json
        validate_raw(raw)
        value = encoder(raw)
        if not isinstance(value, Mapping) or value.get('schema') != schema:
            raise CodegenError(f'Family encoder {family!r} returned an invalid schema.')
        protected = {'call', 'symbol', 'family', 'variant', 'arguments', 'signature',
                     'execution_kind', 'internal_grid_barriers', 'participation_active'}
        if protected.intersection(value):
            raise CodegenError('Local family encoder cannot replace compiler-owned call fields.')
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise CodegenError('Local family encoder fields must be finite JSON values.') from error
        return dict(value)

    return checked


def _tensor_type(abi):
    distributed = abi.get("distributed_type")
    if distributed is not None:
        return type_from_data(distributed)
    dtype = abi["scalar_dtype"]
    if abi["scalar_lane_shape"]:
        dtype = vector_type(dtype, abi["scalar_lane_shape"])
    return tensor_type(dtype, _logical_dimensions(abi))


def dense_token_abi(abi, dtype):
    """Bind a bounded leading token axis and tightly packed scalar features."""
    logical = _logical_dimensions(abi)
    capacity = _static_shape(abi, "local_capacity_shape")
    if (len(logical) < 2 or len(logical) != len(capacity)
            or (logical[0].maximum, *(axis.value for axis in logical[1:])) != capacity
            or abi["scalar_dtype"] != dtype or int(abi.get("scalar_lane_count", 1)) != 1
            or tuple(abi["scalar_storage_strides"]) != tuple(prod(capacity[i + 1:]) for i in range(len(capacity)))
            or tuple(abi["storage_coordinate_expressions"]) != tuple(f"local_coord_{i}" for i in range(len(capacity)))):
        raise CodegenError("A complete dense scalar token buffer is required.")
    rows = logical[0].fixed_value if logical[0].is_fixed else emit_active_extent(abi, 0)
    return (rows, *capacity[1:])


def dense_row_abi(abi, dtype):
    shape = _static_shape(abi, "logical_shape")
    if (len(shape) != 2 or _static_shape(abi, "local_capacity_shape") != shape
            or abi["scalar_dtype"] != dtype or int(abi.get("scalar_lane_count", 1)) != 1
            or tuple(abi["scalar_storage_strides"]) != (shape[1], 1)):
        raise CodegenError("A dense scalar row ABI is required.")
    return shape


def verify_q8_planes(binding, k):
    """Interleaved int32 words followed by interleaved FP16 scales."""
    abi = binding["abi"]
    from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
    from flagmega.ir.types.dim_expr import is_bounded_rows

    rows, _ = _logical_dimensions(abi)
    if (not is_bounded_rows(rows, max_rows=MAX_SMALL_T)
            or dense_token_abi(abi, "uint8")[1:] != (k // 32 * 36,)
            or abi["alignment_bytes"] % 16 or abi["pool_byte_offset"] % 16):
        raise CodegenError("Small-token Q8_1 requires a dense, 16-byte aligned packed buffer.")
    pointer = _pointer(binding)
    return {
        "q8_words": f"({pointer}).to(tl.pointer_type(tl.int32))",
        "q8_scales": f"(({pointer}) + {(-(-rows.maximum // 8) * 8) * k}).to(tl.pointer_type(tl.float16))",
    }


def verify_split_outputs(raw, width, *, row_axis=None):
    """Bind direct writes to dense scalar or vector column slices."""
    result = []
    for index, (start, end) in enumerate(raw["parameters"].get("verify_output_splits", ())):
        binding = _buffer(raw, "outputs", f"result_{index}")
        abi = binding["abi"]
        row_dim, col_dim = _logical_dimensions(abi)
        rows, cols = row_dim.maximum, col_dim.fixed_value
        lanes = abi["scalar_lane_count"]
        row_matches = row_dim.value == 8 if row_axis is None else row_dim == row_axis
        if (not 0 <= start < end <= width or not row_matches or cols * lanes != end - start
                or _static_shape(abi, "local_capacity_shape") != (rows, cols)
                or tuple(abi["scalar_storage_strides"]) != (end - start, lanes)
                or tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")):
            raise CodegenError("Projection splits require complete dense column ranges.")
        result.append((_pointer(binding), start, end))
    return result


_FAMILY_ENCODERS = {}
_LOCAL_FAMILY_ENCODERS = {}


def register_family_encoder(family, encoder, *, schema, validate_raw):
    """Register a local typed operand encoder before package description.

    ``validate_raw(raw)`` checks the local semantic/physical ABI and raises on
    failure. ``encoder(raw)`` returns JSON fields including ``schema`` equal
    to the registered version. Scheduling and call identity stay compiler-owned.
    Re-registering the identical registration is harmless; replacement is not.
    """
    if (not isinstance(family, str) or not family.isidentifier() or
            not isinstance(schema, str) or '/' not in schema or
            not callable(encoder) or not callable(validate_raw)):
        raise CodegenError('Invalid versioned family encoder registration.')
    identity = (encoder, schema, validate_raw)
    previous = _LOCAL_FAMILY_ENCODERS.get(family)
    if previous == identity:
        return
    if family in _FAMILY_ENCODERS:
        raise CodegenError(f'Family encoder {family!r} already registered.')

    _LOCAL_FAMILY_ENCODERS[family] = identity
    _FAMILY_ENCODERS[family] = _checked_encoder(family, encoder, schema, validate_raw)
