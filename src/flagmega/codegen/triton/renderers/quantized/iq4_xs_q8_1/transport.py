# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Typed configuration and descriptors for the IQ4/Q8 transport variants."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace

from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import ROW_PROTOCOL_SM_COUNT, TransportRowLaunchRecipe
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import persistent as persistent
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import pipeline as prior
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type
from flagmega.ir.tir import (
    TIRSharedWorkspaceDescriptor,
    TIRTransferPipelineChannel,
    TIRTransferPipelineContract,
)

TRANSPORT_CONFIG_KEY = "transport_config"


@dataclass(frozen=True)
class Iq4TransportConfig:
    """Transport geometry, staging options and diagnostics for one render."""

    no_shared: bool = False
    bounded_prefetch: int = 0
    prefetch_window: int = 4
    padding_prefetch: int = 0
    down: bool = False
    producer_pipeline: str = "serial"
    reserve_depth: int = 0
    cp_group_per_stage: int = 0
    payload_observe: int = 0
    issue_credits: int = 0
    single_epoch: int = 0
    cp_commit_group: int = 1
    cp_merged_tail: int = 0
    cp_aligned_carrier: int = 0
    cp_cache: str = ".cg"
    cp_phase_align: int = 0
    producer_registers: int = 32
    prefetch_depth: int = 0
    reg_budget: int = 104
    stage: int = 1
    grid: int = 36
    capacity: int | None = None
    batch_g: int = 1
    single: int = 0
    packet_mode: str = "original"
    consumer_mode: str = "normal"
    no_output: int = 0
    producer_warps: int = 1
    rows_per_tx: int = 1
    transport_kind: str = "tma"
    g4_recycle: int = 0
    occupancy_ptx_options: str = "--minnctapersm=1"
    no_shared_trace: bool = False

    def __post_init__(self) -> None:
        if self.capacity is None:
            capacity = {36: 17, 72: 8, 144: 4, 216: 2, 288: 1}.get(self.grid, 2)
            object.__setattr__(self, "capacity", capacity)
        for name, value, allowed in (
            ("PREFETCH_WINDOW", self.prefetch_window, (0, 1, 2, 4, 8, 16)),
            ("PRODUCER_PIPELINE", self.producer_pipeline, ("serial", "prime", "batch")),
            ("RESERVE_DEPTH", self.reserve_depth, (0, 1, 2, 3)),
            ("CP_GROUP_PER_STAGE", self.cp_group_per_stage, (0, 1)),
            ("PAYLOAD_OBSERVE", self.payload_observe, (0, 1)),
            ("ISSUE_CREDITS", self.issue_credits, (0, 1, 2, 4)),
            ("SINGLE_EPOCH", self.single_epoch, (0, 1)),
            ("CP_COMMIT_GROUP", self.cp_commit_group, (0, 1)),
            ("CP_MERGED_TAIL", self.cp_merged_tail, (0, 1)),
            ("CP_ALIGNED_CARRIER", self.cp_aligned_carrier, (0, 1)),
            ("CP_CACHE", self.cp_cache, (".cg", ".ca")),
            ("CP_PHASE_ALIGN", self.cp_phase_align, (0, 1)),
            ("PRODUCER_REGISTERS", self.producer_registers, (32, 64, 128, 192, 256)),
            ("PREFETCH_DEPTH", self.prefetch_depth, (0, 1, 2, 4, 8)),
            ("TRANSPORT_MAXNREG", self.reg_budget, (40, 48, 56, 64, 104, 128, 160, 192, 256)),
            ("TRANSPORT_STAGE", self.stage, (1, 2, 3)),
            ("WARP_GRID", self.grid, (
                544, 272, 136, 68, 36, 72, 108, 144, 180, 216, 252, 288, 324, 432,
                864, 1728, 2176, 3456, 4352, 8640, 8704, 17408,
            )),
            ("WARP_CAPACITY", self.capacity, (1, 2, 3, 4, 8, 16, 17)),
            ("BARRIER_BATCH_G", self.batch_g, (1, 2, 4, 8)),
            ("CONSUMER_MODE", self.consumer_mode, ("normal", "load_only", "early_release")),
            ("PRODUCER_WARPS", self.producer_warps, (1, 2)),
            ("ROWS_PER_TX", self.rows_per_tx, (1, 2, 4, 8)),
            ("TRANSPORT_KIND", self.transport_kind, (
                "tma", "cp_async", "cp_mbarrier", "vector", "vector_direct", "vector_chunk",
                "vector_named", "cp_named", "global_named", "global_idle",
            )),
        ):
            if value not in allowed:
                raise CodegenError(f"{name} must be one of {allowed!r}, got {value!r}.")
        if self.stage == 3 and self.single != 1:
            raise CodegenError("Transport t3 requires a whole-row carrier (ADDRESS_SINGLE=1).")
        if self.no_output and self.consumer_mode != "load_only":
            raise CodegenError("DIAGNOSTIC_NO_OUTPUT requires CONSUMER_MODE=load_only.")

    @classmethod
    def from_env_or_defaults(cls, env: Mapping[str, str] | None = None) -> Iq4TransportConfig:
        source = os.environ if env is None else env

        def int_env(name: str, default: int) -> int:
            raw = source.get(name)
            if raw is None:
                return default
            try:
                return int(raw)
            except ValueError as error:
                raise CodegenError(f"{name} must be an integer.") from error

        return cls(
            no_shared=source.get("NO_SHARED_STAGING") == "1",
            bounded_prefetch=int_env("BOUNDED_PREFETCH", 0),
            prefetch_window=int_env("PREFETCH_WINDOW", 4),
            padding_prefetch=int_env("PADDING_PREFETCH", 0),
            down=source.get("CROSS_SHAPE_DOWN") == "1",
            producer_pipeline=source.get("PRODUCER_PIPELINE", "serial"),
            reserve_depth=int_env("RESERVE_DEPTH", 0),
            cp_group_per_stage=int_env("CP_GROUP_PER_STAGE", 0),
            payload_observe=int_env("PAYLOAD_OBSERVE", 0),
            issue_credits=int_env("ISSUE_CREDITS", 0),
            single_epoch=int_env("SINGLE_EPOCH", 0),
            cp_commit_group=int_env("CP_COMMIT_GROUP", 1),
            cp_merged_tail=int_env("CP_MERGED_TAIL", 0),
            cp_aligned_carrier=int_env("CP_ALIGNED_CARRIER", 0),
            cp_cache=source.get("CP_CACHE", ".cg"),
            cp_phase_align=int_env("CP_PHASE_ALIGN", 0),
            producer_registers=int_env("PRODUCER_REGISTERS", 32),
            prefetch_depth=int_env("PREFETCH_DEPTH", 0),
            reg_budget=int_env("TRANSPORT_MAXNREG", 104),
            stage=int_env("TRANSPORT_STAGE", 1),
            grid=int_env("WARP_GRID", 36),
            capacity=int_env("WARP_CAPACITY", 0) if "WARP_CAPACITY" in source else None,
            batch_g=int_env("BARRIER_BATCH_G", 1),
            single=int_env("ADDRESS_SINGLE", 0),
            packet_mode=source.get("PACKET_MODE", "original"),
            consumer_mode=source.get("CONSUMER_MODE", "normal"),
            no_output=int_env("DIAGNOSTIC_NO_OUTPUT", 0),
            producer_warps=int_env("PRODUCER_WARPS", 1),
            rows_per_tx=int_env("ROWS_PER_TX", 1),
            transport_kind=source.get("TRANSPORT_KIND", "tma"),
            g4_recycle=int_env("G4_RECYCLE", 0),
            occupancy_ptx_options=source.get("OCCUPANCY_PTX_OPTIONS", "--minnctapersm=1"),
            no_shared_trace=source.get("NO_SHARED_TRACE") == "1",
        )

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> Iq4TransportConfig:
        if not isinstance(data, Mapping) or data.keys() != {item.name for item in fields(cls)}:
            raise CodegenError("Invalid IQ4 transport configuration.")
        for item in fields(cls):
            expected_type = int if item.name == "capacity" else type(item.default)
            if type(data[item.name]) is not expected_type:
                raise CodegenError(f"Invalid IQ4 transport configuration field {item.name}.")
        return cls(**data)

    @property
    def n(self) -> int:
        return 5120 if self.down else 17408

    @property
    def k(self) -> int:
        return 17408 if self.down else 5120

    @property
    def family(self) -> str:
        return "iq4_q8_projection" if self.down else "iq4_q8_glu"

    @property
    def row_bytes(self) -> int:
        return 136 * (self.k // 256)

    @property
    def row_vectors(self) -> int:
        return self.row_bytes // 16

    @property
    def carrier_vectors(self) -> int:
        return (self.row_vectors + 6 + 15) // 16 * 16

    @property
    def variant(self) -> str:
        return f"r006_glu_transport_t{self.stage}"

    @property
    def schema(self) -> str:
        return f"flagmega.iq4-q8-transport-fix/t{self.stage}"

    @property
    def recipe(self) -> TransportRowLaunchRecipe:
        return TransportRowLaunchRecipe(
            self.n, 1, "persistent", self.grid, (self.grid + ROW_PROTOCOL_SM_COUNT - 1) // ROW_PROTOCOL_SM_COUNT,
            capacity=self.capacity, whole_row=self.stage >= 2,
        )

    @property
    def abi(self) -> str:
        if self.no_shared:
            return "H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2"
        if self.transport_kind in ("vector_named", "cp_named", "global_named"):
            return "H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160"
        if self.padding_prefetch and self.bounded_prefetch:
            return "H003ConsumerPartial-f32-3x32/bar3-count128/v10-bounded-prefetch"
        if self.padding_prefetch:
            return "H003ConsumerPartial-f32-3x32/bar3-count128/v8-padding-prefetch"
        if self.producer_warps == 1:
            return persistent.ABI
        return "H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent"

    @property
    def segments(self) -> tuple[int, ...]:
        if self.stage == 1:
            return (256,)
        return (self.carrier_vectors,) if self.single else (128, 32, 8, 8)


def _pipeline_parameters(config: Iq4TransportConfig) -> dict[str, object]:
    return {
        "cp_phase_alignment": bool(config.cp_phase_align),
        "cp_cache_modifier": config.cp_cache,
        "cp_aligned_carrier": bool(config.cp_aligned_carrier),
        "cp_merged_tail": bool(config.cp_merged_tail),
        "cp_commit_group": bool(config.cp_commit_group),
        "single_epoch": bool(config.single_epoch),
        "issue_credits": config.issue_credits,
        "payload_observe": bool(config.payload_observe),
        "bounded_prefetch": bool(config.bounded_prefetch),
        "prefetch_window": config.prefetch_window,
        "padding_prefetch": bool(config.padding_prefetch),
        "producer_pipeline": config.producer_pipeline,
        "reserve_depth": config.reserve_depth,
        "cp_group_per_stage": bool(config.cp_group_per_stage),
    }


def parameters(family, *, config: Iq4TransportConfig | None = None):
    active = Iq4TransportConfig.from_env_or_defaults() if config is None else config
    if family != active.family:
        raise CodegenError("transport fix qualifies only GLU")
    params = {
        **prior.parameters(family),
        TRANSPORT_CONFIG_KEY: asdict(active),
        "num_stages": active.capacity,
        "producer_registers": active.producer_registers,
        "maxnreg": active.reg_budget,
        "consumer_barrier_abi": active.abi,
        "transfer_schema": active.schema,
        "no_shared_staging": active.no_shared,
        "transfer_block_shape": [1, active.segments[0], 16],
    }
    if active.no_output:
        params["diagnostic_no_output"] = True
    if active.producer_warps != 1:
        params["producer_warps"] = active.producer_warps
    if active.rows_per_tx != 1:
        params["rows_per_transaction"] = active.rows_per_tx
    if active.consumer_mode != "normal":
        params["consumer_mode"] = active.consumer_mode
    if active.transport_kind != "tma":
        params["transport_kind"] = active.transport_kind
    if active.g4_recycle:
        params["g4_recycle"] = active.g4_recycle
    params.update(
        packet_mode=active.packet_mode,
        transport_segments=list(active.segments),
        transport_whole_row=active.stage >= 2,
        **_pipeline_parameters(active),
        persistent_row_protocol=active.recipe.to_data(),
    )
    if active.batch_g > 1:
        params.update(
            barrier_batch_g=active.batch_g,
            batch_partial_floats=256 * active.batch_g,
            batch_partial_storage="u64-p-u-bitpack",
        )
    return params


def implementations(*, config: Iq4TransportConfig | None = None):
    active = Iq4TransportConfig.from_env_or_defaults() if config is None else config
    capacity = active.capacity
    if active.producer_pipeline != "serial" and (
        not active.single_epoch or not active.cp_aligned_carrier or active.issue_credits
    ):
        raise CodegenError("producer reservation window requires the qualified paired epoch")
    if active.reserve_depth > capacity:
        raise CodegenError("reservation depth exceeds capacity")
    if active.single_epoch and (
        active.transport_kind != "cp_mbarrier" or not active.cp_aligned_carrier or active.producer_warps != 1
    ):
        raise CodegenError("single epoch requires the qualified one-producer aligned gate/up carrier")
    if active.issue_credits and (not active.single_epoch or active.issue_credits > capacity):
        raise CodegenError("issuance credits require a single epoch and cannot exceed capacity")
    if active.payload_observe and not active.single_epoch:
        raise CodegenError("stage completion observations require the paired epoch")
    if active.cp_aligned_carrier and not active.cp_phase_align:
        raise CodegenError("aligned carrier requires the phase-preserving reader view")
    if active.cp_phase_align and (active.transport_kind != "cp_mbarrier" or active.grid % 4):
        raise CodegenError("cp.async phase alignment requires whole single rows and a grid divisible by four")

    segments = active.segments
    spaces = tuple(
        TIRSharedWorkspaceDescriptor(
            f"{bank}_s{index}",
            tensor_type("uint8", (capacity, active.rows_per_tx, 32 if active.down and bank == "up" else width, 16)),
            128, matrix_compatible=True,
        )
        for bank in ("gate", "up") for index, width in enumerate(segments)
    )
    count = len(segments)
    channels = (
        TIRTransferPipelineChannel("gate", (1,), tuple(range(count)), 16),
        TIRTransferPipelineChannel("up", (1 if active.down else 3,), tuple(range(count, 2 * count)), 16),
    )
    return tuple(
        replace(
            implementation, id=f"tir.{active.family}.{active.variant}", variant=active.variant,
            parameters=parameters(implementation.family, config=active),
            shared_workspaces=spaces,
            transfer_pipeline=TIRTransferPipelineContract(channels, capacity=capacity),
            contract={**implementation.contract, "mapping_identity": active.variant,
                      "row_epoch_recipe": active.recipe.to_data()},
        )
        for implementation in prior.implementations() if implementation.family == active.family
    )


def _config_for_raw(raw, config: Iq4TransportConfig | None) -> Iq4TransportConfig:
    params = raw["parameters"]
    if TRANSPORT_CONFIG_KEY in params:
        recorded = Iq4TransportConfig.from_data(params[TRANSPORT_CONFIG_KEY])
        if config is not None and config != recorded:
            raise CodegenError("Explicit IQ4 transport configuration differs from the candidate.")
        return recorded
    return Iq4TransportConfig.from_env_or_defaults() if config is None else config


def validate_raw(raw, *, config: Iq4TransportConfig | None = None):
    _validate_raw(raw, _config_for_raw(raw, config))


def _validate_raw(raw, active: Iq4TransportConfig):
    if raw["variant"] != active.variant or raw["family"] != active.family:
        raise CodegenError("wrong transport subject")
    if (raw["semantic_attrs"]["logical_n"], raw["semantic_attrs"]["logical_k"]) != (active.n, active.k):
        raise CodegenError("wrong transport shape")
    if active.stage == 3:
        q8 = accepted._bindings(raw, "inputs", "q8")[0]
        if accepted._shape(q8["abi"], "logical_shape")[0] != 1:
            raise CodegenError("Transport t3 requires one token row.")
    defaults = {
        "no_shared_staging": False, "packet_mode": "original", "cp_phase_alignment": False,
        "cp_aligned_carrier": False, "cp_merged_tail": False, "single_epoch": False,
        "payload_observe": False, "producer_pipeline": "serial", "cp_group_per_stage": False,
        "issue_credits": 0, "reserve_depth": 0, "cp_commit_group": True, "cp_cache_modifier": ".cg",
    }
    expected_params = parameters(raw["family"], config=active)
    # The serialized configuration is verified when resolving it above.
    del expected_params[TRANSPORT_CONFIG_KEY]
    for key, expected in expected_params.items():
        actual = raw["parameters"].get(key, defaults.get(key))
        if accepted._canonical(actual) != accepted._canonical(expected):
            raise CodegenError("transport parameter mismatch " + key)
    if accepted._canonical(raw["parameters"].get("task_mapping")) != accepted._canonical(active.recipe.to_data()):
        raise CodegenError("transport mapping mismatch")
    accepted.validate_raw({
        **raw, "variant": accepted.VARIANT, "parameters": accepted.implementation_parameters(raw["family"]),
    })
    implementation = implementations(config=active)[0]
    pipeline = implementation.transfer_pipeline
    exported = dict(
        capacity=pipeline.capacity, producer_read_argument_indices=pipeline.producer_read_argument_indices,
        consumer_shared_workspace_indices=pipeline.consumer_shared_workspace_indices, auxiliary_consumer=None,
        channels=tuple(dict(
            name=channel.name, source_argument_indices=channel.source_argument_indices,
            shared_workspace_indices=channel.shared_workspace_indices,
            source_alignment_bytes=channel.source_alignment_bytes,
        ) for channel in pipeline.channels),
    )
    if accepted._canonical(raw["transfer_pipeline"]) != accepted._canonical(exported):
        raise CodegenError("transport contract mismatch")
    if len(raw["shared_workspaces"]) != len(implementation.shared_workspaces):
        raise CodegenError("transport workspace count")
    for actual, expected in zip(raw["shared_workspaces"], implementation.shared_workspaces, strict=True):
        if (tuple(actual["shape"]) != tuple(dim.fixed_value for dim in expected.type.shape)
                or actual["dtype"] != "uint8" or not actual["matrix_compatible"]):
            raise CodegenError("transport staging ABI " + repr((actual, expected.type.shape)))


def materialize(raw, *, config: Iq4TransportConfig | None = None):
    active = _config_for_raw(raw, config)
    _validate_raw(raw, active)
    result = accepted.materialize({
        **raw, "variant": accepted.VARIANT, "parameters": accepted.implementation_parameters(raw["family"]),
    })
    requests = []
    banks = (("gate", "weight"),) if active.down else (("gate", "gate_weight"), ("up", "up_weight"))
    for bank, name in banks:
        binding = accepted._bindings(raw, "inputs", name)[0]
        for index, width in enumerate(active.segments):
            requests.append(dict(
                parameter=f"{bank}_map{index}", source=binding["runtime_argument"], kind="single",
                offset_bytes=binding["abi"]["pool_byte_offset"], dtype="uint8",
                shape=(active.n, active.row_vectors, 16), strides=(active.row_bytes, 16, 1),
                block_shape=(active.rows_per_tx, active.row_vectors if active.single else width, 16),
                source_shape_axes=((), (), ()), padding="zero",
            ))
    # Down uses cp.async with ordinary pointers and consumes no tensor map.
    if active.no_shared or active.down:
        requests.clear()
    return {
        **result,
        "schema": active.schema,
        "jit_module": "",
        "jit_entry": "",
        "grid": [active.grid, 1, 1],
        "program_kind": "persistent",
        "pipeline_contract": dict(raw["transfer_pipeline"]),
        "shared_workspaces": tuple(raw["shared_workspaces"]),
        "compile_options": {
            **result["compile_options"], "maxnreg": active.reg_budget, "consumer_barrier_abi": active.abi,
            "ptx_options": active.occupancy_ptx_options,
        },
        "num_stages": active.capacity,
        "producer_warps": active.producer_warps,
        "producer_registers": active.producer_registers,
        "host_tensor_descriptor_requests": tuple(requests),
        "transport_descriptors": tuple(request["parameter"] for request in requests),
        "transport_segments": active.segments,
        "transport_whole_row": active.stage >= 2,
        **_pipeline_parameters(active),
        "transport_n": active.n,
        "transport_k": active.k,
        "no_shared_trace": active.no_shared_trace,
        "cross_table_base": 0,
        "cross_trace": False,
        "cross_trace_diagnostics": False,
        "cross_lookahead_rows": 0,
        "no_shared_staging": active.no_shared,
        "transport_mode": 0 if active.down else 1,
        "cross_shape_down": active.down,
        "transport_row_bytes": active.row_bytes,
        "transport_row_vectors": active.row_vectors,
        "transport_carrier_vectors": active.carrier_vectors,
        "transport_copy_tiles": (
            ((0, 256), (256, 256), (512, 64), (576, 8)) if active.down
            else ((0, 128), (128, 32), (160, 8), (168, 8))
        ),
        "pipeline_commits_per_invocation": 1 if active.stage >= 2 else 2,
        "persistent_row_recipe": active.recipe.to_data(),
        "barrier_batch_g": active.batch_g,
        "address_single": active.single,
        "prefetch_depth": active.prefetch_depth,
        "packet_mode": active.packet_mode,
        "consumer_mode": active.consumer_mode,
        "rows_per_transaction": active.rows_per_tx,
        "diagnostic_no_output": bool(active.no_output),
        "transport_kind": active.transport_kind,
        "g4_recycle": active.g4_recycle,
    }
