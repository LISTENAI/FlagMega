# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Iluvatar BI-V150 machine policy."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.ir import Placement
from flagmega.targets.core.geometry import FttGeometryMachine
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.iluvatar.capability import IluvatarBiV150Capability


@dataclass(frozen=True)
class IluvatarTargetConfig:
    """QKV implementation geometry and preference for one BI-V150 compile."""

    qkv_pipeline_stages: int = 2
    qkv_block_n: int = 32
    enable_qkv_pipeline: bool = False

    def __post_init__(self) -> None:
        if type(self.qkv_pipeline_stages) is not int or self.qkv_pipeline_stages not in {2, 4}:
            raise ValueError(
                "FLAGMEGA_QKV_PIPELINE_STAGES must be 2 or 4; "
                "COREX shared layouts require a power-of-two stage extent"
            )
        if type(self.qkv_block_n) is not int or self.qkv_block_n not in {16, 32, 64}:
            raise ValueError("FLAGMEGA_QKV_BLOCK_N must be 16, 32, or 64")
        if type(self.enable_qkv_pipeline) is not bool:
            raise ValueError("IluvatarTargetConfig.enable_qkv_pipeline must be a bool")

    @classmethod
    def from_env_or_defaults(cls, env: Mapping[str, str] | None = None) -> IluvatarTargetConfig:
        source = os.environ if env is None else env
        return cls(
            qkv_pipeline_stages=int(source.get("FLAGMEGA_QKV_PIPELINE_STAGES", "2")),
            qkv_block_n=int(source.get("FLAGMEGA_QKV_BLOCK_N", "32")),
            enable_qkv_pipeline=source.get("FLAGMEGA_QKV_PIPELINE") == "1",
        )


def bi_v150_cost_model():
    """BI-V150 distributed operation cost shared by the Iluvatar and CPU machines.

    The identity ``iluvatar.bi-v150-target-op-cost/v1`` is pinned into proposal
    metadata by tests/passes/auto_distributed/test_pass_materialization.py, so
    the numbers and identity stay verbatim until a versioned migration.
    """
    from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
    return DistributedOperationCostModel(
        block_local_read_bytes_per_cycle=512,
        block_local_write_bytes_per_cycle=512,
        block_local_latency_cycles=20,
        elementwise_elements_per_cycle=64,
        simt_fma_per_cycle=64,
        tensor_core_mac_per_cycle=512,
        dp4a_mac_per_cycle=256,
        inter_chip_read_bytes_per_cycle=64,
        inter_chip_write_bytes_per_cycle=64,
        inter_chip_collective_latency_cycles=12000,
        chip_global_read_bytes_per_cycle=512,
        chip_global_write_bytes_per_cycle=512,
        chip_global_latency_cycles=300,
        block_synchronization_cycles=25,
        grid_synchronization_cycles=2200,
        identity="iluvatar.bi-v150-target-op-cost/v1",
    )


class IluvatarBiV150Machine(FttGeometryMachine):
    """Physical services shared with Triton templates, tuned for one BI-V150."""

    capability_type = IluvatarBiV150Capability
    name = "iluvatar-bi-v150"
    policy_version = "iluvatar-bi-v150-machine/v1"
    codegen_platform = "iluvatar"
    codegen_architecture = "bi_v150"

    def __init__(
        self, capability: IluvatarBiV150Capability | None = None, *,
        config: IluvatarTargetConfig | None = None, implementation_model=None,
    ):
        self.config = config or IluvatarTargetConfig()
        self.capability = capability or self.capability_type()
        if implementation_model is not None:
            from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def triton_implementation_model(self, supplied=None):
        from flagmega.targets.iluvatar.bi_v150.target import iluvatar_triton_implementation_model

        # A caller-supplied model takes precedence over the machine and platform defaults.
        return (
            supplied
            or self._implementation_model
            or iluvatar_triton_implementation_model(config=self.config)
        )

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(Placement((4, 4), "yx", "bb"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def distributed_operation_cost_model(self):
        return bi_v150_cost_model()

    def memory_synchronization_protocol(self, module):
        # BI-V150 owns no cooperative-grid protocol. The SM90 guard used to
        # return None for every non-nvidia platform; declared here so the foreign
        # machine keeps that no-protocol contract without inheriting NVIDIA.
        return None
