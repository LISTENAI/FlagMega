# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR100 target using the shared CoreX kernel implementations."""

from flagmega.targets.iluvatar.bi_v150.target import IluvatarBiV150Target
from flagmega.targets.iluvatar.capability import IluvatarBiV150Capability
from flagmega.targets.iluvatar.machine import IluvatarBiV150Machine


class IluvatarMr100Capability(IluvatarBiV150Capability):
    schema = "flagmega.iluvatar-mr100-capability/v1"


class IluvatarMr100Machine(IluvatarBiV150Machine):
    capability_type = IluvatarMr100Capability
    name = "iluvatar-mr100"
    policy_version = "iluvatar-mr100-machine/v1"


class IluvatarMr100Target(IluvatarBiV150Target):
    machine_type = IluvatarMr100Machine
    name = "iluvatar-mr100"
    policy_version = "pyftt-iluvatar-mr100/v1"
