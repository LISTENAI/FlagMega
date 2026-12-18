# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recurrent state containers and constructors for runtime entry interfaces."""

from dataclasses import dataclass

from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig as GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.kda import KdaStateConfig as KdaStateConfig
from flagmega.runtime.states.gdn import create_gdn_state as create_gdn_state
from flagmega.runtime.states.kda import KdaState as KdaState
from flagmega.runtime.states.kda import create_kda_state as create_kda_state


@dataclass
class GatedDeltaNetState:
    convolution: object
    recurrent: object
