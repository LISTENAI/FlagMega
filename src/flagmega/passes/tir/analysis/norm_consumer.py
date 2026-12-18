# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legality analysis for RMSNorm apply into consumer-local staging."""

from flagmega.ir.fusion.norm_consumer import NormConsumerMatch as NormConsumerMatch
from flagmega.ir.fusion.norm_consumer import _constant_splat_value as _constant_splat_value
from flagmega.ir.fusion.norm_consumer import _rms_contract as _rms_contract
from flagmega.ir.fusion.norm_consumer import find_norm_consumer_matches as find_norm_consumer_matches
