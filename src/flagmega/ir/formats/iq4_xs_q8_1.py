# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned descriptors for IQ4/Q8 graph contracts."""

SCHEMA = 'flagmega.iq4-q8-graph/r003-v2'
PLAN = 'eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4'
NUMERICAL_PROFILE = 'H003-N-v2'
NUM = '2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1'
INTERFACE = 'K4L32-Q8_1-DP4A/r003-v2'
ABI = 'Q8_1-bytes36-le/v1'
OPS = {'math.q8_1_prepare': 'q8_1_prepare', 'math.iq4_xs_q8_1_matmul': 'iq4_q8_projection',
       'nn.iq4_xs_q8_1_glu': 'iq4_q8_glu', 'nn.iq4_xs_q8_1_interleaved_projection': 'iq4_q8_interleaved'}
