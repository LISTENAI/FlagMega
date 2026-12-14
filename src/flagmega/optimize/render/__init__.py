# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Maintained SVG renderers for optimization figures.

``workspace`` draws graph timelines, operator and backend bars, and revision
history; ``swimlane`` draws per-kernel interval lanes.  Both validate their
input before drawing, so a figure cannot show a value without a reason or a
measurement id.
"""
