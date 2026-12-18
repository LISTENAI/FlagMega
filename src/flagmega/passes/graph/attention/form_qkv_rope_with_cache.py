# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point; formation is a local dataflow rule."""

from flagmega.passes.core.rewriter import DataflowPass
from flagmega.rules.neutral.fusion.form_qkv_rope_with_cache import form_qkv_rope_with_cache_rule


def form_qkv_rope_with_cache(module):
    return DataflowPass("FormQKVRoPEWithCache", (form_qkv_rope_with_cache_rule(),)).run(module)
