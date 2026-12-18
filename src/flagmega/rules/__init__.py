# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local, stateless FlagMega rewrite rules."""

from flagmega.ir.fusion.model import register_fusion_rewriter
from flagmega.rules.core import (
    RewriteEffectPolicy,
    RewriteRedirect,
    RewriteResult,
    RewriteRule,
    RuleRegistry,
)
from flagmega.rules.fusion_rewrite import rewrite_fusion
from flagmega.rules.rewriter import DataflowRewriter

register_fusion_rewriter(rewrite_fusion)

__all__ = [
    "DataflowRewriter",
    "RewriteEffectPolicy",
    "RewriteRedirect",
    "RewriteResult",
    "RewriteRule",
    "RuleRegistry",
]
