# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ListenAI source-root policy and runtime materialization.

Generated source passes one pointer formal per buffer instead of the pooled
base-plus-displacement convention, so this platform opts out of the pooled
default.
"""

from flagmega.abi.platforms.listenai.typed_pool_views import collect_source_roots, materialize_source_roots

POOL_FUNCTION_ARGUMENTS = False

__all__ = ["POOL_FUNCTION_ARGUMENTS", "collect_source_roots", "materialize_source_roots"]
