# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend ABI conventions.

Ascend Triton entry points take one pointer formal per physical buffer rather
than a pooled base plus displacement. C220 cannot recover the base address of a
dynamically rebased byte pool for a wide view, so the pooled convention is not
expressible there. This is a C220 property: a future Ascend architecture able to
recover that base must not inherit this constant.

The convention is declared here, once per platform, so another Ascend model
inherits it without restating it.
"""

POOL_FUNCTION_ARGUMENTS = False

__all__ = ["POOL_FUNCTION_ARGUMENTS"]
