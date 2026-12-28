# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend ABI conventions.

Ascend C220 Triton entry points use one pointer formal per physical buffer
rather than a pooled base plus displacement. The architecture policy keeps
future Ascend architectures on the pooled convention unless they opt into the
same restriction.
"""

POOL_FUNCTION_ARGUMENTS = False


def pool_function_arguments_for_architecture(architecture: object) -> bool:
    """C220 cannot recover the rebased byte-pool base used by wide views.

    A missing or empty architecture is not evidence that pooling works, so it
    keeps the platform default rather than being read as a non-C220 variant.
    """
    if not isinstance(architecture, str) or not architecture:
        return POOL_FUNCTION_ARGUMENTS
    return architecture != "c220"


__all__ = ["POOL_FUNCTION_ARGUMENTS", "pool_function_arguments_for_architecture"]
