# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CANN intrinsics used by the Ascend Triton kernels."""

try:
    from triton.language.extra.cann import extension
except ModuleNotFoundError as error:
    if error.name not in {"triton.language.extra.cann", "triton.language.extra.cann.extension"}:
        raise
    extension = None

extract_slice = extension.extract_slice if extension is not None else None
