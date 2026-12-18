# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD per-block pool frames are not spaced by a multiple of 4 KiB."""

from types import SimpleNamespace

import pytest

from flagmega.abi.memory.pool_abi import AMD_BLOCK_SCOPE_STRIDE_PAD_BYTES, block_scope_stride
from flagmega.ir import MemorySharingScope


def _module(platform):
    return SimpleNamespace(metadata={"codegen_template_target": {"platform": platform, "architecture": "x"}})


@pytest.mark.parametrize("nbytes", [4096, 12288, 1 << 20])
def test_amd_pads_page_multiple_block_frames(nbytes):
    stride = block_scope_stride(_module("amd"), MemorySharingScope.BLOCK, nbytes)
    assert stride == nbytes + AMD_BLOCK_SCOPE_STRIDE_PAD_BYTES
    assert stride % 4096 and stride % 256 == 0


@pytest.mark.parametrize("module,scope,nbytes", [
    (_module("amd"), MemorySharingScope.BLOCK, 24832),  # already off the 4 KiB grid
    (_module("amd"), MemorySharingScope.BLOCK, 0),  # empty frames share one base
    (_module("amd"), MemorySharingScope.CHIP, 12288),
    (_module("nvidia"), MemorySharingScope.BLOCK, 12288),
    (SimpleNamespace(metadata={}), MemorySharingScope.BLOCK, 12288),
])
def test_other_frames_keep_their_size(module, scope, nbytes):
    assert block_scope_stride(module, scope, nbytes) == nbytes
