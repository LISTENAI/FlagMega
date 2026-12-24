# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.catalogs.platforms.listenai.nebula import (
    listenai_triton_implementation_model,
)
from flagmega.targets.listenai.nebula.capability import ListenAINebulaCapability


def test_listenai_catalog_has_single_core_qkv_rope_implementation():
    model = listenai_triton_implementation_model(ListenAINebulaCapability())
    candidates = model.find("qkv_rope_with_cache", mode="decode")

    assert tuple(item.id for item in candidates) == (
        "tir.qkv_rope_with_cache.listenai_single_core",
    )
    assert not candidates[0].requires
