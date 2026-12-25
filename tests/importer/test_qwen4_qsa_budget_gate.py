# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 KV capacity is hard-capped by the checkpoint's QSA indexer budget.

The compiled attention is dense over the paged KV cache, while the model's QSA
semantics attend only to the indexer's top-k selected keys. A KV capacity beyond
indexer_top_k would silently run dense attention where the model specifies sparse
selection, so the importer refuses it; checkpoints without an indexer budget keep
the prior unconstrained behavior. The gate reads the parsed config, so it applies
to every checkpoint source (the native GGUF descriptor already carries
attention.indexer.top_k into text_config.indexer_top_k).
"""

import pytest

from flagmega.errors import ImporterError
from flagmega.importer.models.qwen4.config import Qwen4Config
from flagmega.importer.models.qwen4.gguf import Qwen4GgufImporter
from tests.importer.test_qwen4_ple_table_input import _ShapeCheckpoint, _text_config


def _budget_checkpoint(indexer_top_k):
    checkpoint = _ShapeCheckpoint()
    checkpoint.config["text_config"]["indexer_top_k"] = indexer_top_k
    return checkpoint


def test_default_geometry_exceeds_the_indexer_budget():
    # indexer_top_k=8 as in the integration fixture; the default 256 x 16 = 4096 KV cells must be refused.
    with pytest.raises(ImporterError, match="indexer_top_k"):
        Qwen4GgufImporter(_budget_checkpoint(8))


def test_geometry_within_the_budget_is_accepted():
    importer = Qwen4GgufImporter(_budget_checkpoint(8), block_size=8, num_blocks=1)
    assert importer.config.indexer_top_k == 8


def test_capacity_equal_to_the_budget_is_accepted():
    importer = Qwen4GgufImporter(_budget_checkpoint(8), block_size=4, num_blocks=2)
    assert importer.config.indexer_top_k == 8


def test_real_checkpoint_budget_accepts_the_build_chain_default():
    # Qwen4-35B-A3B ships indexer_top_k=2048; the build chain's default 2048 x 1 fits exactly.
    importer = Qwen4GgufImporter(_budget_checkpoint(2048), block_size=2048, num_blocks=1)
    assert importer.config.indexer_top_k == 2048


def test_real_checkpoint_budget_refuses_the_legacy_default():
    with pytest.raises(ImporterError, match="indexer_top_k"):
        Qwen4GgufImporter(_budget_checkpoint(2048), block_size=4096, num_blocks=1)


def test_checkpoint_without_indexer_skips_the_gate():
    importer = Qwen4GgufImporter(_ShapeCheckpoint(), block_size=256, num_blocks=16)
    assert importer.config.indexer_top_k is None


def test_parse_reads_indexer_top_k():
    config = Qwen4Config.parse({**_text_config(), "indexer_top_k": 2048})
    assert config.indexer_top_k == 2048


def test_parse_without_indexer_defaults_to_none():
    assert Qwen4Config.parse(_text_config()).indexer_top_k is None


@pytest.mark.parametrize("bad", [0, -1, "8", True])
def test_parse_rejects_invalid_indexer_top_k(bad):
    with pytest.raises(ImporterError, match="indexer_top_k"):
        Qwen4Config.parse({**_text_config(), "indexer_top_k": bad})

def test_fixed_prefill_must_fit_in_the_cache():
    with pytest.raises(ImporterError, match="fixed token count.*exceeds the KV cache capacity"):
        Qwen4GgufImporter(
            _budget_checkpoint(8), execution_phase="prefill", num_tokens=9, block_size=8, num_blocks=1,
        )
