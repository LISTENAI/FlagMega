# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Point and interval variants of the reusable Ragged decoder."""

import pytest

from flagmega import ir as fm
from flagmega.errors import ImporterError
from flagmega.importer import import_model
from flagmega.passes.core.shape_bucket import refine_shape_bucket
from tests.importer.qwen3_5_moe.helpers import checkpoint


@pytest.mark.parametrize("tokens", (1, 3, 65))
def test_point_buckets_keep_the_reusable_complete_decoder(tokens):
    module = refine_shape_bucket(import_model(checkpoint(), buckets=[("point", tokens, tokens)], max_num_seqs=1))
    assert module.metadata["shape_bucket_binding"]["ranges"]["tokens"] == (tokens, tokens)
    assert module.metadata["num_hidden_layers"] == 4
    assert set(module.function_map) == {"main", "decode_linear", "decode_attention"}
    assert module.node_map["input_ids"].type == fm.tensor_type("int32", (tokens, ))
    for name in ("decode_linear", "decode_attention"):
        assert module.node_map[name + "_hidden"].type.shape[0].fixed_value == tokens
        assert module.function_map[name].attrs["reusable"]
    assert module.node_map["logits"].type == fm.tensor_type("float32", (1, 32))
    assert module.node_map["select_logits_hidden"].inputs[-1] == "logits_indices"
    namespace = {}
    exec(fm.module_source(module), namespace)
    assert namespace["MODULE"].semantic_hash == module.semantic_hash


def test_point_and_interval_derive_from_the_same_import():
    module = import_model(checkpoint(), buckets=[("decode", 1, 1), ("prefill", 2, 16)])
    decode = refine_shape_bucket(module, bucket="decode")
    prefill = refine_shape_bucket(module, bucket="prefill")
    assert set(decode.function_map) == set(prefill.function_map) == set(module.function_map)
    assert decode.node_map["input_ids"].type.shape == (fm.DimConst(1),)
    assert prefill.node_map["input_ids"].type.shape == (fm.DimVar("tokens", 2, 16),)


@pytest.mark.parametrize("options", [
    {"max_num_seqs": 0}, {"max_batched_tokens": -1},
    {"max_batched_tokens": 0}, {"max_batched_tokens": True},
])
def test_invalid_batch_bound_is_rejected(options):
    with pytest.raises(ImporterError):
        import_model(checkpoint(), **options)
