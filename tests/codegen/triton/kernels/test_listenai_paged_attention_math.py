# SPDX-License-Identifier: Apache-2.0

import hashlib
import math
from pathlib import Path

from flagmega.codegen.triton.catalogs.platforms.listenai.nebula import (
    listenai_triton_implementation_model,
)
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.targets.listenai.nebula.capability import ListenAINebulaCapability


# SHA-256 of the generic decode_t16 source rendered from HEAD with this context.
_HEAD_GENERIC_DECODE_T16_SHA256 = "138af23ab0fe58ae885f62ef63f5ca31a49096b5f7266564fd34859291288bfa"


def test_listenai_attention_uses_scalar_dynamic_loops_without_reductions():
    registry = TritonTemplateRegistry()
    rendered = registry.render_kernel(
        KernelTemplateSpec("paged_attention_partial", "decode_t1", "listenai", "nebula"),
        {"platform": "listenai", "num_warps": 1},
    )

    assert rendered.template.endswith("platforms/listenai/nebula/decode_t1.py.jinja")
    source = (
        Path(registry.root)
        / "kernels/attention/paged_attention_partial/platforms/listenai/nebula/_function.py.jinja"
    ).read_text()
    assert "tl.range(0, attention_steps)" in source
    assert source.count("tl.range(0, {{ call.head_dim }})") == 3
    assert "tl.sum(" not in source
    assert "tl.max(" not in source
    assert "tl.arange(" not in source
    assert "tl.static_range(" not in source


def test_listenai_catalog_selects_scalar_attention_implementation():
    model = listenai_triton_implementation_model(ListenAINebulaCapability())

    assert model.preferences["paged_attention_partial"] == ("tir.paged_attention_partial.decode_t1",)
    candidate = next(
        item for item in model.find("paged_attention_partial", mode="decode")
        if item.id == "tir.paged_attention_partial.decode_t1"
    )
    assert candidate.parameters["token_tile"] == 1


def test_listenai_combine_has_no_tensor_reductions():
    path = (
        Path(TritonTemplateRegistry().root)
        / "kernels/attention/paged_attention_combine/platforms/listenai/nebula/_function.py.jinja"
    )
    source = path.read_text()

    assert "tl.range(0, {{ call.local_capacity }})" in source
    assert "tl.sum(" not in source
    assert "tl.max(" not in source


def test_portable_paged_attention_source_is_byte_identical_to_head():
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("paged_attention_partial", "decode_t16"),
        {"render_calls": (), "num_warps": 4},
    )

    assert "for step in tl.range(0, steps):" in rendered.source
    assert "previous_scale = tl.exp(running_max - updated_max)" in rendered.source
    assert hashlib.sha256(rendered.source.encode()).hexdigest() == _HEAD_GENERIC_DECODE_T16_SHA256


def _scalar_online_attention(query, keys, values, scale):
    running_max = -math.inf
    running_sum = 0.0
    accumulator = [0.0] * len(query)
    for key, value in zip(keys, values, strict=True):
        score = sum(query_value * key_value for query_value, key_value in zip(query, key, strict=True)) * scale
        updated_max = max(running_max, score)
        previous_scale = math.exp2((running_max - updated_max) * math.log2(math.e))
        probability = math.exp2((score - updated_max) * math.log2(math.e))
        accumulator = [old * previous_scale + probability * new for old, new in zip(accumulator, value, strict=True)]
        running_sum = running_sum * previous_scale + probability
        running_max = updated_max
    return [value / running_sum for value in accumulator]


def test_listenai_scalar_recurrence_matches_softmax_reference():
    query = [0.1 * (index - 7) for index in range(16)]
    keys = [[math.sin(token * 0.13 + dim * 0.07) for dim in range(16)] for token in range(33)]
    values = [[math.cos(token * 0.09 - dim * 0.05) for dim in range(16)] for token in range(33)]
    scale = 16**-0.5

    actual = _scalar_online_attention(query, keys, values, scale)
    scores = [sum(q * k for q, k in zip(query, key, strict=True)) * scale for key in keys]
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    denominator = sum(weights)
    expected = [sum(weight * row[dim] for weight, row in zip(weights, values, strict=True)) / denominator
                for dim in range(16)]

    assert max(abs(lhs - rhs) for lhs, rhs in zip(actual, expected, strict=True)) < 2e-15
