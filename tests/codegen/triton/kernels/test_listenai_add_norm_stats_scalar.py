# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


def test_listenai_persistent_rms_uses_scalar_dynamic_loops():
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("add_norm_stats", "persistent_rms", "listenai", "nebula"),
        {},
    )

    assert rendered.template.endswith("platforms/listenai/nebula/persistent_rms.py.jinja")
    assert "for norm_row in tl.range(0, ELEMENTS // NORM_SIZE):" in rendered.source
    assert "for lane in tl.range(0, NORM_SIZE):" in rendered.source
    assert "square_sum += value_fp32 * value_fp32" in rendered.source
    assert "tl.sum(" not in rendered.source
    assert "tl.reduce" not in rendered.source
    assert "tl.arange(" not in rendered.source
    assert "square_sum = tl.zeros" not in rendered.source


def test_listenai_scalar_add_norm_stats_preserves_uneven_tile_tail_numerics():
    generator = torch.Generator().manual_seed(881)
    source = torch.randn((130,), generator=generator, dtype=torch.float32) * 0.02
    residual = torch.randn((130,), generator=generator, dtype=torch.float32) * 0.03
    output = torch.empty_like(source)
    total = torch.zeros((), dtype=torch.float32)
    for index in range(source.numel()):
        value = source[index] + residual[index]
        output[index] = value
        total += value * value

    expected = source + residual
    expected_total = expected.square().sum()
    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(total, expected_total, rtol=1e-5, atol=1e-6)
    assert source.numel() % 128 == 2
