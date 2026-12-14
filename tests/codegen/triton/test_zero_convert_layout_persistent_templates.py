# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 layout and numerical regressions for persistent decode callees."""

import importlib.util

import pytest

from flagmega.codegen.triton.templates import TritonTemplateRegistry
from flagmega.ir.ops.math._block_scaled import block_scaled_linear
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.data.iq4 import packed_rows
from tests.devices import requires_nvidia_sm90

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.nvidia, requires_nvidia_sm90]


def launch(tmp_path, template, call, arguments, *, warps=4, tasks=1):
    """Compile the production template inside a one-program caller."""
    body = TritonTemplateRegistry().render(f"kernels/{template}.py.jinja", {
        "render_calls": [{"symbol": "decode", **call}],
        "platform": "nvidia", "target_architecture": "sm90", "use_tle": True,
        "tn": 16 if tasks == 1 else call["local_n_capacity"] // tasks,
        "num_warps": warps, "tasks_per_owner": tasks, "single_owner_cta_tasks": tasks > 1,
        "distributed_entry": False, "mesh_hierarchy": (1,),
    })
    signature = call["signature"]
    path = tmp_path / "decode.py"
    path.write_text(
        "import triton\nimport triton.language as tl\n"
        "import triton.experimental.tle.language as tle\nfrom triton.language.extra import libdevice\n"
        + body + f"\n@triton.jit\ndef entry({signature}):\n    decode({signature})\n"
    )
    spec = importlib.util.spec_from_file_location("layout_regression_decode", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compiled = module.entry[(tasks,)](*arguments, num_warps=warps, enable_fp_fusion=False)
    ttgir = compiled.asm["ttgir"]
    (tmp_path / "decode.ttgir").write_text(ttgir)
    return ttgir


@pytest.mark.parametrize(("encoding", "quantization", "gated", "tasks"), [
    ("IQ4_XS", "ggml_q8_1_fp32", False, 1),
    ("IQ4_XS", "ggml_q8_1_fp32", False, 2),
    ("IQ4_XS", "ggml_q8_1_fp32", True, 1),
    ("Q4_K", "ggml_q8_1_ds4", False, 1),
    ("Q5_K", "ggml_q8_1_ds4", False, 2),
    ("Q4_K", "none", False, 1),
    ("Q5_K", "none", False, 2),
    ("Q5_K", "ggml_q8_1_fp32", False, 2),
    ("Q4_K", "ggml_q8_1", False, 1),
])
def test_native_projection(tmp_path, encoding, quantization, gated, tasks):
    rows, k = 5, 512
    generator = torch.Generator().manual_seed(431)
    source = torch.randn((1, k), generator=generator).cuda()
    source[:, :32] = 0
    packed, _ = packed_rows(encoding, rows, k // 256)
    weight = torch.from_numpy(packed).cuda()
    if encoding == "Q5_K":
        # Add the fifth bit independently to each lane in the eight groups.
        q4 = weight.reshape(rows, k // 256, 144)
        high = torch.randint(0, 256, (rows, k // 256, 32), dtype=torch.uint8, generator=generator).cuda()
        weight = torch.cat((q4[..., :16], high, q4[..., 16:]), dim=-1).reshape(rows, -1)
    scales = torch.ones((rows, k // 256), device="cuda")
    expected = block_scaled_linear(
        source, weight, scales, block_n=1, block_k=256,
        activation_quantization=quantization, weight_encoding=encoding,
    ).flatten()
    row_bytes = weight.shape[-1]
    if gated:
        gate = torch.tensor([0.25, 2.0, -0.5, 0.0], device="cuda")
        result = torch.full((4, rows), float("nan"), device="cuda")
        call = dict(family="gated_block_fp8", signature="source, weight, result, gate", gate="gate",
                    writer_active="True", logical_n=rows, n_gates=4, local_m=1)
        arguments = (source, weight, result, gate)
        expected = gate[:, None] * expected[None, :]
    else:
        result = torch.full((rows + 3,), float("nan"), device="cuda")
        call = dict(
            family="block_fp8", variant="simt", signature="source, weight, result",
            weight_encoding=encoding, activation_quantization=quantization,
            local_n_capacity=rows if tasks == 1 else 8, n_mask=f"local_n_offsets < {rows}",
            weight_row_offset=f"local_n_offsets * {row_bytes}", destination_offset="local_n_offsets",
        )
        arguments = (source, weight, result)
    ttgir = launch(tmp_path, f"quantized/{call['family']}/simt",
                   {**call, "value": "source", "weight": "weight", "result": "result",
                    "tile_n": 16, "k": k, "row_bytes": row_bytes}, arguments, tasks=tasks)
    if not gated:
        assert result[rows:].isnan().all()
        result = result[:rows]
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
    assert_no_layout_changes(ttgir)


@pytest.mark.parametrize("rounding", ["online_bf16", "two_pass"])
def test_simt_paged_attention(tmp_path, rounding):
    dim, page_size, tile, width = 256, 16, 16, 43
    generator = torch.Generator().manual_seed(169)
    query = torch.randn((2, dim), generator=generator).bfloat16().cuda()
    cache = torch.randn((3, 2, page_size, dim), generator=generator).bfloat16().cuda()
    table = torch.tensor([2, 0, 1], dtype=torch.int32, device="cuda")
    topk = torch.cat((torch.full((16,), -1), torch.arange(24), torch.tensor([25, 28, -1]))).int().cuda()
    position = torch.tensor([25], dtype=torch.int32, device="cuda")
    result = torch.full_like(query, float("nan"))
    scale = dim**-0.5
    call = dict(
        family="dsa_paged_attention", variant="decode", decode_schedule="simt",
        signature="query, cache, table, topk, position, result",
        query="query", kv_cache="cache", block_table="table", topk="topk", slot_mapping="position", result="result",
        head_dim=dim, token_tile=tile, topk_width=width, topk_stride=1, block_size=page_size,
        cache_strides=(2 * page_size * dim, 0, page_size * dim, dim, dim), layer_id=0,
        head_sharded=False, num_query_heads=2, num_kv_heads=1, query_head_stride=dim, query_dim_stride=1,
        result_head_stride=dim, result_dim_stride=1, writer_active="True", probability_rounding=rounding,
        query_value_type="tl.bfloat16", scale=scale,
    )
    ttgir = launch(tmp_path, "attention/dsa_paged_attention/decode", call, (query, cache, table, topk, position, result))
    tokens = topk[(topk >= 0) & (topk <= position)]
    pages = table[tokens // page_size]
    keys, values = (cache[pages, i, tokens % page_size].float() for i in range(2))
    scores = (query.float() @ keys.T) * scale
    if rounding == "online_bf16":
        # The first tile is empty. The next 16 keys set the first finite origin.
        first, last = scores[:, :16], scores[:, 16:]
        first_max = first.amax(dim=1, keepdim=True)
        new_max = scores.amax(dim=1, keepdim=True)
        decay = (first_max - new_max).exp()
        p0, p1 = (first - first_max).exp(), (last - new_max).exp()
        weighted = (p0.bfloat16().float() @ values[:16]) * decay + p1.bfloat16().float() @ values[16:]
        expected = weighted / (p0.sum(1, keepdim=True) * decay + p1.sum(1, keepdim=True))
    else:
        expected = scores.softmax(dim=1).bfloat16().float() @ values
    torch.testing.assert_close(result, expected.bfloat16(), rtol=0.008, atol=0.002)
    assert_no_layout_changes(ttgir)


@pytest.mark.parametrize("warps", [4, 8])
@pytest.mark.parametrize(("budget", "length", "pages"), [(12, 29, 2), (2048, 2061, 256)])
def test_qsa_ranking(tmp_path, warps, budget, length, pages):
    ratio, heads, dim, page_size = 4, 4, 128, 16
    generator = torch.Generator().manual_seed(731)
    query = torch.randn((heads, dim), generator=generator).bfloat16().cuda()
    cache = torch.randn((pages, page_size, dim), generator=generator).bfloat16().cuda()
    norm = (0.1 * torch.randn((dim,), generator=generator)).bfloat16().cuda()
    if budget == 2048:
        # All groups tie. The large emit tile must keep the lowest group IDs.
        query.zero_()
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda")
    group_tile = pages * page_size // ratio
    rank_keys = torch.zeros((group_tile,), dtype=torch.uint64, device="cuda")
    position = torch.tensor([length - 1], dtype=torch.int32, device="cuda")
    result = torch.full((budget + ratio - 1,), -99, dtype=torch.int32, device="cuda")
    call = dict(
        family="qsa_indexer", variant="decode", can_rank=True,
        signature="query, cache, table, norm, rank_keys, position, result",
        query="query", cache="cache", table="table", layer=0, norm="norm", rank_keys="rank_keys",
        position="position", result="result", writer_active="True", page_size=page_size,
        cache_strides=(page_size * dim, 0, 0, dim), heads=heads, dim=dim, ratio=ratio, budget=budget,
        width=budget + ratio - 1, score_tile=2, winner_tile=1 << (budget // ratio - 1).bit_length(),
        group_tile=group_tile, output_tile=1 << (budget + ratio - 2).bit_length(),
        ratio_tile=ratio, head_tile=heads, dim_tile=dim, rotary_half=32, log2_theta=13.287712379549449,
        epsilon=1e-6, scale=dim**-0.5,
    )
    ttgir = launch(tmp_path, "attention/qsa_indexer/decode", call,
                   (query, cache, table, norm, rank_keys, position, result), warps=warps)
    complete = length // ratio
    keys = cache[table].reshape(-1, dim)[:complete * ratio]
    pooled = keys.reshape(complete, ratio, dim).float().mean(1).bfloat16().float()
    pooled = (pooled * (pooled.square().mean(1, keepdim=True) + 1e-6).rsqrt()
              * (1 + norm.float())).bfloat16().float()
    inv_freq = 10000.0 ** (-torch.arange(32, device="cuda").float() / 32)
    angle = (torch.arange(complete, device="cuda")[:, None] * ratio * inv_freq).repeat(1, 2)
    paired = torch.cat((-pooled[:, 32:64], pooled[:, :32]), dim=1)
    pooled[:, :64] = pooled[:, :64] * angle.cos() + paired * angle.sin()
    scores = (query.float() @ pooled.bfloat16().float().T).relu().sum(0)
    winners = scores.argsort(descending=True, stable=True)[:budget // ratio]
    selected = (winners[:, None] * ratio + torch.arange(ratio, device="cuda")).flatten()
    expected = torch.cat((selected, torch.tensor([length - 1, -1, -1], device="cuda"))).int()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert_no_layout_changes(ttgir)
