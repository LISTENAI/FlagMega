# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-constructible tests for the AMD RDNA3.5 (amd-gfx1151) target and Q4_K/Q6_K/Q5_0/Q4_0X8 lowering."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.hosting.runtime_host import default_runtime_host
from flagmega.ir.formats.block_formats import require_block_format_trait
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements, decode_native_rows
from flagmega.targets import get_target, target_names
from flagmega.targets.amd.capability import gfx1151_capability
from flagmega.targets.amd.gfx1151 import AmdGfx1151Target
from flagmega.targets.amd.machine import AmdGfx1151Machine


def test_amd_gfx1151_target_registration_and_machine_profile():
    assert "amd-gfx1151" in target_names()
    target = get_target("amd-gfx1151")
    assert isinstance(target, AmdGfx1151Target)
    assert target.codegen_platform == "amd"
    assert target.codegen_architecture == "gfx1151"
    host = default_runtime_host()
    assert host.packages.resolve("tir_call_graph/v1", "amd-gfx1151") is not None
    assert host.packages.resolve("tir_call_graph_cpp/v1", "amd-gfx1151") is not None

    cap = gfx1151_capability()
    machine = AmdGfx1151Machine(cap)
    topo = machine.roofline_topology
    assert topo.sm_count == 20
    assert topo.l2_cache_bytes == (32 << 20)
    opts = machine.default_ftt_options()
    assert len(opts.placements) == 1
    assert opts.placements[0].hierarchy == (8, 8)

    custom = target.with_placement(fm.Placement((4, 8), "yx", "bb"))
    assert isinstance(custom, AmdGfx1151Target)
    assert custom.options.placements[0].hierarchy == (4, 8)
    with pytest.raises(TypeError, match="Placement"):
        target.with_placement("invalid")  # type: ignore[arg-type]


def test_amd_gfx1151_implementation_model_registers_q4_0x8_and_caps_warps():
    target = get_target("amd-gfx1151")
    model = target.triton_implementation_model
    ids = {impl.id for impl in model.implementations}
    expected = {
        "tir.block_fp8.amd_q4_0x8_wmma_128x128",
        "tir.block_fp8.amd_q4_0x8_dp4a_t64",
        "tir.routed_bank_gate_up.amd_q4_0x8_wmma",
        "tir.routed_bank_down.amd_q4_0x8_wmma",
        "tir.hc_pre_norm.amd_chip_local",
        "tir.hc_pre_down_gate.amd_chip_local",
        "tir.hc_pre_collapse.amd_chip_local",
        "tir.greedy_sample.local_argmax",
    }
    assert expected <= ids
    for impl in model.implementations:
        warps = impl.parameters.get("compute_num_warps")
        if warps is not None:
            cpp_only = "_wmma" in impl.id or impl.facts.get("portable_triton") is False
            assert warps <= (8 if cpp_only else 4), impl.id


def test_q5_0_and_q4_0x8_block_traits_and_decode():
    assert BLOCK_BYTES["Q5_0"] == 22
    assert block_elements("Q5_0") == 32
    assert BLOCK_BYTES["Q4_0X8"] == 144
    assert block_elements("Q4_0X8") == 256
    assert require_block_format_trait("Q4_0X8").block_bytes == 144

    block = bytearray(22)
    block[0:2] = torch.tensor([0.5], dtype=torch.float16).view(torch.uint8).numpy().tobytes()
    qh_val = 0xAAAA5555
    block[2:6] = int(qh_val).to_bytes(4, "little")
    for j in range(16):
        block[6 + j] = (j & 0xF) | (((15 - j) & 0xF) << 4)
    weight = torch.tensor([list(block)], dtype=torch.uint8)
    decoded = decode_native_rows(weight, "Q5_0")
    assert decoded.shape == (1, 32)
    for j in range(16):
        lo_code = (j | (((qh_val >> j) & 1) << 4)) - 16
        hi_code = ((15 - j) | (((qh_val >> (j + 16)) & 1) << 4)) - 16
        assert decoded[0, j].item() == pytest.approx(0.5 * lo_code, abs=1e-6)
        assert decoded[0, j + 16].item() == pytest.approx(0.5 * hi_code, abs=1e-6)

    # Q4_0 -> nn.pack_q4_0x8_weight -> decode_native_rows("Q4_0X8") round-trip.
    q4_0_blocks = bytearray()
    for g in range(8):
        scale = 0.25 * (g + 1)
        q4_0_blocks.extend(torch.tensor([scale], dtype=torch.float16).view(torch.uint8).numpy().tobytes())
        for j in range(16):
            q4_0_blocks.append(((j + g) & 0xF) | (((15 - j) & 0xF) << 4))
    q4_0_t = torch.tensor([list(q4_0_blocks)], dtype=torch.uint8)

    class PackGraph(fm.Module):
        def forward(self):
            w = self.weight("w", fm.tensor_type("uint8", (1, 8 * 18)), source="test", key="w")
            packed = fm.F.nn.pack_q4_0x8_weight(w, name="packed")
            self.function("main", (), (packed,))

    pack_mod = PackGraph(dialect="high_level", stage="imported", entry="main").build()
    (packed_q4_0x8,) = TorchEvaluator(DictWeightResolver({"w": q4_0_t})).run(pack_mod, {})
    assert packed_q4_0x8.shape == (1, 144)
    torch.testing.assert_close(
        decode_native_rows(packed_q4_0x8, "Q4_0X8"),
        decode_native_rows(q4_0_t, "Q4_0"),
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize("down_encoding", ["Q4_K", "Q6_K"])
def test_routed_bank_q4_k_q6_k_schema_and_evaluation(down_encoding):
    routes, experts, k, intermediate, rows = 2, 4, 256, 256, 16
    q4_row_bytes = BLOCK_BYTES["Q4_K"]
    down_row_bytes = BLOCK_BYTES[down_encoding]

    class MoEGraph(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (1, k)))
            ids = self.input("ids", fm.tensor_type("int32", (1, routes)))
            scores = self.input("scores", fm.tensor_type("float32", (1, routes)))
            gate = self.input("gate", fm.tensor_type("uint8", (experts, intermediate, q4_row_bytes)))
            up = self.input("up", fm.tensor_type("uint8", (experts, intermediate, q4_row_bytes)))
            down = self.input("down", fm.tensor_type("uint8", (experts, rows, down_row_bytes)))
            mid = fm.F.nn.routed_bank_gate_up(
                x, ids, gate, up,
                weight_encoding="Q4_K",
                activation_quantization="ggml_q8_1",
                name="gate_up",
            )
            out = fm.F.nn.routed_bank_down(
                mid, ids, down, scores,
                weight_encoding=down_encoding,
                activation_quantization="ggml_q8_1",
                name="down",
            )
            self.function("main", (x, ids, scores, gate, up, down), (out,))

    graph = MoEGraph(dialect="high_level", stage="imported", entry="main").build()
    gen = torch.Generator().manual_seed(0)
    gate_w = torch.zeros((experts, intermediate, q4_row_bytes), dtype=torch.uint8)
    up_w = torch.zeros((experts, intermediate, q4_row_bytes), dtype=torch.uint8)
    down_w = torch.zeros((experts, rows, down_row_bytes), dtype=torch.uint8)
    # Populate distinct scales and codes per expert so routing, dequant, SwiGLU, and scoring are verified numerically.
    for e_idx in range(experts):
        d_bytes = torch.tensor([0.01 * (e_idx + 1)], dtype=torch.float16).view(torch.uint8)
        gate_w[e_idx, :, 0:2] = d_bytes
        gate_w[e_idx, :, 4:16] = 0x11 + e_idx
        gate_w[e_idx, :, 16:] = 0x35 + e_idx
        up_w[e_idx, :, 0:2] = d_bytes
        up_w[e_idx, :, 4:16] = 0x11 + e_idx
        up_w[e_idx, :, 16:] = 0x42 + e_idx
        if down_encoding == "Q4_K":
            down_w[e_idx, :, 0:2] = d_bytes
            down_w[e_idx, :, 4:16] = 0x11 + e_idx
            down_w[e_idx, :, 16:] = 0x26 + e_idx
        else:
            down_w[e_idx, :, -2:] = d_bytes
            down_w[e_idx, :, 192:208] = 0x02 + e_idx
            down_w[e_idx, :, :128] = 0x31 + e_idx
    values = {
        "x": torch.randn((1, k), generator=gen, dtype=torch.float32) * 0.25 + 0.5,
        "ids": torch.tensor([[1, 3]], dtype=torch.int32),
        "scores": torch.tensor([[0.6, 0.4]], dtype=torch.float32),
        "gate": gate_w,
        "up": up_w,
        "down": down_w,
    }
    (out,) = TorchEvaluator(DictWeightResolver({})).run(graph, values)
    from flagmega.ir.formats.block_scaled import ggml_q8_1_dequantize
    from flagmega.ir.formats.quantized import decode_native_rows

    x_q = ggml_q8_1_dequantize(values["x"])
    expected = torch.zeros((1, rows), dtype=torch.float32)
    for r_idx, expert_id in enumerate(values["ids"][0].tolist()):
        g_mat = decode_native_rows(gate_w[expert_id], "Q4_K")
        u_mat = decode_native_rows(up_w[expert_id], "Q4_K")
        d_mat = decode_native_rows(down_w[expert_id], down_encoding)
        mid_r = torch.nn.functional.silu(x_q @ g_mat.T) * (x_q @ u_mat.T)
        mid_q = ggml_q8_1_dequantize(mid_r)
        expected += float(values["scores"][0, r_idx]) * (mid_q @ d_mat.T)
    assert out.shape == (1, rows)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


def test_amd_wmma_task_mapping_counts_vector_lanes():
    from flagmega.codegen.triton.candidates.quantized.block_scaled import _wmma_task_mapping

    target = get_target("amd-gfx1151")
    impl = next(
        item for item in target.triton_implementation_model.implementations
        if item.id == "tir.block_fp8.amd_q4_0x8_wmma_128x128"
    )
    vec_node = fm.Node(
        id="packed_proj",
        op="math.block_scaled_matmul",
        inputs=(),
        type=fm.TensorType(fm.VectorType(fm.DType.FLOAT32, (4,)), (fm.dim(4096), fm.dim(128))),
    )
    mapping = _wmma_task_mapping(vec_node, impl)["task_mapping"]
    # 4096 / 128 = 32 M-tiles, (128 * 4) / 128 = 4 N-tiles -> 128 CTA tasks.
    assert mapping["work_size"] == 128


def test_amd_gfx1151_cpu_compile_and_gfx1100_isolation():
    from flagmega.compiler import Compiler, CompileOptions

    class SimpleAdd(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (1, 256)))
            y = self.input("y", fm.tensor_type("float32", (1, 256)))
            out = fm.F.math.add(x, y, name="out")
            self.function("main", (x, y), (out,))

    mod = SimpleAdd(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="amd-gfx1151", codegen_backend="cpp")).compile(mod)
    assert compiled.module.metadata["target_machine"] == "amd-gfx1151"
    assert compiled.module.metadata["target_backend"] == "pyftt"

    # gfx1100 / gfx1201 must remain isolated from gfx1151-specific machine overrides.
    for other in ("amd-gfx1100", "amd-gfx1201"):
        t = get_target(other)
        assert getattr(t.machine, "supports_rms_norm_rope", True) is True
        assert t.machine.bufferization_options().rdata_leading_bytes == 0
        assert not getattr(t.machine, "distributed_split_candidate_provider", None)
    t1151 = get_target("amd-gfx1151")
    assert t1151.machine.supports_rms_norm_rope is False
    assert t1151.machine.bufferization_options().rdata_leading_bytes == 64 << 20
