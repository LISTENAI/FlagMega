# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os

import pytest

from flagmega import ir
from flagmega.cli import main
from flagmega.ir.ops.math._quantized import BLOCK_BYTES
from flagmega.targets import ASCEND_910B_20AIC, ASCEND_910C_24AIC, Ascend910Target


def _compile(tmp_path, capsys, n, m, k, encoding, topology):
    class Gemv(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (m, k)))
            weight = self.input("weight", ir.tensor_type("uint8", (n, k // 32 * BLOCK_BYTES[encoding])))
            scale = self.input("scale", ir.tensor_type("float32", (n, k // 32)))
            logits = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding=encoding, weight_block_n=1, weight_block_k=32,
            )
            self.function("main", (value, weight, scale), (logits,))

    source = tmp_path / "gemv.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(Gemv(dialect="high_level", stage="imported", entry="main").build(), source)
    assert main(["verify", str(source), "--expect-stage", "imported", "--expect-dialect", "high_level",
                 "--json"]) == 0, capsys.readouterr()
    assert main(["compile", "--input", str(source), "--target", "ascend-910", "--topology", topology.profile_id,
                 "--emit-executable", "--output", str(artifact), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()

    return artifact


@pytest.mark.parametrize(("n", "m", "encoding", "topology", "persistent"), [
    (65535, 1, "Q4_0", ASCEND_910C_24AIC, False),
    (65536, 2, "Q4_0", ASCEND_910C_24AIC, False),
    (65536, 1, "Q4_0", ASCEND_910C_24AIC, True),
    (65537, 1, "Q8_0", ASCEND_910B_20AIC, True),
])
def test_ascend_vocab_gemv_artifact(tmp_path, capsys, n, m, encoding, topology, persistent):
    artifact = _compile(tmp_path, capsys, n, m, 96, encoding, topology)
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    kernel, = [entry for entry in codegen["kernels"] if entry["calls"]]
    partition = kernel["task_owner_partition"]
    assert partition.get("persistent_ascend", False) is persistent
    if persistent:
        assert partition["ascend_num_stages"] == 2
        cores = Ascend910Target(topology=topology).capability.vector_core_num
        assert kernel["grid"] == [min(cores, (n + 15) // 16), 1, 1]
        assert partition["tasks_per_owner"] == (n + 15) // 16


@pytest.mark.gpu
@pytest.mark.parametrize(("encoding", "k"), [("Q4_0", 160), ("Q8_0", 96)])
def test_ascend_vocab_gemv_tail(tmp_path, capsys, encoding, k):
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        pytest.skip("Ascend device visibility must be set for live tests")
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    from flagmega.ir.ops.math._quantized import decode_native_rows
    from flagmega.runtime import load

    n = 65537
    artifact = _compile(tmp_path, capsys, n, 1, k, encoding, ASCEND_910C_24AIC)
    generator = torch.Generator().manual_seed(17)
    value = torch.randn((1, k), generator=generator)
    packed = torch.randint(0, 256, (n, k // 32, BLOCK_BYTES[encoding]), generator=generator, dtype=torch.uint8)
    scales = torch.randn((n, k // 32), generator=generator).half() / 128
    packed[..., :2] = scales[..., None].view(torch.uint8)
    packed = packed.flatten(1)
    reference = value @ decode_native_rows(packed, encoding, logical_k=k).T
    inputs = tuple(tensor.to("npu:0") for tensor in (value, packed, torch.ones((n, k // 32))))
    with load(artifact, device="npu:0") as runtime:
        runtime.prepare(*inputs)
        actual = runtime.run(*inputs).cpu()
    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=5e-4)
    assert actual.argmax() == reference.argmax()


@pytest.mark.parametrize(("n", "k", "outlined"), [
    (65537, 512, False), (65537, 160, False), (65536, 160, False),
    (65536, 512, False), (65536, 512, True), (81920, 256, False),
])
def test_ascend_planar_q4_constant_recipe(tmp_path, capsys, n, k, outlined):
    import numpy as np
    gguf = pytest.importorskip("gguf")

    blocks = k // 32
    tile_n = 64 if n % 512 else 512
    value_type = ir.tensor_type("float32", (1, k))
    weight_type = ir.tensor_type("uint8", (n, blocks * 18))

    class Gemv(ir.Module):
        def forward(self):
            scale = ir.F.builtin.splat_const(ir.tensor_type("float32", (n, blocks)), 1.0)

            def gemv(value, weight):
                return ir.F.math.block_scaled_matmul(
                    value, weight, scale, weight_encoding="Q4_0", weight_block_n=1, weight_block_k=32,
                )

            if outlined:
                inner_value = self.input("inner_value", value_type, metadata={"function_parameter": "projection"})
                inner_weight = self.input("inner_weight", weight_type, metadata={"function_parameter": "projection"})
                inner_result = gemv(inner_value, inner_weight)
                self.function("projection", (inner_value, inner_weight), (inner_result,),
                              attrs={"reusable": True, "calling_convention": "device"})
            value = self.input("value", value_type)
            weight = self.weight("weight", weight_type, source="checkpoint", key="token_embd.weight")
            if outlined:
                logits = ir.F.builtin.call(value, weight, callee="projection", result_type=inner_result.type)
            else:
                logits = gemv(value, weight)
            self.function("main", (value,), (logits,))

    source = tmp_path / "gemv.py"
    checkpoint = tmp_path / "fixture.gguf"
    packed = np.random.default_rng(13).integers(0, 256, (n, blocks, 18), dtype=np.uint8)
    writer = gguf.GGUFWriter(checkpoint, arch="qwen3")
    writer.add_embedding_length(k)
    writer.add_feed_forward_length(k)
    writer.add_block_count(1)
    writer.add_head_count(4)
    writer.add_context_length(128)
    writer.add_tensor("token_embd.weight", packed.reshape(n, -1), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    ir.emit_module(Gemv(dialect="high_level", stage="imported", entry="main").build(), source)
    artifact = tmp_path / "artifact"
    assert main(["compile", "--input", str(source), "--checkpoint", str(checkpoint),
                 "--target", "ascend-910", "--topology", ASCEND_910B_20AIC.profile_id,
                 "--emit-executable", "--output", str(artifact), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0, capsys.readouterr()

    manifest = json.loads((artifact / "artifact.json").read_text())
    launches = manifest["codegen"]["kernels"]
    cores = Ascend910Target(topology=ASCEND_910B_20AIC).capability.vector_core_num
    split_k = n % tile_n == 0 and k >= 256 and k & (k - 1) == 0
    if not split_k:
        kernel, = launches
    else:
        prep, kernel, *epilogue = launches
        assert prep["grid"] == [1, 1, 1]
        assert prep["entry_symbol"].endswith("_prepare")
        if tail := n // tile_n % cores:
            reduce, = epilogue
            assert reduce["grid"] == [tail, 1, 1]
            assert reduce["entry_symbol"].endswith("_reduce")
        else:
            assert not epilogue
    assert kernel["grid"] == [cores, 1, 1]
    assert kernel["task_owner_partition"]["tasks_per_owner"] == (n + tile_n - 1) // tile_n
    module = ir.load_module(artifact / "ir" / "final.py")
    if split_k:
        layout, candidate = "tiled_transposed_f16_codes", "ascend_split_k_planar_q4_0_gemv"
    elif n % tile_n:
        layout, candidate = "row", "ascend_planar_q4_0_gemv"
    else:
        layout, candidate = "tiled_transposed", "ascend_tiled_planar_q4_0_gemv"
    assert any(record["candidate_id"] == f"tir.block_fp8.{candidate}" for record in manifest["selections"])
    if layout == "tiled_transposed_f16_codes":
        generated = (artifact / manifest["codegen"]["source"]).read_text()
        assert "_flagmega_ascend_split_k_planar_q4_0_gemv(" in generated
    assets = [node for node in module.nodes if node.metadata.get("planar_q4_0_layout") == layout
              and node.metadata.get("bufferized_from") == "builtin.const_asset"]
    asset, = assets
    assert asset.metadata["bufferized_from"] == "builtin.const_asset"
    recipe = next(recipe for recipe in module.constant_recipes if asset.metadata["constant_recipe"] == recipe.id)
    expected_ops = {
        "builtin.weight", "distributed.sharded_view", "tensors.reshape", "tensors.slice", "tensors.concat",
    }
    if layout == "tiled_transposed_f16_codes":
        expected_ops.update(("tensors.permute", "tensors.encode_u8_as_f16", "tensors.bitcast"))
    elif layout == "tiled_transposed":
        expected_ops.add("tensors.permute")
    if outlined:
        expected_ops.add("distributed.boxing")
    assert {node.op for node in recipe.nodes} == expected_ops

    from flagmega.evaluator import iter_numpy_materialized_constant_assets
    from flagmega.importer import GGUFCheckpoint

    (_, actual), = iter_numpy_materialized_constant_assets(module, GGUFCheckpoint(checkpoint), outputs=[asset.id])
    if layout.startswith("tiled_transposed"):
        blocks_by_tile = packed.reshape(n // tile_n, tile_n, blocks, 18)
        codes = np.ascontiguousarray(blocks_by_tile[..., 2:].transpose(0, 2, 3, 1))
        if split_k:
            codes = ((codes.astype(np.uint16) << 2) | 0x5c00).view(np.uint8)
        scales = blocks_by_tile[..., :2].transpose(0, 2, 1, 3)
        expected = np.concatenate((codes.ravel(), scales.ravel())).reshape(n, -1)
    else:
        expected = np.concatenate((packed[:, :, 2:].reshape(n, -1), packed[:, :, :2].reshape(n, -1)), axis=1)
    np.testing.assert_array_equal(actual, expected)

    index = json.loads((artifact / manifest["rdata"]["index"]).read_text())
    entry, = [entry for entry in index["entries"] if entry["buffer"] == asset.id]
    with (artifact / manifest["rdata"]["image"]).open("rb") as stream:
        stream.seek(entry["offset"])
        assert stream.read(entry["nbytes"]) == expected.tobytes()
