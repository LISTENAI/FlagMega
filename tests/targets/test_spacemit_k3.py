# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import struct

import numpy as np
import pytest

from flagmega import ir
from flagmega.artifacts.host_staging import pack_host_staging, verify_host_staging
from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3, pack_rdata, verify_rdata
from flagmega.cli import main
from flagmega.errors import ArtifactError, CodegenError
from flagmega.io.checkpoint_storage import DictStorage, RawTensorMeta
from flagmega.optimize import jobs, profile, task
from flagmega.targets import SpacemitK3Target, get_target
from tests.optimize.conftest import task_document


def _memory_storage(tensors: dict[str, object], *, cache_id: str | None = None) -> DictStorage:
    import torch

    metas: dict[str, RawTensorMeta] = {}
    values: dict[str, object] = {}
    for key, value in tensors.items():
        if isinstance(value, torch.Tensor):
            dtype_name = str(value.dtype).removeprefix("torch.")
            shape = tuple(int(dim) for dim in value.shape)
            values[key] = value
        else:
            arr = np.asarray(value)
            dtype_name = str(arr.dtype)
            shape = tuple(int(dim) for dim in arr.shape)
            values[key] = torch.from_numpy(arr)
        metas[key] = RawTensorMeta(key=key, dtype_name=dtype_name, shape=shape, source="memory")

    class _CacheableDictStorage(DictStorage):
        def cache_identity(self, keys):
            super().cache_identity(keys)
            return {"id": cache_id, "keys": sorted(keys)} if cache_id is not None else None

    return _CacheableDictStorage({}, metas, values)


def test_spacemit_k3_target():
    target = get_target("spacemit-k3")
    assert isinstance(target, SpacemitK3Target)
    assert target.capability.features == frozenset({"rvv", "ime2"})
    assert target.machine.bufferization_options().memory_spaces[0].granularity == 64
    assert target.options.placements == (ir.Placement((1,), "x", "b"),)
    assert target.specializes_buckets_before_fusion is True
    with pytest.raises(CodegenError, match="C\\+\\+"):
        SpacemitK3Target(codegen_backend="triton")


def test_k3_standard_rdata_v4_packing_and_tamper_rejection(tmp_path):
    import torch

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1, 2048)), id="x")
    w = builder.weight("w", ir.tensor_type("bfloat16", (128, 2048)), id="w", key="w", source="memory")
    w_f32 = builder.call("tensors.cast", (w,), ir.tensor_type("float32", (128, 2048)), attrs={"dtype": "float32"})
    y = builder.call("math.matmul", (x, w_f32), ir.tensor_type("float32", (1, 128)),
                     attrs={"transpose_a": False, "transpose_b": True}, id="y")
    builder.function("main", (x,), (y,))
    imported = ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")
    staged = tmp_path / "staged"
    assert main(["compile", "--input", str(imported), "--target", "spacemit-k3", "--stop-after", "bufferize",
                 "--output", str(staged), "--json"]) == 0
    module = ir.load_module(staged / "ir" / "final.py")
    # K3 lowers eligible weights into IR constant_recipes via spacemit_k3.pack_panel.
    assert any(
        node.op == "spacemit_k3.pack_panel"
        for recipe in module.constant_recipes
        for node in recipe.nodes
    )
    assert any(
        node.op == "tir.call" and "packed_matmul" in str(node.attrs.get("callee", ""))
        for node in module.nodes
    )

    rng = np.random.default_rng(11)
    raw_u16 = (rng.uniform(-1.0, 1.0, size=(128, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    checkpoint = _memory_storage(
        {"w": torch.from_numpy(raw_u16.view(np.int16)).view(torch.bfloat16)},
        cache_id="k3-bf16-v1",
    )
    assets = tmp_path / "assets"
    index = pack_rdata(module, checkpoint, assets, cache_dir=tmp_path / "cache", source_layout=False)
    assert index["schema"] in {RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3}
    assert index["image"] == "rdata.bin"
    assert (assets / "rdata.bin").is_file()
    assert verify_rdata(assets, module=module) == index

    # Verify standard .flagmega-rdata-cache reuse returns identical image bytes.
    assets2 = tmp_path / "assets2"
    index2 = pack_rdata(module, checkpoint, assets2, cache_dir=tmp_path / "cache", source_layout=False)
    assert index2 == index
    assert (assets2 / "rdata.bin").read_bytes() == (assets / "rdata.bin").read_bytes()

    # Verify standard rdata-index/v4 tamper detection on payload corruption.
    (assets / "rdata.bin").write_bytes(b"\x00" * index["nbytes"])
    with pytest.raises(ArtifactError):
        verify_rdata(assets, module=module, verify_image_bytes=True)


def test_k3_pack_panel_lifts_across_subfunctions_into_standard_rdata(tmp_path):
    import torch

    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    lx = builder.var("lx", ir.tensor_type("float32", (1, 2048)))
    lw = builder.var("lw", ir.tensor_type("float32", (256, 2048)))
    ly = builder.call("math.matmul", (lx, lw), ir.tensor_type("float32", (1, 256)),
                      attrs={"transpose_a": False, "transpose_b": True})
    builder.function("router_block", (lx, lw), (ly,))

    x = builder.var("x", ir.tensor_type("float32", (1, 2048)))
    w0 = builder.weight("w0", ir.tensor_type("bfloat16", (256, 2048)), key="w0", source="memory")
    w1 = builder.weight("w1", ir.tensor_type("bfloat16", (256, 2048)), key="w1", source="memory")
    w0_f32 = builder.call("tensors.cast", (w0,), ir.tensor_type("float32", (256, 2048)), attrs={"dtype": "float32"})
    w1_f32 = builder.call("tensors.cast", (w1,), ir.tensor_type("float32", (256, 2048)), attrs={"dtype": "float32"})
    y0 = builder.call("builtin.call", (x, w0_f32), ir.tensor_type("float32", (1, 256)), attrs={"callee": "router_block"})
    y1 = builder.call("builtin.call", (x, w1_f32), ir.tensor_type("float32", (1, 256)), attrs={"callee": "router_block"})
    out = builder.call("math.add", (y0, y1), ir.tensor_type("float32", (1, 256)))
    builder.function("main", (x,), (out,))

    compiled = Compiler(CompileOptions(target="spacemit-k3", codegen_backend="cpp")).compile(
        builder.build(entry="main"), stop_after="bufferize",
    ).module
    pack_nodes = [
        node for recipe in compiled.constant_recipes for node in recipe.nodes
        if node.op == "spacemit_k3.pack_panel"
    ]
    assert len(pack_nodes) == 2
    assert all(node.attrs["panel_kind"] == "bf16_panel_v2" for node in pack_nodes)
    # Redundant cast(bf16 -> f32) nodes were eliminated before freezing.
    assert not any(
        node.op == "tensors.cast" for recipe in compiled.constant_recipes for node in recipe.nodes
    )

    rng = np.random.default_rng(13)
    raw0 = (rng.uniform(-1.0, 1.0, size=(256, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    raw1 = (rng.uniform(-1.0, 1.0, size=(256, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    ckpt = _memory_storage({
        "w0": torch.from_numpy(raw0.view(np.int16)).view(torch.bfloat16),
        "w1": torch.from_numpy(raw1.view(np.int16)).view(torch.bfloat16),
    })
    assets = tmp_path / "assets"
    index = pack_rdata(compiled, ckpt, assets, source_layout=False)
    assert index["schema"] in {RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3}
    assert verify_rdata(assets, module=compiled) == index


def test_k3_gguf_host_staging_packs_self_contained_tables(tmp_path):
    shard = tmp_path / "rows.gguf"
    iq4 = struct.pack("<e", 1) + bytes(16)
    q8 = struct.pack("<e", 2) + bytes([3] * 32)
    shard.write_bytes(bytes(128) + iq4 + q8)

    builder = ir.IRBuilder(
        dialect="bufferized_tir",
        stage="bufferized_tir",
        metadata={
            "host_staging_tables": {
                "vocab_size": 1,
                "eos_token_id": 0,
                "ngram_size": 2,
                "ngram_heads": 1,
                "heads_per_ngram": 1,
                "sources": [{"path": str(shard)}],
                "token_embedding": {
                    "source": 0,
                    "offset": 146,
                    "nbytes": 34,
                    "rows_parameter_index": 6,
                    "host_shape": [1, 32],
                    "host_dtype": "float32",
                    "padding_idx": None,
                    "encoding": "q8_0",
                    "ggml_type": "Q8_0",
                    "block_size": 32,
                    "row_bytes": 34,
                },
                "tables": [{
                    "rows_parameter_index": 4,
                    "history_parameter_index": 5,
                    "next_history_output_index": 5,
                    "row_bytes": 18,
                    "host_dtype": "float32",
                    "host_shape": [1, 32],
                    "multipliers": [3, 5],
                    "sizes": [1],
                    "offsets": [0],
                    "encoding": "gguf",
                    "ggml_type": "IQ4_NL",
                    "shards": [{"source": 0, "offset": 128, "nbytes": 18, "row_end": 1}],
                }],
            },
            "host_token_embedding": {"width": 32, "padding_idx": None},
        },
    )
    p0 = builder.var("p0", ir.tensor_type("int32", (1,)))
    p1 = builder.var("p1", ir.tensor_type("int32", (1,)))
    p2 = builder.var("p2", ir.tensor_type("int32", (1,)))
    p3 = builder.var("p3", ir.tensor_type("int32", (1,)))
    ple_rows = builder.var("ple_rows", ir.tensor_type("float32", (1, 32)))
    ple_hist = builder.var("ple_hist", ir.tensor_type("int32", (1,)))
    tok_rows = builder.var("token_embedding_row", ir.tensor_type("float32", (1, 32)), id="token_embedding_row")
    logits = builder.var("logits", ir.tensor_type("float32", (1, 1)))
    builder.function(
        "main",
        (p0, p1, p2, p3, ple_rows, ple_hist, tok_rows),
        (logits, p1, p2, p3, p0, ple_hist),
    )
    module = builder.build(entry="main")

    out = tmp_path / "artifact"
    out.mkdir()
    descriptor, sections = pack_host_staging(module, DictStorage({}, {}), out)
    assert descriptor.get("storage") is None
    assert len(descriptor["sources"]) == 2
    assert descriptor["sources"][0]["path"] == "assets/host_tables/0000.bin"
    assert descriptor["sources"][1]["path"] == "assets/host_tables/0001.bin"
    assert (out / "assets/host_tables/0000.bin").read_bytes() == q8
    assert (out / "assets/host_tables/0001.bin").read_bytes() == iq4
    verify_host_staging(out, descriptor, {s.name: s for s in sections})


def test_spacemit_vendor_and_remote_capture(tmp_path, monkeypatch):
    manifest = task_document(device={"vendor": "spacemit", "model": "SpacemiT K3"})
    assert task.validate_task(manifest) == manifest
    monkeypatch.setattr(jobs, "task_device", lambda root: manifest["device"])
    with pytest.raises(profile.StateError, match="remote board harness"):
        profile.capture_device(None, work_dir=tmp_path)


def test_gguf_host_rows_read_only_requested_ranges(tmp_path, monkeypatch):
    import os

    import torch

    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, ExternalHostTokenEmbedding

    shard = tmp_path / "rows.bin"
    iq4 = struct.pack("<e", 1) + bytes(16)
    q8 = struct.pack("<e", 2) + bytes([3] * 32)
    shard.write_bytes(bytes(128) + iq4 + q8)
    reads = []
    pread = os.pread

    def recorded_pread(fd, nbytes, offset):
        reads.append((nbytes, offset))
        return pread(fd, nbytes, offset)

    monkeypatch.setattr(os, "pread", recorded_pread)
    ple = ArtifactHostLookupTable(
        (shard,), {"shards": [{"source": 0, "offset": 128, "nbytes": 18, "row_end": 1}],
                   "row_bytes": 18, "host_dtype": "float32", "host_shape": [1, 32],
                   "multipliers": [3, 5], "sizes": [1], "offsets": [0],
                   "encoding": "gguf", "ggml_type": "IQ4_NL"},
        eos=0, heads_per_ngram=1,
    )
    embedding = ExternalHostTokenEmbedding(shard, {"host_shape": [1, 32], "host_dtype": "float32",
                                                   "padding_idx": None, "offset": 146, "row_bytes": 34, "nbytes": 34})
    rows = torch.empty((2, 32))
    try:
        ple.gather_batch_into(torch.tensor([0, 1]), [0], rows)
        assert torch.equal(rows, torch.full_like(rows, -127))
        embedding.gather_batch_into(torch.tensor([0, 0]), [0], rows)
        assert torch.equal(rows, torch.full_like(rows, 6))
        assert reads == [(18, 128), (34, 146)]
    finally:
        embedding.close()
        ple.close()


def test_routed_banks_keep_token_routes_separate():
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    class Routed(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8)
            value = self.input("value", ir.tensor_type("float32", (tokens, 32)))
            ids = self.input("ids", ir.tensor_type("int32", (tokens, 1)))
            scores = self.input("scores", ir.tensor_type("float32", (tokens, 1)))
            gate = self.input("gate", ir.tensor_type("uint8", (2, 32, 34)))
            down = self.input("down", ir.tensor_type("uint8", (2, 1, 34)))
            hidden = ir.F.nn.routed_bank_gate_up(value, ids, gate, gate, weight_encoding="Q8_0",
                                                activation_quantization="none")
            result = ir.F.nn.routed_bank_down(hidden, ids, down, scores, weight_encoding="Q8_0",
                                             activation_quantization="none")
            self.function("main", (value, ids, scores, gate, down), (result,))

    bank = torch.ones((2, 32, 34), dtype=torch.uint8)
    bank[1, :, 2:] = 2
    bank[:, :, :2] = torch.tensor([1 / 32], dtype=torch.float16).view(torch.uint8)
    module = ir.verify_module(Routed(dialect="high_level", stage="imported", entry="main").build())
    result, = TorchEvaluator(DictWeightResolver({})).run(module, {
        "value": torch.tensor([[1.0] * 32, [2.0] * 32]),
        "ids": torch.tensor([[0], [1]], dtype=torch.int32), "scores": torch.tensor([[1.0], [0.5]]),
        "gate": bank, "down": bank[:, :1].contiguous(),
    })
    expected = torch.nn.functional.silu(torch.tensor([[1.0], [4.0]])) * torch.tensor([[1.0], [4.0]])
    torch.testing.assert_close(result, expected)


def test_k3_pack_weights_preserves_output_lanes_on_q8_block_scaled_matmul():
    from flagmega.targets.spacemit.k3.passes.pack_weights import pack_k3_weights

    class Q8VectorOut(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (1, 2048)))
            w = self.weight("v_proj", ir.tensor_type("uint8", (512, 2176)), source="memory", key="v_proj")
            scale = ir.F.builtin.splat_const(ir.tensor_type("float32", (512, 64)), 1.0)
            y = ir.F.math.block_scaled_matmul(
                x, w, scale,
                weight_block_n=1, weight_block_k=32, weight_encoding="Q8_0",
                activation_quantization="q8_0_rne_f32", output_lanes=(8,),
            )
            self.function("main", (x,), (y,))

    module = ir.verify_module(Q8VectorOut(dialect="high_level", stage="imported", entry="main").build())
    packed = ir.verify_module(pack_k3_weights(module))
    packed_ops = [n for n in packed.nodes if n.op == "spacemit_k3.packed_block_scaled_matmul"]
    assert len(packed_ops) == 1
    node = packed_ops[0]
    assert node.attrs["panel_kind"] == "q8_panel_v2"
    assert node.attrs["output_lanes"] == (8,)
    assert node.type == ir.tensor_type(ir.VectorType(ir.DType.FLOAT32, (8,)), (1, 64))


def test_k3_pack_weights_packs_fixed_m1_bf16_reduce_sum_gemv(monkeypatch):
    from flagmega.targets.spacemit.k3.passes.pack_weights import pack_k3_weights

    class FinalHcGemv(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (1, 8192)))
            w_down = self.weight("hc_down", ir.tensor_type("bfloat16", (256, 8192)), source="memory", key="hc_down")
            w_up = self.weight("hc_up", ir.tensor_type("bfloat16", (8192, 256)), source="memory", key="hc_up")
            d_f32 = ir.F.tensors.cast(w_down, "float32")
            d_out = ir.F.tensors.reshape(
                ir.F.math.reduce_sum(
                    ir.F.math.mul(ir.F.tensors.broadcast_to(x, shape=(256, 8192)), d_f32),
                    axes=(-1,), keep_dims=False,
                ),
                (1, 256),
            )
            u_f32 = ir.F.tensors.cast(w_up, "float32")
            u_out = ir.F.tensors.reshape(
                ir.F.math.reduce_sum(
                    ir.F.math.mul(ir.F.tensors.broadcast_to(d_out, shape=(8192, 256)), u_f32),
                    axes=(-1,), keep_dims=False,
                ),
                (1, 8192),
            )
            self.function("main", (x,), (u_out,))

    monkeypatch.setenv("FLAGMEGA_K3_Q8_BF16_PANELS", "1")
    module = ir.verify_module(FinalHcGemv(dialect="high_level", stage="imported", entry="main").build())
    packed = ir.verify_module(pack_k3_weights(module))
    packed_mm = [n for n in packed.nodes if n.op == "spacemit_k3.packed_matmul"]
    assert len(packed_mm) == 2
    assert {n.attrs["panel_kind"] for n in packed_mm} == {"dense_q8", "bf16_ime2_dual_q8"}
    assert not any(n.op == "math.reduce_sum" for n in packed.nodes)


def test_k3_machine_page_aligns_rdata_entries():
    from flagmega.targets.spacemit.k3.machine import SpacemitK3Machine

    options = SpacemitK3Machine().bufferization_options()
    spaces = {space.name: space for space in options.memory_spaces}
    assert spaces["workspace"].granularity == 64
    assert spaces["rdata"].granularity == 4096

