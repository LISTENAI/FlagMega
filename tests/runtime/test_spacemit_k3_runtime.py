# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end runtime, CLI, and serving tests for SpacemiT K3 native artifacts."""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.artifacts import serve_package as serve_pkg
from flagmega.cli import main as cli_main
from flagmega.codegen.cpp import backend as cpp_backend
from flagmega.codegen.cpp.platforms.spacemit.k3 import build as k3_build
from flagmega.compiler import Compiler
from flagmega.errors import RuntimeContractError
from flagmega.hosting.runtime_host import RuntimeHost, default_runtime_host
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.ops.core import construction_scope
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.options import CompileOptions
from flagmega.runtime import load as load_runtime
from flagmega.runtime.backends.cpp.platforms.spacemit.k3.runtime import (
    SpacemitK3CallGraphRuntime,
    create_spacemit_k3_runtime,
)
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.spacemit.hal import SpacemitDeviceHal
from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime
from flagmega.serving.backend import ArtifactBackend
from flagmega.serving.engine import TextGenerationEngine
from flagmega.io.checkpoint_storage import DictStorage, RawTensorMeta


def _patch_host_k3_builder(monkeypatch):
    """Compile generated K3 C++ with the local host C++20 compiler for CPU-only CI hosts."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Host C++20 compiler unavailable")

    def _local_build(source, output, include_dir, provenance):
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        argv = [
            compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
            "-DFTT_ARCH_SPACEMIT_K3", "-shared", "-fPIC",
            "-I", str(include_dir), str(source), "-o", str(output),
        ]
        subprocess.run(argv, check=True)
        provenance.update({"argv": argv, "host": "local-test-host"})
        return output

    monkeypatch.setattr(k3_build, "build_library", _local_build)
    monkeypatch.setattr(cpp_backend, "is_riscv_elf", lambda header, *, shared=True: True)
    monkeypatch.setattr(serve_pkg, "_is_riscv_elf_header", lambda header: True)


def _make_storage(tensors: dict[str, object]) -> DictStorage:
    return DictStorage(
        {},
        {
            key: RawTensorMeta(
                key=key,
                dtype_name=str(value.dtype).removeprefix("torch."),
                shape=tuple(int(dim) for dim in value.shape),
                source="memory",
            )
            for key, value in tensors.items()
        },
        tensors,
    )


def _compile_k3_artifact(module, artifact_dir: Path, *, checkpoint: DictStorage | None = None) -> Path:
    compiled = Compiler(CompileOptions(target="spacemit-k3", codegen_backend="cpp")).compile(module)
    return write_artifact(
        compiled.module,
        artifact_dir,
        target="spacemit-k3",
        codegen_backend="cpp",
        emit_executable=True,
        checkpoint=checkpoint,
    )


def _make_q8_weight(torch, rows: int, blocks: int):
    raw = bytearray()
    for row in range(rows):
        for block in range(blocks):
            scale = 0.0625 * (1 + ((row + block) % 3))
            raw.extend(struct.pack("<e", scale))
            for idx in range(32):
                val = ((row * 7 + block * 5 + idx * 3) % 15) - 7
                raw.append(val & 0xFF)
    return torch.tensor(list(raw), dtype=torch.uint8).reshape(rows, blocks * 34)


def test_spacemit_hal_discovery_and_device_validation():
    torch = pytest.importorskip("torch")
    hal = builtin_device_hal("spacemit-k3")
    assert isinstance(hal, SpacemitDeviceHal)
    assert hal.platform == "spacemit"
    assert hal.supports_target("spacemit-k3")
    assert not hal.supports_target("nvidia-sm90")
    assert not hal.supports_triton_step_graph("cpu")

    host = RuntimeHost.create_default()
    assert isinstance(host.resolve_hal("spacemit-k3"), SpacemitDeviceHal)
    assert isinstance(default_runtime_host().resolve_hal("spacemit-k3"), SpacemitDeviceHal)
    assert host.packages.resolve("tir_call_graph_cpp/v1", "spacemit-k3").factory is create_spacemit_k3_runtime
    assert host.packages.resolve("multi_bucket.tir_call_graph_cpp/v1", "spacemit-k3").factory is (
        SpacemitK3CallGraphRuntime
    )

    hal.validate_device(torch, "cpu", "spacemit-k3")
    props = hal.query_device_properties("cpu", "spacemit-k3")
    assert props.platform == "spacemit"
    assert props.sm_count >= 1
    assert props.warp_size == 1

    with pytest.raises(RuntimeContractError, match="CPU device"):
        hal.validate_device(torch, "cuda:0", "spacemit-k3")
    with pytest.raises(RuntimeContractError, match="CPU device"):
        hal.validate_device(torch, "not-a-device", "spacemit-k3")


def test_spacemit_k3_runtime_host_and_cli_run_with_packed_rdata(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    _patch_host_k3_builder(monkeypatch)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    activation = builder.var("activation", ir.tensor_type("float32", (1, 32)))
    weight = builder.weight("weight", ir.tensor_type("uint8", (4, 34)), key="linear.weight", source="memory")
    bias = builder.weight("bias", ir.tensor_type("float32", (1, 4)), key="linear.bias", source="memory")
    with construction_scope(builder):
        scale = ir.F.builtin.splat_const(ir.tensor_type("float32", (4, 1)), 1.0, name="linear_scale")
        proj = ir.F.math.block_scaled_matmul(
            activation, weight, scale,
            weight_encoding="Q8_0", weight_block_n=1, weight_block_k=32,
            activation_quantization="q8_0_rne_f32",
        )
        out = ir.F.math.add(proj, bias)
    builder.function("main", (activation,), (out,))
    module = builder.build(entry="main")

    q8_weight = _make_q8_weight(torch, rows=4, blocks=1)
    bias_tensor = torch.tensor([[0.25, -0.5, 0.75, 1.0]], dtype=torch.float32)
    checkpoint = _make_storage({"linear.weight": q8_weight, "linear.bias": bias_tensor})

    artifact_dir = tmp_path / "k3-q8-artifact"
    written = _compile_k3_artifact(module, artifact_dir, checkpoint=checkpoint)
    assert written == artifact_dir
    assert (artifact_dir / "assets" / "rdata.bin").is_file()
    assert (artifact_dir / "libflagmega_generated.so").is_file()

    assert cli_main(["artifact", "verify", str(artifact_dir), "--json"]) == 0

    x = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32).reshape(1, 32)
    decoded_w = decode_native_rows(q8_weight, "Q8_0").to(torch.float32)
    expected = x @ decoded_w.T + bias_tensor

    runtime = load_runtime(artifact_dir, device="cpu")
    try:
        assert isinstance(runtime, SpacemitK3CallGraphRuntime)
        runtime.prepare(x)
        actual = runtime.run(x)
        assert runtime.resource_report is not None
        assert runtime.resource_report["target"] == "spacemit-k3"
        assert runtime.resource_report["abi_version"] == 1
        assert torch.allclose(actual, expected, atol=2e-2, rtol=2e-2)
    finally:
        runtime.close()

    input_pt = tmp_path / "input.pt"
    output_pt = tmp_path / "output.pt"
    torch.save(x, input_pt)
    assert cli_main([
        "artifact", "run", str(artifact_dir),
        "--input", str(input_pt),
        "--device", "cpu",
        "--output", str(output_pt),
        "--json",
    ]) == 0
    cli_out = torch.load(output_pt, map_location="cpu", weights_only=True)
    assert torch.allclose(cli_out, expected, atol=2e-2, rtol=2e-2)


def test_spacemit_k3_runtime_dynamic_tokens(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    _patch_host_k3_builder(monkeypatch)

    tokens = ir.dim("tokens", minimum=1, maximum=4)
    tensor_t = ir.TensorType(ir.DType.FLOAT32, (tokens, ir.dim(8)))
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    lhs = builder.var("lhs", tensor_t)
    rhs = builder.var("rhs", tensor_t)
    with construction_scope(builder):
        out = ir.F.math.add(lhs, rhs)
    builder.function("main", (lhs, rhs), (out,))
    module = builder.build(entry="main")

    artifact_dir = tmp_path / "k3-dynamic-artifact"
    _compile_k3_artifact(module, artifact_dir)

    runtime = load_runtime(artifact_dir, device="cpu")
    try:
        for seq_len in (1, 3):
            a = torch.arange(seq_len * 8, dtype=torch.float32).reshape(seq_len, 8)
            b = torch.ones((seq_len, 8), dtype=torch.float32) * 2.5
            out_tensor = runtime.run(a, b)
            assert torch.equal(out_tensor, a + b)
    finally:
        runtime.close()


def test_spacemit_k3_serving_artifact_backend_and_engine(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    _patch_host_k3_builder(monkeypatch)

    vocab_size = 16
    config = PagedAttentionStateConfig(
        num_layers=1,
        num_kv_heads=1,
        head_dim=8,
        block_size=4,
        num_blocks=4,
        lanes=8,
        cache_dtype=ir.DType.BFLOAT16,
    )
    state_type = config.ref_type
    builder = ir.IRBuilder(
        dialect="high_level",
        stage="imported",
        metadata={"vocab_size": vocab_size, "num_layers": 1},
    )
    input_ids = builder.var("input_ids", ir.tensor_type("int32", (1,)))
    state = builder.var("state", state_type)
    table = builder.weight("logits_table", ir.tensor_type("float32", (vocab_size, vocab_size)),
                           key="logits_table", source="memory")
    k_val = builder.weight("k_val", ir.tensor_type("bfloat16", (1, 1, 8)), key="k_val", source="memory")
    with construction_scope(builder):
        logits = ir.F.nn.embedding(input_ids, table)
        layer_id = ir.F.builtin.splat_const(ir.tensor_type("int32", ()), 0)
        advance = ir.F.builtin.splat_const(ir.tensor_type("bool", ()), True)
        next_state = ir.F.nn.update_paged_attention_kv_cache(
            k_val, state, layer_id, advance, cache_kind="key", layout=("seq", "head", "dim"),
        )
        next_token = ir.F.nn.greedy_sample(logits)
    builder.function("main", (input_ids, state), (logits, next_token, next_state))
    module = builder.build(entry="main")

    # Deterministic token transition: input token t produces peak logit at (t + 1) % vocab_size.
    logits_table = torch.zeros((vocab_size, vocab_size), dtype=torch.float32)
    for tok in range(vocab_size):
        logits_table[tok, (tok + 1) % vocab_size] = 8.0
    checkpoint = _make_storage({
        "logits_table": logits_table,
        "k_val": torch.ones((1, 1, 8), dtype=torch.bfloat16),
    })

    artifact_dir = tmp_path / "k3-serving-artifact"
    _compile_k3_artifact(module, artifact_dir, checkpoint=checkpoint)

    backend = ArtifactBackend.load(artifact_dir, device="cpu", cuda_graph=False, warmups=1)
    try:
        info = backend.info()
        assert info["backend"] == "flagmega"
        assert info["device"] == "cpu"
        assert info["gpu"] is None
        assert info["cuda_graph"] is False
        assert info["vocab_size"] == vocab_size
        assert info["resource"]["target"] == "spacemit-k3"

        engine = TextGenerationEngine(backend, eos_token_ids={15})
        result = engine.generate([1, 2], max_new_tokens=4)
        assert list(result.token_ids) == [3, 4, 5, 6]
        assert backend.state.sequence_length == 5

        backend.reset()
        assert backend.length == 0
        assert backend.state.sequence_length == 0
    finally:
        backend.close()

    # Also verify CLI `flagmega artifact run --steps 2 --device cpu` on the stateful K3 artifact.
    tok_pt = tmp_path / "tok.pt"
    out_pt = tmp_path / "serving_cli_out.pt"
    torch.save(torch.tensor([4], dtype=torch.int32), tok_pt)
    assert cli_main([
        "artifact", "run", str(artifact_dir),
        "--input", str(tok_pt),
        "--device", "cpu",
        "--steps", "2",
        "--output", str(out_pt),
        "--json",
    ]) == 0
    cli_result = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert isinstance(cli_result, dict)
    assert int(cli_result["next_token"].item()) == 5
    assert int(cli_result["logits"].argmax(dim=-1).item()) == 5
    assert int(cli_result["seq_lens"].item()) == 2


def test_host_staged_multi_bucket_accepts_eager_static_decode(tmp_path):
    dummy_decode = SimpleNamespace(manifest={}, ir_module=None)
    dummy_prefill = SimpleNamespace(manifest={}, ir_module=None)

    def _build_runtime(decode_mode: str):
        manifest = {
            "target": "spacemit-k3",
            "anchor_bucket_id": "decode",
            "shared_readonly": {"segment_nbytes": 0},
            "max_workspace_nbytes": 0,
            "buckets": [
                {
                    "id": "decode",
                    "ranges": {"tokens": [1, 1]},
                    "runtime_dim_symbols": [],
                    "execution_mode": decode_mode,
                    "workspace_nbytes": 0,
                    "workspace_pools": {},
                },
                {
                    "id": "prefill",
                    "ranges": {"tokens": [2, 512]},
                    "runtime_dim_symbols": ["tokens"],
                    "execution_mode": "eager_dynamic",
                    "workspace_nbytes": 0,
                    "workspace_pools": {},
                },
            ],
        }
        abi = {"arguments": [], "dim_bounds": {"tokens": [1, 512]}}
        buckets = (
            (SimpleNamespace(id="decode", index=0), dummy_decode),
            (SimpleNamespace(id="prefill", index=1), dummy_prefill),
        )
        return HostStagedMultiBucketRuntime(tmp_path, manifest, None, abi, buckets)

    runtime = _build_runtime("eager_static")
    assert runtime.max_prefill_tokens == 512
    assert runtime.bucket_runtime("decode") is dummy_decode

    with pytest.raises(RuntimeContractError, match="Host staging"):
        _build_runtime("invalid_mode")


def test_spacemit_k3_hardware_detection_and_variant_matching(tmp_path):
    from flagmega.serving.hardware import _detect_spacemit_k3, resolve_hardware, select_matching_variant

    dt = tmp_path / "device-tree"
    dt.mkdir(parents=True)
    (dt / "compatible").write_bytes(b"spacemit,k3-pico-itx\x00")
    (dt / "model").write_bytes(b"SpacemiT K3 Pico ITX\x00")
    (tmp_path / "meminfo").write_text("MemTotal:       32828820 kB\n", encoding="utf-8")

    detected = _detect_spacemit_k3(machine="riscv64", proc_root=tmp_path)
    assert detected is not None
    assert detected.vendor == "spacemit"
    assert detected.target == "spacemit-k3"
    assert detected.hardware == "spacemit-k3"
    assert detected.device == "cpu"
    assert detected.device_name == "SpacemiT K3 Pico ITX"
    assert detected.vram_bytes == 32828820 * 1024

    assert _detect_spacemit_k3(machine="x86_64", proc_root=tmp_path) is None

    explicit = resolve_hardware(hardware="spacemit-k3")
    assert explicit.vendor == "spacemit"
    assert explicit.target == "spacemit-k3"
    assert explicit.device == "cpu"

    variants = [
        {
            "id": "nvidia-rtx5060ti-nvfp4",
            "hardware": ["nvidia-rtx5060ti"],
            "target": "nvidia-sm120",
            "quantization": "nvfp4",
            "revision": "nvidia-rtx5060ti-nvfp4",
        },
        {
            "id": "spacemit-k3-q4-k-m",
            "hardware": ["spacemit-k3"],
            "target": "spacemit-k3",
            "quantization": "q4_k_m",
            "revision": "spacemit-k3-q4-k-m",
            "backend": "cpp",
        },
    ]
    matched = select_matching_variant(variants, detected)
    assert matched["id"] == "spacemit-k3-q4-k-m"


def test_spacemit_k3_export_serve_and_publish_dry_run(tmp_path, monkeypatch):
    from flagmega.serving.publish import publish_artifact_to_hub
    from flagmega.serving.serve_export import export_serve_artifact

    torch = pytest.importorskip("torch")
    _patch_host_k3_builder(monkeypatch)

    vocab_size = 16
    config = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, block_size=4, num_blocks=4, lanes=8,
        cache_dtype=ir.DType.BFLOAT16,
    )
    builder = ir.IRBuilder(
        dialect="high_level", stage="imported", metadata={"vocab_size": vocab_size, "num_layers": 1},
    )
    input_ids = builder.var("input_ids", ir.tensor_type("int32", (1,)))
    state = builder.var("state", config.ref_type)
    table = builder.weight("logits_table", ir.tensor_type("float32", (vocab_size, vocab_size)),
                           key="logits_table", source="memory")
    k_val = builder.weight("k_val", ir.tensor_type("bfloat16", (1, 1, 8)), key="k_val", source="memory")
    with construction_scope(builder):
        logits = ir.F.nn.embedding(input_ids, table)
        layer_id = ir.F.builtin.splat_const(ir.tensor_type("int32", ()), 0)
        advance = ir.F.builtin.splat_const(ir.tensor_type("bool", ()), True)
        next_state = ir.F.nn.update_paged_attention_kv_cache(
            k_val, state, layer_id, advance, cache_kind="key", layout=("seq", "head", "dim"),
        )
        next_token = ir.F.nn.greedy_sample(logits)
    builder.function("main", (input_ids, state), (logits, next_token, next_state))
    module = builder.build(entry="main")

    logits_table = torch.zeros((vocab_size, vocab_size), dtype=torch.float32)
    for tok in range(vocab_size):
        logits_table[tok, (tok + 1) % vocab_size] = 8.0
    checkpoint = _make_storage({
        "logits_table": logits_table,
        "k_val": torch.ones((1, 1, 8), dtype=torch.bfloat16),
    })

    full_dir = tmp_path / "k3-full"
    serve_dir = tmp_path / "k3-serve"
    _compile_k3_artifact(module, full_dir, checkpoint=checkpoint)

    export_res = export_serve_artifact(full_dir, serve_dir, device="cpu", verify=True)
    assert export_res.output_dir == serve_dir
    rel_files = sorted(p.relative_to(serve_dir).as_posix() for p in serve_dir.rglob("*") if p.is_file())
    assert rel_files == ["artifact.json", "assets/rdata.bin", "libflagmega_generated.so"]

    backend = ArtifactBackend.load(serve_dir, device="cpu", cuda_graph=False, warmups=1)
    try:
        info = backend.info()
        assert info["device"] == "cpu"
        assert info["artifact_source_sha256"]
        engine = TextGenerationEngine(backend, eos_token_ids={15})
        result = engine.generate([2], max_new_tokens=3)
        assert list(result.token_ids) == [3, 4, 5]
    finally:
        backend.close()

    pub = publish_artifact_to_hub(
        full_dir,
        repo_id="FlagRelease/Qwen4-35B-A3B-FlagMega",
        hardware="spacemit-k3",
        quantization="q4_k_m",
        private=False,
        device="cpu",
        dry_run=True,
    )
    assert pub.dry_run is True
    assert pub.variant_id == "spacemit-k3-q4-k-m"
    assert pub.branch == "spacemit-k3-q4-k-m"
    assert pub.target == "spacemit-k3"


def test_spacemit_k3_runtime_registers_shared_pool_pointer(tmp_path, monkeypatch):
    """Compiled K3 libraries export flagmega_k3_shared_pool and expose it on _SHARED_POOL_REQUEST."""
    import torch

    from flagmega.runtime.backends.cpp.platforms.spacemit.k3 import runtime as k3_runtime

    if shutil.which("c++") is None and shutil.which("g++") is None and shutil.which("clang++") is None:
        pytest.skip("requires a C++ compiler")
    _patch_host_k3_builder(monkeypatch)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (4,)))
    w = builder.weight("w", ir.tensor_type("float32", (4,)), key="w", source="memory")
    with construction_scope(builder):
        y = ir.F.math.add(x, w)
    builder.function("main", (x,), (y,))
    module = builder.build(entry="main")
    ckpt = _make_storage({"w": torch.ones(4, dtype=torch.float32)})
    artifact_dir = tmp_path / "k3-shared-pool"
    _compile_k3_artifact(module, artifact_dir, checkpoint=ckpt)

    rt = load_runtime(artifact_dir)
    try:
        rt.load(device="cpu")
        x_in = torch.zeros(4, dtype=torch.float32)
        out = torch.empty(4, dtype=torch.float32)
        rt.prepare(x_in)
        rt.run_into(out, x_in)
        assert k3_runtime._SHARED_POOL_PTR != 0
        assert rt._launch_context is not None
        assert int(rt._launch_context.resolve(None, k3_runtime._SHARED_POOL_REQUEST)) == k3_runtime._SHARED_POOL_PTR
    finally:
        rt.close()


def test_spacemit_k3_runtime_advises_huge_pages_for_large_external_buffers(tmp_path, monkeypatch):
    """Preparing a K3 runtime advises huge pages on >=2 MiB external arguments and reuses arg_buffer."""
    import torch

    from flagmega.runtime.backends.cpp.platforms.spacemit.k3 import runtime as k3_runtime

    if shutil.which("c++") is None and shutil.which("g++") is None and shutil.which("clang++") is None:
        pytest.skip("requires a C++ compiler")
    _patch_host_k3_builder(monkeypatch)

    numel = 512 * 1024  # 2 MiB FP32
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (numel,)))
    w = builder.weight("w", ir.tensor_type("float32", (numel,)), key="w", source="memory")
    with construction_scope(builder):
        y = ir.F.math.add(x, w)
    builder.function("main", (x,), (y,))
    module = builder.build(entry="main")
    ckpt = _make_storage({"w": torch.ones(numel, dtype=torch.float32)})
    artifact_dir = tmp_path / "k3-hugepage-args"
    _compile_k3_artifact(module, artifact_dir, checkpoint=ckpt)

    advised = []
    monkeypatch.setattr(
        k3_runtime, "_advise_huge_pages", lambda addr, nbytes, **_kw: advised.append((addr, nbytes))
    )

    rt = load_runtime(artifact_dir)
    try:
        rt.load(device="cpu")
        x_in = torch.zeros(numel, dtype=torch.float32)
        out = torch.empty(numel, dtype=torch.float32)
        rt.prepare(x_in)
        assert rt._arg_buffer is not None
        assert (x_in.data_ptr(), numel * 4) in advised
        rt.run_into(out, x_in)
        assert float(out[0]) == 1.0
    finally:
        rt.close()


def test_spacemit_k3_binding_cache_skips_rebind_on_ping_pong_runtime_args(tmp_path, monkeypatch):
    """Non-dynamic K3 libraries reuse BindingCache across changing external argument pointers."""
    import torch

    if shutil.which("c++") is None and shutil.which("g++") is None and shutil.which("clang++") is None:
        pytest.skip("requires a C++ compiler")
    _patch_host_k3_builder(monkeypatch)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (4,)))
    w = builder.weight("w", ir.tensor_type("float32", (4,)), key="w", source="memory")
    with construction_scope(builder):
        y = ir.F.math.add(x, w)
    builder.function("main", (x,), (y,))
    module = builder.build(entry="main")
    ckpt = _make_storage({"w": torch.full((4,), 2.0, dtype=torch.float32)})
    artifact_dir = tmp_path / "k3-binding-cache"
    _compile_k3_artifact(module, artifact_dir, checkpoint=ckpt)

    rt = load_runtime(artifact_dir)
    try:
        rt.load(device="cpu")
        x1 = torch.ones(4, dtype=torch.float32)
        x2 = torch.full((4,), 3.0, dtype=torch.float32)
        out1 = torch.empty(4, dtype=torch.float32)
        out2 = torch.empty(4, dtype=torch.float32)
        rt.prepare(x1)
        rt.run_into(out1, x1)
        assert float(out1[0]) == 3.0

        from flagmega.runtime.backends.cpp.platforms.spacemit.k3 import runtime as k3_runtime

        calls = []
        orig_cb = rt._resolve_cb

        def spy_resolve(user, offset):
            calls.append(int(offset))
            return orig_cb(user, offset)

        wrapped = k3_runtime._RESOLVE_CALLBACK(spy_resolve)
        rt._resolve_cb = wrapped
        rt._launch_context.resolve = wrapped

        rt.run_into(out2, x2)
        assert float(out2[0]) == 5.0
        # Only shared_pool_request (and at most 1 cache sentinel) should be queried, never a full rebind.
        non_pool_calls = [off for off in calls if off != k3_runtime._SHARED_POOL_REQUEST]
        assert len(non_pool_calls) <= 1
    finally:
        rt.close()

