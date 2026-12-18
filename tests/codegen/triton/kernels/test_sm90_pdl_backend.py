# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from pathlib import Path
import re
import runpy

import pytest

from flagmega import ir
from flagmega.contracts.target import ModuleProfile
from flagmega.ir.serde.python_ir import load_module
from flagmega.optimize.generalization_gate import scan_source_hygiene
from flagmega.targets.nvidia.sm90.passes.form_pdl_backend import form_sm90_pdl_backend
from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import (
    DEFAULT_GEOMETRIES, Geometry, rms_lm_head_argmax_grid, rms_lm_head_argmax_workspaces,
    sm90_pdl_gemv_implementations, sm90_pdl_gemv_workspaces,
)


ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = ROOT / "examples/01-llama3.2-1b/nvidia-h800-bf16"
FUSED = {"nn.matmul_residual", "nn.rms_dense_matmul_glu", "nn.rms_lm_head_argmax"}


def model(*, expose_projection=False):
    class Decode(ir.Module):
        def forward(self):
            row = ir.tensor_type("bfloat16", (1, 16))
            matrix = ir.tensor_type("bfloat16", (16, 16))
            scale = ir.tensor_type("bfloat16", (16,))
            x, w, norm = (self.input(name, ty) for name, ty in (("x", row), ("w", matrix), ("norm", scale)))
            projected = ir.F.math.matmul(x, w, transpose_b=True, name="projected")
            hidden = ir.F.math.add(x, projected, name="hidden")
            normalized = ir.F.nn.rms_norm(hidden, norm, epsilon=1e-5, weight_bias=0.0)
            glu = ir.F.nn.dense_matmul_glu(normalized, w, w, name="glu")
            final = ir.F.nn.rms_norm(glu, norm, epsilon=1e-5, weight_bias=0.0)
            head = ir.F.math.matmul(final, w, transpose_b=True)
            logits = ir.F.tensors.cast(head, dtype="float32", name="logits")
            token = ir.F.nn.greedy_sample(logits, name="next_token")
            self.function("main", (x, w, norm), (logits, token, projected) if expose_projection else (logits, token))
    return Decode(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("expose_projection", (False, True))
@pytest.mark.parametrize("decomposed", (False, True))
def test_fusion_preserves_public_outputs(expose_projection, decomposed, tmp_path):
    module = model(expose_projection=expose_projection)
    if decomposed:
        from flagmega.passes.core.target_independent import decompose_complex_ops

        module = decompose_complex_ops(module)
        assert any(node.op == "nn.norm_apply" for node in module.nodes)
    assert form_sm90_pdl_backend(module) is module
    fused = form_sm90_pdl_backend(module, force=True)
    expected = FUSED - {"nn.matmul_residual"} if expose_projection else FUSED
    assert {node.op for node in fused.nodes} & FUSED == expected
    assert fused.functions == module.functions
    for name in ("logits", "next_token"):
        assert fused.node_map[name].type == module.node_map[name].type
    assert form_sm90_pdl_backend(fused, force=True) is fused
    checkpoint = tmp_path / "fused.py"
    ir.emit_module(fused, checkpoint)
    assert load_module(checkpoint).semantic_hash == fused.semantic_hash


@pytest.mark.parametrize("decomposed", (False, True))
def test_trusted_imported_checkpoint(decomposed):
    checkpoint = EXAMPLE / ".local/optimize/artifacts/imported.py"
    if not checkpoint.is_file():
        pytest.skip("Local trusted decode checkpoint is absent")
    source = load_module(checkpoint)
    if decomposed:
        from flagmega.passes.distributed.search.independent_task_domain import prepare_ordinary_decode
        from flagmega.passes.core.target_independent import decompose_complex_ops
        from flagmega.targets.nvidia.sm90.target import NvidiaSm90Target

        source = decompose_complex_ops(source)
        fused = prepare_ordinary_decode(source, NvidiaSm90Target().for_profile(ModuleProfile.from_module(source)))
        assert fused.metadata["sm90_pdl_ordinary_decode"] is True
        assert {"nn.rms_qkv_proj", "nn.rope_kv_cache_gqa_decode"} <= {node.op for node in fused.nodes}
    else:
        fused = form_sm90_pdl_backend(source, force=True)
    assert Counter(node.op for node in fused.nodes if node.op in FUSED) == {
        "nn.matmul_residual": 2, "nn.rms_dense_matmul_glu": 1, "nn.rms_lm_head_argmax": 1,
    }
    assert fused.functions == source.functions
    assert all(node.attrs["prefetch_residual"] for node in fused.nodes if node.op == "nn.matmul_residual")


@pytest.mark.parametrize("dependency", ("input", "same", "transitive", "independent", "shared_producer"))
def test_residual_prefetch_requires_an_earlier_producer(dependency):
    class Decode(ir.Module):
        def forward(self):
            row = ir.tensor_type("bfloat16", (1, 16))
            matrix = ir.tensor_type("bfloat16", (16, 16))
            x, other, w = (self.input(name, ty) for name, ty in (("x", row), ("other", row), ("w", matrix)))
            residual = ir.F.math.add(x, other)
            if dependency == "input":
                residual, value = x, other
            elif dependency == "same":
                value = residual
            elif dependency == "transitive":
                value = ir.F.math.add(ir.F.math.add(residual, x), other)
            elif dependency == "shared_producer":
                pair = ir.F.builtin.tuple(residual, x)
                residual = self.call("builtin.get_item", (pair,), row, attrs={"index": 0})
                value = self.call("builtin.get_item", (pair,), row, attrs={"index": 0})
            else:
                value = ir.F.math.add(x, x)
            projected = ir.F.math.matmul(value, w, transpose_b=True)
            out = ir.F.math.add(projected, residual)
            self.function("main", (x, other, w), (out,))

    module = Decode(dialect="high_level", stage="imported", entry="main").build()
    fused = form_sm90_pdl_backend(module, force=True)
    node, = (node for node in fused.nodes if node.op == "nn.matmul_residual")
    assert node.attrs["prefetch_residual"] is (dependency in ("input", "transitive"))


def test_hygiene():
    report = scan_source_hygiene(ROOT)
    assert not report["violations"]


@pytest.mark.parametrize("proof", (False, True))
@pytest.mark.parametrize("opt_in", (False, True))
def test_residual_prefetch_requires_proof_and_target_opt_in(monkeypatch, proof, opt_in):
    from dataclasses import replace
    from types import SimpleNamespace

    from flagmega.codegen.triton.candidates.core import TritonCandidateContext
    from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import (
        DEFAULT_GEOMETRIES, Sm90PdlGemvCandidateProvider, sm90_pdl_gemv_implementations,
    )

    fused = form_sm90_pdl_backend(model(), force=True)
    node, = (node for node in fused.nodes if node.op == "nn.matmul_residual")
    node = replace(node, attrs={**node.attrs, "prefetch_residual": proof})
    geometry = replace(DEFAULT_GEOMETRIES["residual_short"], prefetch_residual=opt_in)
    monkeypatch.setitem(DEFAULT_GEOMETRIES, "residual_short", geometry)
    implementations = SimpleNamespace(find=lambda *args, **kwargs: sm90_pdl_gemv_implementations())
    context = TritonCandidateContext(fused, None, {}, {}, {}, frozenset(), False, implementations)
    proposal = Sm90PdlGemvCandidateProvider().propose(node, context)
    candidate, = proposal.candidates
    assert candidate.parameters["allow_prefetch_residual"] is opt_in
    assert candidate.parameters["prefetch_residual"] is (proof and opt_in)


@pytest.mark.parametrize("sm_count", (132, 40, 16))
def test_grid_and_workspaces_use_target_topology(sm_count):
    from types import SimpleNamespace

    params = {"tile_n": 4, "ctas_per_sm": 6}
    topology = SimpleNamespace(sm_count=sm_count)
    n = 4 * sm_count * 8
    grid = rms_lm_head_argmax_grid(n, 4, sm_count, 6)
    assert grid == sm_count * 6
    assert rms_lm_head_argmax_grid(21, 4, sm_count, 6) == 6
    assert rms_lm_head_argmax_grid(4 * (sm_count * 12 - 2), 4, sm_count, 6, balance=True) == grid - 1
    workspaces = rms_lm_head_argmax_workspaces(n, params, topology)
    assert tuple(value["name"] for value in workspaces) == ("partial_max", "partial_index")
    assert all(value["type"].shape[0].fixed_value == grid for value in workspaces)
    sharded = rms_lm_head_argmax_workspaces(n, {**params, "sharded_ctas_per_sm": 8}, topology)
    assert all(value["type"].shape[0].fixed_value == sm_count * 8 for value in sharded)
    balanced = rms_lm_head_argmax_workspaces(
        4 * (sm_count * 12 - 2), {**params, "balance_grid": True}, topology,
    )
    assert all(value["type"].shape[0].fixed_value == grid - 1 for value in balanced)
    *partials, counter = rms_lm_head_argmax_workspaces(n, {**params, "work_queue": True}, topology)
    assert tuple(partials) == workspaces
    assert counter == {"name": "tile_counter", "type": ir.tensor_type("int32", (1,)), "alignment": 128,
                       "memory_space": "workspace", "lifetime": "persistent_zeroed"}

    queued = {**params, "work_queue": True}
    assert sm90_pdl_gemv_workspaces("rms_lm_head_argmax", n, queued, topology) == (*partials, counter)
    for variant in ("matmul_residual", "rms_dense_matmul_glu"):
        assert sm90_pdl_gemv_workspaces(variant, n, queued, topology) == ()
        assert sm90_pdl_gemv_workspaces(variant, n, {**queued, "persistent": True}, topology) == (
            {**counter, "type": ir.tensor_type("int32", (2,))},
        )


@pytest.mark.parametrize("sm_count", (132, 40, 16))
def test_default_glu_launch_covers_each_output_tile(sm_count):
    from types import SimpleNamespace

    from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import (
        plan_sm90_pdl_gemv_task_launch, sm90_pdl_gemv_implementations,
    )

    implementation, = (
        impl for impl in sm90_pdl_gemv_implementations() if impl.variant == "rms_dense_matmul_glu"
    )
    params = implementation.parameters
    tile = params["tile_n"]
    result = ir.tensor_type("bfloat16", (1, tile * 113))
    launch = plan_sm90_pdl_gemv_task_launch(
        implementation, semantic_attrs={}, resolved_parameters={}, result_type=result,
        input_types=(), capability=None, topology=SimpleNamespace(sm_count=sm_count),
    )
    expected = rms_lm_head_argmax_grid(
        tile * 113, tile, sm_count, params["ctas_per_sm"], balance=params.get("balance_grid", False),
    ) if params.get("persistent", False) else 113
    assert launch.task_count == expected


def test_benchmark_sharded_geometry_overrides():
    pytest.importorskip("torch")
    bench = runpy.run_path(str(EXAMPLE / "benchmark/kernels/bench_sm90_pdl_backend.py"))
    resolve = bench["resolve_geometry"]
    geometry = Geometry(4, 256, maxnreg=80, ctas_per_sm=7, sharded_ctas_per_sm=8, sharded_maxnreg=64)
    assert (resolve(geometry, True).ctas_per_sm, resolve(geometry, True).maxnreg) == (8, 64)
    assert resolve(geometry, False) == geometry
    assert resolve(Geometry(4, 256), True) == Geometry(4, 256)


@pytest.mark.parametrize("release_early", (False, True))
def test_backend_rejects_invalid_release_mode(release_early):
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import sm90_pdl_gemv_call
    from flagmega.errors import CodegenError

    raw = {"variant": "matmul_residual", "parameters": {"release_mode": "invalid", "release_early": release_early}}
    with pytest.raises(CodegenError, match="Invalid SM90 PDL GEMV release mode"):
        sm90_pdl_gemv_call(raw)


@pytest.mark.parametrize(("variant", "fourth_weight"), (
    ("rms_dense_matmul_glu", "fourth_gate"),
    ("rms_lm_head_argmax", "fourth"),
))
def test_backend_renders_four_k_tiles_before_pdl_wait(variant, fourth_weight):
    pytest.importorskip("triton")
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import render_kernel

    source = render_kernel(variant, persistent=True).src
    before, after = source.split(f"{variant}_gdc_wait()", 1)
    assert f"{fourth_weight} = {variant}_weight" in before and "cols + 3 * BK" in before
    assert f"{fourth_weight} = {variant}_weight" in after


@pytest.mark.parametrize("variant,persistent", (
    ("matmul_residual", False), ("rms_dense_matmul_glu", False),
    ("rms_dense_matmul_glu", True), ("rms_lm_head_argmax", True),
))
def test_post_fma_renders_release_in_projection_epilogue(variant, persistent):
    pytest.importorskip("triton")
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import render_kernel

    source = render_kernel(variant, persistent=persistent, release_mode="post_fma").src
    releases = list(re.finditer(rf"{variant}_gdc_launch_dependents\(\)", source))
    two_paths = not persistent and variant in ("matmul_residual", "rms_dense_matmul_glu")
    assert len(releases) == (2 if two_paths else 1)
    start = 0
    for release in releases:
        assert "tl.fma(" in source[start:release.start()]
        until_store = source[release.end():].split("tl.store(", 1)[0]
        assert "tl.fma(" not in until_store
        if persistent:
            assert "if PDL and next_tile >= tiles:" in source[release.start() - 90:release.start()]
        start = release.end()


@pytest.mark.gpu
def test_rendered_kernels_sm90():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires NVIDIA SM90")
    bench = runpy.run_path(str(EXAMPLE / "benchmark/kernels/bench_sm90_pdl_backend.py"))
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    generator = torch.Generator(device="cuda").manual_seed(41)

    def rand(*shape):
        return 0.1 * torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    x, weight, norm, skip = rand(1, 256), rand(28, 256), rand(256), rand(1, 28)
    y = torch.empty_like(skip)
    for geometry in (
        Geometry(2, 512, 2, collaborative=True),
        Geometry(4, 256),
        Geometry(4, 64, 2, prefetch_k=4, release_early=True),
    ):
        compiled = bench["launch"]("matmul_residual", (x, weight, skip, y), 28, 256, geometry,
                                   pdl=True, sm_count=sm_count)
        bench["assembly_gate"](compiled, pdl=True)
        bench["compare"](y, (bench["projection"](x, weight) + skip.float()).to(x.dtype), "residual")

    geometry = Geometry(4, 256)
    up = rand(28, 256)
    compiled = bench["launch"]("rms_dense_matmul_glu", (x, norm, weight, up, y), 28, 256, geometry,
                               pdl=True, sm_count=sm_count)
    bench["assembly_gate"](compiled, pdl=True, norm=True)
    normalized = bench["rms"](x, norm, 1e-5)
    gate = torch.nn.functional.silu(bench["projection"](normalized, weight)).to(x.dtype).float()
    bench["compare"](y, (gate * bench["projection"](normalized, up)).to(x.dtype), "glu")
    bench["tie_gate"](sm_count)


@pytest.mark.gpu
@pytest.mark.parametrize("warp_norm,persistent", ((True, False), (False, True)))
def test_rms_glu_prefetch_and_normalization_sm90(warp_norm, persistent):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires NVIDIA SM90")
    bench = runpy.run_path(str(EXAMPLE / "benchmark/kernels/bench_sm90_pdl_backend.py"))
    generator = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return 0.1 * torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    k, n = 520, 30
    x, norm, gate, up = rand(1, k), rand(k), rand(n, k), rand(n, k)
    out = torch.empty((1, n), device="cuda", dtype=torch.bfloat16)
    geometry = Geometry(2, 256, 2, prefetch_k=2, ctas_per_sm=2, warp_norm=warp_norm, persistent=persistent)
    compiled = bench["launch"]("rms_dense_matmul_glu", (x, norm, gate, up, out), n, k, geometry,
                               pdl=True, sm_count=1)
    bench["assembly_gate"](compiled, pdl=True, norm=True, warp_norm=warp_norm)
    normalized = bench["rms"](x, norm, 1e-5)
    activated = torch.nn.functional.silu(bench["projection"](normalized, gate)).to(x.dtype).float()
    bench["compare"](out, (activated * bench["projection"](normalized, up)).to(x.dtype), "glu")


def test_grouped_glu_prefetches_next_group_before_store():
    pytest.importorskip("triton")
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import render_kernel

    source = render_kernel("rms_dense_matmul_glu", release_mode="post_fma").src
    group = source.split("for group in tl.range(TN // ROW_TILE):", 1)[1]
    reduction = group.index("up_sum = tl.sum(up_acc, 1)")
    release = group.index("rms_dense_matmul_glu_gdc_launch_dependents()")
    prefetch = group.index("next_rows_2d =")
    store = group.index("tl.store(")
    assert reduction < release < prefetch < store
    assert "if group != 0:" not in group


@pytest.mark.gpu
@pytest.mark.parametrize("sharded", (False, True))
@pytest.mark.parametrize("geometry_name", ("default", "grouped"))
def test_glu_prefetch_graph_replays_with_distinct_rows(sm90_backend, sharded, geometry_name):
    torch, bench = sm90_backend
    geometry = DEFAULT_GEOMETRIES["rms_dense_matmul_glu"]
    if geometry_name == "grouped":
        geometry = Geometry(8, 256, 4, 80, prefetch_k=2, unroll=2, norm_mode="smem_1bar",
                            cache_mode="no_alloc_128b", release_mode="post_fma", sharded_maxnreg=64)

    n, k = 8192, 2048
    device = "cuda"
    x = torch.ones((1, k), device=device, dtype=torch.bfloat16)
    norm = torch.ones_like(x)
    rows = torch.arange(n, device=device, dtype=torch.int32)
    gate_scale = ((rows % 11 + 1) / 16).to(x.dtype)
    up_scale = ((rows % 7 + 1) / 8).to(x.dtype)
    gate = (gate_scale[:, None] / k).expand(n, k).contiguous()
    up = (up_scale[:, None] / k).expand(n, k).contiguous()
    out = torch.empty((1, n), device=device, dtype=x.dtype)
    shards = torch.full((32,), k / 32, device=device, dtype=torch.float32)
    counter = torch.zeros(2, device=device, dtype=torch.int32)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    args = (x, norm, gate, up, out, *((counter,) if geometry.work_queue else ()),
            *((shards,) if sharded else ()))

    def run():
        return bench["launch"]("rms_dense_matmul_glu", args, n, k, geometry, pdl=True,
                               sm_count=sm_count, sharded_sum_input=sharded)

    kernel = run()
    evidence = bench["assembly_gate"](kernel, pdl=True, norm=True, sharded_sum_input=sharded)
    resolved = bench["resolve_geometry"](geometry, sharded)
    assert evidence["registers"] <= resolved.maxnreg
    if geometry.persistent:
        tasks = rms_lm_head_argmax_grid(n, geometry.tile_n, sm_count, resolved.ctas_per_sm,
                                       balance=geometry.balance_grid)
        assert tasks <= bench["residency"](tasks, sm_count, evidence["registers"],
                                            geometry.num_warps)["register_ctas_per_sm"] * sm_count
    expected = (torch.nn.functional.silu(gate_scale.float()).to(x.dtype).float() * up_scale.float()).to(x.dtype)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out[0], expected)
        assert not counter.any()


@pytest.mark.gpu
@pytest.mark.parametrize("geometry", (
    Geometry(4, 256, 2, 64, ctas_per_sm=4, cache_mode="l2_256b",
             norm_mode="smem_1bar", work_queue=True, release_mode="late"),
    Geometry(4, 256, 2, 64, ctas_per_sm=4, cache_mode="l2_256b",
             norm_mode="smem_1bar", work_queue=True, release_mode="post_fma"),
    pytest.param(DEFAULT_GEOMETRIES["rms_lm_head_argmax"], id="decode-default"),
    pytest.param(Geometry(8, 256, maxnreg=80, ctas_per_sm=6, prefetch_k=3, unroll=2,
                          cache_mode="no_alloc_ef_128b", norm_mode="smem_1bar", work_queue=True,
                          work_queue_reserve=0, release_mode="final_tile"), id="full-slot"),
))
def test_lm_head_queue_resets_across_graph_replays(geometry):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires NVIDIA SM90")
    bench = runpy.run_path(str(EXAMPLE / "benchmark/kernels/bench_sm90_pdl_backend.py"))
    n, k = (72, 2048) if geometry.cache_mode == "no_alloc_ef_128b" else (68, 512)
    if geometry.work_queue_reserve == 0:
        n = (2 * geometry.ctas_per_sm + 1) * geometry.tile_n
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((n, k), device="cuda", dtype=x.dtype)
    weight[[3, 60, 67]] = 1
    norm = torch.ones_like(x)
    logits = torch.empty((1, n), device="cuda", dtype=torch.float32)
    token = torch.empty((1,), device="cuda", dtype=torch.int32)
    counter = torch.zeros_like(token)
    tasks = rms_lm_head_argmax_grid(n, geometry.tile_n, 1, geometry.ctas_per_sm, balance=geometry.balance_grid)
    peaks, ids = bench["Backend"]._scratch(tasks)
    kwargs = dict(pdl=True, sm_count=1)

    def run():
        body = bench["launch"]("rms_lm_head_argmax", (x, norm, weight, logits, peaks, ids, counter),
                               n, k, geometry, **kwargs)
        merge = bench["launch"]("rms_lm_head_argmax", (peaks, ids, token, counter),
                                n, k, geometry, phase="merge", **kwargs)
        return body, merge

    body, merge = run()
    assert body.asm["ptx"].count("griddepcontrol.launch_dependents;") == 1
    bench["assembly_gate"](body, pdl=True, norm=True)
    if geometry.cache_mode == "no_alloc_ef_128b":
        before_wait = body.asm["ptx"].partition("griddepcontrol.wait;")[0]
        assert "createpolicy.fractional.L2::evict_first.b64" in before_wait
        assert "ld.global.L1::no_allocate.L2::128B.L2::cache_hint.v4.b32" in before_wait
    bench["assembly_gate"](merge, pdl=True, merge=True)
    expected = bench["projection"](bench["rms"](x, norm, 1e-5), weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        logits.fill_(float("nan"))
        token.fill_(-1)
        graph.replay()
        assert torch.equal(logits, expected)
        assert token.item() == 3
        assert counter.item() == 0


@pytest.mark.gpu
@pytest.mark.parametrize("variant,collaborative", (
    ("matmul_residual", False), ("matmul_residual", True), ("rms_dense_matmul_glu", False),
))
def test_persistent_queue_shards_reset_across_graph_replays(variant, collaborative):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires NVIDIA SM90")
    bench = runpy.run_path(str(EXAMPLE / "benchmark/kernels/bench_sm90_pdl_backend.py"))
    n, k = 36, 768
    generator = torch.Generator(device="cuda").manual_seed(43)

    def rand(*shape):
        return 0.1 * torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    x, weight, residual, out = rand(1, k), rand(n, k), rand(1, n), rand(1, n)
    geometry = Geometry(2, 256, 2, ctas_per_sm=4, prefetch_k=2, collaborative=collaborative,
                        persistent=True, work_queue=True, norm_mode="smem_1bar",
                        cache_mode="no_alloc_ef_256b")
    counter = torch.zeros(2, device="cuda", dtype=torch.int32)
    produces_shards = variant == "matmul_residual"
    options = dict(pdl=True, sm_count=1, prefetch_residual=produces_shards,
                   sharded_sum_output=produces_shards, sharded_sum_input=not produces_shards)
    if produces_shards:
        shards = torch.zeros(32, device="cuda")
        args = (x, weight, residual, out)
        expected = (bench["projection"](x, weight) + residual.float()).to(x.dtype)
    else:
        norm, up = rand(k), rand(n, k)
        shards = torch.full((32,), x.float().square().sum().item() / 32, device="cuda")
        args = (x, norm, weight, up, out)
        normalized = bench["rms"](x, norm, 1e-5)
        gate = torch.nn.functional.silu(bench["projection"](normalized, weight)).to(x.dtype).float()
        expected = (gate * bench["projection"](normalized, up)).to(x.dtype)
    compiled = bench["launch"](variant, (*args, counter, shards), n, k, geometry, **options)
    bench["assembly_gate"](compiled, pdl=True, norm=not produces_shards, activation_prefetch=produces_shards)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bench["launch"](variant, (*args, counter, shards), n, k, geometry, **options)
    for _ in range(3):
        out.fill_(float("nan"))
        if produces_shards:
            shards.zero_()
        graph.replay()
        bench["compare"](out, expected, variant)
        assert counter.count_nonzero().item() == 0
        if produces_shards:
            torch.testing.assert_close(shards.sum(), out.float().square().sum())


@pytest.fixture
def sm90_backend():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires NVIDIA SM90")
    bench = runpy.run_path(str(EXAMPLE / "benchmark/kernels/bench_sm90_pdl_backend.py"))
    return torch, bench


@pytest.mark.gpu
@pytest.mark.parametrize("unroll", (2, 4))
@pytest.mark.parametrize("release_mode,k,register_norm,split_mid_k", (
    ("mid_k", 256, True, True), ("mid_k", 256, False, True),
    ("mid_k", 2048, False, True), ("mid_k", 2048, False, False),
    ("penultimate_k", 256, True, True), ("penultimate_k", 256, False, True),
    ("penultimate_k", 2048, False, True), ("penultimate_k", 2048, False, False),
    ("k6", 256, True, True), ("k6", 2048, False, False),
    ("late", 256, True, True), ("late", 2048, False, True),
    ("post_fma", 256, True, True), ("post_fma", 2048, False, True),
))
def test_persistent_glu_releases_on_last_tile(sm90_backend, unroll, release_mode, k, register_norm, split_mid_k):
    torch, bench = sm90_backend
    n = 40
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    norm = torch.ones_like(x)
    gate = torch.full((n, k), 1 / k, device=x.device, dtype=x.dtype)
    up = gate.clone()
    out = torch.empty((1, n), device=x.device, dtype=x.dtype)
    maxnreg = 80 if release_mode in ("mid_k", "k6") else 96
    geometry = Geometry(8, 256, 8, maxnreg, ctas_per_sm=2, persistent=True, unroll=unroll,
                        norm_mode="smem_1bar", release_mode=release_mode, register_norm=register_norm,
                        split_mid_k=split_mid_k)
    kernel = bench["launch"]("rms_dense_matmul_glu", (x, norm, gate, up, out), n, k, geometry,
                             pdl=True, sm_count=1)
    gate_condition = "next_tile >= tiles"
    if not split_mid_k:
        release_step = {"mid_k": "mid_step", "k6": "k6_step", "penultimate_k": "penult_step"}[release_mode]
        gate_condition = f"step == {release_step} and {gate_condition}"
    assert f"if PDL and {gate_condition}:" in kernel.src.fn.src
    assert kernel.asm["ptx"].count("griddepcontrol.launch_dependents;") == 1
    bench["assembly_gate"](kernel, pdl=True, norm=True)
    expected = torch.nn.functional.silu(torch.ones_like(out, dtype=torch.float32)).to(out.dtype)
    assert torch.equal(out, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("release_mode,cache_mode", (
    ("early", "no_alloc_ef_256b"), ("mid_k", "no_alloc_ef_256b"),
    ("penultimate_k", "no_alloc_ef_256b"), ("late", "no_alloc_ef_256b"),
    ("k6", "no_alloc_128b"), ("k6", "no_alloc_ef_128b"),
))
def test_short_residual_prefetches_all_four_weight_tiles(sm90_backend, release_mode, cache_mode):
    torch, bench = sm90_backend
    n, k = 32, 2048
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.full((n, k), 1 / k, device=x.device, dtype=x.dtype)
    residual = torch.ones((1, n), device=x.device, dtype=x.dtype)
    out = torch.empty_like(residual)
    geometry = Geometry(4, 512, 4, 112, prefetch_k=4, prefetch_residual=True,
                        cache_mode=cache_mode, release_mode=release_mode)
    kernel = bench["launch"]("matmul_residual", (x, weight, residual, out), n, k, geometry,
                             pdl=True, sm_count=1)
    evidence = bench["assembly_gate"](kernel, pdl=True, activation_prefetch=True)
    assert evidence["sass_pre_acqbulk_weight_ldgs"] == 8
    after = kernel.asm["ptx"].split("griddepcontrol.wait;", 1)[1]
    assert all(not re.search(r"ld\.global[^\n]*\.v4\.b32", line) or ".L1::evict_last" in line
               for line in after.splitlines())
    assert torch.equal(out, torch.full_like(out, 2))


@pytest.mark.gpu
def test_collaborative_one_row_prefetch_and_shard_reset(sm90_backend):
    torch, bench = sm90_backend
    n, k = 24, 8192
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.full((n, k), 1 / k, device=x.device, dtype=x.dtype)
    residual = torch.ones((1, n), device=x.device, dtype=x.dtype)
    out = torch.empty_like(residual)
    counter = torch.zeros(2, device=x.device, dtype=torch.int32)
    shards = torch.zeros(32, device=x.device, dtype=torch.float32)
    geometry = Geometry(1, 1024, 4, 64, collaborative=True, persistent=True, work_queue=True,
                        ctas_per_sm=7, prefetch_k=2, prefetch_residual=True, unroll=2, release_mode="mid_k")

    def run():
        return bench["launch"]("matmul_residual", (x, weight, residual, out, counter, shards), n, k, geometry,
                               pdl=True, sm_count=1, sharded_sum_output=True)

    kernel = run()
    assert "if PDL and next_tile >= tiles:" in kernel.src.fn.src
    bench["assembly_gate"](kernel, pdl=True, activation_prefetch=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        shards.zero_()
        run()
    for _ in range(3):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, torch.full_like(out, 2))
        assert shards.sum().item() == 4 * n
        assert counter.count_nonzero().item() == 0


@pytest.mark.gpu
def test_default_geometries_pass_both_assembly_gates(sm90_backend):
    torch, bench = sm90_backend
    if not bench["CHECKPOINT"].is_dir():
        pytest.skip("Local trusted checkpoint is absent")
    with torch.inference_mode():
        backend = bench["Backend"](bench["CHECKPOINT"])
        geometries = {role: bench["DEFAULT_GEOMETRIES"][key] for role, key in bench["KEYS"].items()}
        for sharded in (False, True):
            _, assembly, _ = backend.build(geometries, True, sharded=sharded, one_wave=True)
            for kernels in assembly.values():
                for evidence in kernels:
                    assert evidence["spills"] == evidence["ptxas_spill_bytes"] == evidence["convert_layout_count"] == 0


@pytest.mark.gpu
@pytest.mark.parametrize("warps,persistent,release_mode,cache_mode", (
    (4, True, "early", "no_alloc_ef_256b"),
    (8, True, "early", "no_alloc_ef_256b"),
    (4, False, "early", "no_alloc_256b"),
    (8, False, "mid_k", "no_alloc_ef_128b"),
    (8, False, "k6", "no_alloc_ef_128b"),
    (8, False, "post_fma", "no_alloc_128b"),
    (8, False, "post_fma", "no_alloc_ef_128b"),
    (8, False, "late", "no_alloc_128b"),
))
def test_sharded_glu_prefetch_two_at_sixty_four_registers(
    sm90_backend, warps, persistent, release_mode, cache_mode,
):
    torch, bench = sm90_backend
    n, k = 8192, 2048
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    norm = torch.ones_like(x)
    gate = torch.full((n, k), 1 / k, device=x.device, dtype=x.dtype)
    up = torch.full_like(gate, 2 / k)
    out = torch.empty((1, n), device=x.device, dtype=x.dtype)
    shards = torch.full((32,), k / 32, device=x.device, dtype=torch.float32)
    counter = torch.zeros(2, device=x.device, dtype=torch.int32)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    tile_n = warps if persistent else 8
    geometry = Geometry(tile_n, 256, warps, 64, prefetch_k=2, unroll=2,
                        ctas_per_sm=32 // warps, persistent=persistent, work_queue=persistent,
                        balance_grid=persistent, norm_mode="smem_1bar",
                        cache_mode=cache_mode, release_mode=release_mode)
    args = (x, norm, gate, up, out, *((counter,) if persistent else ()), shards)

    def run():
        return bench["launch"]("rms_dense_matmul_glu", args, n, k, geometry, pdl=True,
                               sm_count=sm_count, sharded_sum_input=True)

    kernel = run()
    evidence = bench["assembly_gate"](kernel, pdl=True, norm=True, sharded_sum_input=True)
    assert evidence["registers"] <= 64
    assert evidence["barriers"] == (5 if persistent else 1)
    ptx = kernel.asm["ptx"]
    assert ptx.count("griddepcontrol.launch_dependents;") == 1
    if cache_mode.endswith("128b"):
        assert "L2::128B" in ptx.partition("griddepcontrol.wait;")[0]
    expected = 2 * torch.nn.functional.silu(torch.ones_like(out, dtype=torch.float32)).to(out.dtype)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph._zeroed = [counter]
    for _ in range(3):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, expected)
        bench["check_reset"](graph)


@pytest.mark.gpu
@pytest.mark.parametrize("collaborative,depth,expected_loads,release_mode,cache_mode", (
    *((collaborative, depth, expected_loads, mode, "no_alloc_256b")
      for collaborative, depth, expected_loads in ((False, 4, 8), (True, 3, 6))
      for mode in ("mid_k", "penultimate_k", "late")),
    (True, 3, 6, "k6", "no_alloc_128b"),
    (True, 3, 6, "k6", "no_alloc_ef_128b"),
    (True, 3, 6, "k5", "no_alloc_128b"),
    (True, 3, 6, "penultimate_k", "no_alloc_ef_128b"),
    (True, 3, 6, "post_fma", "no_alloc_128b"),
))
def test_long_residual_prefetches_requested_depth(
    sm90_backend, collaborative, depth, expected_loads, release_mode, cache_mode,
):
    torch, bench = sm90_backend
    n, k = 2048, 8192
    x = torch.arange(1, 17, device="cuda", dtype=torch.float32).repeat_interleave(512)[None, :]
    x = x.to(torch.bfloat16)
    weight = (x / k).expand(n, k).contiguous()
    residual = torch.ones((1, n), device=x.device, dtype=x.dtype)
    out = torch.empty_like(residual)
    shards = torch.zeros(32, device=x.device, dtype=torch.float32)
    geometry = Geometry(2 if collaborative else 4, 1024 if collaborative else 512, 4, 64,
                        collaborative=collaborative, prefetch_k=depth, prefetch_residual=True,
                        cache_mode=cache_mode, unroll=2, release_mode=release_mode,
                        split_mid_k=release_mode != "k5")
    options = dict(pdl=True, sm_count=torch.cuda.get_device_properties(0).multi_processor_count)
    args = (x, weight, residual, out)
    kernel = bench["launch"]("matmul_residual", (*args, shards), n, k, geometry,
                             sharded_sum_output=True, **options)
    evidence = bench["assembly_gate"](kernel, pdl=True, activation_prefetch=True)
    assert evidence["sass_pre_acqbulk_weight_ldgs"] == expected_loads
    assert evidence["registers"] <= 64
    if cache_mode.endswith("128b"):
        assert "L2::128B" in kernel.asm["ptx"].partition("griddepcontrol.wait;")[0]
    expected = (bench["projection"](x, weight) + residual.float()).to(out.dtype)
    assert torch.equal(out, expected)
    assert shards.sum().item() == out.float().square().sum().item()
    if not collaborative:
        unsharded = bench["launch"]("matmul_residual", args, n, k, geometry, **options)
        assert bench["assembly_gate"](unsharded, pdl=True, activation_prefetch=True)["barriers"] == 0
        assert evidence["barriers"] == 2


@pytest.mark.gpu
@pytest.mark.parametrize("warps,expected_loads,release_mode,prefetch_residual", (
    (4, 16, "early", True), (8, 8, "early", True),
    (4, 16, "post_fma", True), (4, 16, "post_fma", False),
))
def test_short_residual_wide_tile_prefetch_count(
    sm90_backend, warps, expected_loads, release_mode, prefetch_residual,
):
    torch, bench = sm90_backend
    n, k = 2048, 2048
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.full((n, k), 1 / k, device=x.device, dtype=x.dtype)
    residual = torch.ones((1, n), device=x.device, dtype=x.dtype)
    out = torch.empty_like(residual)
    shards = torch.zeros(32, device=x.device, dtype=torch.float32)
    geometry = Geometry(8, 512, warps, 144, prefetch_k=4, unroll=4,
                        sharded_maxnreg=128 if warps == 4 else 112,
                        prefetch_residual=prefetch_residual, release_mode=release_mode,
                        cache_mode="no_alloc_128b" if release_mode == "post_fma" else "evict_first")
    kernel = bench["launch"]("matmul_residual", (x, weight, residual, out, shards), n, k, geometry,
                             pdl=True, sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
                             sharded_sum_output=True)
    evidence = bench["assembly_gate"](kernel, pdl=True, activation_prefetch=prefetch_residual)
    assert evidence["sass_pre_acqbulk_weight_ldgs"] == expected_loads
    assert evidence["registers"] <= geometry.sharded_maxnreg
    assert torch.equal(out, torch.full_like(out, 2))
    assert shards.sum().item() == 4 * n


@pytest.mark.gpu
@pytest.mark.parametrize("tile_n,warps,maxnreg,ctas_per_sm,prefetch_k,unroll,cache_mode", (
    (16, 8, 80, 3, 1, 1, "no_alloc_ef_256b"),
    (16, 8, 128, 2, 2, 2, "no_alloc_ef_256b"),
    (8, 4, 80, 6, 1, 1, "no_alloc_128b"),
    (4, 4, 80, 6, 2, 2, "no_alloc_ef_128b"),
))
def test_glu_tile_and_cache_geometries(sm90_backend, tile_n, warps, maxnreg, ctas_per_sm,
                                      prefetch_k, unroll, cache_mode):
    torch, bench = sm90_backend
    n, k = tile_n * 17, 2048
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    gate = torch.full((n, k), 1 / k, device=x.device, dtype=x.dtype)
    out = torch.empty((1, n), device=x.device, dtype=x.dtype)
    shards = torch.full((32,), k / 32, device=x.device, dtype=torch.float32)
    geometry = Geometry(tile_n, 256, warps, maxnreg, ctas_per_sm=ctas_per_sm, persistent=True,
                        prefetch_k=prefetch_k, unroll=unroll, norm_mode="smem_1bar",
                        cache_mode=cache_mode, release_mode="late")
    for sharded in (False, True):
        args = (x, x, gate, gate, out, *((shards,) if sharded else ()))
        kernel = bench["launch"]("rms_dense_matmul_glu", args, n, k, geometry, pdl=True, sm_count=2,
                                 sharded_sum_input=sharded)
        stats = bench["assembly_gate"](kernel, pdl=True, norm=True, sharded_sum_input=sharded)
        assert stats["registers"] <= maxnreg
        assert stats["sass_pre_acqbulk_weight_ldgs"] > 0
        if cache_mode.endswith("128b"):
            assert "L2::128B" in kernel.asm["ptx"].partition("griddepcontrol.wait;")[0]
        expected = torch.nn.functional.silu(torch.ones_like(out, dtype=torch.float32)).to(out.dtype)
        assert torch.equal(out, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("prefetch_k,release_mode,ctas_per_sm,maxnreg,cache_mode", (
    (2, "final_tile", 6, 80, "no_alloc_ef_256b"),
    (3, "final_tile", 6, 80, "no_alloc_ef_256b"),
    (2, "penultimate_k", 6, 80, "no_alloc_ef_256b"),
    (4, "final_tile", 5, 96, "no_alloc_ef_128b"),
    (4, "final_tile", 4, 96, "no_alloc_ef_128b"),
    (4, "final_tile", 4, 128, "no_alloc_ef_128b"),
    (3, "post_fma", 6, 80, "no_alloc_128b"),
    (3, "post_fma", 7, 72, "no_alloc_128b"),
    (4, "post_fma", 6, 80, "no_alloc_128b"),
    (4, "post_fma", 5, 96, "no_alloc_128b"),
))
def test_inline_head_merge_replays_with_ties_and_counter_reset(
    sm90_backend, prefetch_k, release_mode, ctas_per_sm, maxnreg, cache_mode,
):
    torch, bench = sm90_backend
    n, k = 128256, 2048
    x = torch.ones((1, k), device="cuda", dtype=torch.bfloat16)
    norm = torch.ones_like(x)
    weight = torch.zeros((n, k), device=x.device, dtype=x.dtype)
    weight[5].fill_(1 / k)
    weight[4101].fill_(1 / k)
    weight[8].fill_(-1 / k)
    weight[4104].fill_(-1 / k)
    out = torch.empty((1, n), device=x.device, dtype=torch.float32)
    token = torch.full((1,), -1, device=x.device, dtype=torch.int32)
    tile_counter = torch.zeros_like(token)
    arrival = torch.zeros_like(token)
    shards = torch.full((32,), k / 32, device=x.device, dtype=torch.float32)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    geometry = Geometry(8, 256, 4, maxnreg, ctas_per_sm=ctas_per_sm, prefetch_k=prefetch_k, unroll=2,
                        norm_mode="smem_1bar", cache_mode=cache_mode,
                        release_mode=release_mode, work_queue=True, balance_grid=True, inline_merge=True)
    partials = rms_lm_head_argmax_grid(n, geometry.tile_n, sm_count, geometry.ctas_per_sm, balance=True)
    partial_max = torch.empty(partials, device=x.device, dtype=torch.float32)
    partial_index = torch.empty(partials, device=x.device, dtype=torch.int32)
    args = (x, norm, weight, out, partial_max, partial_index, tile_counter, arrival, token, shards)

    def run():
        return bench["launch"]("rms_lm_head_argmax", args, n, k, geometry, pdl=True, sm_count=sm_count,
                               sharded_sum_input=True)

    kernel = run()
    assert token.item() == 5
    stats = bench["assembly_gate"](kernel, pdl=True, norm=True, sharded_sum_input=True)
    assert stats["registers"] <= maxnreg
    assert stats["sass_pre_acqbulk_weight_ldgs"] == 2 * prefetch_k
    ptx = kernel.asm["ptx"]
    before_fence, fence, after_fence = ptx.partition("fence.acq_rel.gpu;")
    before_atomic, atomic, after_atomic = after_fence.partition("atom.global.gpu.acq_rel.add")
    before_merge, merge_load, after_merge = after_atomic.partition("ld.global.cg")
    assert fence and atomic and merge_load
    assert "st.global" in before_fence.partition("griddepcontrol.wait;")[2]
    assert before_fence.rfind("bar.sync") > before_fence.rfind("st.global")
    assert "st.global" not in before_atomic
    assert "bar.sync" in before_merge
    assert len(re.findall(r"\bst\.global\b", after_merge)) >= 4
    positive = out.clone()
    assert positive[0, 5].item() == 1 and positive[0, 8].item() == -1

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.neg_()
        shards.fill_(k / 32)
        run()
    for step in range(320):
        graph.replay()
        assert token.item() == (8 if step % 2 == 0 else 5)
        assert torch.equal(out, -positive if step % 2 == 0 else positive)
        assert tile_counter.item() == arrival.item() == 0
        assert not shards.any()


def test_backend_rejects_invalid_final_release_mode():
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import sm90_pdl_gemv_call
    from flagmega.errors import CodegenError

    assert Geometry(2, 1024).final_release_mode is None
    raw = {"variant": "matmul_residual", "parameters": {"final_release_mode": "invalid"}}
    with pytest.raises(CodegenError, match="Invalid SM90 PDL GEMV final release mode"):
        sm90_pdl_gemv_call(raw)


@pytest.mark.parametrize(("mode", "pdl", "shared", "specializes"), [
    ("k6", True, True, True),
    ("post_fma", True, False, True),
    ("late", False, True, False),
    ("mid_k", True, True, False),
    (None, True, True, False),
])
def test_final_residual_specializes_only_adjacent_pdl_head(mode, pdl, shared, specializes):
    from flagmega.codegen.triton.programs.structured_programs import _StructuredPrograms

    builder = object.__new__(_StructuredPrograms)
    residual = {"symbol": "residual", "render_calls": [
        dict(family="sm90_pdl_gemv", variant="matmul_residual", release_mode="mid_k", final_release_mode=mode),
    ]}
    attention = {"symbol": "attention", "render_calls": [dict(family="rms_qkv_proj")]}
    head = {"symbol": "head", "render_calls": [dict(family="sm90_pdl_gemv", variant="rms_lm_head_argmax")]}
    builder.programs = [residual, attention, head] if shared else [residual, head]
    builder.symbols = {program["symbol"] for program in builder.programs}
    builder.symbols.add("residual_final")
    builder.launches = ([dict(entry_symbol="residual", launch_pdl=True),
                         dict(entry_symbol="attention", launch_pdl=True)] if shared else [])
    builder.launches += [dict(entry_symbol="residual", launch_pdl=True), dict(entry_symbol="head", launch_pdl=pdl)]

    builder.specialize_sm90_pdl_final_residual()

    programs = {program["symbol"]: program for program in builder.programs}
    assert residual["render_calls"][0]["release_mode"] == "mid_k"
    assert (programs.get("residual") is residual) == (shared or not specializes)
    assert builder.launches[-1]["entry_symbol"] == "head"
    symbol = builder.launches[-2]["entry_symbol"]
    assert symbol == ("residual_final_0" if specializes else "residual")
    assert programs[symbol]["render_calls"][0]["release_mode"] == (mode if specializes else "mid_k")
    if shared:
        assert [launch["entry_symbol"] for launch in builder.launches[:2]] == ["residual", "attention"]


def test_sm90_pdl_projection_weight_cache_defaults():
    implementations = {item.id: item.parameters for item in sm90_pdl_gemv_implementations()}
    short = implementations["tir.sm90_pdl_gemv.residual_short"]
    long = implementations["tir.sm90_pdl_gemv.residual_long"]
    head = implementations["tir.sm90_pdl_gemv.rms_lm_head_argmax"]
    assert short["cache_mode"] == "no_alloc_128b"
    assert (long["cache_mode"], long["final_release_mode"]) == ("no_alloc_128b", None)
    assert (head["cache_mode"], head["release_mode"]) == ("no_alloc_ef_128b", "final_tile")


@pytest.mark.parametrize("strict", (False, True))
def test_backend_rounding_opt_in_respects_fp_contract(monkeypatch, strict):
    from dataclasses import replace
    from types import SimpleNamespace

    from flagmega.codegen.triton.candidates.core import TritonCandidateContext
    from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import Sm90PdlGemvCandidateProvider
    from flagmega.targets.nvidia.sm90.target import NvidiaSm90Target

    for key in ("rms_dense_matmul_glu", "rms_lm_head_argmax"):
        geometry = replace(DEFAULT_GEOMETRIES[key], single_round_norm=True, round_activation=False)
        monkeypatch.setitem(DEFAULT_GEOMETRIES, key, geometry)
    module = form_sm90_pdl_backend(model(), force=True)
    if strict:
        module = replace(module, metadata={**module.metadata, "floating_point_contract": "strict"})
    target = NvidiaSm90Target().for_profile(ModuleProfile.from_module(module))
    implementations = SimpleNamespace(find=lambda *args, **kwargs: sm90_pdl_gemv_implementations())
    context = TritonCandidateContext(module, target, {}, {}, {}, frozenset(), False, implementations)
    for variant in ("rms_dense_matmul_glu", "rms_lm_head_argmax"):
        node, = (node for node in module.nodes if node.op == f"nn.{variant}")
        candidate, = Sm90PdlGemvCandidateProvider().propose(node, context).candidates
        assert candidate.parameters["allow_single_round_norm"] is True
        assert candidate.parameters["single_round_norm"] is (not strict)
        if variant == "rms_dense_matmul_glu":
            assert candidate.parameters["allow_round_activation"] is False
            assert candidate.parameters["round_activation"] is strict


def test_full_slot_head_queue_and_k5_source():
    pytest.importorskip("triton")
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import render_kernel

    tiles = 128256 // 8
    tasks = rms_lm_head_argmax_grid(128256, 8, 132, 6)
    assert tasks == 792
    assert tiles // tasks * tasks == 15840
    assert tiles % tasks == 192
    head = render_kernel("rms_lm_head_argmax", work_queue=True, work_queue_reserve=0).src
    assert "min(tiles, max(1, tiles // P - 0) * P)" in head
    assert "atomic_add(tile_counter" in head
    residual = render_kernel("matmul_residual", release_mode="k5").src
    assert "max(0, steps - 3)" in residual
    glu = render_kernel("rms_dense_matmul_glu", release_mode="k5", single_round_norm=True).src
    assert "k5_step" in glu
    shared = render_kernel("rms_dense_matmul_glu", norm_mode="smem_1bar", single_round_norm=True).src
    assert "normalized = ((values * inverse) * scale_f32).to(tl.bfloat16)" in shared


@pytest.mark.parametrize(("k", "n", "expected"), (
    (2048, 2048, "tir.sm90_pdl_gemv.residual_short"),
    (3072, 3072, "tir.sm90_pdl_gemv.residual_short"),
    (4096, 4096, "tir.sm90_pdl_gemv.residual_short"),
    (8192, 2048, "tir.sm90_pdl_gemv.residual_long"),
    (8192, 3072, "tir.sm90_pdl_gemv.residual_long"),
    (14336, 4096, "tir.sm90_pdl_gemv.residual_long"),
))
def test_residual_projection_selects_short_vs_long_across_model_scales(k, n, expected):
    from types import SimpleNamespace

    from flagmega.codegen.triton.candidates.core import TritonCandidateContext
    from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import Sm90PdlGemvCandidateProvider

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (1, k)))
            w = self.input("w", ir.tensor_type("bfloat16", (n, k)))
            r = self.input("r", ir.tensor_type("bfloat16", (1, n)))
            out = ir.F.math.add(ir.F.math.matmul(x, w, transpose_b=True), r)
            self.function("main", (x, w, r), (out,))

    fused = form_sm90_pdl_backend(Projection(dialect="high_level", stage="imported", entry="main").build(), force=True)
    node, = (item for item in fused.nodes if item.op == "nn.matmul_residual")
    implementations = SimpleNamespace(find=lambda *args, **kwargs: sm90_pdl_gemv_implementations())
    context = TritonCandidateContext(fused, None, {}, {}, {}, frozenset(), False, implementations)
    proposal = Sm90PdlGemvCandidateProvider().propose(node, context)
    candidate, = proposal.candidates
    assert candidate.id == expected
