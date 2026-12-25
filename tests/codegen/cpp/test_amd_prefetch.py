# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The AMD C++ backend reads the next projection's first weights while CTAs wait at a grid barrier."""

from flagmega.codegen.cpp.platforms.amd import package as amd


def _descriptor(call):
    barrier = {"kind": "barrier", "scope": "grid"}
    event = {"kind": "call", "symbol": call["symbol"]}
    return {"grid_total_blocks": 64, "block_threads": 256, "render_calls": [call],
            "device_functions": [{"schedule": {"consumer_events": [barrier, event]}}]}


def _projection(**extra):
    return {"symbol": "proj", "family": "block_fp8", "weight_encoding": "Q4_0X8", "k": 2048, "weight": "w",
            "local_n_capacity": 192,
            "weight_row_offset": "(((local_n_offsets) + ((shard_x) * 192))) * 1152 + (0) * 1", **extra}


def test_barrier_before_a_projection_reads_its_first_rows():
    descriptor = _descriptor(_projection())
    amd._prefetch_weights(descriptor)
    barrier = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    assert barrier["cpp_prefetch"] == {"base": "w + ((((0) + ((shard_x) * 192))) * 1152 + (0) * 1)",
                                       "segments": 1, "stride": 0, "bytes": amd.PREFETCH_BYTES}


def test_prefetch_respects_the_budget_and_skips_other_families(monkeypatch):
    monkeypatch.setattr(amd, "PREFETCH_BYTES", 0)
    descriptor = _descriptor(_projection())
    amd._prefetch_weights(descriptor)
    assert "cpp_prefetch" not in descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    descriptor = _descriptor({"symbol": "moe", "family": "routed_bank_down"})
    amd._prefetch_weights(descriptor)
    assert "cpp_prefetch" not in descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    # Unencoded FP8 projections, axis-group barriers, and tail-sharded projections must not prefetch.
    fp8_desc = _descriptor(_projection(weight_encoding=None))
    amd._prefetch_weights(fp8_desc)
    assert "cpp_prefetch" not in fp8_desc["device_functions"][0]["schedule"]["consumer_events"][0]
    axis_desc = _descriptor(_projection())
    axis_desc["device_functions"][0]["schedule"]["consumer_events"][0]["barrier_axis_group_key"] = "x"
    amd._prefetch_weights(axis_desc)
    assert "cpp_prefetch" not in axis_desc["device_functions"][0]["schedule"]["consumer_events"][0]
    tail_desc = _descriptor(_projection(active_n="tl.minimum(192, 1000 - shard_x * 192)"))
    amd._prefetch_weights(tail_desc)
    assert "cpp_prefetch" not in tail_desc["device_functions"][0]["schedule"]["consumer_events"][0]


def test_collapse_projection_reads_every_stream():
    call = _projection(cpp_collapse={"width": 2048, "hc_count": 4}, k=8192)
    descriptor = _descriptor(call)
    amd._prefetch_weights(descriptor)
    prefetch = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]["cpp_prefetch"]
    assert prefetch["segments"] == 4 and prefetch["stride"] == 2048 * 4608
    assert prefetch["bytes"] * 4 <= amd.PREFETCH_BYTES and prefetch["bytes"] % 128 == 0


def test_configure_amd_entry_and_package_record_attested_plan():
    descriptor = {
        "warps": 8,
        "grid_total_blocks": 64,
        "block_threads": 256,
        "launch_scratch": {"nbytes": 256},
        "render_calls": [],
        "device_functions": [],
    }
    amd.configure_amd_entry(descriptor)
    assert descriptor["amd_plan"] == {
        "lds_arena_bytes": amd.LDS_ARENA_BYTES,
        "prefetch_code": True,
        "hc_fused_calls": 0,
        "q8_shared_producers": 0,
        "q8_shared_consumers": 0,
        "q8_only_producers": 0,
        "q8_private_calls": 0,
        "weight_prefetch_sites": 0,
        "scratch_regions": [],
    }
    pkg = {
        "native_program_contexts": [
            {
                "entry_id": 0,
                "symbol": "p0",
                "render_calls": [
                    {
                        "family": "routed_bank_gate_up",
                        "variant": "q4_wmma",
                        "outputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 0,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 512],
                        }}]}],
                    }
                ],
            },
            {
                "entry_id": 1,
                "symbol": "p1",
                "render_calls": [
                    {
                        "family": "routed_bank_down",
                        "variant": "q4_wmma",
                        "activation_quantization": "fp16_operands",
                        "routes_per_token": 1,
                        "routes": 8,
                        "expert_rows": 2048,
                        "inputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 0,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 512],
                        }}]}],
                        "outputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 65536,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 2048],
                        }}]}],
                    }
                ],
            },
        ],
        "cpp_programs": {"invocations": [{"entry_id": 0}, {"entry_id": 1}]},
    }
    plan = amd.configure_amd_package(pkg)
    assert plan == {"fp16_mid_pairs": [[0, 1]]}
    assert pkg["native_program_contexts"][0]["render_calls"][0]["cpp_fp16_mid"] is True
    assert pkg["native_program_contexts"][1]["render_calls"][0]["cpp_fp16_mid"] is True
    # Packages with non-program execution steps must bail out instead of falling back to invocations.
    pkg["native_program_contexts"][0]["render_calls"][0].pop("cpp_fp16_mid", None)
    pkg["native_program_contexts"][1]["render_calls"][0].pop("cpp_fp16_mid", None)
    pkg["cpp_programs"]["program_execution"] = {
        "functions": [{"steps": [{"kind": "program", "symbol": "p0"}, {"kind": "host", "symbol": "h"}]}]
    }
    assert amd.configure_amd_package(pkg) == {}
    assert "cpp_fp16_mid" not in pkg["native_program_contexts"][0]["render_calls"][0]


def test_fuse_routed_tail_records_fp16_rounding_in_ir_and_matches_reference():
    from types import SimpleNamespace

    torch = __import__("pytest").importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.evaluator.providers.nn.moe import evaluate_group_routes
    from flagmega.ir import Function, IRModule, Node, tensor_type, verify_module
    from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes, group_layout
    from flagmega.passes.graph.residual.form_hc_pre import _fuse_routed_tail
    from flagmega.rules.neutral.helpers.utility import make_node

    evaluator = TorchEvaluator(DictWeightResolver({}))
    tokens, routes_per_tok, width, hidden, experts = 64, 2, 256, 256, 4
    routes = tokens * routes_per_tok
    group_rows = 64
    indices = group_layout(routes, experts, group_rows)[2]
    row_bytes = hidden // 256 * 144

    def _build(floating_point_contract: str | None):
        params = [
            Node("streams", "builtin.var", (), tensor_type("float32", (tokens, 4 * width)), attrs={"name": "streams"}),
            Node("value", "builtin.var", (), tensor_type("float32", (routes, hidden)), attrs={"name": "value"}),
            Node("ids", "builtin.var", (), tensor_type("int32", (1, indices)), attrs={"name": "ids"}),
            Node("bank", "builtin.var", (), tensor_type("uint8", (experts, width, row_bytes)), attrs={"name": "bank"}),
            Node("scores", "builtin.var", (), tensor_type("float32", (1, routes)), attrs={"name": "scores"}),
            Node("shared", "builtin.var", (), tensor_type("float32", (tokens, width)), attrs={"name": "shared"}),
            Node("gate", "builtin.var", (), tensor_type("float32", (tokens, 1)), attrs={"name": "gate"}),
            Node("injection", "builtin.var", (), tensor_type("float32", (tokens, 4)), attrs={"name": "injection"}),
        ]
        streams, value, ids, bank, scores, shared, gate, injection = params
        down = make_node("nn.routed_bank_down", "down", (value, ids, bank, scores), {
            "weight_encoding": "Q4_0X8", "activation_quantization": "fp16_operands",
            "per_route": True, "group_rows": group_rows, "tokens": tokens,
        }, {})
        reshaped = make_node("tensors.reshape", "reshaped", (down,), {"shape": (tokens, routes_per_tok, width)}, {})
        summed = make_node("math.reduce_sum", "summed", (reshaped,), {"axes": (1,), "keep_dims": False}, {})
        spread = make_node("tensors.broadcast_to", "spread", (gate,), {"shape": (tokens, width)}, {})
        gated_shared = make_node("math.mul", "gated_shared", (shared, spread), {}, {})
        merged = make_node("math.add", "merged", (summed, gated_shared), {}, {})
        out = make_node("nn.hyper_inject", "out", (streams, merged, injection), {}, {})
        fn = Function(name="main", parameters=tuple(p.id for p in params), outputs=(out.id,))
        return verify_module(IRModule(
            dialect="high_level",
            stage="canonical",
            nodes=(*params, down, reshaped, summed, spread, gated_shared, merged, out),
            functions=(fn,),
            entry="main",
            metadata={
                "tokens_per_call": tokens,
                "numerical_contract": "qwen4-gguf-decode",
                **({"floating_point_contract": floating_point_contract} if floating_point_contract else {}),
            },
        ))

    # Default contract: explicit FP16 per-route output in typed IR + numerical_contract tag.
    default_mod = _fuse_routed_tail(_build(None))
    down_node = next(n for n in default_mod.nodes if n.op == "nn.routed_bank_down")
    assert down_node.attrs["output_dtype"] == "float16"
    assert down_node.type.dtype.value == "float16"
    assert "fp16-routed-moe" in default_mod.metadata["numerical_contract"]

    # Strict contract: keeps FP32 per-route output and leaves numerical_contract untouched.
    strict_mod = _fuse_routed_tail(_build("strict"))
    strict_down = next(n for n in strict_mod.nodes if n.op == "nn.routed_bank_down")
    assert strict_down.attrs["output_dtype"] == "float32"
    assert strict_down.type.dtype.value == "float32"
    assert strict_mod.metadata["numerical_contract"] == "qwen4-gguf-decode"

    # Independent pure-PyTorch reference validation with realistic non-subnormal Q4_0X8 scales & nibbles.
    torch.manual_seed(0)
    raw_ids = torch.randint(0, experts, (1, routes), dtype=torch.int64)
    grp_attrs = {"experts": experts, "rows": group_rows}
    grp_src = SimpleNamespace(id="ids", type=tensor_type("int64", (1, routes)))
    grp_node = SimpleNamespace(inputs=("ids",), attrs=grp_attrs, type=GroupRoutes.infer_type((grp_src,), grp_attrs))
    grouped_ids = evaluate_group_routes(GroupRoutes, grp_node, (raw_ids,), SimpleNamespace(torch=torch))

    # Build Q4_0X8 blocks with realistic FP16 scales (~0.05..0.15) and full 0..255 nibble pairs.
    blocks = hidden // 256
    scales_fp16 = (torch.rand(experts, width, blocks, 8, dtype=torch.float32) * 0.1 + 0.05).to(torch.float16)
    nibbles = torch.randint(0, 256, (experts, width, blocks, 128), dtype=torch.uint8)
    bank = torch.cat((scales_fp16.view(torch.uint8).reshape(experts, width, blocks, 16), nibbles), dim=-1).reshape(
        experts, width, row_bytes
    )

    inputs = {
        "streams": torch.randn(tokens, 4 * width, dtype=torch.float32) * 0.1,
        "value": torch.randn(routes, hidden, dtype=torch.float32) * 0.1,
        "ids": grouped_ids,
        "bank": bank,
        "scores": torch.rand(1, routes, dtype=torch.float32),
        "shared": torch.randn(tokens, width, dtype=torch.float32) * 0.1,
        "gate": torch.sigmoid(torch.randn(tokens, 1, dtype=torch.float32)),
        "injection": torch.randn(tokens, 4, dtype=torch.float32) * 0.1,
    }
    # Independent pure-PyTorch Q4_0X8 dequantization + FP16-operand matmul + injection reference.
    dec_w = torch.empty((experts, width, hidden), dtype=torch.float32)
    for b in range(blocks):
        blk = bank[:, :, b * 144:(b + 1) * 144]
        sc = blk[:, :, :16].contiguous().view(torch.float16).float()
        segs = blk[:, :, 16:].reshape(experts, width, 4, 32)
        for seg in range(4):
            lo = (segs[:, :, seg] & 0x0F).to(torch.int16) - 8
            hi = ((segs[:, :, seg] >> 4) & 0x0F).to(torch.int16) - 8
            dec_w[:, :, b * 256 + (2 * seg) * 32:b * 256 + (2 * seg + 1) * 32] = (
                (lo.float() * sc[:, :, 2 * seg:2 * seg + 1]).to(torch.float16).float()
            )
            dec_w[:, :, b * 256 + (2 * seg + 1) * 32:b * 256 + (2 * seg + 2) * 32] = (
                (hi.float() * sc[:, :, 2 * seg + 1:2 * seg + 2]).to(torch.float16).float()
            )
    act_fp16 = inputs["value"].to(torch.float16).float()
    sel_w = dec_w[raw_ids.reshape(-1)]
    route_fp32 = torch.einsum("rk,rwk->rw", act_fp16, sel_w) * inputs["scores"].reshape(routes, 1)
    route_fp16 = route_fp32.to(torch.float16).float()
    shared_term = inputs["shared"] * inputs["gate"]
    inj = inputs["injection"].unsqueeze(-1)
    streams_4 = inputs["streams"].reshape(tokens, 4, width)
    indep_fp32_ref = (streams_4 + (route_fp32.reshape(tokens, routes // tokens, width).sum(1) + shared_term).unsqueeze(1) * inj).reshape(tokens, 4 * width)
    indep_fp16_ref = (streams_4 + (route_fp16.reshape(tokens, routes // tokens, width).sum(1) + shared_term).unsqueeze(1) * inj).reshape(tokens, 4 * width)

    strict_out = evaluator.run(strict_mod, inputs)[0]
    fp16_out = evaluator.run(default_mod, inputs)[0]
    unfused_out = evaluator.run(_build("strict"), inputs)[0]
    torch.testing.assert_close(strict_out, unfused_out, atol=0.0, rtol=0.0)
    torch.testing.assert_close(strict_out, indep_fp32_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fp16_out, indep_fp16_ref, atol=1e-4, rtol=1e-4)
    assert torch.isfinite(fp16_out).all()
    assert float((fp16_out - indep_fp32_ref).abs().max().item()) < 5e-3

    # Verify full CPU-side lowering through _q4_wmma_call and C++ codegen (both default FP16 & strict FP32).
    from flagmega.codegen.cpp import CPP_RENDERER_VERSION, describe_cpp_package, render_cpp_package
    from flagmega.codegen.cpp.expressions import register_cast
    from flagmega.compiler import Compiler, CompileOptions

    assert register_cast("x", "tl.float16") == "ftt::round_float16(static_cast<float>(x))"
    opts = CompileOptions(target="amd-gfx1151", codegen_backend="cpp")
    compiled = Compiler(opts).compile(default_mod)
    assert "fp16-routed-moe" in compiled.module.metadata.get("numerical_contract", "")
    source_text = render_cpp_package(describe_cpp_package(compiled.module), CPP_RENDERER_VERSION)
    assert "routed_down_tile" in source_text
    assert "inject_routes" in source_text
    assert "reinterpret_cast<_Float16 *>" in source_text.split("inject_routes")[0].split("routed_down_tile")[-1]
    assert "cpp_fp16_routes" not in source_text

    strict_compiled = Compiler(opts).compile(strict_mod)
    assert "fp16-routed-moe" not in strict_compiled.module.metadata.get("numerical_contract", "")
    strict_source = render_cpp_package(describe_cpp_package(strict_compiled.module), CPP_RENDERER_VERSION)
    assert "routed_down_tile" in strict_source
    assert "cpp_fp16_routes" not in strict_source
    assert "reinterpret_cast<_Float16 *>" not in strict_source.split("inject_routes")[0].split("routed_down_tile")[-1]
