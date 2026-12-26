# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from flagmega.codegen.cpp.backend import CppCodegenBackend
from flagmega.errors import ArtifactError, CodegenError


@pytest.mark.parametrize("prefix", ["", "buckets/decode/"])
def test_k3_library_requires_riscv_elf(tmp_path, prefix):
    relative = prefix + "libflagmega_generated.so"
    library = tmp_path / relative
    library.parent.mkdir(parents=True, exist_ok=True)
    payload = bytes.fromhex("7f454c4602010100000000000000000003003e00") + bytes(44)
    library.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    manifest = {"target": "spacemit-k3", "codegen": {"library": relative, "library_sha256": digest}}
    sections = {"codegen.library": SimpleNamespace(path=relative, sha256=digest, kind="codegen.cpp-library/v1")}
    with pytest.raises(ArtifactError, match="RISC-V"):
        CppCodegenBackend().verify_manifest_codegen(tmp_path, manifest, sections)


@pytest.mark.parametrize("target", ["spacemit-k3", "espressif-esp32p4"])
def test_native_executable_requires_a_library(tmp_path, target):
    backend = CppCodegenBackend()
    manifest = {"target": target, "codegen": {"library": None}}

    with pytest.raises(ArtifactError, match="requires a built library"):
        backend.verify_manifest_codegen(tmp_path, manifest, {})
    assert "codegen.library" in backend.required_sections(manifest)
    with pytest.raises(CodegenError, match="requires a built library"):
        backend.validate_options({"cpp_build_library": False}, target=target, emit_executable=True)


def test_k3_verifier_rejects_non_object_runner_layout(tmp_path, monkeypatch):
    from dataclasses import asdict

    from flagmega.abi.native.config import CppCodegenConfig
    from flagmega.codegen.cpp import renderer
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import RUNNER_SCHEMA

    monkeypatch.setattr(renderer, "describe_cpp_package", lambda *args, **kwargs: {
        "native_runner": {"schema": RUNNER_SCHEMA, "arguments": []},
    })
    manifest = {"target": "spacemit-k3", "codegen": {
        "cpp_codegen_config": asdict(CppCodegenConfig()), "native_runner": ["invalid"],
    }}
    with pytest.raises(ArtifactError, match="Native runner layout"):
        CppCodegenBackend().verify_artifact_module(tmp_path, manifest, SimpleNamespace(metadata={}))


@pytest.mark.parametrize("use_scale", [False, True])
def test_k3_readonly_recipe_liveness(tmp_path, use_scale):
    from flagmega import ir
    from flagmega.cli import main
    from flagmega.ir.ops.core import construction_scope

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    activation = builder.var("activation", ir.tensor_type("float32", (1, 32)))
    weight = builder.weight("weight", ir.tensor_type("uint8", (1, 34)), key="weight", source="memory")
    with construction_scope(builder):
        scale = ir.F.builtin.splat_const(ir.tensor_type("float32", (1, 1)), 2.0, name="projection_scale")
        output = ir.F.math.block_scaled_matmul(
            activation, weight, scale, weight_encoding="Q8_0", weight_block_n=1, weight_block_k=32,
            activation_quantization="q8_0_rne_f32",
        )
        if use_scale:
            output = ir.F.math.add(output, scale)
    builder.function("main", (activation,), (output,))
    path = ir.emit_module(builder.build(entry="main"), tmp_path / "input.py")
    stage_dir = tmp_path / "compiled"
    assert main(["compile", "--input", str(path), "--target", "spacemit-k3", "--codegen-backend", "cpp",
                 "--output", str(stage_dir), "--json"]) == 0
    compiled = ir.load_module(stage_dir / "ir" / "final.py")
    recipe_outputs = {out for recipe in compiled.constant_recipes for out in recipe.outputs}
    has_scale = any(out.startswith(scale.id) for out in recipe_outputs)
    assert has_scale is use_scale
    assert any(node.op == "spacemit_k3.pack_panel" for recipe in compiled.constant_recipes for node in recipe.nodes)


def test_k3_native_quantized_blocks_match_reference(tmp_path):
    import shutil
    import struct
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.ir.formats.quantized import decode_native_rows

    torch = pytest.importorskip("torch")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    cases = {"Q4_K": 144, "Q8_0": 34, "Q6_K": 210, "Q5_K": 176, "IQ4_NL": 18, "Q4_0": 18}
    source = tmp_path / "blocks.cc"
    target = tmp_path / "blocks"
    calls = "\n".join(f"    decode<GGML::{encoding}>();" for encoding in cases)
    source.write_text(
        """
#include <cstdio>
#include <cstdlib>
#include <ftt/arch/spacemit/panels.h>
static_assert(sizeof(ftt::k3::Q4PanelV2) * 100 <= 105 * 144 * ftt::k3::q4_panel_n);
using namespace ftt::quantized;
template <GGML E> void decode() {
    std::uint8_t input[block_bytes<E>];
    float output[block_elements<E>];
    if (fread(input, 1, sizeof(input), stdin) != sizeof(input)) std::abort();
    decode_block<E>(input, output);
    if (fwrite(output, 1, sizeof(output), stdout) != sizeof(output)) std::abort();
}
int main() {
""" + calls + "\n}\n"
    )
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-I", str(FTT_INCLUDE_DIR),
                    str(source), "-o", str(target)], check=True)
    blocks = []
    expected = []
    for encoding, size in cases.items():
        block = bytearray((i * 83 + 91) % 256 for i in range(size))
        if encoding == "Q6_K":
            block[208:210] = struct.pack("<e", 0.082)
        else:
            block[:2] = struct.pack("<e", 0.113)
            if encoding in {"Q4_K", "Q5_K"}:
                block[2:4] = struct.pack("<e", 0.038)
        expected.extend(decode_native_rows(torch.tensor([list(block)], dtype=torch.uint8), encoding).flatten().tolist())
        blocks.append(block)
    result = subprocess.run([str(target)], input=b"".join(blocks), capture_output=True, check=True)
    assert list(struct.unpack(f"<{len(expected)}f", result.stdout)) == expected


def test_k3_native_binary_runs_fp32_add(tmp_path):
    import ctypes
    import shutil
    import subprocess

    from flagmega import ir
    from flagmega.cli import main
    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value_type = ir.tensor_type("float32", (1, 4))
    a = builder.var("lhs", value_type, id="lhs")
    b = builder.var("rhs", value_type, id="rhs")
    y = builder.call("math.add", (a, b), value_type, id="sum")
    builder.function("main", (a, b), (y,))
    ir_path = ir.emit_module(builder.build(entry="main"), tmp_path / "input.py")
    stage_dir = tmp_path / "compiled"
    assert main(["compile", "--input", str(ir_path), "--target", "spacemit-k3",
                 "--codegen-backend", "cpp", "--output", str(stage_dir), "--json"]) == 0
    selected = ir.load_module(stage_dir / "ir" / "final.py")
    package = render_cpp_source_package(selected, stage_dir)
    source = stage_dir / package["source"]
    binary = tmp_path / "kernels.so"
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-shared", "-fPIC", "-pthread", "-O2",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)

    class LaunchContext(ctypes.Structure):
        _fields_ = [
            ("user", ctypes.c_void_p), ("resolve", ctypes.c_void_p),
            ("spans", ctypes.POINTER(ctypes.c_uint64)), ("ordinal", ctypes.c_size_t),
        ]

    kernel = ctypes.CDLL(str(binary)).flagmega_k3_launch
    kernel.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(LaunchContext), ctypes.c_int]
    kernel.restype = ctypes.c_int
    array = ctypes.c_float * 4
    lhs, rhs, out = array(1, -2, 3, 4), array(3, 2, -3, 1), array()
    args = (ctypes.c_void_p * 3)(*(ctypes.addressof(x) for x in (lhs, rhs, out)))
    spans = (ctypes.c_uint64 * 2)()
    context = LaunchContext(None, None, spans, 0)
    assert kernel(args, context, 1) == 0
    assert list(out) == [4, 0, 0, 5]
    assert context.ordinal == 1
    assert 0 < spans[0] <= spans[1]


def test_k3_nested_workspace_uses_the_active_token_count():
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _nested

    parent = {"pools": [{"name": "scratch", "storage": "workspace"}]}
    child = {"arguments": [], "pools": [{"storage": "workspace"}]}
    call = {
        "callee": "layer",
        "arguments": [],
        "results": [],
        "memory_pools": [{
            "memory_space": "workspace", "offset": 64,
            "offset_linear": {"symbol": "tokens", "stride_bytes": 128},
        }],
    }
    assert _nested(call, child, parent)["values"] == ["scratch + (64 + std::int64_t(dim_tokens) * 128)"]


def test_k3_ple_grouped_gate_matches_prefill_rounding(tmp_path):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "ple.cc"
    binary = tmp_path / "ple"
    source.write_text("""
#include <ftt/arch/spacemit/recurrent.h>
using namespace ftt::k3;

int main() {
    constexpr int width = 2048, groups = 4, count = width * groups;
    std::array<float, count> ks, qs, key, query, a, b, products;
    std::array<float, width> ones, zero{};
    std::array<float, groups> a_stats, b_stats, prefill, decode, factor;
    for (int i = 0; i < count; ++i) {
        key[i] = ((i * 19 % 97) - 48) * 0.071f;
        query[i] = ((i * 11 % 113) - 56) * 0.317f;
        ks[i] = 1.f + (i % 7) * 0.024f;
        qs[i] = 1.f - (i % 11) * 0.018f;
    }
    constexpr float epsilon = 1.e-6f, scale = 0.0220970869f;
    factor.fill(scale);
    ones.fill(1);
    const auto grouped = [](auto &items) {
        return Tensor(reinterpret_cast<Byte *>(items.data()), Type::f32,
                      {1, groups, width}, {count, width, 1});
    };
    const auto flat = [](auto &items) {
        return Tensor(reinterpret_cast<Byte *>(items.data()), Type::f32,
                      {static_cast<Index>(items.size())}, {1});
    };
    norm_stats({grouped(key)}, {flat(a_stats)}, -1, false);
    norm_stats({grouped(query)}, {flat(b_stats)}, -1, false);
    norm_apply({grouped(key), flat(a_stats), flat(ones), flat(zero)}, {grouped(a)}, -1, epsilon, false);
    norm_apply({grouped(query), flat(b_stats), flat(ones), flat(zero)}, {grouped(b)}, -1, epsilon, false);
    mul({grouped(a), grouped(ks)}, {grouped(a)});
    mul({grouped(b), grouped(qs)}, {grouped(b)});
    mul({grouped(a), grouped(b)}, {grouped(products)});
    reduce_sum({grouped(products)}, {flat(prefill)}, {-1});
    mul({flat(prefill), flat(factor)}, {flat(prefill)});
    ple_gate({flat(prefill)}, {flat(prefill)});
    ple_grouped_gate({grouped(key), grouped(query), grouped(ks), grouped(qs)}, {flat(decode)},
                     epsilon, epsilon, scale);
    return prefill != decode;
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_q8_projection_uses_fp32_scale_and_round_to_even(tmp_path):
    import shutil
    import struct
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.ir.formats.block_scaled import Q8_0_RNE_F32, block_scaled_linear

    torch = pytest.importorskip("torch")
    weight = torch.tensor([list(struct.pack("<e", 0.5)) + [1] * 32], dtype=torch.uint8)
    values = torch.zeros(1, 32)
    values[0, :4] = torch.tensor([127, 0.5, 1.5, -2.5])
    expected = block_scaled_linear(values, weight, torch.ones(1, 1), block_n=1, block_k=32,
                                   activation_quantization=Q8_0_RNE_F32, weight_encoding="Q8_0")
    assert expected.item() == 63.5
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "q8.cc"
    binary = tmp_path / "q8"
    source.write_text("""
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    alignas(64) float input[32] = {127, 0.5, 1.5, -2.5};
    alignas(64) Byte weight[34];
    weight[0] = 0;
    weight[1] = 56;
    std::fill(weight + 2, weight + 34, 1);
    float result = 0;
    const Tensor activation(reinterpret_cast<Byte *>(input), Type::f32, {1, 32}, {32, 1});
    const Tensor packed(weight, Type::u8, {1, 34}, {34, 1});
    const Tensor out(reinterpret_cast<Byte *>(&result), Type::f32, {1, 1}, {1, 1});
    quantized_matmul({activation, packed}, {out}, "Q8_0", "q8_0_rne_f32");
    return result != 63.5f;
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_q4_activations_keep_per_group_half_scales(tmp_path):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.ir.formats.block_scaled import ggml_q8_1_hp_dequantize

    torch = pytest.importorskip("torch")
    values = torch.zeros(2, 256)
    values[0, ::32] = 127 * torch.arange(1, 9)
    values[0, 1:4] = torch.tensor([0.5, 1.5, -2.5])
    expected = ggml_q8_1_hp_dequantize(values)[0, 0].item()
    assert expected == 126.968994140625
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "q4.cc"
    binary = tmp_path / "q4"
    source.write_text("""
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    alignas(64) float input[512] = {};
    for (int group = 0; group < 8; ++group) input[group * 32] = 127 * (group + 1);
    input[1] = 0.5f;
    input[2] = 1.5f;
    input[3] = -2.5f;
    const Tensor tensor(reinterpret_cast<Byte *>(input), Type::f32, {2, 256}, {256, 1});
    const auto values = activations(tensor, 2, 256, "q8_1_rne_hp");
    return values[0] != 126.968994140625f || values[1] != 0 || values[2] != -values[3] ||
           std::any_of(values.begin() + 256, values.end(), [](float value) { return value != 0; });
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.full_model
def test_k3_loop1_kernel_suite(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    script = (Path(__file__).resolve().parents[3] / "examples/04-qwen4-35b-a3b/spacemit-k3-q4_k_m"
              / "benchmark/kernels/bench_k3_kernels.py")
    monkeypatch.setenv("FLAGMEGA_K3_THREADS", "4")
    # Run M=1/16/512 on the four fast kernel suites and M=1/16 (covering decode,
    # multi-token prefill, and all 15 scan_parity checks) on k3_gdn_qsa_seq to
    # avoid a ~5-minute scalar host reference loop at M=512 in CPU CI.
    main_out = tmp_path / "main"
    seq_out = tmp_path / "seq"
    subprocess.run([
        sys.executable, str(script), "--cxx", compiler, "--output", str(main_out),
        "--unit", "k3_q4k_moe", "--unit", "k3_q8_0_linear",
        "--unit", "k3_bf16_f32_linear", "--unit", "k3_norms_hc_fusion",
    ], check=True, capture_output=True, text=True)
    subprocess.run([
        sys.executable, str(script), "--cxx", compiler, "--output", str(seq_out),
        "--unit", "k3_gdn_qsa_seq", "--tokens", "1", "--tokens", "16",
    ], check=True, capture_output=True, text=True)
    cases = json.loads((main_out / "suite.json").read_text()) + json.loads((seq_out / "suite.json").read_text())
    assert len(cases) == 11
    assert {(row["kernel"], row["tokens"]) for row in cases} == {
        ("k3_q4k_moe", 1), ("k3_q4k_moe", 512),
        ("k3_q8_0_linear", 1), ("k3_q8_0_linear", 16), ("k3_q8_0_linear", 512),
        ("k3_bf16_f32_linear", 1), ("k3_bf16_f32_linear", 512),
        ("k3_gdn_qsa_seq", 1), ("k3_gdn_qsa_seq", 16),
        ("k3_norms_hc_fusion", 1), ("k3_norms_hc_fusion", 512),
    }
    for case in cases:
        assert case["max_abs"] <= 1e-4
        assert case["cosine"] >= 0.99999
        assert case["numerics"] == "pass"
        assert len(case["runs"]) >= 3
        assert "anon_hugepages_kib" in case
        if case["kernel"] in {"k3_gdn_qsa_seq", "k3_norms_hc_fusion"}:
            assert case["cosine"] >= 0.999999
        if case["kernel"] == "k3_gdn_qsa_seq":
            assert set(case["components_ms"]) == {"gdn_recurrent", "gdn_convolution", "paged_qsa"}
        if case["tokens"] == 16 and case["kernel"] == "k3_q8_0_linear":
            assert case["scan_parity"] == {"q8_0_linear": {"max_abs": 0, "cosine": 1}}
        if case["tokens"] == 16 and case["kernel"] == "k3_gdn_qsa_seq":
            parity = case["scan_parity"]
            assert set(parity) == {
                "gdn_convolution", "gdn_history", "gdn_recurrent", "gdn_recurrent_state",
                "ple_short_conv", "ple_history", "norm_rope", "paged_qsa_dense", "paged_qsa_sparse",
                "quantize", "mul", "add", "broadcast", "slice", "reduce_sum",
            }
            for name, comparison in parity.items():
                assert comparison == {"max_abs": 0, "cosine": 1}, name
        if case["kernel"] == "k3_norms_hc_fusion":
            components = {
                "small_ops", "norms_hc", "broadcast_scalar", "broadcast_rows", "mul", "add", "slice", "sigmoid",
                "norm_apply", "routed_down_reduction", "quantize", "staged_routing", "streaming_small_ops",
            }
            assert case["top8_mismatches"] == 0
            if case["tokens"] == 1:
                components |= {"sigmoid_8192", "mul_broadcast_8192", "reduce_sum_256x8192",
                               "reduce_sum_8192x256", "ple_key_q8", "ple_value_q8"}
            assert set(case["components_ms"]) == components
        assert all(len(runs) == len(case["runs"]) for runs in case.get("components_ms", {}).values())
        if case["kernel"] == "k3_q4k_moe":
            assert len(case["gate_up"]["runs"]) == len(case["down"]["runs"]) == len(case["runs"])


_JSON_C_TEST_SHIM = r"""
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

struct json_object {
    enum Kind { kNull, kBool, kInt, kDouble, kString, kArray, kObject } kind = kNull;
    bool boolean = false;
    std::int64_t integer = 0;
    double number = 0.0;
    std::string text;
    std::vector<std::unique_ptr<json_object>> array;
    std::map<std::string, std::unique_ptr<json_object>> object;
};

namespace {
struct MiniJsonParser {
    const std::string &src;
    std::size_t pos = 0;
    void ws() { while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos; }
    std::string parse_string() {
        assert(src[pos++] == '"');
        std::string out;
        while (src[pos] != '"') {
            if (src[pos] == '\\') { ++pos; out.push_back(src[pos++]); }
            else out.push_back(src[pos++]);
        }
        ++pos;
        return out;
    }
    std::unique_ptr<json_object> parse_value() {
        ws();
        auto node = std::make_unique<json_object>();
        char c = src[pos];
        if (c == 'n') { pos += 4; node->kind = json_object::kNull; return node; }
        if (c == 't') { pos += 4; node->kind = json_object::kBool; node->boolean = true; return node; }
        if (c == 'f') { pos += 5; node->kind = json_object::kBool; node->boolean = false; return node; }
        if (c == '"') { node->kind = json_object::kString; node->text = parse_string(); return node; }
        if (c == '[') {
            node->kind = json_object::kArray;
            ++pos; ws();
            if (src[pos] == ']') { ++pos; return node; }
            while (true) {
                node->array.push_back(parse_value());
                ws();
                if (src[pos] == ']') { ++pos; break; }
                assert(src[pos++] == ',');
            }
            return node;
        }
        if (c == '{') {
            node->kind = json_object::kObject;
            ++pos; ws();
            if (src[pos] == '}') { ++pos; return node; }
            while (true) {
                ws();
                auto key = parse_string();
                ws(); assert(src[pos++] == ':');
                node->object[key] = parse_value();
                ws();
                if (src[pos] == '}') { ++pos; break; }
                assert(src[pos++] == ',');
            }
            return node;
        }
        std::size_t start = pos;
        while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) ||
               src[pos] == '-' || src[pos] == '+' || src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E'))
            ++pos;
        std::string tok = src.substr(start, pos - start);
        if (tok.find('.') != std::string::npos || tok.find('e') != std::string::npos || tok.find('E') != std::string::npos) {
            node->kind = json_object::kDouble;
            node->number = std::stod(tok);
            node->integer = static_cast<std::int64_t>(node->number);
        } else {
            node->kind = json_object::kInt;
            node->integer = std::stoll(tok);
            node->number = static_cast<double>(node->integer);
        }
        return node;
    }
};
}

extern "C" json_object *json_object_from_file(const char *path) {
    std::ifstream in(path);
    if (!in) return nullptr;
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    MiniJsonParser parser{content};
    return parser.parse_value().release();
}
extern "C" int json_object_put(json_object *j) { delete j; return 1; }
extern "C" int json_object_object_get_ex(const json_object *j, const char *key, json_object **out) {
    auto it = j->object.find(key);
    if (it == j->object.end()) { *out = nullptr; return 0; }
    *out = it->second->kind == json_object::kNull ? nullptr : it->second.get();
    return 1;
}
extern "C" std::size_t json_object_array_length(const json_object *j) { return j->array.size(); }
extern "C" json_object *json_object_array_get_idx(const json_object *j, std::size_t i) { return j->array.at(i).get(); }
extern "C" const char *json_object_get_string(json_object *j) { return j->text.c_str(); }
extern "C" std::int64_t json_object_get_int64(json_object *j) { return j->integer; }
extern "C" double json_object_get_double(const json_object *j) { return j->number; }
extern "C" int json_object_get_boolean(const json_object *j) { return j->boolean ? 1 : 0; }
"""


def test_k3_python_panel_packers_match_cpp_bit_exact(tmp_path):
    """Compile-time NumPy panel packers match panels.h bit-for-bit."""
    import shutil
    import subprocess

    import numpy as np

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.dialects.hardware.spacemit.k3.ops.pack_panel import (
        pack_bf16_ime2,
        pack_bf16_panel_v2,
        pack_f32_panel,
        pack_gdn_conv,
        pack_q4_v2,
        pack_q8_v2,
    )

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")

    rng = np.random.default_rng(2026)
    q4_raw = rng.integers(0, 256, size=(2, 35, 2, 144), dtype=np.uint8)
    q8_raw = rng.integers(0, 256, size=(260, 256, 34), dtype=np.uint8)
    bf16_ime_raw = (rng.uniform(-2.0, 2.0, size=(128, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    bf16_outer_raw = (rng.uniform(-2.0, 2.0, size=(260, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    f32_router_raw = rng.uniform(-1.5, 1.5, size=(256, 2048)).astype(np.float32)
    conv_raw = rng.uniform(-1.0, 1.0, size=(64, 1, 4)).astype(np.float32)

    q4_py = pack_q4_v2(q4_raw, 2, 35, 2)
    q8_py, has_tail = pack_q8_v2(q8_raw, 260, 256)
    assert has_tail
    bf16_ime_py, bf16_scale = pack_bf16_ime2(bf16_ime_raw, 2048, 128)
    bf16_outer_py, is_outer = pack_bf16_panel_v2(bf16_outer_raw, 2048, 260)
    assert is_outer
    f32_router_py = pack_f32_panel(f32_router_raw, 2048, 256)
    conv_py = pack_gdn_conv(conv_raw, (64, 1, 4))

    for name, arr in (
        ("q4_raw", q4_raw), ("q4_py", q4_py),
        ("q8_raw", q8_raw), ("q8_py", q8_py),
        ("bf16_ime_raw", bf16_ime_raw), ("bf16_ime_py", bf16_ime_py),
        ("bf16_outer_raw", bf16_outer_raw), ("bf16_outer_py", bf16_outer_py),
        ("f32_router_raw", f32_router_raw), ("f32_router_py", f32_router_py),
        ("conv_raw", conv_raw), ("conv_py", conv_py),
    ):
        (tmp_path / f"{name}.bin").write_bytes(np.ascontiguousarray(arr).tobytes())

    source = tmp_path / "check_packers.cc"
    binary = tmp_path / "check_packers"
    source.write_text(f"""
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <ftt/arch/spacemit/panels.h>

using namespace ftt::k3;

static std::vector<std::uint8_t> load(const std::string &path) {{
    std::ifstream in(path, std::ios::binary);
    assert(in.good());
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}}

int main(int argc, char **argv) {{
    assert(argc == 2);
    const std::string dir = argv[1];
    // 1. Q4PanelV2
    {{
        auto raw = load(dir + "/q4_raw.bin"), py = load(dir + "/q4_py.bin");
        std::vector<Q4PanelV2> cpp(2 * 2 * 2);
        for (int e = 0; e < 2; ++e)
            for (int t = 0; t < 2; ++t)
                for (int b = 0; b < 2; ++b)
                    pack_q4(cpp[(e * 2 + t) * 2 + b],
                            raw.data() + ((e * 35 + t * 32) * 2 + b) * 144, 2 * 144, std::min(32, 35 - t * 32));
        assert(py.size() == cpp.size() * sizeof(Q4PanelV2));
        assert(std::memcmp(py.data(), cpp.data(), py.size()) == 0);
    }}
    // 2. Q8PanelV2 + compact tail
    {{
        auto raw = load(dir + "/q8_raw.bin"), py = load(dir + "/q8_py.bin");
        constexpr int cols = 260, blocks = 256, stride = blocks * 34;
        std::vector<std::uint8_t> cpp(q8_hc_down_panel_bytes + 4 * stride);
        auto *panels = reinterpret_cast<Q8PanelV2 *>(cpp.data());
        for (int t = 0; t < 9; ++t)
            for (int b = 0; b < blocks; ++b)
                pack_q8(panels[t * blocks + b], raw.data() + (t * 32 * stride) + b * 34,
                        stride, std::min(32, cols - t * 32));
        std::memcpy(cpp.data() + q8_hc_down_panel_bytes, raw.data() + 256 * stride, 4 * stride);
        assert(py == cpp);
    }}
    // 3. BF16Ime2Panel
    {{
        auto raw = load(dir + "/bf16_ime_raw.bin"), py = load(dir + "/bf16_ime_py.bin");
        const auto *src = reinterpret_cast<const std::uint16_t *>(raw.data());
        const float scale = dense::bf16_ime2_weight_scale(src, 2048, 128);
        assert(std::abs((1.f / scale) - {bf16_scale!r}) < 1e-12);
        std::vector<_Float16> cpp(128 * 2048);
        for (int col = 0; col < 128; col += 16)
            dense::pack_bf16_ime2_tile(cpp.data() + col * 2048, src + col * 2048, 2048, 16, 16, scale);
        assert(py.size() == cpp.size() * sizeof(_Float16));
        assert(std::memcmp(py.data(), cpp.data(), py.size()) == 0);
    }}
    // 4. BF16PanelV2 outer
    {{
        auto raw = load(dir + "/bf16_outer_raw.bin"), py = load(dir + "/bf16_outer_py.bin");
        const auto *src = reinterpret_cast<const std::uint16_t *>(raw.data());
        std::vector<std::uint16_t> cpp(260 * 2048);
        for (int col = 0; col < 260; col += 32)
            dense::pack_bf16_tile(cpp.data() + col * 2048, src + col * 2048, 2048, 260, col, std::min(32, 260 - col));
        assert(py.size() == cpp.size() * sizeof(std::uint16_t));
        assert(std::memcmp(py.data(), cpp.data(), py.size()) == 0);
    }}
    // 5. F32Panel router + hi/lo IME2
    {{
        auto raw = load(dir + "/f32_router_raw.bin"), py = load(dir + "/f32_router_py.bin");
        const auto *src = reinterpret_cast<const float *>(raw.data());
        std::vector<std::uint8_t> cpp(dense::f32_panel_bytes(2048, 256));
        auto *dst = reinterpret_cast<float *>(cpp.data());
        for (int col = 0; col < 256; col += 32)
            dense::pack_dense(dst + col * 2048, src + col * 2048, 2048, 32);
        const float scale = dense::ime2_weight_scale(src, 256 * 2048);
        const float out_scale = 1.f / scale;
        auto *extra = reinterpret_cast<_Float16 *>(dst + 256 * 2048);
        std::memcpy(extra + 2 * 256 * 2048, &out_scale, sizeof(out_scale));
        for (int col = 0; col < 256; col += 32) {{
            dense::pack_ime2<false>(extra + col * 2048, src + col * 2048, 2048, 32, scale);
            dense::pack_ime2<true>(extra + 256 * 2048 + col * 2048, src + col * 2048, 2048, 32, scale);
        }}
        assert(py == cpp);
    }}
    // 6. GDN conv
    {{
        auto raw = load(dir + "/conv_raw.bin"), py = load(dir + "/conv_py.bin");
        const auto *src = reinterpret_cast<const float *>(raw.data());
        std::vector<float> cpp(64 * 4);
        for (int ch = 0; ch < 64; ch += 8)
            for (int tap = 0; tap < 4; ++tap)
                for (int lane = 0; lane < 8; ++lane)
                    cpp[ch * 4 + tap * 8 + lane] = src[(ch + lane) * 4 + tap];
        assert(py.size() == cpp.size() * sizeof(float));
        assert(std::memcmp(py.data(), cpp.data(), py.size()) == 0);
    }}
    return 0;
}}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary), str(tmp_path)], check=True, timeout=30)


def test_k3_standard_rdata_v4_mmap_and_bf16_bundle(tmp_path):
    """Standard flagmega.rdata-index/v4 assets/rdata.bin maps directly via ftt::k3::Readonly mmap."""
    import shutil
    import subprocess

    import numpy as np

    from flagmega import ir
    from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3, pack_rdata, verify_rdata
    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.io.checkpoint_storage import DictStorage, RawTensorMeta

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1, 2048)))
    w_bf16 = builder.weight("w_bf16", ir.tensor_type("bfloat16", (128, 2048)), key="w_bf16", source="memory")
    w_f32 = builder.call("tensors.cast", (w_bf16,), ir.tensor_type("float32", (128, 2048)), attrs={"dtype": "float32"})
    y = builder.call("math.matmul", (x, w_f32), ir.tensor_type("float32", (1, 128)),
                     attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (x,), (y,))
    mod = builder.build(entry="main")
    from flagmega.compiler import Compiler
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, describe_cpp_package, render_cpp_package
    from flagmega.options import CompileOptions
    compiled = Compiler(CompileOptions(target="spacemit-k3", codegen_backend="cpp")).compile(mod).module

    rng = np.random.default_rng(7)
    raw_u16 = (rng.uniform(-1.0, 1.0, size=(128, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    import torch
    ckpt = DictStorage(
        {},
        {"w_bf16": RawTensorMeta(key="w_bf16", dtype_name="bfloat16", shape=(128, 2048), source="memory")},
        {"w_bf16": torch.from_numpy(raw_u16.view(np.int16)).view(torch.bfloat16)},
    )
    plan = ir.verify_buffer_plan(compiled)
    panel_buf = next(b for b in plan.buffers if b.storage == "rdata")
    assets = tmp_path / "assets"
    index = pack_rdata(compiled, ckpt, assets, source_layout=False)
    assert index["schema"] in {RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3}
    assert index["image"] == "rdata.bin"
    verify_rdata(assets, module=compiled)

    pkg = describe_cpp_package(compiled)
    generated_cpp = render_cpp_package(pkg, CPP_RENDERER_VERSION)
    arg_roles = [arg["role"] for arg in pkg["native_runner"]["arguments"]]
    x_vec = rng.uniform(-1.0, 1.0, size=(2048,)).astype(np.float32)
    w_f32_ref = (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    y_ref = x_vec @ w_f32_ref.T
    (tmp_path / "x.bin").write_bytes(x_vec.tobytes())
    (tmp_path / "y_ref.bin").write_bytes(y_ref.astype(np.float32).tobytes())

    source = tmp_path / "readonly_test.cc"
    binary = tmp_path / "readonly_test"
    source.write_text(_JSON_C_TEST_SHIM + "\n#include <ftt/arch/spacemit/runtime.h>\n" + generated_cpp + f"""
int main() {{
    Document doc({json.dumps(str(assets / "rdata.index.json"))});
    Readonly ro({json.dumps(str(assets))}, doc.root());
    const std::uint64_t off = {int(panel_buf.offset)};
    auto *ptr = ro.at(off);
    assert(ptr != nullptr);
    const auto *hdr = reinterpret_cast<const BF16Ime2BundleHeader *>(ptr);
    assert(hdr->magic == k3_bf16_ime2_bundle_magic);
    assert(hdr->k == 2048 && hdr->n == 128);
    assert(hdr->flags == 0 && hdr->q8_off == 0 && hdr->output_scale > 0.f);
    assert(hdr->canonical_off == 64);
    assert(hdr->ime2_off >= hdr->canonical_off + 128 * 2048 * 2);
    bool threw = false;
    try {{ (void)ro.at(ro.nbytes()); }} catch (const std::runtime_error &) {{ threw = true; }}
    assert(threw);

    // Execute generated flagmega_k3_launch end-to-end against standard rdata.bin mmap.
    std::vector<float> x(2048), y(128, 0.f), y_ref(128);
    std::vector<Byte> ws(4096, 0);
    std::ifstream({json.dumps(str(tmp_path / "x.bin"))}, std::ios::binary).read(
        reinterpret_cast<char *>(x.data()), 2048 * sizeof(float));
    std::ifstream({json.dumps(str(tmp_path / "y_ref.bin"))}, std::ios::binary).read(
        reinterpret_cast<char *>(y_ref.data()), 128 * sizeof(float));
    std::vector<void *> args;
    for (const char *role : {{{", ".join(json.dumps(r) for r in arg_roles)}}}) {{
        if (std::string_view(role) == "parameter") args.push_back(x.data());
        else if (std::string_view(role) == "result") args.push_back(y.data());
        else args.push_back(ws.data());
    }}
    LaunchContext ctx{{&ro, [](void *u, std::uint64_t o) -> Byte * {{
        return static_cast<Readonly *>(u)->at(o);
    }}, nullptr}};
    assert(flagmega_k3_launch(args.data(), &ctx, 1) == 0);
    for (int i = 0; i < 128; ++i)
        assert(std::isfinite(y[i]) && std::abs(y[i] - y_ref[i]) < 1e-4f);
    return 0;
}}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), "-ldl"], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_projection_modes_use_packed_panels(tmp_path):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "packed_dispatch.cc"
    binary = tmp_path / "packed_dispatch"
    source.write_text("""
#include <cassert>
#include <cstdio>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

template <std::size_t N>
void check(const char *name, const std::array<float, N> &actual, const std::array<float, N> &expected) {
    double aa = 0, bb = 0, ab = 0;
    float max_abs = 0;
    for (std::size_t i = 0; i < N; ++i) {
        assert(std::isfinite(actual[i]));
        aa += double(actual[i]) * actual[i];
        bb += double(expected[i]) * expected[i];
        ab += double(actual[i]) * expected[i];
        max_abs = std::max(max_abs, std::abs(actual[i] - expected[i]));
    }
    const double cosine = ab / std::sqrt(aa * bb);
    std::fprintf(stderr, "%s max_abs=%.9g cosine=%.9g\\n", name, max_abs, cosine);
    assert(cosine >= 0.9999 && max_abs <= 1.e-5f);
}

void q8() {
    constexpr Index cols = 3, width = 64, stride = 68;
    std::array<Byte, cols * stride> canonical{}, zero{};
    Q8PanelV2 panels[2];
    for (Index col = 0; col < cols; ++col) {
        for (Index block = 0; block < 2; ++block) {
            auto *raw = canonical.data() + col * stride + block * 34;
            const _Float16 scale = 0.00390625f * (1 + col + block);
            std::memcpy(raw, &scale, 2);
            for (Index i = 0; i < 32; ++i) raw[2 + i] = (i * 13 % 21) - 10 + col;
        }
    }
    for (Index block = 0; block < 2; ++block) pack_q8(panels[block], canonical.data() + block * 34, stride, cols);
    std::array<float, width> input{};
    std::array<float, cols> actual{}, expected{};
    const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {1, width}, {width, 1});
    const Tensor w(zero.data(), Type::u8, {cols, stride}, {stride, 1}, reinterpret_cast<const Byte *>(panels));
    const Tensor out(reinterpret_cast<Byte *>(actual.data()), Type::f32, {1, cols}, {cols, 1});
    for (std::string_view mode : {"", "q8_0_rne_f32", "ggml_q8_1", "ggml_q8_1_fp32"}) {
        // Aligned inputs isolate dispatch for the default mode. GGML inputs
        // include exact ties and a block whose scale changes on FP16 rounding.
        for (Index i = 0; i < width; ++i) input[i] = (i * 3 % 17 - 8) * 0.125f;
        input[0] = input[32] = 127 * 0.125f;
        if (mode.starts_with("ggml")) {
            input[1] = 0.0625f;
            input[2] = -0.3125f;
            input[32] = 7.37f;
        }
        const auto reference = activations(x, 1, width, mode == "q8_0_rne_f32" ? "" : mode);
        for (Index col = 0; col < cols; ++col) {
            float decoded[width];
            ftt::quantized::decode_row<GGML::Q8_0>(canonical.data() + col * stride, decoded, width);
            expected[col] = dot(reference.data(), decoded, width);
        }
        quantized_matmul({x, w}, {out}, "Q8_0", mode);
        check(mode.empty() ? "Q8_0 default" : mode.data(), actual, expected);
    }
}

void q8_hc_tail() {
    constexpr int blocks = 256, cols = 260, lanes = 4;
    constexpr int tail = cols / q8_panel_n;
    std::vector<Q8PanelV2> weights((tail + 1) * blocks);
    std::array<ActivationBlock, blocks> activation{};
    std::array<float, cols> actual{};
    std::array<float, lanes> expected{};
    for (int k = 0; k < blocks; ++k) {
        activation[k].scale = 0.003731f * (1 + k % 13);
        auto &panel = weights[tail * blocks + k];
        std::fill_n(activation[k].qs, 32, k % 2 ? 127 : -128);
        for (int n = 0; n < lanes; ++n) {
            panel.scale[n] = _Float16(0.0234f + 0.00113f * ((n + k) % 11));
            std::fill_n(panel.qs[0][0][n], 16, -128 + n);
            std::fill_n(panel.qs[0][1][n], 16, -128 + (n + k) % 7);
            const int dot = 16 * activation[k].qs[0] * (-256 + n + (n + k) % 7);
            expected[n] = std::fma(float(dot), activation[k].scale * float(panel.scale[n]), expected[n]);
        }
    }
    q8_matmul(nullptr, weights.data(), 0, activation.data(), 1, cols, blocks, actual.data(),
              [](auto, auto, auto) { std::abort(); });
    assert(std::equal(expected.begin(), expected.end(), actual.end() - lanes));
}

void q4() {
    constexpr Index width = 256, stride = 144, experts = 2, cols = 3, tokens = 2, k = 2;
    constexpr Index bank_stride = cols * stride;
    std::array<std::array<Byte, experts * bank_stride>, 2> canonical{};
    std::array<Byte, experts * bank_stride> zero{};
    Q4PanelV2 panels[2][experts];
    for (Index bank = 0; bank < 2; ++bank) {
        for (Index expert = 0; expert < experts; ++expert) {
            auto *base = canonical[bank].data() + expert * bank_stride;
            for (Index col = 0; col < cols; ++col) {
                auto *raw = base + col * stride;
                const _Float16 d = 0.001953125f * (1 + expert + bank), dmin = 0.00390625f;
                std::memcpy(raw, &d, 2);
                std::memcpy(raw + 2, &dmin, 2);
                std::fill_n(raw + 4, 12, 1 + col);
                for (Index i = 16; i < stride; ++i) raw[i] = (i * (7 + bank) + expert + col) % 256;
            }
            pack_q4(panels[bank][expert], base, stride, cols);
        }
    }
    std::array<float, tokens * k * width> input{};
    for (Index i = 0; i < Index(input.size()); ++i) input[i] = (i * 7 % 23 - 11) * 0.0078125f;
    for (Index i = 0; i < Index(input.size()); i += 64) {
        input[i] = 127 * 0.001953125f;
        input[i + 1] = 0.0009765625f;
        input[i + 32] = 0.213f;
    }
    std::int32_t selected[tokens * k] = {1, 0, 1, 1};
    float route_weights[tokens * k] = {0.625f, 0.375f, 0.25f, 0.75f};
    const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {tokens, width}, {width, 1});
    const Tensor routed(reinterpret_cast<Byte *>(input.data()), Type::f32, {tokens, k, width}, {k * width, width, 1});
    const Tensor ids(reinterpret_cast<Byte *>(selected), Type::i32, {tokens, k}, {k, 1});
    const Tensor routes(reinterpret_cast<Byte *>(route_weights), Type::f32, {tokens, k}, {k, 1});
    const auto weight = [&](Index bank) {
        return Tensor(zero.data(), Type::u8, {experts, cols, stride}, {bank_stride, stride, 1},
                      reinterpret_cast<const Byte *>(panels[bank]));
    };
    constexpr std::string_view mode = "ggml_q8_1";
    std::array<float, tokens * k * cols> actual_gate{}, expected_gate{};
    std::array<float, tokens * cols> actual_down{}, expected_down{};
    const auto reference = activations(routed, tokens * k, width, mode);
    for (Index route = 0; route < tokens * k; ++route) {
        for (Index col = 0; col < cols; ++col) {
            float gate[width], up[width];
            const Index offset = selected[route] * bank_stride + col * stride;
            ftt::quantized::decode_row<GGML::Q4_K>(canonical[0].data() + offset, gate, width);
            ftt::quantized::decode_row<GGML::Q4_K>(canonical[1].data() + offset, up, width);
            const float *a = reference.data() + route / k * width;
            expected_gate[route * cols + col] = ftt::silu(dot(a, gate, width)) * dot(a, up, width);
            expected_down[route / k * cols + col] += route_weights[route] * dot(reference.data() + route * width, gate, width);
        }
    }
    const Tensor gate_out(reinterpret_cast<Byte *>(actual_gate.data()), Type::f32, {tokens, k, cols}, {k * cols, cols, 1});
    const Tensor down_out(reinterpret_cast<Byte *>(actual_down.data()), Type::f32, {tokens, cols}, {cols, 1});
    routed_gate_up({x, ids, weight(0), weight(1)}, {gate_out}, "Q4_K", mode);
    routed_down({routed, ids, weight(0), routes}, {down_out}, "Q4_K", mode);
    check("Q4_K gate/up", actual_gate, expected_gate);
    check("Q4_K down", actual_down, expected_down);
}

int main(int argc, char **argv) {
    if (argc == 1) q8();
    else if (std::string_view(argv[1]) == "q8-hc-tail") q8_hc_tail();
    else q4();
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    for args in ([], ["q4"], ["q8-hc-tail"]):
        result = subprocess.run([str(binary), *args], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_k3_q8_tcm_decode_handles_uneven_tiles_and_tails(tmp_path, monkeypatch):
    import platform
    import subprocess
    from pathlib import Path

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.codegen.cpp.platforms.spacemit.k3.build import ISA

    model = Path("/proc/device-tree/model")
    if platform.machine() != "riscv64" or not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("requires a native SpacemiT K3 board")

    source = tmp_path / "q8_tcm.cc"
    binary = tmp_path / "q8_tcm"
    source.write_text("""
#include <ftt/arch/spacemit/q8_kernels.h>
#include <vector>

using namespace ftt::k3;

int main() {
    auto *stream = ftt::arch::a100_stream();
    if (!stream) return 1;
    std::atomic<int> ready{0};
    auto probe = [&](std::int64_t, std::int64_t, spert::Context *ctx) {
        const auto shared = ctx->shared_buffer();
        if (!shared.data || shared.size < 64 * (sizeof(ActivationBlock) + 4 * sizeof(Q8PanelV2))) return;
        std::array<std::uint8_t, 8195> input;
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = i % 251;
        auto *staged = static_cast<std::uint8_t *>(shared.data);
        for (int bytes : {2051, 4095, 4096, 4097, 8195}) {
            for (bool hint : {false, true}) {
                staged[bytes] = 255;
                if (hint) tcm_copy_rvv<true, false>(staged, input.data(), bytes, true);
                else tcm_copy_rvv<false, false>(staged, input.data(), bytes, true);
                if (staged[bytes] != 255 || !std::equal(input.begin(), input.begin() + bytes, staged)) return;
                std::array<std::uint8_t, 8196> result{};
                result[bytes] = 255;
                memcpy_tcm_store_u4(result.data(), staged, bytes, hint);
                if (result[bytes] != 255 || !std::equal(input.begin(), input.begin() + bytes, result.begin())) return;
            }
        }
        ++ready;
    };
    if (ftt::arch::launch_a100(*stream, 0, 8, probe, ftt::arch::resident_dispatch).sync() != spert::Status::Ok
        || ready != 8) return 2;

    constexpr int rows = 16;
    for (const auto blocks : {64, 67, 128, 256, 384}) {
        std::vector<ActivationBlock> a(rows * blocks);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < blocks; ++k) {
                auto &block = a[r * blocks + k];
                block.scale = 0.125f + 0.003731f * ((r + k) % 13);
                for (int j = 0; j < 32; ++j) block.qs[j] = (r + k + 3 * j) % 19 - 9;
            }
        }
        for (const auto tiles : {1, 5, 7, 8, 9, 16, 31, 32, 35, 64}) {
            if (tiles == 64 && blocks != 128) continue;
            const bool hc_down = tiles == 9 && blocks == 256;
            const int cols = hc_down ? 260 : tiles * q8_panel_n - (tiles == 64 ? 0 : 7);
            const auto stride = blocks * 34;
            std::vector<std::uint8_t> discarded(hc_down ? cols * stride : 0);
            std::vector<Q8PanelV2> weights(tiles * blocks);
            std::vector<float> out(cols + 2, -12345.f);
            for (int t = 0; t < tiles; ++t) {
                for (int k = 0; k < blocks; ++k) {
                    auto &panel = weights[t * blocks + k];
                    for (int n = 0; n < q8_panel_n; ++n) {
                        panel.scale[n] = static_cast<_Float16>(0.0234f + 0.00113f * ((t + n + k) % 11));
                        for (int j = 0; j < 32; ++j)
                            panel.qs[n / 8][j / 16][n % 8][j % 16] = (t + 2 * n + k + 5 * j) % 23 - 11;
                    }
                }
            }
            const auto unused = [](auto, auto, auto) { std::abort(); };
            q8_matmul(hc_down ? discarded.data() : nullptr, weights.data(), stride,
                      a.data(), 1, cols, blocks, out.data() + 1, unused);
            if (out.front() != -12345.f || out.back() != -12345.f) return 3;
            // The K-split path folds stored products, while the other decode
            // paths fuse each product into the running sum.
            const bool split_k = tiles < 8 && blocks >= 64 && !hc_down;
            const auto check_decode = [&](const ActivationBlock *activation, const float *actual) {
                for (int col = 0; col < cols; ++col) {
                    float expected = 0;
                    const int n = col % q8_panel_n;
                    for (int k = 0; k < blocks; ++k) {
                        const auto &w = weights[col / q8_panel_n * blocks + k];
                        int dot = 0;
                        for (int j = 0; j < 32; ++j)
                            dot += activation[k].qs[j] * w.qs[n / 8][j / 16][n % 8][j % 16];
                        const float scale = activation[k].scale * float(w.scale[n]);
                        expected = split_k ? expected + float(dot) * scale : std::fma(float(dot), scale, expected);
                    }
                    if (actual[col] != expected) return false;
                }
                return true;
            };
            if (!check_decode(a.data(), out.data() + 1)) return 4;
            std::vector<ActivationBlock> deferred(blocks);
            int prepared = 0;
            q8_matmul(hc_down ? discarded.data() : nullptr, weights.data(), stride,
                      deferred.data(), 1, cols, blocks, out.data() + 1, unused, [&] {
                ++prepared;
                std::copy_n(a.data(), blocks, deferred.data());
            });
            if (prepared != 1 || !check_decode(a.data(), out.data() + 1)) return 7;
            if (hc_down) {
                const auto tail_bytes = q8_hc_down_tail_bytes(cols, blocks);
                const auto extra = (tail_bytes + sizeof(Q8PanelV2) - 1) / sizeof(Q8PanelV2);
                auto compact = weights;
                compact.resize(compact.size() + extra);
                auto *tail = reinterpret_cast<std::uint8_t *>(compact.data()) + q8_hc_down_panel_bytes;
                for (int n = 0; n < cols - q8_hc_down_cols; ++n) {
                    for (int k = 0; k < blocks; ++k) {
                        const auto &panel = weights[8 * blocks + k];
                        std::memcpy(tail, panel.scale + n, 2);
                        std::memcpy(tail + 2, panel.qs[0][0][n], 16);
                        std::memcpy(tail + 18, panel.qs[0][1][n], 16);
                        tail += 34;
                    }
                }
                Q8CompactTailRegistration registration;
                registration.attach(compact.data(), q8_hc_down_panel_bytes + tail_bytes, cols, blocks);
                if (!q8_hc_down_compact_tail_ptr(compact.data(), cols, blocks)) return 8;
                q8_matmul(nullptr, compact.data(), 0, a.data(), 1, cols, blocks, out.data() + 1, unused);
                if (!check_decode(a.data(), out.data() + 1)) return 9;
            }
            if (tiles != 9) continue;
            std::vector<float> scan(rows * cols), single(cols);
            q8_matmul(nullptr, weights.data(), 0, a.data(), rows, cols, blocks, scan.data(), unused);
            for (int r = 0; r < rows; ++r) {
                const auto *activation = a.data() + r * blocks;
                q8_matmul(nullptr, weights.data(), 0, activation, 1, cols, blocks, single.data(), unused);
                if (!check_decode(activation, single.data())) return 5;
                for (int t = 0; t < tiles; ++t) {
                    float reference[q8_panel_n];
                    q8_dot(weights.data() + t * blocks, activation, blocks, reference);
                    const int col = t * q8_panel_n;
                    if (!std::equal(reference, reference + std::min(q8_panel_n, cols - col),
                                    scan.data() + r * cols + col)) return 6;
                }
            }
        }
    }
}
""")
    subprocess.run([
        "g++", "-std=c++20", "-fno-fast-math", "-ffp-contract=off", "-O3", "-pthread",
        f"-march={ISA}", "-DFTT_ARCH_SPACEMIT_K3", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-lspert", "-ldl", "-o", str(binary),
    ], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_Q8_SHARE", raising=False)
    monkeypatch.setenv("FLAGMEGA_K3_Q8_TCM_STAGGER", "1")
    monkeypatch.delenv("FLAGMEGA_K3_Q8_TCM_TILES", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_Q8_HC_DOWN_CHUNK", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_Q8_HC_DOWN_SINGLE_BURST", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_hybrid_pool_visits_every_task_and_recovers_after_exception(tmp_path):
    import shutil
    import subprocess

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    source = tmp_path / "hybrid_pool.cc"
    source.write_text("""
#include <ftt/arch/spacemit/thread_pool.h>

int main() {
    std::array<std::atomic<int>, 33> counts{};
    try {
        ftt::arch::parallel_for_all_16(33, [](std::int64_t i) {
            if (i == 13) throw std::runtime_error("worker");
        });
        return 1;
    } catch (const std::runtime_error &) {
    }
    ftt::arch::parallel_for_all_16(33, [&](std::int64_t i) {
        ftt::arch::parallel_for_all_16(2, [&](std::int64_t) { ++counts.at(i); });
    });
    for (auto &count : counts) if (count != 2) return 2;
}
""")
    binary = tmp_path / "hybrid_pool"
    subprocess.run([
        compiler, "-std=c++20", "-pthread", "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_reduce_sum_supports_output_aliasing_first_row(tmp_path):
    import shutil
    import subprocess

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    source = tmp_path / "reduce_alias.cc"
    source.write_text("""
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    std::array<float, 4 * 2048> x{};
    for (Index i = 0; i < 4; ++i) std::fill_n(x.data() + i * 2048, 2048, float(i + 1));
    auto *data = reinterpret_cast<Byte *>(x.data());
    const Tensor input(data, Type::f32, {1, 4, 2048}, {8192, 2048, 1});
    const Tensor output(data, Type::f32, {1, 2048}, {2048, 1});
    reduce_sum({input}, {output}, {1});
    if (std::any_of(x.begin(), x.begin() + 2048, [](float v) { return v != 10.f; })) return 1;
}
""")
    binary = tmp_path / "reduce_alias"
    subprocess.run([
        compiler, "-std=c++20", "-pthread", "-DFTT_ARCH_SPACEMIT_K3", "-I", str(FTT_INCLUDE_DIR),
        str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_persistent_a100_team_launches_nested_work_and_recovers(tmp_path):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    (tmp_path / "spert.hpp").write_text(r"""
#pragma once
#include <chrono>
#include <future>
#include <latch>
#include <thread>
#include <utility>
#include <vector>

namespace spert {
enum class Status { Ok, InvalidArg, Failed, Timeout };
struct Grid { int workers; };
struct Context {
    int id;
    std::latch *entered;
    int program_id() {
        if (auto *start = std::exchange(entered, nullptr)) start->count_down();
        return id;
    }
    struct Buffer { void *data; std::size_t size; };
    Buffer shared_buffer() const { return {nullptr, 0}; }
};
struct Future {
    std::shared_future<void> done;
    bool valid() const { return done.valid(); }
    Status sync(int milliseconds = 0) const {
        if (milliseconds && done.wait_for(std::chrono::milliseconds(milliseconds)) != std::future_status::ready)
            return Status::Timeout;
        done.get();
        return Status::Ok;
    }
};
inline int backend(const char *) { return 0; }
struct Info { int core_arch_id, vlen, num_cores; };
inline Info backend_info(int) { return {0xa064, 128, 8}; }
inline int launches = 0;
struct Stream {
    explicit Stream(int) {}
    bool valid() const { return true; }
    template<class Task>
    Future launch(Grid grid, Task task) {
        ++launches;
        auto entered = std::make_shared<std::latch>(grid.workers);
        std::vector<std::thread> threads;
        for (int i = 0; i < grid.workers; ++i) {
            threads.emplace_back([=] {
                Context ctx{i, entered.get()};
                task(&ctx);
            });
        }
        entered->wait();
        // Model a caller descheduled longer than the resident idle timeout
        // while all eight workers are still starting the first dispatch.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return {std::async(std::launch::async, [threads = std::move(threads)]() mutable {
            for (auto &thread : threads) thread.join();
        }).share()};
    }
};
}
""")
    source, binary = tmp_path / "team.cc", tmp_path / "team"
    launcher = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "entry_function": "decode", "constant_recipes": [], "native_runtime_dimensions": [],
        "native_runner": {"arguments": [{"dtype": "uint8"}]},
        "device_functions": [{
            "name": "decode", "arguments": ["data"], "scalar": {}, "dimensions": {}, "team_safe": "true",
            "statements": [
                {"nested": False, "empty_count": 3},
                {"nested": False, "kernel": "routing",
                 "values": ["{Tensor(context.readonly_at(0), Type::f32, {1, 4}, {4, 1})}",
                            "{Tensor(data + 16, Type::f32, {1, 1}, {1, 1}), "
                            "Tensor(data + 20, Type::i32, {1, 1}, {1, 1})}", "1", "1.f", '"sigmoid"', "true"]},
            ],
        }],
    }, CPP_RENDERER_VERSION)
    source.write_text(launcher + r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::arch;
using namespace ftt::k3;

int main() {
    unsetenv("FLAGMEGA_K3_A100_TEAM");
    assert(!a100_team_enabled());
    setenv("FLAGMEGA_K3_A100_TEAM", "0", 1);
    auto *stream = a100_stream();
    assert(!run_in_a100_team(stream, [] { std::abort(); }));
    setenv("FLAGMEGA_K3_A100_TEAM", "1", 1);
    int visits[17] = {}, single_count = 0;
    const auto run = [&] {
        auto *w = a100_team();
        assert(w && w->ctx->program_id() == w->id);
        auto data = w->team->shared_scratch<int>(w->workers);
        for (int repeat = 0; repeat < 100; ++repeat) {
            data[w->id] = repeat + w->id;
            w->run_single([&] {
                ++single_count;
                for (int i = 0; i < w->workers; ++i) assert(data[i] == repeat + i);
            });
        }
        const auto task = [&](auto first, auto last, spert::Context *ctx) {
            assert(ctx == w->ctx && first == 3 + w->id * 13 / 8 && last == 3 + (w->id + 1) * 13 / 8);
            for (auto i = first; i < last; ++i) ++visits[i];
        };
        assert(launch_a100(*stream, 3, 16, task).sync() == spert::Status::Ok);
        assert(launch_a100(*stream, 3, 16, task, resident_dispatch).sync() == spert::Status::Ok);
        assert(parallel_for_a100(0, 17, [&](auto i, int id) {
            assert(id >= 0 && id < 8);
            ++visits[i];
        }));
        w->run_single([&] {
            w->team->shared_flag().store(true);
            w->team->shared_turns()[0].value.store(1);
        });
        w->reset_shared_dispatch();
        assert(!w->team->shared_flag().load() && w->team->shared_turns()[0].value.load() == 0);
        w->run_parallel(3, [&](auto first, auto last) {
            for (auto i = first; i < last; ++i) ++visits[i];
        });
        w->run_single([&] {
            for (int i = 0; i < 17; ++i) assert(visits[i] == (i < 3 ? 2 : i < 16 ? 3 : 1));
        });
    };
    assert(run_in_a100_team(stream, run));
    assert(single_count == 100 && spert::launches == 1 && !a100_team());
    for (int failing_id : {0, 5}) {
        try {
            run_in_a100_team(stream, [&] {
                auto *w = a100_team();
                if (failing_id == 0) {
                    w->run_single([] { throw std::logic_error("single failure"); });
                } else {
                    auto completion = launch_a100(*stream, 0, 8, [](auto, auto, auto *) {});
                    if (w->id == failing_id) throw std::logic_error("nested failure");
                    (void)completion.sync();
                }
            });
            assert(false);
        } catch (const std::logic_error &) {}
        assert(run_in_a100_team(stream, [] {
            auto *w = a100_team();
            assert(w && w->local_sense == 0);
            w->barrier();
        }));
    }
    struct Data {
        float logits[4]{1.f, 2.f, -2.f, 4.f};
        float score = 0;
        std::int32_t expert = -1;
        std::atomic<int> team_resolves{0};
    } data;
    void *args[] = {&data};
    std::uint64_t spans[8]{};
    LaunchContext context{&data, [](void *state, std::uint64_t offset) -> Byte * {
        if (offset == shared_pool_request) return nullptr;
        auto *value = static_cast<Data *>(state);
        if (a100_team()) ++value->team_resolves;
        return reinterpret_cast<Byte *>(value->logits);
    }, spans};
    const int launches = spert::launches;
    assert(flagmega_k3_launch(args, &context, 2) == 0 && context.ordinal == 4);
    assert(spert::launches == launches && data.score == 1.f && data.expert == 3 && data.team_resolves == 0);
    data.expert = -1;
    assert(flagmega_k3_launch(args, &context, 1) == 0 && context.ordinal == 4 && data.expert == 3);
    assert(spans[0] && std::is_sorted(std::begin(spans), std::end(spans)));
    assert(data.team_resolves == a100_workers);
    setenv("FLAGMEGA_K3_A100_TEAM", "0", 1);
    assert(!run_in_a100_team(stream, [] { std::abort(); }));
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-DFTT_SPACEMIT_SPERT", "-I", str(tmp_path), "-I", str(FTT_INCLUDE_DIR),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)


def test_k3_q4_hp_quantizer_dense_matches_strided_scalar_bit_for_bit(tmp_path):
    import platform
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "q4_hp.cc", tmp_path / "q4_hp"
    source.write_text(r"""
#include <cassert>
#include <cfenv>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    std::fesetround(FE_TONEAREST);
    constexpr Index rows = 9, width = 512;
    alignas(64) float dense[rows * width] = {}, strided[rows * width * 2] = {};
    for (Index i = 0; i < rows * width; ++i) {
        const Index g = i / 32, k = i % 32;
        const float scale = std::ldexp(float(g % 13 + 1), int(g % 7) - 4);
        // Include positive and negative ties, uneven group peaks and a zero super-block.
        const float value = g < 8 ? 0.f : (k == 0 ? 127.f : (k % 2 ? 1.f : -1.f) * (k + .5f)) * scale;
        dense[i] = strided[i * 2] = value;
    }
    const Tensor packed(reinterpret_cast<Byte *>(dense), Type::f32, {rows, width}, {width, 1});
    const Tensor reference(reinterpret_cast<Byte *>(strided), Type::f32, {rows, width}, {width * 2, 2});
    const auto scalar = quantize(reference, true, "q8_1_rne_hp");
    const std::vector<ActivationBlock> expected(scalar.begin(), scalar.end());
    const auto actual = quantize(packed, true, "q8_1_rne_hp");
    assert(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        assert(std::bit_cast<std::uint32_t>(actual[i].scale) == std::bit_cast<std::uint32_t>(expected[i].scale));
        assert(actual[i].sum == expected[i].sum);
        assert(std::equal(std::begin(actual[i].qs), std::end(actual[i].qs), std::begin(expected[i].qs)));
    }
    assert(actual[0].sum == 0 && actual[8].qs[0] == 127 && actual[8].qs[1] == 2 && actual[8].qs[2] == -2);
    std::vector<ActivationBlock> hidden(expected.size());
    for (Index i = 0; i < rows * width / 256; ++i)
        routed_q4::quantize_rne_hp_block(dense + i * 256, hidden.data() + i * 8);
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        assert(std::bit_cast<std::uint32_t>(hidden[i].scale) == std::bit_cast<std::uint32_t>(expected[i].scale));
        assert(hidden[i].sum == expected[i].sum);
        assert(std::equal(std::begin(hidden[i].qs), std::end(hidden[i].qs), std::begin(expected[i].qs)));
    }
}
""")
    command = [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3"]
    if platform.machine().startswith("riscv"):
        command.append("-march=rv64gcv_zfh")
    subprocess.run([*command, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)


@pytest.fixture(params=[False, True], ids=["host", "a100"])
def k3_native_flags(request):
    import platform
    from pathlib import Path

    from flagmega.codegen.cpp.platforms.spacemit.k3.build import ISA

    if not request.param:
        return [], []
    model = Path("/proc/device-tree/model")
    if platform.machine() != "riscv64" or not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("requires a native SpacemiT K3 board")
    return [f"-march={ISA}", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT"], ["-lspert", "-ldl"]


def test_k3_dual_bf16_panel_dispatch(tmp_path, monkeypatch, k3_native_flags):
    """Compile-time opt-in BF16+Q8 dual panel in standard rdata-index/v4 dispatches Q8 on decode and BF16 on prefill."""
    import shutil
    import subprocess

    import numpy as np
    import torch

    from flagmega import ir
    from flagmega.artifacts.rdata import RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3, pack_rdata, verify_rdata
    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.compiler import Compiler
    from flagmega.io.checkpoint_storage import DictStorage, RawTensorMeta
    from flagmega.options import CompileOptions

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    k, n = 8192, 260
    raw = np.empty((n, k), dtype=np.uint16)
    cols = np.arange(n, dtype=np.int32)[:, None]
    js = np.arange(k, dtype=np.int32)[None, :]
    vals = (((cols * 11 + js * 7) % 53 - 26).astype(np.float32) / 128.0)
    raw[:] = (vals.view(np.uint32) >> 16).astype(np.uint16)

    monkeypatch.setenv("FLAGMEGA_K3_Q8_BF16_PANELS", "1")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1, k)))
    w = builder.weight("w", ir.tensor_type("bfloat16", (n, k)), key="w", source="memory")
    w_f32 = builder.call("tensors.cast", (w,), ir.tensor_type("float32", (n, k)), attrs={"dtype": "float32"})
    y = builder.call("math.matmul", (x, w_f32), ir.tensor_type("float32", (1, n)),
                     attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (x,), (y,))
    compiled = Compiler(CompileOptions(target="spacemit-k3", codegen_backend="cpp")).compile(
        builder.build(entry="main"), stop_after="bufferize",
    ).module
    plan = ir.verify_buffer_plan(compiled)
    w_buf = next(b for b in plan.buffers if b.storage == "rdata")
    ckpt = DictStorage(
        {},
        {"w": RawTensorMeta(key="w", dtype_name="bfloat16", shape=(n, k), source="memory")},
        {"w": torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)},
    )

    assets = tmp_path / "assets"
    index = pack_rdata(compiled, ckpt, assets, source_layout=False)
    assert index["schema"] in {RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3}
    verify_rdata(assets, module=compiled)

    source, binary = tmp_path / "dual.cc", tmp_path / "dual"
    source.write_text(_JSON_C_TEST_SHIM + f"""
#include <ftt/arch/spacemit/runtime.h>
using namespace ftt::k3;

int main() {{
    Document doc({json.dumps(str(assets / "rdata.index.json"))});
    Readonly ro({json.dumps(str(assets))}, doc.root());
    constexpr int k = 8192, n = 260, blocks = k / 32;
    const std::uint64_t off = {int(w_buf.offset)};
    auto *ptr = ro.at(off);
    const auto *hdr = reinterpret_cast<const BF16Ime2BundleHeader *>(ptr);
    assert(hdr->magic == k3_bf16_ime2_bundle_magic);
    assert((hdr->flags & 3u) == 3u && hdr->q8_off != 0);
    auto *weights = ptr + hdr->canonical_off;
    const auto *ime2 = reinterpret_cast<const _Float16 *>(ptr + hdr->ime2_off);
    const auto *q8 = reinterpret_cast<const Q8PanelV2 *>(ptr + hdr->q8_off);
    Q8CompactTailRegistration tail_reg;
    tail_reg.attach(q8, q8_hc_down_panel_bytes + q8_hc_down_tail_bytes(n, blocks), n, blocks);
    dense::BF16Ime2Panel desc{{ime2, reinterpret_cast<const std::uint16_t *>(weights), hdr->output_scale, q8}};
    const auto *tagged = reinterpret_cast<const Byte *>(dense::tag_bf16_ime2(&desc));
    assert((reinterpret_cast<std::uintptr_t>(tagged) & 3) == 3);
    assert(unwrap_dense_q8_panel(tagged) == q8);
    assert(q8_hc_down_compact_tail_ptr(q8, n, blocks) ==
           reinterpret_cast<const std::uint8_t *>(q8) + q8_hc_down_panel_bytes);

    const auto *raw_u16 = reinterpret_cast<const std::uint16_t *>(weights);
    const Tensor w(weights, Type::bf16, {{n, k}}, {{k, 1}}, tagged);
    for (int m : {{1, 3, 32}}) {{
        std::vector<float> x(m * k), actual(m * n), expected(m * n);
        for (int i = 0; i < m * k; ++i) x[i] = float((i * 3 + i / k) % 17 - 8) / 32;
        const Tensor a(reinterpret_cast<Byte *>(x.data()), Type::f32, {{m, k}}, {{k, 1}});
        const Tensor y(reinterpret_cast<Byte *>(actual.data()), Type::f32, {{m, n}}, {{n, 1}});
        matmul({{a, w}}, {{y}}, false, true);
        for (int r = 0; r < m; ++r)
            for (int col = 0; col < n; ++col)
                for (int j = 0; j < k; ++j)
                    expected[r * n + col] += x[r * k + j] * dense::expand(raw_u16[col * k + j]);
        for (int i = 0; i < m * n; ++i)
            assert(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) < (m == 1 ? .05f : 1e-5f));
        if (m == 1) {{
            assert(actual != expected);
            const auto act = quantize(a, false, "q8_0_rne_f32");
            q8_matmul(nullptr, q8, 0, act.data(), m, n, blocks, expected.data(), [](auto, auto, auto) {{}});
            assert(actual == expected);
        }}
    }}
    return 0;
}}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    subprocess.run([str(binary)], check=True, timeout=60)


def test_k3_mlp_hc_prepare_eight_matches_four(tmp_path, monkeypatch, k3_native_flags):
    import shutil
    import subprocess

    import numpy as np

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    source, binary = tmp_path / "mlp_hc.cc", tmp_path / "mlp_hc"
    source.write_text(r"""
#include <cassert>
#include <fstream>
#include <ftt/arch/spacemit/fused_kernels.h>
using namespace ftt::k3;

int main(int argc, char **argv) {
    assert(argc == 2);
    constexpr int width = 2048, count = 4 * width;
    constexpr float epsilon = 1e-6f;
    std::ofstream output(argv[1], std::ios::binary);
    const auto write = [&](const auto &values) {
        output.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    };
    std::array<float, count> src, injected, normalized, vector_mul;
    std::array<float, width> branch, scale, bias;
    for (int i = 0; i < count; ++i) {
        src[i] = float((i * 3 + i / width) % 19 - 9) / 32;
        vector_mul[i] = 0.5f + float(i % 29 + 8 * (i / 1024)) / 64;
    }
    for (int j = 0; j < width; ++j) {
        branch[j] = float(j % 11 - 5) / 32;
        scale[j] = 0.5f + float(j % 13) / 32 + float(j / 1024) * 0.75f;
        bias[j] = 0.125f + float(j % 7) / 64 + float(j / 1024) * 0.25f;
    }
    std::array<float, 4> scalar_mul{0.5f, 0.75f, 1.f, 1.25f};
    std::array<float, 4> inject_logits{}, inject_scales{0.25f, 0.5f, 0.75f, 1.f};
    float one = 1.f;
    const auto x = super_f32(src.data(), {1, 4, width}, {count, width, 1});
    const auto post = super_f32(injected.data(), {1, 4, width}, {count, width, 1});
    const auto b = super_f32(branch.data(), {1, width}, {width, 1});
    const auto s = super_f32(scale.data(), {width}, {1});
    const auto shift = super_f32(bias.data(), {width}, {1});
    const auto logits = super_f32(inject_logits.data(), {1, 4}, {4, 1});
    const auto s1 = super_f32(&one, {1}, {1});
    const auto s2 = super_f32(inject_scales.data(), {4}, {1});
    const auto beta = hc_injection_weights(logits, s1, s2, 0);
    for (bool scalar : {false, true}) {
        const auto mul = scalar ? super_f32(scalar_mul.data(), {1, 4, 1}, {4, 1, 1})
                                : super_f32(vector_mul.data(), {1, 4, width}, {count, width, 1});
        const RmsNormMul affine(mul, s, &shift, width, false, false);
        std::array<ActivationBlock, count / 32> activation;
        mlp_hc_prepare(x, b, post, affine, beta, epsilon, activation.data(), normalized.data());
        write(injected);
        write(normalized);
        for (int i = 0; i < count; ++i)
            normalized[i] = activation[i / 32].scale * activation[i / 32].qs[i % 32];
        write(normalized);
#ifdef FTT_SPACEMIT_SUPER_WORKERS
        assert(ftt::arch::a100_stream());
        constexpr int crop = 256, down_cols = 260;
        const auto make_weights = [](int k, int n) {
            std::vector<Q8PanelV2> weights((n + q8_panel_n - 1) / q8_panel_n * (k / 32));
            for (std::size_t tile = 0; tile < weights.size(); ++tile) {
                auto &w = weights[tile];
                for (int col = 0; col < q8_panel_n; ++col) {
                    w.scale[col] = _Float16(0.0009765625f);
                    for (int j = 0; j < 32; ++j)
                        w.qs[col / 8][j / 16][col % 8][j % 16] = int((tile + col * 3 + j * 7) % 19) - 9;
                }
            }
            return weights;
        };
        const auto down_weights = make_weights(count, down_cols), up_weights = make_weights(crop, count);
        const auto *down_tag = static_cast<const Byte *>(tag_dense_q8_panel(down_weights.data()));
        const auto *up_tag = static_cast<const Byte *>(tag_dense_q8_panel(up_weights.data()));
        const Tensor down_w(nullptr, Type::bf16, {down_cols, count}, {count, 1}, down_tag);
        const Tensor up_w(nullptr, Type::bf16, {count, crop}, {crop, 1}, up_tag);
        std::array<float, width> mixed;
        std::array<float, down_cols> projected;
        std::array<float, crop> slice;
        slice.fill(0.5f);
        const auto slice_scale = super_f32(slice.data(), {crop}, {1});
        const auto out = super_f32(mixed.data(), {1, width}, {width, 1});
        const auto down = super_f32(projected.data(), {1, down_cols}, {down_cols, 1});
        mlp_hc_pre_block({down_w, up_w, slice_scale, x, b, logits, s1, s2, mul, s, shift},
                         {out, down, post}, epsilon, false);
        write(mixed);
        write(projected);
        write(injected);
#endif
    }
    assert(output);
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    outputs = []
    for prep8, threads in [("0", "16"), ("1", "16"), ("1", "1")]:
        monkeypatch.setenv("FLAGMEGA_K3_MLP_HC_PREP8", prep8)
        monkeypatch.setenv("FLAGMEGA_K3_THREADS", threads)
        result = tmp_path / f"prepare-{prep8}-{threads}.bin"
        subprocess.run([str(binary), str(result)], check=True, timeout=30)
        outputs.append(np.fromfile(result, dtype=np.float32))
    assert outputs[0].size > 0
    assert np.isfinite(outputs[0]).all()
    np.testing.assert_allclose(outputs[1], outputs[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(outputs[2], outputs[0])


@pytest.mark.parametrize("asan", [False, True], ids=["regular", "asan"])
def test_k3_bf16_outer_panels_decode_and_prefill(tmp_path, monkeypatch, k3_native_flags, asan):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    if asan and not flags:
        pytest.skip("requires native IME2")
    sanitizer = ["-fsanitize=address", "-fno-omit-frame-pointer"] if asan else []
    source, binary = tmp_path / "bf16_outer.cc", tmp_path / "bf16_outer"
    source.write_text(r"""
#include <cassert>
#if defined(FTT_SPACEMIT_IME2)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    for (auto [k, n, lanes] : {std::tuple{256, 8192, 32}, std::tuple{8192, 260, 32},
                               std::tuple{2048, 128, 16}, std::tuple{2048, 512, 32}}) {
        const int full = n / lanes * lanes;
        const std::size_t size = std::size_t(k) * n;
        std::vector<std::uint16_t> raw(size);
        std::vector<_Float16> packed(dense::bf16_ime2_panel_bytes(k, n) / sizeof(_Float16));
        for (int col = 0; col < n; ++col) {
            for (int j = 0; j < k; ++j) {
                const float weight = float((col * 11 + j * 7 + col / 17) % 53 - 26) / 128;
                raw[col * k + j] = std::bit_cast<std::uint32_t>(weight) >> 16;
            }
        }
        assert(packed.size() == size);
        assert(dense::bf16_ime2_tile_width(k, n) == lanes);
        const float scale = dense::bf16_ime2_weight_scale(raw.data(), k, n);
        const float inverse = 1 / scale;
        for (int col = 0; col < n; col += lanes) {
            const int count = std::min(lanes, n - col);
            dense::pack_bf16_ime2_tile(packed.data() + col * k, raw.data() + col * k, k, lanes, count, scale);
            for (int j = 0; j < k; ++j) {
                for (int lane = 0; lane < count; ++lane) {
                    const auto offset = col < full ? (j / 8 * lanes + lane) * 8 + j % 8 : lane * k + j;
                    const auto value = float(packed[col * k + offset]) * (col < full ? inverse : 1.f);
                    assert(value == dense::expand(raw[(col + lane) * k + j]));
                }
            }
        }
        const dense::BF16Ime2Panel descriptor{packed.data(), raw.data(), inverse};
        const auto *tagged = dense::tag_bf16_ime2(&descriptor);
        const dense::BF16PanelV2 panel{tagged, k, n};
        const auto ime2 = dense::ime2_weights(panel);
        assert(panel.ime2 == &descriptor && ime2.data == packed.data() && ime2.output_scale == inverse);
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
        assert(ftt::arch::a100_stream());
        // Inline RVV asm is invisible to ASan. Put a guard page directly
        // after the padded activation buffer to check the actual loads.
        constexpr int padding = 64;
        const long page = sysconf(_SC_PAGESIZE);
        assert(page > 0);
        const std::size_t input_bytes = (k + padding) * sizeof(_Float16);
        const std::size_t mapped_bytes = (input_bytes + page - 1) / page * page;
        auto *mapping = static_cast<char *>(mmap(nullptr, mapped_bytes + page, PROT_READ | PROT_WRITE,
                                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        assert(mapping != MAP_FAILED && mprotect(mapping + mapped_bytes, page, PROT_NONE) == 0);
        auto *input = reinterpret_cast<_Float16 *>(mapping + mapped_bytes - input_bytes);
        std::fill_n(input, k + padding, _Float16(1));
        std::vector<float> x(k), worker_out(n, -1.f), reference(full);
        for (int j = 0; j < k; ++j) x[j] = float(j % 31 - 15) / 32;
        dense::bf16_decode_chunk<false>(raw.data(), x.data(), reference.data(), k, n, 0, full);
        float input_inverse = 0.f;
        auto direct_dot = [&](int id, int, spert::Context *) {
            assert(id == 0);
            input_inverse = dense::bf16_ime2_pack_input(input, x.data(), k);
            assert(std::all_of(input + k, input + k + padding, [](_Float16 v) { return v == 0; }));
            std::vector<float> actual(lanes);
            const int half = k / 2;
            const auto dot = [&]<int Width> {
                dense::bf16_ime2_decode_dot<Width>(input, ime2.data, actual.data(), half, inverse * input_inverse);
                dense::bf16_ime2_decode_dot<Width>(input + half, ime2.data + half * Width, actual.data(),
                                                   half, inverse * input_inverse, true);
            };
            if (lanes == 16) dot.template operator()<16>();
            else dot.template operator()<32>();
            assert(std::equal(actual.begin(), actual.end(), reference.begin()));
        };
        auto direct = ftt::arch::launch_a100(*ftt::arch::a100_stream(), 0, 1, direct_dot, ftt::arch::resident_dispatch);
        assert(direct.sync() == spert::Status::Ok);
        dense::DenseCopyRing ring(true);
        for (bool preconverted : {true, false}) {
            std::fill(worker_out.begin(), worker_out.end(), -1.f);
            auto run_worker = [&](int id, int, spert::Context *ctx) {
                dense::bf16_outer32_worker_f16(id, ctx, ring, tagged, x.data(),
                    preconverted ? input : nullptr, input_inverse, worker_out.data(), n, k);
            };
            auto work = ftt::arch::launch_a100(*ftt::arch::a100_stream(), 0, ftt::arch::a100_workers,
                                               run_worker, ftt::arch::resident_dispatch);
            assert(work.sync() == spert::Status::Ok);
            assert(std::equal(reference.begin(), reference.end(), worker_out.begin()));
            assert(std::all_of(worker_out.begin() + full, worker_out.end(), [](float v) { return v == -1.f; }));
        }
        assert(munmap(mapping, mapped_bytes + page) == 0);
        if (TEST_ASAN) continue;
#endif
        if (full < n) {
            std::vector<float> ones(k, 1.f), actual(n - full), expected(n - full);
            dense::bf16_outer32_tail_host(ime2.data + full * k, ones.data(), actual.data(), n - full, k);
            dense::bf16_outer32_tail_host(raw.data() + full * k, Type::bf16, ones.data(), expected.data(), n - full, k);
            assert(actual == expected);
        }
        for (int rows : {1, 3, 32, 64}) {
            std::vector<float> x(rows * k), actual(rows * n), expected(rows * n);
            for (int i = 0; i < rows * k; ++i) x[i] = float((i * 3 + i / k) % 17 - 8) / 32;
            for (int r = 0; r < rows; ++r)
                for (int col = 0; col < n; ++col)
                    for (int j = 0; j < k; ++j)
                        expected[r * n + col] += x[r * k + j] * dense::expand(raw[col * k + j]);
            const auto bytes = [](auto *p) { return reinterpret_cast<Byte *>(p); };
            const Tensor a(bytes(x.data()), Type::f32, {rows, k}, {k, 1});
            const Tensor w(bytes(raw.data()), Type::bf16, {n, k}, {k, 1},
                           reinterpret_cast<const Byte *>(tagged));
            const Tensor y(bytes(actual.data()), Type::f32, {rows, n}, {n, 1});
            hc_projection({a, w}, {y});
            assert(actual == expected);
            dense::linear(panel, x.data(), actual.data(), rows, dense::Prefill::rvv);
            assert(actual == expected);
            if (rows == 1 && n == 8192) {
                constexpr int width = 2048;
                std::vector<float> streams(n), scales(width), mix(width);
                for (int i = 0; i < n; ++i) streams[i] = float(i % 37 - 18) / 16;
                for (int i = 0; i < width; ++i) scales[i] = float(i % 11 + 1) / 8;
                const auto sigmoid = [](float *gate, int count) {
                    for (int i = 0; i < count; ++i) gate[i] = 1.f / (1.f + std::exp(-gate[i]));
                };
                const auto original = streams;
                for (int mode = 0; mode < 3; ++mode) {
                    const auto *scale = mode == 1 ? scales.data() : nullptr;
                    const bool uniform = mode == 2;
                    std::copy(original.begin(), original.end(), streams.begin());
                    auto *out = uniform ? streams.data() : mix.data();
                    dense::bf16_hc_up_pre_mix_outer128(panel, x.data(), streams.data(), scale,
                                                       uniform, 0.25f, out, sigmoid);
                    for (int col = 0; col < width; ++col) {
                        float sum = 0;
                        for (int stream = 0; stream < 4; ++stream) {
                            const int i = stream * width + col;
                            sum = std::fma(original[i], 1.f / (1.f + std::exp(-expected[i])), sum);
                        }
                        const float want = sum * (uniform ? 0.25f : scale ? scale[col] : 1.f);
                        assert(std::abs(out[col] - want) < 2e-6f);
                    }
                    if (uniform) assert(std::equal(streams.begin() + width, streams.end(), original.begin() + width));
                }
            }
        }
    }

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (TEST_ASAN) return 0;
    constexpr int pair_k = 2048;
    std::vector<float> input(pair_k);
    for (int k = 0; k < pair_k; ++k) input[k] = float(k % 19 - 9) / 16;
    std::vector<std::uint16_t> raw_key(pair_k * 128), index_query(pair_k * 512);
    std::vector<_Float16> packed_key(raw_key.size()), packed_query(index_query.size());
    const auto prepare = [&](auto &raw, auto &packed, int n) {
        const int width = dense::bf16_ime2_tile_width(pair_k, n);
        for (std::size_t i = 0; i < raw.size(); ++i)
            raw[i] = std::bit_cast<std::uint32_t>(float(int(i % 31) - 15) / 64) >> 16;
        const float scale = dense::bf16_ime2_weight_scale(raw.data(), pair_k, n);
        for (int col = 0; col < n; col += width)
            dense::pack_bf16_ime2_tile(packed.data() + col * pair_k, raw.data() + col * pair_k,
                                       pair_k, width, width, scale);
        return dense::BF16Ime2Panel{packed.data(), raw.data(), 1 / scale};
    };
    const auto key = prepare(raw_key, packed_key, 128), query = prepare(index_query, packed_query, 512);
    const auto *k_tag = dense::tag_bf16_ime2(&key), *q_tag = dense::tag_bf16_ime2(&query);
    std::vector<float> key_out(128), query_out(512), key_ref(128), query_ref(512);
    assert(dense::bf16_decode_pair_rows(raw_key.data(), k_tag, Type::bf16, 128, key_out.data(),
        index_query.data(), q_tag, Type::bf16, 512, query_out.data(), input.data(), pair_k));
    dense::bf16_decode_chunk<false>(raw_key.data(), input.data(), key_ref.data(), pair_k, 128, 0, 128);
    dense::bf16_decode_chunk<false>(index_query.data(), input.data(), query_ref.data(), pair_k, 512, 0, 512);
    assert(key_out == key_ref && query_out == query_ref);
#endif

    constexpr int k = 2048, n = 256;
    std::vector<float> raw(n * k), packed(n * k), x(k), actual(n), expected(n);
    for (int i = 0; i < k; ++i) x[i] = float(i % 23 - 11) / 32;
    for (int col = 0; col < n; ++col) {
        for (int j = 0; j < k; ++j) {
            raw[col * k + j] = float((col + 13 * j) % 31 - 15) / 64;
            expected[col] += x[j] * raw[col * k + j];
        }
    }
    for (int col = 0; col < n; col += dense::F32Panel::width)
        dense::pack_dense(packed.data() + col * k, raw.data() + col * k, k, dense::F32Panel::width);
    dense::f32_decode_rows({packed.data(), k, n}, x.data(), actual.data());
    assert(actual == expected);
    std::fill(actual.begin(), actual.end(), 0.f);
    int finish_calls = 0;
    dense::f32_decode_rows_and_finish({packed.data(), k, n}, x.data(), actual.data(), [&] {
        assert(actual == expected);
        ++finish_calls;
    });
    assert(finish_calls == 1);
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *sanitizer, f"-DTEST_ASAN={int(asan)}", "-I", str(FTT_INCLUDE_DIR),
                    str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_BF16_OUTER_KCHUNK", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_BF16_IME2_FP16", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_ROUTER_CHUNK", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)
    if flags and not asan:
        monkeypatch.setenv("FLAGMEGA_K3_BF16_IME2_FP16", "0")
        monkeypatch.setenv("FLAGMEGA_K3_BF16_OUTER_KCHUNK", "1024")
        monkeypatch.setenv("FLAGMEGA_K3_ROUTER_CHUNK", "1024")
        subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_q8_quantizer_and_tail_columns(tmp_path, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "q8_tail.cc", tmp_path / "q8_tail"
    source.write_text(r"""
#include <cassert>
#include <ftt/arch/spacemit/q8_kernels.h>
using namespace ftt::k3;
int main() {
    alignas(64) float x[32];
    constexpr int blocks = q8_hc_down_blocks, cols = 260, stride = blocks * q8_block_bytes;
    std::vector<ActivationBlock> a(blocks);
    for (int k = 0; k < blocks; ++k) {
        for (int j = 0; j < 32; ++j) {
            x[j] = k == 0 ? 0.f : k == 1 ? float(j - 16) + 0.5f
                                         : float((k * 19 + j * 13) % 47 - 23) / (3 + k % 7);
        }
        if (k == 1) x[31] = 127.f; // Both signs of ties, with a scale of exactly one.
        a[k].sum = 17;
        q8_quantize_f32_block(x, a[k]);
        float peak = 0.f;
        for (float value : x) peak = std::max(peak, std::abs(value));
        const float scale = peak / 127;
        const float inverse = scale ? 1 / scale : 0;
        assert(std::bit_cast<std::uint32_t>(scale) == std::bit_cast<std::uint32_t>(a[k].scale) && a[k].sum == 0);
        for (int j = 0; j < 32; ++j) assert(a[k].qs[j] == int(std::nearbyint(x[j] * inverse)));
    }

    a[0].scale = 1.f;
    std::fill_n(a[0].qs, 32, -128);
    const auto bytes = q8_hc_down_panel_bytes + 4 * stride;
    std::vector<Q8PanelV2> packed((bytes + sizeof(Q8PanelV2) - 1) / sizeof(Q8PanelV2));
    auto *tail = reinterpret_cast<std::uint8_t *>(packed.data()) + q8_hc_down_panel_bytes;
    for (int col = 0; col < 4; ++col) {
        for (int k = 0; k < blocks; ++k) {
            auto *b = tail + col * stride + k * q8_block_bytes;
            const _Float16 scale = float(1 + (col + k) % 5) / 32;
            std::memcpy(b, &scale, sizeof(scale));
            for (int j = 0; j < 32; ++j) b[j + 2] = k ? std::uint8_t((col * 7 + k * 3 + j) % 29 - 14) : 128;
        }
    }
    auto *last = packed.data() + 8 * blocks;
    for (int k = 0; k < blocks; ++k) pack_q8(last[k], tail + k * q8_block_bytes, stride, 4);

    const auto check = [&] {
        float expected[4], got[4]{};
        q8_hc_down_tail_host(packed.data(), a.data(), cols, expected);
        for (int col = 3; col >= 0; --col) q8_hc_down_tail_col_worker(col, packed.data(), a.data(), cols, got);
        q8_hc_down_tail_col_worker(4, packed.data(), a.data(), cols, got);
        assert(std::equal(std::begin(expected), std::end(expected), got));
        for (int col = 0; col < 4; ++col) {
            float scalar = 0.f;
            for (int k = 0; k < blocks; ++k) {
                const auto *b = tail + col * stride + k * q8_block_bytes;
                _Float16 scale;
                std::memcpy(&scale, b, sizeof(scale));
                int dot = 0;
                for (int j = 0; j < 32; ++j) dot += a[k].qs[j] * std::int8_t(b[j + 2]);
                scalar = std::fma(float(dot), a[k].scale * float(scale), scalar);
            }
            assert(scalar == got[col]);
        }
    };
    check();
    Q8CompactTailRegistration registration;
    registration.attach(packed.data(), bytes, cols, blocks);
    check();
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-DFTT_SPACEMIT_SUPER_WORKERS", *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
                    *libraries], check=True)
    subprocess.run([str(binary)], check=True, timeout=20)


def test_k3_decode_prepare_parity(tmp_path, monkeypatch, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "prepare.cc", tmp_path / "prepare"
    source.write_text(r"""
#include <cassert>
#include <numeric>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

void check_q8_tail_extremes() {
    Q8PanelV2 weights{};
    ActivationBlock a{};
    std::fill_n(a.qs, 32, std::int8_t(-128));
    a.scale = 0.25f;
    float out[4]{};
    for (int lane = 0; lane < 4; ++lane) {
        weights.scale[lane] = _Float16(0.5f);
        for (int half = 0; half < 2; ++half)
            std::fill_n(weights.qs[0][half][lane], 16, std::int8_t(-128 + lane));
    }
    q8_hc_down_tail(&weights, &a, 1, 4, out);
    for (int lane = 0; lane < 4; ++lane)
        assert(out[lane] == 512.f * (128 - lane));
}

void check_q8() {
    check_q8_tail_extremes();
    constexpr int blocks = 64, tiles = 32, cols = tiles * q8_panel_n;
    std::vector<Q8PanelV2> weights(tiles * blocks);
    for (int t = 0; t < tiles; ++t)
        for (int b = 0; b < blocks; ++b)
            for (int n = 0; n < q8_panel_n; ++n) {
                auto &w = weights[t * blocks + b];
                w.scale[n] = _Float16(0.0078125f * (1 + (t + b + n) % 13));
                auto &row = w.qs[n / 8];
                for (int j = 0; j < 32; ++j)
                    row[j / 16][n % 8][j % 16] = (t + 3 * b + 7 * n + j) % 19 - 9;
            }
    std::array<ActivationBlock, blocks> a{}, reference{};
    std::array<float, blocks * 32> x;
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 29) - 14) / 32;
    const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {1, blocks * 32}, {blocks * 32, 1});
    const auto quantized = quantize(input, false, "");
    std::copy(quantized.begin(), quantized.end(), reference.begin());
    std::array<float, cols> actual{}, expected{};
    const auto unused = [](auto, auto, auto) { std::abort(); };
    q8_matmul(nullptr, weights.data(), 0, reference.data(), 1, cols, blocks, expected.data(), unused);
    const auto main_thread = std::this_thread::get_id();
    int prepared = 0;
    const auto prepare = [&] {
        assert(std::this_thread::get_id() == main_thread);
        ++prepared;
        const auto values = quantize(input, false, "");
        std::copy(values.begin(), values.end(), a.begin());
    };
    try {
        q8_matmul(nullptr, weights.data(), 0, a.data(), 1, cols, blocks, actual.data(), unused,
                  [] { throw std::runtime_error("q8 prepare"); });
        std::abort();
    } catch (const std::runtime_error &error) {
        assert(std::string_view(error.what()) == "q8 prepare");
    }
    assert(std::all_of(actual.begin(), actual.end(), [](float v) { return v == 0; }));
    q8_matmul(nullptr, weights.data(), 0, a.data(), 1, cols, blocks, actual.data(), unused, prepare);
    assert(prepared == 1 && actual == expected);

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto activate = [](const float *g, const float *u, ActivationBlock &dst) {
        float hidden[q8_panel_n];
        q4_scalar_gate_activation(g, u, hidden);
        quantize_q8_rvv(hidden, dst, q8_panel_n);
    };
    std::array<float, 2048> shared_actual{}, shared_expected{};
    assert(q8_shared_mlp_row(*stream, weights.data(), weights.data(), weights.data(),
                             reference.data(), shared_expected.data(), activate));
    a = {};
    assert(q8_shared_mlp_row(*stream, weights.data(), weights.data(), weights.data(),
                             a.data(), shared_actual.data(), activate, prepare));
    assert(prepared == 2 && shared_actual == shared_expected);

    std::array<int, 8> calls{};
    shared_actual.fill(0.f);
    assert(q8_shared_mlp_row(*stream, weights.data(), weights.data(), weights.data(),
                             a.data(), nullptr, activate, nullptr,
                             [&](int first, int count, const float *tile) {
        assert(first % 256 == 0 && count == 256);
        ++calls[first / 256];
        for (int i = 0; i < count; ++i) shared_actual[first + i] = tile[i] * 0.5f;
    }));
    for (auto count : calls) assert(count == 1);
    for (int i = 0; i < 2048; ++i) assert(shared_actual[i] == shared_expected[i] * 0.5f);

    constexpr int width = 2048, up_blocks = 8, up_cols = 4 * width;
    std::vector<float> streams(up_cols), logits(up_cols), scale(width), mix(width);
    for (int i = 0; i < up_cols; ++i) streams[i] = float(i % 41 - 20) / 32;
    for (int i = 0; i < width; ++i) scale[i] = float(i % 13 + 1) / 8;
    q8_matmul(nullptr, weights.data(), 0, reference.data(), 1, up_cols, up_blocks, logits.data(), unused);
    const auto sigmoid = [](float *gate, int count) {
        for (int i = 0; i < count; ++i) gate[i] = 1.f / (1.f + std::exp(-gate[i]));
    };
    sigmoid(logits.data(), up_cols);
    assert(!std::equal(logits.begin(), logits.begin() + width, logits.begin() + width));
    const auto original = streams;
    for (int mode = 0; mode < 3; ++mode) {
        const bool uniform = mode == 2;
        const auto *scales = mode == 1 ? scale.data() : nullptr;
        std::copy(original.begin(), original.end(), streams.begin());
        auto *out = uniform ? streams.data() : mix.data();
        a = {};
        assert(q8_hc_up_pre_mix_row(*stream, weights.data(), a.data(), streams.data(), scales,
                                    uniform, 0.5f, out, sigmoid, prepare));
        for (int col = 0; col < width; ++col) {
            float sum = 0;
            for (int s = 0; s < 4; ++s) sum = std::fma(original[s * width + col], logits[s * width + col], sum);
            const float expected = sum * (uniform ? 0.5f : scales ? scales[col] : 1.f);
            assert(std::abs(out[col] - expected) < 2e-6f);
        }
        if (uniform) assert(std::equal(streams.begin() + width, streams.end(), original.begin() + width));
    }
    assert(prepared == 5);
    shared_actual.fill(0.f);
    assert(ftt::arch::run_in_a100_team(stream, [&] {
        assert(q8_shared_mlp_row(*stream, weights.data(), weights.data(), weights.data(),
                                 reference.data(), shared_actual.data(), activate));
    }));
    assert(shared_actual == shared_expected);
#endif
}

void check_q4() {
    using namespace routed_q4;
    constexpr int gate_blocks = 1, gate_tiles = inner / q4_panel_n;
    std::vector<Q4PanelV2> gate(gate_tiles * gate_blocks), up(gate.size()), down(down_tiles * down_blocks);
    const auto fill = [](auto &bank, int seed) {
        for (std::size_t t = 0; t < bank.size(); ++t) {
            auto &w = bank[t];
            for (int n = 0; n < q4_panel_n; ++n) {
                w.d[n] = _Float16(0.0009765625f * (1 + (t + n + seed) % 3));
                w.dmin[n] = _Float16(0.0009765625f);
                for (int g = 0; g < 8; ++g) {
                    w.scale[g][n] = 1 + (n + g + t) % 3;
                    w.min[g][n] = 1 + (n + t) % 5;
                    for (int j = 0; j < 16; ++j) w.qs[g][n][j] = (t + 7 * n + 3 * j + 5 * g + seed) % 256;
                }
            }
        }
    };
    fill(gate, 1);
    fill(up, 2);
    fill(down, 3);
    const Q4Bank g{nullptr, gate.data(), 0, 0}, u{nullptr, up.data(), 0, 0}, d{nullptr, down.data(), 0, 0};
    const std::array<std::int64_t, routes> experts{};
    const std::array<float, routes> route_weights{0.125f, 0.25f, 0.375f, 0, 0.0625f, 0, 0.125f, 0.0625f};
    std::array<ActivationBlock, 8 * gate_blocks> a{}, reference{};
    std::array<float, gate_blocks * 256> x;
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 31) - 15) / 32;
    const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {1, gate_blocks * 256}, {gate_blocks * 256, 1});
    const auto quantized = quantize(input, true, "q8_1_rne_hp");
    std::copy(quantized.begin(), quantized.end(), reference.begin());
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto check_prepacked = [&](std::int64_t first, std::int64_t, spert::Context *ctx) {
        constexpr int blocks = 8;
        const auto shared = ctx->shared_buffer();
        constexpr auto packed_bytes = blocks * 8 * sizeof(PackedQ4Act);
        constexpr auto weight_bytes = blocks * sizeof(Q4PanelV2);
        static_assert(packed_bytes % alignof(Q4PanelV2) == 0);
        assert(shared.data && shared.size >= packed_bytes + weight_bytes);
        auto *prepacked = static_cast<PackedQ4Act *>(shared.data);
        auto *staged = reinterpret_cast<Q4PanelV2 *>(static_cast<std::byte *>(shared.data) + packed_bytes);
        std::array<ActivationBlock, blocks * 8> input;
        for (int i = 0; i < blocks * 8; ++i) {
            input[i] = reference[i % reference.size()];
            input[i].qs[i % 32] = (i % 2) ? -128 : 127;
            input[i].sum = std::accumulate(std::begin(input[i].qs), std::end(input[i].qs), 0);
            input[i].scale *= float(i + 1) / 53;
        }
        pack_q4_act_tcm(input.data(), prepacked, input.size());
        for (int tile = int(first); tile < int(down.size() / blocks); tile += 8) {
            float want[q4_panel_n], got[q4_panel_n];
            memcpy_tcm_u4(staged, down.data() + tile * blocks, weight_bytes);
            q4_ime2_dot_tcm(staged, input.data(), blocks, want);
            q4_ime2_dot_tcm_prepacked(staged, prepacked, blocks, got);
            assert(std::memcmp(want, got, sizeof(want)) == 0);
        }
    };
    auto work = ftt::arch::launch_a100(*stream, 0, 8, check_prepacked, ftt::arch::resident_dispatch);
    assert(work.sync() == spert::Status::Ok);
#endif
    std::array<float, columns> actual{}, expected{};
    q4_routed_moe_decode(g, u, d, reference.data(), gate_blocks, experts, route_weights, expected.data());
    const auto main_thread = std::this_thread::get_id();
    int prepared = 0;
    std::atomic<int> batches{0};
    const auto activate = [&](const float *gate, const float *up, float *hidden, int count) {
        assert(count == 128);
        ++batches;
        for (int i = 0; i < count; i += q4_panel_n) q4_scalar_gate_activation(gate + i, up + i, hidden + i);
    };
    try {
        q4_routed_moe_decode(g, u, d, a.data(), gate_blocks, experts, route_weights, actual.data(), activate,
                             [] { throw std::runtime_error("q4 prepare"); });
        std::abort();
    } catch (const std::runtime_error &error) {
        assert(std::string_view(error.what()) == "q4 prepare");
    }
    assert(batches == 0);
    q4_routed_moe_decode(g, u, d, a.data(), gate_blocks, experts, route_weights, actual.data(), activate, [&] {
        assert(std::this_thread::get_id() == main_thread);
        ++prepared;
        const auto values = quantize(input, true, "q8_1_rne_hp");
        std::copy(values.begin(), values.end(), a.begin());
    });
    assert(prepared == 1 && batches == routes * inner / 128 && actual == expected);
    assert(std::any_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v) && v != 0; }));
}

int main() {
    check_q8();
    check_q4();
}
""")
    flags, libraries = k3_native_flags
    monkeypatch.delenv("FLAGMEGA_K3_ROUTED_EXPERT_STREAM", raising=False)
    monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "1")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_Q4_PREPACK", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_SHARED_GATE_BURST", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)
    if flags:
        monkeypatch.setenv("FLAGMEGA_K3_Q4_PREPACK", "1")
        monkeypatch.setenv("FLAGMEGA_K3_SHARED_GATE_BURST", "2")
        subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_q8_f32_a100_quant_matches_prequantized_projection(tmp_path, monkeypatch, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "q8_quant.cc", tmp_path / "q8_quant"
    source.write_text(r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    for (int blocks : {64, 128}) {
        const int k = blocks * 32, cols = 32 * 25 - 7;
        std::vector<Q8PanelV2> weights(25 * blocks);
        std::vector<float> x(k), expected(cols), actual(cols + 2, -1);
        for (int j = 32; j < k; ++j)
            x[j] = (j / 32 % 2 ? 1.f : 0.013f) * ((j - 16) % 32 - 16);
        x[32] = 127.f;
        x[33] = 2.5f;
        x[34] = -1.5f;
        for (int b = 0; b < int(weights.size()); ++b)
            for (int n = 0; n < q8_panel_n; ++n) {
                weights[b].scale[n] = _Float16((1 + (b + n) % 13) * 0.00097f);
                for (int j = 0; j < 32; ++j)
                    weights[b].qs[n / 8][j / 16][n % 8][j % 16] = (b + n * 3 + j * 5) % 21 - 10;
            }
        const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {1, k}, {k, 1});
        const auto activation = quantize(input, false, "q8_0_rne_f32");
        const auto unused = [](auto, auto, auto) { std::abort(); };
        q8_matmul(nullptr, weights.data(), 0, activation.data(), 1, cols, blocks, expected.data(), unused);
        const auto check = [&] {
            q8_matmul_f32_a100_quant(weights.data(), x.data(), cols, blocks, actual.data() + 1);
        };
        check();
        assert(actual.front() == -1 && actual.back() == -1);
        assert(std::equal(expected.begin(), expected.end(), actual.begin() + 1));
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
        std::fill(actual.begin() + 1, actual.end() - 1, 0.f);
        assert(ftt::arch::run_in_a100_team(ftt::arch::a100_stream(), check));
        assert(std::equal(expected.begin(), expected.end(), actual.begin() + 1));
#endif
    }
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "1")
    monkeypatch.delenv("FLAGMEGA_K3_Q8_SHARE", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_super_worker_projection_interfaces(tmp_path, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "super_worker_projections.cc", tmp_path / "super_worker_projections"
    source.write_text(r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    static_assert(dense_f32_type == Type::f32 && dense_bf16_type == Type::bf16);
    constexpr int k = 2048, n0 = 128, n1 = 512;
    std::vector<float> x(k), f32(4 * k);
    std::vector<std::uint16_t> w0(n0 * k), w1(n1 * k), packed1(n1 * k);
    for (int i = 0; i < k; ++i) x[i] = float(i % 9 - 4) / 32;
    for (int i = 0; i < n0 * k; ++i)
        w0[i] = std::bit_cast<std::uint32_t>(float(i % 13 - 6) / 32) >> 16;
    for (int i = 0; i < n1 * k; ++i)
        w1[i] = std::bit_cast<std::uint32_t>(float(i % 19 - 9) / 64) >> 16;
    for (int i = 0; i < 4 * k; ++i) f32[i] = dense::expand(w0[i]);
    float tail[4], reference[4];
    dense::bf16_decode_chunk<false>(w0.data(), x.data(), reference, k, 4, 0, 4);
    dense::bf16_outer32_tail_host(w0.data(), Type::bf16, x.data(), tail, 4, k);
    assert(std::equal(tail, tail + 4, reference));
    dense::bf16_outer32_tail_host(f32.data(), Type::f32, x.data(), tail, 4, k);
    assert(std::equal(tail, tail + 4, reference));

    constexpr auto blocks = q8_hc_down_blocks;
    std::vector<ActivationBlock> a(blocks);
    std::vector<Q8PanelV2> packed((q8_hc_down_cols / q8_panel_n + 1) * blocks);
    std::vector<std::uint8_t> compact(4 * blocks * q8_block_bytes);
    for (int i = 0; i < int(compact.size()); ++i) compact[i] = std::uint8_t(i * 13);
    for (int n = 0; n < 4; ++n) {
        for (int b = 0; b < blocks; ++b) {
            const _Float16 scale = _Float16((n + b % 7 + 1) / 128.f);
            std::memcpy(compact.data() + (n * blocks + b) * q8_block_bytes, &scale, sizeof(scale));
        }
    }
    for (int b = 0; b < blocks; ++b) {
        a[b].scale = float(b % 5 + 1) / 64;
        for (int j = 0; j < 32; ++j) a[b].qs[j] = std::int8_t(b * 3 + j * 11);
        pack_q8(packed[q8_hc_down_cols / q8_panel_n * blocks + b],
                compact.data() + b * q8_block_bytes, blocks * q8_block_bytes, 4);
    }
    q8_hc_down_tail(packed.data() + q8_hc_down_cols / q8_panel_n * blocks, a.data(), blocks, 4, reference);
    q8_hc_down_compact_tail(compact.data(), a.data(), blocks, 4, tail);
    assert(std::equal(tail, tail + 4, reference));
    q8_hc_down_tail_host(packed.data(), a.data(), q8_hc_down_cols + 4, tail);
    assert(std::equal(tail, tail + 4, reference));

    std::vector<Q8PanelV2> registered((q8_hc_down_panel_bytes + compact.size() + sizeof(Q8PanelV2) - 1)
                                      / sizeof(Q8PanelV2));
    std::memcpy(reinterpret_cast<Byte *>(registered.data()) + q8_hc_down_panel_bytes,
                compact.data(), compact.size());
    Q8CompactTailRegistration registration;
    registration.attach(registered.data(), q8_hc_down_panel_bytes + compact.size(), q8_hc_down_cols + 4, blocks);
    assert(q8_hc_down_compact_tail_ptr(registered.data(), q8_hc_down_cols + 4, blocks));
    q8_hc_down_tail_host(registered.data(), a.data(), q8_hc_down_cols + 4, tail);
    assert(std::equal(tail, tail + 4, reference));

    for (int n = 0; n < n1; n += dense::panel_n)
        dense::pack_dense(packed1.data() + n * k, w1.data() + n * k, k, dense::panel_n);
    std::vector<float> y0(n0, -1), y1(n1, -1), r0(n0), r1(n1);
    const bool ran = dense::bf16_decode_pair_rows(w0.data(), nullptr, Type::bf16, n0, y0.data(),
                                                  nullptr, packed1.data(), Type::bf16, n1, y1.data(), x.data(), k);
#if defined(FTT_SPACEMIT_SUPER_WORKERS)
    assert(ran);
#else
    assert(!ran);
#endif
    if (!ran) {
        assert(std::all_of(y0.begin(), y0.end(), [](float v) { return v == -1.f; }));
        assert(std::all_of(y1.begin(), y1.end(), [](float v) { return v == -1.f; }));
        dense::bf16_decode_rows(w0.data(), x.data(), y0.data(), k, n0);
        dense::bf16_decode_rows(w1.data(), x.data(), y1.data(), k, n1);
    }
    dense::bf16_decode_rows(w0.data(), x.data(), r0.data(), k, n0);
    dense::bf16_decode_rows(w1.data(), x.data(), r1.data(), k, n1);
    assert(y0 == r0 && y1 == r1);
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_gdn_decode_convolution_and_fp16_step(tmp_path, monkeypatch, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "gdn_decode.cc", tmp_path / "gdn_decode"
    source.write_text(r"""
#include <cassert>
#include <ftt/arch/spacemit/recurrent.h>
using namespace ftt::k3;

int main() {
    constexpr Index width = 8192;
    std::vector<float> x(width), history(3 * width), weights(4 * width), packed(4 * width);
    std::vector<float> next(history.size()), expected_next(history.size()), out(width), expected(width), sums(width);
    for (Index c = 0; c < width; ++c) {
        x[c] = float((c * 17 + c / 8) % 199 - 99) / 103;
        const Index h = c / 8 * 24 + c % 8, w = c / 8 * 32 + c % 8;
        for (Index j = 0; j < 4; ++j) {
            weights[4 * c + j] = packed[w + j * 8] = float((c * 3 + j * 31) % 89 - 44) / 43;
            if (j < 3) history[h + j * 8] = float((c * 19 + j * 23) % 131 - 65) / 47;
        }
        expected_next[h] = history[h + 8];
        expected_next[h + 8] = history[h + 16];
        expected_next[h + 16] = x[c];
    }
    const auto data = [](auto &v) { return reinterpret_cast<Byte *>(v.data()); };
    const Tensor input(data(x), Type::f32, {1, width}, {width, 1});
    const Tensor output(data(out), Type::f32, {1, width}, {width, 1});
    const Tensor past(data(history), Type::f32, {1, width / 8, 3, 8}, {3 * width, 24, 8, 1});
    Tensor updated = past;
    updated.data = data(next);
    const Tensor weight(data(weights), Type::f32, {width, 1, 4}, {4, 4, 1}, data(packed));
    const auto nil = Tensor::scalar(0);
    for (const std::string_view order : {"chronological", "current_first"}) {
        for (Index c = 0; c < width; ++c) {
            const Index h = c / 8 * 24 + c % 8;
            float sum = 0.f;
            for (Index j = 0; j < 4; ++j) {
                const Index tap = order == "current_first" ? (j + 3) % 4 : j;
                sum = std::fma(tap == 3 ? x[c] : history[h + tap * 8], weights[4 * c + tap], sum);
            }
            sums[c] = sum;
        }
        const auto reference = [&](Index item) {
            constexpr Index tile = 1024;
            sigmoid_range<true>(sums.data() + item * tile, expected.data() + item * tile, tile);
        };
        if (!ftt::arch::parallel_for_a100(0, width / 1024, reference))
            for (Index i = 0; i < width / 1024; ++i) reference(i);
        gdn_convolution({input, past, nil, weight}, {output, updated}, 4, order);
        assert(std::memcmp(out.data(), expected.data(), width * sizeof(float)) == 0);
        assert(std::memcmp(next.data(), expected_next.data(), next.size() * sizeof(float)) == 0);
    }

    const auto check_step = [](int, int, auto *) {
        constexpr Index dim = 128;
        constexpr float beta = 0.84f, decay = 0.93f;
        std::vector<_Float16> state(dim * dim);
        float q[dim], k[dim], v[dim], out[dim];
        for (int seed : {1, 11, 53}) {
            float square = 0.f;
            for (Index i = 0; i < dim; ++i) {
                k[i] = float((i * 17 + seed) % 89 - 44);
                square = std::fma(k[i], k[i], square);
                q[i] = float((i * 7 + seed) % 67 - 33) / 221;
                v[i] = float((i * 13 + seed) % 79 - 39) / 55;
            }
            for (auto &value : k) value /= std::sqrt(square);
            for (Index i = 0; i < dim * dim; ++i)
                state[i] = _Float16(float((i * 31 + i / dim * seed) % 251 - 125) / 149);
            const auto original = state;
            gdn_step_fp16(state.data(), q, k, v, beta, decay, out);
            for (Index j = 0; j < dim; ++j) {
                float projection = 0.f, expected = 0.f;
                for (Index i = 0; i < dim; ++i)
                    projection = std::fma(k[i], float(original[i * dim + j]), projection);
                const float delta = beta * (v[j] - decay * projection);
                for (Index i = 0; i < dim; ++i) {
                    const float next = std::fma(k[i], delta, decay * float(original[i * dim + j]));
                    assert(std::abs(float(state[i * dim + j]) - next) < 1e-3f);
                    expected = std::fma(q[i], next, expected);
                }
                assert(std::abs(out[j] - expected) < 1e-3f);
            }
        }
    };
#if defined(FTT_SPACEMIT_SPERT)
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    auto work = ftt::arch::launch_a100(*stream, 0, 1, check_step, ftt::arch::resident_dispatch);
    assert(work.sync() == spert::Status::Ok);
#else
    check_step(0, 0, static_cast<void *>(nullptr));
#endif
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.setenv("FLAGMEGA_K3_GDN_CONV_A100", "1")
    subprocess.run([str(binary)], check=True, timeout=30)


@pytest.mark.parametrize(("rows", "wide"), [(1, False), (3, False), (1, True)])
def test_k3_gdn_conv_recurrent_out_matches_separate_ops(tmp_path, monkeypatch, k3_native_flags, rows, wide):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    source, binary = tmp_path / "gdn_super_worker.cc", tmp_path / "gdn_super_worker"
    source.write_text(r"""
#include <cassert>
#include <ftt/arch/spacemit/recurrent.h>
using namespace ftt::k3;
using Data = std::vector<float>;

int main() {
    constexpr bool wide = TEST_WIDE;
    constexpr Index rows = TEST_ROWS, kh = wide ? 16 : 2, vh = wide ? 32 : 4;
    constexpr Index kd = wide ? 128 : 8, vd = kd, cols = wide ? 2048 : 9;
    constexpr Index width = 2 * kh * kd + vh * vd, v_width = vh * vd;
    constexpr Index blocks = v_width / 32, w_stride = blocks * q8_block_bytes;
    const auto values = [](Index size, int salt) {
        Data v(size);
        for (Index i = 0; i < size; ++i) v[i] = float((i * salt + 11) % 31 - 15) / 32;
        return v;
    };
    const auto tensor = [](Data &v, std::initializer_list<Index> shape, std::initializer_list<Index> stride) {
        return Tensor(reinterpret_cast<Byte *>(v.data()), Type::f32, shape, stride);
    };
    auto x = values(rows * width, 7), history = values(3 * width, 13), cw = values(4 * width, 3);
    auto state = values(vh * kd * vd, 5), z = values(rows * v_width, 19);
    auto b = values(rows * vh, 11), a = values(rows * vh, 17);
    auto log = values(vh, 23), bias = values(vh, 29), rw = values(vd, 9);
    Data conv(rows * width), rec(rows * v_width), output(rows * cols), ref(output.size());
    Data conv_next(history.size()), conv_ref(history.size()), rec_next(state.size()), rec_ref(state.size());
    std::vector<Byte> qw(cols * w_stride);
    for (Index n = 0; n < cols; ++n) {
        for (Index b = 0; b < blocks; ++b) {
            auto *block = qw.data() + n * w_stride + b * q8_block_bytes;
            const _Float16 scale = _Float16((n % 17 + b % 5 + 1) / 128.f);
            std::memcpy(block, &scale, sizeof(scale));
            for (int k = 0; k < 32; ++k) block[2 + k] = Byte(n * 9 + k * 17 + b * 21);
        }
    }
    std::vector<Q8PanelV2> packed;
    Data packed_conv;
    if constexpr (wide) {
        packed.resize(cols / q8_panel_n * blocks);
        for (Index n = 0; n < cols; n += q8_panel_n)
            for (Index b = 0; b < blocks; ++b)
                pack_q8(packed[n / q8_panel_n * blocks + b],
                        qw.data() + n * w_stride + b * q8_block_bytes, w_stride, q8_panel_n);
        packed_conv.resize(cw.size());
        for (Index n = 0; n < width; n += 8)
            for (Index tap = 0; tap < 4; ++tap)
                for (Index lane = 0; lane < 8; ++lane)
                    packed_conv[n * 4 + tap * 8 + lane] = cw[(n + lane) * 4 + tap];
    }
    const auto matrix = [&](Data &v, Index cols) { return tensor(v, {rows, cols}, {cols, 1}); };
    const auto history_tensor = [&](Data &v) { return tensor(v, {1, width / 8, 3, 8}, {3 * width, 24, 8, 1}); };
    const auto state_tensor = [&](Data &v) { return tensor(v, {vh, kd, vd}, {kd * vd, vd, 1}); };
    const Tensor nil = Tensor::scalar(0), weights(qw.data(), Type::u8, {cols, w_stride}, {w_stride, 1},
                                                  wide ? reinterpret_cast<const Byte *>(packed.data()) : nullptr);
    const auto conv_x = matrix(x, width), h = history_tensor(history);
    auto w = tensor(cw, {width, 1, 4}, {4, 4, 1});
    if constexpr (wide) w.panel = reinterpret_cast<const Byte *>(packed_conv.data());
    const auto rec_state = state_tensor(rec_next), ref_state = state_tensor(rec_ref);
    const bool half_state = gdn_use_half_state(rec_state, rec_state, wide);
    if (half_state) {
        for (Index head = 0; head < vh; ++head) {
            auto *half = reinterpret_cast<_Float16 *>(gdn_half_head(ref_state, head * kd * vd));
            for (Index i = 0; i < kd * vd; ++i) half[i] = _Float16(state[head * kd * vd + i]);
        }
        std::memcpy(rec_next.data(), rec_ref.data(), state.size() * sizeof(float));
    }
    const auto st = state_tensor(state), gate = matrix(z, v_width), at = matrix(a, vh), bt = matrix(b, vh);
    const auto al = tensor(log, {vh}, {1}), dt = tensor(bias, {vh}, {1}), norm = tensor(rw, {vd}, {1});
    for (auto order : {"chronological", "current_first"}) {
        gdn_convolution({conv_x, h, nil, w}, {matrix(conv, width), history_tensor(conv_ref)}, 4, order);
        gdn_recurrent({nil, half_state ? ref_state : st, matrix(conv, width), gate, nil, bt, at, al, dt, norm},
                      {matrix(rec, v_width), nil, ref_state}, kh, vh, kd, vd,
                      1e-6f, 1e-6f, "grouped", "silu", "add", true);
        quantized_matmul({matrix(rec, v_width), weights}, {matrix(ref, cols)}, "Q8_0", "q8_0_rne_f32");
        const auto fused = [&] {
            gdn_conv_recurrent_out({conv_x, h, nil, w, nil, half_state ? rec_state : st,
                                    gate, nil, bt, at, al, dt, norm, weights},
                                   {history_tensor(conv_next), rec_state, matrix(output, cols)},
                                   4, order, kh, vh, kd, vd, 1e-6f, 1e-6f, "grouped", "silu", "add", true);
        };
#if defined(FTT_SPACEMIT_SPERT)
        if (ftt::arch::a100_team_enabled()) {
            assert(ftt::arch::run_in_a100_team(ftt::arch::a100_stream(), fused));
        } else
#endif
        fused();
        assert(conv_next == conv_ref && output == ref);
        assert(std::memcmp(rec_next.data(), rec_ref.data(), state.size() * sizeof(float)) == 0);
    }
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    f"-DTEST_ROWS={rows}", f"-DTEST_WIDE={int(wide)}", *flags, "-I", str(FTT_INCLUDE_DIR),
                    str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.setenv("FLAGMEGA_K3_GDN_FP16_STATE", "1")
    monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "0")
    monkeypatch.setenv("FLAGMEGA_K3_GDN_CONV_A100", "1")
    monkeypatch.setenv("FLAGMEGA_K3_Q8_TCM_TILES", "4")
    subprocess.run([str(binary)], check=True, timeout=30)
    if flags and wide:
        monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "1")
        subprocess.run([str(binary)], check=True, timeout=30)
        monkeypatch.setenv("FLAGMEGA_K3_GDN_CONV_A100", "0")
        subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_fp16_attention_weights_and_key_packing(tmp_path, monkeypatch, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    flags, libraries = k3_native_flags
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "fp16_attention.cc", tmp_path / "fp16_attention"
    source.write_text(r"""
#include <cassert>
#include <ftt/arch/spacemit/attention.h>
using namespace ftt::k3;
using namespace group8_attention;

int main(int argc, char **argv) {
    assert(argc == 2);
    constexpr Index tokens = score_tile + 5;
    alignas(64) _Float16 cache[tokens][2 * width];
    Index positions[tokens];
    Workspace work;
    for (Index i = 0; i < tokens; ++i) {
        positions[i] = (tokens - 1 - i) * 2 * width;
        for (Index j = 0; j < width; ++j) {
            cache[i][j] = _Float16(float((i * 31 + j * 13) % 47 - 23) / 32);
            cache[i][width + j] = _Float16(float((i * 19 + j * 23) % 53 - 26) / 64);
        }
    }
    for (Index h = 0; h < group; ++h)
        for (Index j = 0; j < width; ++j)
            work.query[h * width + j] = float((h * 17 + j * 7) % 19 - 9) / 16;
    constexpr float scale = 0.0625f;
    float result[group * width];
#if defined(FTT_SPACEMIT_SPERT)
    assert(attention_pv_f16_enabled() == (argv[1][0] == '1'));
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto compute = [&](Index, Index, spert::Context *) {
        pack_ime2_keys(work, &cache[0][0], positions);
        for (Index t = 0; t < score_tile; ++t)
            for (Index j = 0; j < width; ++j)
                assert(work.ime_key[j / ime_depth * score_tile * ime_depth + t * ime_depth + j % ime_depth]
                       == cache[tokens - 1 - t][j]);
        std::fill_n(work.partial.maximum, group, -std::numeric_limits<float>::infinity());
        std::fill_n(work.partial.sum, group, 0.f);
        for (auto &row : work.partial.value)
            std::fill_n(row, width, std::numeric_limits<float>::quiet_NaN());
        accumulate_tile_f16(work, &cache[0][0], width, positions, tokens, scale, true);
    };
    auto job = ftt::arch::launch_a100(*stream, 0, 1, compute, ftt::arch::resident_dispatch);
    assert(job.sync() == spert::Status::Ok);
    for (Index h = 0; h < group; ++h)
        for (Index j = 0; j < width; ++j)
            result[h * width + j] = work.partial.value[h][j] / work.partial.sum[h];
#else
    const auto tensor = [](float *data) {
        return Tensor(reinterpret_cast<Byte *>(data), Type::f32, {1, group, width}, {group * width, width, 1});
    };
    float gate[group * width]{};
    const Tensor kv(reinterpret_cast<Byte *>(cache), Type::f16, {tokens, 1, 2, 1, 1, width},
                    {2 * width, 2 * width, width, width, width, 1});
    attention_group8_decode(tensor(work.query), kv, tensor(gate), tensor(result), positions, &tokens,
                            tokens, 1, group, scale);
    for (auto &v : result) v *= 2.f; // Undo the sigmoid gate at zero.
#endif
    for (Index h = 0; h < group; ++h) {
        float weights[tokens], total = 0.f;
        for (Index t = 0; t < tokens; ++t) {
            float dot = 0.f;
            for (Index j = 0; j < width; ++j)
                dot = std::fma(work.query[h * width + j], float(cache[tokens - 1 - t][j]), dot);
            weights[t] = std::exp(dot * scale);
            total += weights[t];
        }
        for (Index j = 0; j < width; ++j) {
            float expected = 0.f;
            for (Index t = 0; t < tokens; ++t)
                expected = std::fma(weights[t], float(cache[tokens - 1 - t][width + j]), expected);
            assert(std::abs(result[h * width + j] - expected / total) < 2e-4f);
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_ATTN_REDUCE", raising=False)
    monkeypatch.setenv("FLAGMEGA_K3_ATTN_IME2", "1")
    monkeypatch.delenv("FLAGMEGA_K3_ATTN_PV_F16", raising=False)
    subprocess.run([str(binary), "0"], check=True, timeout=30)
    for mode in ("0", "1"):
        monkeypatch.setenv("FLAGMEGA_K3_ATTN_PV_F16", mode)
        subprocess.run([str(binary), mode], check=True, timeout=30)


def test_k3_dense_matmul_transposed_f32_decode_matches_reference(tmp_path):
    """Unpacked transposed FP32 GEMV/small-batch path matches scalar reference."""
    import shutil
    import subprocess

    from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source = tmp_path / "f32_gemv.cc"
    binary = tmp_path / "f32_gemv"
    source.write_text("""
#include <cassert>
#include <cmath>
#include <vector>
#include <ftt/arch/spacemit/kernels.h>

using namespace ftt::k3;

int main() {
    for (Index rows : {Index(1), Index(2), Index(4)}) {
        constexpr Index cols = 67, width = 256;
        std::vector<float> a(rows * width), b(cols * width), out(rows * cols, 0.f);
        for (Index i = 0; i < rows * width; ++i) a[i] = ((i * 17 % 97) - 48) * 0.031f;
        for (Index i = 0; i < cols * width; ++i) b[i] = ((i * 13 % 89) - 44) * 0.029f;
        const Tensor ta(reinterpret_cast<Byte *>(a.data()), Type::f32, {rows, width}, {width, 1});
        const Tensor tb(reinterpret_cast<Byte *>(b.data()), Type::f32, {cols, width}, {width, 1});
        const Tensor to(reinterpret_cast<Byte *>(out.data()), Type::f32, {rows, cols}, {cols, 1});
        hc_projection({ta, tb}, {to});
        for (Index r = 0; r < rows; ++r) {
            for (Index c = 0; c < cols; ++c) {
                float expected = 0.f;
                for (Index k = 0; k < width; ++k) expected += a[r * width + k] * b[c * width + k];
                assert(std::abs(out[r * cols + c] - expected) < 1e-3f);
            }
        }
    }
    return 0;
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-O2", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)

