# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR


def _compile(tmp_path, source, *, run=True, native_k3=False):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    path = tmp_path / "kernel.cc"
    path.write_text(source)
    command = [compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-O2",
               "-ffp-contract=off", "-pthread", "-I", str(FTT_INCLUDE_DIR), str(path)]
    if native_k3:
        from flagmega.codegen.cpp.platforms.spacemit.k3.build import ISA

        command += [f"-march={ISA}", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT", "-lspert", "-ldl"]
    if run:
        binary = tmp_path / "kernel"
        subprocess.run([*command, "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True, timeout=120)
    else:
        subprocess.run([*command, "-fsyntax-only"], check=True)


def test_ime2_tiny_weights_remain_eligible(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <limits>
#include <ftt/arch/spacemit/bf16_kernels.h>

int main() {
    using namespace ftt::k3::dense;
    std::uint16_t bf16[] = {0x3f80, 1, 0x8001, 0};
    float f32[] = {1.f, 0x1p-100f, -0x1p-100f, 0.f};
    assert(ime2_weight_scale(bf16, 4) == 0x1p14f);
    assert(ime2_weight_scale(f32, 4) == 0x1p14f);
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float huge = std::numeric_limits<float>::max();
    assert(ime2_input_scale(tiny) == 0x1p100f);
    assert(ime2_input_scale(0.f) == 1.f);
    assert(ime2_input_scale(huge) == 0x1p-113f);
    assert(huge * ime2_input_scale(huge) <= 65504.f);
    assert(ime2_input_scale(INFINITY) == 0.f);
    assert(ime2_input_scale(NAN) == 0.f);
    float x[2 * 128]{};
    x[1] = tiny;
    x[128 + 63] = -0x1p-120f;
    x[128 + 127] = -0x1p80f;
    assert(ime2_activation_scale(x, 128, 2, 0, 64) == 0x1p100f);
    assert(ime2_activation_scale(x, 128, 2, 64, 64) == 0x1p-66f);
    assert(std::abs(x[255] * ime2_activation_scale(x, 128, 2, 64, 64)) == 0x1p14f);
    assert(ime2_activation_scale(x, 128, 1, 64, 64) == 1.f);
    x[2] = NAN;
    assert(ime2_activation_scale(x, 128, 2, 0, 64) == 0.f);
    assert(ime2_activation_scale(x, 128, 2, 64, 64) == 0x1p-66f);
    x[2] = -INFINITY;
    assert(ime2_activation_scale(x, 128, 2, 0, 64) == 0.f);
    bf16[0] = 0x7fc0;
    f32[0] = INFINITY;
    assert(ime2_weight_scale(bf16, 4) == 0.f);
    assert(ime2_weight_scale(f32, 4) == 0.f);
}
""")


def _edge(name, shape, offset, *, strides=None, physical=None):
    if strides is None:
        stride = 1
        strides = []
        for extent in reversed(shape):
            strides.insert(0, stride)
            stride *= extent if isinstance(extent, int) else 512
    return {
        "actual": name, "runtime_argument": "workspace", "runtime_value_kind": "pointer",
        "abi": {
            "active_shape_expressions": tuple(map(str, shape)),
            "scalar_storage_strides": strides, "scalar_lane_shape": (),
            "physical_buffer": physical or name, "pool_byte_offset": offset,
            "scalar_dtype": "float32", "scalar_itemsize": 4, "owner_count": 1, "storage": "workspace",
        },
    }


class _Graph:
    def __init__(self):
        self.count = 0
        self.calls = []
        self.absorbed = []
        self.tokens = "tokens"

    def tensor(self, *shape):
        self.count += 1
        return _edge(f"v{self.count}", shape, self.count * (1 << 26))

    def call(self, op, inputs, out, *, absorbed=True, **attrs):
        name = f"call_{len(self.calls)}"
        def params(edges):
            return [{"buffers": [edge]} for edge in edges]

        self.calls.append({"call": name, "semantic_op": op, "semantic_attrs": attrs,
                           "inputs": params(inputs), "outputs": params((out,))})
        if absorbed:
            self.absorbed.append(name)
        return out

    def slice(self, source, out, axis, start):
        return self.call("tensors.slice", (source,), out, axes=(axis,), starts=(start,), steps=(1,))

    def binding(self):
        return {
            "pools": [], "arguments": [], "signature": ["workspace"], "dim_bounds": {"tokens": (2, 512)},
            "call_abi": {"kernel_calls": self.calls,
                         "events": [{"kind": "kernel_call", "call": c["call"]} for c in self.calls]},
        }


def _post(g, branch=None):
    t = g.tokens
    down, streams = g.tensor(t, 260), g.tensor(t, 8192)
    if branch is None:
        branch = g.tensor(t, 2048)
    x = g.slice(down, g.tensor(t, 4), -1, 256)
    s1 = g.call("tensors.broadcast_to", (g.tensor(1, 1),), g.tensor(t, 4))
    alpha = g.call("math.mul", (x, s1), g.tensor(t, 4))
    sigmoid = g.call("math.sigmoid", (alpha,), g.tensor(t, 4))
    beta = g.call("math.mul", (sigmoid, g.tensor(1, 4)), g.tensor(t, 4))
    products = []
    for i in range(4):
        lane = g.slice(beta, g.tensor(t, 1), 1, i)
        expanded = g.call("tensors.broadcast_to", (lane,), g.tensor(t, 2048))
        products.append(g.call("math.mul", (branch, expanded), g.tensor(t, 2048)))
    assembled = g.call("tensors.concat", products, g.tensor(t, 8192), axis=-1)
    out = g.tensor(t, 8192)
    out["abi"].update(physical_buffer=streams["abi"]["physical_buffer"],
                      pool_byte_offset=streams["abi"]["pool_byte_offset"])
    g.call("math.add", (streams, assembled), out, absorbed=False)
    return x, down


def _rms(g):
    t = g.tokens
    x = g.tensor(t, 4, 2048)
    stats = g.call("nn.norm_stats", (x,), g.tensor(1, t, 4, 1), axis=-1, use_mean=False)
    scale, bias = g.tensor(2048), g.tensor(2048)
    norm = g.call("nn.norm_apply", (x, stats, scale, bias), g.tensor(t, 4, 2048),
                  axis=-1, epsilon=1.0e-6, use_mean=False)
    expanded = g.call("tensors.broadcast_to", (g.tensor(1, 4, 2048),), g.tensor(t, 4, 2048))
    g.call("math.mul", (norm, expanded), g.tensor(t, 4, 2048), absorbed=False)
    return stats, scale


def _pre(g):
    t = g.tokens
    x, raw = g.tensor(t, 4, 2048), g.tensor(t, 8192)
    sigmoid = g.call("math.sigmoid", (raw,), g.tensor(t, 8192))
    view = _edge("sigmoid_reshaped", (t, 4, 2048), sigmoid["abi"]["pool_byte_offset"],
                 physical=sigmoid["abi"]["physical_buffer"])
    product = g.call("math.mul", (x, view), g.tensor(t, 4, 2048))
    total = g.call("math.reduce_sum", (product,), g.tensor(t, 2048), axes=(1,))
    scale = g.call("tensors.broadcast_to", (g.tensor(1),), g.tensor(t, 2048))
    g.call("math.mul", (total, scale), g.tensor(t, 2048), absorbed=False)
    return sigmoid, x


def _silu(g):
    t = g.tokens
    x, weight = g.tensor(t, 512), g.tensor(t, 512)
    activated = g.call("math.silu", (x,), g.tensor(t, 512))
    g.call("math.mul", (activated, weight), g.tensor(t, 512), absorbed=False)
    return activated, weight


def _shared(g):
    t = g.tokens
    x, moe, shared = g.tensor(t, 1), g.tensor(t, 2048), g.tensor(t, 2048)
    sigmoid = g.call("math.sigmoid", (x,), g.tensor(t, 1))
    expanded = g.call("tensors.broadcast_to", (sigmoid,), g.tensor(t, 2048))
    product = g.call("math.mul", (shared, expanded), g.tensor(t, 2048))
    g.call("math.add", (moe, product), g.tensor(t, 2048), absorbed=False)
    return sigmoid, shared


def _slice_silu(g):
    t = g.tokens
    x, scale = g.tensor(t, 260), g.tensor(1)
    sliced = g.slice(x, g.tensor(t, 256), 1, 0)
    expanded = g.call("tensors.broadcast_to", (scale,), g.tensor(t, 256))
    product = g.call("math.mul", (sliced, expanded), g.tensor(t, 256))
    g.call("math.silu", (product,), g.tensor(t, 256), absorbed=False)
    return sliced, x


def _query(g):
    t = g.tokens
    qg = g.tensor(t, 16, 2, 256)
    sliced = g.slice(qg, g.tensor(t, 16, 1, 256), 2, 0)
    query = _edge("query_reshaped", (t, 16, 256), sliced["abi"]["pool_byte_offset"],
                  physical=sliced["abi"]["physical_buffer"])
    g.call("nn.rms_norm_rope", (query, g.tensor(256), g.tensor(t, 64), g.tensor(t, 64)),
           g.tensor(t, 16, 256), absorbed=False, epsilon=1.0e-6, rotary_dim=128, weight_bias=1)
    return sliced, qg


def _final_hc(g):
    x, w = g.tensor(1, 256), g.tensor(8192, 256)
    expanded = g.call("tensors.broadcast_to", (x,), g.tensor(8192, 256))
    product = g.call("math.mul", (expanded, w), g.tensor(8192, 256))
    g.call("math.reduce_sum", (product,), g.tensor(8192), absorbed=False, axes=(-1,))
    return expanded, w


_PATTERNS = {
    "hc_post_inject_add": _post, "rms_norm_mul": _rms, "hc_pre_mix_reduce": _pre,
    "silu_mul": _silu, "sigmoid_scale_add": _shared, "slice_scale_silu": _slice_silu,
    "norm_rope": _query, "hc_projection": _final_hc,
}


def _statements(graph):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function

    statements = _function("main", {"main": graph.binding()}, {"tokens": "dim_tokens"})["statements"]
    return [statement for statement in statements for _ in range(statement.get("empty_count", 1))]


@pytest.mark.parametrize("kernel", _PATTERNS)
@pytest.mark.parametrize("case", ["positive", "multi_use", "overlap", "escaping"])
def test_emitter_fusion_preserves_ordinals_and_checks_aliases(kernel, case):
    graph = _Graph()
    intermediate, forbidden = _PATTERNS[kernel](graph)
    terminal = len(graph.calls) - 1
    binding = graph.binding()
    if case == "multi_use":
        shape = intermediate["abi"]["active_shape_expressions"]
        graph.call("math.sigmoid", (intermediate,), graph.tensor(*shape), absorbed=False)
    elif case == "overlap":
        out = graph.calls[terminal]["outputs"][0]["buffers"][0]
        out["abi"]["pool_byte_offset"] = forbidden["abi"]["pool_byte_offset"] + 4
    elif case == "escaping":
        binding["values"] = [{"role": "result", "buffer": intermediate["actual"], "value": intermediate["actual"]}]
        # Reuse the same graph to expose the intermediate as a function result.
        graph.binding = lambda: binding
    statements = _statements(graph)
    assert len(statements) == len(graph.calls)
    if case == "positive":
        assert statements[terminal]["kernel"] == kernel
        assert [s["kernel"] for s in statements[:terminal]] == ["empty_operator"] * len(graph.absorbed)
        if kernel == "norm_rope":
            assert "{8192, 512, 1}" in statements[terminal]["values"][0]
    else:
        # A smaller legal fusion can still use different intermediate values.
        assert statements[0]["kernel"] != "empty_operator" or statements[terminal]["kernel"] != kernel


def test_silu_mul_rejects_clobbered_input_across_unfused_call():
    graph = _Graph()
    _silu(graph)
    x = graph.calls[0]["inputs"][0]["buffers"][0]
    unrelated = graph.tensor(graph.tokens, 512)
    unrelated["abi"]["pool_byte_offset"] = x["abi"]["pool_byte_offset"]
    graph.call("math.sigmoid", (graph.tensor(graph.tokens, 512),), unrelated, absorbed=False)
    graph.calls[1], graph.calls[2] = graph.calls[2], graph.calls[1]
    assert [s["kernel"] for s in _statements(graph)] == ["silu", "sigmoid", "mul"]


def test_rendered_fusions_compile(tmp_path):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    binding_map = {}
    for kernel, pattern in _PATTERNS.items():
        graph = _Graph()
        pattern(graph)
        binding_map[kernel] = graph.binding()
    bindings = [_function(name, binding_map, {"tokens": "dim_tokens"}) for name in binding_map]
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": bindings, "entry_function": "silu_mul", "constant_recipes": [],
        "native_runtime_dimensions": ["dim_tokens"], "native_runner": {"arguments": [{"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    assert source.count("OperatorTimer timer(context)") == 2 * len(bindings)
    assert [function["statements"][0]["empty_count"] for function in bindings] == [
        len(binding["call_abi"]["events"]) - 1 for binding in binding_map.values()
    ]
    _compile(tmp_path, source, run=False)


def test_fused_kernels_against_unfused_and_single_row(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <vector>
#include <ftt/arch/spacemit/attention.h>

using namespace ftt::k3;
using Data = std::vector<float>;

Tensor tensor(Data &data, std::initializer_list<Index> shape,
              std::initializer_list<Index> strides, Index start = 0) {
    return Tensor(reinterpret_cast<Byte *>(data.data() + start), Type::f32, shape, strides);
}

Data values(Index count, int phase) {
    Data result(count);
    for (Index i = 0; i < count; ++i) result[i] = float((i * 19 + phase) % 257 - 128) / 87.f;
    return result;
}

void check(const Data &actual, const Data &expected) {
    assert(actual.size() == expected.size());
    for (Index i = 0; i < Index(actual.size()); ++i)
        assert(std::abs(actual[i] - expected[i]) <= 4e-6f * (1 + std::abs(expected[i])));
}

void test(Index rows) {
    constexpr Index width = 2048, packed = 4 * width;
    auto x = values(rows * packed, 5), u = values(rows * packed, 13), branch = values(rows * width, 9);
    auto down = values(rows * 260, 21), scale = values(packed, 31), bias = values(width, 41);
    auto gate = values(rows, 15);
    Data s1{.25f}, s2{2.f}, norm_weights(width, 1.f), no_bias(width, 0.f);
    Data mixed(rows * width), staged(rows * width), activated(rows * 256), normalized(rows * packed);
    Data post = x, shared = branch, swiglu(rows * 512);
    Data ref_mixed(mixed.size()), ref_active(activated.size()), ref_norm(normalized.size());
    Data ref_post(post.size()), ref_shared(shared.size()), ref_swiglu(swiglu.size());
    const Tensor a = tensor(x, {rows, 4, width}, {packed, width, 1});
    const Tensor u4 = tensor(u, {rows, packed}, {packed, 1});
    const Tensor branch_t = tensor(branch, {rows, width}, {width, 1});
    const Tensor s1_t = tensor(s1, {1}, {1}), s2_t = tensor(s2, {1}, {1});
    const Tensor scale_t = tensor(scale, {1, 4, width}, {packed, width, 1});
    const Tensor identity = tensor(norm_weights, {width}, {1});
    const Tensor general = tensor(scale, {width}, {1});
    const Tensor zero = tensor(no_bias, {width}, {1}), b = tensor(bias, {width}, {1});
    const Tensor down_tail = tensor(down, {rows, 4}, {260, 1}, 256);
    const Tensor down_head = tensor(down, {rows, 256}, {260, 1});
    const Tensor a512 = tensor(x, {rows, 512}, {512, 1}), u512 = tensor(u, {rows, 512}, {512, 1});
    const Tensor post_t = tensor(post, {rows, packed}, {packed, 1});
    const Tensor shared_t = tensor(shared, {rows, width}, {width, 1});
    hc_post_inject_add({post_t, branch_t, down_tail, s1_t, s2_t}, {post_t});
    rms_norm_mul({a, scale_t, general, b}, {tensor(normalized, {rows, 4, width}, {packed, width, 1})}, 1e-6f);
    hc_pre_mix_reduce({a, u4, s1_t}, {tensor(mixed, {rows, width}, {width, 1})});
    sigmoid_scale_add({shared_t, branch_t, tensor(gate, {rows, 1}, {1, 1})}, {shared_t});
    slice_scale_silu({down_head, s1_t}, {tensor(activated, {rows, 256}, {256, 1})});
    silu_mul({a512, u512}, {tensor(swiglu, {rows, 512}, {512, 1})});
    auto recycled = u;
    hc_pre_mix_reduce_staged({a, tensor(recycled, {rows, packed}, {packed, 1}), s1_t},
                             {tensor(recycled, {rows, width}, {width, 1}, 3 * rows * width)});
    std::copy_n(recycled.end() - staged.size(), staged.size(), staged.begin());
    assert(staged == mixed);

    for (Index t = 0; t < rows; ++t) {
        for (Index s = 0; s < 4; ++s) {
            const Index at = t * packed + s * width;
            const float beta = 2.f * ftt::sigmoid(down[t * 260 + 256 + s] * .25f);
            float square = 0;
            for (Index j = 0; j < width; ++j) square += x[at + j] * x[at + j];
            const float inverse = 1.f / std::sqrt(square / width + 1e-6f);
            for (Index j = 0; j < width; ++j) {
                ref_post[at + j] = x[at + j] + beta * branch[t * width + j];
                ref_norm[at + j] = (x[at + j] * inverse * scale[j] + bias[j]) * scale[s * width + j];
                ref_mixed[t * width + j] += x[at + j] * ftt::sigmoid(u[at + j]);
            }
        }
        for (Index j = 0; j < width; ++j) {
            const Index i = t * width + j;
            ref_mixed[i] *= .25f;
            ref_shared[i] = branch[i] + branch[i] * ftt::sigmoid(gate[t]);
        }
        for (Index j = 0; j < 256; ++j) ref_active[t * 256 + j] = ftt::silu(down[t * 260 + j] * .25f);
        for (Index j = 0; j < 512; ++j) ref_swiglu[t * 512 + j] = ftt::silu(x[t * 512 + j]) * u[t * 512 + j];
    }
    check(post, ref_post);
    check(normalized, ref_norm);
    check(mixed, ref_mixed);
    check(shared, ref_shared);
    check(activated, ref_active);
    check(swiglu, ref_swiglu);

    Data stats(rows * 4), normed(rows * packed), expected(rows * packed);
    const Tensor stats_t = tensor(stats, {rows, 4}, {4, 1});
    const Tensor normed_t = tensor(normed, {rows, 4, width}, {packed, width, 1});
    norm_stats({a}, {stats_t}, -1, false);
    norm_apply({a, stats_t, identity, zero}, {normed_t}, -1, 1e-6f, false);
    mul({normed_t, scale_t}, {tensor(expected, {rows, 4, width}, {packed, width, 1})});
    rms_norm_mul({a, scale_t, identity, zero}, {tensor(normalized, {rows, 4, width}, {packed, width, 1})}, 1e-6f);
    assert(expected == normalized);

    // Compare the same token positions under the single-row dispatch.
    if (rows == 16) for (Index t = 0; t < rows; ++t) {
        Data out_packed(packed), out_width(width), out_256(256), out_512(512);
        const Tensor a_row = tensor(x, {1, 4, width}, {packed, width, 1}, t * packed);
        const Tensor stream_row = tensor(x, {1, packed}, {packed, 1}, t * packed);
        const Tensor branch_row = tensor(branch, {1, width}, {width, 1}, t * width);
        const auto eq = [t](const Data &row, const Data &batch) {
            assert(std::equal(row.begin(), row.end(), batch.begin() + t * row.size()));
        };
        hc_post_inject_add({stream_row, branch_row, tensor(down, {1, 4}, {260, 1}, t * 260 + 256), s1_t, s2_t},
                           {tensor(out_packed, {1, packed}, {packed, 1})});
        eq(out_packed, post);
        rms_norm_mul({a_row, scale_t, identity, zero}, {tensor(out_packed, {1, 4, width}, {packed, width, 1})},
                     1e-6f);
        eq(out_packed, normalized);
        hc_pre_mix_reduce({a_row, tensor(u, {1, packed}, {packed, 1}, t * packed), s1_t},
                          {tensor(out_width, {1, width}, {width, 1})});
        eq(out_width, mixed);
        sigmoid_scale_add({branch_row, branch_row, tensor(gate, {1, 1}, {1, 1}, t)},
                          {tensor(out_width, {1, width}, {width, 1})});
        eq(out_width, shared);
        slice_scale_silu({tensor(down, {1, 256}, {260, 1}, t * 260), s1_t},
                         {tensor(out_256, {1, 256}, {256, 1})});
        eq(out_256, activated);
        silu_mul({tensor(x, {1, 512}, {512, 1}, t * 512), tensor(u, {1, 512}, {512, 1}, t * 512)},
                 {tensor(out_512, {1, 512}, {512, 1})});
        eq(out_512, swiglu);
    }

    Data qg = values(rows * 8192, 56), query(rows * 4096), rope_ref(query.size()), rope(query.size());
    Data phase_cos(rows * 64, .9f), phase_sin(rows * 64, .4f), rope_weights(256, 1.f);
    for (Index head = 0; head < rows * 16; ++head)
        std::copy_n(qg.data() + head * 512, 256, query.data() + head * 256);
    const Tensor cosine = tensor(phase_cos, {rows, 64}, {64, 1});
    const Tensor sine = tensor(phase_sin, {rows, 64}, {64, 1});
    const Tensor w = tensor(rope_weights, {256}, {1});
    const Tensor view = tensor(qg, {rows, 16, 256}, {8192, 512, 1});
    norm_rope({view, w, cosine, sine}, {tensor(rope, {rows, 16, 256}, {4096, 256, 1})}, 1e-6f, 128, 0.f);
    norm_rope({tensor(query, {rows, 16, 256}, {4096, 256, 1}), w, cosine, sine},
              {tensor(rope_ref, {rows, 16, 256}, {4096, 256, 1})}, 1e-6f, 128, 0.f);
    assert(rope == rope_ref);

    if (rows == 1) {
        auto in_place = x;
        hc_pre_mix_reduce({tensor(in_place, {1, 4, width}, {packed, width, 1}), u4, s1_t},
                          {tensor(in_place, {1, width}, {width, 1})});
        assert(std::equal(mixed.begin(), mixed.end(), in_place.begin()));
        assert(std::equal(x.begin() + width, x.end(), in_place.begin() + width));

        // Reuse both addresses with changed interior values.
        norm_weights[width / 2] = .75f;
        no_bias[width / 2 + 1] = .125f;
        norm_apply({a, stats_t, identity, zero}, {normed_t}, -1, 1e-6f, false);
        mul({normed_t, scale_t}, {tensor(expected, {rows, 4, width}, {packed, width, 1})});
        rms_norm_mul({a, scale_t, identity, zero},
                     {tensor(normalized, {rows, 4, width}, {packed, width, 1})}, 1e-6f);
        assert(expected == normalized);
    }
}

int main() {
    for (Index rows : {1, 7, 8, 16, 512}) test(rows);
}
""")


def test_hc_pre_mix_decode_tile_width(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <ftt/arch/spacemit/fused_kernels.h>

int main() {
    using namespace ftt::k3;
    constexpr Index width = 2049;
    std::atomic<int> tiles{0};
    fused_hc_ranges(1, width, 4 * width, [&](Index row, Index begin, Index end) {
        assert(row == 0 && begin % 256 == 0 && end == std::min(begin + 256, width));
        ++tiles;
    });
    assert(tiles == 9);
}
""")


def test_gdn_and_rope_decode_scan_parity(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, """
#include <cassert>
#include <cstring>
#include <vector>
#include <ftt/arch/spacemit/attention.h>
#include <ftt/arch/spacemit/recurrent.h>

using namespace ftt::k3;
using Data = std::vector<float>;

Tensor tensor(Data &v, std::initializer_list<Index> shape, std::initializer_list<Index> strides, Index offset = 0) {
    return Tensor(reinterpret_cast<Byte *>(v.data() + offset), Type::f32, shape, strides);
}

Tensor matrix(Data &v, Index rows, Index width, Index row = 0) {
    return tensor(v, {rows, width}, {width, 1}, row * width);
}

Data values(Index size, unsigned seed) {
    Data v(size);
    for (auto &x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = float(int(seed >> 16) - 32768) / 65536.f;
    }
    return v;
}

void exact(const Data &a, const Data &b) {
    assert(a.size() == b.size());
    assert(std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }));
    assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

constexpr Index rows = 16;

void convolution(Index width, Index lanes) {
    const Index groups = width / lanes;
    auto x = values(rows * width, 1), weights = values(width * 4, 2), initial = values(3 * width, 3);
    const auto history = [&](Data &v) { return tensor(v, {1, groups, 3, lanes}, {3 * width, 3 * lanes, lanes, 1}); };
    const auto w = tensor(weights, {width, 1, 4}, {4, 4, 1});
    auto packed_w = w;
    Data packed(weights.size());
    if (lanes == 8) {
        for (Index channel = 0; channel < width; channel += lanes)
            for (Index tap = 0; tap < 4; ++tap)
                for (Index lane = 0; lane < lanes; ++lane)
                    packed[channel * 4 + tap * lanes + lane] = weights[(channel + lane) * 4 + tap];
        packed_w.panel = reinterpret_cast<const Byte *>(packed.data());
    }
    const auto nil = Tensor::scalar(0);
    for (auto order : {"chronological", "current_first"}) {
        Data batch(rows * width), scan(batch.size()), batch_history = initial, scan_history = initial;
        auto hb = history(batch_history), hs = history(scan_history);
        gdn_convolution({matrix(x, rows, width), hb, nil, w}, {matrix(batch, rows, width), hb}, 4, order);
        for (Index row = 0; row < rows; ++row)
            gdn_convolution({matrix(x, 1, width, row), hs, nil, packed_w}, {matrix(scan, 1, width, row), hs}, 4, order);
        exact(batch, scan);
        exact(batch_history, scan_history);
    }
}

void rope() {
    constexpr Index heads = 4, width = 256, packed = heads * width;
    auto x = values(rows * packed * 2, 4), weights = values(width, 5);
    auto cos = values(rows * 64, 6), sin = values(rows * 64, 7);
    Data batch(rows * packed), scan(batch.size());
    const auto run = [&](Index count, Index row, Data &out) {
        norm_rope({tensor(x, {count, heads, width}, {2 * packed, 2 * width, 1}, 2 * row * packed),
                   tensor(weights, {width}, {1}), matrix(cos, count, 64, row), matrix(sin, count, 64, row)},
                  {tensor(out, {count, heads, width}, {packed, width, 1}, row * packed)}, 1e-6f, 128, .25f);
    };
    run(rows, 0, batch);
    for (Index row = 0; row < rows; ++row) run(1, row, scan);
    exact(batch, scan);
}

void recurrent(bool preprojected) {
    constexpr Index kh = 16, vh = 32, kd = 33, vd = 35, width = (2 * kh * kd + vh * vd);
    constexpr Index projection = 137;
    auto qkv = values(rows * width, 8), z = values(rows * vh * vd, 9), initial = values(vh * kd * vd, 10);
    auto x = values(rows * projection, 11), b = values(vh * (preprojected ? rows : projection), 12);
    auto a = values(b.size(), 13), log = values(vh, 14), bias = values(vh, 15), weight = values(vd, 16);
    const auto nil = Tensor::scalar(0);
    const auto gates = [&](Data &v, Index count, Index row) {
        return preprojected ? matrix(v, count, vh, row) : matrix(v, vh, projection);
    };
    const auto run = [&](Index count, Index row, Data &state, Data &out) {
        const auto st = tensor(state, {vh, kd, vd}, {kd * vd, vd, 1});
        gdn_recurrent({nil, st, matrix(qkv, count, width, row), matrix(z, count, vh * vd, row),
                       matrix(x, count, projection, row), gates(b, count, row), gates(a, count, row),
                       tensor(log, {vh}, {1}), tensor(bias, {vh}, {1}), tensor(weight, {vd}, {1})},
                      {matrix(out, count, vh * vd, row), nil, st}, kh, vh, kd, vd, 1e-6f, 1e-6f,
                      "grouped", "silu", "add", preprojected);
    };
    Data x100(rows * vh * vd), batch(x100.size()), scan(x100.size());
    auto x100_state = initial, batch_state = initial, scan_state = initial;
    setenv("FLAGMEGA_K3_GDN_A100_HEADS", "0", 1);
    run(rows, 0, x100_state, x100);
    unsetenv("FLAGMEGA_K3_GDN_A100_HEADS");
    run(rows, 0, batch_state, batch);
    setenv("FLAGMEGA_K3_GDN_A100_HEADS", "8", 1);
    for (Index row = 0; row < rows; ++row) run(1, row, scan_state, scan);
    exact(x100, batch);
    exact(x100_state, batch_state);
    exact(batch, scan);
    exact(batch_state, scan_state);
}

int main() {
#if defined(FTT_SPACEMIT_SPERT)
    assert(ftt::arch::a100_stream());
    setenv("FLAGMEGA_K3_THREADS", "8", 1);
#else
    setenv("FLAGMEGA_K3_THREADS", "16", 1);
#endif
    convolution(1152, 16);
    convolution(1160, 8);
    rope();
    recurrent(true);
    recurrent(false);
}
""", native_k3=native_k3)


def test_k3_gdn_prefill_state_is_reused_by_decode(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, r"""
#include <cassert>
#include <vector>
#include <ftt/arch/spacemit/recurrent.h>
using namespace ftt::k3;

int main() {
    constexpr Index rows = 64, kh = 16, vh = 32, dim = 128, matrix = dim * dim;
    constexpr Index q_width = kh * dim, v_width = vh * dim, width = 2 * q_width + v_width;
    using Data = std::vector<float>;
    Data state(vh * matrix), qkv((rows + 1) * width), z((rows + 1) * v_width);
    Data gate((rows + 1) * vh), log(vh), bias(vh), weights(dim, 1.f), output(z.size());
    const auto tensor = [](Data &data, std::initializer_list<Index> shape, std::initializer_list<Index> strides,
                           Index offset = 0) {
        return Tensor(reinterpret_cast<Byte *>(data.data() + offset), Type::f32, shape, strides);
    };
    const auto recurrent = tensor(state, {vh, dim, dim}, {matrix, dim, 1});
    const auto nil = Tensor::scalar(0);
    for (Index token = 0; token <= rows; ++token) {
        for (Index head = 0; head < kh; ++head) {
            qkv[token * width + head * dim] = 1.f;
            qkv[token * width + q_width + head * dim] = 1.f;
        }
    }
    for (Index head = 0; head < vh; ++head)
        qkv[(rows - 1) * width + 2 * q_width + head * dim] = (head + 1) / 8.f;
    const auto run = [&](Index count, Index start) {
        const auto gates = tensor(gate, {count, vh}, {vh, 1}, start * vh);
        const auto inputs = tensor(qkv, {count, width}, {width, 1}, start * width);
        const auto logits = tensor(z, {count, v_width}, {v_width, 1}, start * v_width);
        const auto out = tensor(output, {count, v_width}, {v_width, 1}, start * v_width);
        gdn_recurrent({nil, recurrent, inputs, logits, nil, gates, gates, tensor(log, {vh}, {1}),
                       tensor(bias, {vh}, {1}), tensor(weights, {dim}, {1})},
                      {out, nil, recurrent}, kh, vh, dim, dim, 1e-6f, 1e-6f,
                      "grouped", "sigmoid", "add", true);
    };
    const auto check = [&](float scale) {
        for (Index head = 0; head < vh; ++head) {
#if defined(FTT_SPACEMIT_SPERT) && defined(FTT_SPACEMIT_IME2) && defined(FTT_RVV) && defined(__riscv_zvfh)
            _Float16 value;
            std::memcpy(&value, reinterpret_cast<const Byte *>(state.data()) + head * matrix * sizeof(value),
                        sizeof(value));
#else
            const float value = state[head * matrix];
#endif
            assert(std::abs(float(value) - (head + 1) * scale) < 1e-5f);
        }
    };
    setenv("FLAGMEGA_K3_GDN_FP16_STATE", "1", 1);
    // An uneven split exercises both odd-sized A100 slices and the X100 tail.
    setenv("FLAGMEGA_K3_GDN_A100_HEADS", "31", 1);
    run(rows, 0);
    check(1.f / 16);
    run(1, rows);
    check(1.f / 64);
    assert(std::all_of(output.begin(), output.end(), [](float value) { return std::isfinite(value); }));
}
""", native_k3=native_k3)


def test_bf16_and_f32_gate_scan_rows(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <vector>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    constexpr int rows = 16;
    for (auto [k, n] : {std::pair{8192, 260}, std::pair{256, 8192}, std::pair{2048, 128}}) {
        std::vector<std::uint16_t> weights(k * n), packed(k * n);
        std::vector<float> x(rows * k), y(rows * n), scanned(n), packed_y(rows * n);
        for (Index i = 0; i < k * n; ++i) weights[i] = 0x3c80 + i % 251;
        for (Index i = 0; i < rows * k; ++i) x[i] = float(i % 37 - 18) / 19.f;
        for (int col = 0; col < n; col += dense::panel_n)
            dense::pack_dense(packed.data() + col * k, weights.data() + col * k, k,
                              std::min(dense::panel_n, n - col));
        const dense::BF16PanelV2 panel{packed.data(), k, n};
        auto bytes = [](auto &v) { return reinterpret_cast<Byte *>(v.data()); };
        const Tensor w(bytes(weights), Type::bf16, {n, k}, {k, 1});
        matmul({Tensor(bytes(x), Type::f32, {rows, k}, {k, 1}), w},
               {Tensor(bytes(y), Type::f32, {rows, n}, {n, 1})}, false, true);
        dense::linear(panel, x.data(), packed_y.data(), rows);
        assert(packed_y == y);
        for (int r = 0; r < rows; ++r) {
            matmul({Tensor(bytes(x) + r * k * 4, Type::f32, {1, k}, {k, 1}), w},
                   {Tensor(bytes(scanned), Type::f32, {1, n}, {n, 1})}, false, true);
            assert(std::equal(scanned.begin(), scanned.end(), y.begin() + r * n));
            dense::linear(panel, x.data() + r * k, scanned.data(), 1);
            assert(std::equal(scanned.begin(), scanned.end(), packed_y.begin() + r * n));
        }
    }
    constexpr int k = 2048;
    std::vector<float> x(rows * k), w(k), y(rows);
    for (Index i = 0; i < rows * k; ++i) x[i] = float(i % 19 - 9) / 7.f;
    for (Index i = 0; i < k; ++i) w[i] = float(i % 29 - 14) / 13.f;
    dense::f32_gate(x.data(), w.data(), y.data(), rows, k);
    for (int r = 0; r < rows; ++r) {
        float expected;
        dense::f32_gate(x.data() + r * k, w.data(), &expected, 1, k);
        assert(expected == y[r]);
    }
}
""")


def test_silu_mul_redirects_single_use_up_projection_to_dead_activation_slot():
    graph = _Graph()
    activated, up = _silu(graph)
    x = graph.calls[0]["inputs"][0]["buffers"][0]
    up["abi"]["pool_byte_offset"] = x["abi"]["pool_byte_offset"]
    graph.call("math.block_scaled_matmul", (graph.tensor(graph.tokens, 2048), graph.tensor(512, 2176)), up,
               absorbed=False, weight_encoding="Q8_0", activation_quantization="")
    graph.calls[1], graph.calls[2] = graph.calls[2], graph.calls[1]
    statements = _statements(graph)
    assert [s["kernel"] for s in statements] == ["empty_operator", "quantized_matmul", "silu_mul"]
    assert str(activated["abi"]["pool_byte_offset"]) in statements[1]["values"][1]
    assert str(activated["abi"]["pool_byte_offset"]) in statements[2]["values"][0]

    graph.call("math.sigmoid", (up,), graph.tensor(graph.tokens, 512), absorbed=False)
    assert [s["kernel"] for s in _statements(graph)] == ["silu", "quantized_matmul", "mul", "sigmoid"]


def test_hc_pre_mix_stages_an_affine_output_that_recycles_gate_storage():
    graph = _Graph()
    _pre(graph)
    gate = graph.calls[0]["inputs"][0]["buffers"][0]
    out = graph.calls[-1]["outputs"][0]["buffers"][0]
    out["abi"].update(pool_byte_offset=gate["abi"]["pool_byte_offset"],
                      pool_byte_offset_linear={"symbol": "tokens", "stride_bytes": 3 * 2048 * 4})
    statements = _statements(graph)
    assert [s["kernel"] for s in statements] == ["empty_operator"] * 4 + ["hc_pre_mix_reduce_staged"]


def test_silu_mul_rejects_two_reads_of_the_activation():
    graph = _Graph()
    activated, _ = _silu(graph)
    graph.calls[1]["inputs"][1]["buffers"][0] = activated
    assert [s["kernel"] for s in _statements(graph)] == ["silu", "mul"]


def test_layer_half_ple_decode_matches_prefill(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <cstring>
#include <vector>
#include <ftt/arch/spacemit/fused_kernels.h>
#include <ftt/arch/spacemit/recurrent.h>
using namespace ftt::k3;

int main() {
    constexpr Index tokens = 16, groups = 4, width = 2048;
    constexpr float ke = 1e-6f, qe = 1e-5f, epsilon = 1e-6f, scale = 0.125f;
    using Data = std::vector<float>;
    const auto tensor = [](Data &v, auto shape, auto stride, Index offset = 0) {
        return Tensor(reinterpret_cast<Byte *>(v.data() + offset), Type::f32, shape, stride);
    };
    const auto matrix = [&](Data &v, Index rows, Index cols, Index offset = 0) {
        return tensor(v, std::initializer_list<Index>{rows, cols},
                      std::initializer_list<Index>{cols, 1}, offset);
    };
    const auto values = [](Index count, unsigned state) {
        Data data(count);
        for (auto &x : data) {
            state = 1664525u * state + 1013904223u;
            x = float(int(state >> 16) - 32768) / 32768.f;
        }
        return data;
    };
    auto k = values(tokens * groups * width, 9), q = values(k.size(), 17);
    auto kw = values(groups * width, 103), qw = values(groups * width, 211);
    auto v = values(tokens * width, 67), vw = values(groups * width, 71);
    for (Index i = 0; i < tokens; ++i) v[i * width] = -0.f;
    Data one(width, 1.f), dot_scale{scale}, a(k.size()), b(k.size()), product(k.size());
    Data dot(tokens * groups), gate(dot.size()), raw(k.size()), norm(k.size());
    const auto unit = matrix(one, 1, width);
    const auto shapes = std::initializer_list<Index>{tokens, groups, width};
    const auto strides = std::initializer_list<Index>{groups * width, width, 1};
    const auto weights = [&](Data &w) {
        return tensor(w, std::initializer_list<Index>{1, groups, width}, strides);
    };
    const auto kt = tensor(k, shapes, strides), qt = tensor(q, shapes, strides);
    const auto at = tensor(a, shapes, strides), bt = tensor(b, shapes, strides);
    const auto pt = tensor(product, shapes, strides);
    rms_norm_mul({kt, weights(kw), unit}, {at}, ke);
    rms_norm_mul({qt, weights(qw), unit}, {bt}, qe);
    mul({at, bt}, {pt});
    const auto dt = matrix(dot, tokens, groups), gt = matrix(gate, tokens, groups);
    reduce_sum({pt}, {dt}, {-1});
    mul({dt, matrix(dot_scale, 1, 1)}, {dt});
    ple_gate({dt}, {gt});
    const auto scalar_gate = tensor(gate, std::initializer_list<Index>{tokens, groups, 1},
                                    std::initializer_list<Index>{groups, 1, 1});
    const auto vt = tensor(v, std::initializer_list<Index>{tokens, 1, width},
                          std::initializer_list<Index>{width, width, 1});
    const auto rt = tensor(raw, shapes, strides), nt = tensor(norm, shapes, strides);
    mul({scalar_gate, vt}, {rt});
    rms_norm_mul({rt, weights(vw), unit}, {nt}, epsilon);

    Data decode_gate(groups), decode_raw(groups * width), decode_norm(groups * width);
    const auto dg = matrix(decode_gate, 1, groups);
    for (Index t = 0; t < tokens; ++t) {
        ple_grouped_gate({matrix(k, groups, width, t * groups * width),
                          matrix(q, groups, width, t * groups * width),
                          weights(kw), weights(qw)}, {dg}, ke, qe, scale);
        ple_gated_norm({dg, matrix(v, 1, width, t * width), weights(vw)},
                       {matrix(decode_raw, groups, width), matrix(decode_norm, groups, width)}, epsilon);
        const auto exact = [t](const Data &step, const Data &batch) {
            assert(std::memcmp(step.data(), batch.data() + t * step.size(),
                               step.size() * sizeof(float)) == 0);
        };
        exact(decode_gate, gate);
        exact(decode_raw, raw);
        exact(decode_norm, norm);
    }
}
""")


def _q8_projection(graph, x, out):
    return graph.call(
        "math.block_scaled_matmul", (x, graph.tensor(512, 2176), graph.tensor(512, 64)), out,
        weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32",
    )


@pytest.mark.parametrize("extra_use", [False, True])
def test_q8_gate_up_fusion_handles_recycled_gate_slot(extra_use):
    graph = _Graph()
    x = graph.tensor(graph.tokens, 2048)
    raw_gate = _q8_projection(graph, x, graph.tensor(graph.tokens, 512))
    gate = graph.call("math.silu", (raw_gate,), graph.tensor(graph.tokens, 512))
    up = _q8_projection(graph, x, graph.tensor(graph.tokens, 512))
    up["abi"]["pool_byte_offset"] = raw_gate["abi"]["pool_byte_offset"]
    graph.call("math.mul", (gate, up), graph.tensor(graph.tokens, 512))
    if extra_use:
        graph.call("math.sigmoid", (up,), graph.tensor(graph.tokens, 512))
    kernels = [s["kernel"] for s in _statements(graph)]
    if extra_use:
        assert "quantized_matmul_gate_up_silu" not in kernels
    else:
        assert kernels == ["empty_operator"] * 3 + ["quantized_matmul_gate_up_silu"]


@pytest.mark.parametrize("tokens,shared", [(1, True), ("tokens", False)])
@pytest.mark.parametrize("extra_use", [False, True])
def test_shared_moe_mlp_fuses_only_single_consumer_decode(tokens, shared, extra_use):
    graph = _Graph()
    x = graph.tensor(tokens, 2048)
    raw_gate = _q8_projection(graph, x, graph.tensor(tokens, 512))
    gate = graph.call("math.silu", (raw_gate,), graph.tensor(tokens, 512))
    up = _q8_projection(graph, x, graph.tensor(tokens, 512))
    hidden = graph.call("math.mul", (gate, up), graph.tensor(tokens, 512))
    graph.call("math.block_scaled_matmul", (hidden, graph.tensor(2048, 544), graph.tensor(2048, 16)),
               graph.tensor(tokens, 2048), weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    if extra_use:
        graph.call("math.sigmoid", (hidden,), graph.tensor(tokens, 512))
    kernels = [statement["kernel"] for statement in _statements(graph)]
    if shared and not extra_use:
        assert kernels == ["empty_operator"] * 4 + ["shared_moe_mlp"]
    else:
        assert "shared_moe_mlp" not in kernels


@pytest.mark.parametrize("alias", [False, True])
def test_adjacent_q8_pair_requires_disjoint_outputs(alias):
    graph = _Graph()
    x = graph.tensor(graph.tokens, 2048)
    key = _q8_projection(graph, x, graph.tensor(graph.tokens, 512))
    value = _q8_projection(graph, x, graph.tensor(graph.tokens, 512))
    if alias:
        value["abi"]["pool_byte_offset"] = key["abi"]["pool_byte_offset"]
    kernels = [s["kernel"] for s in _statements(graph)]
    assert kernels == (["quantized_matmul"] * 2 if alias else ["quantized_matmul_pair", "empty_operator"])


@pytest.mark.parametrize("clobber", [False, True])
def test_qsa_pair_stages_value_when_cache_update_needs_the_key_slot(clobber):
    from flagmega.codegen.cpp.platforms.spacemit.k3.fusions import fuse_calls

    graph = _Graph()
    x = graph.tensor(1, 2048)
    key = _q8_projection(graph, x, graph.tensor(1, 512))
    normalized = graph.tensor(1, 512)
    graph.call("nn.rms_norm_rope", (key,), normalized)
    updated = x if clobber else graph.tensor(1, 512)
    graph.call("nn.update_paged_attention_kv_cache", (normalized,), updated, cache_kind="key")
    value = graph.tensor(1, 64)
    value["abi"].update(pool_byte_offset=key["abi"]["pool_byte_offset"],
                        scalar_lane_shape=(8,), scalar_storage_strides=(512, 8))
    _q8_projection(graph, x, value)
    graph.calls[-1]["semantic_attrs"]["output_lanes"] = [8]
    binding = graph.binding()
    calls = {call["call"]: call for call in graph.calls}
    fused = fuse_calls(binding["call_abi"]["events"], calls, binding, None)
    if clobber:
        assert not fused
    else:
        assert fused["call_0"]["kernel"] == "quantized_matmul_pair_staged"
        assert fused["call_3"]["kernel"] == "quantized_matmul_pair_finish"
        assert "call_1" not in fused and "call_2" not in fused


def _routed(g):
    g.tokens = 1
    x, ids, scores = g.tensor(1, 256), g.tensor(1, 8), g.tensor(1, 8)
    ids["abi"].update(scalar_dtype="int32")
    gate, up, down = g.tensor(16, 256, 144), g.tensor(16, 256, 144), g.tensor(16, 256, 144)
    for weight in (gate, up, down):
        weight["abi"].update(scalar_dtype="uint8", scalar_itemsize=1)
    attrs = {"weight_encoding": "Q4_K", "activation_quantization": "q8_1_rne_hp"}
    hidden = g.call("nn.routed_bank_gate_up", (x, ids, gate, up), g.tensor(8, 256), **attrs)
    g.call("nn.routed_bank_down", (hidden, ids, down, scores), g.tensor(1, 256), absorbed=False, **attrs)
    return hidden, x


def _shared_dot(g):
    gate = g.call("math.matmul", (g.tensor(g.tokens, 256), g.tensor(1, 256)), g.tensor(g.tokens, 1),
                  transpose_a=False, transpose_b=True)
    sigmoid = g.call("math.sigmoid", (gate,), g.tensor(g.tokens, 1))
    expanded = g.call("tensors.broadcast_to", (sigmoid,), g.tensor(g.tokens, 2048))
    product = g.call("math.mul", (g.tensor(g.tokens, 2048), expanded), g.tensor(g.tokens, 2048))
    g.call("math.add", (g.tensor(g.tokens, 2048), product), g.tensor(g.tokens, 2048), absorbed=False)
    return gate, g.calls[0]["inputs"][0]["buffers"][0]


@pytest.mark.parametrize(("pattern", "kernel"), [(_routed, "routed_moe_mlp"), (_shared_dot, "sigmoid_scale_add_dot")])
@pytest.mark.parametrize("case", ["positive", "multi_use", "overlap", "escaping", "attributes"])
def test_structural_routed_and_gate_dot_fusions(pattern, kernel, case):
    graph = _Graph()
    value, source = pattern(graph)
    terminal = len(graph.calls) - 1
    if case == "multi_use":
        shape = value["abi"]["active_shape_expressions"]
        graph.call("math.sigmoid", (value,), graph.tensor(*shape), absorbed=False)
    elif case == "overlap":
        graph.calls[terminal]["outputs"][0]["buffers"][0]["abi"]["pool_byte_offset"] = source["abi"]["pool_byte_offset"]
    elif case == "attributes":
        attrs = graph.calls[0]["semantic_attrs"]
        if pattern is _routed:
            attrs["activation_quantization"] = "ggml_q8_1"
        else:
            attrs["transpose_b"] = False
    for i, call in enumerate(graph.calls):
        call["call"] = f"arbitrary_label_{31 - 3 * i}"
    binding = graph.binding()
    if case == "escaping":
        binding["values"] = [{"role": "result", "buffer": value["actual"], "value": value["actual"]}]
        graph.binding = lambda: binding
    statements = _statements(graph)
    assert (statements[terminal]["kernel"] == kernel) == (case == "positive")
    assert (statements[0]["kernel"] == "empty_operator") == (case == "positive")


@pytest.mark.parametrize(("alias", "offset", "rows", "fused"), [
    ("x", 0, 1, True), ("x", 4, 1, False), ("x", 8192, 1, False), ("x", 0, 2, False),
    ("gate", 0, 1, False), ("scale", 0, 1, False),
])
def test_hc_pre_mix_accepts_only_safe_lane_zero_overlap(alias, offset, rows, fused):
    graph = _Graph()
    graph.tokens = rows
    _, x = _pre(graph)
    gate = graph.calls[0]["inputs"][0]["buffers"][0]
    scale = graph.calls[-2]["inputs"][0]["buffers"][0]
    edge = {"x": x, "gate": gate, "scale": scale}[alias]
    graph.calls[-1]["outputs"][0]["buffers"][0]["abi"]["pool_byte_offset"] = edge["abi"]["pool_byte_offset"] + offset
    assert (_statements(graph)[-1]["kernel"] == "hc_pre_mix_reduce") == fused


def test_k3_fused_routed_and_gate_dot_match_unfused(tmp_path):
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    constexpr Index experts = 8, k = 8, width = 256, cols = 37;
    std::vector<float> input(2 * width), hidden(2 * k * width), expected(2 * cols), actual(2 * cols);
    std::vector<Index> ids(2 * k);
    std::vector<float> scores(2 * k);
    std::vector<Byte> gate(experts * width * 144), up(gate.size()), down(experts * cols * 144);
    const auto fill_bank = [](std::vector<Byte> &bank, int seed) {
        for (std::size_t i = 0; i < bank.size(); i += 144) {
            const _Float16 d = .001f, minimum = .0003f;
            std::memcpy(bank.data() + i, &d, 2);
            std::memcpy(bank.data() + i + 2, &minimum, 2);
            for (std::size_t b = 4; b < 144; ++b) bank[i + b] = (i / 144 * 7 + b * seed) % 255;
        }
    };
    fill_bank(gate, 2);
    fill_bank(up, 3);
    fill_bank(down, 5);
    for (Index i = 0; i < 2 * width; ++i) input[i] = float(i % 61 - 32) / 63;
    for (Index i = 0; i < 2 * k; ++i) scores[i] = float(i % k + 1) / 36;
    const Tensor g(gate.data(), Type::u8, {experts, width, 144}, {width * 144, 144, 1});
    const Tensor u(up.data(), Type::u8, {experts, width, 144}, {width * 144, 144, 1});
    const Tensor d(down.data(), Type::u8, {experts, cols, 144}, {cols * 144, 144, 1});
    const auto test = [&](Index tokens, bool repeat) {
        for (Index i = 0; i < tokens * k; ++i) ids[i] = (7 - i % k) % (repeat ? 4 : 8);
        const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {tokens, width}, {width, 1});
        const Tensor route(reinterpret_cast<Byte *>(ids.data()), Type::i64, {tokens, k}, {k, 1});
        const Tensor prob(reinterpret_cast<Byte *>(scores.data()), Type::f32, {tokens, k}, {k, 1});
        const Tensor temp(reinterpret_cast<Byte *>(hidden.data()), Type::f32, {tokens * k, width}, {width, 1});
        const Tensor reference(reinterpret_cast<Byte *>(expected.data()), Type::f32, {tokens, cols}, {cols, 1});
        const Tensor result(reinterpret_cast<Byte *>(actual.data()), Type::f32, {tokens, cols}, {cols, 1});
        routed_gate_up({x, route, g, u}, {temp}, "Q4_K", "q8_1_rne_hp");
        routed_down({temp, route, d, prob}, {reference}, "Q4_K", "q8_1_rne_hp");
        routed_moe_mlp({x, route, g, u, d, prob}, {result}, "Q4_K", "q8_1_rne_hp");
        assert(std::any_of(expected.begin(), expected.begin() + tokens * cols, [](float v) { return v != 0.f; }));
        assert(std::memcmp(actual.data(), expected.data(), tokens * cols * sizeof(float)) == 0);
    };
    test(1, false);
    test(1, true);
    test(2, false);

    float dots[2]{}, shared[2 * cols], moe[2 * cols];
    for (Index i = 0; i < 2 * cols; ++i) {
        shared[i] = float(i - 33) / 87;
        moe[i] = float(i % 37) / 23;
    }
    const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {2, width}, {width, 1});
    const Tensor w(reinterpret_cast<Byte *>(input.data() + width), Type::f32, {1, width}, {width, 1});
    const Tensor logits(reinterpret_cast<Byte *>(dots), Type::f32, {2, 1}, {1, 1});
    const Tensor s(reinterpret_cast<Byte *>(shared), Type::f32, {2, cols}, {cols, 1});
    const Tensor m(reinterpret_cast<Byte *>(moe), Type::f32, {2, cols}, {cols, 1});
    const Tensor reference(reinterpret_cast<Byte *>(expected.data()), Type::f32, {2, cols}, {cols, 1});
    matmul({x, w}, {logits}, false, true);
    sigmoid_scale_add({m, s, logits}, {reference});
    sigmoid_scale_add_dot({m, s, x, w}, {m});
    assert(std::memcmp(moe, expected.data(), sizeof(moe)) == 0);
}
""")


def test_k3_readonly_rms_proofs_require_materialized_rdata():
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function

    graph = _Graph()
    _rms(graph)
    scale, bias = [group["buffers"][0] for group in graph.calls[1]["inputs"][2:]]
    binding = graph.binding()
    binding["pools"] = [{"name": "readonly", "storage": "rdata"}]
    scale["runtime_argument"] = "readonly"
    scale["abi"]["storage"] = "rdata"
    splats = {scale["abi"]["physical_buffer"]: "float(1.0)", bias["abi"]["physical_buffer"]: "float(0.0)"}
    function = _function("main", {"main": binding}, {"tokens": "dim_tokens"}, readonly_splats=splats)
    assert function["statements"][-1]["values"][-2:] == ["true", "false"]


def test_k3_batched_empty_operator_spans_and_ordinals(tmp_path):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    graph.tokens = 1
    _silu(graph)
    for call in graph.calls:
        for param in (*call["inputs"], *call["outputs"]):
            abi = param["buffers"][0]["abi"]
            abi["pool_byte_offset"] = abi["pool_byte_offset"] // (1 << 26) * 2048
    function = _function("main", {"main": graph.binding()}, {})
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [function], "entry_function": "main", "constant_recipes": [],
        "native_runtime_dimensions": [], "native_runner": {"arguments": [{"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    alignas(64) float memory[2560]{};
    void *arguments[] = {memory};
    for (Index i = 0; i < 512; ++i) {
        memory[512 + i] = .5f;
        memory[1024 + i] = 2.f;
    }
    std::uint64_t spans[4]{};
    LaunchContext context{nullptr, nullptr, spans};
    assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 2);
    assert(spans[0] && spans[0] <= spans[1] && spans[1] <= spans[2] && spans[2] <= spans[3]);
    const float expected = memory[2048];
    assert(expected > 0.f);
    memory[2048] = 0;
    context.spans = nullptr;
    assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 2);
    assert(memory[2048] == expected);
}
""")


def test_k3_launch_resolves_bindings_once_and_refreshes_reused_addresses(tmp_path):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    readonly = graph.tensor(1, 2)
    readonly["runtime_argument"] = "weights"
    readonly["abi"]["pool_byte_offset"] = 0
    bound = graph.tensor(1, 2)
    bound["runtime_argument"] = "bound"
    bound["abi"]["pool_byte_offset"] = 0
    out = graph.tensor(1, 2)
    out["abi"]["pool_byte_offset"] = 0
    for _ in range(2):
        graph.call("math.add", (readonly, bound), out, absorbed=False)
    binding = graph.binding()
    binding["pools"] = [{"name": "weights", "storage": "rdata"}]
    binding["arguments"] = [{"name": "bound"}]
    binding["signature"] = ["workspace", "bound"]
    function = _function("main", {"main": binding}, {})
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [function], "entry_function": "main", "constant_recipes": [],
        "native_runtime_dimensions": [],
        "native_runner": {"arguments": [{"dtype": "uint8"}, {"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    struct Data {
        float first[2]{1.f, 2.f}, second[2]{5.f, 6.f}, bound[2]{3.f, 4.f}, output[2]{};
        float *current = first;
        int calls = 0;
    } data;
    void *arguments[] = {data.output, data.bound};
    LaunchContext context{&data, [](void *user, std::uint64_t offset) -> Byte * {
        auto &state = *static_cast<Data *>(user);
        ++state.calls;
        if (offset == shared_pool_request) return nullptr;
        assert(offset == 0);
        return reinterpret_cast<Byte *>(state.current);
    }, nullptr};
    assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 2);
    assert(data.output[0] == 4.f && data.output[1] == 6.f && data.calls == 2);
    data.calls = 0;
    assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 2);
    assert(data.output[0] == 4.f && data.output[1] == 6.f && data.calls == 2);
    data.current = data.second;
    data.calls = 0;
    assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 2);
    assert(data.output[0] == 8.f && data.output[1] == 10.f && data.calls == 3);

    // Additional keys stay cached on a steady launch and rebind when base shifts.
    BindingCache cache;
    struct Rebinding {
        Byte first[16]{}, second[16]{}, bound[2]{};
        int calls = 0;
        bool readonly_changed = false;
    } state;
    const LaunchContext source{&state, [](void *user, std::uint64_t key) -> Byte * {
        auto &state = *static_cast<Rebinding *>(user);
        ++state.calls;
        return (state.readonly_changed ? state.second : state.first) + key;
    }, nullptr};
    std::array<BoundSlot, 16> slots;
    const auto resolve = [&] {
        if (!cache.validate_or_reset(source, state.bound, 1)) {
            for (std::uint64_t key = 0; key < 16; ++key) cache.bind_readonly(slots[key], key);
            cache.finish();
        }
        for (std::uint64_t key = 0; key < 16; ++key)
            assert(slots[key].data == (state.readonly_changed ? state.second : state.first) + key);
        return std::exchange(state.calls, 0);
    };
    assert(resolve() == 16);
    assert(resolve() == 1);
    state.readonly_changed = true;
    assert(resolve() == 17);
    assert(resolve() == 1);
}
""")


@pytest.mark.parametrize("case", ["generic", "optimized", "overlap", "decode_overlap", "multi_use"])
def test_k3_attention_gate_view_preserves_the_optimized_attention_path(case):
    graph = _Graph()
    rows = 1 if case == "decode_overlap" else graph.tokens
    source = graph.tensor(rows, 16, 2, 256)
    sliced = graph.slice(source, graph.tensor(rows, 16, 1, 256), 2, 1)
    gate = _edge("reshape", (rows, 16, 256), sliced["abi"]["pool_byte_offset"],
                 physical=sliced["abi"]["physical_buffer"])
    query = graph.tensor(rows, 16, 256)
    if case not in {"optimized", "decode_overlap"}:
        query["abi"]["scalar_storage_strides"] = (8192, 512, 2)
    output = graph.tensor(rows, 16, 256)
    if case in {"overlap", "decode_overlap"}:
        output["abi"]["pool_byte_offset"] = source["abi"]["pool_byte_offset"]
    graph.call("nn.dsa_paged_attention_gated", (query, *(graph.tensor(1) for _ in range(7)), gate),
               output, absorbed=False, scale=0.0625)
    if case == "multi_use":
        graph.call("math.sigmoid", (gate,), graph.tensor(rows, 16, 256), absorbed=False)
    statements = _statements(graph)
    fused = case in {"generic", "optimized", "decode_overlap"}
    assert statements[0]["kernel"] == ("empty_operator" if fused else "slice")
    if fused:
        view = statements[1]["values"][0]
        assert "{8192, 512, 1}" in view
        assert str(source["abi"]["pool_byte_offset"] + 1024) in view
        assert (statements[1]["values"][-1] == "true") == (case == "decode_overlap")


def test_rotary_prefill_shares_prepared_phases_with_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_K3_THREADS", "16")
    _compile(tmp_path, """
#include <ftt/arch/spacemit/attention.h>

int main() {
    using namespace ftt::k3;
    constexpr Index rows = 16, dim = 64;
    std::int32_t position = 5;
    std::array<float, rows * dim> cosine{}, sine{};
    Tensor length(reinterpret_cast<Byte *>(&position), Type::i32, {1}, {1});
    Tensor c(reinterpret_cast<Byte *>(cosine.data()), Type::f32, {rows, dim}, {dim, 1});
    Tensor s(reinterpret_cast<Byte *>(sine.data()), Type::f32, {rows, dim}, {dim, 1});

    rotary({c, s, length}, {c, s}, dim, 10000., 0.5f);
    std::array<float, rows * dim> serial_cosine{}, serial_sine{};
    Tensor reference_c(reinterpret_cast<Byte *>(serial_cosine.data()), Type::f32, {rows, dim}, {dim, 1});
    Tensor reference_s(reinterpret_cast<Byte *>(serial_sine.data()), Type::f32, {rows, dim}, {dim, 1});
    // Nested work stays on one worker, which prepares and reads its own table.
    ftt::arch::parallel_for_x100(0, 2, [&](Index worker) {
        if (worker == 0) rotary({c, s, length}, {reference_c, reference_s}, dim, 10000., 0.5f);
    });
    if (cosine != serial_cosine || sine != serial_sine) return 1;
    if (cosine.front() == 0.f || sine.front() == 0.f) return 2;
}
""")


@pytest.mark.parametrize("extra_use", [False, True])
def test_router_projection_fuses_single_use_logits(extra_use):
    g = _Graph()
    x, weight, logits = g.tensor(1, 2048), g.tensor(256, 2048), g.tensor(1, 256)
    g.call("math.matmul", (x, weight), logits, transpose_a=False, transpose_b=True)
    scores, ids = g.tensor(1, 8), g.tensor(1, 8)
    ids["abi"].update(scalar_dtype="int32")
    g.call("nn.staged_routing", (logits,), scores, k=8, scaling=1.25, scoring="sigmoid", normalize=True)
    g.calls[-1]["outputs"].append({"buffers": [ids]})
    if extra_use:
        g.call("math.sigmoid", (logits,), g.tensor(1, 256))
    statements = _statements(g)
    if extra_use:
        assert statements[1]["kernel"] == "routing"
    else:
        assert [s["kernel"] for s in statements] == ["empty_operator", "router_logits_top_k"]
        assert statements[-1]["values"][2:] == ["8", "1.25", '"sigmoid"', "true"]


@pytest.mark.parametrize("intervening_read", [False, True])
def test_hc_post_rms_retains_streams_for_later_consumers(intervening_read):
    g = _Graph()
    g.tokens = 1
    _post(g)
    streams = g.calls[-1]["outputs"][0]["buffers"][0]
    if intervening_read:
        g.call("math.sigmoid", (streams,), g.tensor(1, 8192))
    start = len(g.calls)
    _rms(g)
    view = g.tensor(1, 4, 2048)
    view["abi"].update(physical_buffer=streams["abi"]["physical_buffer"],
                       pool_byte_offset=streams["abi"]["pool_byte_offset"])
    for call in g.calls[start:start + 2]:
        call["inputs"][0]["buffers"][0] = view
    g.call("math.sigmoid", (streams,), g.tensor(1, 8192))
    kernels = [s["kernel"] for s in _statements(g)]
    if intervening_read:
        assert kernels[-2] == "rms_norm_mul"
    else:
        assert kernels == ["empty_operator"] * (len(kernels) - 2) + ["hc_post_inject_rms_norm", "sigmoid"]


def _shared_mlp_branch(g, same_x=True):
    x = g.tensor(1, 2048)
    gate = g.call("math.silu", (_q8_projection(g, x, g.tensor(1, 512)),), g.tensor(1, 512))
    up = _q8_projection(g, x, g.tensor(1, 512))
    hidden = g.call("math.mul", (gate, up), g.tensor(1, 512))
    shared = g.call("math.block_scaled_matmul", (hidden, g.tensor(2048, 544), g.tensor(2048, 16)),
                    g.tensor(1, 2048), weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    gate_x = x if same_x else g.tensor(1, 2048)
    logits = g.call("math.matmul", (gate_x, g.tensor(1, 2048)), g.tensor(1, 1),
                    transpose_a=False, transpose_b=True)
    sigmoid = g.call("math.sigmoid", (logits,), g.tensor(1, 1))
    expanded = g.call("tensors.broadcast_to", (sigmoid,), g.tensor(1, 2048))
    gated = g.call("math.mul", (shared, expanded), g.tensor(1, 2048))
    branch = g.call("math.add", (g.tensor(1, 2048), gated), g.tensor(1, 2048))
    return shared, branch


@pytest.mark.parametrize("same_x,extra_use", [(True, False), (False, False), (True, True)])
def test_shared_mlp_epilogue_requires_same_input_and_single_use(same_x, extra_use):
    g = _Graph()
    shared, _ = _shared_mlp_branch(g, same_x)
    if extra_use:
        g.call("math.sigmoid", (shared,), g.tensor(1, 2048))
    kernels = [s["kernel"] for s in _statements(g)]
    if same_x and not extra_use:
        assert kernels == ["empty_operator"] * (len(kernels) - 1) + ["shared_moe_mlp_add_gate"]
    else:
        assert "shared_moe_mlp_add_gate" not in kernels



@pytest.mark.parametrize("case", ["single_use", "also_norm", "extra_read", "different_gate_input"])
def test_shared_mlp_injection_requires_exclusive_branch(case):
    g = _Graph()
    g.tokens = 1
    _, branch = _shared_mlp_branch(g, same_x=case != "different_gate_input")
    _post(g, branch)
    if case == "extra_read":
        g.call("math.sigmoid", (branch,), g.tensor(1, 2048))
    if case == "also_norm":
        injected = g.calls[-1]["outputs"][0]["buffers"][0]
        view = g.tensor(1, 4, 2048)
        view["abi"].update(physical_buffer=injected["abi"]["physical_buffer"],
                           pool_byte_offset=injected["abi"]["pool_byte_offset"])
        start = len(g.calls)
        _rms(g)
        for call in g.calls[start:start + 2]:
            call["inputs"][0]["buffers"][0] = view
    kernels = [s["kernel"] for s in _statements(g)]
    if case in {"single_use", "also_norm"}:
        assert kernels.count("shared_moe_mlp_add_inject") == 1
        assert "shared_moe_mlp_add_gate" not in kernels and "hc_post_inject_add" not in kernels
        if case == "also_norm":
            assert kernels[-1] == "rms_norm_mul"
    else:
        assert "shared_moe_mlp_add_inject" not in kernels
        assert "hc_post_inject_add" in kernels

def test_slot1_fusions_match_unfused_bitwise(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

using Data = std::vector<float>;

Data values(Index size, unsigned seed) {
    Data data(size);
    for (auto &v : data) {
        seed = seed * 1664525u + 1013904223u;
        v = float(int(seed >> 16) - 32768) / 65536.f;
    }
    return data;
}

Tensor matrix(Data &v, Index rows, Index width) {
    return Tensor(reinterpret_cast<Byte *>(v.data()), Type::f32, {rows, width}, {width, 1});
}

Tensor streams(Data &v, Index rows, Index width) {
    return Tensor(reinterpret_cast<Byte *>(v.data()), Type::f32, {rows, 4, width}, {4 * width, width, 1});
}

void exact(const Data &actual, const Data &expected) {
    assert(actual.size() == expected.size());
    assert(std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); }));
    assert(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0);
}

void post_rms(Index rows, bool inplace) {
    constexpr Index width = 2048;
    auto x = values(rows * 4 * width, 1), branch = values(rows * width, 2), beta = values(rows * 4, 3);
    auto mult = values(4 * width, 4), weight = values(width, 5), bias = values(width, 6);
    auto one = Data(1, 1.f), two = Data(4, 2.f);
    Data injected(x.size()), expected(x.size()), out(x.size()), actual_streams(x);
    const auto injected_tensor = matrix(injected, rows, 4 * width);
    const auto b = matrix(branch, rows, width), control = matrix(beta, rows, 4);
    const auto s1 = matrix(one, 1, 1), s2 = matrix(two, 1, 4);
    const auto affine = streams(mult, 1, width), w = matrix(weight, 1, width), z = matrix(bias, 1, width);
    hc_post_inject_add({matrix(x, rows, 4 * width), b, control, s1, s2}, {injected_tensor});
    rms_norm_mul({streams(injected, rows, width), affine, w, z}, {streams(expected, rows, width)}, 1e-6f);
    const auto output = matrix(actual_streams, rows, 4 * width);
    hc_post_inject_rms_norm({inplace ? output : matrix(x, rows, 4 * width), b, control, s1, s2, affine, w, z},
                            {output, streams(out, rows, width)}, 1e-6f);
    exact(actual_streams, injected);
    exact(out, expected);
}

void router() {
    constexpr Index width = 2048, experts = 256;
    auto x = values(width, 7), w = values(experts * width, 8);
    // Deliberate ties, including ties between more than eight experts.
    std::fill_n(w.begin(), 12 * width, 0.f);
    Data logits(experts), scores(8), expected(8);
    std::array<std::int32_t, 8> ids{}, expected_ids{};
    const auto input = matrix(x, 1, width), weights = matrix(w, experts, width);
    const auto dot = matrix(logits, 1, experts);
    const Tensor indices(reinterpret_cast<Byte *>(ids.data()), Type::i32, {1, 8}, {8, 1});
    const Tensor reference(reinterpret_cast<Byte *>(expected_ids.data()), Type::i32, {1, 8}, {8, 1});
    for (bool ties : {false, true}) {
        if (ties) std::fill(w.begin(), w.end(), 0.f);
        matmul({input, weights}, {dot}, false, true);
        for (auto scoring : {"softmax", "sigmoid"}) {
            for (bool normalize : {false, true}) {
                routing({dot}, {matrix(expected, 1, 8), reference}, 8, 1.25f, scoring, normalize);
                router_logits_top_k({input, weights}, {matrix(scores, 1, 8), indices}, 8, 1.25f, scoring, normalize);
                assert(ids == expected_ids);
                exact(scores, expected);
            }
        }
    }
    // Distinct negative logits around zero can produce the same rounded
    // softmax score, including across the eighth-place cutoff.
    std::fill(logits.begin(), logits.end(), -10.f);
    for (Index i = 0; i < 12; ++i) logits[i] = -float(11 - i) * 0x1p-29f;
    route_row(dot, matrix(expected, 1, 8), reference, 0, 8, 1.25f, "softmax", true);
    route_row_top8_256(dot, matrix(scores, 1, 8), indices, 1.25f, "softmax", true);
    assert(ids == expected_ids);
    exact(scores, expected);
}

void shared_mlp_epilogue() {
    constexpr Index width = 2048, hidden = 512, block = 34;
    auto x = values(width, 9), gate_weights = values(width, 10), moe = values(width, 11);
    Data mlp(width), expected(width), actual(width);
    const auto encoded = [](Index count, int seed) {
        std::vector<Byte> data(count * block);
        const _Float16 scale = 0.001f;
        for (Index i = 0; i < count; ++i) {
            auto *start = data.data() + i * block;
            std::memcpy(start, &scale, 2);
            for (Index j = 2; j < block; ++j) start[j] = Byte((seed * i + 3 * j) % 29 - 14);
        }
        return data;
    };
    auto gate = encoded(hidden * width / 32, 11), up = encoded(hidden * width / 32, 13);
    auto down = encoded(width * hidden / 32, 17);
    const auto packed = [](std::vector<Byte> &data, Index rows, Index inner) {
        const Index bytes = inner / 32 * block;
        return Tensor(data.data(), Type::u8, {rows, bytes}, {bytes, 1});
    };
    const auto input = matrix(x, 1, width), gw = matrix(gate_weights, 1, width), residual = matrix(moe, 1, width);
    const auto g = packed(gate, hidden, width), u = packed(up, hidden, width), d = packed(down, width, hidden);
    const auto intermediate = matrix(mlp, 1, width), nil = Tensor::scalar(0);
    shared_moe_mlp({input, g, nil, u, nil, d}, {intermediate}, "Q8_0", "q8_0_rne_f32");
    assert(std::any_of(mlp.begin(), mlp.end(), [](float v) { return v != 0.f; }));
    sigmoid_scale_add_dot({residual, intermediate, input, gw}, {matrix(expected, 1, width)});
    shared_moe_mlp_add_gate({input, g, nil, u, nil, d, residual, gw}, {matrix(actual, 1, width)},
                            "Q8_0", "q8_0_rne_f32");
    exact(actual, expected);
    auto original = values(4 * width, 32), control = values(4, 33);
    auto one = Data{0.75f}, two = Data{1.1f, 1.2f, .8f, .9f};
    auto injected = Data(4 * width), inplace = original, separate = Data(4 * width);
    const auto src = matrix(original, 1, 4 * width), inout = matrix(inplace, 1, 4 * width);
    const auto inject = matrix(control, 1, 4), s1 = matrix(one, 1, 1), s2 = matrix(two, 1, 4);
    hc_post_inject_add({src, matrix(expected, 1, width), inject, s1, s2}, {matrix(injected, 1, 4 * width)});
    shared_moe_mlp_add_inject({input, g, nil, u, nil, d, residual, gw, src, inject, s1, s2},
                              {matrix(separate, 1, 4 * width)}, "Q8_0", "q8_0_rne_f32");
    exact(separate, injected);
    shared_moe_mlp_add_inject({input, g, nil, u, nil, d, residual, gw, inout, inject, s1, s2},
                              {inout}, "Q8_0", "q8_0_rne_f32");
    exact(inplace, injected);
    shared_moe_mlp_add_gate({input, g, nil, u, nil, d, residual, gw}, {residual}, "Q8_0", "q8_0_rne_f32");
    exact(moe, expected);
}

void hc_up(bool q8, bool activate, bool alias, Index rows) {
    constexpr Index width = 2048, n = 4 * width, k = 256, packed = 272;
    auto src = values(rows * n, 19), x = values(rows * k, 21), scale = values(width, 22);
    auto raw = values(n * k, 23), activated = Data(rows * k), gate = Data(rows * n);
    auto expected = Data(rows * width), output = Data(rows * width);
    auto inplace = src;
    auto activation_scale = Data{.75f};
    std::vector<Byte> bytes(n * packed);
    std::vector<ftt::bfloat16_t> bf16(n * k);
    for (Index i = 0; i < n * 8; ++i) {
        auto *p = bytes.data() + i * 34;
        const _Float16 s = .002f;
        std::memcpy(p, &s, 2);
        for (Index j = 2; j < 34; ++j) p[j] = Byte((i + 7 * j) % 37 - 18);
    }
    for (Index i = 0; i < n * k; ++i) bf16[i] = ftt::to_bfloat16(raw[i]);
    const auto weight = q8 ? Tensor(bytes.data(), Type::u8, {n, packed}, {packed, 1})
        : Tensor(reinterpret_cast<Byte *>(bf16.data()), Type::bf16, {n, k}, {k, 1});
    const auto input = matrix(x, rows, k), a = matrix(activated, rows, k);
    const auto factor = matrix(activation_scale, 1, 1), mix_scale = matrix(scale, 1, width);
    if (activate) slice_scale_silu({input, factor}, {a});
    const auto gates = matrix(gate, rows, n);
    if (q8) quantized_matmul({activate ? a : input, weight}, {gates}, "Q8_0", "q8_0_rne_f32");
    else matmul({activate ? a : input, weight}, {gates}, false, true);
    hc_pre_mix_reduce({streams(src, rows, width), gates, mix_scale}, {matrix(expected, rows, width)});
    const auto target = matrix(alias ? inplace : output, rows, width);
    const auto activations = streams(alias ? inplace : src, rows, width);
    const auto kernel = q8 ? hc_up_pre_mix_q8 : hc_up_pre_mix_bf16;
    if (activate) kernel({activations, input, weight, factor, mix_scale}, {target}, true);
    else kernel({activations, input, weight, mix_scale}, {target}, false);
    if (alias) {
        assert(std::equal(inplace.begin() + width, inplace.end(), src.begin() + width));
        inplace.resize(width);
    }
    exact(alias ? inplace : output, expected);
}

int main() {
    post_rms(1, false);
    post_rms(1, true);
    post_rms(3, true);
    router();
    shared_mlp_epilogue();
    for (bool q8 : {false, true}) {
        hc_up(q8, false, false, 1);
        hc_up(q8, true, true, 1);
        hc_up(q8, true, false, 2);
    }
}
""", native_k3=native_k3)


@pytest.mark.parametrize("kind", ["q8", "bf16", "compact"])
@pytest.mark.parametrize("case", ["direct", "silu", "silu_multi_use", "lane_zero", "gate_overlap", "multi_use", "prefill"])
def test_hc_up_pre_mix_structural(kind, case):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function

    g = _Graph()
    g.tokens = "tokens" if case == "prefill" else 1
    rows = g.tokens
    if case in {"silu", "silu_multi_use"}:
        _slice_silu(g)
        x = g.calls[-1]["outputs"][0]["buffers"][0]
    else:
        x = g.tensor(rows, 256)
    gate = g.tensor(rows, 8192)
    if kind == "q8":
        weight = g.tensor(8192, 272)
        weight["abi"].update(scalar_dtype="uint8", scalar_itemsize=1)
        g.call("math.block_scaled_matmul", (x, weight, g.tensor(8192, 8)), gate,
               weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    else:
        weight = g.tensor(8192, 256)
        if kind == "bf16":
            weight["abi"].update(scalar_dtype="bfloat16", scalar_itemsize=2)
        g.call("math.matmul", (x, weight), gate, transpose_a=False, transpose_b=True)
    start = len(g.calls)
    _, streams = _pre(g)
    g.calls[start]["inputs"][0]["buffers"][0] = gate
    output = g.calls[-1]["outputs"][0]["buffers"][0]
    if case == "lane_zero":
        output["abi"].update(physical_buffer=streams["abi"]["physical_buffer"],
                             pool_byte_offset=streams["abi"]["pool_byte_offset"])
    if case == "gate_overlap":
        output["abi"]["pool_byte_offset"] = gate["abi"]["pool_byte_offset"]
    if case == "multi_use":
        g.call("math.sigmoid", (gate,), g.tensor(rows, 8192))
    if case == "silu_multi_use":
        g.call("math.sigmoid", (x,), g.tensor(rows, 256))
    compact = {weight["abi"]["physical_buffer"]} if kind == "compact" else set()
    bindings = {"main": g.binding()}
    dims = {"tokens": "dim_tokens"}
    statements = _function("main", bindings, dims, compact_buffers=compact)["statements"]
    kernels = [s["kernel"] for s in statements]
    kernel = "hc_up_pre_mix_q8" if kind == "q8" else "hc_up_pre_mix_bf16"
    assert (kernel in kernels) == (case not in {"prefill", "multi_use"})
    if kind == "compact":
        assert kernel not in {s["kernel"] for s in _function("main", bindings, dims)["statements"]}
    if case in {"silu", "silu_multi_use"}:
        assert ("slice_scale_silu" in kernels) == (case == "silu_multi_use")


def test_fp16_gdn_step_matches_widen_update_then_narrow(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/recurrent.h>
using namespace ftt::k3;

int main() {
    constexpr Index width = 128, size = width * width;
    std::array<_Float16, size> packed{};
    std::array<float, size> wide{};
    std::array<float, width> q, k, v, y, expected, delta;
    for (Index i = 0; i < size; ++i) packed[i] = _Float16(float(i % 29 - 14) / 80.f);
    for (Index i = 0; i < width; ++i) {
        q[i] = float(i % 13 - 6) / 70.f;
        k[i] = float(i % 11 - 5) / 60.f;
        v[i] = float(i % 17 - 8) / 45.f;
    }
    for (float decay : {1.f, .87f, .13f, 0.f}) {
        for (Index i = 0; i < size; ++i) wide[i] = float(packed[i]);
        gdn_step(wide.data(), q.data(), k.data(), v.data(), .91f, decay, expected.data(), delta.data(),
                 width, width, true, true);
        gdn_step_fp16(packed.data(), q.data(), k.data(), v.data(), .91f, decay, y.data());
        for (Index i = 0; i < width; ++i) {
            assert(std::isfinite(y[i]));
            assert(std::abs(y[i] - expected[i]) < 1e-6f);
        }
        for (Index i = 0; i < size; ++i)
            assert(std::abs(float(packed[i]) - float(_Float16(wide[i]))) <= 0x1p-13f);
    }
}
""", native_k3=native_k3)


@pytest.mark.skipif(platform.machine() != "riscv64", reason="requires RVV hardware")
def test_rvv_exp_and_sigmoid_accuracy(tmp_path):
    model = Path("/proc/device-tree/model")
    if not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("requires a SpacemiT K3")
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    float input[128], exp_result[128], sigmoid_result[128];
    constexpr Index steps = 1 << 20;
    for (Index i = 0; i <= steps;) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(128, steps + 1 - i));
        for (Index j = 0; j < Index(vl); ++j) input[j] = 87.f * float(i + j) / steps;
        const auto magnitude = __riscv_vle32_v_f32m4(input, vl);
        __riscv_vse32_v_f32m4(exp_result, exp_negative_rvv(magnitude, vl), vl);
        for (Index j = 0; j < Index(vl); ++j) input[j] = 160.f * float(i + j) / steps - 80.f;
        __riscv_vse32_v_f32m4(sigmoid_result, sigmoid_rvv(__riscv_vle32_v_f32m4(input, vl), vl), vl);
        for (Index j = 0; j < Index(vl); ++j) {
            const float exp_input = 87.f * float(i + j) / steps;
            const auto exp_ref = std::exp(-double(exp_input));
            const auto sigmoid_ref = 1 / (1 + std::exp(-double(input[j])));
            assert(std::abs(exp_result[j] / exp_ref - 1) < 3e-6);
            assert(std::abs(sigmoid_result[j] - sigmoid_ref) < 1e-5);
        }
        i += Index(vl);
    }
}
""", native_k3=True)


def test_flat_slots_distinguish_repeated_nested_frames(tmp_path):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    data, out = graph.tensor(1, 2), graph.tensor(1, 2)
    data["runtime_argument"] = "data"
    out["runtime_argument"] = "out"
    for edge in (data, out):
        edge["abi"]["pool_byte_offset"] = 0
    graph.call("math.add", (data, data), out, absorbed=False)
    child = graph.binding()
    child.update(signature=["data", "out"], arguments=[
        {"name": "data", "buffer": data["actual"]}, {"name": "out", "buffer": out["actual"]},
    ])
    parent = _Graph().binding()
    parent.update(signature=["output"], pools=[{"name": "weights", "storage": "rdata"}])

    def event(index):
        def edge(tensor, argument, storage):
            abi = dict(tensor["abi"], storage=storage, pool_byte_offset=index * 8,
                       physical_buffer=f"{storage}_{index}")
            return {"formal": tensor["actual"], "actual": f"{storage}_{index}",
                    "actual_runtime_argument": argument, "actual_abi": abi}
        return {"call": f"child{index}", "kind": "function_call", "callee": "child",
                "arguments": [edge(data, "weights", "rdata")], "results": [edge(out, "output", "parameter")],
                "memory_pools": []}

    parent["call_abi"]["events"] = [event(0), event(1)]
    bindings = {"child": child, "main": parent}
    names = ("child", "main")
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [_function(name, bindings, {}) for name in names], "entry_function": "main",
        "constant_recipes": [], "native_runtime_dimensions": [], "native_runner": {"arguments": [{"dtype": "uint8"}]},
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    struct Data {
        float first[4]{1.f, 2.f, 5.f, 6.f}, second[4]{8.f, 9.f, 11.f, 12.f};
        float *current = first;
        int calls = 0;
    } data;
    float output[4]{};
    void *arguments[] = {output};
    LaunchContext context{&data, [](void *user, std::uint64_t key) -> Byte * {
        auto &state = *static_cast<Data *>(user);
        ++state.calls;
        if (key == shared_pool_request) return nullptr;
        return reinterpret_cast<Byte *>(state.current) + key;
    }, nullptr};
    const auto launch = [&] {
        assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 2);
        for (int i = 0; i < 4; ++i) assert(output[i] == 2.f * data.current[i]);
        return std::exchange(data.calls, 0);
    };
    assert(launch() == 3);
    assert(launch() == 2);
    data.current = data.second;
    assert(launch() == 4);
    assert(launch() == 2);
}
""")


def test_flat_slots_refresh_scalar_dependent_readonly_views(tmp_path):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function
    from flagmega.codegen.cpp.renderer import CPP_RENDERER_VERSION, render_cpp_package

    graph = _Graph()
    weight, out = graph.tensor(1, 2), graph.tensor(1, 2)
    weight["runtime_argument"] = "weights"
    weight["abi"].update(pool_byte_offset=0, view_byte_offset_expression="(offset).to(tl.int64)")
    out["abi"]["pool_byte_offset"] = 0
    graph.call("math.add", (weight, weight), out, absorbed=False)
    binding = graph.binding()
    binding.update(signature=["workspace", "offset"], pools=[{"name": "weights", "storage": "rdata"}],
                   arguments=[{"name": "offset", "scalar_dtype": "int64"}])
    function = _function("main", {"main": binding}, {})
    assert function["dynamic_bindings"]
    assert len(function["binding_slots"]) == 1
    source = render_cpp_package({
        "platform": "spacemit", "entry_template": "entrypoints/platforms/spacemit/k3/launch.cpp.jinja",
        "device_functions": [function], "entry_function": "main", "constant_recipes": [],
        "native_runtime_dimensions": [], "native_runner": {
            "arguments": [{"dtype": "float32"}, {"dtype": "int64", "runtime_value_kind": "scalar"}],
        },
    }, CPP_RENDERER_VERSION)
    _compile(tmp_path, source + r"""
#include <cassert>
int main() {
    float weights[] = {1.f, 2.f, 5.f, 6.f}, out[2]{};
    std::int64_t offset = 0;
    void *arguments[] = {out, &offset};
    LaunchContext context{weights, [](void *user, std::uint64_t key) -> Byte * {
        if (key == shared_pool_request) return nullptr;
        return static_cast<Byte *>(user) + key;
    }, nullptr};
    for (std::int64_t next : {0, 8, 8, 0}) {
        offset = next;
        assert(flagmega_k3_launch(arguments, &context, 1) == 0 && context.ordinal == 1);
        assert(out[0] == 2.f * weights[offset / 4] && out[1] == 2.f * weights[offset / 4 + 1]);
    }
}
""")


@pytest.mark.parametrize("rows,cols,flat,extra_use,expected", [
    (1, 260, False, False, True),
    (1, 256, True, False, True),
    (1, 288, False, False, True),
    (1, 260, False, "hc_up", True),
    (1, 260, False, True, False),
    (2, 260, False, False, False),
    (1, 264, False, False, False),
])
def test_rms_norm_hc_down_structural(rows, cols, flat, extra_use, expected):
    g = _Graph()
    g.tokens = rows
    if flat:
        source = g.tensor(rows, 8192)
        stats = g.call("nn.norm_stats", (source,), g.tensor(rows, 1), axis=-1, use_mean=False)
        norm = g.call("nn.norm_apply", (source, stats, g.tensor(8192)), g.tensor(rows, 8192),
                      axis=-1, epsilon=1.0e-6, use_mean=False)
        normalized = g.call("math.mul", (norm, g.tensor(1, 8192)), g.tensor(rows, 8192))
    else:
        _rms(g)
        normalized = g.calls[-1]["outputs"][0]["buffers"][0]
    view = _edge("flattened", (rows, 8192), normalized["abi"]["pool_byte_offset"],
                 physical=normalized["abi"]["physical_buffer"])
    weight = g.tensor(cols, 8704)
    weight["abi"].update(scalar_dtype="uint8", scalar_itemsize=1)
    down = g.call("math.block_scaled_matmul", (view, weight, g.tensor(cols, 256)), g.tensor(rows, cols),
                  weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    down_index = len(g.calls) - 1
    if extra_use == "hc_up":
        _slice_silu(g)
        g.calls[down_index + 1]["inputs"][0]["buffers"][0] = down
        activated = g.calls[-1]["outputs"][0]["buffers"][0]
        up_weight = g.tensor(8192, 272)
        up_weight["abi"].update(scalar_dtype="uint8", scalar_itemsize=1)
        up = g.call("math.block_scaled_matmul", (activated, up_weight), g.tensor(rows, 8192),
                    weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
        pre_index = len(g.calls)
        _pre(g)
        g.calls[pre_index]["inputs"][0]["buffers"][0] = up
        g.calls[pre_index + 1]["inputs"][0]["buffers"][0] = normalized
    elif extra_use:
        g.call("math.sigmoid", (normalized,), g.tensor(rows, 4, 2048))
    statements = _statements(g)
    kernels = [statement["kernel"] for statement in statements]
    if extra_use == "hc_up":
        assert kernels == ["empty_operator"] * (len(kernels) - 1) + ["attn_hc_pre_block"]
        assert str(down["abi"]["pool_byte_offset"]) in statements[-1]["values"][1]
        assert str(normalized["abi"]["pool_byte_offset"]) not in statements[-1]["values"][1]
    elif expected:
        assert kernels[:down_index + 1] == ["empty_operator"] * down_index + ["rms_norm_mul_q8_hc_down"]
    else:
        assert "rms_norm_mul_q8_hc_down" not in kernels
        assert "quantized_matmul" in kernels


def test_rms_norm_hc_down_numerical_parity(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <ftt/arch/spacemit/fused_kernels.h>

int main() {
    using namespace ftt::k3;
    constexpr Index size = 8192, blocks = size / 32, bytes = blocks * 34, cols = 260;
    std::vector<float> x(size), normalized(size), retained(size), multiplier(size), scale(size), bias(size);
    std::vector<float> expected(cols), actual(cols);
    std::vector<Byte> weight(cols * bytes);
    for (Index i = 0; i < size; ++i) {
        x[i] = float((i * 19 + i / 32) % 73 - 36) / 32;
        multiplier[i] = float(i % 47 - 23) / 16;
        scale[i] = 1.f + float(i % 71) / 64;
        bias[i] = float(i % 13 - 6) / 128;
    }
    for (Index i = 0; i < cols * blocks; ++i) {
        const _Float16 d = 0.001f * (1 + i % 7);
        std::memcpy(weight.data() + i * 34, &d, 2);
        for (Index j = 0; j < 32; ++j) weight[i * 34 + 2 + j] = Byte((i + 11 * j) % 127 - 63);
    }
    const Tensor w(weight.data(), Type::u8, {cols, bytes}, {bytes, 1});
    const auto matrix = [](auto &data, Index width) {
        return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, width}, {width, 1});
    };
    const auto streams = [&](auto &data, bool flat) {
        if (flat) return matrix(data, size);
        return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, 4, 2048}, {8192, 2048, 1});
    };
    for (bool flat : {false, true}) {
        const auto input = streams(x, flat), norm = streams(normalized, flat);
        const auto mult = streams(multiplier, flat);
        const auto s = matrix(scale, input.width()), b = matrix(bias, input.width());
        for (bool with_bias : {false, true}) {
            if (with_bias) rms_norm_mul({input, mult, s, b}, {norm}, 1e-6f);
            else rms_norm_mul({input, mult, s}, {norm}, 1e-6f);
            quantized_matmul({matrix(normalized, size), w}, {matrix(expected, cols)}, "Q8_0", "q8_0_rne_f32");
            if (with_bias) rms_norm_mul_q8_hc_down({w, input, mult, s, b}, {matrix(actual, cols)}, 1e-6f);
            else rms_norm_mul_q8_hc_down({w, input, mult, s}, {matrix(actual, cols)}, 1e-6f);
            assert(std::any_of(expected.begin(), expected.end(), [](float v) { return v != 0.f; }));
            assert(actual == expected);
            std::fill(actual.begin(), actual.end(), 0.f);
            if (with_bias)
                rms_norm_mul_q8_hc_down({w, input, mult, s, b}, {matrix(actual, cols), streams(retained, flat)}, 1e-6f);
            else
                rms_norm_mul_q8_hc_down({w, input, mult, s}, {matrix(actual, cols), streams(retained, flat)}, 1e-6f);
            assert(actual == expected);
            assert(retained == normalized);
        }
    }
}
""")


def _typed(g, dtype, itemsize, *shape):
    edge = g.tensor(*shape)
    edge["abi"].update(scalar_dtype=dtype, scalar_itemsize=itemsize)
    return edge


def _output(g):
    return g.calls[-1]["outputs"][0]["buffers"][0]


def _super_hc_graph(g, quantized):
    g.tokens = 1
    if not quantized:
        _post(g)
        injected = _output(g)
    start = len(g.calls)
    _rms(g)
    if not quantized:
        view = _edge("injected_view", (1, 4, 2048), injected["abi"]["pool_byte_offset"],
                     physical=injected["abi"]["physical_buffer"])
        for call in g.calls[start:start + 2]:
            call["inputs"][0]["buffers"][0] = view
    norm = _output(g)
    flat = _edge("norm_flat", (1, 8192), norm["abi"]["pool_byte_offset"], physical=norm["abi"]["physical_buffer"])
    if quantized:
        down = g.call("math.block_scaled_matmul", (flat, _typed(g, "uint8", 1, 260, 8704)), g.tensor(1, 260),
                      weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    else:
        down = g.call("math.matmul", (flat, _typed(g, "bfloat16", 2, 260, 8192)), g.tensor(1, 260),
                      transpose_a=False, transpose_b=True)
    start = len(g.calls)
    _slice_silu(g)
    g.calls[start]["inputs"][0]["buffers"][0] = down
    activated, gate = _output(g), g.tensor(1, 8192)
    if quantized:
        g.call("math.block_scaled_matmul", (activated, _typed(g, "uint8", 1, 8192, 272)), gate,
               weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    else:
        g.call("math.matmul", (activated, _typed(g, "bfloat16", 2, 8192, 256)), gate,
               transpose_a=False, transpose_b=True)
    start = len(g.calls)
    _pre(g)
    g.calls[start]["inputs"][0]["buffers"][0] = gate
    g.calls[start + 1]["inputs"][0]["buffers"][0] = norm
    return activated, down, norm


def _super_moe_graph(g):
    from flagmega.codegen.cpp.platforms.spacemit.k3.fusions import QMATMUL

    g.tokens = 1
    x = g.tensor(1, 2048)
    logits = g.call("math.matmul", (x, g.tensor(256, 2048)), g.tensor(1, 256),
                    transpose_a=False, transpose_b=True)
    scores, ids = g.tensor(1, 8), _typed(g, "int64", 8, 1, 8)
    g.call("nn.staged_routing", (logits,), scores, k=8, scaling=1.25, scoring="sigmoid", normalize=True)
    g.calls[-1]["outputs"].append({"buffers": [ids]})
    gate = _typed(g, "uint8", 1, 256, 512, 1152)
    up = _typed(g, "uint8", 1, 256, 512, 1152)
    down = _typed(g, "uint8", 1, 256, 2048, 288)
    mode = {"weight_encoding": "Q4_K", "activation_quantization": "q8_1_rne_hp"}
    hidden = g.call("nn.routed_bank_gate_up", (x, ids, gate, up), g.tensor(8, 512), **mode)
    moe = g.call("nn.routed_bank_down", (hidden, ids, down, scores), g.tensor(1, 2048), **mode)
    start = len(g.calls)
    _, branch = _shared_mlp_branch(g)
    for call in g.calls[start:]:
        first = call["inputs"][0]["buffers"]
        if call["semantic_op"] in {QMATMUL, "math.matmul"} and first[0]["abi"]["active_shape_expressions"] == ("1", "2048"):
            first[0] = x
    g.calls[-1]["inputs"][0]["buffers"][0] = moe
    _post(g, branch)
    return ids, next(call for call in g.calls[start:] if call["semantic_op"] == QMATMUL)


def _super_gdn_graph(g):
    hist, state, conv_weights = g.tensor(1, 8192, 3), g.tensor(1, 32, 128, 128), g.tensor(8192, 1, 4)
    raw = g.tensor(1, 8192)
    conv = g.call("nn.gdn_convolution", (raw, hist, state, conv_weights), g.tensor(1, 8192),
                  conv_kernel_size=4, accumulation_order="current_first")
    g.calls[-1]["outputs"].extend({"buffers": [edge]} for edge in (hist, state))
    rec_inputs = (hist, state, conv, g.tensor(1, 4096), g.tensor(1, 2048),
                  g.tensor(32, 2048), g.tensor(32, 2048), g.tensor(32), g.tensor(32), g.tensor(128))
    rec = g.call("nn.gdn_recurrent_core", rec_inputs, g.tensor(1, 4096),
                 num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128,
                 qk_norm_epsilon=1e-6, epsilon=2e-6, value_head_order="tiled", output_gate="silu",
                 qk_norm_mode="l2", preprojected_gates=False)
    g.calls[-1]["outputs"].extend({"buffers": [edge]} for edge in (hist, state))
    weight = _typed(g, "uint8", 1, 2048, 4352)
    attn = g.call("math.block_scaled_matmul", (rec, weight), g.tensor(1, 2048),
                  weight_encoding="Q8_0", activation_quantization="q8_0_rne_f32")
    return conv, (raw, hist, state, conv_weights, *rec_inputs[:2], *rec_inputs[3:], weight), (hist, state, attn)


def _super_qsa_graph(g):
    x = g.tensor(1, 2048)
    raw = g.call("math.matmul", (x, _typed(g, "bfloat16", 2, 128, 2048)), g.tensor(1, 128),
                 transpose_a=False, transpose_b=True)
    slots = _edge("key_slots", (1, 1, 16), raw["abi"]["pool_byte_offset"], strides=(128, 128, 8),
                  physical=raw["abi"]["physical_buffer"])
    slots["abi"]["scalar_lane_shape"] = (8,)
    state = (g.tensor(1, 1, 2, 4, 1, 128), g.tensor(2), g.tensor(1), g.tensor(1), g.tensor(1, 1))
    g.call("nn.update_paged_attention_kv_cache", (slots, *state, g.tensor(1), g.tensor(1)), state[0],
           cache_kind="key")
    g.calls[-1]["outputs"].extend({"buffers": [edge]} for edge in state[1:])
    query = g.tensor(1, 512)
    query["abi"]["pool_byte_offset"] = raw["abi"]["pool_byte_offset"]
    g.call("math.matmul", (x, _typed(g, "bfloat16", 2, 512, 2048)), query, transpose_a=False, transpose_b=True)
    return raw, query


@pytest.mark.parametrize("kernel", [
    "moe_super_block", "mlp_hc_pre_block", "attn_hc_pre_block", "gdn_conv_recurrent_out", "qsa_bf16_pair_cached",
])
@pytest.mark.parametrize("case", ["positive", "external_read", "overlap"])
def test_sprint9_structural_match(kernel, case):
    from flagmega.codegen.cpp.platforms.spacemit.k3.fusions import fuse_calls
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _kernel

    g = _Graph()
    if kernel.endswith("_hc_pre_block"):
        private, retained, normalized = _super_hc_graph(g, kernel.startswith("attn"))
    elif kernel == "moe_super_block":
        private, shared_gate = _super_moe_graph(g)
    elif kernel == "gdn_conv_recurrent_out":
        private, inputs, outputs = _super_gdn_graph(g)
    else:
        private, _ = _super_qsa_graph(g)

    destination = _output(g)
    anchor = g.calls[-1]["call"]
    if case == "external_read":
        g.call("math.sigmoid", (private,), g.tensor(*map(int, private["abi"]["active_shape_expressions"])))
    if case == "overlap":
        if kernel == "moe_super_block":
            other = shared_gate["inputs"][0]["buffers"][0]
        elif kernel.endswith("_hc_pre_block"):
            other = retained
        elif kernel == "gdn_conv_recurrent_out":
            other = inputs[0]
        else:
            other = g.calls[0]["inputs"][0]["buffers"][0]
        destination["abi"]["pool_byte_offset"] = other["abi"]["pool_byte_offset"]

    abi = g.binding()["call_abi"]
    calls = {call["call"]: call for call in g.calls}
    fused = fuse_calls(abi["events"], calls, g.binding(), _kernel)
    statement = fused.get(anchor, {})
    assert (statement.get("kernel") == kernel) == (case == "positive")
    if case == "positive":
        assert sum(s["kernel"] == kernel for s in _statements(g)) == 1
        if kernel == "gdn_conv_recurrent_out":
            assert statement["operands"] == (inputs, outputs)
            assert statement["attributes"] == [*(_kernel(g.calls[0])["attributes"]), *(_kernel(g.calls[1])["attributes"])]
        if kernel.endswith("_hc_pre_block"):
            actual_outputs = statement["operands"][1]
            assert actual_outputs[1] is retained
            assert all(edge is not normalized for edge in actual_outputs)


def test_sprint9_moe_rejects_partial_in_place_stream_overlap():
    g = _Graph()
    _super_moe_graph(g)
    _output(g)["abi"]["pool_byte_offset"] += 4
    assert all(s["kernel"] != "moe_super_block" for s in _statements(g))


def test_sprint9_attn_hc_block_retains_externally_read_normalized_view():
    g = _Graph()
    _, _, norm = _super_hc_graph(g, True)
    g.call("math.sigmoid", (norm,), g.tensor(1, 4, 2048))
    statement = _statements(g)[-2]
    assert statement["kernel"] == "attn_hc_pre_block"
    assert "{1LL, 4LL, 2048LL}" in statement["values"][1]


def test_sprint9_gdn_rejects_intervening_state_access():
    g = _Graph()
    _, _, (_, state, _) = _super_gdn_graph(g)
    g.call("math.sigmoid", (state,), g.tensor(1, 32, 128, 128))
    g.calls.insert(1, g.calls.pop())
    assert all(s["kernel"] != "gdn_conv_recurrent_out" for s in _statements(g))


def test_super_blocks_match_separate_ops_bitwise_on_host(tmp_path):
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/attention.h>
#include <ftt/arch/spacemit/runtime.h>
using namespace ftt::k3;
using Data = std::vector<float>;

Data values(Index count, int seed) {
    Data result(count);
    for (Index i = 0; i < count; ++i) result[i] = float((i * 37 + seed * 53 + i / 32) % 127 - 63) / 128;
    return result;
}
Tensor row(Data &data) {
    const Index width = data.size();
    return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, width}, {width, 1});
}
void exact(const Data &actual, const Data &expected) {
    assert(actual.size() == expected.size());
    assert(std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }));
    assert(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0);
}

struct Weight {
    std::vector<Byte> bytes;
    Index cols, stride;
    std::vector<Q8PanelV2> panels;
    Type type;
    Weight(Index n, Index k, bool quantized) : bytes(n * (quantized ? k / 32 * 34 : k * 2)),
        cols(n), stride(quantized ? k / 32 * 34 : k), type(quantized ? Type::u8 : Type::bf16) {
        if (quantized) {
            for (Index i = 0; i < n * k / 32; ++i) {
                const _Float16 d = .001f * (1 + i % 5);
                auto *block = bytes.data() + i * 34;
                std::memcpy(block, &d, 2);
                for (Index j = 0; j < 32; ++j) block[2 + j] = Byte((i * 7 + j * 13) % 57 - 28);
            }
        } else {
            auto data = values(n * k, 21);
            for (Index i = 0; i < n * k; ++i) {
                const auto value = ftt::to_bfloat16(data[i]);
                std::memcpy(bytes.data() + i * 2, &value, 2);
            }
        }
    }
    void compact() {
        const Index blocks = stride / 32, tiles = (cols + 31) / 32;
        panels.resize(tiles * blocks);
        const auto *weights = reinterpret_cast<const std::uint16_t *>(bytes.data());
        for (Index tile = 0; tile < tiles; ++tile)
            assert(pack_dense_q8_tile(panels.data() + tile * blocks, weights + tile * 32 * stride, stride,
                                      int(std::min<Index>(32, cols - tile * 32))));
    }
    Tensor tensor() {
        return Tensor(bytes.data(), type, {cols, stride}, {stride, 1},
                      panels.empty() ? nullptr : static_cast<const Byte *>(tag_dense_q8_panel(panels.data())));
    }
    Tensor q8_tensor() {
        return Tensor(nullptr, Type::u8, {cols, stride / 32 * 34}, {stride / 32 * 34, 1}, reinterpret_cast<const Byte *>(panels.data()));
    }
};

void moe(bool compact) {
    constexpr Index width = 2048, hidden = 512, routes = 8, experts = 256;
    auto activation = values(width, 1), router = Data(experts * width, 0.f);
    auto shared_gate = values(width, 3), control = values(4, 4), one = Data{.75f}, two = values(4, 6);
    auto streams = values(4 * width, 7), expected = streams, actual = streams;
    Weight g(hidden, width, true), u(hidden, width, true), d(width, hidden, true);
    const auto bank = [](Index k, Index n) {
        const Index stride = k / 256 * 144;
        std::vector<Byte> data(routes * n * stride);
        for (Index at = 0; at < Index(data.size()); at += 144) {
            const _Float16 scale = .002f;
            std::memcpy(data.data() + at, &scale, 2);
            std::memcpy(data.data() + at + 2, &scale, 2);
            for (Index j = 4; j < 16; ++j) data[at + j] = 1 + (at / 144 + j) % 15;
            for (Index j = 16; j < 144; ++j) data[at + j] = Byte(at / 144 + 13 * j);
        }
        return data;
    };
    auto gate_bank = bank(width, hidden), up_bank = bank(width, hidden), down_bank = bank(hidden, width);
    const auto q4_tensor = [](auto &data, Index k, Index n) {
        const Index stride = k / 256 * 144;
        return Tensor(data.data(), Type::u8, {routes, n, stride}, {n * stride, stride, 1});
    };
    const auto bg = q4_tensor(gate_bank, width, hidden), bu = q4_tensor(up_bank, width, hidden);
    const auto bd = q4_tensor(down_bank, hidden, width);
    std::vector<Q8PanelV2> panels(experts / 32 * (width / 32));
    auto *raw_router = reinterpret_cast<Byte *>(router.data());
    const Tensor router_weight(raw_router, Type::f32, {experts, width}, {width, 1},
                               compact ? static_cast<const Byte *>(tag_dense_q8_panel(panels.data())) : nullptr);
    const Tensor packed_router(nullptr, Type::u8, {experts, width / 32 * 34}, {width / 32 * 34, 1}, reinterpret_cast<const Byte *>(panels.data()));
    Data logits(experts);
    const auto x = row(activation), alpha = row(shared_gate), beta = row(control), s1 = row(one), s2 = row(two);
    const Tensor nil;
    Data scores(routes), routed(width);
    std::array<Index, routes> id_data;
    const Tensor ids(reinterpret_cast<Byte *>(id_data.data()), Type::i64, {1, routes}, {routes, 1});
    for (bool wide_ids : {true, false}) {
        if (!wide_ids) {
            // Select the same experts in reverse order, with a gap at the cutoff.
            for (Index i = 0; i < routes; ++i) router[i * width] = float(i + 1) / activation[0];
        }
        if (compact) {
            for (Index tile = 0; tile < experts / 32; ++tile)
                assert(pack_dense_q8_tile(panels.data() + tile * (width / 32),
                                          router.data() + tile * 32 * width, width, 32));
        }
        for (auto scoring : {"softmax", "sigmoid"}) {
            expected = actual = streams;
            if (compact) {
                quantized_matmul({x, packed_router}, {row(logits)}, "Q8_0", "q8_0_rne_f32");
                route_row(row(logits), row(scores), ids, 0, routes, 1.25f, scoring, true);
            } else {
                router_logits_top_k({x, router_weight}, {row(scores), ids}, routes, 1.25f, scoring, true);
            }
            for (Index i = 0; i < routes; ++i) assert(id_data[i] == (wide_ids ? i : routes - 1 - i));
            routed_moe_mlp({x, ids, bg, bu, bd, row(scores)}, {row(routed)}, "Q4_K", "q8_1_rne_hp");
            assert(std::any_of(routed.begin(), routed.end(), [](float x) { return x != 0.f; }));
            const auto ref = row(expected), dest = row(actual);
            shared_moe_mlp_add_inject({x, g.tensor(), nil, u.tensor(), nil, d.tensor(), row(routed), alpha, ref, beta, s1, s2},
                                     {ref}, "Q8_0", "q8_0_rne_f32");
            moe_super_block({x, router_weight, bg, bu, bd, g.tensor(), u.tensor(), d.tensor(), alpha, dest, beta, s1, s2},
                            {dest}, routes, 1.25f, scoring, true, wide_ids);
            exact(actual, expected);
        }
    }
}

void hc(bool quantized, bool compact = false) {
    constexpr Index width = 2048, n = 8192;
    auto source = values(n, 8), branch = values(width, 9), control = values(4, 10);
    auto scale = values(width, 11), bias = values(width, 12), mult = values(n, 13);
    auto one = Data{.75f}, two = values(4, 14), slice_scale = values(256, 15);
    Data expected(width), actual(width), norm(n), retained(n), expected_down(260), actual_down(260), up_input(256);
    Data expected_streams(source), actual_streams(source);
    constexpr float epsilon = 1e-6f;
    Weight dw(260, n, quantized), uw(n, 256, quantized);
    if (compact) {
        dw.compact();
        uw.compact();
    }
    const auto as_streams = [](Data &data) {
        return Tensor(reinterpret_cast<Byte *>(data.data()), Type::f32, {1, 4, width}, {n, width, 1});
    };
    const auto multiplier = as_streams(mult), affine = row(scale), b = row(bias), s = row(slice_scale);
    const auto ref = row(expected_streams), dest = row(actual_streams);
    const Tensor crop(reinterpret_cast<Byte *>(expected_down.data()), Type::f32, {1, 256}, {260, 1});
    const auto tail = [](Data &data) {
        return Tensor(reinterpret_cast<Byte *>(data.data() + 256), Type::f32, {1, 4}, {260, 1});
    };
    if (quantized) {
        rms_norm_mul({as_streams(source), multiplier, affine, b}, {as_streams(norm)}, epsilon);
        quantized_matmul({row(norm), dw.tensor()}, {row(expected_down)}, "Q8_0", "q8_0_rne_f32");
        slice_scale_silu({crop, s}, {row(up_input)});
        hc_up_pre_mix_q8({as_streams(norm), row(up_input), uw.tensor(), row(one)}, {row(expected)}, false);
        attn_hc_pre_block({dw.tensor(), uw.tensor(), s, row(one), as_streams(source), multiplier, affine, b},
                          {row(actual), row(actual_down), as_streams(retained)}, epsilon, true);
        exact(retained, norm);
        exact(actual, expected);
        exact(actual_down, expected_down);
        std::fill(actual.begin(), actual.end(), std::numeric_limits<float>::quiet_NaN());
        std::fill(actual_down.begin(), actual_down.end(), std::numeric_limits<float>::quiet_NaN());
        attn_hc_pre_block({dw.tensor(), uw.tensor(), s, row(one), as_streams(source), multiplier, affine, b},
                          {row(actual), row(actual_down)}, epsilon, true);
    } else {
        // The old injection tail can share all four addresses with the new tail.
        std::copy(control.begin(), control.end(), actual_down.begin() + 256);
        hc_post_inject_rms_norm({ref, row(branch), row(control), row(one), row(two), multiplier, affine, b},
                                {ref, as_streams(norm)}, epsilon);
        if (compact) quantized_matmul({row(norm), dw.q8_tensor()}, {row(expected_down)}, "Q8_0", "q8_0_rne_f32");
        else matmul({row(norm), dw.tensor()}, {row(expected_down)}, false, true);
        slice_scale_silu({crop, s}, {row(up_input)});
        if (compact) hc_up_pre_mix_q8({as_streams(norm), row(up_input), uw.q8_tensor()}, {row(expected)}, false);
        else hc_up_pre_mix_bf16({as_streams(norm), row(up_input), uw.tensor()}, {row(expected)}, false);
        mlp_hc_pre_block({dw.tensor(), uw.tensor(), s, dest, row(branch), tail(actual_down),
                         row(one), row(two), multiplier, affine, b}, {row(actual), row(actual_down), dest}, epsilon, false);
        exact(actual_streams, expected_streams);
    }
    exact(actual, expected);
    exact(actual_down, expected_down);
}

void qsa(bool compact) {
    auto x = values(2048, 16);
    Data shared(512), expected(512), key(128);
    Weight key_weight(128, 2048, false), query_weight(512, 2048, false);
    if (compact) {
        key_weight.compact();
        query_weight.compact();
    }
    const auto project = [&](Weight &weight, Data &out) {
        if (compact) quantized_matmul({row(x), weight.q8_tensor()}, {row(out)}, "Q8_0", "q8_0_rne_f32");
        else matmul({row(x), weight.tensor()}, {row(out)}, false, true);
    };
    struct State {
        std::array<ftt::bfloat16_t, 2 * 4 * 128> cache{};
        std::array<int, 2> starts{-1, -1};
        int length = 1, mapping = -1, blocks = 0;
        Tensor kv() {
            return Tensor(reinterpret_cast<Byte *>(cache.data()), Type::bf16,
                          {1, 1, 2, 4, 1, 128}, {1024, 1024, 512, 128, 128, 1});
        }
        Tensor ints(int *p, Index count) { return Tensor(reinterpret_cast<Byte *>(p), Type::i32, {count}, {1}); }
        Tensor start() { return ints(starts.data(), 2); }
        Tensor len() { return ints(&length, 1); }
        Tensor map() { return ints(&mapping, 1); }
        Tensor block() { return ints(&blocks, 1); }
    };
    for (int advance : {0, 1}) {
        State reference, actual, serial;
        const auto layer = Tensor::scalar(0), step = Tensor::scalar(advance);
        const Tensor slots(reinterpret_cast<Byte *>(key.data()), Type::f32, {1, 1, 128}, {128, 128, 1});
        project(key_weight, key);
        cache_update({slots, reference.kv(), reference.start(), reference.len(), reference.map(), reference.block(),
                      layer, step}, {reference.kv(), reference.start(), reference.len(), reference.map(),
                                    reference.block()}, "key");
        project(query_weight, expected);
        qsa_bf16_pair_cached({row(x), key_weight.tensor(), query_weight.tensor(), actual.kv(), actual.start(),
                             actual.len(), actual.map(), actual.block(), layer, step},
                            {row(shared), actual.kv(), actual.start(), actual.len(), actual.map(), actual.block()}, "key");
        qsa_cache_key_row(row(key), {row(x), key_weight.tensor(), query_weight.tensor(), serial.kv(), serial.start(),
                                   serial.len(), serial.map(), serial.block(), layer, step},
                          {row(shared), serial.kv(), serial.start(), serial.len(), serial.map(), serial.block()});
        exact(shared, expected);
        for (const auto *state : {&actual, &serial}) {
            assert(state->starts == reference.starts && state->length == reference.length &&
                   state->mapping == reference.mapping && state->blocks == reference.blocks);
            assert(std::memcmp(state->cache.data(), reference.cache.data(), sizeof(state->cache)) == 0);
        }
    }
}

int main() {
    moe(false);
    moe(true);
    hc(false);
    hc(false, true);
    hc(true);
    qsa(false);
    qsa(true);
}
""")


@pytest.mark.parametrize("quantized", [False, True])
def test_sprint9_hc_package_preserves_affine_splat_proofs(quantized):
    from flagmega.codegen.cpp.platforms.spacemit.k3.package import _function

    g = _Graph()
    _super_hc_graph(g, quantized)
    norm = next(call for call in g.calls if call["semantic_op"] == "nn.norm_apply")
    scale, bias = [item["buffers"][0] for item in norm["inputs"][2:4]]
    binding = g.binding()
    binding["pools"] = [{"name": "readonly", "storage": "rdata"}]
    for edge in (scale, bias):
        edge["runtime_argument"] = "readonly"
        edge["abi"]["storage"] = "rdata"
    facts = {scale["abi"]["physical_buffer"]: "float(1.0)",
             bias["abi"]["physical_buffer"]: "float(0.0)"}
    function = _function("main", {"main": binding}, {}, readonly_splats=facts)
    assert function["statements"][-1]["values"][-2:] == ["true", "true"]


def test_dense_q8_panel_tag(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <ftt/arch/spacemit/panels.h>

int main() {
    using namespace ftt::k3;
    Q8PanelV2 packed{};
    dense::BF16Ime2Panel descriptor{};
    assert(unwrap_dense_q8_panel(tag_dense_q8_panel(&packed)) == &packed);
    assert(!unwrap_dense_q8_panel(&packed));
    assert(!unwrap_dense_q8_panel(nullptr));
    assert(!unwrap_dense_q8_panel(dense::tag_bf16_ime2(&descriptor)));
}
""")


def test_dense_q8_packed_rdata_and_prefill(tmp_path, monkeypatch):
    """Compile-time opt-in dense Q8 packing matches Q8_0 on decode and BF16 on prefill."""
    import numpy as np

    from flagmega.dialects.hardware.spacemit.k3.ops.pack_panel import (
        dense_q8_panel_enabled,
        pack_dense_q8,
        pack_q8_v2,
        q8_hc_down_tail_bytes,
    )

    for switch, enc, cols, width in (
        ("FLAGMEGA_K3_Q8_BF16_PANELS", "BF16", 260, 8192),
        ("FLAGMEGA_K3_Q8_BF16_PANELS", "BF16", 8192, 256),
        ("FLAGMEGA_K3_Q8_BF16_PANELS", "BF16", 128, 2048),
        ("FLAGMEGA_K3_Q8_BF16_PANELS", "BF16", 512, 2048),
        ("FLAGMEGA_K3_Q8_ROUTER_PANEL", "F32", 256, 2048),
    ):
        monkeypatch.delenv(switch, raising=False)
        assert not dense_q8_panel_enabled(enc, cols, width)
        monkeypatch.setenv(switch, "1")
        assert dense_q8_panel_enabled(enc, cols, width)

        blocks = width // 32
        c = np.arange(cols, dtype=np.int32)[:, None, None]
        b = np.arange(blocks, dtype=np.int32)[None, :, None]
        j = np.arange(32, dtype=np.int32)[None, None, :]
        step = (0.0078125 * (1 << ((c + b) % 3))).astype(np.float32)
        q = np.where(j == 0, 127, (c + b + j * 3) % 43 - 21)
        val = np.where(j == 1, 2.5, np.where(j == 2, -3.5, q.astype(np.float32)))
        expected_q = np.where(j == 1, 2, np.where(j == 2, -4, q)).astype(np.int8)
        f32 = (step * val).reshape(cols, width).astype(np.float32)
        if enc == "BF16":
            raw = (f32.view(np.uint32) >> 16).astype(np.uint16)
        else:
            raw = f32
        canonical = np.empty((cols, blocks, 34), dtype=np.uint8)
        canonical[..., 0:2] = step.astype(np.float16).view(np.uint8).reshape(cols, blocks, 2)
        canonical[..., 2:34] = expected_q.view(np.uint8)
        packed, has_tail = pack_dense_q8(raw, enc, cols, width)
        expected_packed, expected_tail = pack_q8_v2(canonical, cols, blocks)
        assert has_tail == expected_tail == bool(q8_hc_down_tail_bytes(cols, blocks))
        assert np.array_equal(packed, expected_packed)


def test_a100_cluster_copy_ring_reuses_turns(tmp_path):
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/tcm_copy.h>
using namespace ftt::k3;

int main() {
    ftt::arch::A100Team team;
    std::array<std::thread, ftt::arch::a100_workers> threads;
    std::array<std::atomic<int>, ftt::arch::a100_workers / 2> active{};
    for (int id = 0; id < ftt::arch::a100_workers; ++id) {
        threads[id] = std::thread([&, id] {
            ftt::arch::A100TeamWorker worker{&team, nullptr, id};
            ftt::arch::A100TeamScope scope(&worker);
            for (int step = 0; step < 100; ++step) {
                ClusterCopyRing ring(true, true);
                ring.set_unstageable(id, step % 2 && id == 4);
                for (int burst = 0; burst <= id % 3; ++burst) {
                    ring.burst(id, [&] {
                        assert(active[id / 2].fetch_add(1) == 0);
                        std::this_thread::yield();
                        assert(active[id / 2].fetch_sub(1) == 1);
                    });
                }
                worker.barrier();
                assert(ring.unstageable() == (step % 2 != 0));
            }
        });
    }
    for (auto &thread : threads) thread.join();
}
""")


def test_q4_prepacked_dot2_matches_single_tiles_on_k3(tmp_path):
    model = Path("/proc/device-tree/model")
    if platform.machine() != "riscv64" or not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("A100 IME2 hardware required")
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/arch/spacemit/kernels.h>
using namespace ftt::k3;

int main() {
    constexpr int blocks = 8;
    alignas(64) Q4PanelV2 weights[2 * blocks];
    alignas(64) ActivationBlock input[blocks * 8];
    for (int b = 0; b < 2 * blocks; ++b) {
        auto &w = weights[b];
        for (int n = 0; n < 32; ++n) {
            w.d[n] = static_cast<_Float16>(.00390625f * (1 + (b + n) % 7));
            w.dmin[n] = static_cast<_Float16>(.001953125f * (1 + (2 * b + n) % 5));
            for (int g = 0; g < 8; ++g) {
                w.scale[g][n] = (b + n + 3 * g) % 64;
                w.min[g][n] = (3 * b + 5 * n + g) % 64;
                for (int k = 0; k < 16; ++k) w.qs[g][n][k] = Byte(b + 13 * n + 5 * g + 7 * k);
            }
        }
    }
    for (int g = 0; g < blocks * 8; ++g) {
        input[g].scale = .015625f * (1 + g % 7);
        input[g].sum = 0;
        for (int j = 0; j < 32; ++j) {
            input[g].qs[j] = (g * 13 + j * 7) % 255 - 127;
            input[g].sum += input[g].qs[j];
        }
    }
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto dispatch = [&](int first, int end, spert::Context *ctx) {
        if (first == end) return;
        const auto shared = ctx->shared_buffer();
        assert(shared.data && shared.size >= sizeof(weights) + blocks * 8 * sizeof(PackedQ4Act));
        auto *w = static_cast<Q4PanelV2 *>(shared.data);
        auto *pa = reinterpret_cast<PackedQ4Act *>(w + 2 * blocks);
        memcpy_tcm_u4(w, weights, sizeof(weights));
        pack_q4_act_tcm(input, pa, blocks * 8);
        for (int count : {0, 1, 2, blocks}) {
            float actual[64], expected[64];
            q4_ime2_dot_tcm_prepacked(w, pa, count, expected);
            q4_ime2_dot_tcm_prepacked(w + blocks, pa, count, expected + 32);
            q4_ime2_dot2_tcm_prepacked(w, w + blocks, pa, count, actual, actual + 32);
            assert(std::memcmp(actual, expected, sizeof(actual)) == 0);
        }
    };
    auto work = ftt::arch::launch_a100(*stream, 0, 1, dispatch, ftt::arch::resident_dispatch);
    assert(work.valid() && work.sync() == spert::Status::Ok);
}
""", native_k3=True)
