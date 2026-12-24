// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "ftt/arch/spacemit/runtime.h"

#include <chrono>
#include <fstream>
#include <numeric>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace dense = ftt::k3::dense;
using Clock = std::chrono::steady_clock;

struct Shape {
    std::string_view name;
    int k, n;
    bool bf16;
};

constexpr Shape cases[] = {
    {"q4_hc_down", 8192, 260, true},
    {"q4_hc_up", 256, 8192, true},
    {"final_hc_down", 8192, 256, true},
    {"index_query", 2048, 512, true},
    {"raw_key", 2048, 128, true},
    {"router", 2048, 256, false},
    {"shared_expert_gate", 2048, 1, false},
    {"tail19", 259, 19, true},
    {"weight_range", 8192, 260, true},
    {"activation_range", 8192, 260, true},
    {"activation_nonfinite", 8192, 260, true},
    {"activation_tiny", 8192, 260, true},
};

[[gnu::noinline]] float reference(const float *x, const float *w, int k) {
    double sum = 0;
    for (int i = 0; i < k; ++i) sum += double(x[i]) * w[i];
    return float(sum);
}

struct Parity {
    double max_abs = 0, cosine = 0, rel_l2 = 0;
    int top8_mismatches = 0;
    bool finite_match = true;

    bool pass(bool relaxed) const {
        return finite_match && top8_mismatches == 0 &&
               (relaxed ? rel_l2 <= 1e-3 && cosine >= .99999 : max_abs <= 1e-4 && cosine >= .999999);
    }
};

auto top8(const float *values, int n, std::vector<int> &order) {
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) {
        return values[a] == values[b] ? a < b : values[a] > values[b];
    });
    std::array<int, 8> result;
    std::copy_n(order.begin(), 8, result.begin());
    return result;
}

Parity compare(const std::vector<float> &out, const std::vector<float> &ref, int route_width) {
    Parity result;
    double dot = 0, got_sq = 0, ref_sq = 0, error_sq = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double got = out[i], want = ref[i];
        if (!std::isfinite(got) || !std::isfinite(want)) {
            result.finite_match &= (std::isnan(got) && std::isnan(want)) || got == want;
            continue;
        }
        const double error = got - want;
        result.max_abs = std::max(result.max_abs, std::abs(error));
        dot += want * got;
        got_sq += got * got;
        ref_sq += want * want;
        error_sq += error * error;
    }
    result.cosine = ref_sq == 0 && got_sq == 0 ? 1.0 : dot / std::sqrt(ref_sq * got_sq);
    result.rel_l2 = ref_sq == 0 ? std::sqrt(error_sq) : std::sqrt(error_sq / ref_sq);
    if (route_width) {
        std::vector<int> order(route_width);
        for (std::size_t i = 0; i < out.size(); i += route_width)
            result.top8_mismatches += top8(out.data() + i, route_width, order) !=
                                      top8(ref.data() + i, route_width, order);
    }
    return result;
}

inline constexpr std::size_t cold_bytes = 64 * 1024 * 1024;

int copies_for(std::size_t bytes, bool cold) {
    return cold ? int((cold_bytes + bytes - 1) / bytes) : 1;
}

// Match the pinned K3 benchmark's panel placement and hugepage advice.
template<class T>
class PanelBuffer {
public:
    explicit PanelBuffer(std::size_t count) {
        constexpr std::size_t page = 2 * 1024 * 1024;
        const std::size_t bytes = count * sizeof(T);
        if (bytes >= page) {
            mapping_ = std::make_unique<ftt::k3::Region>(bytes + page);
            const auto base = reinterpret_cast<std::uintptr_t>(mapping_->data());
            data_ = reinterpret_cast<T *>((base + page - 1) & ~(page - 1));
#if defined(MADV_HUGEPAGE)
            madvise(data_, bytes, MADV_HUGEPAGE);
#endif
        } else {
            storage_ = std::make_unique_for_overwrite<T[]>(count);
            data_ = storage_.get();
        }
    }

    T *data() const { return data_; }
    T &operator[](std::size_t index) const { return data_[index]; }

private:
    std::unique_ptr<ftt::k3::Region> mapping_;
    std::unique_ptr<T[]> storage_;
    T *data_;
};

template<class Kernel>
bool report(const Shape &shape, int m, int runs, std::string_view mode, bool cold,
            bool prepared, int host_rows, std::size_t outputs, std::size_t working_set,
            const Parity &parity, Kernel invoke, double scan_max_abs = 0) {
    const bool pass = parity.pass(mode == "single") && scan_max_abs <= 1e-6;
    const int iterations = shape.name.starts_with("q8_") || shape.name == "q4_qkv"
        ? (m == 1 ? 15 : 3) : 15;
    std::cout << std::setprecision(12) << "{\"case\":\"" << shape.name
              << "\",\"k\":" << shape.k << ",\"n\":" << shape.n << ",\"m\":" << m
              << ",\"mode\":\"" << mode << "\",\"cache\":\"" << (cold ? "cold" : "warm")
              << "\",\"ime2_prepared\":" << prepared << ",\"host_rows\":" << host_rows
              << ",\"checked_outputs\":" << outputs << ",\"working_set_bytes\":" << working_set
              << ",\"max_abs\":" << parity.max_abs << ",\"cosine\":" << parity.cosine
              << ",\"rel_l2\":" << parity.rel_l2 << ",\"finite_match\":" << parity.finite_match
              << ",\"top8_mismatches\":" << parity.top8_mismatches
              << ",\"scan_max_abs\":" << scan_max_abs
              << ",\"numerics_pass\":" << pass << ",\"iterations_per_run\":" << iterations << ",\"runs\":[";
    if (pass && runs) {
        int iteration = 0;
        for (int r = 0; r < runs; ++r) {
            for (int i = 0; i < 3; ++i) invoke(++iteration);
            std::array<double, 15> timings;
            for (int i = 0; i < iterations; ++i) {
                const auto start = Clock::now();
                invoke(++iteration);
                timings[i] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
            std::sort(timings.begin(), timings.begin() + iterations);
            if (r) std::cout << ',';
            std::cout << timings[iterations / 2];
        }
    }
    std::cout << "]}\n";
    return pass;
}

template<class Weight>
bool measure(const Shape &shape, int m, int runs, dense::Prefill precision,
             bool use_tcm, std::string_view mode, int host_rows, bool cold, const char *router_weights) {
    const auto [name, k, n, bf16] = shape;
    std::vector<float> x(std::size_t(m) * k), ref_w(std::size_t(n) * k), y(std::size_t(m) * n);
    std::vector<Weight> w(ref_w.size());
    std::mt19937 random(20261222);
    auto varied = [&] { return (float(random() >> 8) * 0x1p-23f - 1.f); };
    for (auto &value : x) value = varied() * 0.6f;
    if (name == "router" && router_weights) {
        std::ifstream input(router_weights, std::ios::binary);
        if (!input.read(reinterpret_cast<char *>(ref_w.data()), ref_w.size() * sizeof(float)))
            throw std::runtime_error("short router weight file");
    }
    const float weight_scale = 0.75f / std::sqrt(float(k));
    for (std::size_t i = 0; i < w.size(); ++i) {
        const float value = varied() * weight_scale;
        if constexpr (std::is_same_v<Weight, std::uint16_t>) {
            // Round to BF16 the same way as the compiler's packed source.
            const auto bits = std::bit_cast<std::uint32_t>(value);
            w[i] = std::uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
            ref_w[i] = dense::expand(w[i]);
        } else {
            w[i] = ref_w[i] = name == "router" && router_weights ? ref_w[i] : value;
        }
    }

    if constexpr (std::is_same_v<Weight, std::uint16_t>) {
        if (name == "weight_range") {
            // BF16 values below the least F16 subnormal and beyond F16 max.
            w[0] = 0x0001;
            w[1] = 0x4780;
            for (int row = 0; row < m; ++row) x[std::size_t(row) * k + 1] = 0x1p-16f;
            ref_w[0] = dense::expand(w[0]);
            ref_w[1] = dense::expand(w[1]);
        }
    }
    if (name.starts_with("activation_")) {
        x[0] = name == "activation_range" ? 65536.f :
               name == "activation_tiny" ? std::numeric_limits<float>::denorm_min() : std::numeric_limits<float>::infinity();
        if (name == "activation_nonfinite") x[std::size_t(k)] = std::numeric_limits<float>::quiet_NaN();
        w[0] = Weight{};
        ref_w[0] = 0.f;
        for (int j = 1; j < n; ++j) {
            w[j * k] = Weight{};
            ref_w[j * k] = 0.f;
        }
    }
    using namespace ftt::k3;
    std::vector<float> ref(y.size());
    ftt::arch::parallel_for(m, [&](Index row) {
        for (int col = 0; col < n; ++col)
            ref[std::size_t(row) * n + col] = reference(x.data() + std::size_t(row) * k,
                                                       ref_w.data() + std::size_t(col) * k, k);
    });
    std::size_t panel_bytes = dense::bf16_panel_bytes(k, n);
    if constexpr (std::is_same_v<Weight, float>) {
#if defined(FLAGMEGA_BENCH_BASELINE)
        panel_bytes = w.size() * sizeof(Weight);
#else
        panel_bytes = dense::f32_panel_bytes(k, n);
#endif
    }
    std::vector<Weight> packed((panel_bytes + sizeof(Weight) - 1) / sizeof(Weight));
    constexpr int tile_width = dense::DensePanel<Weight>::width;
    for (int col = 0; col < n; col += tile_width)
        dense::pack_dense(packed.data() + std::size_t(col) * k, w.data() + std::size_t(col) * k, k,
                          std::min(tile_width, n - col));
    float scale = 0;
    if constexpr (std::is_same_v<Weight, std::uint16_t>) {
        if (panel_bytes > w.size() * sizeof(Weight)) {
            scale = dense::ime2_weight_scale(w.data(), w.size());
            const float output_scale = scale ? 1.f / scale : 0.f;
            std::memcpy(packed.data() + 2 * w.size(), &output_scale, sizeof(output_scale));
            auto *extra = reinterpret_cast<_Float16 *>(packed.data() + w.size());
            if (scale) {
                for (int col = 0; col < n; col += dense::ime_cols)
                    dense::pack_ime2(extra + std::size_t(col) * k, w.data() + std::size_t(col) * k, k,
                                     std::min(dense::ime_cols, n - col), scale);
            }
        }
    }
#if !defined(FLAGMEGA_BENCH_BASELINE)
    if constexpr (std::is_same_v<Weight, float>) {
        if (dense::router_shape(k, n)) {
            scale = dense::ime2_weight_scale(w.data(), w.size());
            const float output_scale = scale ? 1.f / scale : 0.f;
            auto *hi = reinterpret_cast<_Float16 *>(packed.data() + w.size());
            auto *lo = hi + w.size();
            std::memcpy(lo + w.size(), &output_scale, sizeof(output_scale));
            if (scale) {
                for (int col = 0; col < n; col += dense::ime_cols) {
                    const auto offset = std::size_t(col) * k;
                    dense::pack_ime2<false>(hi + offset, w.data() + offset, k, dense::ime_cols, scale);
                    dense::pack_ime2<true>(lo + offset, w.data() + offset, k, dense::ime_cols, scale);
                }
            }
        }
    }
#endif
    constexpr auto type = std::is_same_v<Weight, float> ? Type::f32 : Type::bf16;
    const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {m, k}, {k, 1});
    const Tensor output(reinterpret_cast<Byte *>(y.data()), Type::f32, {m, n}, {n, 1});
    const bool use_raw = n == 1 || (mode == "runtime" && bf16 && m == 1 && dense::hc_shape(k, n));
    const auto weight_count = use_raw ? w.size() : packed.size();
    const auto active_bytes = weight_count * sizeof(Weight);
    const int copies = runs ? copies_for(active_bytes, cold) : 1;
    PanelBuffer<Weight> rotation(weight_count * copies);
    const auto &active = use_raw ? w : packed;
    for (int i = 0; i < copies; ++i)
        std::copy(active.begin(), active.end(), rotation.data() + i * weight_count);
    std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());
    const auto invoke = [&](int iteration) {
        auto *weights_at = rotation.data() + iteration % copies * weight_count;
        auto *raw = use_raw ? weights_at : w.data();
        const auto *panel = use_raw ? packed.data() : weights_at;
        if (mode == "runtime") {
            const Tensor weights(reinterpret_cast<Byte *>(raw), type, {n, k}, {k, 1},
                                 n == 1 ? nullptr : reinterpret_cast<const Byte *>(panel));
            matmul({input, weights}, {output}, false, true);
            return;
        }
        const dense::DensePanel<Weight> weights{panel, k, n};
#if !defined(FLAGMEGA_BENCH_BASELINE)
        if (mode == "ime2") {
            if (!dense::ime2_prefill<true>(weights, dense::ime2_weights(weights), x.data(), y.data(),
                                          m, host_rows, use_tcm))
                throw std::runtime_error("forced dual-F16 IME2 path unavailable");
            return;
        }
#endif
        dense::linear(weights, x.data(), y.data(), m, precision, host_rows, use_tcm);
    };
    invoke(0);
    auto parity = compare(y, ref, name == "router" ? n : 0);
    double scan_max_abs = 0;
    if (m == 16 && mode == "runtime") {
        std::vector<float> scan(y.size());
        const Tensor weights(reinterpret_cast<Byte *>(w.data()), type, {n, k}, {k, 1},
                             reinterpret_cast<const Byte *>(packed.data()));
        for (int row = 0; row < m; ++row) {
            const Tensor token(reinterpret_cast<Byte *>(x.data() + std::size_t(row) * k), Type::f32, {1, k}, {k, 1});
            const Tensor out(reinterpret_cast<Byte *>(scan.data() + std::size_t(row) * n), Type::f32, {1, n}, {n, 1});
            matmul({token, weights}, {out}, false, true);
        }
        const auto scan_parity = compare(y, scan, 0);
        scan_max_abs = scan_parity.max_abs;
        parity.finite_match &= scan_parity.finite_match;
    }
    return report(shape, m, runs, mode, cold, scale != 0, mode == "runtime" ? -1 : host_rows, ref.size(),
                  copies * active_bytes, parity, invoke, scan_max_abs);
}


using namespace ftt::k3;
using ftt::arch::parallel_for;

Tensor matrix(std::vector<float> &values, Index rows, Index cols) {
    return Tensor(reinterpret_cast<Byte *>(values.data()), Type::f32, {rows, cols}, {cols, 1});
}

float sample(std::mt19937 &random) {
    return float(random() >> 8) * 0x1p-23f - 1.f;
}

bool measure_q8(const Shape &shape, int m, int runs, bool cold) {
    const auto [name, k, n, unused] = shape;
    const Index blocks = k / 32, stride = blocks * 34, tiles = (n + q8_panel_n - 1) / q8_panel_n;
    const auto panel_count = tiles * blocks;
    const int copies = runs ? copies_for(panel_count * sizeof(Q8PanelV2), cold) : 1;
    std::vector<float> x(Index(m) * k), y(Index(m) * n);
    std::vector<Byte> raw(n * stride);
    PanelBuffer<Q8PanelV2> panels(panel_count * (runs ? copies : 1));
    // The pinned Q8 benchmark includes zero-scale and ties-to-even blocks.
    std::mt19937 random(100);
    for (auto &value : x) value = (int(random() % 2001) - 1000) * .8f / 1000;
    std::fill_n(x.data(), 32, 0.f);
    x[32] = 127.f;
    x[33] = 0.5f;
    x[34] = -1.5f;
    parallel_for(tiles, [&](Index tile) {
        const Index col = tile * q8_panel_n, lanes = std::min<Index>(q8_panel_n, n - col);
        for (Index c = col; c < col + lanes; ++c) {
            for (Index b = 0; b < blocks; ++b) {
                auto *p = raw.data() + c * stride + b * 34;
                const auto scale = static_cast<_Float16>(.0005f * (1 + (c * 19 + b * 29) % 15));
                std::memcpy(p, &scale, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = Byte((c * 23 + b * 41 + i * 81) % 256 - 128);
            }
        }
        for (Index b = 0; b < blocks; ++b)
            pack_q8(panels[tile * blocks + b], raw.data() + col * stride + b * 34, stride, lanes);
    });
    for (int i = 1; runs && i < copies; ++i)
        std::copy_n(panels.data(), panel_count, panels.data() + i * panel_count);
    const auto a = matrix(x, m, k), out = matrix(y, m, n);
    const auto invoke = [&](int iteration) {
        const auto *panel = panels.data() + (iteration % copies) * panel_count;
        const Tensor weight(raw.data(), Type::u8, {n, stride}, {stride, 1}, reinterpret_cast<const Byte *>(panel));
        quantized_matmul({a, weight}, {out}, "Q8_0", "q8_0_rne_f32");
    };
    invoke(0);
    if (const char *path = std::getenv("FLAGMEGA_K3_Q8_OUTPUT_FILE")) {
        std::ofstream output(path, std::ios::binary);
        if (!output.write(reinterpret_cast<const char *>(y.data()), y.size() * sizeof(float)))
            throw std::runtime_error("could not write Q8 verification output");
    }

    // Check every decode output and every prefill row. Wide prefill cases
    // sample columns throughout the matrix and always include the N tail.
    const Index step = m > 1 && n > 1024 ? (n > 20000 ? 509 : 29) : 1;
    std::vector<Index> columns;
    for (Index c = 0; c < n - 1; c += step) columns.push_back(c);
    columns.push_back(n - 1);
    std::vector<float> expected(m * columns.size()), got(expected.size());
    parallel_for(m, [&](Index r) {
        std::vector<std::int8_t> aq(k);
        std::vector<float> scales(blocks);
        for (Index b = 0; b < blocks; ++b) {
            const auto *xrow = x.data() + r * k + b * 32;
            float peak = 0;
            for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(xrow[j]));
            scales[b] = peak / 127;
            const float inv = scales[b] ? 1 / scales[b] : 0;
            for (int j = 0; j < 32; ++j) aq[b * 32 + j] = std::nearbyint(xrow[j] * inv);
        }
        for (std::size_t c = 0; c < columns.size(); ++c) {
            const auto *p = raw.data() + columns[c] * stride;
            double sum = 0;
            for (Index b = 0; b < blocks; ++b) {
                int dot = 0;
                for (int j = 0; j < 32; ++j) dot += aq[b * 32 + j] * std::int8_t(p[b * 34 + 2 + j]);
                sum += double(dot) * (ftt::arch::load_half(p + b * 34) * scales[b]);
            }
            expected[r * columns.size() + c] = float(sum);
            got[r * columns.size() + c] = y[r * n + columns[c]];
        }
    });
    auto parity = compare(got, expected, 0);
    parity.finite_match &= std::all_of(y.begin(), y.end(), [](float v) { return std::isfinite(v); });
    double scan_max_abs = 0;
    if (m == 16) {
        std::vector<float> scan(y.size());
        const Tensor weight(raw.data(), Type::u8, {n, stride}, {stride, 1},
                            reinterpret_cast<const Byte *>(panels.data()));
        for (Index r = 0; r < m; ++r) {
            const Tensor token(reinterpret_cast<Byte *>(x.data() + r * k), Type::f32, {1, k}, {k, 1});
            const Tensor target(reinterpret_cast<Byte *>(scan.data() + r * n), Type::f32, {1, n}, {n, 1});
            quantized_matmul({token, weight}, {target}, "Q8_0", "q8_0_rne_f32");
        }
        const auto scan_parity = compare(y, scan, 0);
        scan_max_abs = scan_parity.max_abs;
        parity.finite_match &= scan_parity.finite_match;
    }
    return report(shape, m, runs, "runtime", cold, false, 0, expected.size(),
                  copies * panel_count * sizeof(Q8PanelV2), parity, invoke, scan_max_abs);
}

struct ExpertWeights {
    Index k, n, blocks, stride, tiles;
    std::vector<Byte> raw;
    PanelBuffer<Q4PanelV2> panels;

    ExpertWeights(Index experts, Index k, Index n, unsigned seed)
        : k(k), n(n), blocks(k / 256), stride(blocks * 144), tiles((n + q4_panel_n - 1) / q4_panel_n),
          raw(experts * n * stride), panels(experts * tiles * blocks) {
        parallel_for(experts * tiles, [&](Index t) {
            const Index expert = t / tiles, col = (t % tiles) * q4_panel_n;
            const Index lanes = std::min<Index>(q4_panel_n, n - col);
            auto *first = raw.data() + (expert * n + col) * stride;
            std::mt19937 random(seed + t);
            for (Index i = 0; i < lanes * stride; i += 144) {
                auto *p = first + i;
                const auto d = static_cast<_Float16>(.00039f * (1 + .25f * sample(random)));
                const auto dmin = static_cast<_Float16>(.00023f * (1 + .25f * sample(random)));
                std::memcpy(p, &d, 2);
                std::memcpy(p + 2, &dmin, 2);
                for (int j = 4; j < 144; j += 4) {
                    const std::uint32_t bits = random();
                    std::memcpy(p + j, &bits, 4);
                }
            }
            for (Index b = 0; b < blocks; ++b)
                pack_q4(panels[t * blocks + b], first + b * 144, stride, lanes);
        });
    }

    Tensor tensor(Index experts) {
        return Tensor(raw.data(), Type::u8, {experts, n, stride}, {n * stride, stride, 1},
                      reinterpret_cast<const Byte *>(panels.data()));
    }

    void project_reference(const Tensor &x, const Tensor &ids, Index experts,
                           bool per_route, std::vector<float> &out) const {
        const auto input = activations(x, x.size() / k, k, "q8_1_rne_hp");
        const ExpertRows groups(ids, experts);
        parallel_for(groups.active.size() * tiles, [&](Index task) {
            const Index expert = groups.active[task / tiles], col = task % tiles * q4_panel_n;
            std::vector<float> decoded(k);
            for (Index c = col; c < std::min(n, col + q4_panel_n); ++c) {
                ftt::quantized::decode_row<GGML::Q4_K>(raw.data() + (expert * n + c) * stride, decoded.data(), k);
                for (const Index route : groups.rows(expert)) {
                    const auto *a = input.data() + (per_route ? route : route / ids.width()) * k;
                    out[route * n + c] = reference(a, decoded.data(), k);
                }
            }
        });
    }
};

bool measure_q4(const Shape &shape, int m, int runs, bool cold) {
    const auto [name, k, n, unused] = shape;
    constexpr Index top = 8, expert_count = 256;
    const bool down = name == "q4_down", pair = name == "q4_gate_up";
    const Index experts = m > 1 || cold ? expert_count : top;
    const Index input_rows = down ? m * top : m;
    ExpertWeights weights(experts, k, n, 20261222);
    std::unique_ptr<ExpertWeights> up;
    if (pair) up = std::make_unique<ExpertWeights>(experts, k, n, 234501);
    std::vector<Index> ids(m * top);
    std::vector<float> x(input_rows * k), routes(m * top, .125f), y(m * (down ? 1 : top) * n);
    std::mt19937 random(314159);
    for (auto &v : x) v = .2f * sample(random);
    const auto a = matrix(x, input_rows, k), scores = matrix(routes, m, top);
    const auto out = matrix(y, down ? m : m * top, n);
    const Tensor id(reinterpret_cast<Byte *>(ids.data()), Type::i64, {m, top}, {top, 1});
    const auto weight = weights.tensor(experts);
    const auto invoke = [&](int iteration) {
        // 32 disjoint sets of 8 experts for cold decode. At M=512
        // every call visits every expert with 16 tokens per expert.
        const Index offset = cold ? iteration * top : 0;
        for (Index r = 0; r < m; ++r)
            for (Index j = 0; j < top; ++j)
                ids[r * top + j] = ((m == 16 ? r : r * top) + j + offset) % experts;
        if (pair) routed_gate_up({a, id, weight, up->tensor(experts)}, {out}, "Q4_K", "q8_1_rne_hp");
        else if (down) routed_down({a, id, weight, scores}, {out}, "Q4_K", "q8_1_rne_hp");
        else q4_k_routed(a, id, weight, out);
    };
    invoke(0);
    std::vector<float> projection(m * top * n), expected(y.size());
    weights.project_reference(a, id, experts, down, projection);
    if (pair) {
        up->project_reference(a, id, experts, false, expected);
        for (std::size_t i = 0; i < expected.size(); ++i) expected[i] *= ftt::silu(projection[i]);
    } else if (down) {
        for (Index r = 0; r < m; ++r)
            for (Index c = 0; c < n; ++c)
                for (Index j = 0; j < top; ++j)
                    expected[r * n + c] += projection[(r * top + j) * n + c] * routes[r * top + j];
    } else {
        expected = std::move(projection);
    }
    auto parity = compare(y, expected, 0);
    double scan_max_abs = 0;
    if (m == 16) {
        std::vector<float> scan(y.size());
        for (Index r = 0; r < m; ++r) {
            const Tensor token(reinterpret_cast<Byte *>(x.data() + r * (down ? top : 1) * k),
                               Type::f32, {down ? top : 1, k}, {k, 1});
            const Tensor route_ids(reinterpret_cast<Byte *>(ids.data() + r * top), Type::i64, {1, top}, {top, 1});
            const Tensor target(reinterpret_cast<Byte *>(scan.data() + r * (down ? 1 : top) * n),
                                Type::f32, {down ? 1 : top, n}, {n, 1});
            if (pair) routed_gate_up({token, route_ids, weight, up->tensor(experts)}, {target}, "Q4_K", "q8_1_rne_hp");
            else if (down) {
                const Tensor scores(reinterpret_cast<Byte *>(routes.data() + r * top), Type::f32, {1, top}, {top, 1});
                routed_down({token, route_ids, weight, scores}, {target}, "Q4_K", "q8_1_rne_hp");
            } else q4_k_routed(token, route_ids, weight, target);
        }
        const auto scan_parity = compare(y, scan, 0);
        scan_max_abs = scan_parity.max_abs;
        parity.finite_match &= scan_parity.finite_match;
    }
    return report(shape, m, runs, "runtime", cold, false, 0, expected.size(),
                  experts * weights.tiles * weights.blocks * sizeof(Q4PanelV2) * (pair ? 2 : 1),
                  parity, invoke, scan_max_abs);
}

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV) && !defined(FLAGMEGA_BENCH_BASELINE)
bool measure_dispatch(int runs) {
    using namespace ftt::arch;
    auto *stream = a100_stream();
    if (!stream) return false;
    std::array<std::size_t, a100_workers> scratch{};
    std::array<int, a100_workers> cpu{};
    const auto probe = [&](int first, int, spert::Context *ctx) {
        scratch[first] = ctx->shared_buffer().size;
        cpu[first] = sched_getcpu();
    };
    if (launch_a100(*stream, 0, a100_workers, probe, resident_dispatch).sync() != spert::Status::Ok)
        return false;
    std::sort(cpu.begin(), cpu.end());
    const bool correct = cpu.front() == 8 && cpu.back() == 15 &&
        std::adjacent_find(cpu.begin(), cpu.end()) == cpu.end() &&
        std::all_of(scratch.begin(), scratch.end(), [](auto size) { return size >= 384 * 1024; });
    // A normal launch queued on the same stream can run only after the
    // resident grid returns. Leave the pool to retire without signaling it.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const auto ordinary = [&] { return stream->launch(spert::Grid{a100_workers}, [](spert::Context *) {}); };
    const bool retired = ordinary().sync(5) == spert::Status::Ok;
    const auto empty = [](int, int, spert::Context *) {};
    const auto resident = [&] { return launch_a100(*stream, 0, a100_workers, empty, resident_dispatch); };
    const auto measure = [&](auto launch) {
        std::vector<double> medians;
        for (int r = 0; r < runs; ++r) {
            if (launch().sync() != spert::Status::Ok) throw std::runtime_error("warm dispatch failed");
            std::array<double, 1001> samples;
            for (double &sample : samples) {
                const auto start = Clock::now();
                if (launch().sync() != spert::Status::Ok) throw std::runtime_error("timed dispatch failed");
                sample = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            }
            std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
            medians.push_back(samples[samples.size() / 2]);
        }
        return medians;
    };
    const auto publish = [](const auto &medians) {
        for (std::size_t i = 0; i < medians.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << medians[i];
        }
    };
    const auto baseline = measure(ordinary);
    const auto candidate = measure(resident);
    const auto fail = [](int first, int, spert::Context *) {
        if (first == 0) throw std::runtime_error("resident dispatch test");
    };
    const bool recovered = launch_a100(*stream, 0, a100_workers, fail, resident_dispatch).sync() == spert::Status::Failed
                        && resident().sync() == spert::Status::Ok;
    const int host_workers = thread_pool().x100_workers();
    std::vector<int> host_cpus(host_workers, -1);
    parallel_for_x100(0, host_workers, [&](int i) { host_cpus[i] = sched_getcpu(); });
    const int caller_cpu = sched_getcpu();
    const bool caller_pinned = !host_cpus.empty() && host_cpus.front() == caller_cpu &&
        std::count(host_cpus.begin(), host_cpus.end(), caller_cpu) == 1;
    std::cout << "{\"case\":\"a100_dispatch\",\"unit\":\"us\",\"retired_after_idle\":" << retired
              << ",\"worker_contexts_valid\":" << correct << ",\"error_recovery\":" << recovered
              << ",\"caller_pinned\":" << caller_pinned << ",\"caller_cpu\":" << caller_cpu
              << ",\"baseline_runs\":[";
    publish(baseline);
    std::cout << "],\"runs\":[";
    publish(candidate);
    std::cout << "]}\n";
    return correct && retired && recovered && caller_pinned;
}
#endif

int main(int argc, char **argv) try {
    if (argc != 8 && argc != 9)
        throw std::invalid_argument("usage: bench_bf16 CASE M RUNS runtime|rvv|single|dual|ime2 tcm|heap HOST_ROWS warm|cold [ROUTER_WEIGHTS]");
    const std::string_view name = argv[1], mode = argv[4], storage = argv[5];
    const auto shape = std::find_if(std::begin(cases), std::end(cases), [&](const auto &entry) {
        return entry.name == name;
    });
    const int m = std::stoi(argv[2]), runs = std::stoi(argv[3]), host_rows = std::stoi(argv[6]);
    const std::string_view cache = argv[7];
    if (m < 1 || runs < 0 || host_rows < 0 || host_rows >= m ||
        (mode != "runtime" && mode != "rvv" && mode != "single" && mode != "dual" && mode != "ime2") ||
        (storage != "tcm" && storage != "heap") || (cache != "warm" && cache != "cold"))
        throw std::invalid_argument("invalid bench_bf16 arguments");
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV) && !defined(FLAGMEGA_BENCH_BASELINE)
    if (name == "a100_dispatch") return measure_dispatch(runs) ? 0 : 2;
#endif
    if (!ftt::arch::parallel_for_a100(0, 8, [](int, int) {}))
        throw std::runtime_error("K3 A100 stream unavailable");
    const bool cold = cache == "cold";
    constexpr Shape q8_cases[] = {
        {"q4_qkv", 2048, 12288, false}, {"q8_attn_out", 2048, 4096, false},
        {"q8_qsa_qg", 2048, 8192, false}, {"q8_model_attn_out", 4096, 2048, false}, {"q8_attn_hc_down", 8192, 260, false},
        {"q8_shared_expert", 2048, 512, false}, {"q8_lm_head", 2048, 248320, false},
    };
    constexpr Shape q4_cases[] = {
        {"q4_proj", 2048, 512, false}, {"q4_gate_up", 2048, 512, false}, {"q4_down", 512, 2048, false},
    };
    for (const auto &entry : q8_cases) {
        if (name == entry.name) return measure_q8(entry, m, runs, cold) ? 0 : 2;
    }
    for (const auto &entry : q4_cases) {
        if (name == entry.name) return measure_q4(entry, m, runs, cold) ? 0 : 2;
    }
    if (shape == std::end(cases)) throw std::invalid_argument("unknown benchmark case");
    const auto precision = mode == "dual" ? dense::Prefill::dual_f16 :
                           mode == "single" ? dense::Prefill::single_f16 : dense::Prefill::rvv;
    const auto run = [&]<class Weight>() {
        return measure<Weight>(*shape, m, runs, precision, storage == "tcm", mode, host_rows, cold, argc == 9 ? argv[8] : nullptr);
    };
    const bool pass = shape->bf16 ? run.template operator()<std::uint16_t>() : run.template operator()<float>();
    return pass ? 0 : 2;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
