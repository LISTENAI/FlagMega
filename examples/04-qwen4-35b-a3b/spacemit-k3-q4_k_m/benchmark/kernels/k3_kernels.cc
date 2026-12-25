/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <vector>

#include <ftt/arch/spacemit/kernels.h>
#if !defined(FLAGMEGA_BENCH_Q8_ONLY) && !defined(FLAGMEGA_BENCH_Q4_ONLY)
#include <ftt/arch/spacemit/attention.h>
#include <ftt/arch/spacemit/recurrent.h>
#endif

using namespace ftt::k3;

std::int64_t anon_hugepages_kib() {
#if defined(__linux__)
    std::ifstream smaps("/proc/self/smaps_rollup");
    for (std::string line; std::getline(smaps, line);) {
        if (line.starts_with("AnonHugePages:")) return std::stoll(line.substr(14));
    }
#endif
    return -1;
}

struct Fixture {
    std::mt19937 rng{100};
    double max_abs = 0, cosine = 1;
    std::vector<std::pair<std::string_view, std::vector<double>>> components;
    std::vector<std::pair<std::string_view, std::pair<double, double>>> scan_parity;
    Index top8_mismatches = 0;
    double cosine_floor = .99999;

    float sample(float amplitude = 1.f) {
        return (int(rng() % 2001) - 1000) * amplitude / 1000;
    }

    void compare(std::span<const float> got, std::span<const float> want) {
        double cross = 0, energy = 0, reference = 0;
        if (got.size() != want.size()) throw std::runtime_error("different output sizes");
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double a = got[i], b = want[i];
            if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite result");
            max_abs = std::max(max_abs, std::abs(a - b));
            cross += a * b;
            energy += a * a;
            reference += b * b;
        }
        if (energy && reference) cosine = std::min(cosine, cross / std::sqrt(energy * reference));
        else if (energy || reference) cosine = 0;
    }

    void compare_scan(std::string_view name, std::span<const float> prefill, std::span<const float> scan) {
        Fixture parity;
        parity.compare(prefill, scan);
        if (std::memcmp(prefill.data(), scan.data(), prefill.size_bytes()) != 0) {
            std::cerr << name << " scan parity: max_abs=" << parity.max_abs << ", cosine=" << parity.cosine << '\n';
            throw std::runtime_error("prefill vs token scan is not bit-exact");
        }
        scan_parity.emplace_back(name, std::pair{0., 1.});
    }

    template<class Fn>
    void run(int runs, Fn fn, int iterations = 1, int warmup = 1, std::string_view component = {}) {
        if (max_abs > 1e-4 || cosine < cosine_floor) {
            std::cerr << "scalar parity: max_abs=" << max_abs << ", cosine=" << cosine << '\n';
            throw std::runtime_error("numerical gate failed");
        }
        std::vector<double> medians, samples;
        for (int run = 0; run < runs; ++run) {
            for (int i = 0; i < warmup; ++i) fn();
            for (int i = 0; i < iterations; ++i) {
                const auto start = std::chrono::steady_clock::now();
                fn();
                const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
                samples.push_back(ms.count());
            }
            auto sorted = std::vector<double>(samples.end() - iterations, samples.end());
            std::sort(sorted.begin(), sorted.end());
            medians.push_back((sorted[(iterations - 1) / 2] + sorted[iterations / 2]) / 2);
        }
        if (!component.empty()) {
            components.emplace_back(component, std::move(medians));
            return;
        }
        const auto print_values = [](const auto &values) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << values[i];
            }
        };
        std::cout << "{\"max_abs\":" << max_abs << ",\"cosine\":" << cosine << ",\"top8_mismatches\":" << top8_mismatches << ",\"runs\":[";
        print_values(medians);
        std::cout << "],\"samples_ms\":[";
        print_values(samples);
        std::cout << "],\"iterations\":" << iterations << ",\"warmup\":" << warmup << ",\"components_ms\":{";
        for (std::size_t i = 0; i < components.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << '"' << components[i].first << "\":[";
            print_values(components[i].second);
            std::cout << ']';
        }
        const auto hugepages = anon_hugepages_kib();
        std::cout << "},\"anon_hugepages_kib\":";
        if (hugepages >= 0) std::cout << hugepages;
        else std::cout << "null";
        std::cout << ",\"scan_parity\":{";
        for (std::size_t i = 0; i < scan_parity.size(); ++i) {
            if (i) std::cout << ',';
            const auto &[name, parity] = scan_parity[i];
            std::cout << '"' << name << "\":{\"max_abs\":" << parity.first
                      << ",\"cosine\":" << parity.second << '}';
        }
        std::cout << "}}\n";
    }
};

template<class T>
Tensor matrix(std::vector<T> &data, Type type, Index rows, Index cols, const Byte *panel = nullptr) {
    return Tensor(reinterpret_cast<Byte *>(data.data()), type, {rows, cols}, {cols, 1}, panel);
}

void thread_pool_parity() {
    std::array<std::atomic<int>, 129> counts{};
    auto task = [&](Index i) {
        ftt::arch::parallel_for(2, [&](Index) { ++counts.at(i); });
    };
    auto twice = [&] {
        ftt::arch::parallel_for_16(1, 129, task);
        ftt::arch::parallel_for_16(1, 129, task);
        ftt::arch::parallel_for_dynamic(129, task);
    };
    std::thread other(twice);
    twice();
    other.join();
    if (counts[0] != 4) throw std::runtime_error("dynamic thread pool range");
    for (unsigned i = 1; i < counts.size(); ++i) {
        if (counts[i] != 12) throw std::runtime_error("thread pool lost work");
    }
    bool propagated = false;
    try {
        ftt::arch::parallel_for_16(0, 8, [](Index i) { if (i == 4) throw std::runtime_error("worker"); });
    } catch (const std::runtime_error &) {
        propagated = true;
    }
    if (!propagated) throw std::runtime_error("thread pool swallowed exception");
}

template<class Panel>
class PanelBuffer {
public:
    explicit PanelBuffer(std::size_t count) {
#if defined(__linux__) && defined(__riscv)
        constexpr std::size_t huge_page = 2 * 1024 * 1024;
        const auto bytes = count * sizeof(Panel);
        if (bytes >= huge_page) {
            const auto rounded = (bytes + huge_page - 1) / huge_page * huge_page;
            mapped_bytes_ = rounded + huge_page;
            mapping_ = mmap(nullptr, mapped_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping_ == MAP_FAILED) throw std::runtime_error("panel allocation failed");
            const auto aligned = (reinterpret_cast<std::uintptr_t>(mapping_) + huge_page - 1) & ~(huge_page - 1);
            data_ = reinterpret_cast<Panel *>(aligned);
            madvise(data_, rounded, MADV_HUGEPAGE);
            auto *pages = reinterpret_cast<volatile unsigned char *>(data_);
            for (std::size_t offset = 0; offset < rounded; offset += huge_page) pages[offset] = 0;
            return;
        }
#endif
        owned_ = std::make_unique_for_overwrite<Panel[]>(count);
        data_ = owned_.get();
    }

    ~PanelBuffer() {
#if defined(__linux__) && defined(__riscv)
        if (mapping_) munmap(mapping_, mapped_bytes_);
#endif
    }

    Panel *data() { return data_; }
    Panel &operator[](std::size_t index) { return data_[index]; }

private:
    std::unique_ptr<Panel[]> owned_;
    Panel *data_ = nullptr;
#if defined(__linux__) && defined(__riscv)
    void *mapping_ = nullptr;
    std::size_t mapped_bytes_ = 0;
#endif
};

#if !defined(FLAGMEGA_BENCH_Q4_ONLY)
void q8(Fixture &f, Index m, Index k, Index n, int runs, std::string_view component = {},
        const std::function<void()> &before = {}) {
    const Index blocks = k / 32, bytes = blocks * 34;
    const Index tiles = (n + q8_panel_n - 1) / q8_panel_n;
    std::vector<float> x(m * k), y(m * n);
    auto w = std::make_unique_for_overwrite<Byte[]>(n * bytes);
    PanelBuffer<Q8PanelV2> owner(tiles * blocks);
    auto *panels = owner.data();
    for (auto &v : x) v = f.sample(.8f);
    std::fill_n(x.data(), 32, 0.f);
    x[32] = 127.f;
    x[33] = 0.5f;
    x[34] = -1.5f;
    ftt::arch::parallel_for(tiles, [&](Index tile) {
        const Index first = tile * q8_panel_n;
        const Index lanes = std::min<Index>(q8_panel_n, n - first);
        for (Index j = first; j < first + lanes; ++j) {
            for (Index b = 0; b < blocks; ++b) {
                auto *p = w.get() + j * bytes + b * 34;
                const auto d = static_cast<_Float16>(.0005f * (1 + ((j * 19 + b * 29) % 15)));
                std::memcpy(p, &d, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = Byte((j * 23 + b * 41 + i * 81) % 256 - 128);
            }
        }
        for (Index b = 0; b < blocks; ++b) {
            auto &panel = panels[tile * blocks + b];
            pack_q8(panel, w.get() + first * bytes + b * 34, bytes, lanes);
            for (Index lane = 0; lane < lanes; ++lane) {
                const auto *block = w.get() + (first + lane) * bytes + b * 34;
                if (std::memcmp(panel.scale + lane, block, 2) ||
                    std::memcmp(panel.qs[lane / 8][0][lane % 8], block + 2, 16) ||
                    std::memcmp(panel.qs[lane / 8][1][lane % 8], block + 18, 16)) {
                    throw std::runtime_error("Q8 repack");
                }
            }
        }
    });
    const auto a = matrix(x, Type::f32, m, k), out = matrix(y, Type::f32, m, n);
    const Tensor packed(w.get(), Type::u8, {n, bytes}, {bytes, 1}, reinterpret_cast<const Byte *>(panels));
    const std::string_view mode = component.empty() ? "q8_0_rne_f32" : "";
    const auto fn = [&] { quantized_matmul({a, packed}, {out}, "Q8_0", mode); };
    fn();
    if (m == 16) {
        std::vector<float> scan(y.size());
        for (Index row = 0; row < m; ++row) {
            const Tensor input(reinterpret_cast<Byte *>(x.data() + row * k), Type::f32, {1, k}, {k, 1});
            const Tensor step(reinterpret_cast<Byte *>(scan.data() + row * n), Type::f32, {1, n}, {n, 1});
            quantized_matmul({input, packed}, {step}, "Q8_0", mode);
        }
        f.compare_scan("q8_0_linear", y, scan);
    }
    if (!std::all_of(y.begin(), y.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("nonfinite Q8 output for M=" + std::to_string(m) + ", N=" + std::to_string(n));
    }

    std::vector<float> got, expected;
    const Index row_step = m > 16 ? 17 : 1, col_step = m > 16 && n > 64 ? 31 : 1;
    for (Index row = 0;; row = std::min(m - 1, row + row_step)) {
        std::vector<std::int8_t> aq(k);
        std::vector<float> scales(blocks);
        for (Index b = 0; b < blocks; ++b) {
            const float *input = x.data() + row * k + b * 32;
            float peak = 0;
            for (int i = 0; i < 32; ++i) peak = std::max(peak, std::abs(input[i]));
            scales[b] = peak / 127;
            const float inv = scales[b] ? 1 / scales[b] : 0;
            for (int i = 0; i < 32; ++i) aq[b * 32 + i] = std::nearbyint(input[i] * inv);
        }
        for (Index j = 0;; j = std::min(n - 1, j + col_step)) {
            float reference = 0.f;
            for (Index b = 0; b < blocks; ++b) {
                const auto *block = w.get() + j * bytes + b * 34;
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += aq[b * 32 + i] * std::int8_t(block[2 + i]);
                reference += float(dot) * (ftt::arch::load_half(block) * scales[b]);
            }
            expected.push_back(reference);
            got.push_back(y[row * n + j]);
            if (j == n - 1) break;
        }
        if (row == m - 1) break;
    }
    f.compare(got, expected);
    if (n < 64) {
        const Tensor canonical(w.get(), Type::u8, {n, bytes}, {bytes, 1});
        quantized_matmul({a, canonical}, {out}, "Q8_0", "q8_0_rne_f32");
        if (m <= 16) f.compare(y, expected);
    }
    if (runs) {
        f.run(runs, fn, m == 1 ? 15 : 3, 3, component);
        if (before) f.run(runs, [&] { before(); fn(); }, 51, 12, "gdn_then_attn_out_q8");
    }
}

#endif

#if !defined(FLAGMEGA_BENCH_Q8_ONLY) && !defined(FLAGMEGA_BENCH_SEQ_ONLY)
struct Q4Weights {
    Index experts, cols, blocks, bytes, tiles;
    std::vector<Byte> raw;
    PanelBuffer<Q4PanelV2> packed;

    Q4Weights(Fixture &f, Index e, Index n, Index k)
        : experts(e), cols(n), blocks(k / 256), bytes(blocks * 144), tiles((n + q4_panel_n - 1) / q4_panel_n),
          raw(e * n * bytes), packed(e * tiles * blocks) {
        for (Index offset = 0; offset < Index(raw.size()); offset += 144) {
            auto *p = raw.data() + offset;
            const auto d = static_cast<_Float16>(.00039f * (1.f + f.sample(.25f)));
            const auto dmin = static_cast<_Float16>(.00023f * (1.f + f.sample(.25f)));
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dmin, 2);
            for (int j = 4; j < 144; j += 4) {
                const std::uint32_t bits = f.rng();
                std::memcpy(p + j, &bits, 4);
            }
        }
        ftt::arch::parallel_for(experts * tiles, [&](Index task) {
            const Index expert = task / tiles, col = task % tiles * q4_panel_n;
            const Index lanes = std::min<Index>(q4_panel_n, cols - col);
            for (Index b = 0; b < blocks; ++b) {
                auto &panel = packed[task * blocks + b];
                const auto *src = raw.data() + (expert * cols + col) * bytes + b * 144;
                pack_q4(panel, src, bytes, lanes);
                for (Index lane = 0; lane < lanes; ++lane) {
                    float canonical[256];
                    ftt::quantized::decode_block<GGML::Q4_K>(src + lane * bytes, canonical);
                    for (int i = 0; i < 256; ++i) {
                        const int g = i / 32;
                        const int nibble = (panel.qs[g][lane][(i % 32) / 2] >> ((i % 2) * 4)) & 15;
                        const float value = (float(panel.d[lane]) * panel.scale[g][lane]) * nibble
                                          - float(panel.dmin[lane]) * panel.min[g][lane];
                        if (value != canonical[i]) throw std::runtime_error("Q4_K repack changed a GGUF value");
                    }
                }
            }
        });
    }

    Tensor tensor(bool use_panel) {
        return Tensor(raw.data(), Type::u8, {experts, cols, bytes}, {cols * bytes, bytes, 1},
                      use_panel ? reinterpret_cast<const Byte *>(packed.data()) : nullptr);
    }

    void reference(const Tensor &x, const Tensor &ids, bool per_route, std::vector<float> &out) const {
        const Index k = x.width(), top = ids.width();
        const auto input = activations(x, x.size() / k, k, "q8_1_rne_hp");
        const ExpertRows groups(ids, experts);
        ftt::arch::parallel_for(groups.active.size() * tiles, [&](Index task) {
            const Index expert = groups.active[task / tiles], col = task % tiles * q4_panel_n;
            const Index end = std::min(cols, col + q4_panel_n);
            std::vector<float> decoded(k);
            for (Index n = col; n < end; ++n) {
                ftt::quantized::decode_row<GGML::Q4_K>(raw.data() + (expert * cols + n) * bytes, decoded.data(), k);
                for (const Index route : groups.rows(expert)) {
                    const auto *a = input.data() + (per_route ? route : route / top) * k;
                    double sum = 0;
                    for (Index j = 0; j < k; ++j) sum += double(a[j]) * decoded[j];
                    out[route * cols + n] = float(sum);
                }
            }
        });
    }
};

void q4(Fixture &f, Index m, Index k, Index n, Index down_cols, Index experts, int runs) {
    constexpr Index top = 8;
    std::vector<float> x(m * k), routes(m * top), projection(m * top * n), gate_up(m * top * n);
    const Index inner = (n + 255) / 256 * 256;
    std::vector<float> down_input(m * top * inner), y(m * down_cols);
    std::vector<float> gate_ref(projection.size()), up_ref(projection.size()), down_ref(y.size());
    std::vector<float> partial(m * top * down_cols);
    std::vector<Index> ids(m * top), order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), f.rng);
    for (auto &v : x) v = f.sample(.2f);
    for (auto &v : routes) v = (f.sample() + 1.f) * .125f;
    const auto set_ids = [&](bool skew) {
        constexpr Index counts[] = {1, 3, 7, 13, 19};
        const Index groups = experts / top;
        const Index remaining = m - std::accumulate(std::begin(counts), std::end(counts), Index{0});
        Index token = 0;
        for (Index g = 0; g < groups; ++g) {
            const Index count = skew ? (g < 5 ? counts[g] : remaining / (groups - 5) + (g - 5 < remaining % (groups - 5)))
                                    : m / groups + (g < m % groups);
            for (Index r = 0; r < count; ++r, ++token) {
                for (Index slot = 0; slot < top; ++slot) ids[token * top + slot] = order[g * top + slot];
            }
        }
        if (token != m) throw std::runtime_error("invalid fixture routing");
        if (!runs) ids[1] = ids[0]; // Verify repeated expert IDs in the tail fixture.
    };
    set_ids(false);
    Q4Weights w(f, experts, n, k), up(f, experts, n, k), down(f, experts, down_cols, inner);
    const auto a = matrix(x, Type::f32, m, k), d = matrix(down_input, Type::f32, m * top, inner);
    const auto id = matrix(ids, Type::i64, m, top), route = matrix(routes, Type::f32, m, top);
    const auto single = matrix(projection, Type::f32, m * top, n), go = matrix(gate_up, Type::f32, m * top, n);
    const auto out = matrix(y, Type::f32, m, down_cols);
    const auto one = [&](bool packed) { q4_k_routed(a, id, w.tensor(packed), single); };
    const auto gu = [&](bool packed) {
        routed_gate_up({a, id, w.tensor(packed), up.tensor(packed)}, {go}, "Q4_K", "q8_1_rne_hp");
    };
    const auto dn = [&](bool packed) {
        routed_down({d, id, down.tensor(packed), route}, {out}, "Q4_K", "q8_1_rne_hp");
    };
    const auto verify = [&](bool packed) {
        w.reference(a, id, false, gate_ref);
        up.reference(a, id, false, up_ref);
        one(packed);
        f.compare(projection, gate_ref);
        // Cover the dense public entry point with the same canonical row values.
        const Index e = ids[0];
        const auto bank = w.tensor(packed);
        const Tensor dense_weight(bank.data + e * bank.stride[0], Type::u8, {n, w.bytes}, {w.bytes, 1},
                                  packed ? bank.panel + e * w.tiles * w.blocks * sizeof(Q4PanelV2) : nullptr);
        std::vector<float> dense(n);
        const Tensor first(a.data, Type::f32, {1, k}, {k, 1});
        quantized_matmul({first, dense_weight}, {matrix(dense, Type::f32, 1, n)}, "Q4_K", "q8_1_rne_hp");
        f.compare(dense, std::span(gate_ref).first(n));
        for (std::size_t i = 0; i < gate_ref.size(); ++i) gate_ref[i] = ftt::silu(gate_ref[i]) * up_ref[i];
        gu(packed);
        f.compare(gate_up, gate_ref);
        for (Index r = 0; r < m * top; ++r) {
            std::copy_n(gate_up.data() + r * n, n, down_input.data() + r * inner);
        }
        down.reference(d, id, true, partial);
        std::fill(down_ref.begin(), down_ref.end(), 0.f);
        for (Index r = 0; r < m * top; ++r) {
            for (Index col = 0; col < down_cols; ++col) {
                down_ref[r / top * down_cols + col] += routes[r] * partial[r * down_cols + col];
            }
        }
        dn(packed);
        f.compare(y, down_ref);
    };

    if (!runs) {
        verify(false);
        verify(true);
        return;
    }
    if (m == 512 && experts >= 48) {
        set_ids(true);
        verify(true);
        set_ids(false);
    }
    verify(true);
    const auto time = [&](const auto &fn) {
        f.run(runs, [&] { fn(true); }, m == 1 ? 51 : 5, m == 1 ? 16 : 2);
    };
    std::cout << "{\"projection\":";
    time(one);
    std::cout << ",\"gate_up\":";
    time(gu);
    std::cout << ",\"down\":";
    time(dn);
    std::cout << "}\n";
}

void q4_extremes(Fixture &f) {
    constexpr Index rows = 9, cols = 37, width = 256;
    std::vector<float> x(rows * width), output(rows * cols), expected(rows * cols);
    std::vector<Byte> raw(cols * 144);
    std::vector<Q4PanelV2> weights(2);
    const auto scale = static_cast<_Float16>(1.f / 8192);
    for (Index n = 0; n < cols; ++n) {
        auto *block = raw.data() + n * 144;
        std::memcpy(block, &scale, 2);
        std::fill_n(block + 4, 4, 255);
        std::fill_n(block + 12, 4, 15);
        std::fill_n(block + 16, 128, 255);
    }
    pack_q4(weights[0], raw.data(), 144, q4_panel_n);
    pack_q4(weights[1], raw.data() + q4_panel_n * 144, 144, cols - q4_panel_n);
    for (Index r = 0; r < rows; ++r) std::fill_n(x.data() + r * width, width, r % 2 ? -1.f : 1.f);
    const auto a = matrix(x, Type::f32, rows, width);
    const auto w = matrix(raw, Type::u8, cols, 144, reinterpret_cast<const Byte *>(weights.data()));
    const auto qx = activations(a, rows, width, "q8_1_rne_hp");
    for (Index r = 0; r < rows; ++r) {
        const float value = qx[r * width] * (float(scale) * 63 * 15) * width;
        std::fill_n(expected.data() + r * cols, cols, value);
    }
    quantized_matmul({a, w}, {matrix(output, Type::f32, rows, cols)}, "Q4_K", "q8_1_rne_hp");
    f.compare(output, expected);
}

#endif

#if !defined(FLAGMEGA_BENCH_Q4_ONLY) && !defined(FLAGMEGA_BENCH_Q8_ONLY)
void dense_fixture(Fixture &f, Index m, int runs, bool hc, const std::function<void()> &small_ops = {}) {
    constexpr Index k = 129, n = 19;
    std::vector<float> x(m * k), w(n * k), y(m * n), ref(m * n), stats(m), scale(k, 1.f), normalized(m * k);
    std::vector<std::uint16_t> bf(n * k), panels(n * k);
    for (auto &v : x) v = f.sample(.6f);
    for (Index i = 0; i < n * k; ++i) {
        const auto value = ftt::to_bfloat16(f.sample(.15f));
        bf[i] = std::bit_cast<std::uint16_t>(value);
        w[i] = ftt::to_float(value);
    }
    const auto input = matrix(x, Type::f32, m, k);
    const auto out = matrix(y, Type::f32, m, n);
    const auto fw = matrix(w, Type::f32, n, k);
    const auto raw = matrix(bf, Type::bf16, n, k);
    const auto norm = matrix(normalized, Type::f32, m, k);
    const auto stat = matrix(stats, Type::f32, m, 1);
    const auto weight = matrix(scale, Type::f32, 1, k);
    for (Index j = 0; j < n; j += ftt::k3::dense::panel_n) {
        ftt::k3::dense::pack_dense(panels.data() + j * k, bf.data() + j * k, k,
                                  std::min<Index>(ftt::k3::dense::panel_n, n - j));
    }
    const auto bw = matrix(bf, Type::bf16, n, k, reinterpret_cast<const Byte *>(panels.data()));
    for (Index i = 0; i < m; ++i) {
        float sum = 0;
        for (Index c = 0; c < k; ++c) sum += x[i * k + c] * x[i * k + c];
        const float inv = 1 / std::sqrt(sum / k + 1e-5f);
        for (Index j = 0; j < n; ++j) {
            for (Index c = 0; c < k; ++c) ref[i * n + j] += x[i * k + c] * (hc ? inv : 1.f) * w[j * k + c];
        }
    }
    if (!hc) {
        matmul({input, fw}, {out}, false, true);
        f.compare(y, ref);
        matmul({input, raw}, {out}, false, true);
        f.compare(y, ref);
    }
    const auto fn = [&] {
        if (hc) {
            norm_stats({input}, {stat}, -1, false);
            norm_apply({input, stat, weight}, {norm}, -1, 1e-5f, false);
            hc_projection({norm, bw}, {out});
        } else {
            matmul({input, bw}, {out}, false, true);
        }
    };
    fn();
    f.compare(y, ref);
    if (hc) {
        std::vector<float> sum(x.size()), mul_ref(x.size());
        const auto sum_t = matrix(sum, Type::f32, m, k);
        add({input, norm}, {sum_t});
        for (std::size_t i = 0; i < x.size(); ++i) mul_ref[i] = x[i] + normalized[i];
        f.compare(sum, mul_ref);
        mul({sum_t, input}, {sum_t});
        for (std::size_t i = 0; i < x.size(); ++i) mul_ref[i] *= x[i];
        f.compare(sum, mul_ref);
        sigmoid({input}, {sum_t});
        for (std::size_t i = 0; i < x.size(); ++i) mul_ref[i] = ftt::sigmoid(x[i]);
        f.compare(sum, mul_ref);
        silu({input}, {sum_t});
        for (std::size_t i = 0; i < x.size(); ++i) mul_ref[i] = ftt::silu(x[i]);
        f.compare(sum, mul_ref);
    }
    if (small_ops) {
        const int iterations = m == 1 ? 9 : 3;
        f.run(runs, small_ops, iterations, 2, "small_ops");
        f.run(runs, fn, iterations, 2, "norms_hc");
        f.run(runs, [&] { small_ops(); fn(); }, iterations, 2);
    } else {
        f.run(runs, fn);
    }
}

void decode_small_ops(Fixture &f, int runs) {
    constexpr Index width = 8192;
    std::vector<float> x(width), y(width), ref(width);
    for (auto &v : x) v = f.sample(4.f);
    const auto input = matrix(x, Type::f32, 1, width), out = matrix(y, Type::f32, 1, width);
    const auto activate = [&] { sigmoid({input}, {out}); };
    activate();
    std::transform(x.begin(), x.end(), ref.begin(), [](float v) { return ftt::sigmoid(v); });
    f.compare(y, ref);
    f.run(runs, activate, 15, 3, "sigmoid_8192");

    constexpr Index rows = 4, cols = 2048, stride = cols + 32;
    std::vector<std::uint16_t> weight(cols);
    std::vector<float> strided(rows * stride), product(rows * cols), expected(product.size());
    for (auto &v : weight) v = std::bit_cast<std::uint16_t>(ftt::to_bfloat16(f.sample(.5f)));
    for (auto &v : strided) v = f.sample(.5f);
    const Tensor padded(reinterpret_cast<Byte *>(strided.data()), Type::f32, {rows, cols}, {stride, 1});
    const auto weights = matrix(weight, Type::bf16, 1, cols), result = matrix(product, Type::f32, rows, cols);
    const auto multiply = [&] { mul({padded, weights}, {result}); };
    multiply();
    for (Index row = 0; row < rows; ++row) {
        for (Index j = 0; j < cols; ++j) {
            expected[row * cols + j] = strided[row * stride + j] * weights.get(j);
        }
    }
    f.compare(product, expected);
    add({padded, weights}, {result});
    for (Index row = 0; row < rows; ++row) {
        for (Index j = 0; j < cols; ++j) {
            expected[row * cols + j] = strided[row * stride + j] + weights.get(j);
        }
    }
    f.compare(product, expected);
    f.run(runs, multiply, 15, 3, "mul_broadcast_8192");

    std::vector<float> reduce_input(256 * width);
    for (Index i = 0; i < Index(reduce_input.size()); ++i) reduce_input[i] = float((i * 13) % 37 - 18) / 512;
    const auto reduce_shape = [&](Index count, Index channels, std::string_view component) {
        std::vector<float> reduced(count), sums(count);
        const auto source = matrix(reduce_input, Type::f32, count, channels);
        const auto target = matrix(reduced, Type::f32, 1, count);
        for (Index row = 0; row < count; ++row) {
            const auto *begin = reduce_input.data() + row * channels;
            sums[row] = std::accumulate(begin, begin + channels, 0.f);
        }
        const auto reduce_rows = [&] { reduce_sum({source}, {target}, {-1}); };
        reduce_rows();
        f.compare(reduced, sums);
        f.run(runs, reduce_rows, 9, 2, component);
    };
    reduce_shape(256, 8192, "reduce_sum_256x8192");
    reduce_shape(8192, 256, "reduce_sum_8192x256");
    q8(f, 1, 2048, 8192, runs, "ple_key_q8");
    q8(f, 1, 2048, 2048, runs, "ple_value_q8");
}

Tensor token_rows(Tensor tensor, Index offset, Index count);

void streaming_small_ops(Fixture &f, Index m, int runs) {
    constexpr Index width = 2048, groups = 4, wide = groups * width, k = 8, experts = 256;
    std::vector<float> x(m * wide), y(x.size()), ref(y.size()), slice_input(m * (wide + 2 * width));
    std::vector<float> scalar(m), packed(m * k * width), route_weights(m * k), logits(m * experts);
    std::vector<float> stats(m * groups), weights(width, .75f), probabilities(m * k);
    std::vector<Index> ids(m * k);
    for (auto *values : {&x, &slice_input, &scalar, &packed, &route_weights})
        for (auto &v : *values) v = f.sample();
    std::uniform_real_distribution<float> router_input(-2.f, 2.f);
    for (auto &v : logits) v = router_input(f.rng);
    const Tensor source(reinterpret_cast<Byte *>(x.data()), Type::f32, {m, groups, width}, {wide, width, 1});
    const Tensor target(reinterpret_cast<Byte *>(y.data()), Type::f32, {m, groups, width}, {wide, width, 1});
    const auto row_source = token_rows(source, 0, 1);
    const auto flat = matrix(x, Type::f32, m, wide), result = matrix(y, Type::f32, m, wide);
    const auto columns = matrix(scalar, Type::f32, m, 1);
    const auto narrow = matrix(y, Type::f32, m, width);
    const auto columns_in = matrix(x, Type::f32, m, width);
    const auto slice_in = matrix(slice_input, Type::f32, m, wide + 2 * width);
    const auto routes = matrix(route_weights, Type::f32, m, k);
    const auto router = matrix(logits, Type::f32, m, experts);
    const auto probs = matrix(probabilities, Type::f32, m, k);
    const auto top = matrix(ids, Type::i64, m, k);
    const auto stat = matrix(stats, Type::f32, m * groups, 1);
    const auto weight = matrix(weights, Type::f32, 1, width);
    norm_stats({source}, {stat}, -1, false);
    const auto fill = [&] { broadcast({columns}, {narrow}); };
    const auto repeat = [&] { broadcast({row_source}, {target}); };
    const auto multiply = [&] { mul({source, source}, {target}); };
    const auto addition = [&] { add({flat, flat}, {result}); };
    const auto crop = [&] { slice({slice_in}, {result}, {1}, {width}, {1}); };
    const auto activate = [&] { sigmoid({flat}, {result}); };
    const auto norm = [&] { norm_apply({source, stat, weight}, {target}, -1, 1e-5f, false); };
    const auto pack = [&] { return quantize(columns_in, false, "q8_0_rne_f32"); };
    const auto reduce_top = [&] { reduce_routed_down(packed, routes, narrow, m, k); };
    const auto route = [&] { routing({router}, {probs, top}, k, 1.f, "sigmoid", true); };
    const int iterations = m == 1 ? 101 : 9;
    const auto check = [&](std::string_view name, auto fn, Index count, auto expected) {
        fn();
        for (Index i = 0; i < count; ++i) ref[i] = expected(i);
        f.compare(std::span(y).first(count), std::span(ref).first(count));
        f.run(runs, fn, iterations, 3, name);
    };
    check("broadcast_scalar", fill, narrow.size(), [&](Index i) { return scalar[i / width]; });
    check("broadcast_rows", repeat, target.size(), [&](Index i) { return x[i % wide]; });
    check("mul", multiply, target.size(), [&](Index i) { return x[i] * x[i]; });
    check("add", addition, result.size(), [&](Index i) { return x[i] + x[i]; });
    check("slice", crop, result.size(), [&](Index i) { return slice_input[i / wide * (wide + 2 * width) + width + i % wide]; });
    check("sigmoid", activate, result.size(), [&](Index i) { return ftt::sigmoid(x[i]); });
    check("norm_apply", norm, target.size(), [&](Index i) {
        return x[i] * (1 / std::sqrt(stats[i / width] / width + 1e-5f)) * weights[i % width];
    });
    check("routed_down_reduction", reduce_top, narrow.size(), [&](Index i) {
        const Index row = i / width;
        float sum = 0;
        for (Index slot = 0; slot < k; ++slot)
            sum += packed[(row * k + slot) * width + i % width] * route_weights[row * k + slot];
        return sum;
    });
    const auto blocks = pack();
    for (Index i = 0; i < Index(blocks.size()); ++i) {
        const float *src = x.data() + i * 32;
        float peak = 0;
        for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(src[j]));
        const float scale = peak / 127, inverse = scale ? 1 / scale : 0;
        if (blocks[i].scale != scale || blocks[i].sum != 0) throw std::runtime_error("quantize metadata");
        for (int j = 0; j < 32; ++j)
            if (blocks[i].qs[j] != std::nearbyint(src[j] * inverse)) throw std::runtime_error("quantize bytes");
    }
    f.run(runs, pack, iterations, 3, "quantize");
    route();
    const auto check_routes = [&] {
        for (Index row = 0; row < m; ++row) {
            std::array<std::pair<float, Index>, experts> expected;
            for (Index j = 0; j < experts; ++j) expected[j] = {ftt::sigmoid(logits[row * experts + j]), j};
            std::partial_sort(expected.begin(), expected.begin() + k, expected.end(), [](auto a, auto b) {
                return a.first == b.first ? a.second < b.second : a.first > b.first;
            });
            float sum = 0;
            for (Index j = 0; j < k; ++j) sum += expected[j].first;
            for (Index j = 0; j < k; ++j) {
                f.top8_mismatches += ids[row * k + j] != expected[j].second;
                ref[row * k + j] = expected[j].first / sum;
            }
        }
        f.compare(probabilities, std::span(ref).first(probabilities.size()));
        if (f.top8_mismatches) throw std::runtime_error("router top-8 mismatch");
    };
    check_routes();
    f.run(runs, route, iterations, 3, "staged_routing");

    f.run(runs, [&] {
        fill(); repeat(); multiply(); addition(); crop(); activate(); norm(); pack(); reduce_top(); route();
    }, iterations, 3, "streaming_small_ops");

    // Adjacent logits can round to the same scalar score, including at the cutoff.
    std::fill_n(logits.data(), experts, -10.f);
    for (int j = 0; j < k + 2; ++j) logits[j] = 1.f + j * std::numeric_limits<float>::epsilon();
    route();
    check_routes();
}

void norms_small_ops(Fixture &f, Index m, int runs) {
    constexpr Index groups = 4, width = 2048, vocab = 248320;
    std::vector<float> x(m * groups * width), s(m * width), ref(s.size()), sliced(m * 2 * width);
    std::vector<float> slice_ref(sliced.size()), logits(vocab), norms(x.size()), norm_ref(x.size());
    std::vector<float> stats(m * groups), weights(width);
    std::vector<Index> chosen(1);
    for (auto &v : x) v = f.sample(.75f);
    for (auto &v : weights) v = .8f + f.sample(.25f);
    for (auto &v : logits) v = f.sample(.7f);
    logits[123447] = logits[224640] = 1.f;
    const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {m, groups, width}, {groups * width, width, 1});
    const Tensor slice_out(reinterpret_cast<Byte *>(sliced.data()), Type::f32, {m, 2, width}, {2 * width, width, 1});
    const auto stats_t = matrix(stats, Type::f32, m * groups, 1);
    const auto norm_t = matrix(norms, Type::f32, m * groups, width);
    const auto weights_t = matrix(weights, Type::f32, 1, width);
    const auto reduced = matrix(s, Type::f32, m, width);
    const auto logits_t = matrix(logits, Type::f32, 1, vocab), chosen_t = matrix(chosen, Type::i64, 1, 1);
    for (Index row = 0; row < m; ++row) {
        for (Index g = 0; g < groups; ++g) {
            const Index src = (row * groups + g) * width;
            float square = 0;
            for (Index j = 0; j < width; ++j) {
                const float v = x[src + j];
                square += v * v;
                ref[row * width + j] += v;
                if (g == 1 || g == 2) slice_ref[(row * 2 + g - 1) * width + j] = v;
            }
            const float inverse = 1.f / std::sqrt(square / width + 1e-5f);
            for (Index j = 0; j < width; ++j) norm_ref[src + j] = x[src + j] * inverse * weights[j];
        }
    }
    const auto run = [&] {
        norm_stats({input}, {stats_t}, -1, false);
        norm_apply({input, stats_t, weights_t}, {norm_t}, -1, 1e-5f, false);
        reduce_sum({input}, {reduced}, {1});
        slice({input}, {slice_out}, {1}, {1}, {1});
        greedy({logits_t}, {chosen_t});
    };
    run();
    f.compare(s, ref);
    f.compare(sliced, slice_ref);
    f.compare(norms, norm_ref);
    if (chosen[0] != 123447) throw std::runtime_error("greedy tie order");
    streaming_small_ops(f, m, runs);
    if (m == 1) decode_small_ops(f, runs);
    dense_fixture(f, m, runs, true, run);
}

// All sequence fixtures use contiguous token-major buffers.
Tensor token_rows(Tensor tensor, Index offset, Index count) {
    const Index item_size = tensor.type == Type::i64 ? 8
        : tensor.type == Type::f32 || tensor.type == Type::i32 ? 4 : 2;
    tensor.data += offset * tensor.stride[0] * item_size;
    tensor.shape[0] = count;
    return tensor;
}

void ple_sequence_parity(Fixture &f, Index m) {
    constexpr Index width = 8192, dilation = 3, taps = 4, past = (taps - 1) * dilation;
    std::vector<float> x(m * width), residual(x.size()), history(past * width), next(history.size());
    std::vector<float> y(x.size()), ref(x.size()), history_ref(history.size());
    std::vector<std::uint16_t> weight(width * taps);
    for (auto &v : x) v = f.sample(.5f);
    for (auto &v : residual) v = f.sample(.2f);
    for (auto &v : history) v = f.sample(.5f);
    for (auto &v : weight) v = std::bit_cast<std::uint16_t>(ftt::to_bfloat16(f.sample(.5f)));
    const auto source = [&](Index row, Index channel) {
        return row < 0 ? history[(past + row) * width + channel] : x[row * width + channel];
    };
    for (Index row = 0; row < m; ++row) {
        for (Index j = 0; j < width; ++j) {
            float sum = 0;
            for (Index tap = 0; tap < taps; ++tap) {
                const float w = ftt::to_float(std::bit_cast<ftt::bfloat16_t>(weight[j * taps + tap]));
                sum = std::fma(source(row - (taps - 1 - tap) * dilation, j), w, sum);
            }
            const Index at = row * width + j;
            ref[at] = ftt::silu(sum) + residual[at];
        }
    }
    for (Index row = 0; row < past; ++row) {
        for (Index j = 0; j < width; ++j) history_ref[row * width + j] = source(m + row - past, j);
    }
    const Tensor w(reinterpret_cast<Byte *>(weight.data()), Type::bf16, {width, 1, taps}, {taps, taps, 1});
    const auto x_t = matrix(x, Type::f32, m, width), y_t = matrix(y, Type::f32, m, width);
    const auto history_t = matrix(history, Type::f32, past, width), next_t = matrix(next, Type::f32, past, width);
    const auto residual_t = matrix(residual, Type::f32, m, width);
    ple_short_conv({x_t, history_t, w, residual_t}, {y_t, next_t}, dilation);
    f.compare(y, ref);
    f.compare(next, history_ref);
    if (m == 16) {
        auto scan_history = history;
        std::vector<float> scan(y.size());
        const auto scan_t = matrix(scan, Type::f32, m, width);
        const auto scan_history_t = matrix(scan_history, Type::f32, past, width);
        for (Index row = 0; row < m; ++row) {
            ple_short_conv({token_rows(x_t, row, 1), scan_history_t, w, token_rows(residual_t, row, 1)},
                           {token_rows(scan_t, row, 1), scan_history_t}, dilation);
        }
        f.compare_scan("ple_short_conv", y, scan);
        f.compare_scan("ple_history", next, scan_history);
    }
    ple_short_conv({x_t, history_t, w, residual_t}, {y_t, history_t}, dilation);
    f.compare(y, ref);
    f.compare(history, history_ref);
}

void streaming_scan_parity(Fixture &f) {
    constexpr Index m = 16, width = 8192;
    std::vector<float> x(m * width), y(x.size()), scan(x.size()), scales(m);
    for (auto &v : x) v = f.sample(.75f);
    for (auto &v : scales) v = f.sample(.75f);
    const auto src = matrix(x, Type::f32, m, width), dst = matrix(y, Type::f32, m, width);
    const auto step = matrix(scan, Type::f32, m, width), scalar = matrix(scales, Type::f32, m, 1);
    const auto compare = [&](std::string_view name, auto op, const Tensor &input, const Tensor &output) {
        auto scan_out = output;
        scan_out.data = step.data;
        op(input, output, scalar);
        for (Index i = 0; i < m; ++i)
            op(token_rows(input, i, 1), token_rows(scan_out, i, 1), token_rows(scalar, i, 1));
        f.compare_scan(name, std::span(y).first(output.size()), std::span(scan).first(output.size()));
    };
    compare("mul", [](auto in, auto out, auto rhs) { mul({in, rhs}, {out}); }, src, dst);
    compare("add", [](auto in, auto out, auto rhs) { add({in, rhs}, {out}); }, src, dst);
    compare("broadcast", [](auto in, auto out, auto) { broadcast({in}, {out}); }, scalar, dst);
    compare("slice", [](auto in, auto out, auto) { slice({in}, {out}, {1}, {17}, {1}); },
            src, matrix(y, Type::f32, m, width - 32));
    compare("reduce_sum", [](auto in, auto out, auto) { reduce_sum({in}, {out}, {-1}); },
            src, matrix(y, Type::f32, m, 1));
    for (const auto mode : {"q8_0_rne_f32", "q8_1_rne_hp", "ggml_q8_1"}) {
        const bool q4 = std::string_view(mode) != "q8_0_rne_f32";
        const auto batch = quantize(src, q4, mode);
        const std::vector<ActivationBlock> expected(batch.begin(), batch.end());
        for (Index row = 0; row < m; ++row) {
            const auto actual = quantize(token_rows(src, row, 1), q4, mode);
            for (Index i = 0; i < Index(actual.size()); ++i) {
                const auto &want = expected[row * actual.size() + i];
                if (std::bit_cast<std::uint32_t>(actual[i].scale) != std::bit_cast<std::uint32_t>(want.scale) ||
                    actual[i].sum != want.sum || std::memcmp(actual[i].qs, want.qs, sizeof(want.qs)))
                    throw std::runtime_error("quantize scan parity");
            }
        }
    }
    f.scan_parity.emplace_back("quantize", std::pair{0., 1.});
}

// Match the model's 16 query heads, 2 KV heads, 256 channels and page size.
void paged_sequence(Fixture &f, Index m, int runs, const std::function<void()> &gdn,
                    const std::function<void()> &convolution, const std::function<void()> &sparse) {
    constexpr Index heads = 16, kv_heads = 2, width = 256, page = 256, index_width = 128, index_heads = 4;
    constexpr Index qwidth = heads * width, kv_width = kv_heads * width, rotary_width = 64, budget = 2048;
    constexpr float epsilon = 1e-6f, score_scale = 0.0625f;
    const Index pages = (m + page - 1) / page, slot = page * kv_width;
    std::vector<float> q(m * qwidth), query(q.size()), query_ref(q.size()), gate(q.size()), output(q.size()), ref(q.size());
    std::vector<float> k(m * kv_width), v(k.size()), w(width), cosine(m * rotary_width), sine(cosine.size());
    std::vector<_Float16> cache(pages * 2 * slot);
    std::vector<std::uint16_t> index_query(m * index_heads * index_width), index_cache(pages * 2 * page * index_width);
    std::vector<float> index_norm(index_width, 1.f);
    std::vector<float> index_key(m * index_width);
    for (auto &x : index_key) x = f.sample(.4f);
    for (auto &x : index_query) x = std::bit_cast<std::uint16_t>(ftt::to_bfloat16(f.sample(.4f)));
    std::vector<std::int32_t> indices(m * (budget + 3)), blocks(pages), starts(2), length(1);
    std::vector<Index> mapping(1);
    for (auto &x : q) x = f.sample(.4f);
    for (auto &x : gate) x = f.sample(.6f);
    for (auto &x : k) x = f.sample(.5f);
    for (auto &x : v) x = f.sample(.5f);
    for (auto &x : w) x = f.sample(.1f);
    for (Index row = 0; row < m; ++row) {
        for (Index j = 0; j < rotary_width; ++j) {
            const float angle = float(row) * float(std::pow(1e7, -2. * (j % (rotary_width / 2)) / rotary_width));
            cosine[row * rotary_width + j] = std::cos(angle);
            sine[row * rotary_width + j] = std::sin(angle);
        }
    }
    for (Index i = 0; i < pages; ++i) blocks[i] = pages - 1 - i;
    const Tensor kv(reinterpret_cast<Byte *>(cache.data()), Type::f16,
                    {pages, 1, 2, page, kv_heads, width}, {2 * slot, 2 * slot, slot, kv_width, width, 1});
    const Tensor indexed(reinterpret_cast<Byte *>(index_cache.data()), Type::bf16,
                         {pages, 1, 2, page, 1, index_width},
                         {2 * page * index_width, 2 * page * index_width, page * index_width,
                          index_width, index_width, 1});
    const Tensor gate_t(reinterpret_cast<Byte *>(gate.data()), Type::f32, {m, heads, width}, {qwidth, width, 1});
    const auto query_t = matrix(query, Type::f32, m, qwidth), q_t = matrix(q, Type::f32, m, qwidth);
    const auto k_t = matrix(k, Type::f32, m, kv_width), v_t = matrix(v, Type::f32, m, kv_width);
    const auto ix = matrix(indices, Type::i32, m, budget + 3);
    const auto blocks_t = matrix(blocks, Type::i32, 1, pages), starts_t = matrix(starts, Type::i32, 1, 2);
    const auto length_t = matrix(length, Type::i32, 1, 1), mapping_t = matrix(mapping, Type::i64, 1, 1);
    const auto w_t = matrix(w, Type::f32, 1, width), norm_t = matrix(index_norm, Type::f32, 1, index_width);
    const auto cos_t = matrix(cosine, Type::f32, m, rotary_width), sin_t = matrix(sine, Type::f32, m, rotary_width);
    const Tensor index_q(reinterpret_cast<Byte *>(index_query.data()), Type::bf16,
                         {m, index_heads, index_width}, {index_heads * index_width, index_width, 1});
    const auto out = matrix(output, Type::f32, m, qwidth), zero = Tensor::scalar(0), one = Tensor::scalar(1);
    const auto index_k = matrix(index_key, Type::f32, m, index_width);
    const auto sequence_at = [&](Index offset, Index count, Index limit) {
        const auto base = Tensor::scalar(offset);
        const auto selection = token_rows(ix, offset, count);
        const auto q_out = token_rows(query_t, offset, count);
        norm_rope({token_rows(q_t, offset, count), w_t, token_rows(cos_t, offset, count),
                   token_rows(sin_t, offset, count)}, {q_out}, epsilon, rotary_width, 1.f);
        cache_update({token_rows(k_t, offset, count), kv, starts_t, base, mapping_t, blocks_t, zero, zero},
                     {kv, starts_t, length_t, mapping_t}, "key");
        cache_update({token_rows(v_t, offset, count), kv, starts_t, base, mapping_t, blocks_t, zero, one},
                     {kv, starts_t, length_t, mapping_t}, "value");
        cache_update({token_rows(index_k, offset, count), indexed, starts_t, base, mapping_t, blocks_t, zero, zero},
                     {indexed, starts_t, length_t, mapping_t}, "key");
        qsa({token_rows(index_q, offset, count), indexed, starts_t, length_t, mapping_t, blocks_t, zero, norm_t},
            {selection}, 4, limit, rotary_width, 1e7, epsilon);
        attention({q_out, selection, kv, starts_t, length_t, mapping_t, blocks_t, zero,
                   token_rows(gate_t, offset, count)}, {token_rows(out, offset, count)}, score_scale);
    };
    const auto run = [&] { sequence_at(0, m, budget); };
    run();
    if (mapping[0] != 0 || length[0] != m || starts[0] != 0 || starts[1] != m) {
        throw std::runtime_error("paged cache metadata");
    }
    for (Index row = 0; row < m; ++row) {
        for (Index i = 0; i < ix.width(); ++i) {
            if (indices[row * ix.width() + i] != (i <= row ? i : -1)) {
                throw std::runtime_error("QSA dense prefix");
            }
        }
        for (Index j = 0; j < kv_width; ++j) {
            const Index at = blocks[row / page] * 2 * slot + row % page * kv_width + j;
            if (cache[at] != _Float16(k[row * kv_width + j]) ||
                cache[at + slot] != _Float16(v[row * kv_width + j])) {
                throw std::runtime_error("paged FP16 conversion");
            }
        }
        for (Index head = 0; head < heads; ++head) {
            const Index at = row * qwidth + head * width;
            float square = 0, normalized[width];
            for (Index j = 0; j < width; ++j) square += q[at + j] * q[at + j];
            const float inverse = 1.f / std::sqrt(square / width + epsilon);
            for (Index j = 0; j < width; ++j) normalized[j] = (q[at + j] * inverse) * (w[j] + 1.f);
            for (Index j = 0; j < width; ++j) {
                query_ref[at + j] = normalized[j];
                if (j < rotary_width) {
                    constexpr Index half = rotary_width / 2;
                    const Index phase = row * rotary_width + j;
                    query_ref[at + j] = normalized[j] * cosine[phase] +
                        (j < half ? -1 : 1) * normalized[(j + half) % rotary_width] * sine[phase];
                }
            }
            const Index kv_head = head / (heads / kv_heads);
            double result[width]{}, normalizer = 0;
            for (Index i = 0; i <= row; ++i) {
                const Index pos = blocks[i / page] * 2 * slot + i % page * kv_width + kv_head * width;
                double score = 0;
                for (Index j = 0; j < width; ++j) score += query_ref[at + j] * double(cache[pos + j]);
                const double prob = std::exp(score * score_scale);
                normalizer += prob;
                for (Index j = 0; j < width; ++j) result[j] += prob * double(cache[pos + slot + j]);
            }
            for (Index j = 0; j < width; ++j) {
                ref[at + j] = float(result[j] / normalizer) * ftt::sigmoid(gate[at + j]);
            }
        }
    }
    f.compare(query, query_ref);
    f.compare(output, ref);
    if (m == 16) {
        for (const Index limit : {budget, Index{8}}) {
            sequence_at(0, m, limit);
            const auto prefill_query = query, prefill_out = output;
            const auto prefill_indices = indices;
            const auto prefill_cache = cache;
            const auto prefill_index_cache = index_cache;
            std::fill(cache.begin(), cache.end(), _Float16(0));
            std::fill(index_cache.begin(), index_cache.end(), std::uint16_t{0});
            for (Index row = 0; row < m; ++row) {
                sequence_at(row, 1, limit);
                if (mapping[0] != row || length[0] != row + 1 || starts[0] != 0 || starts[1] != 1) {
                    throw std::runtime_error("token scan cache metadata");
                }
            }
            if (cache != prefill_cache || index_cache != prefill_index_cache || indices != prefill_indices) {
                throw std::runtime_error("paged cache or QSA index scan parity");
            }
            if (limit == budget) f.compare_scan("norm_rope", prefill_query, query);
            f.compare_scan(limit == budget ? "paged_qsa_dense" : "paged_qsa_sparse", prefill_out, output);
        }
    }
    const int iterations = m == 1 ? 9 : 3;
    f.run(runs, gdn, iterations, 2, "gdn_recurrent");
    f.run(runs, convolution, iterations, 2, "gdn_convolution");
    f.run(runs, run, iterations, 2, "paged_qsa");
    f.run(runs, [&] { gdn(); convolution(); sparse(); run(); }, iterations, 2);
}

void sequence(Fixture &f, Index m, int runs) {
    constexpr Index kd = 128, vd = 128, key_heads = 16, heads = 32, hidden = 2048;
    constexpr Index qwidth = key_heads * kd, vwidth = heads * vd, qkv_width = 2 * qwidth + vwidth;
    constexpr float qk_epsilon = 1e-6f, epsilon = 1e-6f;
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (m == 512) {
        auto *stream = ftt::arch::a100_stream();
        if (!stream) throw std::runtime_error("GDN prefill requires eight A100 workers");
        std::array<bool, 8> ready{};
        auto work = ftt::arch::launch_a100(*stream, 0, 8, [&](Index, Index, spert::Context *ctx) {
            const auto shared = ctx->shared_buffer();
            ready[ctx->program_id()] = shared.data && shared.size >= (kd * vd + 32 * (2 * kd + 3 * vd)) * sizeof(float);
        });
        if (!work.valid() || work.sync() != spert::Status::Ok ||
            !std::all_of(ready.begin(), ready.end(), [](bool worker) { return worker; })) {
            throw std::runtime_error("GDN prefill TCM is unavailable");
        }
    }
#endif
    std::vector<float> qkv(m * qkv_width), z(m * vwidth), x(m * hidden), w(vd), a_log(heads), bias(heads);
    std::vector<std::uint16_t> a(heads * hidden), b(heads * hidden);
    std::vector<float> initial(heads * kd * vd), state(initial.size()), state_ref(initial.size());
    std::vector<float> output(m * vwidth), ref(output.size());
    for (auto &v : qkv) v = f.sample(.25f);
    for (auto &v : z) v = f.sample(.9f);
    for (auto &v : x) v = f.sample(.125f);
    for (auto &v : w) v = .9f + f.sample(.2f);
    for (auto &v : a) v = std::bit_cast<std::uint16_t>(ftt::to_bfloat16(f.sample(.08f)));
    for (auto &v : b) v = std::bit_cast<std::uint16_t>(ftt::to_bfloat16(f.sample(.08f)));
    for (auto &v : a_log) v = -2.5f + f.sample(.5f);
    for (auto &v : bias) v = f.sample(.8f);
    a_log[0] = 10.f; // The decay product may underflow.
    for (auto &v : initial) v = f.sample(.1f);
    state_ref = initial;
    for (Index head = 0; head < heads; ++head) {
        auto *state_row = state_ref.data() + head * kd * vd;
        for (Index row = 0; row < m; ++row) {
            const auto *base = qkv.data() + row * qkv_width;
            float q[kd], k[kd], delta[vd]{}, result[vd]{};
            float qq = 0, kk = 0;
            for (Index i = 0; i < kd; ++i) {
                q[i] = base[(head % key_heads) * kd + i];
                k[i] = base[qwidth + (head % key_heads) * kd + i];
                qq += q[i] * q[i];
                kk += k[i] * k[i];
            }
            const float qi = 1 / std::sqrt(qq + qk_epsilon), ki = 1 / std::sqrt(kk + qk_epsilon);
            for (Index i = 0; i < kd; ++i) {
                q[i] = q[i] * qi / std::sqrt(float(kd));
                k[i] *= ki;
            }
            float ap = 0, bp = 0;
            for (Index i = 0; i < hidden; ++i) {
                const float v = x[row * hidden + i];
                ap += v * ftt::to_float(std::bit_cast<ftt::bfloat16_t>(a[head * hidden + i]));
                bp += v * ftt::to_float(std::bit_cast<ftt::bfloat16_t>(b[head * hidden + i]));
            }
            const float dt = ap + bias[head];
            const float decay = std::exp(-std::exp(a_log[head]) * std::log1p(std::exp(dt)));
            const float beta = ftt::sigmoid(bp);
            for (Index i = 0; i < kd; ++i) {
                for (Index j = 0; j < vd; ++j) {
                    auto &entry = state_row[i * vd + j];
                    entry *= decay;
                    delta[j] += k[i] * entry;
                }
            }
            for (Index j = 0; j < vd; ++j) delta[j] = (base[2 * qwidth + head * vd + j] - delta[j]) * beta;
            for (Index i = 0; i < kd; ++i) {
                for (Index j = 0; j < vd; ++j) {
                    auto &entry = state_row[i * vd + j];
                    entry += k[i] * delta[j];
                    result[j] += q[i] * entry;
                }
            }
            float square = 0;
            for (float v : result) square += v * v;
            const float inverse = 1 / std::sqrt(square / vd + epsilon);
            const Index offset = row * vwidth + head * vd;
            for (Index j = 0; j < vd; ++j) ref[offset + j] = result[j] * inverse * w[j] * ftt::sigmoid(z[offset + j]);
        }
    }
    const Tensor recurrent_state(reinterpret_cast<Byte *>(state.data()), Type::f32, {1, heads, kd, vd / 4, 4},
                                 {heads * kd * vd, kd * vd, vd, 4, 1});
    const auto zero = Tensor::scalar(0);
    const auto gdn_at = [&](const Tensor &input, const Tensor &result, Index row, Index count) {
        gdn_recurrent({zero, recurrent_state, token_rows(input, row, count),
                       token_rows(matrix(z, Type::f32, m, vwidth), row, count),
                       token_rows(matrix(x, Type::f32, m, hidden), row, count),
                       matrix(b, Type::bf16, heads, hidden), matrix(a, Type::bf16, heads, hidden),
                       matrix(a_log, Type::f32, 1, heads), matrix(bias, Type::f32, 1, heads),
                       matrix(w, Type::f32, 1, vd)},
                      {token_rows(result, row, count), zero, recurrent_state},
                      key_heads, heads, kd, vd, qk_epsilon, epsilon, "tiled", "sigmoid", "add", false);
    };
    const auto output_t = matrix(output, Type::f32, m, vwidth);
    const auto qkv_t = matrix(qkv, Type::f32, m, qkv_width);
    const auto gdn = [&] { gdn_at(qkv_t, output_t, 0, m); };
    std::copy(initial.begin(), initial.end(), state.begin());
    gdn();
    f.compare(output, ref);
    f.compare(state, state_ref);
    // One paged head with a causal prefix, canonical group ranking and
    // a separate reference for the attention softmax.
    constexpr Index width = 4, ratio = 4, base = 12, budget = 8;
    const Index length = base + m, page = length;
    std::vector<float> cache(2 * page * width), query(m * width), gate(m * width), att(m * width), att_ref(att.size()), norm(width);
    std::vector<Index> indices(m * (budget + ratio)), block{0};
    for (auto &x : cache) x = f.sample(.22f);
    for (auto &x : query) x = f.sample(.5f);
    for (auto &x : gate) x = f.sample(.6f);
    const Tensor kv(reinterpret_cast<Byte *>(cache.data()), Type::f32, {1, 1, 2, page, 1, width},
                    {2 * page * width, 2 * page * width, page * width, width, width, 1});
    const Tensor gate_t(reinterpret_cast<Byte *>(gate.data()), Type::f32, {m, 1, width}, {width, width, 1});
    const auto ix = matrix(indices, Type::i64, m, budget + ratio);
    const auto blocks_t = matrix(block, Type::i64, 1, 1), norm_t = matrix(norm, Type::f32, 1, width);
    const auto q_t = matrix(query, Type::f32, m, width), out = matrix(att, Type::f32, m, width);
    const auto map = Tensor::scalar(base);
    constexpr Index channels = 8192, lanes = 8, taps = 4;
    constexpr Index packs = channels / lanes, pack_stride = (taps - 1) * lanes;
    std::vector<float> conv_in(m * channels), conv_out(conv_in.size()), conv_ref(conv_in.size());
    std::vector<float> conv_w(channels * taps), history((taps - 1) * channels), next(history.size()), next_ref(history.size());
    for (auto &x : conv_in) x = f.sample(.5f);
    for (auto &x : conv_w) x = f.sample(.5f);
    for (auto &x : history) x = f.sample(.5f);
    const Tensor history_t(reinterpret_cast<Byte *>(history.data()), Type::f32, {1, packs, taps - 1, lanes},
                           {packs * pack_stride, pack_stride, lanes, 1});
    Tensor next_t = history_t;
    next_t.data = reinterpret_cast<Byte *>(next.data());
    const auto conv_x = matrix(conv_in, Type::f32, m, channels), conv_y = matrix(conv_out, Type::f32, m, channels);
    const Tensor conv_weight(reinterpret_cast<Byte *>(conv_w.data()), Type::f32,
                             {channels, 1, taps}, {taps, taps, 1});
    for (Index j = 0; j < channels; ++j) {
        std::array<float, taps> window{};
        const Index at = j / lanes * pack_stride + j % lanes;
        for (Index t = 0; t < taps - 1; ++t) window[t] = history[at + t * lanes];
        for (Index row = 0; row < m; ++row) {
            window.back() = conv_in[row * channels + j];
            float value = 0;
            for (Index t = 0; t < taps; ++t) value = std::fma(window[t], conv_w[j * taps + t], value);
            conv_ref[row * channels + j] = ftt::silu(value);
            std::rotate(window.begin(), window.begin() + 1, window.end());
        }
        for (Index t = 0; t < taps - 1; ++t) next_ref[at + t * lanes] = window[t];
    }
    const auto convolution = [&] {
        gdn_convolution({conv_x, history_t, zero, conv_weight}, {conv_y, next_t}, taps, "chronological");
    };
    const auto index_and_attend = [&] {
        qsa({q_t, kv, zero, zero, map, blocks_t, zero, norm_t}, {ix}, ratio, budget, width, 10000, 1e-5f);
        attention({q_t, ix, kv, zero, zero, map, blocks_t, zero, gate_t}, {out}, .5f);
    };
    convolution();
    index_and_attend();
    for (Index r = 0; r < m; ++r) {
        const Index groups = (base + r + 1) / ratio;
        std::vector<std::pair<float, Index>> scores;
        for (Index group = 0; group < groups; ++group) {
            const auto bf16 = [](float v) { return ftt::to_float(ftt::to_bfloat16(v)); };
            float key[width]{}, square = 0;
            for (Index j = 0; j < width; ++j) {
                for (Index t = 0; t < ratio; ++t) key[j] += cache[(group * ratio + t) * width + j];
                key[j] = bf16(key[j] / ratio);
                square += key[j] * key[j];
            }
            const float inv = 1.f / std::sqrt(square / width + 1e-5f);
            for (auto &v : key) v = bf16(v * inv);
            float score = 0;
            for (Index j = 0; j < width; ++j) {
                const float angle = float(group * ratio) * float(std::pow(10000., -2. * (j % 2) / width));
                const float component = key[j] * std::cos(angle) + (j < 2 ? -1 : 1) * key[(j + 2) % width] * std::sin(angle);
                score += query[r * width + j] * bf16(component);
            }
            scores.emplace_back(-std::max(score, 0.f), group);
        }
        std::sort(scores.begin(), scores.end());
        const Index complete = std::min<Index>(groups, budget / ratio);
        for (Index group = 0; group < complete; ++group) {
            const Index expected = groups * ratio > budget ? scores[group].second : group;
            for (Index i = 0; i < ratio; ++i) {
                if (ix.integer(r * ix.width() + group * ratio + i) != expected * ratio + i) {
                    throw std::runtime_error("QSA group ranking");
                }
            }
        }
    }
    for (Index r = 0; r < m; ++r) {
        double sum = 0, reference[width]{};
        for (Index i = 0; i < ix.width(); ++i) {
            const Index token = ix.integer(r * ix.width() + i);
            if (token < 0) continue;
            if (token >= base + r + 1) throw std::runtime_error("noncausal QSA token");
            double score = 0;
            for (Index k = 0; k < width; ++k) score += double(query[r * width + k]) * cache[token * width + k];
            const double p = std::exp(score * .5);
            sum += p;
            for (Index k = 0; k < width; ++k) reference[k] += p * cache[(page + token) * width + k];
        }
        for (Index k = 0; k < width; ++k) {
            att_ref[r * width + k] = (reference[k] / sum) * ftt::sigmoid(gate[r * width + k]);
        }
    }
    f.compare(att, att_ref);
    f.compare(conv_out, conv_ref);
    f.compare(next, next_ref);
    if (m == 16) {
        auto scan_history = history;
        Tensor scan_history_t = history_t;
        scan_history_t.data = reinterpret_cast<Byte *>(scan_history.data());
        std::vector<float> scan_conv(conv_out.size()), scan_gdn(output.size());
        const auto scan_conv_t = matrix(scan_conv, Type::f32, m, channels);
        const auto scan_gdn_t = matrix(scan_gdn, Type::f32, m, vwidth);
        std::copy(initial.begin(), initial.end(), state.begin());
        gdn_at(conv_y, output_t, 0, m);
        const auto prefill_state = state;
        std::copy(initial.begin(), initial.end(), state.begin());
        for (Index row = 0; row < m; ++row) {
            gdn_convolution({token_rows(conv_x, row, 1), scan_history_t, zero, conv_weight},
                            {token_rows(scan_conv_t, row, 1), scan_history_t}, taps, "chronological");
            gdn_at(scan_conv_t, scan_gdn_t, row, 1);
        }
        f.compare_scan("gdn_convolution", conv_out, scan_conv);
        f.compare_scan("gdn_history", next, scan_history);
        f.compare_scan("gdn_recurrent", output, scan_gdn);
        f.compare_scan("gdn_recurrent_state", prefill_state, state);
        if (output != scan_gdn || state != prefill_state) {
            throw std::runtime_error("GDN sequential path is not bit-exact");
        }
    }
    gdn_convolution({conv_x, history_t, zero, conv_weight}, {conv_y, history_t}, taps, "chronological");
    f.compare(conv_out, conv_ref);
    f.compare(history, next_ref);
    ple_sequence_parity(f, m);
    if (m == 16) streaming_scan_parity(f);
#if defined(FTT_RVV)
    if (m == 1) q8(f, 1, 4096, 2048, runs, "attn_out_q8", gdn);
#endif
    paged_sequence(f, m, runs, gdn, convolution, index_and_attend);
}

#endif

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) return 2;
    const std::string_view unit = argv[1];
    const int m = std::atoi(argv[2]), runs = std::atoi(argv[3]);
    const bool q8_unit = unit.starts_with("k3_q8_0_");
    if ((m != 1 && m != 512 && !(m == 16 && (unit == "k3_gdn_qsa_seq" || q8_unit))) || runs < 3) return 2;
    std::cout.precision(12);
    try {
        thread_pool_parity();
        if (argc == 5 && (q8_unit || unit == "k3_q4k_moe")) {
            std::array<std::atomic<int>, 8> counts{};
            if (!ftt::arch::parallel_for_a100(0, 8, [&](Index i, int core) {
                    ++counts.at(i);
                    if (core < 0 || core >= 8) throw std::runtime_error("A100 core index");
                }) || std::any_of(counts.begin(), counts.end(), [](const auto &i) { return i != 1; })) {
                throw std::runtime_error("A100 dispatch is unavailable or incomplete");
            }
        }
        Fixture fixture;
        if (unit == "k3_gdn_qsa_seq" || unit == "k3_norms_hc_fusion") fixture.cosine_floor = .999999;
#if !defined(FLAGMEGA_BENCH_Q8_ONLY) && !defined(FLAGMEGA_BENCH_SEQ_ONLY)
        if (unit == "k3_q4k_moe") {
            const bool full = argc == 5 && std::string_view(argv[4]) == "full";
            q4_extremes(fixture);
            q4(fixture, 1, 256, 37, 100, 16, 0);
            q4(fixture, 19, 256, 100, 37, 16, 0);
            q4(fixture, m, full ? 2048 : 256, full ? 512 : 37, full ? 2048 : 100, full ? 256 : 16, runs);
            return fixture.max_abs > 1e-4 || fixture.cosine < fixture.cosine_floor;
        }
#endif
#if !defined(FLAGMEGA_BENCH_Q4_ONLY)
#if !defined(FLAGMEGA_BENCH_SEQ_ONLY)
        if (q8_unit) {
            q8(fixture, 9, 128, 37, 0);
            const auto rng = fixture.rng;
            q8(fixture, 1, 2048, 65, 0);
            fixture.rng = rng;
            const bool full = argc == 5 && std::string_view(argv[4]) == "full";
            const Index k = unit == "k3_q8_0_model_attn_out" ? 4096 : 2048;
            const Index n = unit == "k3_q8_0_lm_head" ? 248320
                          : unit == "k3_q8_0_qg" ? 8192
                          : unit == "k3_q8_0_attn_out" ? 4096
                          : unit == "k3_q8_0_model_attn_out" ? 2048 : 12288;
            q8(fixture, m, full ? k : 128, full ? n : 37, runs);
        } else
#endif
#if !defined(FLAGMEGA_BENCH_Q8_ONLY)
        if (unit == "k3_bf16_f32_linear") dense_fixture(fixture, m, runs, false);
        else if (unit == "k3_gdn_qsa_seq") sequence(fixture, m, runs);
        else if (unit == "k3_norms_hc_fusion") norms_small_ops(fixture, m, runs);
        else return 2;
#else
        return 2;
#endif
        return fixture.max_abs > 1e-4 || fixture.cosine < fixture.cosine_floor;
#else
        return 2;
#endif
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
