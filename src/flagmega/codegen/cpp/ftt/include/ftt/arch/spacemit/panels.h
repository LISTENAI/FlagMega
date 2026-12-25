#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "primitive_ops.h"

namespace ftt::k3 {
inline constexpr int panel_n = 8;
inline constexpr int q4_panel_n = 32;
inline constexpr int q8_panel_n = 32;
inline constexpr int tile_m = 4;

struct alignas(64) Q4PanelV2 {
    _Float16 d[q4_panel_n];
    _Float16 dmin[q4_panel_n];
    std::uint8_t scale[8][q4_panel_n];
    std::uint8_t min[8][q4_panel_n];
    // Each IME2 register holds eight output rows of 32 packed K values.
    std::uint8_t qs[8][q4_panel_n][16];
};
static_assert(sizeof(Q4PanelV2) == q4_panel_n * 148);
static_assert(offsetof(Q4PanelV2, dmin) == 64 && offsetof(Q4PanelV2, scale) == 128 &&
              offsetof(Q4PanelV2, min) == 384 && offsetof(Q4PanelV2, qs) == 640);

struct alignas(64) Q8PanelV2 {
    _Float16 scale[q8_panel_n];
    // Each IME2 register holds eight rows of 16 consecutive K values.
    std::int8_t qs[4][2][8][16];
};

static_assert(sizeof(Q8PanelV2) == q8_panel_n * 34);
static_assert(offsetof(Q8PanelV2, qs) == 64);

// Tensor::panel is opaque. Dense Q8 uses bit 2 of its 64-byte aligned
// storage, while the BF16 outer and IME2 descriptor tags use bits 0 and 1.
inline const void *tag_dense_q8_panel(const Q8PanelV2 *packed) {
    return packed ? reinterpret_cast<const void *>(reinterpret_cast<std::uintptr_t>(packed) | 4) : nullptr;
}

inline constexpr int q8_hc_down_cols = 8 * q8_panel_n;
inline constexpr int q8_hc_down_blocks = 256;
inline constexpr int q8_block_bytes = 34;
inline constexpr auto q8_hc_down_panel_bytes = 9 * q8_hc_down_blocks * sizeof(Q8PanelV2);

inline constexpr std::size_t q8_hc_down_tail_bytes(std::int64_t cols, std::int64_t blocks) {
    return blocks == q8_hc_down_blocks && cols > q8_hc_down_cols && cols < q8_hc_down_cols + q8_panel_n
        ? (cols - q8_hc_down_cols) * blocks * q8_block_bytes : 0;
}

// The low bits encode the tail width in the registry key. The pointer passed
// through the launcher and all nine Q8PanelV2 tiles retain their original ABI.
struct Q8CompactTailRegistry {
    static constexpr std::size_t capacity = 128;
    std::array<std::atomic<std::uintptr_t>, capacity> slots{};

    static std::uintptr_t key(const Q8PanelV2 *packed, int cols) {
        return reinterpret_cast<std::uintptr_t>(packed) | (cols - q8_hc_down_cols);
    }

    static std::size_t slot(std::uintptr_t key, std::size_t probe) {
        return ((key >> 6 ^ key >> 14 ^ key >> 22) + probe) % capacity;
    }
};

inline Q8CompactTailRegistry q8_compact_tails;
inline std::atomic<const Q8CompactTailRegistry *> q8_compact_tail_source{&q8_compact_tails};

// Runner and native bucket libraries have separate ELF symbol scopes.
extern "C" [[gnu::used, gnu::visibility("default")]] inline void
flagmega_k3_bind_q8_compact_tails(const Q8CompactTailRegistry *registry) {
    q8_compact_tail_source.store(registry, std::memory_order_release);
}

class Q8CompactTailRegistration {
public:
    Q8CompactTailRegistration() = default;
    Q8CompactTailRegistration(const Q8CompactTailRegistration &) = delete;
    Q8CompactTailRegistration &operator=(const Q8CompactTailRegistration &) = delete;

    void attach(const void *data, std::size_t size, int cols, int blocks) {
        const auto tail_bytes = q8_hc_down_tail_bytes(cols, blocks);
        if (entry_ || !data || !tail_bytes || size != q8_hc_down_panel_bytes + tail_bytes ||
            reinterpret_cast<std::uintptr_t>(data) % alignof(Q8PanelV2)) return;
        const auto key = Q8CompactTailRegistry::key(static_cast<const Q8PanelV2 *>(data), cols);
        for (std::size_t probe = 0; probe < Q8CompactTailRegistry::capacity; ++probe) {
            auto &entry = q8_compact_tails.slots[Q8CompactTailRegistry::slot(key, probe)];
            std::uintptr_t empty = 0;
            if (entry.compare_exchange_strong(empty, key, std::memory_order_release, std::memory_order_relaxed)) {
                entry_ = &entry;
                break;
            }
        }
    }

    void reset() {
        if (entry_) {
            entry_->store(0, std::memory_order_release);
            entry_ = nullptr;
        }
    }
    ~Q8CompactTailRegistration() { reset(); }

private:
    std::atomic<std::uintptr_t> *entry_ = nullptr;
};

inline const std::uint8_t *q8_hc_down_compact_tail_ptr(const Q8PanelV2 *packed, int cols, int blocks) {
    if (!packed || !q8_hc_down_tail_bytes(cols, blocks)) return nullptr;
    const auto key = Q8CompactTailRegistry::key(packed, cols);
    const auto &registry = *q8_compact_tail_source.load(std::memory_order_acquire);
    for (std::size_t probe = 0; probe < Q8CompactTailRegistry::capacity; ++probe) {
        if (registry.slots[registry.slot(key, probe)].load(std::memory_order_acquire) == key)
            return reinterpret_cast<const std::uint8_t *>(packed) + q8_hc_down_panel_bytes;
    }
    return nullptr;
}

inline void pack_q4(Q4PanelV2 &out, const std::uint8_t *input, std::int64_t stride, int lanes) {
    if (lanes < q4_panel_n) out = {};
    for (int n = 0; n < lanes; ++n) {
        const auto *block = input + n * stride;
        const auto *s = block + 4;
        std::memcpy(out.d + n, block, 2);
        std::memcpy(out.dmin + n, block + 2, 2);
        for (int g = 0; g < 8; ++g) {
            const auto [scale, min] = quantized::k_scale_min(s, g);
            out.scale[g][n] = scale;
            out.min[g][n] = min;
            const auto *src = block + 16 + (g / 2) * 32;
            const int shift = (g % 2) * 4;
            for (int k = 0; k < 16; ++k) {
                out.qs[g][n][k] = ((src[2 * k] >> shift) & 15) | (((src[2 * k + 1] >> shift) & 15) << 4);
            }
        }
    }
}

inline void pack_q8(Q8PanelV2 &out, const std::uint8_t *input, std::int64_t stride, int lanes) {
    out = {};
    for (int n = 0; n < lanes; ++n) {
        const auto *block = input + n * stride;
        std::memcpy(out.scale + n, block, 2);
        std::memcpy(out.qs[n / 8][0][n % 8], block + 2, 16);
        std::memcpy(out.qs[n / 8][1][n % 8], block + 18, 16);
    }
}

template<class Weight>
inline bool quantize_dense_q8_weight(const Weight *source, _Float16 &scale16, std::int8_t *qs) {
    float values[32], peak = 0.f;
    for (int i = 0; i < 32; ++i) {
        if constexpr (std::is_same_v<Weight, float>) values[i] = source[i];
        else values[i] = std::bit_cast<float>(std::uint32_t(source[i]) << 16);
        if (!std::isfinite(values[i])) return false;
        peak = std::max(peak, std::abs(values[i]));
    }
    const float scale = peak / 127.f;
    if (scale > 65504.f) return false;
    scale16 = static_cast<_Float16>(scale);
    const float rounded_scale = static_cast<float>(scale16);
    for (int i = 0; i < 32; ++i) {
        const float magnitude = rounded_scale ? std::min(127.f, std::abs(values[i]) / rounded_scale) : 0.f;
        const int whole = static_cast<int>(magnitude);
        const float fraction = magnitude - whole;
        const int rounded = whole + (fraction > .5f || (fraction == .5f && (whole & 1)));
        qs[i] = static_cast<std::int8_t>(values[i] < 0.f ? -rounded : rounded);
    }
    return true;
}

template<class Weight>
inline bool pack_dense_q8_tile(Q8PanelV2 *panels, const Weight *source, std::int64_t width, int lanes) {
    for (std::int64_t block = 0; block < width / 32; ++block) {
        auto &panel = panels[block];
        panel = {};
        for (int lane = 0; lane < lanes; ++lane) {
            std::int8_t qs[32];
            if (!quantize_dense_q8_weight(source + lane * width + block * 32, panel.scale[lane], qs))
                return false;
            std::memcpy(panel.qs[lane / 8][0][lane % 8], qs, 16);
            std::memcpy(panel.qs[lane / 8][1][lane % 8], qs + 16, 16);
        }
    }
    return true;
}

inline void pack_dense_q8_tail(std::uint8_t *out, const Q8PanelV2 *last, std::int64_t lanes, std::int64_t blocks) {
    for (std::int64_t lane = 0; lane < lanes; ++lane) {
        for (std::int64_t block = 0; block < blocks; ++block, out += q8_block_bytes) {
            const auto &panel = last[block];
            std::memcpy(out, panel.scale + lane, 2);
            std::memcpy(out + 2, panel.qs[lane / 8][0][lane % 8], 16);
            std::memcpy(out + 18, panel.qs[lane / 8][1][lane % 8], 16);
        }
    }
}

namespace dense {
inline constexpr int panel_n = 16;
inline constexpr int ime_rows = 16;
inline constexpr int ime_cols = 32;

inline float expand(std::uint16_t bits) {
    return std::bit_cast<float>(std::uint32_t(bits) << 16);
}

// Dense panels are [K, lanes], with a compact final panel.
inline bool ime2_bf16_shape(int k, int n) {
    return (k == 8192 && (n == 260 || n == 256)) || (k == 256 && n == 8192) ||
           (k == 2048 && (n == 512 || n == 128));
}

inline int bf16_ime2_tile_width(int k, int n) {
    if (k == 2048 && n == 128) return 16;
    if ((k == 8192 && n == 260) || (k == 256 && n == 8192) || (k == 2048 && n == 512)) return 32;
    return 0;
}

inline int bf16_outer_width(int k, int n) {
    if (k == 256 && n >= 1024 && n % 1024 == 0) return 128;
    if (k >= 2048 && k % 1024 == 0 && n > 256 && n < 288) return 32;
    return 0;
}

// The canonical shortcut in dense_matmul must let outer panels reach linear().
inline bool hc_shape(int k, int n) {
    return ime2_bf16_shape(k, n) && !bf16_outer_width(k, n);
}

// Tensor::panel is an opaque pointer at the launcher boundary. Its low bit
// distinguishes runtime outer panels from callers supplying legacy dense
// panels of the same shape. The stored panel bytes have no header or tag.
inline const std::uint16_t *tag_bf16_outer(const std::uint16_t *data) {
    return reinterpret_cast<const std::uint16_t *>(reinterpret_cast<std::uintptr_t>(data) | 1);
}

// The second tag bit identifies a descriptor. Keep the first set so
// existing matmul entry points route these shapes through dense::linear.
struct alignas(8) BF16Ime2Panel {
    const _Float16 *weights = nullptr;
    const std::uint16_t *canonical = nullptr;
    float output_scale = 0;
    const Q8PanelV2 *q8_decode = nullptr;
};

inline const std::uint16_t *tag_bf16_ime2(const BF16Ime2Panel *panel) {
    return reinterpret_cast<const std::uint16_t *>(reinterpret_cast<std::uintptr_t>(panel) | 3);
}

inline bool router_shape(int k, int n) {
    return k == 2048 && n == 256;
}

template<class Weight>
struct DensePanel {
    static constexpr int width = sizeof(Weight) == sizeof(float) ? 32 : panel_n;
    const Weight *data;
    int k, n;
    int outer_width = 0;
    const BF16Ime2Panel *ime2 = nullptr;

    DensePanel(const Weight *weights, int k, int n) : data(weights), k(k), n(n) {
        if constexpr (std::is_same_v<Weight, std::uint16_t>) {
            const auto address = reinterpret_cast<std::uintptr_t>(weights);
            if (address & 1) {
                outer_width = bf16_outer_width(k, n);
                if (address & 2)
                    ime2 = reinterpret_cast<const BF16Ime2Panel *>(address & ~std::uintptr_t(3));
                else
                    data = reinterpret_cast<const Weight *>(address & ~std::uintptr_t(1));
            }
        }
    }

    int tile_width() const { return outer_width ? outer_width : width; }
    bool canonical_tail(int col) const { return outer_width == 32 && col >= (n / 32) * 32; }

    const Weight *tile(int col) const {
        const auto offset = std::size_t(col) * k;
        if constexpr (std::is_same_v<Weight, std::uint16_t>) {
            if (ime2) return ime2->canonical + offset;
        }
        return data + offset;
    }
};
using BF16PanelV2 = DensePanel<std::uint16_t>;
using F32Panel = DensePanel<float>;

template<class Weight>
void pack_dense(Weight *out, const Weight *source, int k, int lanes) {
    constexpr int block = 256;
    for (int first = 0; first < k; first += block) {
        for (int lane = 0; lane < lanes; ++lane) {
            const auto *row = source + std::size_t(lane) * k;
            for (int i = first; i < std::min(first + block, k); ++i)
                out[std::size_t(i) * lanes + lane] = row[i];
        }
    }
}

inline int bf16_tile_width(int k, int n) {
    const int outer = bf16_outer_width(k, n);
    return outer ? outer : BF16PanelV2::width;
}

inline void pack_bf16_tile(std::uint16_t *out, const std::uint16_t *source,
                           int k, int n, int col, int lanes) {
    if (bf16_outer_width(k, n) == 32 && col >= (n / 32) * 32)
        std::memcpy(out, source, std::size_t(k) * lanes * sizeof(*source));
    else
        pack_dense(out, source, k, lanes);
}

struct Ime2Weights {
    const _Float16 *data;
    float output_scale;
    const _Float16 *low = nullptr;
    static constexpr float low_scale = 2048.f;
    int tile_width = ime_cols;
    int canonical_tail = 0;

    const _Float16 *tile(int col, int k, int first_k, int lanes) const {
        return data + std::size_t(col) * k + std::size_t(first_k) * lanes;
    }
};

// IEEE float peaks can require a downscale as large as 2^-113.
inline float ime2_input_scale(float peak) {
    if (!std::isfinite(peak)) return 0;
    return peak == 0 ? 1.f : std::scalbn(1.f, std::clamp(14 - std::ilogb(peak), -113, 100));
}

inline float ime2_weight_scale(const std::uint16_t *source, std::size_t count) {
    std::uint16_t maximum = 0;
    for (std::size_t i = 0; i < count; ++i)
        maximum = std::max(maximum, std::uint16_t(source[i] & 0x7fff));
    const float hi = expand(maximum);
    const float scale = ime2_input_scale(hi);
    return scale && hi * scale <= 65504.f ? scale : 0.f;
}

inline void pack_ime2(_Float16 *out, const std::uint16_t *source, int k, int lanes, float scale) {
    for (int first = 0; first < k; first += 8)
        for (int lane = 0; lane < lanes; ++lane)
            for (int j = 0; j < 8; ++j)
                *out++ = static_cast<_Float16>(expand(source[std::size_t(lane) * k + first + j]) * scale);
}

inline float bf16_ime2_weight_scale(const std::uint16_t *source, int k, int n) {
    const int lanes = bf16_ime2_tile_width(k, n);
    if (!lanes) return 0;
    const int full_cols = n / lanes * lanes;
    for (std::size_t i = std::size_t(full_cols) * k; i < std::size_t(n) * k; ++i)
        if (!(std::abs(expand(source[i])) <= 65504.f)) return 0;
    return ime2_weight_scale(source, std::size_t(k) * n);
}

inline void pack_bf16_ime2_tile(_Float16 *out, const std::uint16_t *source,
                                int k, int width, int lanes, float scale) {
    if (lanes == width) {
        pack_ime2(out, source, k, lanes, scale);
    } else {
        // A short N tail is consumed as independent, canonical FP16 rows.
        for (std::size_t i = 0; i < std::size_t(k) * lanes; ++i)
            out[i] = static_cast<_Float16>(expand(source[i]));
    }
}

inline std::size_t bf16_panel_bytes(int k, int n) {
    const auto raw = std::size_t(k) * n * sizeof(std::uint16_t);
    return ime2_bf16_shape(k, n) ? raw * 2 + sizeof(float) : raw;
}

inline std::size_t bf16_ime2_panel_bytes(int k, int n) {
    return std::size_t(k) * n * sizeof(_Float16);
}

inline Ime2Weights ime2_weights(BF16PanelV2 panel) {
    if (panel.ime2) {
        const int lanes = bf16_ime2_tile_width(panel.k, panel.n);
        return {panel.ime2->weights, panel.ime2->output_scale, nullptr, lanes, panel.n % lanes};
    }
    if (!ime2_bf16_shape(panel.k, panel.n)) return {};
    const auto *extra = panel.data + std::size_t(panel.k) * panel.n;
    float output_scale;
    std::memcpy(&output_scale, extra + std::size_t(panel.k) * panel.n, sizeof(float));
    return {reinterpret_cast<const _Float16 *>(extra), output_scale};
}
inline std::size_t f32_panel_bytes(int k, int n) {
    const auto raw = std::size_t(k) * n * sizeof(float);
    return router_shape(k, n) ? raw * 2 + sizeof(float) : raw;
}

inline float ime2_weight_scale(const float *source, std::size_t count) {
    float hi = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float magnitude = std::abs(source[i]);
        if (!std::isfinite(magnitude)) return 0;
        hi = std::max(hi, magnitude);
    }
    const float scale = ime2_input_scale(hi);
    return hi * scale <= 65504.f ? scale : 0.f;
}

template<bool Low>
void pack_ime2(_Float16 *out, const float *source, int k, int lanes, float scale) {
    for (int first = 0; first < k; first += 8) {
        for (int lane = 0; lane < lanes; ++lane) {
            for (int j = 0; j < 8; ++j) {
                const float scaled = source[std::size_t(lane) * k + first + j] * scale;
                const auto hi = std::abs(scaled) < 0x1p-14f ? _Float16(0) : static_cast<_Float16>(scaled);
                if constexpr (Low) *out++ = static_cast<_Float16>((scaled - float(hi)) * Ime2Weights::low_scale);
                else *out++ = hi;
            }
        }
    }
}

inline Ime2Weights ime2_weights(F32Panel panel) {
    if (!router_shape(panel.k, panel.n)) return {};
    const auto count = std::size_t(panel.k) * panel.n;
    const auto *extra = reinterpret_cast<const _Float16 *>(panel.data + count);
    float output_scale;
    std::memcpy(&output_scale, extra + 2 * count, sizeof(float));
    return {extra, output_scale, extra + count};
}

}

inline const Q8PanelV2 *unwrap_dense_q8_panel(const void *panel) {
    const auto address = reinterpret_cast<std::uintptr_t>(panel);
    if ((address & (alignof(Q8PanelV2) - 1)) == 4)
        return reinterpret_cast<const Q8PanelV2 *>(address & ~std::uintptr_t(4));
    if ((address & 3) == 3)
        return reinterpret_cast<const dense::BF16Ime2Panel *>(address & ~std::uintptr_t(3))->q8_decode;
    return nullptr;
}

inline constexpr std::uint32_t k3_bf16_ime2_bundle_magic = 0x4B334932u;

// Self-contained compile-time BF16 IME2 bundle stored directly inside standard
// rdata.bin (flagmega.rdata-index/v4). Zero heap pointers or JSON sidecars.
struct alignas(64) BF16Ime2BundleHeader {
    std::uint32_t magic;
    std::uint32_t flags;          // bit 0: has_q8_decode, bit 1: q8_compact_tail
    std::uint64_t canonical_off;
    std::uint64_t ime2_off;
    std::uint64_t q8_off;
    float output_scale;
    std::int32_t k;
    std::int32_t n;
    std::uint32_t reserved[5];
};
static_assert(sizeof(BF16Ime2BundleHeader) == 64);

enum class PackedPanelKind {
    Direct,
    Q8Tail,
    Bf16Outer,
    Bf16Ime2,
    DenseQ8,
    DenseQ8Tail,
};

}
