#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "panels.h"
#include "scratch.h"
#include "tcm_copy.h"

#include <array>
#include <atomic>
#include <climits>
#include <exception>
#include <memory>
#include <new>
#include <string_view>
#include <type_traits>

#if defined(FTT_RVV)
#include <riscv_vector.h>
#endif

namespace ftt::k3 {
enum class Type;
// Match the first two entries of the Tensor Type enum in kernels.h.
inline constexpr auto dense_f32_type = static_cast<Type>(0);
inline constexpr auto dense_bf16_type = static_cast<Type>(1);
#if defined(FTT_RVV)
inline vfloat32m4_t sigmoid_rvv(vfloat32m4_t x, std::size_t vl);
#endif

#if defined(FTT_RVV) && defined(FTT_SPACEMIT_SPERT)
// A pair shares a copy turn, but computes independently. Once either worker
// exits, the sentinel lets its partner drain any remaining bursts.
inline int tcm_setting(const char *name, int fallback, int min, int max) {
    const char *value = std::getenv(name);
    if (!value) return fallback;
    char *end = nullptr;
    const long setting = std::strtol(value, &end, 10);
    return end != value && !*end && setting >= min && setting <= max ? int(setting) : fallback;
}
#endif
}

namespace ftt::k3::dense {
#if defined(FTT_RVV)
template<class Weight, bool Strided = false>
vfloat32m2_t load_weights(const Weight *ptr, std::size_t vl, int stride = 1) {
    if constexpr (std::is_same_v<Weight, float>) {
        return __riscv_vle32_v_f32m2(ptr, vl);
    } else {
        const auto bits = Strided ? __riscv_vlse16_v_u16m1(ptr, stride * sizeof(Weight), vl)
                                  : __riscv_vle16_v_u16m1(ptr, vl);
#if defined(__riscv_zvbb)
        const auto expanded = __riscv_vwsll_vx_u32m2(bits, 16, vl);
#else
        const auto expanded = __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(bits, vl), 16, vl);
#endif
        return __riscv_vreinterpret_v_u32m2_f32m2(expanded);
    }
}
#endif

inline float f32_dot(const float *x, const float *w, int first, int end) noexcept {
#if defined(FTT_RVV)
    const auto width = __riscv_vsetvlmax_e32m4();
    auto sum = __riscv_vfmv_v_f_f32m4(0.f, width);
    for (int i = first; i < end;) {
        const auto vl = __riscv_vsetvl_e32m4(end - i);
        sum = __riscv_vfmacc_vv_f32m4_tu(sum, __riscv_vle32_v_f32m4(x + i, vl),
                                        __riscv_vle32_v_f32m4(w + i, vl), vl);
        i += int(vl);
    }
    const auto initial = __riscv_vfmv_v_f_f32m1(0.f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, initial, width));
#else
    float sum = 0;
    for (int i = first; i < end; ++i) sum += x[i] * w[i];
    return sum;
#endif
}

#if defined(FTT_RVV)
template<bool Prefetch = true>
inline void f32_decode_tile(const float *x, const float *w, float *y, int lanes,
                            int first, int last) noexcept {
    if (__riscv_vsetvlmax_e32m1() >= std::size_t(lanes)) {
        const auto vl = __riscv_vsetvl_e32m1(lanes);
        auto acc0 = __riscv_vfmv_v_f_f32m1(0, vl), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        const auto step = [&](int i, vfloat32m1_t sum) {
            return __riscv_vfmacc_vf_f32m1(sum, x[i],
                __riscv_vle32_v_f32m1(w + std::size_t(i) * lanes, vl), vl);
        };
        int i = first;
        for (; i + 3 < last; i += 4) {
#if defined(__riscv_zicbop)
            if (Prefetch && i + 11 < last) {
                const auto *ahead = w + std::size_t(i + 8) * lanes;
                for (int j = 0; j < 4; ++j) {
                    __builtin_prefetch(ahead + j * lanes, 0, 0);
                    if (lanes > 16) __builtin_prefetch(ahead + j * lanes + 16, 0, 0);
                }
            }
#endif
            acc0 = step(i, acc0);
            acc1 = step(i + 1, acc1);
            acc2 = step(i + 2, acc2);
            acc3 = step(i + 3, acc3);
        }
        auto sum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(acc0, acc1, vl),
                                         __riscv_vfadd_vv_f32m1(acc2, acc3, vl), vl);
        for (; i < last; ++i) sum = step(i, sum);
        __riscv_vse32_v_f32m1(y, sum, vl);
        return;
    }
    const auto vl = __riscv_vsetvl_e32m8(lanes);
    auto even = __riscv_vfmv_v_f_f32m8(0, vl), odd = even;
    const auto step = [&](int i, vfloat32m8_t sum) {
        return __riscv_vfmacc_vf_f32m8(sum, x[i],
            __riscv_vle32_v_f32m8(w + std::size_t(i) * lanes, vl), vl);
    };
    int i = first;
    for (; i + 3 < last; i += 4) {
#if defined(__riscv_zicbop)
        if (Prefetch && i + 11 < last) {
            const auto *ahead = w + std::size_t(i + 8) * lanes;
            for (int j = 0; j < 4; ++j) {
                __builtin_prefetch(ahead + j * lanes, 0, 0);
                if (lanes > 16) __builtin_prefetch(ahead + j * lanes + 16, 0, 0);
            }
        }
#endif
        even = step(i, even);
        odd = step(i + 1, odd);
        even = step(i + 2, even);
        odd = step(i + 3, odd);
    }
    auto sum = __riscv_vfadd_vv_f32m8(even, odd, vl);
    for (; i < last; ++i) sum = step(i, sum);
    __riscv_vse32_v_f32m8(y, sum, vl);
}

#endif

template<int Rows, class Weight>
void rvv_tile(const float *x, const Weight *w, float *y, int k, int n, int lanes,
              int first_k, int last_k, int first_lane = 0, int end_lane = -1) noexcept {
    const int end = end_lane < 0 ? lanes : end_lane;
#if defined(FTT_RVV)
    if constexpr (Rows == 1 && std::is_same_v<Weight, float>) {
        if (first_lane == 0 && end == lanes) return f32_decode_tile(x, w, y, lanes, first_k, last_k);
    }
    for (int col = first_lane; col < end;) {
        const auto vl = __riscv_vsetvl_e32m2(end - col);
        auto c0 = __riscv_vfmv_v_f_f32m2(0, vl), c1 = c0, c2 = c0, c3 = c0;
        const auto step = [&](int i, vfloat32m2_t &sum) {
            const auto v = load_weights(w + std::size_t(i) * lanes + col, vl);
            sum = __riscv_vfmacc_vf_f32m2(sum, x[i], v, vl);
            if constexpr (Rows == 4) {
                c1 = __riscv_vfmacc_vf_f32m2(c1, x[k + i], v, vl);
                c2 = __riscv_vfmacc_vf_f32m2(c2, x[2 * k + i], v, vl);
                c3 = __riscv_vfmacc_vf_f32m2(c3, x[3 * k + i], v, vl);
            }
        };
        int i = first_k;
        if constexpr (Rows == 1) {
            for (; i + 3 < last_k; i += 4) {
#if defined(__riscv_zicbop)
                if (i + 32 < last_k) __builtin_prefetch(w + std::size_t(i + 32) * lanes, 0, 0);
#endif
                step(i, c0);
                step(i + 1, c1);
                step(i + 2, c2);
                step(i + 3, c3);
            }
            c0 = __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(c0, c1, vl),
                                        __riscv_vfadd_vv_f32m2(c2, c3, vl), vl);
        }
        for (; i < last_k; ++i) step(i, c0);
        __riscv_vse32_v_f32m2(y + col, c0, vl);
        if constexpr (Rows == 4) {
            __riscv_vse32_v_f32m2(y + n + col, c1, vl);
            __riscv_vse32_v_f32m2(y + 2 * n + col, c2, vl);
            __riscv_vse32_v_f32m2(y + 3 * n + col, c3, vl);
        }
        col += int(vl);
    }
#else
    for (int row = 0; row < Rows; ++row) {
        for (int col = first_lane; col < end; ++col) {
            float sum = 0;
            for (int i = first_k; i < last_k; ++i) {
                const auto value = w[std::size_t(i) * lanes + col];
                if constexpr (std::is_same_v<Weight, float>) sum += x[row * k + i] * value;
                else sum += x[row * k + i] * expand(value);
            }
            y[row * n + col] = sum;
        }
    }
#endif
}

template<bool Packed>
inline void bf16_decode_chunk(const std::uint16_t *w, const float *x, float *y, int k, int n, int col, int end);

template<class Weight>
void rvv_rows(const DensePanel<Weight> &panel, const float *x, float *y,
              int rows, int first_col, int last_col) noexcept {
    if constexpr (std::is_same_v<Weight, std::uint16_t>) {
        if (panel.ime2) {
            for (int row = 0; row < rows; ++row)
                bf16_decode_chunk<false>(panel.ime2->canonical, x + std::size_t(row) * panel.k,
                    y + std::size_t(row) * panel.n, panel.k, panel.n, first_col, last_col);
            return;
        }
    }
    const int tile_width = panel.tile_width();
    for (int col = first_col; col < last_col; col += tile_width) {
        const auto *w = panel.tile(col);
        const int lanes = std::min(tile_width, panel.n - col);
        if constexpr (std::is_same_v<Weight, std::uint16_t>) {
            if (panel.canonical_tail(col)) {
                for (int row = 0; row < rows; ++row)
                    bf16_decode_chunk<false>(w, x + std::size_t(row) * panel.k,
                        y + std::size_t(row) * panel.n + col, panel.k, lanes, 0, lanes);
                continue;
            }
        }
        int row = 0;
        for (; row + 3 < rows; row += 4)
            rvv_tile<4>(x + std::size_t(row) * panel.k, w, y + std::size_t(row) * panel.n + col,
                        panel.k, panel.n, lanes, 0, panel.k);
        for (; row < rows; ++row)
            rvv_tile<1>(x + std::size_t(row) * panel.k, w, y + std::size_t(row) * panel.n + col,
                        panel.k, panel.n, lanes, 0, panel.k);
    }
}

// Measure the active K slice only. IME2 calls this on complete 64-value
// groups on A100. The scalar path also serves host-side layout tests.
inline float ime2_activation_scale(const float *x, int k, int rows, int first, int count) noexcept {
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    constexpr int step = 64;
    auto peaks = __riscv_vfmv_v_f_f32m2(0, step);
    auto nan = __riscv_vmclr_m_b16(step);
    for (int row = 0; row < rows; ++row) {
        const auto *src = x + std::size_t(row) * k + first;
        for (int i = 0; i < count; i += step) {
            const auto values = __riscv_vle32_v_f32m2(src + i, step);
            peaks = __riscv_vfmax_vv_f32m2(peaks, __riscv_vfabs_v_f32m2(values, step), step);
            nan = __riscv_vmor_mm_b16(nan, __riscv_vmfne_vv_f32m2_b16(values, values, step), step);
        }
    }
    if (__riscv_vfirst_m_b16(nan, step) >= 0) return 0;
    const auto maximum = __riscv_vfredmax_vs_f32m2_f32m1(peaks, __riscv_vfmv_v_f_f32m1(0, 1), step);
    return ime2_input_scale(__riscv_vfmv_f_s_f32m1_f32(maximum));
#else
    float peak = 0.f;
    for (int row = 0; row < rows; ++row) {
        const auto *src = x + std::size_t(row) * k + first;
        for (int i = 0; i < count; ++i) {
            const float magnitude = std::abs(src[i]);
            if (!std::isfinite(magnitude)) return 0;
            peak = std::max(peak, magnitude);
        }
    }
    return ime2_input_scale(peak);
#endif
}

#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
inline constexpr int ime_k = 1024;
inline constexpr int ime_reuse = 4;
inline constexpr int output_slab = 224;
inline constexpr float activation_low_scale = 2048.f;

struct alignas(64) Ime2Tile {
    _Float16 a[ime_reuse * 2 * ime_rows * ime_k];
    _Float16 b[ime_cols * ime_k];
    float c[3][ime_rows * ime_cols];
    float output[ime_rows * ime_reuse * output_slab];
};

// A is K8-major with two blocks of eight rows; B is K8-major with four
// blocks of eight columns. The two vpack levels turn the matrix register
// pairs into 16 contiguous rows of F32.
[[gnu::noinline]] inline void ime2_dot(const _Float16 *a, const _Float16 *b, float *c, int k, bool narrow) {
    int groups = k / 8;
    asm volatile(
        ".option push\n\t"
        ".option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m4, ta, ma\n\t"
        "vmv.v.i v8, 0\n\t"
        "vmv.v.i v12, 0\n\t"
        "vmv.v.i v16, 0\n\t"
        "vmv.v.i v20, 0\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "bnez %[narrow], 5f\n\t"
        "vl2re16.v v0, (%[a])\n\t"
        "vl4re16.v v4, (%[b])\n\t"
        "addi %[a], %[a], 256\n\t"
        "addi %[b], %[b], 512\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "beqz %[groups], 3f\n\t"
        "1:\n\t"
        "vle16.v v24, (%[a])\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "addi t1, %[a], 128\n\t"
        "vle16.v v25, (t1)\n\t"
        "vfwmadot v16, v1, v4\n\t"
        "mv t1, %[b]\n\t"
        "vle16.v v28, (t1)\n\t"
        "vfwmadot v10, v0, v5\n\t"
        "addi t1, t1, 128\n\t"
        "vle16.v v29, (t1)\n\t"
        "vfwmadot v18, v1, v5\n\t"
        "vfwmadot v12, v0, v6\n\t"
        "addi t1, t1, 128\n\t"
        "vle16.v v30, (t1)\n\t"
        "vfwmadot v20, v1, v6\n\t"
        "vfwmadot v14, v0, v7\n\t"
        "addi t1, t1, 128\n\t"
        "vle16.v v31, (t1)\n\t"
        "vfwmadot v22, v1, v7\n\t"
        "addi %[a], %[a], 256\n\t"
        "addi %[b], %[b], 512\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "beqz %[groups], 2f\n\t"
        "vle16.v v0, (%[a])\n\t"
        "vfwmadot v8, v24, v28\n\t"
        "addi t1, %[a], 128\n\t"
        "vle16.v v1, (t1)\n\t"
        "vfwmadot v16, v25, v28\n\t"
        "mv t1, %[b]\n\t"
        "vle16.v v4, (t1)\n\t"
        "vfwmadot v10, v24, v29\n\t"
        "addi t1, t1, 128\n\t"
        "vle16.v v5, (t1)\n\t"
        "vfwmadot v18, v25, v29\n\t"
        "vfwmadot v12, v24, v30\n\t"
        "addi t1, t1, 128\n\t"
        "vle16.v v6, (t1)\n\t"
        "vfwmadot v20, v25, v30\n\t"
        "vfwmadot v14, v24, v31\n\t"
        "addi t1, t1, 128\n\t"
        "vle16.v v7, (t1)\n\t"
        "vfwmadot v22, v25, v31\n\t"
        "addi %[a], %[a], 256\n\t"
        "addi %[b], %[b], 512\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "bnez %[groups], 1b\n\t"
        "j 3f\n\t"
        "2:\n\t"
        "vfwmadot v8, v24, v28\n\t"
        "vfwmadot v16, v25, v28\n\t"
        "vfwmadot v10, v24, v29\n\t"
        "vfwmadot v18, v25, v29\n\t"
        "vfwmadot v12, v24, v30\n\t"
        "vfwmadot v20, v25, v30\n\t"
        "vfwmadot v14, v24, v31\n\t"
        "vfwmadot v22, v25, v31\n\t"
        "j 4f\n\t"
        "3:\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "vfwmadot v16, v1, v4\n\t"
        "vfwmadot v10, v0, v5\n\t"
        "vfwmadot v18, v1, v5\n\t"
        "vfwmadot v12, v0, v6\n\t"
        "vfwmadot v20, v1, v6\n\t"
        "vfwmadot v14, v0, v7\n\t"
        "vfwmadot v22, v1, v7\n\t"
        "j 4f\n\t"
        // One eight-column matrix register is sufficient for a short N tail.
        "5:\n\t"
        "vl2re16.v v0, (%[a])\n\t"
        "vl1re16.v v4, (%[b])\n\t"
        "addi %[a], %[a], 256\n\t"
        "addi %[b], %[b], 128\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "vfwmadot v16, v1, v4\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "bnez %[groups], 5b\n\t"
        "4:\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vpack.vv v0, v8, v10, 2\n\t"
        "vpack.vv v2, v12, v14, 2\n\t"
        "vpack.vv v4, v9, v11, 2\n\t"
        "vpack.vv v6, v13, v15, 2\n\t"
        "vpack.vv v8, v16, v18, 2\n\t"
        "vpack.vv v10, v20, v22, 2\n\t"
        "vpack.vv v12, v17, v19, 2\n\t"
        "vpack.vv v14, v21, v23, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t"
        "vpack.vv v22, v5, v7, 3\n\t"
        "vpack.vv v24, v8, v10, 3\n\t"
        "vpack.vv v26, v9, v11, 3\n\t"
        "vpack.vv v28, v12, v14, 3\n\t"
        "vpack.vv v30, v13, v15, 3\n\t"
        "vs8r.v v16, (%[c])\n\t"
        "addi %[c], %[c], 1024\n\t"
        "vs8r.v v24, (%[c])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [c] "+&r"(c), [groups] "+&r"(groups)
        : [narrow] "r"(narrow)
        : "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

template<bool Dual>
float pack_activation(_Float16 *tile, const float *x, int k, int rows, int first, int count) noexcept {
    constexpr int step = 64;
    const float act_scale = ime2_activation_scale(x, k, rows, first, count);
    if (!act_scale) return 0;

    // Each pair of 64-bit elements holds one K8 segment of an activation row.
    // Store up to eight consecutive K8 segments from a single vector conversion.
    const auto id = __riscv_vid_v_u16mf4(step / 4);
    const auto offset = __riscv_vadd_vv_u16mf4(
        __riscv_vsll_vx_u16mf4(__riscv_vsrl_vx_u16mf4(id, 1, step / 4), 8, step / 4),
        __riscv_vsll_vx_u16mf4(__riscv_vand_vx_u16mf4(id, 1, step / 4), 3, step / 4), step / 4);
    for (int row = 0; row < ime_rows; ++row) {
        const auto *src = row < rows ? x + std::size_t(row) * k + first : nullptr;
        for (int i = 0; i < count; i += step) {
            constexpr auto vl = step;
            const auto zero = __riscv_vfmv_v_f_f32m2(0, vl);
            const auto values = src ? __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(src + i, vl),
                                                             act_scale, vl) : zero;
            // IME2 flushes half subnormals. Preserve them in the low part
            // by subtracting the same high part that IME2 will consume.
            const auto tiny = __riscv_vmflt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(values, vl), 0x1p-14f, vl);
            const auto normal = __riscv_vmerge_vvm_f32m2(values, zero, tiny, vl);
            const auto hi = __riscv_vfncvt_f_f_w_f16m1(normal, vl);
            const int at = i * ime_rows + row * 8;
            const auto scatter = [&](int part, vfloat16m1_t v) {
                // Indexed RVV stores are untyped memory operations in the assembler.
                auto *dst = reinterpret_cast<std::uint64_t *>(tile + part * count * ime_rows + at);
                __riscv_vsuxei16_v_u64m1(dst, offset, __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(v)), vl / 4);
            };
            scatter(0, hi);
            if constexpr (Dual) {
                const auto hi_f32 = __riscv_vfwcvt_f_f_v_f32m2(hi, vl);
                auto residual = __riscv_vfsub_vv_f32m2(values, hi_f32, vl);
                // Scale the low component before converting so IME2 keeps
                // its significant bits. store_tile applies the inverse scale.
                residual = __riscv_vfmul_vf_f32m2(residual, activation_low_scale, vl);
                scatter(1, __riscv_vfncvt_f_f_w_f16m1(residual, vl));
            }
        }
    }
    return act_scale;
}

template<bool Dual>
void store_tile(const Ime2Tile &tile, float *y, int rows, int stride, int lanes, double scale, bool add, bool low_weight = false) noexcept {
    const auto vl = __riscv_vsetvl_e32m1(lanes);
    const auto fast_scale = static_cast<float>(scale);
    for (int row = 0; row < rows; ++row) {
        auto v = __riscv_vle32_v_f32m1(tile.c[0] + row * ime_cols, vl);
        if constexpr (Dual) {
            const auto low = __riscv_vle32_v_f32m1(tile.c[1] + row * ime_cols, vl);
            v = __riscv_vfmacc_vf_f32m1(v, 1.f / activation_low_scale, low, vl);
        }
        if (low_weight) {
            const auto low = __riscv_vle32_v_f32m1(tile.c[2] + row * ime_cols, vl);
            v = __riscv_vfmacc_vf_f32m1(v, 1.f / Ime2Weights::low_scale, low, vl);
        }
        auto *dst = y + std::size_t(row) * stride;
        if (!std::isnormal(fast_scale)) {
            // Keep the inverse scale in range even for extreme finite inputs.
            auto wide = __riscv_vfwmul_vf_f64m2(v, 1.f, vl);
            wide = __riscv_vfmul_vf_f64m2(wide, scale, vl);
            if (add) {
                const auto prior = __riscv_vle32_v_f32m1(dst, vl);
                wide = __riscv_vfwadd_wv_f64m2(wide, prior, vl);
            }
            v = __riscv_vfncvt_f_f_w_f32m1(wide, vl);
        } else if (add) v = __riscv_vfmacc_vf_f32m1(__riscv_vle32_v_f32m1(dst, vl), fast_scale, v, vl);
        else v = __riscv_vfmul_vf_f32m1(v, fast_scale, vl);
        __riscv_vse32_v_f32m1(dst, v, vl);
    }
}

inline void copy_weights(_Float16 *target, const _Float16 *source, std::size_t count) {
    for (std::size_t i = 0; i < count;) {
        const auto vl = __riscv_vsetvl_e16m8(count - i);
        __riscv_vse16_v_f16m8(target + i, __riscv_vle16_v_f16m8(source + i, vl), vl);
        i += vl;
    }
}

template<bool Dual, class Weight>
void ime2_rows(const DensePanel<Weight> &panel, const Ime2Weights &weights, Ime2Tile &tile,
               const float *x, float *y, int rows, int first_col, int end_col) noexcept {
    constexpr int parts = Dual ? 2 : 1;
    const int tiles = (rows + ime_rows - 1) / ime_rows;
    // Accumulate narrow K-blocked outputs in TCM across K slices. Wide outputs
    // use contiguous bursts to avoid strided writes to the final matrix.
    const bool wide = panel.k <= ime_k && panel.n >= 1024;
    const int slab = std::min(256, output_slab * ime_reuse / tiles / ime_cols * ime_cols);
    const int resident = panel.k > ime_k ? std::min(slab, (end_col - first_col) / ime_cols * ime_cols) : 0;
    for (int start = 0; start < panel.k; start += ime_k) {
        const int count = std::min(ime_k, panel.k - start);
        const int activation_size = count * ime_rows;
        std::array<double, ime_reuse> output_scales;
        for (int i = 0; i < tiles; ++i) {
            const int row = i * ime_rows;
            const float act_scale = pack_activation<Dual>(
                tile.a + i * parts * activation_size, x + std::size_t(row) * panel.k, panel.k,
                std::min(ime_rows, rows - row), start, count);
            if (!act_scale) {
                rvv_rows(panel, x, y, rows, first_col, end_col);
                return;
            }
            output_scales[i] = double(weights.output_scale) / act_scale;
        }
        for (int col = first_col; col < end_col; col += ime_cols) {
            const int offset = col - first_col;
            const int lanes = std::min(ime_cols, end_col - col);
            const auto *packed = weights.tile(col, panel.k, start, lanes);
            const _Float16 *b = packed;
            if (weights.tile_width == 16) {
                // Raw-key decode panels assign sixteen columns to each worker.
                // Join two K8 strips in the prefill kernel's 32-column order.
                constexpr int half = 16;
                const auto *left = weights.tile(col, panel.k, start, half);
                const auto *right = weights.tile(col + half, panel.k, start, half);
                constexpr std::size_t vl = half * 8;
                for (int i = 0; i < count; i += 8) {
                    __riscv_vse16_v_f16m2(tile.b + i * ime_cols,
                        __riscv_vle16_v_f16m2(left + i * half, vl), vl);
                    __riscv_vse16_v_f16m2(tile.b + i * ime_cols + vl,
                        __riscv_vle16_v_f16m2(right + i * half, vl), vl);
                }
                b = tile.b;
            } else if (lanes == ime_cols) {
                copy_weights(tile.b, packed, std::size_t(count) * ime_cols);
                b = tile.b;
            } else {
                b = tile.b;
                const int padded = lanes <= 8 ? 8 : ime_cols;
                const auto vl = __riscv_vsetvl_e16m4(padded * 8);
                const auto zero = __riscv_vfmv_v_f_f16m4(0, vl);
                const auto vl_tail = __riscv_vsetvl_e16m4(lanes * 8);
                for (int i = 0; i < count; i += 8) {
                    auto *dst = tile.b + i * padded;
                    __riscv_vse16_v_f16m4(dst, zero, vl);
                    __riscv_vse16_v_f16m4(dst, __riscv_vle16_v_f16m4(packed + i * lanes, vl_tail), vl_tail);
                }
            }
            for (int i = 0; i < tiles; ++i) {
                const int row = i * ime_rows;
                const bool staged = wide || offset < resident;
                const int stride = staged ? slab : panel.n;
                auto *out = staged ? tile.output + std::size_t(row) * stride + offset % slab
                                         : y + std::size_t(row) * stride + col;
                const int valid_rows = std::min(ime_rows, rows - row);
                const auto *activation = tile.a + i * parts * activation_size;
                ime2_dot(activation, b, tile.c[0], count, lanes <= 8);
                if constexpr (Dual) ime2_dot(activation + activation_size, b, tile.c[1], count, lanes <= 8);
                constexpr bool low_weight = std::is_same_v<Weight, float>;
                if constexpr (low_weight) {
                    const auto *low = weights.low + (packed - weights.data);
                    // The product of both residuals is second order. The
                    // other three products retain both input corrections.
                    ime2_dot(activation, low, tile.c[2], count, false);
                }
                store_tile<Dual>(tile, out, valid_rows, stride, lanes, output_scales[i], start != 0, low_weight);
            }
            const bool flush_wide = wide && ((offset + lanes) % slab == 0 || col + lanes == end_col);
            const bool flush_resident = offset + lanes == resident && start + count == panel.k;
            if (flush_wide || flush_resident) {
                const int first = first_col + offset / slab * slab;
                const int width = col + lanes - first;
                const auto vl = __riscv_vsetvl_e32m8(width);
                for (int row = 0; row < rows; ++row) {
                    const auto out = __riscv_vle32_v_f32m8(tile.output + std::size_t(row) * slab, vl);
                    __riscv_vse32_v_f32m8(y + std::size_t(row) * panel.n + first, out, vl);
                }
            }
        }
    }
}

static_assert(sizeof(Ime2Tile) <= 384 * 1024);

template<bool Dual, class Weight>
bool ime2_prefill(DensePanel<Weight> panel, Ime2Weights weights, const float *x, float *y,
                  int rows, int host_rows, bool use_tcm) {
    if (arch::a100_team() || !weights.output_scale || rows < 1) return false;
    auto *stream = arch::a100_stream();
    if (!stream) return false;
    const int cols = panel.n, k = panel.k;
    // Prefill GEMMs use A100 alone so both clusters never sustain heavy compute.
    host_rows = rows >= 64 ? 0 : std::clamp(host_rows, 0, rows);
    const int tiles = (rows - host_rows + ime_rows - 1) / ime_rows;
    constexpr int m_groups = arch::a100_workers;
    const auto dispatch = [&](int first, int, spert::Context *ctx) {
        const auto shared = ctx->shared_buffer();
        const int row_begin = tiles * first / m_groups * ime_rows;
        const int row_end = std::min(rows - host_rows, tiles * (first + 1) / m_groups * ime_rows);
        const bool tcm = use_tcm && shared.data && shared.size >= sizeof(Ime2Tile)
                         && std::uintptr_t(shared.data) % alignof(Ime2Tile) == 0;
        thread_local std::unique_ptr<Ime2Tile> heap;
        if (!tcm && !heap) heap.reset(new Ime2Tile);
        auto &tile = tcm ? *::new (shared.data) Ime2Tile : *heap;
        const int max_tiles = int(sizeof(tile.a) / sizeof(_Float16)) /
                              (ime_rows * std::min(ime_k, k) * (Dual ? 2 : 1));
        const int capacity = ime_rows * std::min(ime_reuse, max_tiles);
        const int full_cols = cols - weights.canonical_tail;
        for (int row = row_begin; row < row_end; row += capacity) {
            const auto *input = x + std::size_t(row) * k;
            auto *output = y + std::size_t(row) * cols;
            const int count = std::min(capacity, row_end - row);
            ime2_rows<Dual>(panel, weights, tile, input, output, count, 0, full_cols);
            if (full_cols < cols) rvv_rows(panel, input, output, count, full_cols, cols);
        }
    };
    auto work = arch::launch_a100(*stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
    if (host_rows) {
        const int first = rows - host_rows;
        const int blocks = (host_rows + 3) / 4;
        try {
            arch::parallel_for_x100(0, blocks, [&](int block) {
                const int row = first + 4 * block;
                rvv_rows(panel, x + std::size_t(row) * k, y + std::size_t(row) * cols,
                         std::min(4, rows - row), 0, cols);
            });
        } catch (...) {
            (void)work.sync();
            throw;
        }
    }
    return work.sync() == spert::Status::Ok;
}
#endif

#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
using DenseContext = spert::Context;
#else
using DenseContext = void;
#endif

// A100 and X100 use disjoint logical ranges. A failed stream submission is
// joined before the caller recomputes the complete range with the host pool.
template<class Task>
void dense_parallel(const Task &task, int workers = 16) {
    const auto invoke = [&](int worker, DenseContext *ctx) {
        if constexpr (std::is_invocable_v<const Task &, int, DenseContext *>) task(worker, ctx);
        else task(worker);
    };
    const auto host = [&](int worker) { invoke(worker, nullptr); };
    if (auto *worker = arch::a100_team()) {
        worker->run_parallel(workers, [&](int first, int last) {
            for (int i = first; i < last; ++i) {
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
                invoke(i, worker->ctx);
#else
                host(i);
#endif
            }
        });
        return;
    }
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    if (auto *stream = arch::a100_stream()) {
        const auto dispatch = [&](int first, int, spert::Context *ctx) { invoke(first, ctx); };
        auto work = arch::launch_a100(*stream, 0, 8, dispatch, arch::resident_dispatch);
        try {
            arch::parallel_for_x100(8, workers, host);
        } catch (...) {
            (void)work.sync();
            throw;
        }
        if (work.sync() == spert::Status::Ok) return;
    }
#endif
    arch::parallel_for_16(0, workers, host);
}

#if defined(FTT_RVV)
inline vfloat32m4_t bf16_decode_weights(const std::uint16_t *w, std::size_t vl) {
    const auto bits = __riscv_vle16_v_u16m2(w, vl);
#if defined(__riscv_zvbb)
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vwsll_vx_u32m4(bits, 16, vl));
#else
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(bits, vl), 16, vl));
#endif
}
#endif

template<bool Packed>
inline void bf16_decode_chunk(const std::uint16_t *w, const float *x, float *y, int k, int n, int col, int end) {
    if constexpr (Packed) {
        for (int tile = col / panel_n * panel_n; tile < end; tile += panel_n) {
            const int lanes = std::min(panel_n, n - tile);
            rvv_tile<1>(x, w + std::size_t(tile) * k, y + tile, k, n, lanes, 0, k,
                        std::max(0, col - tile), std::min(lanes, end - tile));
        }
    } else {
#if defined(FTT_RVV)
        const int wide = int(__riscv_vsetvlmax_e32m4());
        const auto reduce = [&](vfloat32m4_t sum) {
            const auto initial = __riscv_vfmv_v_f_f32m1(0.f, 1);
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, initial, wide));
        };
        if (k == 256 && wide == 128) {
            const auto x0 = __riscv_vle32_v_f32m4(x, 128);
            const auto x1 = __riscv_vle32_v_f32m4(x + 128, 128);
            const auto dot = [&](int c) {
                const auto *row = w + std::size_t(c) * k;
                const auto w0 = bf16_decode_weights(row, 128);
                const auto w1 = bf16_decode_weights(row + 128, 128);
                return __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(x0, w0, 128), x1, w1, 128);
            };
            for (; col + 1 < end; col += 2) {
                const auto c0 = dot(col), c1 = dot(col + 1);
                y[col] = reduce(c0);
                y[col + 1] = reduce(c1);
            }
            for (; col < end; ++col) y[col] = reduce(dot(col));
            return;
        }
        const auto zero = __riscv_vfmv_v_f_f32m4(0.f, wide);
        for (; col < end; col += 2) {
            const bool pair = col + 1 < end;
            const auto *w0 = w + std::size_t(col) * k;
            const auto *w1 = pair ? w0 + k : w0;
            auto sum0a = zero, sum1a = zero, sum0b = zero, sum1b = zero;
            const auto step = [&](int i, vfloat32m4_t &sum0, vfloat32m4_t &sum1, std::size_t vl) {
                const auto v = __riscv_vle32_v_f32m4(x + i, vl);
                sum0 = __riscv_vfmacc_vv_f32m4_tu(sum0, v, bf16_decode_weights(w0 + i, vl), vl);
                if (pair) sum1 = __riscv_vfmacc_vv_f32m4_tu(sum1, v, bf16_decode_weights(w1 + i, vl), vl);
            };
            int i = 0;
            if (k > 256) {
                for (; i + 2 * wide <= k; i += 2 * wide) {
                    step(i, sum0a, sum1a, wide);
                    step(i + wide, sum0b, sum1b, wide);
                }
                sum0a = __riscv_vfadd_vv_f32m4(sum0a, sum0b, wide);
                if (pair) sum1a = __riscv_vfadd_vv_f32m4(sum1a, sum1b, wide);
            }
            for (; i < k;) {
                const auto vl = __riscv_vsetvl_e32m4(k - i);
                step(i, sum0a, sum1a, vl);
                i += int(vl);
            }
            y[col] = reduce(sum0a);
            if (pair) y[col + 1] = reduce(sum1a);
        }
#else
        for (; col < end; ++col) {
            const auto *row = w + std::size_t(col) * k;
            float sum = 0;
            for (int i = 0; i < k; ++i) sum += x[i] * expand(row[i]);
            y[col] = sum;
        }
#endif
    }
}

template<bool Packed = false>
inline void bf16_decode_rows(const std::uint16_t *w, const float *x, float *y, int k, int n) {
    static const char *const configured = std::getenv("FLAGMEGA_K3_BF16_A100_ONLY");
    static const double share = arch::k3_decode_share("FLAGMEGA_K3_BF16_X100_SHARE", 0);
    const int requested_host = arch::a100_team() || (configured && std::string_view(configured) == "1")
        ? 0 : int(n * share);
    const int host_cols = Packed ? requested_host / panel_n * panel_n : requested_host;
    const int a100_cols = n - host_cols;
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    static const bool stagger = tcm_setting("FLAGMEGA_K3_BF16_TCM_STAGGER", 1, 0, 1);
    constexpr int default_burst_bytes = Packed ? 262144 : 131072;
    static const int burst_bytes = tcm_setting("FLAGMEGA_K3_BF16_TCM_BYTES", default_burst_bytes, 1, 384 * 1024);
    ClusterCopyRing copy_ring(stagger);
#endif
    dense_parallel([&](int worker, [[maybe_unused]] DenseContext *ctx) {
        const auto split = [&](int i) {
            const int col = i <= 8 ? a100_cols * i / 8 : a100_cols + host_cols * (i - 8) / 8;
            if constexpr (Packed) return i == 16 || col == n ? n : col / panel_n * panel_n;
            return col;
        };
        int col = split(worker);
        const int end = split(worker + 1);
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
        if (ctx && col < end) {
            const auto shared = ctx->shared_buffer();
            const std::size_t x_bytes = std::size_t(k) * sizeof(float);
            const std::size_t offset = (x_bytes + 63) & ~std::size_t(63);
            const std::size_t row_bytes = std::size_t(k) * sizeof(*w);
            const auto capacity = shared.data && shared.size >= offset ? shared.size - offset : 0;
            const int fit = int(std::min<std::size_t>(capacity, burst_bytes) / row_bytes);
            const int chunk = Packed && fit < end - col ? fit / panel_n * panel_n : fit;
            if (chunk) {
                auto *x_tcm = static_cast<float *>(shared.data);
                auto *w_tcm = reinterpret_cast<std::uint16_t *>(static_cast<std::byte *>(shared.data) + offset);
                const int first = col;
                int bursts = 0;
                if constexpr (!Packed) {
                    if (burst_bytes == default_burst_bytes) {
                        // Balance around the default target while respecting actual TCM capacity.
                        const int rows = end - col, max_rows = int(capacity / row_bytes);
                        bursts = std::max((rows + chunk / 2) / chunk, (rows + max_rows - 1) / max_rows);
                    }
                }
                while (col < end) {
                    const int count = bursts ? (end - col) / bursts-- : std::min(chunk, end - col);
                    copy_ring.burst(worker, [&] {
                        if (col == first) memcpy_tcm_u4(x_tcm, x, x_bytes);
                        memcpy_tcm_u4(w_tcm, w + std::size_t(col) * k, count * row_bytes);
                    });
                    bf16_decode_chunk<Packed>(w_tcm, x_tcm, y + col, k, count, 0, count);
                    col += count;
                }
            }
        }
#endif
        bf16_decode_chunk<Packed>(w, x, y, k, n, col, end);
    }, host_cols ? 16 : 8);
}

#if defined(FTT_RVV)
#define FTT_K3_BF16_OUTER128_PAIR(acc0, acc1, x0, x1) \
    "vle16.v v2, (%[w])\n\t" "addi t0, %[w], 256\n\t" "vle16.v v6, (t0)\n\t" \
    "flw ft0, " #x0 "(%[x])\n\t" "flw ft1, " #x1 "(%[x])\n\t" \
    "vzext.vf2 v0, v2\n\t" "vzext.vf2 v4, v6\n\t" \
    "vsll.vi v0, v0, 16\n\t" "vsll.vi v4, v4, 16\n\t" \
    "vfmacc.vf " #acc0 ", ft0, v0\n\t" "vfmacc.vf " #acc1 ", ft1, v4\n\t" \
    "addi %[w], %[w], 512\n\t"

[[gnu::noinline]] inline void bf16_outer128_block(const std::uint16_t *w, const float *x, float *y, int k) {
    constexpr std::size_t lanes = 128;
    const auto *last = x + std::max(0, k);
    const auto *groups_end = x + (std::max(0, k) / 4) * 4;
    // Alternate two weight groups and keep v8-v23 occupied by the four
    // accumulators. In-place widening reads the high half of each group.
    asm volatile(
        "vsetvli zero, %[lanes], e32, m4, ta, ma\n\t"
        "vmv.v.i v8, 0\n\t" "vmv.v.i v12, 0\n\t" "vmv.v.i v16, 0\n\t" "vmv.v.i v20, 0\n\t"
        "bgeu %[x], %[groups_end], 2f\n\t"
        ".p2align 4\n1:\n\t"
        FTT_K3_BF16_OUTER128_PAIR(v8, v12, 0, 4)
        FTT_K3_BF16_OUTER128_PAIR(v16, v20, 8, 12)
        "addi %[x], %[x], 16\n\t" "bltu %[x], %[groups_end], 1b\n\t"
        "2:\n\t"
        "vfadd.vv v8, v8, v12\n\t" "vfadd.vv v16, v16, v20\n\t" "vfadd.vv v8, v8, v16\n\t"
        "bgeu %[x], %[last], 4f\n\t"
        "3:\n\t"
        "vle16.v v2, (%[w])\n\t" "flw ft0, 0(%[x])\n\t"
        "vzext.vf2 v0, v2\n\t" "vsll.vi v0, v0, 16\n\t" "vfmacc.vf v8, ft0, v0\n\t"
        "addi %[w], %[w], 256\n\t" "addi %[x], %[x], 4\n\t" "bltu %[x], %[last], 3b\n\t"
        "4: vse32.v v8, (%[y])\n\t"
        : [w] "+&r"(w), [x] "+&r"(x)
        : [groups_end] "r"(groups_end), [last] "r"(last), [lanes] "r"(lanes), [y] "r"(y)
        : "t0", "ft0", "ft1", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

#undef FTT_K3_BF16_OUTER128_PAIR

template<class Weight>
[[gnu::always_inline]] inline vfloat32m1_t outer32_weights(const Weight *w) {
    constexpr std::size_t lanes = 32;
    if constexpr (std::is_same_v<Weight, float>) {
        return __riscv_vle32_v_f32m1(w, lanes);
    } else {
        const auto bits = __riscv_vle16_v_u16mf2(w, lanes);
#if defined(__riscv_zvbb)
        const auto expanded = __riscv_vwsll_vx_u32m1(bits, 16, lanes);
#else
        const auto expanded = __riscv_vsll_vx_u32m1(__riscv_vzext_vf2_u32m1(bits, lanes), 16, lanes);
#endif
        return __riscv_vreinterpret_v_u32m1_f32m1(expanded);
    }
}

template<class Weight>
[[gnu::always_inline]] inline void outer32_accumulate(const Weight *w, const float *x, int k,
    vfloat32m1_t &acc0, vfloat32m1_t &acc1, vfloat32m1_t &acc2, vfloat32m1_t &acc3) {
    constexpr std::size_t lanes = 32;
    int j = 0;
    for (; j + 3 < k; j += 4) {
        acc0 = __riscv_vfmacc_vf_f32m1(acc0, x[j], outer32_weights(w + j * lanes), lanes);
        acc1 = __riscv_vfmacc_vf_f32m1(acc1, x[j + 1], outer32_weights(w + (j + 1) * lanes), lanes);
        acc2 = __riscv_vfmacc_vf_f32m1(acc2, x[j + 2], outer32_weights(w + (j + 2) * lanes), lanes);
        acc3 = __riscv_vfmacc_vf_f32m1(acc3, x[j + 3], outer32_weights(w + (j + 3) * lanes), lanes);
    }
    for (; j < k; ++j)
        acc0 = __riscv_vfmacc_vf_f32m1(acc0, x[j], outer32_weights(w + j * lanes), lanes);
}

inline vfloat32m1_t outer32_sum(vfloat32m1_t a, vfloat32m1_t b, vfloat32m1_t c, vfloat32m1_t d) {
    constexpr std::size_t lanes = 32;
    return __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(a, b, lanes),
                                 __riscv_vfadd_vv_f32m1(c, d, lanes), lanes);
}

inline void bf16_outer32_block(const std::uint16_t *w, const float *x, float *y, int k, bool add) {
    constexpr std::size_t lanes = 32;
    auto acc0 = __riscv_vfmv_v_f_f32m1(0.f, lanes), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    outer32_accumulate(w, x, k, acc0, acc1, acc2, acc3);
    auto sum = outer32_sum(acc0, acc1, acc2, acc3);
    if (add) sum = __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(y, lanes), sum, lanes);
    __riscv_vse32_v_f32m1(y, sum, lanes);
}
#endif

#if defined(FTT_RVV) && defined(FTT_SPACEMIT_SPERT)
// Bind the physical worker before initializing the accumulators. Fetching
// thread-local core IDs during a burst can make GCC spill live RVV values.
class DenseCopyRing {
public:
    explicit DenseCopyRing(bool enabled)
        : worker_(arch::a100_team()), enabled_(enabled), pairs_(tcm_pair_streams()) {
        if (worker_) worker_->reset_shared_dispatch();
    }

    struct Turn {
        std::atomic<int> *state = nullptr;
        const std::atomic<bool> *cancelled = nullptr;

        template<class Copy>
        [[gnu::always_inline]] void burst(Copy copy) const {
            if (!state) {
                copy();
                return;
            }
            // The high half allocates tickets and the low half serves them.
            constexpr unsigned mask = 0xffff;
            const auto check = [&] {
                if (cancelled && cancelled->load(std::memory_order_acquire)) throw arch::A100TeamCancelled{};
            };
            check();
            const auto ticket = unsigned(state->fetch_add(1 << 16, std::memory_order_relaxed)) >> 16;
            while ((unsigned(state->load(std::memory_order_acquire)) & mask) != ticket) {
                check();
                arch::a100_pause();
            }
            struct Release {
                std::atomic<int> &state;
                ~Release() {
                    constexpr unsigned low = 0xffff;
                    int current = state.load(std::memory_order_relaxed);
                    for (;;) {
                        const auto bits = unsigned(current);
                        const int next = int((bits & ~low) | ((bits + 1) & low));
                        if (state.compare_exchange_weak(current, next, std::memory_order_release,
                                                        std::memory_order_relaxed)) return;
                    }
                }
            } release{*state};
            check();
            copy();
        }
    };

    Turn for_worker(int id) {
        if (!enabled_) return {};
        const int physical = arch::g_a100_core_idx;
        const int core = physical >= 0 && physical < arch::a100_workers ? physical : id;
        const int group = core / (pairs_ ? 2 : 4);
        auto &turns = worker_ ? worker_->team->shared_turns() : local_;
        return {&turns[group].value, worker_ ? &worker_->team->failed : nullptr};
    }

private:
    arch::A100TeamWorker *worker_;
    bool enabled_, pairs_;
    std::array<arch::A100Team::Turn, arch::a100_workers / 2> local_{};
};

// The copy uses all vector registers. Only TCM holds the accumulators
// between chunks, so the compute has no live vectors across the copy.
template<class Weight>
[[gnu::noinline]] inline void outer32_staged(const Weight *w, const float *x, float *tcm_acc,
                                             float *y, int k, bool first, bool last) {
    constexpr std::size_t lanes = 32;
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, lanes);
    auto acc0 = first ? zero : __riscv_vle32_v_f32m1(tcm_acc, lanes);
    auto acc1 = first ? zero : __riscv_vle32_v_f32m1(tcm_acc + lanes, lanes);
    auto acc2 = first ? zero : __riscv_vle32_v_f32m1(tcm_acc + 2 * lanes, lanes);
    auto acc3 = first ? zero : __riscv_vle32_v_f32m1(tcm_acc + 3 * lanes, lanes);
    outer32_accumulate(w, x, k, acc0, acc1, acc2, acc3);
    if (last) {
        __riscv_vse32_v_f32m1(y, outer32_sum(acc0, acc1, acc2, acc3), lanes);
    } else {
        __riscv_vse32_v_f32m1(tcm_acc, acc0, lanes);
        __riscv_vse32_v_f32m1(tcm_acc + lanes, acc1, lanes);
        __riscv_vse32_v_f32m1(tcm_acc + 2 * lanes, acc2, lanes);
        __riscv_vse32_v_f32m1(tcm_acc + 3 * lanes, acc3, lanes);
    }
}

inline int bf16_outer_kchunk() {
    static const int chunk = [] {
        const int value = tcm_setting("FLAGMEGA_K3_BF16_OUTER_KCHUNK", 2048, 512, 4096);
        return value == 1024 || value == 2048 || value == 4096 ? value : 512;
    }();
    return chunk;
}

template<class Weight>
[[gnu::noinline]] inline bool outer32_stream(spert::Context *ctx, DenseCopyRing::Turn turn,
                                           const Weight *w, const float *x, float *out,
                                           int k, int chunk) {
    constexpr int lanes = 32;
    constexpr std::size_t row_bytes = lanes * sizeof(Weight), acc_bytes = 4 * lanes * sizeof(float);
    const auto shared = ctx->shared_buffer();
    const auto x_bytes = (std::size_t(chunk) * sizeof(float) + 63) & ~std::size_t(63);
    auto *memory = static_cast<void *>(shared.data);
    auto capacity = std::size_t(shared.size);
    const auto bytes = acc_bytes + x_bytes + chunk * row_bytes;
    if (!memory || !std::align(64, bytes, memory, capacity)) return false;
    auto *tcm_acc = static_cast<float *>(memory);
    auto *x_tcm = tcm_acc + 4 * lanes;
    auto *staged = reinterpret_cast<Weight *>(reinterpret_cast<std::byte *>(x_tcm) + x_bytes);
    for (int first = 0; first < k; first += chunk) {
        const int count = std::min(chunk, k - first);
        turn.burst([&] {
            memcpy_tcm_u4(x_tcm, x + first, count * sizeof(float));
            memcpy_tcm_u4(staged, w + first * lanes, count * row_bytes);
        });
        outer32_staged(staged, x_tcm, tcm_acc, out, count, first == 0, first + count == k);
    }
    return true;
}

#if defined(FTT_SPACEMIT_IME2)
inline bool bf16_ime2_decode_enabled() {
    static const bool enabled = tcm_setting("FLAGMEGA_K3_BF16_IME2_FP16", 1, 0, 1);
    return enabled && __riscv_vsetvlmax_e32m1() == 32;
}

inline constexpr int bf16_ime2_input_padding = 64;

// The caller reserves k + bf16_ime2_input_padding elements.
inline float bf16_ime2_pack_input(_Float16 *out, const float *x, int k) {
    const float scale = ime2_activation_scale(x, k, 1, 0, k);
    if (!scale) return 0;
    for (int i = 0; i < k; i += 64) {
        constexpr std::size_t vl = 64;
        const auto v = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(x + i, vl), scale, vl);
        __riscv_vse16_v_f16m1(out + i, __riscv_vfncvt_f_f_w_f16m1(v, vl), vl);
    }
    constexpr std::size_t padding = bf16_ime2_input_padding;
    __riscv_vse16_v_f16m1(out + k, __riscv_vfmv_v_f_f16m1(_Float16(0), padding), padding);
    return 1.f / scale;
}

// Only row 0 survives vpack. Load all 64 elements at full VL so the K8
// loop can keep one vtype. The final load relies on the padded input.
template<int Lanes>
[[gnu::noinline]] inline void bf16_ime2_decode_dot(const _Float16 *a, const _Float16 *b, float *out,
                                                  int k, float scale, bool add = false) {
    static_assert(Lanes == 16 || Lanes == 32);
    int groups = k / 8;
    asm volatile(
        ".option push\n\t"
        ".option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vmv.v.i v8, 0\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t"
        "vle16.v v0, (%[a])\n\t"
        ".if %[lanes] == 32\n\t"
        "vl4re16.v v4, (%[b])\n\t"
        ".else\n\t"
        "vl2re16.v v4, (%[b])\n\t"
        ".endif\n\t"
        "addi %[a], %[a], 16\n\t"
        "addi %[b], %[b], %[stride]\n\t"
        "vfwmadot v8, v0, v4\n\t"
        "vfwmadot v10, v0, v5\n\t"
        ".if %[lanes] == 32\n\t"
        "vfwmadot v12, v0, v6\n\t"
        "vfwmadot v14, v0, v7\n\t"
        ".endif\n\t"
        "addi %[groups], %[groups], -1\n\t"
        "bnez %[groups], 1b\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vpack.vv v0, v8, v10, 2\n\t"
        "vpack.vv v2, v12, v14, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        ".if %[lanes] == 16\n\t"
        "vsetivli zero, 16, e32, m1, ta, ma\n\t"
        ".endif\n\t"
        "vfmul.vf v16, v16, %[scale]\n\t"
        "beqz %[add], 2f\n\t"
        "vle32.v v4, (%[out])\n\t"
        "vfadd.vv v16, v16, v4\n\t"
        "2:\n\t"
        "vse32.v v16, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [groups] "+&r"(groups)
        : [out] "r"(out), [scale] "f"(scale), [add] "r"(add),
          [lanes] "i"(Lanes), [stride] "i"(16 * Lanes)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17");
}

template<int Lanes>
[[gnu::noinline]] inline void bf16_ime2_decode_stream(spert::Context *ctx, DenseCopyRing::Turn turn,
                                                       const _Float16 *a, const _Float16 *weights,
                                                       float *out, int k, int chunk, float scale,
                                                       bool &input_staged) {
    const auto shared = ctx->shared_buffer();
    void *memory = shared.data;
    auto capacity = std::size_t(shared.size);
    chunk = std::min(k, chunk);
    const int padded_k = k + bf16_ime2_input_padding;
    const auto bytes = std::size_t(padded_k + chunk * Lanes) * sizeof(_Float16);
    if (!memory || !std::align(64, bytes, memory, capacity)) {
        bf16_ime2_decode_dot<Lanes>(a, weights, out, k, scale);
        return;
    }
    auto *input = static_cast<_Float16 *>(memory), *staged = input + padded_k;
    // Keep the padded activation resident across weight chunks and output tiles.
    for (int first = 0; first < k; first += chunk) {
        const int count = std::min(chunk, k - first);
        turn.burst([&] {
            if (!input_staged) memcpy_tcm_u4(input, a, padded_k * sizeof(_Float16));
            memcpy_tcm_u4(staged, weights + first * Lanes, count * Lanes * sizeof(_Float16));
        });
        input_staged = true;
        bf16_ime2_decode_dot<Lanes>(input + first, staged, out, count, scale, first != 0);
    }
}

inline void bf16_ime2_decode_worker(int id, spert::Context *ctx, DenseCopyRing::Turn turn,
                                    BF16PanelV2 panel, const _Float16 *a, float inverse, float *y,
                                    bool &input_staged) {
    const auto weights = ime2_weights(panel);
    constexpr int workers = arch::a100_workers;
    if (weights.tile_width == 16) {
        const int col = 16 * id;
        bf16_ime2_decode_stream<16>(ctx, turn, a, weights.tile(col, panel.k, 0, 16),
                                   y + col, panel.k, panel.k, inverse * weights.output_scale, input_staged);
    } else {
        constexpr int lanes = 32;
        const int tiles = panel.n / lanes;
        const int first = id * tiles / workers * lanes, end = (id + 1) * tiles / workers * lanes;
        for (int col = first; col < end; col += lanes)
            bf16_ime2_decode_stream<32>(ctx, turn, a, weights.tile(col, panel.k, 0, lanes),
                y + col, panel.k, bf16_outer_kchunk(), inverse * weights.output_scale, input_staged);
    }
}
#endif

inline void bf16_outer32_worker(int id, spert::Context *ctx, DenseCopyRing &ring,
                                const std::uint16_t *packed, const float *x,
                                float *out, int cols, int k_len) {
    constexpr int lanes = 32;
    const int col = id * lanes;
    const BF16PanelV2 panel(packed, k_len, cols);
    if (panel.ime2) {
#if defined(FTT_SPACEMIT_IME2)
        if (bf16_ime2_decode_enabled() && k_len > 0 && k_len <= 8192 && k_len % 64 == 0) {
            alignas(64) _Float16 input[8192 + bf16_ime2_input_padding];
            if (const float inverse = bf16_ime2_pack_input(input, x, k_len)) {
                bool input_staged = false;
                bf16_ime2_decode_worker(id, ctx, ring.for_worker(id), panel, input, inverse, out, input_staged);
                return;
            }
        }
#endif
        // Match the IME2 worker's output ownership when decoding canonical rows.
        const int tile_width = bf16_ime2_tile_width(k_len, cols);
        constexpr int workers = arch::a100_workers;
        const int tiles = cols / tile_width;
        const int first = id * tiles / workers * tile_width;
        const int end = (id + 1) * tiles / workers * tile_width;
        if (first == end) return;

        const auto *canonical = panel.ime2->canonical;
        const auto shared = ctx->shared_buffer();
        const auto x_bytes = std::size_t(k_len) * sizeof(float);
        const auto row_bytes = std::size_t(k_len) * sizeof(*canonical);
        if (!shared.data || shared.size < x_bytes + row_bytes) {
            bf16_decode_chunk<false>(canonical, x, out, k_len, cols, first, end);
            return;
        }
        auto *x_tcm = static_cast<float *>(shared.data);
        auto *weights = reinterpret_cast<std::uint16_t *>(x_tcm + k_len);
        const int fit = int((shared.size - x_bytes) / row_bytes);
        const auto turn = ring.for_worker(id);
        for (int begin = first; begin < end;) {
            const int count = std::min(fit, end - begin);
            turn.burst([&] {
                if (begin == first) memcpy_tcm_u4(x_tcm, x, x_bytes);
                memcpy_tcm_u4(weights, canonical + std::size_t(begin) * k_len, count * row_bytes);
            });
            bf16_decode_chunk<false>(weights, x_tcm, out + begin, k_len, count, 0, count);
            begin += count;
        }
        return;
    }
    if (col + lanes > cols) return;
    const auto *w = panel.tile(col);
    if (__riscv_vsetvlmax_e32m1() < lanes) {
        rvv_tile<1>(x, w, out + col, k_len, cols, lanes, 0, k_len);
    } else if (!outer32_stream(ctx, ring.for_worker(id), w, x, out + col, k_len,
                               std::min(k_len, bf16_outer_kchunk()))) {
        bf16_outer32_block(w, x, out + col, k_len, false);
    }
    asm volatile("" ::: "memory");
}

#define FTT_SPACEMIT_BF16_F16_WORKER 1
// x_f16 was packed once by the caller and has 64 zero padding elements.
inline void bf16_outer32_worker_f16(int id, spert::Context *ctx, DenseCopyRing &ring,
                                  const std::uint16_t *packed, const float *x,
                                  [[maybe_unused]] const _Float16 *x_f16, [[maybe_unused]] float x_inverse,
                                  float *out, int cols, int k_len) {
#if defined(FTT_SPACEMIT_IME2)
    const BF16PanelV2 panel(packed, k_len, cols);
    if (panel.ime2 && x_f16 && x_inverse > 0.f && bf16_ime2_decode_enabled()) {
        bool input_staged = false;
        bf16_ime2_decode_worker(id, ctx, ring.for_worker(id), panel, x_f16, x_inverse, out, input_staged);
        return;
    }
#endif
    bf16_outer32_worker(id, ctx, ring, packed, x, out, cols, k_len);
    asm volatile("" ::: "memory");
}

inline void f32_router_worker(int id, spert::Context *ctx, DenseCopyRing &ring,
                              const float *w, const float *x, float *logits,
                              int cols, int k_len) {
    constexpr int lanes = F32Panel::width;
    const int col = id * lanes;
    if (col + lanes > cols) return;
    const auto *weights = w + std::size_t(col) * k_len;
    static const int configured_chunk = tcm_setting("FLAGMEGA_K3_F32_DECODE_CHUNK",
        tcm_setting("FLAGMEGA_K3_ROUTER_CHUNK", 1024, 4, 4096), 4, 4096) & ~3;
    const auto shared = ctx->shared_buffer();
    constexpr std::size_t acc_bytes = 4 * lanes * sizeof(float);
    const int chunk = shared.data && shared.size > acc_bytes + 63
        ? int(std::min<std::size_t>(configured_chunk,
                    (shared.size - acc_bytes - 63) / ((lanes + 1) * sizeof(float)))) & ~3 : 0;
    if (!chunk || __riscv_vsetvlmax_e32m1() < lanes ||
        !outer32_stream(ctx, ring.for_worker(id), weights, x, logits + col, k_len, chunk)) {
        rvv_tile<1>(x, weights, logits + col, k_len, cols, lanes, 0, k_len);
    }
    asm volatile("" ::: "memory");
}

#endif

inline void bf16_outer32_tail_host(const void *raw_w, Type w_type, const float *x,
                                   float *out_tail, int tail_cols, int k_len);

inline void bf16_decode_outer(BF16PanelV2 panel, const float *x, float *y) {
    constexpr int workers = 8;
    const int lanes = panel.outer_width, tiles = panel.n / lanes;
    const int tail_col = tiles * lanes;
    const auto compute_tail = [&] {
        if (tail_col < panel.n)
            bf16_outer32_tail_host(panel.tile(tail_col), dense_bf16_type, x, y + tail_col,
                                   panel.n - tail_col, panel.k);
    };
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    static const bool stagger = tcm_setting("FLAGMEGA_K3_BF16_TCM_STAGGER", 1, 0, 1);
    DenseCopyRing ring(stagger);
#endif
    const auto task = [&](int worker, [[maybe_unused]] DenseContext *ctx) __attribute__((flatten)) {
        const int first = worker * tiles / workers * lanes;
        const int end = (worker + 1) * tiles / workers * lanes;
#if defined(FTT_RVV)
        const bool narrow = lanes == 32;
        if (first < end && (narrow ? __riscv_vsetvlmax_e32m1() >= 32 : __riscv_vsetvlmax_e32m4() >= 128)) {
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
            if (ctx) {
                const auto shared = ctx->shared_buffer();
                const std::size_t burst = 2 * std::size_t(panel.k) * lanes * sizeof(std::uint16_t);
                const auto turn = ring.for_worker(worker);
                if (narrow) {
                    const int chunk = std::min(panel.k, bf16_outer_kchunk());
                    for (int col = first; col < end; col += lanes) {
                        const auto *w = panel.tile(col);
                        if (!outer32_stream(ctx, turn, w, x, y + col, panel.k, chunk))
                            bf16_outer32_block(w, x, y + col, panel.k, false);
                    }
                    return;
                }
                if (shared.data && shared.size >= burst) {
                    auto *staged = static_cast<std::uint16_t *>(shared.data);
                    const int tile_size = lanes * panel.k;
                    for (int col = first; col < end; col += 2 * lanes) {
                        const bool pair = col + lanes < end;
                        turn.burst([&] {
                            memcpy_tcm_u4(staged, panel.tile(col), pair ? burst : burst / 2);
                        });
                        bf16_outer128_block(staged, x, y + col, panel.k);
                        if (pair) bf16_outer128_block(staged + tile_size, x, y + col + lanes, panel.k);
                    }
                    return;
                }
            }
#endif
            for (int col = first; col < end; col += lanes) {
                if (narrow) bf16_outer32_block(panel.tile(col), x, y + col, panel.k, false);
                else bf16_outer128_block(panel.tile(col), x, y + col, panel.k);
            }
            return;
        }
#endif
        rvv_rows(panel, x, y, 1, first, end);
        asm volatile("" ::: "memory");
    };
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    if (auto *stream = arch::a100_stream()) {
        auto *worker = arch::a100_team();
        const auto dispatch = [&](int id, int, spert::Context *ctx) {
            task(id, ctx);
            asm volatile("" ::: "memory");
        };
        auto work = arch::launch_a100(*stream, 0, workers, dispatch, arch::resident_dispatch);
        // Standalone decode uses the caller's X100. In a resident team one
        // worker handles the tail while peers finish their own full tiles.
        if (!worker || worker->id == 0) compute_tail();
        if (work.sync() == spert::Status::Ok) return;
        arch::parallel_for_16(0, workers, [&](int id) { task(id, nullptr); });
        return;
    }
#endif
    arch::parallel_for_16(0, workers, [&](int id) { task(id, nullptr); });
    compute_tail();
}

template<class Weight>
inline void dense_tail_rows(const Weight *w, const float *x, float *out, int cols, int k) {
    for (int first = 0; first < cols; first += 4) {
        const int count = std::min(4, cols - first);
#if defined(FTT_RVV)
        const auto wide = __riscv_vsetvlmax_e32m2();
        const auto zero = __riscv_vfmv_v_f_f32m2(0.f, wide);
        auto acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        for (int i = 0; i < k;) {
            const auto vl = __riscv_vsetvl_e32m2(k - i);
            const auto input = __riscv_vle32_v_f32m2(x + i, vl);
            const auto *row = w + std::size_t(first) * k + i;
            acc0 = __riscv_vfmacc_vv_f32m2_tu(acc0, input, load_weights(row, vl), vl);
            if (count > 1) acc1 = __riscv_vfmacc_vv_f32m2_tu(acc1, input, load_weights(row + k, vl), vl);
            if (count > 2) acc2 = __riscv_vfmacc_vv_f32m2_tu(acc2, input, load_weights(row + 2 * k, vl), vl);
            if (count > 3) acc3 = __riscv_vfmacc_vv_f32m2_tu(acc3, input, load_weights(row + 3 * k, vl), vl);
            i += int(vl);
        }
        const auto reduce = [&](vfloat32m2_t acc) {
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(
                acc, __riscv_vfmv_v_f_f32m1(0.f, 1), wide));
        };
        out[first] = reduce(acc0);
        if (count > 1) out[first + 1] = reduce(acc1);
        if (count > 2) out[first + 2] = reduce(acc2);
        if (count > 3) out[first + 3] = reduce(acc3);
#else
        float acc[4]{};
        for (int i = 0; i < k; ++i) {
            const float input = x[i];
            for (int n = 0; n < count; ++n) {
                const auto weight = w[std::size_t(first + n) * k + i];
                if constexpr (std::is_same_v<Weight, float>) acc[n] += input * weight;
                else acc[n] += input * expand(weight);
            }
        }
        std::copy_n(acc, count, out + first);
#endif
    }
}

inline float bf16_ime2_tail_dot(const _Float16 *w, const _Float16 *x, int k) {
#if defined(FTT_RVV) && defined(__riscv_zvfh)
    const auto wide = __riscv_vsetvlmax_e16m1();
    auto acc = __riscv_vfmv_v_f_f32m2(0.f, wide);
    for (int i = 0; i < k;) {
        const auto vl = __riscv_vsetvl_e16m1(k - i);
        acc = __riscv_vfwmacc_vv_f32m2_tu(acc, __riscv_vle16_v_f16m1(w + i, vl),
                                          __riscv_vle16_v_f16m1(x + i, vl), vl);
        i += int(vl);
    }
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(
        acc, __riscv_vfmv_v_f_f32m1(0.f, 1), wide));
#else
    float sum = 0.f;
    for (int i = 0; i < k; ++i) sum = std::fma(float(w[i]), float(x[i]), sum);
    return sum;
#endif
}

inline void bf16_outer32_tail_host(const void *raw_w, Type w_type, const float *x,
                                   float *out_tail, int tail_cols, int k_len) {
    if (w_type == dense_bf16_type)
        dense_tail_rows(static_cast<const std::uint16_t *>(raw_w), x, out_tail, tail_cols, k_len);
    else if (w_type == dense_f32_type)
        dense_tail_rows(static_cast<const float *>(raw_w), x, out_tail, tail_cols, k_len);
}

inline void bf16_outer32_tail_host(const _Float16 *w, const float *x,
                                   float *out_tail, int tail_cols, int k_len) {
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    if (bf16_ime2_decode_enabled() && k_len <= 8192 && k_len > 0 && k_len % 64 == 0) {
        alignas(64) _Float16 input[8192 + bf16_ime2_input_padding];
        if (const float inverse = bf16_ime2_pack_input(input, x, k_len)) {
            for (int col = 0; col < tail_cols; ++col)
                out_tail[col] = bf16_ime2_tail_dot(w + std::size_t(col) * k_len, input, k_len) * inverse;
            return;
        }
    }
#endif
    for (int col = 0; col < tail_cols; ++col) {
        float sum = 0.f;
        for (int i = 0; i < k_len; ++i) sum = std::fma(float(w[std::size_t(col) * k_len + i]), x[i], sum);
        out_tail[col] = sum;
    }
}

// The fused entry point can select the packed tail without exposing the layout.
inline void bf16_outer32_tail_host(BF16PanelV2 panel, const float *x, float *out_tail,
                                   int first_col, int tail_cols) {
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    if (panel.ime2 && bf16_ime2_decode_enabled()) {
        bf16_outer32_tail_host(panel.ime2->weights + std::size_t(first_col) * panel.k,
                               x, out_tail, tail_cols, panel.k);
        return;
    }
#endif
    bf16_outer32_tail_host(panel.tile(first_col), dense_bf16_type, x, out_tail, tail_cols, panel.k);
}

#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
inline bool bf16_decode_ime2(BF16PanelV2 panel, const float *x, float *y) {
    if (!bf16_ime2_decode_enabled() || panel.k <= 0 || panel.k > 8192 || panel.k % 64 != 0) return false;
    auto *stream = arch::a100_stream();
    if (!stream) return false;
    alignas(64) _Float16 input[8192 + bf16_ime2_input_padding];
    const float inverse = bf16_ime2_pack_input(input, x, panel.k);
    if (!inverse) return false;
    const auto weights = ime2_weights(panel);
    static const bool stagger = tcm_setting("FLAGMEGA_K3_BF16_TCM_STAGGER", 1, 0, 1);
    DenseCopyRing ring(stagger);
    const auto dispatch = [&](int id, int, spert::Context *ctx) {
        bool input_staged = false;
        bf16_ime2_decode_worker(id, ctx, ring.for_worker(id), panel, input, inverse, y, input_staged);
        if (id < weights.canonical_tail) {
            const int col = panel.n - weights.canonical_tail + id;
            y[col] = bf16_ime2_tail_dot(weights.data + std::size_t(col) * panel.k, input, panel.k) * inverse;
        }
    };
    auto work = arch::launch_a100(*stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
    return work.sync() == spert::Status::Ok;
}
#endif

#if defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
inline bool bf16_decode_pair_rows(const void *w0_data, const void *w0_panel, Type w0_type, int cols0, float *out0,
                                  const void *w1_data, const void *w1_panel, Type w1_type, int cols1, float *out1,
                                  const float *x, int k_len) {
    if (w0_type != dense_bf16_type || w1_type != dense_bf16_type || k_len != 2048 || cols0 != 128 || cols1 != 512 ||
        (!w0_panel && !w0_data) || (!w1_panel && !w1_data)) return false;
    if (arch::a100_team() || arch::ThreadPool::in_dispatch()) return false;
    auto *stream = arch::a100_stream();
    if (!stream) return false;
    constexpr int workers = arch::a100_workers;
    static const bool stagger = tcm_setting("FLAGMEGA_K3_BF16_TCM_STAGGER", 1, 0, 1);
    static const int packed_bytes = tcm_setting("FLAGMEGA_K3_BF16_TCM_BYTES", 262144, 1, 384 * 1024);
    static const int raw_bytes = tcm_setting("FLAGMEGA_K3_BF16_TCM_BYTES", 131072, 1, 384 * 1024);
    DenseCopyRing ring(stagger);
    const BF16PanelV2 first(static_cast<const std::uint16_t *>(w0_panel), k_len, cols0);
    const BF16PanelV2 second(static_cast<const std::uint16_t *>(w1_panel), k_len, cols1);
#if defined(FTT_SPACEMIT_IME2)
    alignas(64) _Float16 input[2048 + bf16_ime2_input_padding];
    const float inverse = (first.ime2 || second.ime2) && bf16_ime2_decode_enabled()
        ? bf16_ime2_pack_input(input, x, k_len) : 0.f;
#endif
    const auto dispatch = [&](int id, int, spert::Context *ctx) {
        const auto shared = ctx->shared_buffer();
        const auto x_bytes = std::size_t(k_len) * sizeof(float);
        const auto row_bytes = std::size_t(k_len) * sizeof(std::uint16_t);
        auto *x_tcm = static_cast<float *>(shared.data);
        const auto capacity = shared.data && shared.size > x_bytes ? shared.size - x_bytes : 0;
        const auto turn = ring.for_worker(id);
        bool input_staged = false;
#if defined(FTT_SPACEMIT_IME2)
        bool half_input_staged = false;
#endif
        const auto project = [&]<bool Packed>(const void *raw, int cols, float *out) {
            const auto *w = static_cast<const std::uint16_t *>(raw);
            int first = id * cols / workers;
            const int end = (id + 1) * cols / workers;
            const int fit = int(std::min(capacity, std::size_t(Packed ? packed_bytes : raw_bytes)) / row_bytes);
            const int chunk = Packed && fit < end - first ? fit / panel_n * panel_n : fit;
            for (; chunk && first < end;) {
                const int count = std::min(chunk, end - first);
                auto *weights = reinterpret_cast<std::uint16_t *>(x_tcm + k_len);
                turn.burst([&] {
                    if (!input_staged) memcpy_tcm_u4(x_tcm, x, x_bytes);
                    memcpy_tcm_u4(weights, w + std::size_t(first) * k_len, count * row_bytes);
                });
                input_staged = true;
                bf16_decode_chunk<Packed>(weights, x_tcm, out + first, k_len, count, 0, count);
                first += count;
            }
            bf16_decode_chunk<Packed>(w, input_staged ? x_tcm : x, out, k_len, cols, first, end);
        };
        const auto run = [&](BF16PanelV2 panel, const void *canonical, float *out) {
            if (panel.ime2) {
#if defined(FTT_SPACEMIT_IME2)
                if (inverse) {
                    bf16_ime2_decode_worker(id, ctx, turn, panel, input, inverse, out, half_input_staged);
                    // The FP16 staging region overlaps the legacy FP32 input.
                    input_staged = false;
                    return;
                }
#endif
                project.template operator()<false>(panel.ime2->canonical, panel.n, out);
            } else if (panel.data) {
                project.template operator()<true>(panel.data, panel.n, out);
            } else {
                project.template operator()<false>(canonical, panel.n, out);
            }
        };
        run(first, w0_data, out0);
        run(second, w1_data, out1);
        asm volatile("" ::: "memory");
    };
    auto work = arch::launch_a100(*stream, 0, workers, dispatch, arch::resident_dispatch);
    return work.sync() == spert::Status::Ok;
}
#else
inline bool bf16_decode_pair_rows(const void *, const void *, Type, int, float *,
                                  const void *, const void *, Type, int, float *, const float *, int) {
    return false;
}
#endif

// Keep the sigmoid's RVV register allocation independent of the projection
// and mix loops. GCC's early scheduler hoists LMUL4 polynomial constants
// into overlapping live ranges, so keep the sigmoid's evaluation order.
template<class ApplySigmoid>
#if defined(__GNUC__) && !defined(__clang__) && defined(FTT_RVV)
[[gnu::optimize("no-schedule-insns")]]
#endif
[[gnu::noinline]] inline void bf16_hc_up_apply_sigmoid(ApplySigmoid &apply, float *gate, int count) {
    apply(gate, count);
    asm volatile("" ::: "memory");
}

#if defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
using HcContext = spert::Context;
#else
using HcContext = void;
class DenseCopyRing;
#endif

template<class ApplySigmoid>
[[gnu::noinline]] inline void bf16_hc_up_pre_mix_slice(
    int id, [[maybe_unused]] HcContext *ctx, [[maybe_unused]] DenseCopyRing *ring,
    BF16PanelV2 panel, const float *x, const float *streams, const float *scale,
    bool uniform_scale, float uniform_alpha, float *out, ApplySigmoid apply_sigmoid) {
    constexpr int width = 2048, k = 256, lanes = 128, columns = 2 * lanes;
    const int col = id * columns;
    alignas(64) float gate[columns];
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_SPACEMIT_IME2)
    alignas(64) _Float16 half_input[k + bf16_ime2_input_padding];
    const float inverse = panel.ime2 && ctx && bf16_ime2_decode_enabled()
        ? bf16_ime2_pack_input(half_input, x, k) : 0.f;
#endif
#if defined(FTT_RVV)
    if (__riscv_vsetvlmax_e32m4() >= lanes) {
        const float *input = x;
        alignas(64) float local_sum[columns];
        auto *sum_buf = local_sum;
        auto *gate_buf = gate;
#if defined(FTT_SPACEMIT_SPERT)
        float *x_tcm = nullptr;
        std::uint16_t *weights = nullptr;
        DenseCopyRing::Turn turn;
        constexpr auto x_bytes = k * sizeof(float);
        constexpr auto vector_bytes = columns * sizeof(float);
        constexpr auto w_bytes = k * columns * sizeof(std::uint16_t);
        if (ctx && ring) {
            const auto shared = ctx->shared_buffer();
            if (shared.data && shared.size >= x_bytes + 2 * vector_bytes + w_bytes) {
                x_tcm = static_cast<float *>(shared.data);
                input = x_tcm;
                sum_buf = x_tcm + k;
                gate_buf = sum_buf + columns;
                weights = reinterpret_cast<std::uint16_t *>(gate_buf + columns);
                turn = ring->for_worker(id);
            }
        }
#endif
        std::fill_n(sum_buf, columns, 0.f);
        for (int s = 0; s < 4; ++s) {
            const auto *w = panel.tile(s * width + col);
#if defined(FTT_SPACEMIT_SPERT)
#if defined(FTT_SPACEMIT_IME2)
            if (inverse) {
                const auto *half_weights = panel.ime2->weights + std::size_t(s * width + col) * k;
                const _Float16 *a = half_input;
                if (weights) {
                    auto *half_tcm = reinterpret_cast<_Float16 *>(x_tcm);
                    auto *staged = reinterpret_cast<_Float16 *>(weights);
                    turn.burst([&] {
                        if (s == 0) memcpy_tcm_u4(half_tcm, half_input, sizeof(half_input));
                        memcpy_tcm_u4(staged, half_weights, w_bytes);
                    });
                    a = half_tcm;
                    half_weights = staged;
                }
                for (int j = 0; j < columns; j += 32)
                    bf16_ime2_decode_dot<32>(a, half_weights + j * k, gate_buf + j, k,
                                             inverse * panel.ime2->output_scale);
            } else
#endif
            if (weights && !panel.ime2) {
                turn.burst([&] {
                    if (s == 0) memcpy_tcm_u4(x_tcm, x, x_bytes);
                    memcpy_tcm_u4(weights, w, w_bytes);
                });
                bf16_outer128_block(weights, input, gate_buf, k);
                bf16_outer128_block(weights + lanes * k, input, gate_buf + lanes, k);
            } else
#endif
            if (panel.ime2) {
                bf16_decode_chunk<false>(w, x, gate_buf, k, columns, 0, columns);
            } else {
                bf16_outer128_block(w, x, gate_buf, k);
                bf16_outer128_block(w + lanes * k, x, gate_buf + lanes, k);
            }
            bf16_hc_up_apply_sigmoid(apply_sigmoid, gate_buf, columns);
            const auto *src = streams + s * width + col;
            for (int j = 0; j < columns; j += lanes) {
                auto sum = __riscv_vle32_v_f32m4(sum_buf + j, lanes);
                sum = __riscv_vfmacc_vv_f32m4(sum, __riscv_vle32_v_f32m4(src + j, lanes),
                                              __riscv_vle32_v_f32m4(gate_buf + j, lanes), lanes);
                if (s == 3) {
                    if (uniform_scale) sum = __riscv_vfmul_vf_f32m4(sum, uniform_alpha, lanes);
                    else if (scale) sum = __riscv_vfmul_vv_f32m4(sum, __riscv_vle32_v_f32m4(scale + col + j, lanes), lanes);
                    __riscv_vse32_v_f32m4(out + col + j, sum, lanes);
                } else {
                    __riscv_vse32_v_f32m4(sum_buf + j, sum, lanes);
                }
            }
            // Keep the accumulated row in TCM across projection and sigmoid calls.
            asm volatile("" ::: "memory");
        }
        return;
    }
#endif
    float sum[columns]{};
    for (int s = 0; s < 4; ++s) {
        const auto *w = panel.tile(s * width + col);
        if (panel.ime2) {
            bf16_decode_chunk<false>(w, x, gate, k, columns, 0, columns);
        } else {
            rvv_tile<1>(x, w, gate, k, lanes, lanes, 0, k);
            rvv_tile<1>(x, w + lanes * k, gate + lanes, k, lanes, lanes, 0, k);
        }
        bf16_hc_up_apply_sigmoid(apply_sigmoid, gate, columns);
        for (int j = 0; j < columns; ++j)
            sum[j] = std::fma(streams[s * width + col + j], gate[j], sum[j]);
    }
    for (int j = 0; j < columns; ++j)
        out[col + j] = sum[j] * (uniform_scale ? uniform_alpha : scale ? scale[col + j] : 1.f);
    asm volatile("" ::: "memory");
}

#if defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
inline void bf16_hc_up_pre_mix_worker(int id, spert::Context *ctx, DenseCopyRing &ring,
                                      const std::uint16_t *packed, const float *x,
                                      const float *streams, const float *mix_scale, float *out) {
    const BF16PanelV2 panel(packed, 256, 8192);
    bf16_hc_up_pre_mix_slice(id, ctx, &ring, panel, x, streams, mix_scale, false, 0.f, out,
        [](float *gate, int count) {
            for (int i = 0; i < count;) {
                const auto vl = __riscv_vsetvl_e32m4(count - i);
                __riscv_vse32_v_f32m4(gate + i, sigmoid_rvv(__riscv_vle32_v_f32m4(gate + i, vl), vl), vl);
                i += int(vl);
            }
        });
    asm volatile("" ::: "memory");
}
#endif

template<class ApplySigmoid>
inline void bf16_hc_up_pre_mix_outer128(BF16PanelV2 panel, const float *x, const float *streams,
                                        const float *scale, bool uniform_scale, float uniform_alpha,
                                        float *out, ApplySigmoid apply_sigmoid) {
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_SPERT)
    static const bool stagger = tcm_setting("FLAGMEGA_K3_BF16_TCM_STAGGER", 1, 0, 1);
    DenseCopyRing copy_ring(stagger);
    auto *ring = &copy_ring;
#else
    DenseCopyRing *ring = nullptr;
#endif
    dense_parallel([&](int id, DenseContext *ctx) {
        bf16_hc_up_pre_mix_slice(id, ctx, ring, panel, x, streams, scale,
                                 uniform_scale, uniform_alpha, out, apply_sigmoid);
        asm volatile("" ::: "memory");
    }, 8);
}

inline void f32_gate(const float *x, const float *w, float *y, int rows, int k) {
    if (rows < 32) {
        arch::parallel_for_x100(0, rows, [&](int row) {
            y[row] = f32_dot(x + std::size_t(row) * k, w, 0, k);
        });
        return;
    }
    const int workers = rows >= 64 ? 8 : 16;
    dense_parallel([&](int worker) {
        for (int row = rows * worker / workers; row < rows * (worker + 1) / workers; ++row)
            y[row] = f32_dot(x + std::size_t(row) * k, w, 0, k);
    }, workers);
}

// Dense 32-lane router panels, one activation row.
template<class OnWorker0>
inline void f32_decode_rows_impl(F32Panel panel, const float *x, float *y, OnWorker0 on_worker0) {
    constexpr bool finish = !std::is_same_v<OnWorker0, std::nullptr_t>;
    constexpr int tile_width = F32Panel::width;
    const int k = panel.k, n = panel.n;
    static const double share = arch::k3_decode_share("FLAGMEGA_K3_ROUTER_X100_SHARE", 0);
    static const bool a100_only = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ROUTER_A100_ONLY");
        return setting && std::string_view(setting) == "1";
    }();
    constexpr int workers = arch::a100_workers;
    const int a100_tiles = finish || arch::a100_team() || a100_only ? workers
                         : workers - int(std::lround(workers * share));
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    static const bool stagger = tcm_setting("FLAGMEGA_K3_ROUTER_TCM_STAGGER", 1, 0, 1);
    DenseCopyRing ring(stagger);
#endif
    const auto task = [&](int worker, [[maybe_unused]] DenseContext *ctx) __attribute__((flatten)) {
        const int tile = worker < workers ? worker : a100_tiles + worker - workers;
        const int col = tile * tile_width;
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
        if (ctx) {
            if (tile >= a100_tiles) return;
            f32_router_worker(worker, ctx, ring, panel.data, x, y, n, k);
            return;
        }
#endif
        if (worker < a100_tiles || worker >= workers)
            rvv_tile<1>(x, panel.tile(col), y + col, k, n, tile_width, 0, k);
        asm volatile("" ::: "memory");
    };
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    if constexpr (finish) {
        if (auto *stream = arch::a100_stream()) {
            auto *worker = arch::a100_team();
            arch::A100Team team;
            std::exception_ptr finish_error;
            const auto dispatch = [&](int id, int, spert::Context *ctx) {
                try {
                    task(id, ctx);
                } catch (...) {
                    if (!worker) team.failed.store(true, std::memory_order_release);
                    throw;
                }
                int sense = 0;
                if (worker) worker->barrier();
                else team.barrier(sense);
                if (id == 0) {
                    if (worker) on_worker0();
                    else {
                        try {
                            on_worker0();
                        } catch (...) {
                            finish_error = std::current_exception();
                        }
                    }
                }
                asm volatile("" ::: "memory");
            };
            auto work = arch::launch_a100(*stream, 0, workers, dispatch, arch::resident_dispatch);
            const auto status = work.sync();
            if (finish_error) std::rethrow_exception(finish_error);
            if (status == spert::Status::Ok) return;
        }
    }
#endif
    dense_parallel(task, 2 * workers - a100_tiles);
    if constexpr (finish) arch::a100_single(on_worker0);
}

inline void f32_decode_rows(F32Panel panel, const float *x, float *y) {
    f32_decode_rows_impl(panel, x, y, nullptr);
}

// The epilogue runs once with the complete router row visible.
template<class OnWorker0>
inline void f32_decode_rows_and_finish(F32Panel panel, const float *x, float *y, OnWorker0 on_worker0) {
    f32_decode_rows_impl(panel, x, y, on_worker0);
}

enum class Prefill { rvv, single_f16, dual_f16 };

template<class Weight>
void linear(DensePanel<Weight> panel, const float *x, float *y, int rows,
            [[maybe_unused]] Prefill precision = Prefill::single_f16,
            [[maybe_unused]] int host_rows = -1, [[maybe_unused]] bool use_tcm = true) {
    const int k = panel.k, n = panel.n;
    if (rows <= 0 || n <= 0) return;
    if (k == 0) {
        arch::a100_single([&] { std::fill_n(y, std::size_t(rows) * n, 0.f); });
        return;
    }
    if constexpr (std::is_same_v<Weight, std::uint16_t>) {
        if (panel.ime2 && rows < 32) {
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
            if (rows == 1 && bf16_decode_ime2(panel, x, y)) return;
#endif
            const auto run = [&](int id) {
                constexpr int workers = arch::a100_workers;
                rvv_rows(panel, x, y, rows, id * n / workers, (id + 1) * n / workers);
            };
            arch::parallel_for_16(0, arch::a100_workers, run);
            return;
        }
        if (rows < 32 && (ime2_bf16_shape(k, n) || panel.outer_width)) {
            for (int row = 0; row < rows; ++row) {
                const auto *input = x + std::size_t(row) * k;
                auto *output = y + std::size_t(row) * n;
                if (panel.outer_width) bf16_decode_outer(panel, input, output);
                else bf16_decode_rows<true>(panel.data, input, output, k, n);
            }
            return;
        }
    }
    if (rows > 1 && rows < 32) {
        for (int row = 0; row < rows; ++row)
            linear(panel, x + std::size_t(row) * k, y + std::size_t(row) * n, 1, precision, host_rows, use_tcm);
        return;
    }
    constexpr int tile_width = DensePanel<Weight>::width;
    if constexpr (std::is_same_v<Weight, float>) {
        if (rows == 1 && router_shape(k, n)) {
            f32_decode_rows(panel, x, y);
            return;
        }
    }
    if (rows == 1 && n <= 512 && k >= 1024) {
        constexpr int splits = 16;
        alignas(64) float local_partials[splits * 512];
        auto *worker = arch::a100_team();
        auto partials = worker ? worker->team->shared_scratch<float>(splits * n, 1)
                               : std::span<float>(local_partials, splits * n);
        // X100 cores have higher clocks. Split K so even a single short N
        // projection has work for all cores, including a compact N tail.
        const auto split = [k](int worker) {
            return 4 * ((k / 4) * (worker * 8 + 2 * std::max(0, worker - 8)) / 144);
        };
        dense_parallel([&](int worker) {
            auto *out = partials.data() + worker * n;
            const int first = split(worker), end = worker == 15 ? k : split(worker + 1);
            for (int col = 0; col < n; col += tile_width)
                rvv_tile<1>(x, panel.tile(col), out + col, k, n, std::min(tile_width, n - col), first, end);
        });
        const auto merge = [&](int first, int end) {
#if defined(FTT_RVV)
            for (int col = first; col < end;) {
                const auto vl = __riscv_vsetvl_e32m4(end - col);
                auto sum = __riscv_vle32_v_f32m4(partials.data() + col, vl);
                for (int i = 1; i < splits; ++i)
                    sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(partials.data() + i * n + col, vl), vl);
                __riscv_vse32_v_f32m4(y + col, sum, vl);
                col += int(vl);
            }
#else
            for (int col = first; col < end; ++col) {
                float sum = 0;
                for (int i = 0; i < splits; ++i) sum += partials[i * n + col];
                y[col] = sum;
            }
#endif
        };
        if (worker) worker->run_parallel(n, merge);
        else merge(0, n);
        return;
    }
#if defined(FTT_RVV) && defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT)
    if (rows >= 32 && precision != Prefill::rvv) {
        const auto weights = ime2_weights(panel);
        if constexpr (std::is_same_v<Weight, float>) {
            if (ime2_prefill<true>(panel, weights, x, y, rows, host_rows, use_tcm)) return;
        } else {
            if (precision == Prefill::dual_f16
                    ? ime2_prefill<true>(panel, weights, x, y, rows, host_rows, use_tcm)
                    : ime2_prefill<false>(panel, weights, x, y, rows, host_rows, use_tcm)) return;
        }
    }
#endif
    const int panel_width = panel.tile_width();
    const int tiles = (n + panel_width - 1) / panel_width;
    const int workers = rows >= 64 ? 8 : 16;
    dense_parallel([&](int worker) {
        if (rows > 1 && tiles <= workers) {
            const int first = rows * worker / workers, end = rows * (worker + 1) / workers;
            rvv_rows(panel, x + std::size_t(first) * k, y + std::size_t(first) * n, end - first, 0, n);
        } else {
            const int first = tiles * worker / workers * panel_width;
            const int end = std::min(n, tiles * (worker + 1) / workers * panel_width);
            rvv_rows(panel, x, y, rows, first, end);
        }
    }, workers);
}
}
