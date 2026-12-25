#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "kernels.h"
#include "tcm_copy.h"

namespace ftt::k3 {
inline constexpr Index k3_prefill_tokens = 64;

template<class Fn>
inline void recurrent_rows(Index tokens, Index work, Fn fn, Index size = std::numeric_limits<Index>::max()) {
    if (arch::a100_team()) arch::parallel_for(work, fn);
    else if (tokens >= k3_prefill_tokens) arch::parallel_for_x100(0, work, fn);
    else if (size > 8192) arch::parallel_for(work, fn);
    else for (Index i = 0; i < work; ++i) fn(i);
}

inline bool gdn_conv_a100_enabled() {
    static const bool enabled = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_GDN_CONV_A100");
        return !setting || std::string_view(setting) != "0";
    }();
    return enabled;
}

[[gnu::noinline]] inline void gdn_convolution_impl(Args inputs, Args outputs, int taps,
                                                  std::string_view order, int worker_id) {
    const auto &x = arg(inputs, 0), &history = arg(inputs, 1), &weight = arg(inputs, 3);
    const auto &out = arg(outputs, 0), &next = arg(outputs, 1);
    constexpr Index max_taps = 8;
    if (taps < 1 || taps > max_taps) throw std::invalid_argument("GDN convolution tap count");
    const Index width = x.width(), lanes = history.width(), rows = x.size() / width;
    constexpr Index tile = 256;
    const auto dispatch = [&](Index tiles, const auto &fn) {
        if (worker_id >= 0) {
            for (Index i = worker_id * tiles / arch::a100_workers;
                 i < (worker_id + 1) * tiles / arch::a100_workers; ++i) fn(i);
        } else if (rows == 1 && lanes == 8 && !gdn_conv_a100_enabled() && !arch::a100_team())
            arch::parallel_for_x100(0, tiles, fn);
        else if (rows >= 32) arch::parallel_for_all_16(tiles, fn);
        else if (!arch::parallel_for_a100(0, tiles, fn)) arch::parallel_for_x100(0, tiles, fn);
    };
#if defined(FTT_RVV)
    if (x.dense_f32() && out.dense_f32() && weight.dense_f32() && history.type == Type::f32 &&
        next.type == Type::f32 && history.stride[3] == 1 && next.stride == history.stride &&
        x.data != out.data) {
        const bool packed_gdn_shape =
            (weight.rank == 3 && weight.shape[0] == width && weight.shape[1] == 1 && weight.shape[2] == taps)
            || (weight.rank == 2 && weight.shape[0] == width && weight.shape[1] == taps);
        if (rows == 1 && taps == 4 && lanes == 8 && width % lanes == 0 && weight.panel &&
            __riscv_vsetvlmax_e32m1() >= std::size_t(lanes) &&
            packed_gdn_shape &&
            history.dense_f32() && next.dense_f32() && history.stride[1] == 3 * lanes &&
            history.stride[2] == lanes) {
            const bool current_first = order == "current_first";
            const auto *weights = reinterpret_cast<const float *>(weight.panel);
            constexpr Index decode_tile = 1024;
            dispatch((width + decode_tile - 1) / decode_tile, [&](Index item) {
                const Index start = item * decode_tile, end = std::min(width, start + decode_tile);
                const auto vl = std::size_t(lanes);
                constexpr Index silu_tile = 128;
                float sums[silu_tile];
                for (Index first = start; first < end; first += silu_tile) {
                    const Index last = std::min(end, first + silu_tile);
                    const auto convolve_group = [&](Index channel, vfloat32m1_t &h1, vfloat32m1_t &h2,
                                                      vfloat32m1_t &input) __attribute__((always_inline)) {
                        const auto *old = history.floats() + 3 * channel;
                        const auto *w = weights + channel * 4;
                        const auto h0 = __riscv_vle32_v_f32m1(old, vl);
                        h1 = __riscv_vle32_v_f32m1(old + lanes, vl);
                        h2 = __riscv_vle32_v_f32m1(old + 2 * lanes, vl);
                        input = __riscv_vle32_v_f32m1(x.floats() + channel, vl);
                        const auto w3 = __riscv_vle32_v_f32m1(w + 3 * lanes, vl);
                        auto sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
                        if (current_first) sum = __riscv_vfmacc_vv_f32m1(sum, input, w3, vl);
                        sum = __riscv_vfmacc_vv_f32m1(sum, h0, __riscv_vle32_v_f32m1(w, vl), vl);
                        sum = __riscv_vfmacc_vv_f32m1(sum, h1, __riscv_vle32_v_f32m1(w + lanes, vl), vl);
                        sum = __riscv_vfmacc_vv_f32m1(sum, h2, __riscv_vle32_v_f32m1(w + 2 * lanes, vl), vl);
                        if (!current_first) sum = __riscv_vfmacc_vv_f32m1(sum, input, w3, vl);
                        return sum;
                    };
                    const auto store_group = [&](Index channel, vfloat32m1_t h1, vfloat32m1_t h2,
                                                 vfloat32m1_t input, vfloat32m1_t sum) __attribute__((always_inline)) {
                        auto *updated = next.floats() + 3 * channel;
                        __riscv_vse32_v_f32m1(updated, h1, vl);
                        __riscv_vse32_v_f32m1(updated + lanes, h2, vl);
                        __riscv_vse32_v_f32m1(updated + 2 * lanes, input, vl);
                        __riscv_vse32_v_f32m1(sums + channel - first, sum, vl);
                    };
                    Index channel = first;
                    for (; channel + 4 * lanes <= last; channel += 4 * lanes) {
                        const Index c1 = channel + lanes, c2 = channel + 2 * lanes, c3 = channel + 3 * lanes;
                        vfloat32m1_t h10, h20, input0, h11, h21, input1, h12, h22, input2, h13, h23, input3;
                        const auto sum0 = convolve_group(channel, h10, h20, input0);
                        const auto sum1 = convolve_group(c1, h11, h21, input1);
                        const auto sum2 = convolve_group(c2, h12, h22, input2);
                        const auto sum3 = convolve_group(c3, h13, h23, input3);
                        store_group(channel, h10, h20, input0, sum0);
                        store_group(c1, h11, h21, input1, sum1);
                        store_group(c2, h12, h22, input2, sum2);
                        store_group(c3, h13, h23, input3, sum3);
                    }
                    for (; channel < last; channel += lanes) {
                        vfloat32m1_t h1, h2, input;
                        const auto sum = convolve_group(channel, h1, h2, input);
                        store_group(channel, h1, h2, input, sum);
                    }
                    sigmoid_range<true>(sums, out.floats() + first, last - first);
                }
            });
            return;
        }
        const auto convolve = [&](Index item) {
            const Index first = item * tile, count = std::min(tile, width - first);
            float past[max_taps][tile], weights[max_taps][tile];
            for (Index j = 0; j < count;) {
                const Index channel = first + j;
                const Index length = std::min(count - j, lanes - channel % lanes);
                const Index at = channel / lanes * history.stride[1] + channel % lanes;
                for (Index tap = 0; tap < taps - 1; ++tap) {
                    std::copy_n(history.floats() + at + tap * history.stride[2], length, past[tap] + j);
                }
                j += length;
            }
            if (weight.panel && taps == 4 && lanes == 8 && width % lanes == 0) {
                const auto *packed_w = reinterpret_cast<const float *>(weight.panel);
                for (Index j = 0; j < count; j += lanes) {
                    const Index channel = first + j;
                    const Index length = std::min(lanes, count - j);
                    const auto *group = packed_w + channel * 4;
                    for (Index tap = 0; tap < 4; ++tap) {
                        std::copy_n(group + tap * lanes, length, weights[tap] + j);
                    }
                }
            } else {
                for (Index j = 0; j < count;) {
                    const auto vl = __riscv_vsetvl_e32m4(count - j);
                    for (Index tap = 0; tap < taps; ++tap) {
                        const auto w = __riscv_vlse32_v_f32m4(weight.floats() + (first + j) * taps + tap,
                                                             taps * sizeof(float), vl);
                        __riscv_vse32_v_f32m4(weights[tap] + j, w, vl);
                    }
                    j += vl;
                }
            }
            const auto source = [&](Index row) -> const float * {
                return row < 0 ? past[row + taps - 1] : x.floats() + row * width + first;
            };
            const bool current_first = order == "current_first";
            for (Index row = 0; row < rows; ++row) {
                for (Index j = 0; j < count;) {
                    const auto vl = __riscv_vsetvl_e32m4(count - j);
                    auto sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
                    for (Index i = 0; i < taps; ++i) {
                        const Index tap = current_first ? (i == 0 ? taps - 1 : i - 1) : i;
                        const auto v = __riscv_vle32_v_f32m4(source(row - (taps - 1 - tap)) + j, vl);
                        sum = __riscv_vfmacc_vv_f32m4(sum, v, __riscv_vle32_v_f32m4(weights[tap] + j, vl), vl);
                    }
                    const auto result = __riscv_vfmul_vv_f32m4(sum, sigmoid_rvv(sum, vl), vl);
                    __riscv_vse32_v_f32m4(out.floats() + row * width + first + j, result, vl);
                    j += vl;
                }
            }
            for (Index j = 0; j < count;) {
                const Index channel = first + j;
                const Index length = std::min(count - j, lanes - channel % lanes);
                const Index at = channel / lanes * next.stride[1] + channel % lanes;
                for (Index tap = 0; tap < taps - 1; ++tap) {
                    std::copy_n(source(rows - (taps - 1 - tap)) + j, length, next.floats() + at + tap * next.stride[2]);
                }
                j += length;
            }
        };
        dispatch((width + tile - 1) / tile, convolve);
        return;
    }
#endif
    dispatch((width + tile - 1) / tile, [&](Index item) {
        const Index first = item * tile, count = std::min(tile, width - first);
        float window[max_taps][tile], weights[max_taps][tile], result[tile];
        for (Index j = 0; j < count; ++j) {
            const Index channel = first + j;
            const Index at = channel / lanes * history.stride[1] + channel % lanes;
            for (Index tap = 0; tap < taps - 1; ++tap) {
                window[tap][j] = history.get_at(at + tap * history.stride[2]);
            }
            if (weight.panel && taps == 4 && lanes == 8 && width % lanes == 0) {
                const auto *packed_w = reinterpret_cast<const float *>(weight.panel);
                const Index group = (channel / lanes) * (lanes * 4);
                const Index lane = channel % lanes;
                for (Index tap = 0; tap < 4; ++tap) weights[tap][j] = packed_w[group + tap * lanes + lane];
            } else {
                for (Index tap = 0; tap < taps; ++tap) weights[tap][j] = weight.get(channel * taps + tap);
            }
        }
        Index oldest = 0;
        const bool current_first = order == "current_first";
        for (Index row = 0; row < rows; ++row) {
            const Index current = (oldest + taps - 1) % taps;
            if (x.dense_f32()) {
                std::copy_n(x.floats() + row * width + first, count, window[current]);
            } else {
                for (Index j = 0; j < count; ++j) window[current][j] = x.get(row * width + first + j);
            }
#if defined(FTT_RVV)
            for (Index j = 0; j < count;) {
                const auto vl = __riscv_vsetvl_e32m4(count - j);
                auto sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
                for (int i = 0; i < taps; ++i) {
                    const Index tap = current_first ? (i + taps - 1) % taps : i;
                    const auto v = __riscv_vle32_v_f32m4(window[(oldest + tap) % taps] + j, vl);
                    const auto w = __riscv_vle32_v_f32m4(weights[tap] + j, vl);
                    sum = __riscv_vfmacc_vv_f32m4(sum, v, w, vl);
                }
                __riscv_vse32_v_f32m4(result + j, sum, vl);
                j += vl;
            }
#else
            std::fill_n(result, count, 0.f);
            for (int i = 0; i < taps; ++i) {
                const Index tap = current_first ? (i + taps - 1) % taps : i;
                const float *values = window[(oldest + tap) % taps];
                for (Index j = 0; j < count; ++j) result[j] = std::fma(values[j], weights[tap][j], result[j]);
            }
#endif
            if (out.dense_f32()) {
                sigmoid_range<true>(result, out.floats() + row * width + first, count);
            } else {
                for (Index j = 0; j < count; ++j) out.set(row * width + first + j, ftt::silu(result[j]));
            }
            oldest = (oldest + 1) % taps;
        }
        for (Index j = 0; j < count; ++j) {
            const Index channel = first + j;
            const Index at = channel / lanes * history.stride[1] + channel % lanes;
            for (Index tap = 0; tap < taps - 1; ++tap) {
                next.set_at(at + tap * history.stride[2], window[(oldest + tap) % taps][j]);
            }
        }
    });
}

[[gnu::noinline]] inline void gdn_convolution(Args inputs, Args outputs, int taps, std::string_view order) {
    gdn_convolution_impl(inputs, outputs, taps, order, -1);
    asm volatile("" ::: "memory");
}

inline void gdn_step(float *state, const float *q, const float *k, const float *v,
                     float beta, float decay, float *y, [[maybe_unused]] float *delta, Index kd, Index vd,
                     [[maybe_unused]] bool decode, [[maybe_unused]] bool staged = false) {
#if defined(FTT_RVV)
    if (decode && kd == 128 && vd == 128 && __riscv_vsetvlmax_e32m4() >= 128) {
        for (Index j = 0; j < vd;) {
            const auto vl = __riscv_vsetvl_e32m4(vd - j);
            auto proj0 = __riscv_vfmv_v_f_f32m4(0.f, vl), proj1 = proj0;
            Index i = 0;
            for (; i + 3 < kd; i += 4) {
#if defined(__riscv_zicbop)
                if (!staged && i + 4 < kd) __builtin_prefetch(state + (i + 4) * vd + j, 0, 0);
#endif
                const auto *row = state + i * vd + j;
                const auto p0 = __riscv_vle32_v_f32m4(row, vl);
                const auto p1 = __riscv_vle32_v_f32m4(row + vd, vl);
                const auto p2 = __riscv_vle32_v_f32m4(row + 2 * vd, vl);
                const auto p3 = __riscv_vle32_v_f32m4(row + 3 * vd, vl);
                proj0 = __riscv_vfmacc_vf_f32m4(proj0, k[i], p0, vl);
                proj1 = __riscv_vfmacc_vf_f32m4(proj1, k[i + 1], p1, vl);
                proj0 = __riscv_vfmacc_vf_f32m4(proj0, k[i + 2], p2, vl);
                proj1 = __riscv_vfmacc_vf_f32m4(proj1, k[i + 3], p3, vl);
            }
            for (; i < kd; ++i)
                proj0 = __riscv_vfmacc_vf_f32m4(proj0, k[i], __riscv_vle32_v_f32m4(state + i * vd + j, vl), vl);
            const auto projection = __riscv_vfadd_vv_f32m4(proj0, proj1, vl);
            const auto residual = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(v + j, vl),
                __riscv_vfmul_vf_f32m4(projection, decay, vl), vl);
            const auto update = __riscv_vfmul_vf_f32m4(residual, beta, vl);
            auto res0 = __riscv_vfmv_v_f_f32m4(0.f, vl), res1 = res0;
            const auto put = [&](Index key, float *row, vfloat32m4_t old, vfloat32m4_t acc) {
                const auto next = __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(old, decay, vl), k[key], update, vl);
                __riscv_vse32_v_f32m4(row, next, vl);
                return __riscv_vfmacc_vf_f32m4(acc, q[key], next, vl);
            };
            i = 0;
            for (; i + 3 < kd; i += 4) {
                auto *row = state + i * vd + j;
                const auto r0 = __riscv_vle32_v_f32m4(row, vl);
                const auto r1 = __riscv_vle32_v_f32m4(row + vd, vl);
                const auto r2 = __riscv_vle32_v_f32m4(row + 2 * vd, vl);
                const auto r3 = __riscv_vle32_v_f32m4(row + 3 * vd, vl);
                res0 = put(i, row, r0, res0);
                res1 = put(i + 1, row + vd, r1, res1);
                res0 = put(i + 2, row + 2 * vd, r2, res0);
                res1 = put(i + 3, row + 3 * vd, r3, res1);
            }
            for (; i < kd; ++i) {
                auto *row = state + i * vd + j;
                res0 = put(i, row, __riscv_vle32_v_f32m4(row, vl), res0);
            }
            __riscv_vse32_v_f32m4(y + j, __riscv_vfadd_vv_f32m4(res0, res1, vl), vl);
            j += vl;
        }
        return;
    }
    for (Index j = 0; j < vd;) {
        const auto vl = __riscv_vsetvl_e32m8(vd - j);
        auto projection = __riscv_vfmv_v_f_f32m8(0.f, vl);
        for (Index i = 0; i < kd; ++i) {
#if defined(__riscv_zicbop)
            if (decode && !staged && i + 4 < kd) __builtin_prefetch(state + (i + 4) * vd + j, 0, 0);
#endif
            const auto old = __riscv_vle32_v_f32m8(state + i * vd + j, vl);
            projection = __riscv_vfmacc_vf_f32m8(projection, k[i], old, vl);
        }
        const auto residual = __riscv_vfsub_vv_f32m8(__riscv_vle32_v_f32m8(v + j, vl),
            __riscv_vfmul_vf_f32m8(projection, decay, vl), vl);
        const auto update = __riscv_vfmul_vf_f32m8(residual, beta, vl);
        auto result = __riscv_vfmv_v_f_f32m8(0.f, vl);
        for (Index i = 0; i < kd; ++i) {
            auto *row = state + i * vd + j;
            const auto old = __riscv_vle32_v_f32m8(row, vl);
            const auto next = __riscv_vfmacc_vf_f32m8(__riscv_vfmul_vf_f32m8(old, decay, vl), k[i], update, vl);
            __riscv_vse32_v_f32m8(row, next, vl);
            result = __riscv_vfmacc_vf_f32m8(result, q[i], next, vl);
        }
        __riscv_vse32_v_f32m8(y + j, result, vl);
        j += vl;
    }
#else
    std::fill_n(delta, vd, 0.f);
    for (Index i = 0; i < kd; ++i) scale_add(delta, state + i * vd, k[i], vd);
    for (Index j = 0; j < vd; ++j) delta[j] = (v[j] - decay * delta[j]) * beta;
    std::fill_n(y, vd, 0.f);
    for (Index i = 0; i < kd; ++i) {
        auto *row = state + i * vd;
        for (Index j = 0; j < vd; ++j) row[j] = decay * row[j] + k[i] * delta[j];
        scale_add(y, row, q[i], vd);
    }
#endif
}

// The projection observes the incoming FP16 state. The output projection
// uses the updated FP32 values before narrowing them for the next token.
#if defined(__GNUC__) && !defined(__clang__) && defined(FTT_RVV)
[[gnu::optimize("no-schedule-insns")]]
#endif
[[gnu::noinline]] inline void gdn_step_fp16(_Float16 *state_tcm, const float *q, const float *k, const float *v,
                          float beta, float decay, float *y) {
    constexpr Index width = 128;
#if defined(FTT_RVV) && defined(__riscv_zvfh)
    for (Index j = 0; j < width;) {
        const auto vl = __riscv_vsetvl_e32m4(width - j);
        const auto load = [&](const _Float16 *row) {
            return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row, vl), vl);
        };
        auto proj0 = __riscv_vfmv_v_f_f32m4(0.f, vl), proj1 = proj0, proj2 = proj0, proj3 = proj0;
        for (Index i = 0; i < width; i += 4) {
            const auto *row = state_tcm + i * width + j;
            proj0 = __riscv_vfmacc_vf_f32m4(proj0, k[i], load(row), vl);
            proj1 = __riscv_vfmacc_vf_f32m4(proj1, k[i + 1], load(row + width), vl);
            proj2 = __riscv_vfmacc_vf_f32m4(proj2, k[i + 2], load(row + 2 * width), vl);
            proj3 = __riscv_vfmacc_vf_f32m4(proj3, k[i + 3], load(row + 3 * width), vl);
        }
        const auto projection = __riscv_vfadd_vv_f32m4(
            __riscv_vfadd_vv_f32m4(proj0, proj2, vl), __riscv_vfadd_vv_f32m4(proj1, proj3, vl), vl);
        const auto residual = __riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(v + j, vl),
            __riscv_vfmul_vf_f32m4(projection, decay, vl), vl);
        const auto delta = __riscv_vfmul_vf_f32m4(residual, beta, vl);
        // Clear the pass-two accumulators here so GCC does not spill the
        // pass-one zero vector to keep it live across the projection loop.
        float zero = 0.f;
        asm volatile("" : "+f"(zero));
        auto result = __riscv_vfmv_v_f_f32m4(zero, vl);
        for (Index i = 0; i < width; ++i) {
            auto *row = state_tcm + i * width + j;
            const auto decayed = __riscv_vfmul_vf_f32m4(load(row), decay, vl);
            const auto next = __riscv_vfmacc_vf_f32m4(decayed, k[i], delta, vl);
            result = __riscv_vfmacc_vf_f32m4(result, q[i], next, vl);
            __riscv_vse16_v_f16m2(row, __riscv_vfncvt_f_f_w_f16m2(next, vl), vl);
        }
        __riscv_vse32_v_f32m4(y + j, result, vl);
        j += vl;
    }
#else
    for (Index j = 0; j < width; ++j) {
        float projection[4]{}, result = 0.f;
        for (Index i = 0; i < width; ++i)
            projection[i % 4] = std::fma(k[i], float(state_tcm[i * width + j]), projection[i % 4]);
        const float delta = (v[j] - decay * ((projection[0] + projection[2]) + (projection[1] + projection[3]))) * beta;
        for (Index i = 0; i < width; ++i) {
            auto &old = state_tcm[i * width + j];
            const float next = std::fma(k[i], delta, decay * float(old));
            result = std::fma(q[i], next, result);
            old = static_cast<_Float16>(next);
        }
        y[j] = result;
    }
#endif
}

inline constexpr Index gdn_chunk_size = 32;

// The key and query projections share loads of the incoming state.
inline void gdn_state_products(const float *state, const float *key, const float *query,
                               float *delta, float *result, Index count, Index kd, Index vd) {
    Index t = 0;
#if defined(FTT_RVV)
    for (; t + 2 <= count; t += 2) {
        const auto *k = key + t * kd, *q = query + t * kd;
        for (Index j = 0; j < vd;) {
            const auto vl = __riscv_vsetvl_e32m4(vd - j);
            auto r0 = __riscv_vfmv_v_f_f32m4(0.f, vl), r1 = r0, r2 = r0, r3 = r0;
            for (Index i = 0; i < kd; ++i) {
                const auto values = __riscv_vle32_v_f32m4(state + i * vd + j, vl);
                r0 = __riscv_vfmacc_vf_f32m4(r0, k[i], values, vl);
                r1 = __riscv_vfmacc_vf_f32m4(r1, k[kd + i], values, vl);
                r2 = __riscv_vfmacc_vf_f32m4(r2, q[i], values, vl);
                r3 = __riscv_vfmacc_vf_f32m4(r3, q[kd + i], values, vl);
            }
            __riscv_vse32_v_f32m4(delta + t * vd + j, r0, vl);
            __riscv_vse32_v_f32m4(delta + (t + 1) * vd + j, r1, vl);
            __riscv_vse32_v_f32m4(result + t * vd + j, r2, vl);
            __riscv_vse32_v_f32m4(result + (t + 1) * vd + j, r3, vl);
            j += vl;
        }
    }
#endif
    for (; t < count; ++t) {
        auto *u = delta + t * vd, *y = result + t * vd;
        std::fill_n(u, vd, 0.f);
        std::fill_n(y, vd, 0.f);
        for (Index i = 0; i < kd; ++i) {
            const auto *row = state + i * vd;
            scale_add(u, row, key[t * kd + i], vd);
            scale_add(y, row, query[t * kd + i], vd);
        }
    }
}

inline std::pair<float, float> gdn_key_query_dot(const float *key, const float *query,
                                                  const float *previous, Index width) {
#if defined(FTT_RVV)
    const auto lanes = std::min<std::size_t>(width, __riscv_vsetvlmax_e32m4());
    auto kk = __riscv_vfmv_v_f_f32m4(0.f, lanes), qk = kk;
    for (Index i = 0; i < width; i += lanes) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - i));
        const auto v = __riscv_vle32_v_f32m4(previous + i, vl);
        kk = __riscv_vfmacc_vv_f32m4_tu(kk, __riscv_vle32_v_f32m4(key + i, vl), v, vl);
        qk = __riscv_vfmacc_vv_f32m4_tu(qk, __riscv_vle32_v_f32m4(query + i, vl), v, vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    const auto sum = [&](vfloat32m4_t v) {
        return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(v, zero, lanes));
    };
    return {sum(kk), sum(qk)};
#else
    return {dot(key, previous, width), dot(query, previous, width)};
#endif
}

// Solve the causal WY system for delta rows, then apply its rank-C update
// to the incoming state. Decay products are formed without dividing by a
// prefix product, so a decay that underflows to zero remains well-defined.
inline void gdn_chunk(float *state, const float *query, const float *key, const float *value,
                      const float *beta, const float *decay, float *result, float *delta,
                      Index count, Index kd, Index vd) {
    float products[gdn_chunk_size][gdn_chunk_size + 1]{};
    gdn_state_products(state, key, query, delta, result, count, kd, vd);
    for (Index t = 0; t < count; ++t) {
        products[t][t + 1] = 1;
        for (Index j = t; j >= 0; --j) products[t][j] = products[t][j + 1] * decay[j];
        const auto *k = key + t * kd, *q = query + t * kd;
        auto *u = delta + t * vd, *y = result + t * vd;
        const auto *v = value + t * vd;
        float keys[gdn_chunk_size], queries[gdn_chunk_size];
        for (Index j = 0; j < t; ++j) {
            const auto [kk, qk] = gdn_key_query_dot(k, q, key + j * kd, kd);
            const float product = products[t][j + 1];
            keys[j] = -beta[t] * product * kk;
            queries[j] = product * qk;
        }
        queries[t] = dot(q, k, kd);
#if defined(FTT_RVV)
        for (Index col = 0; col < vd;) {
            const auto vl = __riscv_vsetvl_e32m4(vd - col);
            auto uv = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(u + col, vl), products[t][0], vl);
            uv = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(v + col, vl), uv, vl), beta[t], vl);
            auto yv = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + col, vl), products[t][0], vl);
            for (Index j = 0; j < t; ++j) {
                const auto update = __riscv_vle32_v_f32m4(delta + j * vd + col, vl);
                uv = __riscv_vfmacc_vf_f32m4(uv, keys[j], update, vl);
                yv = __riscv_vfmacc_vf_f32m4(yv, queries[j], update, vl);
            }
            yv = __riscv_vfmacc_vf_f32m4(yv, queries[t], uv, vl);
            __riscv_vse32_v_f32m4(u + col, uv, vl);
            __riscv_vse32_v_f32m4(y + col, yv, vl);
            col += vl;
        }
#else
        for (Index j = 0; j < vd; ++j) {
            u[j] = (v[j] - products[t][0] * u[j]) * beta[t];
            y[j] *= products[t][0];
        }
        for (Index j = 0; j < t; ++j) scale_add(u, delta + j * vd, keys[j], vd);
        for (Index j = 0; j <= t; ++j) scale_add(y, delta + j * vd, queries[j], vd);
#endif
    }
    Index i = 0;
#if defined(FTT_RVV)
    for (; i + 2 <= kd; i += 2) {
        float weights[2][gdn_chunk_size];
        for (Index t = 0; t < count; ++t) {
            const float decay_left = products[count - 1][t + 1];
            weights[0][t] = decay_left * key[t * kd + i];
            weights[1][t] = decay_left * key[t * kd + i + 1];
        }
        auto *row = state + i * vd;
        const float state_decay = products[count - 1][0];
        for (Index j = 0; j < vd;) {
            const auto vl = __riscv_vsetvl_e32m8(vd - j);
            auto r0 = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(row + j, vl), state_decay, vl);
            auto r1 = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(row + vd + j, vl), state_decay, vl);
            for (Index t = 0; t < count; ++t) {
                const auto update = __riscv_vle32_v_f32m8(delta + t * vd + j, vl);
                r0 = __riscv_vfmacc_vf_f32m8(r0, weights[0][t], update, vl);
                r1 = __riscv_vfmacc_vf_f32m8(r1, weights[1][t], update, vl);
            }
            __riscv_vse32_v_f32m8(row + j, r0, vl);
            __riscv_vse32_v_f32m8(row + vd + j, r1, vl);
            j += vl;
        }
    }
#endif
    for (; i < kd; ++i) {
        auto *row = state + i * vd;
        float coefficients[gdn_chunk_size];
        for (Index t = 0; t < count; ++t) coefficients[t] = products[count - 1][t + 1] * key[t * kd + i];
#if defined(FTT_RVV)
        for (Index j = 0; j < vd;) {
            const auto vl = __riscv_vsetvl_e32m4(vd - j);
            auto sum = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(row + j, vl), products[count - 1][0], vl);
            for (Index t = 0; t < count; ++t) {
                sum = __riscv_vfmacc_vf_f32m4(sum, coefficients[t],
                                             __riscv_vle32_v_f32m4(delta + t * vd + j, vl), vl);
            }
            __riscv_vse32_v_f32m4(row + j, sum, vl);
            j += vl;
        }
#else
        for (Index j = 0; j < vd; ++j) row[j] *= products[count - 1][0];
        for (Index t = 0; t < count; ++t) scale_add(row, delta + t * vd, coefficients[t], vd);
#endif
    }
}

inline void gdn_projections(const Tensor &x, const Tensor &a, const Tensor &b,
                            Index head, Index row, Index rows, float *ap, float *bp, bool ordered) {
    const Index width = x.width(), offset = head * width;
#if defined(FTT_RVV)
    if (x.dense_f32() && a.contiguous && b.contiguous &&
        (a.type == Type::f32 || a.type == Type::bf16) && (b.type == Type::f32 || b.type == Type::bf16)) {
        if (rows == 4) {
            const auto *x0 = x.floats() + row * width;
            const auto lanes = std::min<std::size_t>(width, __riscv_vsetvlmax_e32m2());
            auto a0 = __riscv_vfmv_v_f_f32m2(0.f, lanes), a1 = a0, a2 = a0, a3 = a0;
            auto b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            for (Index i = 0; i < width; i += lanes) {
                const auto vl = __riscv_vsetvl_e32m2(std::min<Index>(lanes, width - i));
                const auto load = [&](const Tensor &w) {
                    if (w.type == Type::f32) return __riscv_vle32_v_f32m2(w.floats() + offset + i, vl);
                    const auto *bits = reinterpret_cast<const std::uint16_t *>(w.data) + offset + i;
                    const auto half = __riscv_vle16_v_u16m1(bits, vl);
                    return __riscv_vreinterpret_v_u32m2_f32m2(
                        __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(half, vl), 16, vl));
                };
                const auto wa = load(a), wb = load(b);
                const auto u = __riscv_vle32_v_f32m2(x0 + i, vl);
                const auto v = __riscv_vle32_v_f32m2(x0 + width + i, vl);
                const auto w = __riscv_vle32_v_f32m2(x0 + 2 * width + i, vl);
                const auto z = __riscv_vle32_v_f32m2(x0 + 3 * width + i, vl);
                a0 = __riscv_vfmacc_vv_f32m2_tu(a0, u, wa, vl);
                a1 = __riscv_vfmacc_vv_f32m2_tu(a1, v, wa, vl);
                a2 = __riscv_vfmacc_vv_f32m2_tu(a2, w, wa, vl);
                a3 = __riscv_vfmacc_vv_f32m2_tu(a3, z, wa, vl);
                b0 = __riscv_vfmacc_vv_f32m2_tu(b0, u, wb, vl);
                b1 = __riscv_vfmacc_vv_f32m2_tu(b1, v, wb, vl);
                b2 = __riscv_vfmacc_vv_f32m2_tu(b2, w, wb, vl);
                b3 = __riscv_vfmacc_vv_f32m2_tu(b3, z, wb, vl);
            }
            const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
            const auto sum = [&](vfloat32m2_t v) {
                return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(v, zero, lanes));
            };
            ap[0] = sum(a0); ap[1] = sum(a1); ap[2] = sum(a2); ap[3] = sum(a3);
            bp[0] = sum(b0); bp[1] = sum(b1); bp[2] = sum(b2); bp[3] = sum(b3);
            return;
        }
        const auto *x0 = x.floats() + row * width;
        const auto *x1 = rows == 2 ? x0 + width : x0;
        const auto max_lanes = __riscv_vsetvlmax_e32m4();
        const auto lanes = std::min<std::size_t>(width, ordered ? std::min<std::size_t>(16, max_lanes) : max_lanes);
        auto a0 = __riscv_vfmv_v_f_f32m4(0.f, lanes), a1 = a0, b0 = a0, b1 = a0;
        for (Index i = 0; i < width; i += lanes) {
            const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - i));
            const auto u = __riscv_vle32_v_f32m4(x0 + i, vl);
            const auto v = rows == 2 ? __riscv_vle32_v_f32m4(x1 + i, vl) : u;
            const auto load = [&](const Tensor &w) {
                if (w.type == Type::bf16) return load_bf16(reinterpret_cast<const std::uint16_t *>(w.data) + offset + i, vl);
                return __riscv_vle32_v_f32m4(w.floats() + offset + i, vl);
            };
            const auto wa = load(a), wb = load(b);
            a0 = __riscv_vfmacc_vv_f32m4_tu(a0, u, wa, vl);
            b0 = __riscv_vfmacc_vv_f32m4_tu(b0, u, wb, vl);
            if (rows == 2) {
                a1 = __riscv_vfmacc_vv_f32m4_tu(a1, v, wa, vl);
                b1 = __riscv_vfmacc_vv_f32m4_tu(b1, v, wb, vl);
            }
        }
        const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
        const auto sum = [&](vfloat32m4_t values) {
            const auto reduced = ordered ? __riscv_vfredosum_vs_f32m4_f32m1(values, zero, lanes)
                                         : __riscv_vfredusum_vs_f32m4_f32m1(values, zero, lanes);
            return __riscv_vfmv_f_s_f32m1_f32(reduced);
        };
        ap[0] = sum(a0);
        bp[0] = sum(b0);
        if (rows == 2) {
            ap[1] = sum(a1);
            bp[1] = sum(b1);
        }
        return;
    }
#endif
    for (Index r = 0; r < rows; ++r) {
        ap[r] = bp[r] = 0.f;
        for (Index i = 0; i < width; ++i) {
            const float value = x.get((row + r) * width + i);
            ap[r] += value * a.get(offset + i);
            bp[r] += value * b.get(offset + i);
        }
    }
}

// Both prefill and decode pack heads consecutively into the first half
// of the existing F32 allocation. Runtime reset zeros the full allocation.
inline Byte *gdn_half_head(const Tensor &state, Index matrix_offset) {
    return state.data + matrix_offset * sizeof(std::uint16_t);
}

template<bool Store>
inline void gdn_half_state(float *working, Byte *slot, Index count) {
#if defined(FTT_RVV) && defined(__riscv_zvfh)
    auto *half = reinterpret_cast<_Float16 *>(slot);
    for (Index i = 0; i < count;) {
        const auto vl = __riscv_vsetvl_e32m4(count - i);
        if constexpr (Store) {
            const auto v = __riscv_vle32_v_f32m4(working + i, vl);
            __riscv_vse16_v_f16m2(half + i, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
        } else {
            const auto v = __riscv_vle16_v_f16m2(half + i, vl);
            __riscv_vse32_v_f32m4(working + i, __riscv_vfwcvt_f_f_v_f32m4(v, vl), vl);
        }
        i += vl;
    }
#else
    (void)working;
    (void)slot;
    (void)count;
#endif
}

inline bool gdn_use_half_state(const Tensor &state, const Tensor &next, bool wide_state) {
#if defined(FTT_SPACEMIT_SUPER_WORKERS) && defined(__riscv_zvfh)
    static const bool enabled = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_GDN_FP16_STATE");
        return !setting || std::string_view(setting) != "0";
    }();
    return enabled && state.dense_f32() && next.dense_f32() && state.data == next.data && wide_state;
#else
    (void)state;
    (void)next;
    (void)wide_state;
    return false;
#endif
}

#if defined(FTT_SPACEMIT_SUPER_WORKERS)
struct GdnRecurrentWorker {
    int id;
    spert::Context *ctx;
    ClusterCopyRing &ring;
    ActivationBlock *activation;
};
#else
struct GdnRecurrentWorker;
#endif

template<bool QuantizeOutput = false>
[[gnu::noinline]] inline void gdn_recurrent_impl(Args inputs, Args outputs, int key_heads, int value_heads, int kd, int vd,
                          float qk_epsilon, float epsilon, std::string_view order, std::string_view gate,
                          std::string_view norm_mode, bool preprojected,
                          [[maybe_unused]] const GdnRecurrentWorker *decode_worker) {
    const auto &state = arg(inputs, 1), &qkv = arg(inputs, 2), &z = arg(inputs, 3), &x = arg(inputs, 4);
    const auto &b = arg(inputs, 5), &a = arg(inputs, 6), &a_log = arg(inputs, 7);
    const auto &bias = arg(inputs, 8), &weight = arg(inputs, 9);
    const auto &out = arg(outputs, 0), &next = arg(outputs, 2);
    const Index q_width = key_heads * kd, v_width = value_heads * vd;
    const Index rows = qkv.size() / (2 * q_width + v_width);
    if (!rows) return;
    const bool weighted_decode = rows < gdn_chunk_size && value_heads == 32;
    const bool wide_state = value_heads == 32 && kd == 128 && vd == 128;
    // Short prefill and decode both use the single-step recurrence.
    const Index chunk = rows >= gdn_chunk_size ? gdn_chunk_size : 1;
    const float query_scale = 1 / std::sqrt(float(kd));
    const Index matrix_size = kd * vd;
    const Index working_size = chunk * (2 * kd + 3 * vd);
    const bool dense = state.dense_f32() && next.dense_f32();
    const bool half_state = gdn_use_half_state(state, next, wide_state);
    // Other head geometries retain their cross-cluster single-step parity.
    const bool ordered = chunk == 1 && !wide_state;
    const auto squared_sum = [&](const float *values, Index width) {
        return (ordered ? reduce_f32<true>(values, width, true, false)
                        : reduce_f32<false>(values, width, true, false)).first;
    };
    [[maybe_unused]] ActivationBlock *quantized = nullptr;
#if defined(FTT_SPACEMIT_SUPER_WORKERS)
    if constexpr (QuantizeOutput) quantized = decode_worker->activation;
#endif
    const auto run_head = [&](Index head, std::span<float> tcm, bool staged = false, Byte *packed = nullptr) {
        const Index qh = order == "tiled" ? head % key_heads : head / (value_heads / key_heads);
        const Index matrix = head * matrix_size;
        const bool use_tcm = tcm.size() >= std::size_t(matrix_size) && (staged || rows >= k3_prefill_tokens);
        const Index state_scratch = (!dense || half_state) && !use_tcm && !packed ? matrix_size : 0;
        thread_local Scratch<float> storage;
        auto memory = packed ? tcm.first(working_size)
            : use_tcm && tcm.size() >= std::size_t(matrix_size + working_size)
                ? tcm.subspan(matrix_size, working_size) : storage.get(state_scratch + working_size);
        auto *recurrent = use_tcm ? tcm.data() : state_scratch ? memory.data() : next.floats() + matrix;
        float *query = memory.data() + state_scratch, *key = query + chunk * kd;
        float *value = key + chunk * kd, *core = value + chunk * vd, *delta = core + chunk * vd;
        const float rate = -std::exp(a_log.dense_f32() ? a_log.floats()[head] : a_log.get(head));
        const float offset = bias.dense_f32() ? bias.floats()[head] : bias.get(head);
        if (!staged) {
            if (half_state) {
                gdn_half_state<false>(recurrent, gdn_half_head(state, matrix), matrix_size);
            } else if (state.dense_f32()) {
                const auto *source = state.floats() + matrix;
                if (source != recurrent) std::memmove(recurrent, source, matrix_size * sizeof(float));
            } else {
                for (Index i = 0; i < matrix_size; ++i) recurrent[i] = state.get_at(matrix + i);
            }
        }
        const auto read = [&](Index at, float *target, Index width) {
            if (qkv.contiguous) read_floats(qkv, at, target, width);
            else for (Index i = 0; i < width; ++i) target[i] = qkv.get(at + i);
        };
        for (Index first = 0; first < rows; first += chunk) {
            const Index count = std::min(chunk, rows - first);
            float beta[gdn_chunk_size], decay[gdn_chunk_size];
            for (Index t = 0; t < count;) {
                const Index remaining = count - t;
                const Index batch = remaining >= 4 ? 4 : std::min<Index>(2, remaining);
                float ap[4], bp[4];
                if (preprojected) {
                    for (Index j = 0; j < batch; ++j) {
                        const Index i = (first + t + j) * value_heads + head;
                        ap[j] = a.dense_f32() ? a.floats()[i] : a.get(i);
                        bp[j] = b.dense_f32() ? b.floats()[i] : b.get(i);
                    }
                } else {
                    gdn_projections(x, a, b, head, first + t, batch, ap, bp, weighted_decode && !wide_state);
                }
                for (Index j = 0; j < batch; ++j) {
                    beta[t + j] = ftt::sigmoid(bp[j]);
                    const float dt = ap[j] + offset;
                    const float softplus = dt > 20 ? dt : std::log1p(std::exp(dt));
                    decay[t + j] = std::exp(rate * softplus);
                }
                t += batch;
            }
            for (Index t = 0; t < count; ++t) {
                const Index row = first + t, base = row * (2 * q_width + v_width);
                float *q = query + t * kd, *k = key + t * kd;
                read(base + qh * kd, q, kd);
                read(base + q_width + qh * kd, k, kd);
                read(base + 2 * q_width + head * vd, value + t * vd, vd);
                const auto norm = [&](const float *values) {
                    const float sum = squared_sum(values, kd);
                    return norm_mode == "add" ? std::sqrt(sum + qk_epsilon) : std::max(std::sqrt(sum), qk_epsilon);
                };
                const float qi = 1 / norm(q), ki = 1 / norm(k);
#if defined(FTT_RVV)
                const float q_scale = qi * query_scale;
                for (Index i = 0; i < kd;) {
                    const auto vl = __riscv_vsetvl_e32m4(kd - i);
                    const auto qv = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(q + i, vl), q_scale, vl);
                    __riscv_vse32_v_f32m4(q + i, qv, vl);
                    const auto kv = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(k + i, vl), ki, vl);
                    __riscv_vse32_v_f32m4(k + i, kv, vl);
                    i += vl;
                }
#else
                for (Index i = 0; i < kd; ++i) {
                    q[i] = (q[i] * qi) * query_scale;
                    k[i] *= ki;
                }
#endif
            }
            if (packed) {
                gdn_step_fp16(reinterpret_cast<_Float16 *>(packed), query, key, value, beta[0], decay[0], core);
            } else if (count == 1) {
                gdn_step(recurrent, query, key, value, beta[0], decay[0], core, delta, kd, vd, chunk == 1, staged);
            } else {
                gdn_chunk(recurrent, query, key, value, beta, decay, core, delta, count, kd, vd);
            }
            for (Index t = 0; t < count; ++t) {
                float *y = core + t * vd;
                const float square = squared_sum(y, vd);
                const float inverse = 1 / std::sqrt(square / vd + epsilon);
                const Index offset = (first + t) * v_width + head * vd;
#if defined(FTT_RVV)
                if (z.dense_f32() && (QuantizeOutput || out.dense_f32()) && weight.contiguous &&
                    (weight.type == Type::f32 || weight.type == Type::bf16)) {
                    for (Index j = 0; j < vd;) {
                        const auto vl = __riscv_vsetvl_e32m4(vd - j);
                        const auto w = weight.type == Type::bf16
                            ? load_bf16(reinterpret_cast<const std::uint16_t *>(weight.data) + j, vl)
                            : __riscv_vle32_v_f32m4(weight.floats() + j, vl);
                        const auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + j, vl), inverse, vl);
                        __riscv_vse32_v_f32m4(y + j, __riscv_vfmul_vv_f32m4(v, w, vl), vl);
                        j += vl;
                    }
                    auto *dest = QuantizeOutput ? y : out.floats() + offset;
                    if (gate == "sigmoid") sigmoid_range<false>(z.floats() + offset, dest, vd, y);
                    else sigmoid_range<true>(z.floats() + offset, dest, vd, y);
                    if constexpr (QuantizeOutput) {
                        for (Index j = 0; j < vd; j += 32)
                            q8_quantize_f32_block(dest + j, quantized[(offset + j) / 32]);
                    }
                    continue;
                }
#endif
                for (Index j = 0; j < vd; ++j) {
                    const float g = gate == "sigmoid" ? ftt::sigmoid(z.get(offset + j)) : ftt::silu(z.get(offset + j));
                    out.set(offset + j, y[j] * inverse * weight.get(j) * g);
                }
            }
        }
        if (staged) return;
        if (half_state) {
            gdn_half_state<true>(recurrent, gdn_half_head(next, matrix), matrix_size);
        } else if (next.dense_f32()) {
            auto *destination = next.floats() + matrix;
            if (destination != recurrent) {
                std::memmove(destination, recurrent, matrix_size * sizeof(float));
#if defined(FTT_RVV)
                // GCC 15.2 can clobber the sibling-call target in t1 when
                // restoring a scalable vector stack frame.
                asm volatile("" ::: "memory");
#endif
            }
        } else {
            for (Index i = 0; i < matrix_size; ++i) next.set_at(matrix + i, recurrent[i]);
        }
    };
    if (weighted_decode) {
        const auto run_x100 = [&](Index head) { run_head(head, {}); };
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
        const bool non_temporal = tcm_ntl_enabled();
        static const bool half_non_temporal = [] {
            const char *setting = std::getenv("FLAGMEGA_K3_GDN_NTL_STORE");
            return setting && std::string_view(setting) == "1";
        }();
        static const Index burst_heads = [] {
            const char *setting = std::getenv("FLAGMEGA_K3_GDN_BURST_HEADS");
            if (setting && std::string_view(setting) == "2") return 2;
            if (setting && std::string_view(setting) == "4") return 4;
            return 1;
        }();
        const auto bytes = matrix_size * sizeof(float);
        const auto stage_heads = [&](Index first, Index last, int id, spert::Context *ctx, ClusterCopyRing &copy_ring) {
            const auto shared = ctx->shared_buffer();
            const auto tcm = shared.data
                ? std::span(static_cast<float *>(shared.data), shared.size / sizeof(float)) : std::span<float>{};
            const bool fused_half = half_state && rows == 1;
            const auto fp32_size = std::size_t(working_size + (fused_half ? 0 : matrix_size));
            const auto half_words = (std::size_t(matrix_size) + 1) / 2;
            const auto required = half_state ? fp32_size + half_words : std::size_t(matrix_size);
            if (!dense || tcm.size() < required) {
                for (Index head = first; head < last; ++head) run_head(head, {});
                return;
            }
            if (half_state) {
                const auto half_bytes = matrix_size * sizeof(std::uint16_t);
                const auto available = (tcm.size() - fp32_size) * sizeof(float) / half_bytes;
                const Index heads_per_burst = std::min<std::size_t>(burst_heads, available);
                auto working = tcm.first(fp32_size);
                auto *packed = reinterpret_cast<Byte *>(tcm.data() + fp32_size);
                const auto preload = [&](Index head) {
                    const auto count = std::min(heads_per_burst, last - head);
                    memcpy_tcm_u4(packed, gdn_half_head(state, head * matrix_size), count * half_bytes);
                };
                copy_ring.burst(id, [&] { preload(first); });
                for (Index head = first; head < last; head += heads_per_burst) {
                    const auto count = std::min(heads_per_burst, last - head);
                    for (Index sub = 0; sub < count; ++sub) {
                        auto *slot = packed + sub * half_bytes;
                        if (fused_half) {
                            run_head(head + sub, working, true, slot);
                        } else {
                            gdn_half_state<false>(working.data(), slot, matrix_size);
                            run_head(head + sub, working, true);
                            gdn_half_state<true>(working.data(), slot, matrix_size);
                        }
                    }
                    copy_ring.burst(id, [&] {
                        memcpy_tcm_store_u4(gdn_half_head(next, head * matrix_size), packed,
                                            count * half_bytes, half_non_temporal);
                        if (head + count < last) preload(head + count);
                    });
                }
                return;
            }
            copy_ring.burst(id, [&] {
                memcpy_tcm_u4(tcm.data(), state.floats() + first * matrix_size, bytes);
            });
            for (Index head = first; head < last; ++head) {
                run_head(head, tcm, true);
                copy_ring.burst(id, [&] {
                    auto *destination = next.floats() + head * matrix_size;
                    memcpy_tcm_store_u4(destination, tcm.data(), bytes, non_temporal);
                    if (head + 1 < last) {
                        auto *source = state.floats() + (head + 1) * matrix_size;
                        memcpy_tcm_u4(tcm.data(), source, bytes);
                    }
                });
            }
        };
        if constexpr (QuantizeOutput) {
            const Index first = decode_worker->id * value_heads / arch::a100_workers;
            const Index last = (decode_worker->id + 1) * value_heads / arch::a100_workers;
            stage_heads(first, last, decode_worker->id, decode_worker->ctx, decode_worker->ring);
            return;
        }
        static const Index configured_a100_heads = [] {
            constexpr Index default_a100_heads = 32;
            const char *setting = std::getenv("FLAGMEGA_K3_GDN_A100_HEADS");
            if (!setting) return default_a100_heads;
            char *end = nullptr;
            const long parsed = std::strtol(setting, &end, 10);
            return (end == setting || *end) ? default_a100_heads : Index(parsed);
        }();
        auto *worker = arch::a100_team();
        const Index split = worker ? value_heads : std::clamp<Index>(configured_a100_heads, 0, value_heads);
        if (split && (worker || !arch::ThreadPool::in_dispatch())) {
            if (auto *stream = arch::a100_stream()) {
                ClusterCopyRing copy_ring(true, tcm_pair_streams());
                const auto dispatch = [&](Index first, Index last, spert::Context *ctx) {
                    stage_heads(first, last, ctx->program_id(), ctx, copy_ring);
                    asm volatile("" ::: "memory");
                };
                auto work = arch::launch_a100(*stream, 0, split, dispatch, arch::resident_dispatch);
                if (work.valid()) {
                    arch::parallel_for_x100(split, value_heads, run_x100);
                    if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 decode GDN dispatch failed");
                    return;
                }
            }
        }
#endif
        arch::parallel_for_x100(0, value_heads, run_x100);
        return;
    }
    if (rows < k3_prefill_tokens) {
        arch::parallel_for_all_16(value_heads, [&](Index head, std::span<float> tcm) { run_head(head, tcm); });
        return;
    }
    // Prefill is compute-bound. Keep the full head scan on one worker so its
    // recurrent state stays in private TCM and X100 does not run concurrently.
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream()) {
        std::array<std::exception_ptr, 8> errors{};
        auto work = arch::launch_a100(*stream, 0, value_heads, [&](auto first, auto last, spert::Context *ctx) {
            try {
                const auto shared = ctx->shared_buffer();
                const auto tcm = std::span(static_cast<float *>(shared.data), shared.data ? shared.size / sizeof(float) : 0);
                for (Index head = first; head < last; ++head) run_head(head, tcm);
            } catch (...) {
                errors[ctx->program_id()] = std::current_exception();
            }
        });
        if (work.valid()) {
            if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 A100 GDN dispatch failed");
            for (const auto &error : errors) if (error) std::rethrow_exception(error);
            return;
        }
    }
#endif
    arch::parallel_for_x100(0, value_heads, [&](Index head) { run_head(head, {}); });
}

[[gnu::noinline]] inline void gdn_recurrent(Args inputs, Args outputs, int key_heads, int value_heads, int kd, int vd,
                          float qk_epsilon, float epsilon, std::string_view order, std::string_view gate,
                          std::string_view norm_mode, bool preprojected) {
    gdn_recurrent_impl(inputs, outputs, key_heads, value_heads, kd, vd, qk_epsilon, epsilon,
                       order, gate, norm_mode, preprojected, nullptr);
    asm volatile("" ::: "memory");
}

[[gnu::noinline]] inline void gdn_conv_recurrent_out(
    Args inputs, Args outputs, int taps, std::string_view conv_order,
    int key_heads, int value_heads, int kd, int vd,
    float qk_epsilon, float epsilon, std::string_view value_head_order,
    std::string_view output_gate, std::string_view qk_norm_mode, bool preprojected_gates) {
    const auto &conv_x = arg(inputs, 0), &history = arg(inputs, 1), &conv_weight = arg(inputs, 3);
    const auto &state = arg(inputs, 5), &z = arg(inputs, 6), &x = arg(inputs, 7);
    const auto &b = arg(inputs, 8), &a = arg(inputs, 9), &a_log = arg(inputs, 10);
    const auto &bias = arg(inputs, 11), &rec_weight = arg(inputs, 12), &out_weight = arg(inputs, 13);
    const auto &conv_next = arg(outputs, 0), &rec_next = arg(outputs, 1), &attn_out = arg(outputs, 2);
    const Index width = conv_x.width(), rows = conv_x.size() / width, v_width = value_heads * vd;
    const auto none = Tensor::scalar(0);
    thread_local Scratch<float> conv_storage;
    auto *resident = arch::a100_team();
    const auto conv = resident ? resident->team->shared_scratch<float>(rows * width, 6)
                               : conv_storage.get(rows * width);
#if defined(FTT_SPACEMIT_SUPER_WORKERS) && defined(__riscv_zvfh)
    const Tensor conv_qkv(reinterpret_cast<Byte *>(conv.data()), Type::f32, {rows, width}, {width, 1});
    const auto run_recurrence = [&](const Tensor &qkv, const Tensor &out, const GdnRecurrentWorker *worker) {
        gdn_recurrent_impl<true>({arg(inputs, 4), state, qkv, z, x, b, a, a_log, bias, rec_weight},
                           {out, none, rec_next}, key_heads, value_heads, kd, vd, qk_epsilon, epsilon,
                           value_head_order, output_gate, qk_norm_mode, preprojected_gates, worker);
    };
    const bool wide_state = value_heads == 32 && kd == 128 && vd == 128;
    if (rows == 1 && wide_state && width == 8192 && key_heads == 16 &&
        gdn_use_half_state(state, rec_next, wide_state) &&
        out_weight.panel && out_weight.shape[0] == 2048 && attn_out.dense_f32() && attn_out.size() == 2048 && z.dense_f32() &&
        rec_weight.contiguous && (rec_weight.type == Type::f32 || rec_weight.type == Type::bf16) &&
        gdn_conv_a100_enabled() && (resident || !arch::ThreadPool::in_dispatch())) {
        constexpr Index cols = 2048, blocks = 4096 / 32, workers = arch::a100_workers;
        constexpr Index tiles = cols / q8_panel_n, tile_bytes = blocks * sizeof(Q8PanelV2);
        constexpr auto a_aligned = (blocks * sizeof(ActivationBlock) + 63) & ~std::size_t(63);
        const auto *packed = reinterpret_cast<const Q8PanelV2 *>(out_weight.panel);
        const auto run_phases = [&](arch::A100TeamWorker &worker, ClusterCopyRing &ring, ActivationBlock *activation) {
            const int id = worker.id;
            auto *ctx = worker.ctx;
            gdn_convolution_impl({conv_x, history, arg(inputs, 2), conv_weight},
                                 {conv_qkv, conv_next}, taps, conv_order, id);
            worker.barrier();
            const GdnRecurrentWorker recurrence{id, ctx, ring, activation};
            run_recurrence(conv_qkv, none, &recurrence);

            const Index first_tile = id * tiles / workers, end_tile = (id + 1) * tiles / workers;
            const Index first_count = q8_decode_tiles_per_burst(tile_bytes, end_tile - first_tile,
                                                               end_tile - first_tile);
            const auto shared = ctx->shared_buffer();
            if (shared.data && shared.size >= a_aligned + first_count * tile_bytes) {
                // Stage weights using the recurrence's released TCM. The Q8
                // worker waits for all activation blocks after its first burst.
                q8_decode_tcm_range(id, ctx, ring, packed, activation, cols, blocks, attn_out.floats(),
                                    first_tile, end_tile, true, false, [&] {
                    worker.barrier();
                    return true;
                });
            } else {
                worker.barrier();
                q8_decode_tcm_worker(id, ctx, ring, packed, activation, cols, blocks, attn_out.floats());
            }
            asm volatile("" ::: "memory");
        };
        if (resident) {
            auto activation = resident->team->shared_scratch<ActivationBlock>(blocks, 5);
            ClusterCopyRing ring;
            run_phases(*resident, ring, activation.data());
            resident->barrier();
            return;
        }
        if (auto *stream = arch::a100_stream()) {
            alignas(64) ActivationBlock activation[blocks];
            arch::A100Team team;
            ClusterCopyRing ring;
            const auto dispatch = [&](int id, int, spert::Context *ctx) {
                try {
                    arch::A100TeamWorker worker{&team, ctx, id};
                    run_phases(worker, ring, activation);
                } catch (...) {
                    team.failed.store(true, std::memory_order_release);
                    throw;
                }
                asm volatile("" ::: "memory");
            };
            auto work = arch::launch_a100(*stream, 0, workers, dispatch, arch::resident_dispatch);
            if (work.valid()) {
                if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 fused GDN dispatch failed");
                return;
            }
        }
    }
#endif
    const Tensor conv_out(reinterpret_cast<Byte *>(conv.data()), Type::f32, {rows, width}, {width, 1});
    thread_local Scratch<float> rec_storage;
    const auto rec = resident ? resident->team->shared_scratch<float>(rows * v_width, 7)
                              : rec_storage.get(rows * v_width);
    const Tensor rec_out(reinterpret_cast<Byte *>(rec.data()), Type::f32, {rows, v_width}, {v_width, 1});
    gdn_convolution({conv_x, history, arg(inputs, 2), conv_weight}, {conv_out, conv_next}, taps, conv_order);
    gdn_recurrent({arg(inputs, 4), state, conv_out, z, x, b, a, a_log, bias, rec_weight},
                  {rec_out, none, rec_next}, key_heads, value_heads, kd, vd, qk_epsilon, epsilon,
                  value_head_order, output_gate, qk_norm_mode, preprojected_gates);
    quantized_matmul({rec_out, out_weight}, {attn_out}, "Q8_0", "q8_0_rne_f32");
    asm volatile("" ::: "memory");
}

[[gnu::noinline]] inline void ple_grouped_gate(Args inputs, Args outputs, float ke, float qe, float scale) {
    const auto &key = arg(inputs, 0), &query = arg(inputs, 1), &ks = arg(inputs, 2), &qs = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = key.width();
#if defined(FTT_RVV)
    if (key.dense_f32() && query.dense_f32() && ks.dense_f32() && qs.dense_f32() &&
        out.dense_f32() && ks.size() % width == 0 && qs.size() % width == 0) {
        recurrent_rows(key.shape[0], out.size(), [&](Index row) {
            const Index at = row * width;
            const auto *k = key.floats() + at, *q = query.floats() + at;
            const auto *kw = ks.floats() + at % ks.size(), *qw = qs.floats() + at % qs.size();
            const float ki = 1 / std::sqrt(reduce_f32<true>(k, width, true, false).first / width + ke);
            const float qi = 1 / std::sqrt(reduce_f32<true>(q, width, true, false).first / width + qe);
            const auto lanes = std::min({std::size_t(width), std::size_t(16), __riscv_vsetvlmax_e32m4()});
            auto result = __riscv_vfmv_v_f_f32m4(0.f, lanes);
            for (Index j = 0; j < width; j += lanes) {
                const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - j));
                auto kv = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(k + j, vl), ki, vl);
                auto qv = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(q + j, vl), qi, vl);
                kv = __riscv_vfmul_vv_f32m4(kv, __riscv_vle32_v_f32m4(kw + j, vl), vl);
                qv = __riscv_vfmul_vv_f32m4(qv, __riscv_vle32_v_f32m4(qw + j, vl), vl);
                const auto product = __riscv_vfmul_vv_f32m4(kv, qv, vl);
                result = __riscv_vfadd_vv_f32m4_tu(result, result, product, vl);
            }
            const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
            const auto sum = __riscv_vfredosum_vs_f32m4_f32m1(result, zero, lanes);
            out.floats()[row] = ple_activation(__riscv_vfmv_f_s_f32m1_f32(sum) * scale);
        }, key.size());
        return;
    }
#endif
    recurrent_rows(key.shape[0], out.size(), [&](Index row) {
        float kk = 0, qq = 0;
        for (Index i = 0; i < width; ++i) {
            const Index at = row * width + i;
            const float k = key.get(at), q = query.get(at);
            kk += k * k;
            qq += q * q;
        }
        const float ki = 1 / std::sqrt(kk / width + ke);
        const float qi = 1 / std::sqrt(qq / width + qe);
        // Match the FP32 normalization and scaling boundaries of the prefill
        // decomposition before reducing the key-query products.
        float dot_product = 0;
        for (Index i = 0; i < width; ++i) {
            const Index at = row * width + i;
            const float k = (key.get(at) * ki) * ks.get(at % ks.size());
            const float q = (query.get(at) * qi) * qs.get(at % qs.size());
            dot_product += k * q;
        }
        out.set(row, ple_activation(dot_product * scale));
    });
}

[[gnu::noinline]] inline void ple_gated_norm(Args inputs, Args outputs, float epsilon) {
    const auto &gate = arg(inputs, 0), &value = arg(inputs, 1), &scale = arg(inputs, 2);
    const auto &raw = arg(outputs, 0), &norm = arg(outputs, 1);
    const Index width = value.width(), groups = gate.width();
#if defined(FTT_RVV)
    if (gate.dense_f32() && value.dense_f32() && scale.dense_f32() &&
        raw.dense_f32() && norm.dense_f32() && raw.data != value.data) {
        recurrent_rows(value.shape[0], gate.size(), [&](Index row) {
            const auto *values = value.floats() + row / groups * width;
            const auto *weights = scale.floats() + row % groups * width;
            auto *v = raw.floats() + row * width, *y = norm.floats() + row * width;
            const float g = gate.floats()[row];
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                const auto x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(values + j, vl), g, vl);
                __riscv_vse32_v_f32m4(v + j, x, vl);
                j += vl;
            }
            const float inverse = 1 / std::sqrt(reduce_f32<true>(v, width, true, false).first / width + epsilon);
            for (Index j = 0; j < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - j);
                const auto x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(v + j, vl), inverse, vl);
                __riscv_vse32_v_f32m4(y + j, __riscv_vfmul_vv_f32m4(x, __riscv_vle32_v_f32m4(weights + j, vl), vl), vl);
                j += vl;
            }
        }, raw.size());
        return;
    }
#endif
    recurrent_rows(value.shape[0], gate.size(), [&](Index row) {
        const float g = gate.get(row);
        float squares = 0;
        for (Index i = 0; i < width; ++i) {
            const float v = g * value.get(row / groups * width + i);
            squares += v * v;
            raw.set(row * width + i, v);
        }
        const float inverse = 1 / std::sqrt(squares / width + epsilon);
        for (Index i = 0; i < width; ++i) {
            const float v = g * value.get(row / groups * width + i);
            norm.set(row * width + i, v * inverse * scale.get(row % groups * width + i));
        }
    });
}

[[gnu::noinline]] inline void ple_short_conv(Args inputs, Args outputs, int dilation) {
    const auto &x = arg(inputs, 0), &history = arg(inputs, 1), &weight = arg(inputs, 2);
    const auto &out = arg(outputs, 0), &next = arg(outputs, 1);
    const Index width = x.width(), past = history.size() / width, rows = x.size() / width;
    const Index taps = weight.size() / width;
#if defined(FTT_RVV)
    if (x.dense_f32() && history.dense_f32() && weight.contiguous &&
        (weight.type == Type::f32 || weight.type == Type::bf16) &&
        out.dense_f32() && next.dense_f32() && out.data != x.data &&
        std::all_of(inputs.begin() + 3, inputs.end(), [](const auto &t) { return t.dense_f32(); })) {
        constexpr Index tile = 256;
        const Index tiles = (width + tile - 1) / tile;
        const auto convolve = [&](Index item) {
            const Index first = item * tile, count = std::min(tile, width - first);
            thread_local Scratch<float> storage;
            auto weights = storage.get(taps * count);
            for (Index tap = 0; tap < taps; ++tap) {
                for (Index j = 0; j < count;) {
                    const auto vl = __riscv_vsetvl_e32m4(count - j);
                    const Index at = weight.rank == 3 ? (first + j) * taps + tap : tap * width + first + j;
                    vfloat32m4_t values;
                    if (weight.type == Type::bf16) {
                        const auto *bits = reinterpret_cast<const std::uint16_t *>(weight.data) + at;
                        const auto half = weight.rank == 3
                            ? __riscv_vlse16_v_u16m2(bits, taps * sizeof(std::uint16_t), vl)
                            : __riscv_vle16_v_u16m2(bits, vl);
                        const auto wide = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(half, vl), 16, vl);
                        values = __riscv_vreinterpret_v_u32m4_f32m4(wide);
                    } else {
                        const auto *w = weight.floats() + at;
                        values = weight.rank == 3 ? __riscv_vlse32_v_f32m4(w, taps * sizeof(float), vl)
                                                  : __riscv_vle32_v_f32m4(w, vl);
                    }
                    __riscv_vse32_v_f32m4(weights.data() + tap * count + j, values, vl);
                    j += vl;
                }
            }
            const auto source = [&](Index row) {
                return row < 0 ? history.floats() + (past + row) * width : x.floats() + row * width;
            };
            for (Index row = 0; row < rows; ++row) {
                for (Index j = 0; j < count;) {
                    const auto vl = __riscv_vsetvl_e32m4(count - j);
                    auto sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
                    for (Index tap = 0; tap < taps; ++tap) {
                        const auto w = __riscv_vle32_v_f32m4(weights.data() + tap * count + j, vl);
                        const auto v = __riscv_vle32_v_f32m4(source(row - (taps - 1 - tap) * dilation) + first + j, vl);
                        sum = __riscv_vfmacc_vv_f32m4(sum, v, w, vl);
                    }
                    const Index at = row * width + first + j;
                    auto result = __riscv_vfmul_vv_f32m4(sum, sigmoid_rvv(sum, vl), vl);
                    for (unsigned i = 3; i < inputs.size(); ++i) {
                        result = __riscv_vfadd_vv_f32m4(result, __riscv_vle32_v_f32m4(arg(inputs, i).floats() + at, vl), vl);
                    }
                    __riscv_vse32_v_f32m4(out.floats() + at, result, vl);
                    j += vl;
                }
            }
            // Moving history toward lower rows also preserves aliased history.
            for (Index row = 0; row < past; ++row) {
                std::memmove(next.floats() + row * width + first,
                             source(rows + row - past) + first, count * sizeof(float));
            }
        };
        arch::parallel_for_x100(0, tiles, convolve);
        return;
    }
#endif
    const auto convolve_channel = [&](Index channel) {
        thread_local Scratch<float> storage;
        auto window = storage.get(past + rows);
        for (Index row = 0; row < past; ++row) window[row] = history.get(row * width + channel);
        for (Index row = 0; row < rows; ++row) window[past + row] = x.get(row * width + channel);
        for (Index row = 0; row < rows; ++row) {
            float sum = 0;
            for (Index tap = 0; tap < taps; ++tap) {
                const Index w = weight.rank == 3 ? channel * taps + tap : tap * width + channel;
                sum = std::fma(window[past + row - (taps - 1 - tap) * dilation], weight.get(w), sum);
            }
            float value = ftt::silu(sum);
            for (unsigned i = 3; i < inputs.size(); ++i) value += arg(inputs, i).get(row * width + channel);
            out.set(row * width + channel, value);
        }
        for (Index row = 0; row < past; ++row) next.set(row * width + channel, window[rows + row]);
    };
    if (rows >= k3_prefill_tokens) arch::parallel_for_x100(0, width, convolve_channel);
    else element_ranges(width, convolve_channel);
}
}
