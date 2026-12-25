#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <optional>

#include "kernels.h"

namespace ftt::k3 {

template<class Task>
inline void fused_rows(Index tokens, Index work, Index elements, Task task) {
    if (arch::a100_team() || tokens < prefill_rows) decode_for(work, task);
    else if (elements >= streaming_threshold) arch::parallel_for_all_16(work, task);
    else arch::parallel_for_x100(0, work, task);
}

template<class Task>
inline void fused_hc_ranges(Index rows, Index width, Index elements, Task task, Index tile = 256) {
    if (rows < 8) {
        const Index tiles = (width + tile - 1) / tile;
        decode_for(rows * tiles, [&](Index item) {
            const Index first = item % tiles * tile;
            task(item / tiles, first, std::min(first + tile, width));
        });
    } else {
        fused_rows(rows, rows, elements, [&](Index row) { task(row, 0, width); });
    }
}

inline bool fused_all_bits(const Tensor &weight, Index width, std::uint32_t bits) {
#if defined(FTT_RVV)
    if (weight.contiguous && vector_float(weight.type)) {
        for (Index i = 0; i < width;) {
            const auto vl = __riscv_vsetvl_e32m4(width - i);
            const auto v = __riscv_vreinterpret_v_f32m4_u32m4(load_vector(weight, i, vl));
            if (__riscv_vfirst_m_b8(__riscv_vmsne_vx_u32m4_b8(v, bits, vl), vl) >= 0) return false;
            i += vl;
        }
        return true;
    }
#endif
    for (Index i = 0; i < width; ++i)
        if (std::bit_cast<std::uint32_t>(weight.get_at(i)) != bits) return false;
    return true;
}

inline std::array<float, 4> hc_injection_weights(const Tensor &injection, const Tensor &s1,
                                                  const Tensor &s2, Index at) {
    float scaled[4];
    std::array<float, 4> beta;
    for (Index s = 0; s < 4; ++s)
        scaled[s] = injection.get(at + s) * s1.get_at(s1.broadcast_offset(injection, at + s));
    sigmoid_range<false>(scaled, beta.data(), 4);
    for (Index s = 0; s < 4; ++s)
        beta[s] *= s2.get_at(s2.broadcast_offset(injection, at + s));
    return beta;
}

// The down slice may be an existing row view or the view of an absorbed slice.
inline void hc_post_inject_add(Args inputs, Args outputs) {
    const auto &streams = arg(inputs, 0), &branch = arg(inputs, 1), &injection = arg(inputs, 2);
    const auto &s1 = arg(inputs, 3), &s2 = arg(inputs, 4), &out = arg(outputs, 0);
    const Index width = branch.width(), rows = branch.shape[0];
    const auto inject = [&](Index row, Index first, Index end) {
        const auto beta = hc_injection_weights(injection, s1, s2, row * 4);
        const auto *values = branch.floats() + row * width;
        const auto *source = streams.floats() + row * 4 * width;
        auto *target = out.floats() + row * 4 * width;
#if defined(FTT_RVV)
        for (Index j = first; j < end;) {
            const auto vl = __riscv_vsetvl_e32m4(end - j);
            const auto v = __riscv_vle32_v_f32m4(values + j, vl);
            for (Index s = 0; s < 4; ++s) {
                const Index i = s * width + j;
                const auto y = __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(source + i, vl), beta[s], v, vl);
                __riscv_vse32_v_f32m4(target + i, y, vl);
            }
            j += vl;
        }
#else
        for (Index j = first; j < end; ++j)
            for (Index s = 0; s < 4; ++s)
                target[s * width + j] = source[s * width + j] + beta[s] * values[j];
#endif
    };
    fused_hc_ranges(rows, width, out.size(), inject);
}

struct RmsNormMul {
    const Tensor &multiplier, &scale;
    const Tensor *bias;
    bool unit_scale, zero_bias, scalar_multiplier;

    RmsNormMul(const Tensor &multiplier, const Tensor &scale, const Tensor *bias, Index width,
               bool readonly_unit_scale, bool readonly_zero_bias)
        : multiplier(multiplier), scale(scale), bias(bias),
          unit_scale(readonly_unit_scale || fused_all_bits(scale, width, std::bit_cast<std::uint32_t>(1.f))),
          zero_bias(bias && (readonly_zero_bias || fused_all_bits(*bias, width, 0))),
          scalar_multiplier(multiplier.width() == 1) {}

#if defined(FTT_RVV)
    vfloat32m4_t vector(const float *source, Index j, Index offset, float inverse, float alpha,
                       std::size_t vl) const {
        auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(source + j, vl), inverse, vl);
        if (!unit_scale) v = __riscv_vfmul_vv_f32m4(v, load_vector(scale, j, vl), vl);
        if (bias) {
            // Keep the original signed-zero behavior for a positive zero bias.
            v = zero_bias ? __riscv_vfadd_vf_f32m4(v, 0.f, vl)
                          : __riscv_vfadd_vv_f32m4(v, load_vector(*bias, j, vl), vl);
        }
        return scalar_multiplier ? __riscv_vfmul_vf_f32m4(v, alpha, vl)
                                 : __riscv_vfmul_vv_f32m4(v, load_vector(multiplier, offset + j, vl), vl);
    }
#endif

    float scalar(const float *source, Index j, Index offset, float inverse, float alpha) const {
        const float v = (source[j] * inverse) * (unit_scale ? 1.f : scale.get_at(j));
        const float normalized = bias ? v + (zero_bias ? 0.f : bias->get_at(j)) : v;
        return normalized * (scalar_multiplier ? alpha :
            multiplier.get_at(offset + j * multiplier.stride[multiplier.rank - 1]));
    }
};

template<class SquareSum>
inline void rms_norm_mul_rows(const Tensor &x, const Tensor &multiplier, const Tensor &scale, const Tensor *bias,
                             const Tensor &out, float epsilon, bool readonly_unit_scale, bool readonly_zero_bias,
                             SquareSum square_sum, bool decode_streams = false) {
    const Index width = x.width(), size = x.size();
    const RmsNormMul affine(multiplier, scale, bias, width, readonly_unit_scale, readonly_zero_bias);
    const auto normalize = [&](Index row) {
        const Index at = row * width;
        const float *source = x.floats() + at;
        const float square = square_sum(row, source, width);
        const float inverse = 1.f / std::sqrt(std::max(square / width, 0.f) + epsilon);
        auto *target = out.floats() + at;
        const Index offset = multiplier.broadcast_offset(x, at);
        const float alpha = affine.scalar_multiplier ? multiplier.get_at(offset) : 0.f;
#if defined(FTT_RVV)
        for (Index j = 0; j < width;) {
            const auto vl = __riscv_vsetvl_e32m4(width - j);
            __riscv_vse32_v_f32m4(target + j, affine.vector(source, j, offset, inverse, alpha, vl), vl);
            j += vl;
        }
#else
        for (Index j = 0; j < width; ++j) target[j] = affine.scalar(source, j, offset, inverse, alpha);
#endif
    };
    if (decode_streams) {
        decode_for(size / width, normalize);
    } else if (!arch::a100_team() && x.shape[0] == 1 && size <= 2048) {
        for (Index row = 0; row < size / width; ++row) normalize(row);
    } else {
        fused_rows(x.shape[0], size / width, size, normalize);
    }
}

inline void rms_norm_mul(Args inputs, Args outputs, float epsilon,
                         bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    rms_norm_mul_rows(arg(inputs, 0), arg(inputs, 1), arg(inputs, 2),
                      inputs.size() == 4 ? &arg(inputs, 3) : nullptr, arg(outputs, 0), epsilon,
                      readonly_unit_scale, readonly_zero_bias,
                      [](Index, const float *source, Index width) {
                          return reduce_f32<false>(source, width, true, false).first;
                      });
}

inline void rms_affine_quantize_row(const float *source, Index width, const RmsNormMul &affine,
                                    Index offset, float inverse, ActivationBlock *activation, float *normalized,
                                    Index j_start = 0) {
    const float alpha = affine.scalar_multiplier ? affine.multiplier.get_at(offset) : 0.f;
    for (Index j = 0; j < width; j += 32) {
        auto &block = activation[j / 32];
#if defined(FTT_RVV)
        if (__riscv_vsetvl_e32m4(32) == 32) {
            const auto values = affine.vector(source, j_start + j, offset, inverse, alpha, 32);
            if (normalized) __riscv_vse32_v_f32m4(normalized + j, values, 32);
            quantize_q8_rvv(__riscv_vlmul_ext_v_f32m4_f32m8(values), block, 32);
            continue;
        }
#endif
        float values[32];
        float peak = 0.f;
        for (Index i = 0; i < 32; ++i) {
            values[i] = affine.scalar(source, j_start + j + i, offset, inverse, alpha);
            peak = std::max(peak, std::abs(values[i]));
        }
        if (normalized) std::copy_n(values, 32, normalized + j);
        block.scale = peak / 127;
        block.sum = 0;
        const float reciprocal = block.scale ? 1 / block.scale : 0;
        for (Index i = 0; i < 32; ++i)
            block.qs[i] = static_cast<std::int8_t>(std::nearbyint(values[i] * reciprocal));
    }
}

inline void rms_norm_mul_and_quantize(const Tensor &x, const RmsNormMul &affine, float epsilon,
                                      ActivationBlock *activation, float *normalized) {
    const Index width = x.width(), rows = x.size() / width;
    const auto prepare_row = [&](Index row) {
        const Index at = row * width;
        const auto *source = x.floats() + at;
        const float square = reduce_f32<false>(source, width, true, false).first;
        const float inverse = 1.f / std::sqrt(std::max(square / width, 0.f) + epsilon);
        rms_affine_quantize_row(source, width, affine, affine.multiplier.broadcast_offset(x, at),
                                inverse, activation + at / 32, normalized ? normalized + at : nullptr);
    };
    if (arch::a100_team()) decode_for(rows, prepare_row);
    else arch::parallel_for_x100(0, rows, prepare_row);
}

inline void rms_norm_mul_q8_hc_down(Args inputs, Args outputs, float epsilon,
                                    bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    const auto &weight = arg(inputs, 0), &x = arg(inputs, 1), &out = arg(outputs, 0);
    const auto &multiplier = arg(inputs, 2), &scale = arg(inputs, 3);
    const auto *bias = inputs.size() == 5 ? &arg(inputs, 4) : nullptr;
    auto *normalized = outputs.size() == 2 ? arg(outputs, 1).floats() : nullptr;
    constexpr Index blocks = 8192 / 32;
    alignas(64) ActivationBlock local[blocks];
    auto *worker = arch::a100_team();
    auto *activation = worker ? worker->team->shared_scratch<ActivationBlock>(blocks, 0).data() : local;
    const auto prepare = [&] {
        const RmsNormMul affine(multiplier, scale, bias, x.width(), readonly_unit_scale, readonly_zero_bias);
        rms_norm_mul_and_quantize(x, affine, epsilon, activation, normalized);
    };
    // The HC-down panel path starts its first weight burst before prepare on X100.
    q8_matmul(weight.data, reinterpret_cast<const Q8PanelV2 *>(weight.panel), weight.stride[0], activation,
              1, out.width(), blocks, out.floats(), [](Index, Index, float) {}, prepare);
}

inline float hc_inject_square(const float *source, const float *values, float *target,
                              Index length, float beta) {
#if defined(FTT_RVV)
    const auto lanes = __riscv_vsetvl_e32m4(length);
    auto square = __riscv_vfmv_v_f_f32m4(0.f, lanes);
    for (Index j = 0; j < length; j += lanes) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, length - j));
        const auto y = __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(source + j, vl), beta,
                                               __riscv_vle32_v_f32m4(values + j, vl), vl);
        __riscv_vse32_v_f32m4(target + j, y, vl);
        square = __riscv_vfmacc_vv_f32m4_tu(square, y, y, vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(square, zero, lanes));
#else
    float square = 0.f;
    for (Index j = 0; j < length; ++j) {
        const float y = source[j] + beta * values[j];
        target[j] = y;
        square += y * y;
    }
    return square;
#endif
}

inline void hc_post_inject_rms_norm(Args inputs, Args outputs, float epsilon,
                                    bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    const auto &streams = arg(inputs, 0), &branch = arg(inputs, 1), &injection = arg(inputs, 2);
    const auto &s1 = arg(inputs, 3), &s2 = arg(inputs, 4), &multiplier = arg(inputs, 5), &scale = arg(inputs, 6);
    const auto *bias = inputs.size() == 8 ? &arg(inputs, 7) : nullptr;
    const auto &injected = arg(outputs, 0), &out = arg(outputs, 1);
    const Index rows = branch.shape[0], width = branch.width();
    const Tensor view(injected.data, Type::f32, {rows, 4, width}, {4 * width, width, 1});
    if (rows != 1 || width != 2048) {
        hc_post_inject_add({streams, branch, injection, s1, s2}, {injected});
        if (bias) rms_norm_mul({view, multiplier, scale, *bias}, {out}, epsilon, readonly_unit_scale, readonly_zero_bias);
        else rms_norm_mul({view, multiplier, scale}, {out}, epsilon, readonly_unit_scale);
        return;
    }

    const auto beta = hc_injection_weights(injection, s1, s2, 0);
    const auto inject = [&](Index row, const float *, Index length) {
        return hc_inject_square(streams.floats() + row * length, branch.floats(),
                                injected.floats() + row * length, length, beta[row]);
    };
    rms_norm_mul_rows(view, multiplier, scale, bias, out, epsilon, readonly_unit_scale, readonly_zero_bias, inject, true);
}

inline bool route_normalized_softmax_top8(const float *logits, const Tensor &weights,
                                          const Tensor &ids, float scaling) {
    // Track one extra expert so a rounded tie at the cutoff can use exact scores.
    RouteScore top[9];
    for (Index i = 0; i < 9; ++i) {
        if (std::isnan(logits[i])) return false;
        top[i] = {logits[i], i};
    }
    std::sort(top, top + 9, route_before);
    for (Index i = 9; i < 256; ++i) {
        const float value = logits[i];
        if (value <= top[8].first) continue;
        if (std::isnan(value)) return false;
        route_insert(top, top + 9, {value, i});
    }
    const float maximum = top[0].first;
    if (!std::isfinite(maximum)) return false;
    float scores[8], sum = 0.f;
    for (Index i = 0; i < 8; ++i) {
        scores[i] = std::exp(top[i].first - maximum);
        if (i && scores[i] == scores[i - 1] && top[i].first != top[i - 1].first) return false;
        sum += scores[i];
    }
    // For normal scores, this gap in the rounded exp arguments puts the
    // runner-up several FP32 ULPs from the eighth score.
    if (scores[7] < std::numeric_limits<float>::min() ||
        (top[7].first - maximum) - (top[8].first - maximum) < 0x1p-20f) return false;
    for (Index i = 0; i < 8; ++i) {
        weights.set(i, scaling * scores[i] / sum);
        ids.set_int(i, top[i].second);
    }
    return true;
}

inline void route_row_top8_256(const Tensor &logits, const Tensor &weights, const Tensor &ids,
                               float scaling, std::string_view scoring, bool normalize) {
    if (scoring == "softmax" && normalize &&
        route_normalized_softmax_top8(logits.floats(), weights, ids, scaling)) return;
    route_row<true>(logits, weights, ids, 0, 8, scaling, scoring, normalize);
}

inline void router_logits_top_k(Args inputs, Args outputs, int k, float scaling,
                                std::string_view scoring, bool normalize) {
    alignas(64) float local[256];
    auto *worker = arch::a100_team();
    auto *memory = worker ? worker->team->shared_scratch<float>(256, 6).data() : local;
    const Tensor logits(reinterpret_cast<Byte *>(memory), Type::f32, {1, 256}, {256, 1});
    const auto finish = [&] { route_row(logits, arg(outputs, 0), arg(outputs, 1), 0, k, scaling, scoring, normalize); };
    if (!worker) {
        matmul(inputs, {logits}, false, true);
        if (k == 8) route_row_top8_256(logits, arg(outputs, 0), arg(outputs, 1), scaling, scoring, normalize);
        else finish();
        return;
    }
    const auto &x = arg(inputs, 0), &weight = arg(inputs, 1);
    if (x.dense_f32() && weight.type == Type::f32 && weight.panel &&
        !unwrap_dense_q8_panel(weight.panel) && dense::router_shape(int(x.width()), int(logits.width()))) {
        const dense::F32Panel panel(reinterpret_cast<const float *>(weight.panel), int(x.width()), 256);
        dense::f32_decode_rows_and_finish(panel, x.floats(), logits.floats(), finish);
        return;
    }
    matmul(inputs, {logits}, false, true);
    arch::a100_single(finish);
}

inline void hc_pre_mix_reduce_to(Args inputs, const Tensor &out) {
    const auto &x = arg(inputs, 0), &gate = arg(inputs, 1);
    const auto *scale = inputs.size() == 3 ? &arg(inputs, 2) : nullptr;
    const auto width = out.width(), rows = out.shape[0];
    const bool scalar = scale && scale->width() == 1;
    const bool uniform = scalar && scale->size() == 1;
    const float uniform_alpha = uniform ? scale->get_at(0) : 0.f;
    const auto mix = [&](Index row, Index first, Index end) {
        const Index offset = scale ? scale->broadcast_offset(out, row * width) : 0;
        const float alpha = uniform ? uniform_alpha : scalar ? scale->get_at(offset) : 0.f;
        const auto *source = x.floats() + row * 4 * width;
        const auto *logit = gate.floats() + row * 4 * width;
        auto *target = out.floats() + row * width;
#if defined(FTT_RVV)
        for (Index j = first; j < end;) {
            const auto vl = __riscv_vsetvl_e32m4(end - j);
            auto sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
            for (Index s = 0; s < 4; ++s) {
                const Index i = s * width + j;
                const auto v = sigmoid_rvv(__riscv_vle32_v_f32m4(logit + i, vl), vl);
                sum = __riscv_vfmacc_vv_f32m4(sum, __riscv_vle32_v_f32m4(source + i, vl), v, vl);
            }
            if (scalar) sum = __riscv_vfmul_vf_f32m4(sum, alpha, vl);
            else if (scale) sum = __riscv_vfmul_vv_f32m4(sum, load_vector(*scale, offset + j, vl), vl);
            __riscv_vse32_v_f32m4(target + j, sum, vl);
            j += vl;
        }
#else
        for (Index j = first; j < end; ++j) {
            float sum = 0;
            for (Index s = 0; s < 4; ++s) {
                const Index i = s * width + j;
                sum += source[i] * ftt::sigmoid(logit[i]);
            }
            target[j] = scalar ? sum * alpha : scale ? sum * scale->get_at(offset + j * scale->stride[scale->rank - 1]) : sum;
        }
#endif
    };
    fused_hc_ranges(rows, width, x.size(), mix);
}

inline void hc_pre_mix_reduce(Args inputs, Args outputs) {
    hc_pre_mix_reduce_to(inputs, arg(outputs, 0));
}

inline void hc_pre_mix_reduce_staged(Args inputs, Args outputs) {
    const auto &out = arg(outputs, 0);
    thread_local Scratch<float> scratch;
    auto *worker = arch::a100_team();
    auto memory = worker ? worker->team->shared_scratch<float>(out.size()) : scratch.get(out.size());
    auto staged = out;
    staged.data = reinterpret_cast<Byte *>(memory.data());
    hc_pre_mix_reduce_to(inputs, staged);
    fused_rows(out.shape[0], out.shape[0], out.size(), [&](Index row) {
        const auto offset = row * out.width();
        std::copy_n(memory.data() + offset, out.width(), out.floats() + offset);
    });
}

inline void silu_mul(Args inputs, Args outputs) {
    const auto &x = arg(inputs, 0), &up = arg(inputs, 1), &out = arg(outputs, 0);
    const auto width = x.width(), rows = x.shape[0];
    fused_rows(rows, x.size() / width, x.size(), [&](Index row) {
        const Index at = row * width;
        sigmoid_range<true>(x.floats() + at, out.floats() + at, width, up.floats() + at);
    });
}

[[gnu::noinline]] inline void quantized_matmul_gate_up_silu(Args inputs, Args outputs, std::string_view encoding,
                                                           std::string_view mode) {
    const auto &x = arg(inputs, 0), &out = arg(outputs, 0);
    if (out.dense_f32() && project_q8_pair(inputs, encoding, mode,
            [&](Index at, const float *gate, const float *up) {
                sigmoid_range<true>(gate, out.floats() + at, q8_panel_n, up);
            })) return;

    const Index cols = out.width(), rows = out.size() / cols;
    thread_local Scratch<float> storage;
    auto *worker = arch::a100_team();
    auto memory = worker ? worker->team->shared_scratch<float>(2 * out.size(), 3)
                         : storage.get(2 * out.size());
    const Tensor gate(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, cols}, {cols, 1});
    const Tensor up(reinterpret_cast<Byte *>(memory.data() + out.size()), Type::f32, {rows, cols}, {cols, 1});
    quantized_matmul({x, arg(inputs, 1), arg(inputs, 2)}, {gate}, encoding, mode);
    quantized_matmul({x, arg(inputs, 3), arg(inputs, 4)}, {up}, encoding, mode);
    silu_mul({gate, up}, outputs);
}

template<class OnPrepare = std::nullptr_t, class OnEpilogue = std::nullptr_t>
inline void shared_moe_mlp_impl(Args inputs, Args outputs, std::string_view encoding,
                                std::string_view mode, OnPrepare on_prepare = nullptr,
                                OnEpilogue epilogue = nullptr) {
    const auto &x = arg(inputs, 0), &gate = arg(inputs, 1), &up = arg(inputs, 3), &down = arg(inputs, 5);
    const auto &out = arg(outputs, 0);
    const auto finish = [&] {
        if constexpr (!std::is_same_v<OnEpilogue, std::nullptr_t>) {
            fused_hc_ranges(1, out.width(), out.size(), [&](Index, Index first, Index end) {
                epilogue(first, end - first, out.floats() + first);
            });
        }
    };
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream(); stream && !arch::a100_team() && gate.panel && up.panel && down.panel &&
        x.dense_f32() && x.size() == 2048 && out.dense_f32() && out.size() == 2048) {
        alignas(64) ActivationBlock activation[2048 / 32];
        const auto *g = reinterpret_cast<const Q8PanelV2 *>(gate.panel);
        const auto *u = reinterpret_cast<const Q8PanelV2 *>(up.panel);
        const auto *d = reinterpret_cast<const Q8PanelV2 *>(down.panel);
        const auto quantize_hidden = [](const float *gate_values, const float *up_values, ActivationBlock &hidden) {
            float values[q8_panel_n];
            sigmoid_range<true>(gate_values, values, q8_panel_n, up_values);
            quantize_q8_rvv(values, hidden, q8_panel_n);
        };
        auto prepare = [&] {
            quantize_into(x, false, mode, activation);
            if constexpr (!std::is_same_v<OnPrepare, std::nullptr_t>) on_prepare();
        };
        if (q8_shared_mlp_row(*stream, g, u, d, activation, out.floats(),
                              quantize_hidden, prepare, epilogue)) return;
    }
#endif
    if constexpr (!std::is_same_v<OnPrepare, std::nullptr_t>) on_prepare();
    alignas(64) float intermediate[512];
    auto *worker = arch::a100_team();
    auto *hidden = worker ? worker->team->shared_scratch<float>(512, 5).data() : intermediate;
    const Tensor values(reinterpret_cast<Byte *>(hidden), Type::f32, {1, 512}, {512, 1});
    quantized_matmul_gate_up_silu({x, gate, arg(inputs, 2), up, arg(inputs, 4)}, {values}, encoding, mode);
    quantized_matmul({values, down}, outputs, encoding, mode);
    finish();
}

[[gnu::noinline]] inline void shared_moe_mlp(Args inputs, Args outputs, std::string_view encoding,
                                            std::string_view mode) {
    shared_moe_mlp_impl(inputs, outputs, encoding, mode);
}

inline void sigmoid_scale_add_row(const Tensor &moe, const Tensor &shared, const Tensor &out,
                                   Index row, Index first, Index end, float logit) {
    const Index width = out.width();
    float scale;
    sigmoid_range<false>(&logit, &scale, 1);
    const Index at = row * width;
#if defined(FTT_RVV)
    for (Index j = first; j < end;) {
        const auto vl = __riscv_vsetvl_e32m4(end - j);
        const Index i = at + j;
        const auto v = __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(moe.floats() + i, vl), scale,
                                               __riscv_vle32_v_f32m4(shared.floats() + i, vl), vl);
        __riscv_vse32_v_f32m4(out.floats() + i, v, vl);
        j += vl;
    }
#else
    for (Index j = at + first; j < at + end; ++j)
        out.floats()[j] = moe.floats()[j] + shared.floats()[j] * scale;
#endif
}

template<bool Dot = false, class Logit>
inline void sigmoid_scale_add_impl(Args inputs, Args outputs, Logit logit_at) {
    const auto &moe = arg(inputs, 0), &shared = arg(inputs, 1), &out = arg(outputs, 0);
    const auto width = out.width(), rows = out.shape[0];
    const auto scale_add_row = [&](Index row, Index first, Index end, float logit) {
        sigmoid_scale_add_row(moe, shared, out, row, first, end, logit);
    };
    const auto apply_row = [&](Index row) { scale_add_row(row, 0, width, logit_at(row)); };
    if (auto *worker = arch::a100_team()) {
        auto logits = worker->team->shared_scratch<float>(rows);
        worker->run_parallel(rows, [&](Index first, Index end) {
            for (Index row = first; row < end; ++row) logits[row] = logit_at(row);
        });
        // Reuse the row implementation with shared logits when converting
        // a decoded row to independent column ranges.
        fused_hc_ranges(rows, width, out.size(), [&](Index row, Index first, Index end) {
            scale_add_row(row, first, end, logits[row]);
        });
    } else if (rows == 1) {
        const float logit = logit_at(0);
        if (out.size() <= 2048) scale_add_row(0, 0, width, logit);
        else fused_hc_ranges(rows, width, out.size(), [&](Index row, Index first, Index end) {
            scale_add_row(row, first, end, logit);
        });
    } else if constexpr (Dot) {
        // Match f32_gate's row placement as well as its reduction routine.
        // The two K3 clusters can have different RVV lane counts.
        if (rows < 32) {
            arch::parallel_for_x100(0, rows, apply_row);
        } else {
            const int workers = rows >= 64 ? 8 : 16;
            dense::dense_parallel([&](int id) {
                for (Index row = rows * id / workers; row < rows * (id + 1) / workers; ++row) apply_row(row);
            }, workers);
        }
    } else {
        fused_rows(rows, rows, out.size(), apply_row);
    }
}

inline void sigmoid_scale_add(Args inputs, Args outputs) {
    sigmoid_scale_add_impl(inputs, outputs, [&](Index row) { return arg(inputs, 2).get(row); });
}

inline void sigmoid_scale_add_dot(Args inputs, Args outputs) {
    const auto &x = arg(inputs, 2), &weights = arg(inputs, 3);
    if (!x.dense_f32() || !weights.dense_f32() || weights.panel) {
        const Index rows = x.shape[0];
        thread_local Scratch<float> storage;
        auto *worker = arch::a100_team();
        auto memory = worker ? worker->team->shared_scratch<float>(rows, 4) : storage.get(rows);
        const Tensor logits(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, 1}, {1, 1});
        matmul({x, weights}, {logits}, false, true);
        sigmoid_scale_add({arg(inputs, 0), arg(inputs, 1), logits}, outputs);
        return;
    }
    sigmoid_scale_add_impl<true>(inputs, outputs, [&](Index row) {
        const Index width = x.width();
        return dense::f32_dot(x.floats() + row * width, weights.floats(), 0, width);
    });
}

inline void shared_moe_mlp_add_gate(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &x = arg(inputs, 0), &moe = arg(inputs, 6), &weights = arg(inputs, 7), &out = arg(outputs, 0);
    alignas(64) float local[2048];
    auto *worker = arch::a100_team();
    auto *memory = worker ? worker->team->shared_scratch<float>(2048, 6).data() : local;
    const Tensor shared(reinterpret_cast<Byte *>(memory), Type::f32, {1, 2048}, {2048, 1});
    const bool inline_gate = x.dense_f32() && weights.dense_f32() && !weights.panel;
    const auto dot = [&] { return dense::f32_dot(x.floats(), weights.floats(), 0, 2048); };
    float logit = 0.f;
    shared_moe_mlp_impl({x, arg(inputs, 1), arg(inputs, 2), arg(inputs, 3), arg(inputs, 4), arg(inputs, 5)},
                        {shared}, encoding, mode, [&] {
        if (inline_gate && !worker) logit = dot();
    });
    if (!inline_gate) {
        sigmoid_scale_add_dot({moe, shared, x, weights}, outputs);
    } else {
        arch::a100_single([&] { sigmoid_scale_add_row(moe, shared, out, 0, 0, 2048, worker ? dot() : logit); });
    }
}

inline void slice_scale_silu(Args inputs, Args outputs) {
    const auto &slice = arg(inputs, 0), &scale = arg(inputs, 1), &out = arg(outputs, 0);
    const auto width = out.width(), rows = out.shape[0];
    const bool scalar = scale.width() == 1, uniform = scalar && scale.size() == 1;
    const float uniform_alpha = uniform ? scale.get_at(0) : 0.f;
    const auto apply = [&](Index row, Index first, Index end) {
        const Index offset = scale.broadcast_offset(out, row * width);
        const float alpha = uniform ? uniform_alpha : scalar ? scale.get_at(offset) : 0.f;
        const auto *source = slice.floats() + slice.offset(row * width);
        auto *target = out.floats() + row * width;
#if defined(FTT_RVV)
        for (Index j = first; j < end;) {
            const auto vl = __riscv_vsetvl_e32m4(end - j);
            const auto x = __riscv_vle32_v_f32m4(source + j, vl);
            const auto v = scalar ? __riscv_vfmul_vf_f32m4(x, alpha, vl)
                                  : __riscv_vfmul_vv_f32m4(x, load_vector(scale, offset + j, vl), vl);
            __riscv_vse32_v_f32m4(target + j, __riscv_vfmul_vv_f32m4(v, sigmoid_rvv(v, vl), vl), vl);
            j += vl;
        }
#else
        for (Index j = first; j < end; ++j)
            target[j] = ftt::silu(source[j] * (scalar ? alpha : scale.get_at(offset + j * scale.stride[scale.rank - 1])));
#endif
    };
    if (!arch::a100_team() && rows == 1 && out.size() <= 512) apply(0, 0, width);
    else fused_hc_ranges(rows, width, out.size(), apply);
}


template<bool Quantized>
inline void hc_up_pre_mix(Args inputs, Args outputs, bool activate) {
    const auto &streams = arg(inputs, 0), &x = arg(inputs, 1), &weight = arg(inputs, 2), &out = arg(outputs, 0);
    const auto *q8 = Quantized ? reinterpret_cast<const Q8PanelV2 *>(weight.panel) : unwrap_dense_q8_panel(weight.panel);
    const auto scale_index = activate ? 4u : 3u;
    const auto *mix_scale = inputs.size() > scale_index ? &arg(inputs, scale_index) : nullptr;
    const Index rows = out.shape[0], inner = x.width(), columns = 4 * out.width();
    const Index activation_size = activate ? rows * inner : 0;
    thread_local Scratch<float> storage;
    auto *worker = arch::a100_team();
    auto scratch = worker ? worker->team->shared_scratch<float>(activation_size + rows * columns, 6)
                          : storage.get(activation_size + rows * columns);
    const Tensor activated(reinterpret_cast<Byte *>(scratch.data()), Type::f32, {rows, inner}, {inner, 1});
    const auto &source = activate ? activated : x;
    const auto prepare_source = [&] { if (activate) slice_scale_silu({x, arg(inputs, 3)}, {activated}); };
    if (rows == 1 && inner == 256 && columns == 8192 && weight.panel &&
        source.dense_f32() && streams.dense_f32() && out.dense_f32() &&
        (!mix_scale || mix_scale->dense_f32())) {
        const bool uniform_scale = mix_scale && mix_scale->size() == 1;
        const float uniform_alpha = uniform_scale ? mix_scale->get_at(0) : 0.f;
        const auto *scale = mix_scale ? mix_scale->floats() : nullptr;
        const auto apply_sigmoid = [](float *gate, Index n) { sigmoid_range<false>(gate, gate, n); };
        if (q8) {
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
            if (auto *stream = arch::a100_stream(); stream && !worker) {
                alignas(64) ActivationBlock activation[8];
                const auto prepare = [&] {
                    prepare_source();
                    quantize_into(source, false, "q8_0_rne_f32", activation);
                };
                if (q8_hc_up_pre_mix_row(*stream, q8, activation, streams.floats(),
                                         scale, uniform_scale, uniform_alpha, out.floats(),
                                         apply_sigmoid, prepare)) return;
            }
#endif
        } else if (weight.type == Type::bf16) {
            const dense::BF16PanelV2 panel(reinterpret_cast<const std::uint16_t *>(weight.panel), 256, 8192);
            if (panel.outer_width == 128) {
                prepare_source();
                dense::bf16_hc_up_pre_mix_outer128(panel, source.floats(), streams.floats(),
                                                   scale, uniform_scale, uniform_alpha, out.floats(), apply_sigmoid);
                return;
            }
        }
    }
    prepare_source();
    const Tensor gates(reinterpret_cast<Byte *>(scratch.data() + activation_size), Type::f32,
                       {rows, columns}, {columns, 1});
    if constexpr (Quantized) quantized_matmul({source, weight}, {gates}, "Q8_0", "q8_0_rne_f32");
    else matmul({source, weight}, {gates}, false, true);
    // A decode lane-zero alias is safe: each column reads every stream
    // lane before publishing its result. The gate buffer is private.
    const auto reduce = rows > 1 && streams.data == out.data ? hc_pre_mix_reduce_staged : hc_pre_mix_reduce;
    if (mix_scale) reduce({streams, gates, *mix_scale}, outputs);
    else reduce({streams, gates}, outputs);
}

inline void hc_up_pre_mix_q8(Args inputs, Args outputs, bool activate) {
    hc_up_pre_mix<true>(inputs, outputs, activate);
}

inline void hc_up_pre_mix_bf16(Args inputs, Args outputs, bool activate) {
    hc_up_pre_mix<false>(inputs, outputs, activate);
}

inline void shared_moe_mlp_add_inject(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &x = arg(inputs, 0), &moe = arg(inputs, 6), &weights = arg(inputs, 7);
    const auto &streams = arg(inputs, 8), &injection = arg(inputs, 9);
    const auto &s1 = arg(inputs, 10), &s2 = arg(inputs, 11), &out = arg(outputs, 0);
    constexpr Index width = 2048;
    alignas(64) float local[width];
    auto *worker = arch::a100_team();
    auto *memory = worker ? worker->team->shared_scratch<float>(width, 7).data() : local;
    const Tensor branch(reinterpret_cast<Byte *>(memory), Type::f32, {1, width}, {width, 1});
    const auto &gate = arg(inputs, 1), &up = arg(inputs, 3), &down = arg(inputs, 5);
    if (!x.dense_f32() || !weights.dense_f32() || weights.panel) {
        shared_moe_mlp_add_gate(inputs, {branch}, encoding, mode);
        hc_post_inject_add({streams, branch, injection, s1, s2}, outputs);
        return;
    }

    float alpha;
    std::array<float, 4> beta;
    const auto prepare_epilogue = [&] {
        const float logit = dense::f32_dot(x.floats(), weights.floats(), 0, width);
        sigmoid_range<false>(&logit, &alpha, 1);
        beta = hc_injection_weights(injection, s1, s2, 0);
    };
    const auto epilogue = [&](Index first, Index count, const float *shared) {
#if defined(FTT_RVV)
        for (Index j = 0; j < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - j);
            const auto residual = __riscv_vle32_v_f32m4(moe.floats() + first + j, vl);
            const auto mixed = __riscv_vfmacc_vf_f32m4(residual, alpha, __riscv_vle32_v_f32m4(shared + j, vl), vl);
            for (Index s = 0; s < 4; ++s) {
                const auto offset = s * width + first + j;
                const auto original = __riscv_vle32_v_f32m4(streams.floats() + offset, vl);
                __riscv_vse32_v_f32m4(out.floats() + offset, __riscv_vfmacc_vf_f32m4(original, beta[s], mixed, vl), vl);
            }
            j += vl;
        }
#else
        for (Index j = 0; j < count; ++j) {
            const float mixed = moe.floats()[first + j] + alpha * shared[j];
            for (Index s = 0; s < 4; ++s) {
                const auto offset = s * width + first + j;
                out.floats()[offset] = streams.floats()[offset] + beta[s] * mixed;
            }
        }
#endif
    };
    shared_moe_mlp_impl({x, gate, arg(inputs, 2), up, arg(inputs, 4), down},
                        {branch}, encoding, mode, prepare_epilogue, epilogue);
}

inline void routed_moe_mlp(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &x = arg(inputs, 0), &ids = arg(inputs, 1), &gate = arg(inputs, 2), &up = arg(inputs, 3);
    const auto &down = arg(inputs, 4), &scores = arg(inputs, 5), &out = arg(outputs, 0);
    const Index rows = ids.size(), inner = gate.shape[1];
    if (x.shape[0] == 1 && rows == routed_q4::routes && ids.width() == rows &&
        encoding == "Q4_K" && mode == "q8_1_rne_hp" && x.width() > 0 && x.width() % 256 == 0 &&
        gate.shape[0] == down.shape[0] && gate.shape[0] == up.shape[0] &&
        inner == routed_q4::inner && up.shape[1] == inner &&
        down.shape[1] == routed_q4::columns && out.width() == routed_q4::columns && out.dense_f32()) {
        const ExpertRows experts(ids, gate.shape[0]);
        if (experts.active.size() == routed_q4::routes) {
            std::array<Index, routed_q4::routes> expert_ids;
            std::array<float, routed_q4::routes> route_weights;
            for (Index slot = 0; slot < rows; ++slot) {
                expert_ids[slot] = ids.integer(slot);
                route_weights[slot] = scores.get(slot);
            }
            const auto silu_gate = [](const float *g, const float *u, float *y, int count) {
                sigmoid_range<true>(g, y, count, u);
            };
            if (!arch::a100_team() && gate.panel && up.panel && down.panel) {
                thread_local Scratch<ActivationBlock> q_storage;
                const auto activation = q_storage.get(x.size() / 32);
                q4_routed_moe_decode(q4_bank(gate), q4_bank(up), q4_bank(down), activation.data(), x.width() / 256,
                                     expert_ids, route_weights, out.floats(), silu_gate,
                                     [&] { quantize_into(x, true, mode, activation); });
                return;
            }
            const auto activation = quantize(x, true, mode);
            q4_routed_moe_decode(q4_bank(gate), q4_bank(up), q4_bank(down), activation.data(), x.width() / 256,
                                 expert_ids, route_weights, out.floats(), silu_gate);
            return;
        }
    }
    thread_local Scratch<float> storage;
    auto *worker = arch::a100_team();
    auto memory = worker ? worker->team->shared_scratch<float>(rows * inner, 3) : storage.get(rows * inner);
    const Tensor hidden(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, inner}, {inner, 1});
    routed_gate_up({x, ids, gate, up}, {hidden}, encoding, mode);
    routed_down({hidden, ids, down, scores}, outputs, encoding, mode);
}

inline Tensor super_f32(float *data, std::initializer_list<Index> shape,
                        std::initializer_list<Index> strides) {
    return Tensor(reinterpret_cast<Byte *>(data), Type::f32, shape, strides);
}

inline Tensor moe_row(const Tensor &tensor, Index row) {
    if (tensor.rank < 2 || tensor.shape[0] == 1) return tensor;
    auto view = tensor;
    view.data += row * view.stride[0] * sizeof(float);
    view.shape[0] = 1;
    return view;
}

inline void moe_super_block(Args inputs, Args outputs, int k, float scaling,
                            std::string_view scoring, bool normalize, bool wide_ids) {
    const auto &x = arg(inputs, 0), &router = arg(inputs, 1);
    const auto &bank_gate = arg(inputs, 2), &bank_up = arg(inputs, 3), &bank_down = arg(inputs, 4);
    const auto &gate = arg(inputs, 5), &up = arg(inputs, 6), &down = arg(inputs, 7);
    const auto &shared_gate = arg(inputs, 8), &streams = arg(inputs, 9), &injection = arg(inputs, 10);
    const auto &s1 = arg(inputs, 11), &s2 = arg(inputs, 12);
    constexpr int width = 2048, routes = 8;
    struct alignas(64) Workspace {
        std::int64_t ids64[routes];
        std::int32_t ids32[routes];
        float scores[routes], moe[width];
    };
    Workspace local;
    auto *worker = arch::a100_team();
    auto &scratch = worker ? worker->team->shared_scratch<Workspace>(1, 2).front() : local;
    const auto scores = super_f32(scratch.scores, {1, routes}, {routes, 1});
    const Tensor ids(wide_ids ? reinterpret_cast<Byte *>(scratch.ids64) : reinterpret_cast<Byte *>(scratch.ids32),
                     wide_ids ? Type::i64 : Type::i32, {1, routes}, {routes, 1});

#ifdef FTT_SPACEMIT_SUPER_WORKERS
    if (auto *stream = arch::a100_stream(); stream && x.shape[0] == 1 &&
        k == routes && wide_ids && router.panel && bank_gate.panel && bank_up.panel && bank_down.panel &&
        gate.panel && up.panel && down.panel && !shared_gate.panel && __riscv_vsetvl_e32m8(32) == 32) {
        const Tensor fast_ids(reinterpret_cast<Byte *>(scratch.ids64), Type::i64, {1, routes}, {routes, 1});
        constexpr int hidden = 512, blocks = width / 32, hidden_blocks = hidden / 32;
        const auto &out = arg(outputs, 0);
        constexpr int count = width / routes;
        struct alignas(64) SuperWorkspace {
            float logits[256], partial[routes][width];
            ActivationBlock x_q4[blocks], x_q8[blocks], shared_hidden[hidden_blocks];
            float alpha;
            std::array<float, 4> beta;
        };
        thread_local SuperWorkspace local_super;
        auto &data = worker ? worker->team->shared_scratch<SuperWorkspace>(1, 3).front() : local_super;
        const auto logits = super_f32(data.logits, {1, 256}, {256, 1});
        const auto *router_q8 = unwrap_dense_q8_panel(router.panel);
        const auto prepare_scalars = [&] {
            const float logit = dense::f32_dot(x.floats(), shared_gate.floats(), 0, width);
            sigmoid_range<false>(&logit, &data.alpha, 1);
            data.beta = hc_injection_weights(injection, s1, s2, 0);
        };
        const auto quantize_group = [&](int block) {
            quantize_q4_hp_rvv(x.floats() + block * 32, data.x_q4 + block, 32, data.x_q8 + block);
        };
        const auto prepare = [&] {
            for (int block = 0; block < blocks; block += 8) quantize_group(block);
            prepare_scalars();
        };
        arch::A100Team local_team;
        auto &team = worker ? *worker->team : local_team;
        std::optional<dense::DenseCopyRing> dense_ring;
        if (!router_q8) dense_ring.emplace(tcm_setting("FLAGMEGA_K3_ROUTER_TCM_STAGGER", 1, 0, 1));
        ClusterCopyRing ring;
        const auto dispatch = [&](int id, spert::Context *ctx, auto &ready) {
            int local_sense = 0;
            const auto barrier = [&] {
                if (worker) worker->barrier();
                else team.barrier(local_sense);
            };
            try {
                if (router_q8) {
                    q8_decode_tcm_range(id, ctx, ring, router_q8, data.x_q8, 256, blocks, data.logits,
                                        id, id + 1, ready.enabled(), false, [&] { return ready.wait(); });
                    if (ready.enabled() && !ready.wait()) return;
                } else {
                    dense::f32_router_worker(id, ctx, *dense_ring, reinterpret_cast<const float *>(router.panel),
                                             x.floats(), data.logits, 256, width);
                }
                barrier();
                // Route on the second worker in the first copy pair while
                // its partner starts the shared gate/up weight transfer.
                const int physical = arch::g_a100_core_idx;
                if ((physical >= 0 && physical < routes ? physical : id) == 1)
                    route_row_top8_256(logits, scores, fast_ids, scaling, scoring, normalize);
                q8_shared_gate_up_worker(id, ctx, ring, reinterpret_cast<const Q8PanelV2 *>(gate.panel),
                                        reinterpret_cast<const Q8PanelV2 *>(up.panel), data.x_q8, data.shared_hidden,
                                        hidden, blocks, ready);
                if (!ready.enabled() || ready.wait()) {
                    barrier();
                    alignas(64) float shared[count];
                    q4_routed_moe_worker(id, ctx, ring, q4_bank(bank_gate).packed, q4_bank(bank_up).packed,
                                        q4_bank(bank_down).packed, data.x_q4, scratch.ids64, data.partial[id],
                                        hidden, width, width / 256);
                    q8_shared_down_worker(id, ctx, ring, reinterpret_cast<const Q8PanelV2 *>(down.panel),
                                          data.shared_hidden, shared, width, hidden_blocks);
                    barrier();
                    const int col = id * count;
                    for (int j = 0; j < count;) {
                        const auto vl = __riscv_vsetvl_e32m4(count - j);
                        auto value = __riscv_vfmul_vf_f32m4(
                            __riscv_vle32_v_f32m4(data.partial[0] + col + j, vl), scratch.scores[0], vl);
                        for (int expert = 1; expert < routes; ++expert)
                            value = __riscv_vfmacc_vf_f32m4(value, scratch.scores[expert],
                                __riscv_vle32_v_f32m4(data.partial[expert] + col + j, vl), vl);
                        value = __riscv_vfmacc_vf_f32m4(value, data.alpha, __riscv_vle32_v_f32m4(shared + j, vl), vl);
                        for (int s = 0; s < 4; ++s) {
                            const int at = s * width + col + j;
                            const auto original = __riscv_vle32_v_f32m4(streams.floats() + at, vl);
                            __riscv_vse32_v_f32m4(out.floats() + at,
                                                 __riscv_vfmacc_vf_f32m4(original, data.beta[s], value, vl), vl);
                        }
                        j += int(vl);
                    }
                }
            } catch (...) {
                if (!worker) team.failed.store(true, std::memory_order_release);
                throw;
            }
            asm volatile("" ::: "memory");
        };
        if (worker) {
            quantize_group(worker->id * 8);
            if (worker->id == 0) prepare_scalars();
            worker->barrier();
            std::nullptr_t no_prepare = nullptr;
            ActivationReady ready(no_prepare);
            dispatch(worker->id, worker->ctx, ready);
            worker->barrier();
            return;
        }
        ActivationReady ready(prepare);
        const auto launch = [&](int id, int, spert::Context *ctx) { dispatch(id, ctx, ready); };
        auto work = arch::launch_a100(*stream, 0, routes, launch, arch::resident_dispatch);
        if (work.valid()) {
            ready.run();
            if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 MoE super block failed");
            return;
        }
    }
#endif
    const auto moe = super_f32(scratch.moe, {1, width}, {width, 1});
    const Tensor unused;
    for (Index row = 0; row < x.shape[0]; ++row) {
        const auto activation = moe_row(x, row);
        router_logits_top_k({activation, router}, {scores, ids}, k, scaling, scoring, normalize);
        routed_moe_mlp({activation, ids, bank_gate, bank_up, bank_down, scores}, {moe}, "Q4_K", "q8_1_rne_hp");
        shared_moe_mlp_add_inject({activation, gate, unused, up, unused, down, moe, shared_gate,
                                  moe_row(streams, row), moe_row(injection, row), moe_row(s1, row), moe_row(s2, row)},
                                 {moe_row(arg(outputs, 0), row)}, "Q8_0", "q8_0_rne_f32");
    }
}

#ifdef FTT_SPACEMIT_SUPER_WORKERS
inline void hc_up_input_tile(int id, float *down, const Tensor &scale, float *up) {
    const int col = id * 32;
    const Tensor source(reinterpret_cast<Byte *>(down + col), Type::f32, {1, 32}, {32, 1});
    const auto target = super_f32(up, {1, 32}, {32, 1});
    if (scale.width() == 1) {
        slice_scale_silu({source, scale}, {target});
    } else {
        auto *data = scale.data + col * sizeof(float);
        const Tensor tile(data, scale.type, {1, 32}, {32, 1});
        slice_scale_silu({source, tile}, {target});
    }
}

inline const float *hc_worker_mix_scale(const Tensor *scale, std::array<float, 2048> &expanded) {
    if (!scale) return nullptr;
    if (scale->width() != 1) return scale->floats();
    expanded.fill(scale->get_at(0));
    return expanded.data();
}

inline float hc_inject_normalize_worker(int id, arch::A100Team &team, int &sense,
                                       const Tensor &streams, const Tensor &branch, const Tensor &injected,
                                       const RmsNormMul &affine, const std::array<float, 4> &beta,
                                       float epsilon, float *squares, const Tensor &normalized,
                                       [[maybe_unused]] float *peaks = nullptr,
                                       [[maybe_unused]] _Float16 *norm_f16 = nullptr) {
    constexpr int width = 2048, half = width / 2;
    const int s = id / 2, first = id % 2 * half, at = s * width;
    auto *target = injected.floats() + at;
    const auto *source = streams.floats() + at;
    const auto *residual = branch.floats();
    auto *output = normalized.floats() + at;
    const float injection_weight = beta[s];
    const auto lanes = __riscv_vsetvl_e32m4(half);
    auto square = __riscv_vfmv_v_f_f32m4(0.f, lanes);
    for (int j = first; j < first + half;) {
        const auto vl = __riscv_vsetvl_e32m4(first + half - j);
        const auto value = __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(source + j, vl), injection_weight,
                                                __riscv_vle32_v_f32m4(residual + j, vl), vl);
        __riscv_vse32_v_f32m4(target + j, value, vl);
        square = __riscv_vfmacc_vv_f32m4_tu(square, value, value, vl);
        j += int(vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    squares[id] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(square, zero, lanes));
    team.barrier(sense);
    const float mean_square = (squares[2 * s] + squares[2 * s + 1]) / width;
    const float inverse = 1.f / std::sqrt(std::max(mean_square, 0.f) + epsilon);
    const auto offset = affine.multiplier.broadcast_offset(normalized, at);
    const float alpha = affine.scalar_multiplier ? affine.multiplier.get_at(offset) : 0.f;
#ifdef FTT_SPACEMIT_BF16_F16_WORKER
    auto peak = __riscv_vfmv_v_f_f32m4(0.f, lanes);
    auto nan = __riscv_vmclr_m_b8(lanes);
#endif
    for (int j = first; j < first + half;) {
        const auto vl = __riscv_vsetvl_e32m4(first + half - j);
        const auto value = affine.vector(target, j, offset, inverse, alpha, vl);
        __riscv_vse32_v_f32m4(output + j, value, vl);
#ifdef FTT_SPACEMIT_BF16_F16_WORKER
        if (norm_f16) {
            peak = __riscv_vfmax_vv_f32m4_tu(peak, peak, __riscv_vfabs_v_f32m4(value, vl), vl);
            nan = __riscv_vmor_mm_b8(nan, __riscv_vmfne_vv_f32m4_b8(value, value, vl), vl);
        }
#endif
        j += int(vl);
    }
#ifdef FTT_SPACEMIT_BF16_F16_WORKER
    if (norm_f16) {
        // A nonfinite peak selects the original FP32-input fallback.
        peaks[id] = __riscv_vfirst_m_b8(nan, lanes) >= 0 ? std::numeric_limits<float>::infinity()
            : __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(peak, zero, lanes));
        team.barrier(sense);
        const float scale = dense::ime2_input_scale(*std::max_element(peaks, peaks + arch::a100_workers));
        if (!scale) return 0.f;
        for (int j = first; j < first + half; j += 64) {
            constexpr std::size_t vl = 64;
            const auto value = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(output + j, vl), scale, vl);
            __riscv_vse16_v_f16m1(norm_f16 + at + j, __riscv_vfncvt_f_f_w_f16m1(value, vl), vl);
        }
        if (id == arch::a100_workers - 1) std::fill_n(norm_f16 + 4 * width, 64, _Float16(0));
        team.barrier(sense);
        return 1.f / scale;
    }
#endif
    team.barrier(sense);
    return 0.f;
}
#endif

inline void mlp_hc_prepare(const Tensor &source, const Tensor &branch, const Tensor &injected,
                           const RmsNormMul &affine, const std::array<float, 4> &beta, float epsilon,
                           ActivationBlock *down_act, float *normalized) {
    constexpr int width = 2048, half = width / 2;
    static const bool prep8 = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_MLP_HC_PREP8");
        return !setting || std::string_view(setting) != "0";
    }();
    const auto view = super_f32(injected.floats(), {1, 4, width}, {4 * width, width, 1});
    const auto normalize = [&](Index at, Index first, Index count, float square) {
        const float inverse = 1.f / std::sqrt(std::max(square / width, 0.f) + epsilon);
        rms_affine_quantize_row(injected.floats() + at, count, affine,
                                affine.multiplier.broadcast_offset(view, at), inverse,
                                down_act + (at + first) / 32, normalized + at + first, first);
    };
    // Each half must have its own worker. A limited pool or a nested dispatch
    // can run multiple tasks on one thread, which cannot wait for its partner.
    if (prep8 && !arch::ThreadPool::in_dispatch() && arch::thread_pool().x100_workers() >= 8) {
        float partial_sq[8];
        std::atomic<int> pair_done[4]{};
        arch::parallel_for_x100(0, 8, [&](Index task) {
            const Index stream = task / 2, at = stream * width, first = task % 2 * half;
            partial_sq[task] = hc_inject_square(source.floats() + at + first, branch.floats() + first,
                                               injected.floats() + at + first, half, beta[stream]);
            auto &done = pair_done[stream];
            if (done.fetch_add(1, std::memory_order_acq_rel) == 0)
                while (done.load(std::memory_order_acquire) != 2) arch::a100_pause();
            normalize(at, first, half, partial_sq[2 * stream] + partial_sq[2 * stream + 1]);
        });
    } else {
        arch::parallel_for_x100(0, 4, [&](Index stream) {
            const Index at = stream * width;
            const float square = hc_inject_square(source.floats() + at, branch.floats(), injected.floats() + at,
                                                  width, beta[stream]);
            normalize(at, 0, width, square);
        });
    }
}

template<bool Quantized>
inline void hc_pre_block(Args inputs, Args outputs, float epsilon, bool scaled_mix,
                         bool readonly_unit_scale, bool readonly_zero_bias) {
    const auto &down_weight = arg(inputs, 0), &up_weight = arg(inputs, 1), &slice_scale = arg(inputs, 2);
    const auto *mix_scale = scaled_mix ? &arg(inputs, 3) : nullptr;
    const unsigned start = scaled_mix ? 4 : 3;
    const auto &source = arg(inputs, start), &out = arg(outputs, 0), &down = arg(outputs, 1);
    const auto rows = out.shape[0];
    auto *worker = arch::a100_team();
    thread_local Scratch<float> storage;
    const auto memory = worker ? worker->team->shared_scratch<float>(rows * 8192, 2) : storage.get(rows * 8192);
    const auto normalized = Quantized && outputs.size() == 3 ? arg(outputs, 2)
        : super_f32(memory.data(), {rows, 4, 2048}, {8192, 2048, 1});
    const auto flat_norm = super_f32(normalized.floats(), {rows, 8192}, {8192, 1});
    const Tensor crop(down.data, Type::f32, {rows, 256}, {down.stride[0], 1});
    const unsigned affine_at = start + (Quantized ? 1 : 5);
    const auto &multiplier = arg(inputs, affine_at), &scale = arg(inputs, affine_at + 1);
    const auto *bias = inputs.size() > affine_at + 2 ? &arg(inputs, affine_at + 2) : nullptr;

#ifdef FTT_SPACEMIT_SUPER_WORKERS
    if (auto *stream = arch::a100_stream(); stream && rows == 1 && down_weight.panel && up_weight.panel &&
        source.dense_f32() && source.width() == 2048 && source.size() == 8192) {
        constexpr int workers = arch::a100_workers;
        constexpr int down_blocks = q8_hc_down_blocks;
        std::array<float, 2048> expanded;
        const auto *mix = hc_worker_mix_scale(mix_scale, expanded);
        const RmsNormMul affine(multiplier, scale, bias, 2048, readonly_unit_scale, readonly_zero_bias);
        arch::A100Team local_team;
        auto &team = worker ? *worker->team : local_team;
        const auto *down_q8 = Quantized ? reinterpret_cast<const Q8PanelV2 *>(down_weight.panel)
                                        : unwrap_dense_q8_panel(down_weight.panel);
        const auto *up_q8 = Quantized ? reinterpret_cast<const Q8PanelV2 *>(up_weight.panel)
                                      : unwrap_dense_q8_panel(up_weight.panel);
        if (down_q8 && up_q8) {
            alignas(64) ActivationBlock local_act[down_blocks + workers];
            auto *down_act = worker
                ? team.shared_scratch<ActivationBlock>(down_blocks + workers, 3).data() : local_act;
            auto *up_act = down_act + down_blocks;
            ClusterCopyRing ring;
            const auto dispatch = [&](int id, spert::Context *ctx, auto &ready) {
                int sense = 0;
                try {
                    q8_hc_down_worker(id, ctx, ring, down_q8, down_act, down.floats(), 260, ready);
                    if (!ready.enabled() || ready.wait()) {
                        float tile[32];
                        hc_up_input_tile(id, down.floats(), slice_scale, tile);
                        q8_quantize_f32_block(tile, up_act[id]);
                        if (worker) worker->barrier();
                        else team.barrier(sense);
                        q8_hc_up_pre_mix_worker(id, ctx, ring, up_q8, up_act,
                                                normalized.floats(), mix, out.floats());
                        if (worker) q8_hc_down_tail_col_worker(id, down_q8, down_act, 260, down.floats() + 256);
                    }
                } catch (...) {
                    if (!worker) team.failed.store(true, std::memory_order_release);
                    throw;
                }
                asm volatile("" ::: "memory");
            };
            std::array<float, 4> beta{};
            if constexpr (!Quantized) {
                beta = hc_injection_weights(arg(inputs, start + 2), arg(inputs, start + 3),
                                            arg(inputs, start + 4), 0);
            }
            if (worker) {
                if constexpr (Quantized) {
                    rms_norm_mul_rows(source, multiplier, scale, bias, normalized, epsilon,
                                      readonly_unit_scale, readonly_zero_bias,
                                      [](Index, const float *x, Index width) {
                                          return reduce_f32<false>(x, width, true, false).first;
                                      });
                } else {
                    const auto &branch = arg(inputs, start + 1), &injected = arg(outputs, 2);
                    auto *squares = team.shared_scratch<float>(workers, 4).data();
                    hc_inject_normalize_worker(worker->id, team, worker->local_sense, source, branch, injected,
                                               affine, beta, epsilon, squares, normalized);
                }
                worker->run_parallel(down_blocks, [&](Index first, Index end) {
                    for (auto k = first; k < end; ++k)
                        q8_quantize_f32_block(normalized.floats() + k * 32, down_act[k]);
                });
                std::nullptr_t no_prepare = nullptr;
                ActivationReady ready(no_prepare);
                dispatch(worker->id, worker->ctx, ready);
                worker->barrier();
                return;
            }
            const auto prepare = [&] {
                if constexpr (Quantized) {
                    rms_norm_mul_and_quantize(source, affine, epsilon, down_act, normalized.floats());
                } else {
                    const auto &branch = arg(inputs, start + 1), &injected = arg(outputs, 2);
                    mlp_hc_prepare(source, branch, injected, affine, beta, epsilon, down_act, normalized.floats());
                }
            };
            ActivationReady ready(prepare);
            const auto launch = [&](int id, int, spert::Context *ctx) { dispatch(id, ctx, ready); };
            auto work = arch::launch_a100(*stream, 0, workers, launch, arch::resident_dispatch);
            if (work.valid()) {
                ready.run();
                q8_hc_down_tail_host(down_q8, down_act, 260, down.floats() + 256);
                if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 Q8 HC pre block failed");
                return;
            }
        } else if (!Quantized && !down_q8 && !up_q8 && !worker) {
            const dense::BF16PanelV2 down_panel(reinterpret_cast<const std::uint16_t *>(down_weight.panel), 8192, 260);
            const dense::BF16PanelV2 up_panel(reinterpret_cast<const std::uint16_t *>(up_weight.panel), 256, 8192);
            if (down_weight.type == Type::bf16 && up_weight.type == Type::bf16 &&
                down_panel.outer_width == 32 && up_panel.outer_width == 128) {
                const auto &branch = arg(inputs, start + 1), &injected = arg(outputs, 2);
                const auto beta = hc_injection_weights(arg(inputs, start + 2), arg(inputs, start + 3),
                                                       arg(inputs, start + 4), 0);
                alignas(64) float squares[workers], up_input[256];
#ifdef FTT_SPACEMIT_BF16_F16_WORKER
                alignas(64) float peaks[workers];
                alignas(64) _Float16 norm_f16[8192 + 64];
                const bool pack_half = down_panel.ime2 && dense::bf16_ime2_decode_enabled();
#endif
                dense::DenseCopyRing ring(tcm_setting("FLAGMEGA_K3_BF16_TCM_STAGGER", 1, 0, 1));
                const auto dispatch = [&](int id, int, spert::Context *ctx) {
                    int sense = 0;
                    try {
#ifdef FTT_SPACEMIT_BF16_F16_WORKER
                        const float x_inverse = hc_inject_normalize_worker(
                            id, team, sense, source, branch, injected, affine, beta, epsilon, squares,
                            normalized, peaks, pack_half ? norm_f16 : nullptr);
                        dense::bf16_outer32_worker_f16(id, ctx, ring,
                            reinterpret_cast<const std::uint16_t *>(down_weight.panel),
                            normalized.floats(), x_inverse ? norm_f16 : nullptr, x_inverse, down.floats(), 260, 8192);
#else
                        hc_inject_normalize_worker(id, team, sense, source, branch, injected, affine,
                                                   beta, epsilon, squares, normalized);
                        dense::bf16_outer32_worker(id, ctx, ring, reinterpret_cast<const std::uint16_t *>(down_weight.panel),
                                                   normalized.floats(), down.floats(), 260, 8192);
#endif
                        hc_up_input_tile(id, down.floats(), slice_scale, up_input + id * 32);
                        team.barrier(sense);
                        dense::bf16_hc_up_pre_mix_worker(id, ctx, ring,
                            reinterpret_cast<const std::uint16_t *>(up_weight.panel), up_input,
                            normalized.floats(), mix, out.floats());
                        // HC-up consumes only the first 256 down values.
                        if (id < 4)
                            dense::bf16_outer32_tail_host(down_panel, normalized.floats(),
                                                         down.floats() + 256 + id, 256 + id, 1);
                    } catch (...) {
                        if (!worker) team.failed.store(true, std::memory_order_release);
                        throw;
                    }
                    asm volatile("" ::: "memory");
                };
                auto work = arch::launch_a100(*stream, 0, workers, dispatch, arch::resident_dispatch);
                if (work.valid()) {
                    if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 MLP HC pre block failed");
                    return;
                }
            }
        }
    }
#endif
    if constexpr (Quantized) {
        const auto normalize_inputs = [&](Args args) {
            if (rows == 1) rms_norm_mul_q8_hc_down(args, {down, normalized}, epsilon, readonly_unit_scale, readonly_zero_bias);
            else {
                if (bias) rms_norm_mul({source, multiplier, scale, *bias}, {normalized},
                                       epsilon, readonly_unit_scale, readonly_zero_bias);
                else rms_norm_mul({source, multiplier, scale}, {normalized}, epsilon, readonly_unit_scale);
                quantized_matmul({flat_norm, down_weight}, {down}, "Q8_0", "q8_0_rne_f32");
            }
        };
        if (bias) normalize_inputs({down_weight, source, multiplier, scale, *bias});
        else normalize_inputs({down_weight, source, multiplier, scale});
    } else {
        const auto &branch = arg(inputs, start + 1), &injection = arg(inputs, start + 2);
        const auto &s1 = arg(inputs, start + 3), &s2 = arg(inputs, start + 4), &injected = arg(outputs, 2);
        if (bias) hc_post_inject_rms_norm({source, branch, injection, s1, s2, multiplier, scale, *bias},
                                         {injected, normalized}, epsilon, readonly_unit_scale, readonly_zero_bias);
        else hc_post_inject_rms_norm({source, branch, injection, s1, s2, multiplier, scale},
                                     {injected, normalized}, epsilon, readonly_unit_scale);
        matmul({flat_norm, down_weight}, {down}, false, true);
    }
    if (mix_scale) hc_up_pre_mix<Quantized>({normalized, crop, up_weight, slice_scale, *mix_scale}, {out}, true);
    else hc_up_pre_mix<Quantized>({normalized, crop, up_weight, slice_scale}, {out}, true);
}

inline void attn_hc_pre_block(Args inputs, Args outputs, float epsilon, bool scaled_mix,
                              bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    hc_pre_block<true>(inputs, outputs, epsilon, scaled_mix, readonly_unit_scale, readonly_zero_bias);
}

inline void mlp_hc_pre_block(Args inputs, Args outputs, float epsilon, bool scaled_mix,
                              bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    hc_pre_block<false>(inputs, outputs, epsilon, scaled_mix, readonly_unit_scale, readonly_zero_bias);
}

// A single key row is smaller than an A100 dispatch. Use the same cache
// address, conversion, and metadata updates as cache_update.
template<class CacheArgs = Args>
inline void qsa_cache_key_row(const Tensor &key, CacheArgs inputs, CacheArgs outputs) {
    const auto &cache = arg(outputs, 1);
    const auto base = arg(inputs, 5).integer(0);
    if (base < 0 || base >= cache.shape[0] * cache.shape[3]) throw std::out_of_range("paged cache capacity");
    const auto &blocks = arg(inputs, 7);
    const auto layer = arg(inputs, 8).integer(0);
    const auto at = cache_position(cache, blocks, layer, 0, base);
    Index col = 0;
#if defined(FTT_RVV)
    if (vector_float(cache.type)) {
        for (; col < key.width();) {
            const auto vl = __riscv_vsetvl_e32m4(key.width() - col);
            store_vector(cache, at + col, load_vector(key, col, vl), vl);
            col += Index(vl);
        }
    }
#endif
    for (; col < key.width(); ++col) cache.set_at(at + col, key.get(col));
    arg(outputs, 4).set_int(0, base);
    arg(outputs, 2).set_int(0, 0);
    arg(outputs, 2).set_int(1, 1);
    if (arg(inputs, 9).integer(0)) arg(outputs, 3).set_int(0, base + 1);
}

// Dependent cache arguments resolve the cache helpers from attention.h at instantiation.
template<class CacheArgs = Args>
inline void qsa_bf16_pair_cached(Args inputs, Args outputs, std::string_view kind) {
    const auto &x = arg(inputs, 0), &key_weight = arg(inputs, 1), &query_weight = arg(inputs, 2);
    const auto &query = arg(outputs, 0);
    const auto rows = x.shape[0];
    auto *worker = arch::a100_team();
    thread_local Scratch<float> storage;
    const auto scratch = worker ? worker->team->shared_scratch<float>(rows * 128, 2) : storage.get(rows * 128);
    const auto raw = super_f32(scratch.data(), {rows, 128}, {128, 1});
    const auto slots = super_f32(scratch.data(), {rows, 1, 128}, {128, 128, 1});
    const auto update = [&] {
        cache_update(CacheArgs{slots, arg(inputs, 3), arg(inputs, 4), arg(inputs, 5), arg(inputs, 6),
                               arg(inputs, 7), arg(inputs, 8), arg(inputs, 9)},
                     CacheArgs{arg(outputs, 1), arg(outputs, 2), arg(outputs, 3), arg(outputs, 4), arg(outputs, 5)}, kind);
    };
    const auto *k_q8 = unwrap_dense_q8_panel(key_weight.panel);
    const auto *q_q8 = unwrap_dense_q8_panel(query_weight.panel);
    if (rows == 1 && kind == "key" && k_q8 && q_q8 && x.dense_f32() && x.width() == 2048 &&
        query.dense_f32() && query.width() == 512) {
        constexpr int blocks = 2048 / 32;
        const auto cache_key = [&] { qsa_cache_key_row<CacheArgs>(raw, inputs, outputs); };
#ifdef FTT_SPACEMIT_SUPER_WORKERS
        constexpr int key_tiles = 128 / q8_panel_n, query_tiles = 512 / q8_panel_n;
        constexpr int tiles = key_tiles + query_tiles;
        if (auto *stream = arch::a100_stream()) {
            alignas(64) ActivationBlock local_act[blocks];
            auto *act = worker ? worker->team->shared_scratch<ActivationBlock>(blocks, 3).data() : local_act;
            const auto quantize_range = [&](Index first, Index end) {
                for (auto k = first; k < end; ++k) q8_quantize_f32_block(x.floats() + k * 32, act[k]);
            };
            ClusterCopyRing ring;
            const auto project = [&](int id, spert::Context *ctx, bool overlap, auto wait) {
                const int first = id * tiles / arch::a100_workers, end = (id + 1) * tiles / arch::a100_workers;
                q8_decode_tcm_range(id, ctx, ring, k_q8, act, 128, blocks, raw.floats(),
                                    std::min(first, key_tiles), std::min(end, key_tiles), overlap, false, wait);
                q8_decode_tcm_range(id, ctx, ring, q_q8, act, 512, blocks, query.floats(),
                                    std::max(first - key_tiles, 0), std::max(end - key_tiles, 0), overlap, false, wait);
                asm volatile("" ::: "memory");
            };
            if (worker) {
                worker->run_parallel(blocks, quantize_range);
                project(worker->id, worker->ctx, false, [] { return true; });
                worker->run_single(cache_key);
                return;
            }
            const auto prepare = [&] { quantize_range(0, blocks); };
            ActivationReady ready(prepare);
            const auto dispatch = [&](int id, int, spert::Context *ctx) {
                project(id, ctx, true, [&] { return ready.wait(); });
            };
            auto work = arch::launch_a100(*stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
            if (work.valid()) {
                ready.run();
                if (work.sync() != spert::Status::Ok) throw std::runtime_error("K3 Q8 QSA pair failed");
                cache_key();
                return;
            }
        }
#endif
        const auto act = quantize(x, false, "q8_0_rne_f32");
        const auto store = [](Index, Index, float) {};
        q8_matmul(nullptr, k_q8, 0, act.data(), 1, 128, blocks, raw.floats(), store);
        q8_matmul(nullptr, q_q8, 0, act.data(), 1, 512, blocks, query.floats(), store);
        arch::a100_single(cache_key);
        return;
    }
#ifdef FTT_SPACEMIT_SUPER_WORKERS
    if (rows == 1 && kind == "key" && !worker && !k_q8 && !q_q8 &&
        dense::bf16_decode_pair_rows(key_weight.data, key_weight.panel, key_weight.type,
                                    128, raw.floats(), query_weight.data, query_weight.panel, query_weight.type,
                                    512, query.floats(), x.floats(), 2048)) {
        qsa_cache_key_row<CacheArgs>(raw, inputs, outputs);
        return;
    }
#endif
    matmul({x, key_weight}, {raw}, false, true);
    update();
    matmul({x, query_weight}, {query}, false, true);
}
}
