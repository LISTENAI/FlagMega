#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <functional>

#include "../../ftt.h"
#include "launch.h"
#include "thread_pool.h"
#include "scratch.h"
#include "panels.h"
#include "bf16_kernels.h"
#include "q4_kernels.h"
#include "q8_kernels.h"

#if defined(FTT_RVV)
#include <riscv_vector.h>
#endif

namespace ftt::k3 {
using Index = std::int64_t;
enum class Type { f32, bf16, f16, i32, i64, u8, boolean };
static_assert(static_cast<int>(Type::f32) == 0 && static_cast<int>(Type::bf16) == 1);

struct Tensor {
    Byte *data = nullptr;
    Type type = Type::i64;
    Index immediate = 0;
    int rank = 0;
    bool contiguous = true;
    const Byte *panel = nullptr;
    std::array<Index, 8> shape{};
    std::array<Index, 8> stride{};

    Tensor() = default;

    Tensor(Byte *data_, Type type_, std::initializer_list<Index> shape_,
           std::initializer_list<Index> stride_, const Byte *panel_ = nullptr)
        : data(data_), type(type_), rank(shape_.size()), panel(panel_) {
        if (shape_.size() > shape.size() || shape_.size() != stride_.size()) {
            throw std::invalid_argument("invalid tensor rank");
        }
        std::copy(shape_.begin(), shape_.end(), shape.begin());
        std::copy(stride_.begin(), stride_.end(), stride.begin());
        Index expected = 1;
        for (int axis = rank - 1; axis >= 0; --axis) {
            contiguous &= shape[axis] == 1 || stride[axis] == expected;
            expected *= shape[axis];
        }
    }

    static Tensor scalar(Index value) {
        Tensor result;
        result.immediate = value;
        return result;
    }

    Index size() const {
        return std::accumulate(shape.begin(), shape.begin() + rank, Index{1}, std::multiplies<>());
    }

    bool dense_f32() const { return data && contiguous && type == Type::f32; }
    float *floats() const { return reinterpret_cast<float *>(data); }

    Index width() const { return rank ? shape[rank - 1] : 1; }

    Index offset(Index flat) const {
        if (contiguous) return flat;
        Index result = 0;
        for (int axis = rank - 1; axis >= 0; --axis) {
            result += flat % shape[axis] * stride[axis];
            flat /= shape[axis];
        }
        return result;
    }

    Index broadcast_offset(const Tensor &out, Index flat) const {
        Index result = 0;
        for (int axis = rank - 1; axis >= 0; --axis) {
            const auto extent = out.rank - rank + axis >= 0 ? out.shape[out.rank - rank + axis] : 1;
            if (shape[axis] != 1) result += flat % extent * stride[axis];
            flat /= extent;
        }
        return result;
    }

    Index integer_at(Index offset_) const {
        if (!data) return immediate;
        if (type == Type::i64) return reinterpret_cast<const Index *>(data)[offset_];
        if (type == Type::i32) return reinterpret_cast<const std::int32_t *>(data)[offset_];
        return static_cast<Index>(get_at(offset_));
    }

    float get_at(Index offset_) const {
        if (!data) return float(immediate);
        switch (type) {
        case Type::f32: return reinterpret_cast<const float *>(data)[offset_];
        case Type::bf16: return ftt::to_float(reinterpret_cast<const bfloat16_t *>(data)[offset_]);
        case Type::f16: return arch::load_half(data + 2 * offset_);
        case Type::i32: return float(reinterpret_cast<const std::int32_t *>(data)[offset_]);
        case Type::i64: return float(reinterpret_cast<const Index *>(data)[offset_]);
        default: return float(data[offset_]);
        }
    }

    void set_int_at(Index at, Index value) const {
        if (type == Type::i64) reinterpret_cast<Index *>(data)[at] = value;
        else if (type == Type::i32) reinterpret_cast<std::int32_t *>(data)[at] = value;
        else data[at] = value;
    }

    void set_at(Index at, float value) const {
        if (type == Type::f32) reinterpret_cast<float *>(data)[at] = value;
        else if (type == Type::bf16) reinterpret_cast<bfloat16_t *>(data)[at] = ftt::to_bfloat16(value);
        else if (type == Type::f16) reinterpret_cast<_Float16 *>(data)[at] = static_cast<_Float16>(value);
        else set_int_at(at, static_cast<Index>(value));
    }

    float get(Index i) const { return get_at(offset(i)); }
    void set(Index i, float value) const { set_at(offset(i), value); }
    Index integer(Index i) const { return integer_at(offset(i)); }
    void set_int(Index i, Index value) const { set_int_at(offset(i), value); }
};

using Args = std::initializer_list<Tensor>;

inline const Tensor &arg(Args values, unsigned index) { return values.begin()[index]; }

inline constexpr std::uint64_t compact_readonly_tag = std::uint64_t{1} << 63;
inline constexpr std::uint64_t panel_readonly_tag = std::uint64_t{1} << 62;

inline constexpr std::uint64_t pointer_readonly_tag = std::uint64_t{1} << 61;

inline Tensor readonly_tensor(LaunchContext &context, std::uint64_t offset, Type type,
                              std::initializer_list<Index> shape, std::initializer_list<Index> stride) {
    auto *data = context.readonly_at(offset);
    if (type == Type::f32 && context.readonly_at(offset | compact_readonly_tag)) type = Type::bf16;
    const auto *panel = (type == Type::u8 || type == Type::bf16 || type == Type::f32)
        ? context.readonly_at(offset | panel_readonly_tag) : nullptr;
    return Tensor(data, type, shape, stride, panel);
}

#if defined(FTT_RVV)
inline vfloat32m4_t load_bf16(const std::uint16_t *source, std::size_t vl) {
    const auto half = __riscv_vle16_v_u16m2(source, vl);
    const auto bits = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(half, vl), 16, vl);
    return __riscv_vreinterpret_v_u32m4_f32m4(bits);
}

inline bool vector_float(Type type) {
#if defined(__riscv_zvfh)
    if (type == Type::f16) return true;
#endif
    return type == Type::f32 || type == Type::bf16;
}

inline vfloat32m4_t load_vector(const Tensor &t, Index at, std::size_t vl) {
    if (t.type == Type::bf16) return load_bf16(reinterpret_cast<const std::uint16_t *>(t.data) + at, vl);
#if defined(__riscv_zvfh)
    if (t.type == Type::f16) {
        const auto v = __riscv_vle16_v_f16m2(reinterpret_cast<const _Float16 *>(t.data) + at, vl);
        return __riscv_vfwcvt_f_f_v_f32m4(v, vl);
    }
#endif
    return __riscv_vle32_v_f32m4(t.floats() + at, vl);
}

inline vuint32m4_t bf16_round_bits(vfloat32m4_t value, std::size_t vl) {
    const auto bits = __riscv_vreinterpret_v_f32m4_u32m4(value);
    const auto odd = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits, 16, vl), 1, vl);
    return __riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(bits, 0x7fff, vl), odd, vl);
}

inline vfloat32m4_t bf16_round_vector(vfloat32m4_t value, std::size_t vl) {
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vand_vx_u32m4(bf16_round_bits(value, vl), 0xffff0000, vl));
}

inline void store_vector(const Tensor &t, Index at, vfloat32m4_t value, std::size_t vl) {
    if (t.type == Type::bf16) {
        const auto bits = __riscv_vnsrl_wx_u16m2(bf16_round_bits(value, vl), 16, vl);
        __riscv_vse16_v_u16m2(reinterpret_cast<std::uint16_t *>(t.data) + at, bits, vl);
        return;
    }
#if defined(__riscv_zvfh)
    if (t.type == Type::f16) {
        const auto bits = __riscv_vfncvt_f_f_w_f16m2(value, vl);
        __riscv_vse16_v_f16m2(reinterpret_cast<_Float16 *>(t.data) + at, bits, vl);
        return;
    }
#endif
    __riscv_vse32_v_f32m4(t.floats() + at, value, vl);
}

#endif

inline constexpr Index streaming_threshold = 262144;
inline constexpr Index prefill_rows = 32;

template<class Fn>
inline void decode_for(Index work, Fn fn) {
    if (!arch::parallel_for_a100(0, work, fn)) arch::parallel_for_x100(0, work, fn);
}

template<class Fn>
inline void row_ranges(Index rows, Index size, Fn fn, Index threshold = 8192, Index tokens = prefill_rows) {
    if (tokens < prefill_rows && size > threshold) {
        decode_for(rows, fn);
    } else if (size >= streaming_threshold) {
        arch::parallel_for_all_16(rows, fn);
    } else if (size <= threshold) {
        arch::a100_single([&] {
            for (Index row = 0; row < rows; ++row) fn(row);
        });
    } else {
        arch::parallel_for_x100(0, rows, fn);
    }
}

template <class Fn>
inline void element_ranges(Index n, Fn fn) {
    if (n <= 8192) {
        arch::a100_single([&] {
            for (Index i = 0; i < n; ++i) fn(i);
        });
    } else {
        arch::parallel_for((n + 2047) / 2048, [&](Index tile) {
            for (Index i = tile * 2048; i < std::min(n, (tile + 1) * 2048); ++i) fn(i);
        });
    }
}

template<bool Streaming = true, class Fn>
inline void contiguous_ranges(Index size, Fn fn, Index threshold = 8192, Index tokens = prefill_rows) {
    const Index tile = tokens < prefill_rows ? 1024 : 2048;
    if (size <= threshold) {
        arch::a100_single([&] { fn(0, size); });
        return;
    }
    const Index tiles = (size + tile - 1) / tile;
    const auto run_tile = [&](Index i) { fn(i * tile, std::min(size, (i + 1) * tile)); };
    if constexpr (Streaming) row_ranges(tiles, size, run_tile, threshold, tokens);
    else arch::parallel_for(tiles, run_tile);
}

template <bool Streaming = true, class Fn>
[[gnu::noinline]] inline void unary(Args inputs, Args outputs, Fn fn) {
    const auto &input = *inputs.begin();
    const auto &out = *outputs.begin();
    if (input.dense_f32() && out.dense_f32()) {
        const auto *x = input.floats();
        auto *y = out.floats();
        contiguous_ranges<Streaming>(out.size(), [&](Index begin, Index end) {
            for (Index i = begin; i < end; ++i) y[i] = fn(x[i]);
        });
        return;
    }
    element_ranges(out.size(), [&](Index i) { out.set(i, fn(input.get(i))); });
}

#ifndef FLAGMEGA_K3_DECODE_SMALL_OP_THRESHOLD
#define FLAGMEGA_K3_DECODE_SMALL_OP_THRESHOLD 8192
#endif
inline constexpr Index decode_small_op_threshold = FLAGMEGA_K3_DECODE_SMALL_OP_THRESHOLD;

template <class Fn>
[[gnu::noinline]] inline void binary(Args inputs, Args outputs, Fn fn) {
    const auto &left = arg(inputs, 0);
    const auto &right = arg(inputs, 1);
    const auto &out = *outputs.begin();
    const bool left_dense = left.dense_f32() && left.size() == out.size() && left.rank <= out.rank;
    const bool right_dense = right.dense_f32() && right.size() == out.size() && right.rank <= out.rank;
    if (left_dense && right_dense && out.dense_f32() &&
        std::equal(left.shape.begin(), left.shape.begin() + left.rank, out.shape.begin() + out.rank - left.rank) &&
        std::equal(right.shape.begin(), right.shape.begin() + right.rank, out.shape.begin() + out.rank - right.rank)) {
        const auto *x = left.floats(), *y = right.floats();
        auto *z = out.floats();
        contiguous_ranges(out.size(), [&](Index begin, Index end) {
#if defined(FTT_RVV)
            for (Index i = begin; i < end;) {
                const auto vl = __riscv_vsetvl_e32m4(end - i);
                const auto a = __riscv_vle32_v_f32m4(x + i, vl), b = __riscv_vle32_v_f32m4(y + i, vl);
                if constexpr (std::is_same_v<Fn, std::plus<float>>) {
                    __riscv_vse32_v_f32m4(z + i, __riscv_vfadd_vv_f32m4(a, b, vl), vl);
                } else {
                    __riscv_vse32_v_f32m4(z + i, __riscv_vfmul_vv_f32m4(a, b, vl), vl);
                }
                i += vl;
            }
#else
            for (Index i = begin; i < end; ++i) z[i] = fn(x[i], y[i]);
#endif
        }, out.shape[0] < prefill_rows ? 2048 : decode_small_op_threshold, out.shape[0]);
        return;
    }
    const auto row_operand = [&](const Tensor &input) {
        return input.width() == 1 || (input.rank && input.stride[input.rank - 1] == 1 &&
                                      input.width() == out.width());
    };
#if defined(FTT_RVV)
    const bool floating_rows = vector_float(left.type) && vector_float(right.type) &&
        vector_float(out.type) && out.contiguous;
#else
    const bool floating_rows = left.dense_f32() && right.dense_f32() && out.dense_f32();
#endif
    if (floating_rows && row_operand(left) && row_operand(right)) {
        const Index width = out.width(), size = out.size();
        const bool scalar_left = left.width() == 1, scalar_right = right.width() == 1;
        const Index tile = out.shape[0] < prefill_rows ? 512 : width;
        const Index tiles = (width + tile - 1) / tile;
        row_ranges(size / width * tiles, size, [&](Index item) {
            const Index start = item / tiles * width;
            const Index first = item % tiles * tile, end = std::min(first + tile, width);
            const Index x = left.broadcast_offset(out, start), y = right.broadcast_offset(out, start);
#if defined(FTT_RVV)
            for (Index col = first; col < end;) {
                const auto vl = __riscv_vsetvl_e32m4(end - col);
                const auto a = scalar_left ? __riscv_vfmv_v_f_f32m4(left.get_at(x), vl) : load_vector(left, x + col, vl);
                const auto b = scalar_right ? __riscv_vfmv_v_f_f32m4(right.get_at(y), vl) : load_vector(right, y + col, vl);
                if constexpr (std::is_same_v<Fn, std::plus<float>>) {
                    store_vector(out, start + col, __riscv_vfadd_vv_f32m4(a, b, vl), vl);
                } else {
                    store_vector(out, start + col, __riscv_vfmul_vv_f32m4(a, b, vl), vl);
                }
                col += vl;
            }
#else
            for (Index col = first; col < end; ++col) {
                out.floats()[start + col] = fn(left.get_at(x + (scalar_left ? 0 : col)),
                                               right.get_at(y + (scalar_right ? 0 : col)));
            }
#endif
        }, out.shape[0] < prefill_rows ? 2048 : decode_small_op_threshold, out.shape[0]);
        return;
    }
    element_ranges(out.size(), [&](Index i) {
        out.set(i, fn(left.get_at(left.broadcast_offset(out, i)), right.get_at(right.broadcast_offset(out, i))));
    });
}

[[gnu::noinline]] inline void add(Args inputs, Args outputs) { binary(inputs, outputs, std::plus<float>{}); }
[[gnu::noinline]] inline void mul(Args inputs, Args outputs) { binary(inputs, outputs, std::multiplies<float>{}); }
#if defined(FTT_RVV)
// Evaluate exp(-magnitude) for magnitudes in [0, 87].
inline vfloat32m4_t exp_negative_rvv(vfloat32m4_t magnitude, std::size_t vl) {
    const auto log2 = __riscv_vfmul_vf_f32m4(magnitude, 1.4426950408889634f, vl);
    const auto whole = __riscv_vfcvt_rtz_x_f_v_i32m4(__riscv_vfadd_vf_f32m4(log2, .5f, vl), vl);
    const auto n = __riscv_vfcvt_f_x_v_f32m4(whole, vl);
    const auto t = __riscv_vfmacc_vf_f32m4(__riscv_vfneg_v_f32m4(magnitude, vl), .6931471805599453f, n, vl);
    const auto exponent = __riscv_vsll_vx_i32m4(__riscv_vrsub_vx_i32m4(whole, 127, vl), 23, vl);
    // Relative-error minimax for exp(t) on [-ln(2)/2, ln(2)/2].
    auto polynomial = __riscv_vfmv_v_f_f32m4(.04145860672f, vl);
    for (const float coefficient : {.16790907085f, .50004357100f, .99996340275f, .99999928474f}) {
        polynomial = __riscv_vfmadd_vv_f32m4(polynomial, t, __riscv_vfmv_v_f_f32m4(coefficient, vl), vl);
    }
    return __riscv_vfmul_vv_f32m4(polynomial, __riscv_vreinterpret_v_i32m4_f32m4(exponent), vl);
}

inline vfloat32m4_t sigmoid_rvv(vfloat32m4_t x, std::size_t vl) {
    const auto magnitude = __riscv_vfmin_vf_f32m4(__riscv_vfabs_v_f32m4(x, vl), 87.f, vl);
    const auto exp = exp_negative_rvv(magnitude, vl);
    const auto denom = __riscv_vfadd_vf_f32m4(exp, 1.f, vl);
    const auto estimate = __riscv_vfrec7_v_f32m4(denom, vl);
    const auto correction = __riscv_vfnmsac_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.f, vl), denom, estimate, vl);
    const auto refined = __riscv_vfmul_vv_f32m4(estimate, correction, vl);
    const auto residual = __riscv_vfnmsac_vv_f32m4(__riscv_vfmv_v_f_f32m4(1.f, vl), denom, refined, vl);
    const auto inv = __riscv_vfmacc_vv_f32m4(refined, refined, residual, vl);
    const auto signed_result = __riscv_vmerge_vvm_f32m4(
        inv, __riscv_vfmul_vv_f32m4(exp, inv, vl), __riscv_vmflt_vf_f32m4_b8(x, 0.f, vl), vl);
    return __riscv_vmerge_vvm_f32m4(signed_result, x, __riscv_vmfne_vv_f32m4_b8(x, x, vl), vl);
}
#endif

template<bool Silu>
inline void sigmoid_range(const float *source, float *target, Index count, const float *gate = nullptr) {
#if defined(FTT_RVV)
    for (Index i = 0; i < count;) {
        const auto vl = __riscv_vsetvl_e32m4(count - i);
        const auto x = __riscv_vle32_v_f32m4(source + i, vl);
        auto y = sigmoid_rvv(x, vl);
        if constexpr (Silu) y = __riscv_vfmul_vv_f32m4(x, y, vl);
        if (gate) y = __riscv_vfmul_vv_f32m4(y, __riscv_vle32_v_f32m4(gate + i, vl), vl);
        __riscv_vse32_v_f32m4(target + i, y, vl);
        i += vl;
    }
#else
    for (Index i = 0; i < count; ++i) {
        const float y = Silu ? ftt::silu(source[i]) : ftt::sigmoid(source[i]);
        target[i] = gate ? y * gate[i] : y;
    }
#endif
}

template<bool Silu>
inline void sigmoid_tensor(Args inputs, Args outputs) {
    const auto &x = *inputs.begin(), &out = *outputs.begin();
    if (x.dense_f32() && out.dense_f32()) {
        contiguous_ranges(out.size(), [&](Index begin, Index end) {
            sigmoid_range<Silu>(x.floats() + begin, out.floats() + begin, end - begin);
        }, 2048, out.shape[0]);
    } else {
        unary(inputs, outputs, [](float value) { return Silu ? ftt::silu(value) : ftt::sigmoid(value); });
    }
}

[[gnu::noinline]] inline void sigmoid(Args inputs, Args outputs) { sigmoid_tensor<false>(inputs, outputs); }
[[gnu::noinline]] inline void silu(Args inputs, Args outputs) { sigmoid_tensor<true>(inputs, outputs); }
inline float ple_activation(float value) {
    return ftt::sigmoid(value == 0 ? value : std::copysign(std::sqrt(std::max(std::abs(value), 1e-6f)), value));
}
[[gnu::noinline]] inline void ple_gate(Args inputs, Args outputs) {
    unary<false>(inputs, outputs, ple_activation);
}

inline void fill_f32(float *target, Index count, float value) {
#if defined(FTT_RVV)
    if (!count) return;
    const auto full = __riscv_vsetvl_e32m8(count);
    const auto v = __riscv_vfmv_v_f_f32m8(value, full);
    for (Index i = 0; i < count; i += full) {
        const auto vl = std::min<Index>(full, count - i);
        __riscv_vse32_v_f32m8(target + i, v, vl);
    }
#else
    std::fill_n(target, count, value);
#endif
}

[[gnu::noinline]] inline void broadcast(Args inputs, Args outputs) {
    const auto &source = *inputs.begin();
    const auto &out = *outputs.begin();
    if (source.dense_f32() && out.dense_f32() && source.shape == out.shape) {
        arch::a100_single([&] {
            if (source.data != out.data) std::memmove(out.data, source.data, out.size() * sizeof(float));
        });
        return;
    }
    if (source.size() == 1 && out.dense_f32()) {
        const float value = source.get(0);
        contiguous_ranges(out.size(), [&](Index begin, Index end) {
            fill_f32(out.floats() + begin, end - begin, value);
        });
        return;
    }
    if (source.dense_f32() && out.dense_f32() && source.rank <= out.rank) {
        Index span = 1;
        for (int axis = source.rank - 1, dest = out.rank - 1; axis >= 0; --axis, --dest) {
            if (source.shape[axis] != out.shape[dest]) break;
            span *= out.shape[dest];
        }
        if (source.width() == 1 && out.width() > 1) {
            const Index width = out.width(), size = out.size();
            row_ranges(size / width, size, [&](Index row) {
                const Index at = row * width;
                fill_f32(out.floats() + at, width, source.floats()[source.broadcast_offset(out, at)]);
            });
            return;
        }
        if (span > 1) {
            row_ranges(out.size() / span, out.size(), [&](Index row) {
                const Index start = row * span;
                std::memmove(out.floats() + start, source.floats() + source.broadcast_offset(out, start),
                             span * sizeof(float));
            });
            return;
        }
    }
    element_ranges(out.size(), [&](Index i) { out.set(i, source.get_at(source.broadcast_offset(out, i))); });
}

[[gnu::noinline]] inline void concat(Args inputs, Args outputs, int axis) {
    const auto &out = *outputs.begin();
    if (axis < 0) axis += out.rank;
    Index inner = 1;
    for (int i = axis + 1; i < out.rank; ++i) inner *= out.shape[i];
    const Index width = out.shape[axis] * inner;
    Index begin = 0;
    for (const auto &input : inputs) {
        const Index count = input.shape[axis] * inner;
        if (!count) continue;
        if (input.dense_f32() && out.dense_f32()) {
            row_ranges(input.size() / count, input.size(), [&](Index row) {
                std::memmove(out.floats() + row * width + begin, input.floats() + row * count, count * sizeof(float));
            });
        } else {
            element_ranges(input.size(), [&](Index i) { out.set(i / count * width + begin + i % count, input.get(i)); });
        }
        begin += count;
    }
}

[[gnu::noinline]] inline void slice(Args inputs, Args outputs, std::initializer_list<int> axes,
                  std::initializer_list<int> starts, std::initializer_list<int> steps) {
    const auto &input = *inputs.begin();
    const auto &out = *outputs.begin();
    auto strides = input.stride;
    Index begin = 0;
    for (unsigned i = 0; i < axes.size(); ++i) {
        int axis = axes.begin()[i];
        if (axis < 0) axis += input.rank;
        Index start = starts.begin()[i];
        if (start < 0) start += input.shape[axis];
        begin += start * strides[axis];
        strides[axis] *= steps.begin()[i];
    }
    if (input.dense_f32() && out.dense_f32() && out.size()) {
        Index span = 1;
        int axis = out.rank - 1;
        for (; axis >= 0; --axis) {
            if (out.shape[axis] > 1 && strides[axis] != span) break;
            span *= out.shape[axis];
        }
        if (span > 1) {
            row_ranges(out.size() / span, out.size(), [&](Index row) {
                const Index destination = row * span;
                Index position = begin;
                for (int i = axis; i >= 0; --i) {
                    position += row % out.shape[i] * strides[i];
                    row /= out.shape[i];
                }
                std::memmove(out.floats() + destination, input.floats() + position, span * sizeof(float));
            });
            return;
        }
    }
    element_ranges(out.size(), [&](Index i) {
        Index position = begin, flat = i;
        for (int axis = out.rank - 1; axis >= 0; --axis) {
            position += flat % out.shape[axis] * strides[axis];
            flat /= out.shape[axis];
        }
        out.set(i, input.get_at(position));
    });
}

template<bool CrossCluster = false>
inline std::pair<float, float> reduce_f32(const float *source, Index width, bool squares, bool mean) {
#if defined(FTT_RVV)
    if (!width) return {};
    // Both K3 clusters support 16 lanes at LMUL=4. Fix the lane grouping
    // and final sum order for reductions that can run on either cluster.
    const auto available = __riscv_vsetvlmax_e32m4();
    const auto lanes = std::min<std::size_t>(width, CrossCluster ? std::min<std::size_t>(16, available) : available);
    auto sum = __riscv_vfmv_v_f_f32m4(0.f, lanes), first = sum;
    for (Index j = 0; j < width; j += lanes) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, width - j));
        const auto v = __riscv_vle32_v_f32m4(source + j, vl);
        if (mean) first = __riscv_vfadd_vv_f32m4_tu(first, first, v, vl);
        if (squares) sum = __riscv_vfmacc_vv_f32m4_tu(sum, v, v, vl);
        else sum = __riscv_vfadd_vv_f32m4_tu(sum, sum, v, vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    if constexpr (CrossCluster) {
        return {__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sum, zero, lanes)),
                mean ? __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(first, zero, lanes)) : 0.f};
    }
    return {__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, lanes)),
            mean ? __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(first, zero, lanes)) : 0.f};
#else
    float sum = 0, first = 0;
    for (Index j = 0; j < width; ++j) {
        const float v = source[j];
        sum += squares ? v * v : v;
        if (mean) first += v;
    }
    return {sum, first};
#endif
}

inline void read_floats(const Tensor &input, Index at, float *destination, Index count) {
    if (input.type == Type::f32) {
        std::copy_n(input.floats() + at, count, destination);
        return;
    }
#if defined(FTT_RVV)
    if (input.type == Type::bf16) {
        const auto *source = reinterpret_cast<const std::uint16_t *>(input.data) + at;
        for (Index i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - i);
            __riscv_vse32_v_f32m4(destination + i, load_bf16(source + i, vl), vl);
            i += vl;
        }
        return;
    }
#if defined(__riscv_zvfh)
    if (input.type == Type::f16) {
        const auto *source = reinterpret_cast<const _Float16 *>(input.data) + at;
        for (Index i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - i);
            const auto half = __riscv_vle16_v_f16m2(source + i, vl);
            __riscv_vse32_v_f32m4(destination + i, __riscv_vfwcvt_f_f_v_f32m4(half, vl), vl);
            i += vl;
        }
        return;
    }
#endif
#endif
    for (Index i = 0; i < count; ++i) destination[i] = input.get_at(at + i);
}

[[gnu::noinline]] inline void reduce(Args inputs, Args outputs, int axis, bool squares, bool mean) {
    const auto &input = *inputs.begin();
    const auto &out = *outputs.begin();
    if (axis < 0) axis += input.rank;
    Index inner = 1;
    for (int i = axis + 1; i < input.rank; ++i) inner *= input.shape[i];
    const Index width = input.shape[axis];
    const Index groups = input.size() / width;
    const bool dense = input.dense_f32() && inner == 1;
    if (inner > 1 && input.dense_f32() && out.dense_f32() && !squares && !mean) {
        constexpr Index tile = 256;
        const Index tiles = (inner + tile - 1) / tile;
        row_ranges(groups / inner * tiles, input.size(), [&](Index task) {
            const Index outer = task / tiles, col = task % tiles * tile;
            const Index count = std::min(tile, inner - col);
            const auto *source = input.floats() + outer * width * inner + col;
            auto *target = out.floats() + outer * inner + col;
#if defined(FTT_RVV)
            for (Index j = 0; j < count;) {
                const auto vl = __riscv_vsetvl_e32m4(count - j);
                auto sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
                for (Index i = 0; i < width; ++i) {
                    sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(source + i * inner + j, vl), vl);
                }
                __riscv_vse32_v_f32m4(target + j, sum, vl);
                j += vl;
            }
#else
            float sum[tile]{};
            for (Index i = 0; i < width; ++i)
                for (Index j = 0; j < count; ++j) sum[j] += source[i * inner + j];
            std::copy_n(sum, count, target);
#endif
        }, input.shape[0] < prefill_rows ? 2048 : 16384, input.shape[0]);
        return;
    }
    row_ranges(groups, input.size(), [&](Index i) {
        float sum = 0, first = 0;
        const Index start = i / inner * width * inner + i % inner;
        if (dense) {
            const auto totals = reduce_f32<true>(input.floats() + start, width, squares, mean);
            sum = totals.first;
            first = totals.second;
        } else {
            for (Index j = 0; j < width; ++j) {
                const float value = input.get(start + j * inner);
                sum += squares ? value * value : value;
                if (mean) first += value;
            }
        }
        if (out.dense_f32()) {
            if (mean) out.floats()[i] = first;
            out.floats()[i + (mean ? groups : 0)] = sum;
        } else {
            if (mean) out.set(i, first);
            out.set(i + (mean ? groups : 0), sum);
        }
    }, 8192, input.shape[0]);
}

[[gnu::noinline]] inline void reduce_sum(Args inputs, Args outputs, std::initializer_list<int> axes) {
    if (axes.size() != 1) throw std::invalid_argument("reduce_sum requires a single axis");
    reduce(inputs, outputs, *axes.begin(), false, false);
}

[[gnu::noinline]] inline void norm_stats(Args inputs, Args outputs, int axis, bool use_mean) {
    reduce(inputs, outputs, axis, true, use_mean);
}

[[gnu::noinline]] inline void norm_apply(Args inputs, Args outputs, int axis, float epsilon, bool use_mean) {
    const auto &x = arg(inputs, 0), &stats = arg(inputs, 1), &scale = arg(inputs, 2);
    const auto &out = *outputs.begin();
    if (axis != -1 && axis != x.rank - 1) throw std::invalid_argument("norm_apply axis");
    const auto width = x.width();
    const bool has_bias = inputs.size() > 3;
    const auto float_weight = [](const Tensor &t) {
        return t.contiguous && (t.type == Type::f32 || t.type == Type::bf16);
    };
    const bool dense = x.dense_f32() && out.dense_f32() && float_weight(scale) &&
                       (!has_bias || float_weight(arg(inputs, 3)));
    const Index size = x.size(), groups = size / width;
    const auto stat = [&](Index i) { return stats.dense_f32() ? stats.floats()[i] : stats.get(i); };
    row_ranges(groups, size, [&](Index row) {
        const float mean = use_mean ? stat(row) / width : 0;
        const float variance = stat(row + (use_mean ? groups : 0)) / width - mean * mean;
        const float inverse = 1 / std::sqrt(std::max(variance, 0.0f) + epsilon);
        if (dense) {
            const float *source = x.floats() + row * width;
            const Tensor *bias = has_bias ? &arg(inputs, 3) : nullptr;
            float *target = out.floats() + row * width;
#if defined(FTT_RVV)
            for (Index col = 0; col < width;) {
                const auto vl = __riscv_vsetvl_e32m4(width - col);
                auto v = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(source + col, vl), mean, vl);
                v = __riscv_vfmul_vf_f32m4(v, inverse, vl);
                const auto load = [&](const Tensor &t) {
                    if (t.type == Type::bf16) return load_bf16(reinterpret_cast<const std::uint16_t *>(t.data) + col, vl);
                    return __riscv_vle32_v_f32m4(t.floats() + col, vl);
                };
                v = __riscv_vfmul_vv_f32m4(v, load(scale), vl);
                if (bias) v = __riscv_vfadd_vv_f32m4(v, load(*bias), vl);
                __riscv_vse32_v_f32m4(target + col, v, vl);
                col += vl;
            }
#else
            for (Index col = 0; col < width; ++col) {
                target[col] = (source[col] - mean) * inverse * scale.get_at(col) + (bias ? bias->get_at(col) : 0);
            }
#endif
            return;
        }
        for (Index col = 0; col < width; ++col) {
            const float bias = inputs.size() > 3 ? arg(inputs, 3).get(col) : 0;
            out.set(row * width + col, (x.get(row * width + col) - mean) * inverse * scale.get(col) + bias);
        }
    }, decode_small_op_threshold);
}

template<bool BF16>
inline void dense_matmul(const Tensor &a, const Tensor &b, const Tensor &out, bool transposed) {
    const Index width = a.width(), cols = out.width(), rows = out.shape[0];
    using Weight = std::conditional_t<BF16, std::uint16_t, float>;
    const auto *weights = reinterpret_cast<const Weight *>(b.data);
    if constexpr (BF16) {
        if (transposed && rows < 32 && dense::hc_shape(width, cols) &&
            !(b.panel && (reinterpret_cast<std::uintptr_t>(b.panel) & 1))) {
            for (Index r = 0; r < rows; ++r)
                dense::bf16_decode_rows<false>(weights, a.floats() + r * width, out.floats() + r * cols,
                                               int(width), int(cols));
            return;
        }
    }
    if (transposed && b.panel)
        return dense::linear(dense::DensePanel<Weight>{reinterpret_cast<const Weight *>(b.panel),
                                                     int(width), int(cols)}, a.floats(), out.floats(), int(rows));
    if constexpr (!BF16) {
        if (transposed && cols == 1)
            return dense::f32_gate(a.floats(), weights, out.floats(), int(rows), int(width));
        if (transposed && rows <= 4 && width >= 64) {
            arch::parallel_for((cols + 3) / 4, [&](Index tile) {
                const Index col = tile * 4, lanes = std::min<Index>(4, cols - col);
                for (Index row = 0; row < rows; ++row) {
                    const float *x = a.floats() + row * width;
                    float *y = out.floats() + row * cols + col;
#if defined(FTT_RVV)
                    const auto vlmax = std::min<std::size_t>(width, __riscv_vsetvlmax_e32m4());
                    auto s0 = __riscv_vfmv_v_f_f32m4(0.f, vlmax);
                    auto s1 = s0, s2 = s0, s3 = s0;
                    const float *w0 = weights + col * width;
                    const float *w1 = lanes > 1 ? w0 + width : w0;
                    const float *w2 = lanes > 2 ? w0 + 2 * width : w0;
                    const float *w3 = lanes > 3 ? w0 + 3 * width : w0;
                    for (Index k = 0; k < width; k += vlmax) {
                        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(vlmax, width - k));
                        const auto xv = __riscv_vle32_v_f32m4(x + k, vl);
                        s0 = __riscv_vfmacc_vv_f32m4_tu(s0, xv, __riscv_vle32_v_f32m4(w0 + k, vl), vl);
                        if (lanes > 1) s1 = __riscv_vfmacc_vv_f32m4_tu(s1, xv, __riscv_vle32_v_f32m4(w1 + k, vl), vl);
                        if (lanes > 2) s2 = __riscv_vfmacc_vv_f32m4_tu(s2, xv, __riscv_vle32_v_f32m4(w2 + k, vl), vl);
                        if (lanes > 3) s3 = __riscv_vfmacc_vv_f32m4_tu(s3, xv, __riscv_vle32_v_f32m4(w3 + k, vl), vl);
                    }
                    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
                    y[0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(s0, zero, vlmax));
                    if (lanes > 1) y[1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(s1, zero, vlmax));
                    if (lanes > 2) y[2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(s2, zero, vlmax));
                    if (lanes > 3) y[3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(s3, zero, vlmax));
#else
                    for (Index n = 0; n < lanes; ++n) {
                        const float *wn = weights + (col + n) * width;
                        float sum = 0.f;
                        for (Index k = 0; k < width; ++k) sum += x[k] * wn[k];
                        y[n] = sum;
                    }
#endif
                }
            });
            return;
        }
    }
    arch::parallel_for((cols + panel_n - 1) / panel_n, [&](Index tile) {
        const Index col = tile * panel_n, lanes = std::min<Index>(panel_n, cols - col);
        for (Index row = 0; row < rows; row += tile_m) {
            const Index count = std::min<Index>(tile_m, rows - row);
#if defined(FTT_RVV)
            for (Index n = 0; n < lanes;) {
                const auto vl = __riscv_vsetvl_e32m2(lanes - n);
                auto r0 = __riscv_vfmv_v_f_f32m2(0.f, vl), r1 = r0, r2 = r0, r3 = r0;
                const auto *x = a.floats() + row * width;
                for (Index k = 0; k < width; ++k) {
                    const Index start = transposed ? (col + n) * width + k : k * cols + col + n;
                    const Index step = transposed ? width : 1;
                    vfloat32m2_t w;
                    if constexpr (BF16) {
                        const auto bits = __riscv_vlse16_v_u16m1(weights + start, step * sizeof(Weight), vl);
                        w = __riscv_vreinterpret_v_u32m2_f32m2(
                            __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(bits, vl), 16, vl));
                    } else {
                        w = transposed ? __riscv_vlse32_v_f32m2(weights + start, step * sizeof(Weight), vl)
                                       : __riscv_vle32_v_f32m2(weights + start, vl);
                    }
                    r0 = __riscv_vfmacc_vf_f32m2(r0, x[k], w, vl);
                    if (count > 1) r1 = __riscv_vfmacc_vf_f32m2(r1, x[width + k], w, vl);
                    if (count > 2) r2 = __riscv_vfmacc_vf_f32m2(r2, x[2 * width + k], w, vl);
                    if (count > 3) r3 = __riscv_vfmacc_vf_f32m2(r3, x[3 * width + k], w, vl);
                }
                float *y = out.floats() + row * cols + col + n;
                __riscv_vse32_v_f32m2(y, r0, vl);
                if (count > 1) __riscv_vse32_v_f32m2(y + cols, r1, vl);
                if (count > 2) __riscv_vse32_v_f32m2(y + 2 * cols, r2, vl);
                if (count > 3) __riscv_vse32_v_f32m2(y + 3 * cols, r3, vl);
                n += vl;
            }
#else
            float result[tile_m][panel_n]{};
            for (Index k = 0; k < width; ++k) {
                const Index start = transposed ? col * width + k : k * cols + col;
                const Index step = transposed ? width : 1;
                for (Index n = 0; n < lanes; ++n) {
                    float w;
                    if constexpr (BF16) {
                        const auto bits = weights[start + n * step];
                        w = std::bit_cast<float>(std::uint32_t(bits) << 16);
                    } else {
                        w = weights[start + n * step];
                    }
                    for (Index m = 0; m < count; ++m) {
                        result[m][n] += a.floats()[(row + m) * width + k] * w;
                    }
                }
            }
            for (Index m = 0; m < count; ++m) {
                std::copy_n(result[m], lanes, out.floats() + (row + m) * cols + col);
            }
#endif
        }
    });
}

inline std::span<ActivationBlock> quantize(const Tensor &x, bool q4, std::string_view mode,
                                           std::size_t team_slot);

[[gnu::noinline]] inline void matmul(Args inputs, Args outputs, bool transpose_a, bool transpose_b) {
    const auto &a = arg(inputs, 0), &b = arg(inputs, 1), &out = *outputs.begin();
    if (a.rank != 2 || b.rank != 2) throw std::invalid_argument("matmul expects matrices");
    const Index width = a.shape[transpose_a ? 0 : 1], cols = out.width();
    const auto *q8 = (b.type == Type::bf16 || b.type == Type::f32) ? unwrap_dense_q8_panel(b.panel) : nullptr;
    const bool bf16_prefill = out.shape[0] > 1 && b.type == Type::bf16 &&
                              (reinterpret_cast<std::uintptr_t>(b.panel) & 3) == 3;
    if (q8 && !bf16_prefill && transpose_b && !transpose_a && width > 0 && width % 32 == 0) {
        const auto act = quantize(a, false, "q8_0_rne_f32", 0);
        q8_matmul(nullptr, q8, 0, act.data(), out.shape[0], cols, width / 32,
                  out.dense_f32() ? out.floats() : nullptr,
                  [&](Index row, Index col, float value) { out.set(row * cols + col, value); });
        return;
    }
    if ((!q8 || bf16_prefill) && !transpose_a && a.dense_f32() && b.contiguous && out.dense_f32()) {
        if (b.type == Type::f32) return dense_matmul<false>(a, b, out, transpose_b);
        if (b.type == Type::bf16) return dense_matmul<true>(a, b, out, transpose_b);
    }
    arch::parallel_for(cols, [&](Index col) {
        for (Index row = 0; row < out.shape[0]; ++row) {
            float sum = 0;
            for (Index k = 0; k < width; ++k) {
                const Index ai = transpose_a ? k * a.stride[0] + row * a.stride[1]
                                             : row * a.stride[0] + k * a.stride[1];
                const Index bi = transpose_b ? col * b.stride[0] + k * b.stride[1]
                                             : k * b.stride[0] + col * b.stride[1];
                sum += a.get_at(ai) * b.get_at(bi);
            }
            out.set(row * cols + col, sum);
        }
    });
}

inline void empty_operator() {}

[[gnu::noinline]] inline void hc_projection(Args inputs, Args outputs) {
    auto x = arg(inputs, 0), w = arg(inputs, 1), out = *outputs.begin();
    const Index width = x.width(), cols = out.width(), rows = x.size() / width;
    if (!x.contiguous || !w.contiguous || !out.contiguous ||
        w.size() != cols * width || w.width() != width || out.size() != rows * cols) {
        throw std::invalid_argument("unsupported fused HC projection layout");
    }
    x = Tensor(x.data, x.type, {rows, width}, {width, 1});
    w = Tensor(w.data, w.type, {cols, width}, {width, 1}, w.panel);
    out = Tensor(out.data, out.type, {rows, cols}, {cols, 1});
    matmul({x, w}, {out}, false, true);
}

inline std::span<float> activations(const Tensor &a, Index rows, Index width, std::string_view mode) {
    thread_local Scratch<float> storage;
    auto values = storage.get(rows * width);
    for (Index row = 0; row < rows; ++row) {
        for (Index col = 0; col < width; ++col) values[row * width + col] = a.get(row * width + col);
    }
    if (mode.empty()) return values;
    if (mode == "q8_1_rne_hp") {
        if (width % 256) throw std::invalid_argument("Q4_K activations require complete super-blocks");
        for (Index i = 0; i < rows * width; i += 256) {
            std::array<float, 8> scales{};
            float mean = 0;
            for (Index group = 0; group < 8; ++group) {
                float peak = 0;
                for (Index j = 0; j < 32; ++j) peak = std::max(peak, std::abs(values[i + group * 32 + j]));
                scales[group] = peak / 127;
                mean += scales[group];
            }
            mean /= 8;
            const float inverse_mean = mean > 0 ? 1 / mean : 0;
            for (Index group = 0; group < 8; ++group) {
                const float scale = scales[group] > 0 ? 1 / scales[group] : 0;
                const float relative = float(static_cast<_Float16>(scales[group] * inverse_mean));
                const float reconstructed = relative * float(static_cast<_Float16>(mean));
                for (Index j = 0; j < 32; ++j) {
                    auto &value = values[i + group * 32 + j];
                    value = std::nearbyint(value * scale) * reconstructed;
                }
            }
        }
        return values;
    }
    if (mode != "ggml_q8_1" && mode != "ggml_q8_1_fp32") throw std::invalid_argument("unsupported activation encoding");
    for (Index i = 0; i < rows * width; i += 32) {
        float max_abs = 0;
        for (int j = 0; j < 32; ++j) max_abs = std::max(max_abs, std::abs(values[i + j]));
        const float d = max_abs / 127;
        const float inverse = d ? 1 / d : 0;
        const float scale = mode == "ggml_q8_1_fp32" ? d : float(static_cast<_Float16>(d));
        for (int j = 0; j < 32; ++j) values[i + j] = std::round(values[i + j] * inverse) * scale;
    }
    return values;
}

using quantized::GGML;

template <class Fn>
inline void with_encoding(std::string_view encoding, Fn fn) {
    if (encoding == "Q4_K") fn.template operator()<GGML::Q4_K>();
    else if (encoding == "Q8_0") fn.template operator()<GGML::Q8_0>();
    else if (encoding == "Q6_K") fn.template operator()<GGML::Q6_K>();
    else if (encoding == "Q5_K") fn.template operator()<GGML::Q5_K>();
    else if (encoding == "IQ4_NL") fn.template operator()<GGML::IQ4_NL>();
    else if (encoding == "Q4_0") fn.template operator()<GGML::Q4_0>();
    else throw std::invalid_argument("unsupported GGML weight encoding");
}

inline float dot(const float *a, const float *b, Index count) {
#if defined(FTT_RVV)
    if (!count) return 0.f;
    const auto lanes = std::min<std::size_t>(count, __riscv_vsetvlmax_e32m4());
    auto sum = __riscv_vfmv_v_f_f32m4(0.f, lanes);
    for (Index i = 0; i < count; i += lanes) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(lanes, count - i));
        sum = __riscv_vfmacc_vv_f32m4_tu(sum, __riscv_vle32_v_f32m4(a + i, vl),
                                            __riscv_vle32_v_f32m4(b + i, vl), vl);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, lanes));
#else
    float sum = 0;
    for (Index i = 0; i < count; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void scale_add(float *y, const float *x, float scale, Index width) {
#if defined(FTT_RVV)
    for (Index j = 0; j < width;) {
        const auto vl = __riscv_vsetvl_e32m4(width - j);
        const auto product = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(x + j, vl), scale, vl);
        const auto yv = __riscv_vle32_v_f32m4(y + j, vl);
        __riscv_vse32_v_f32m4(y + j, __riscv_vfadd_vv_f32m4(yv, product, vl), vl);
        j += vl;
    }
#else
    for (Index j = 0; j < width; ++j) y[j] += x[j] * scale;
#endif
}

#if defined(FTT_RVV)
inline void quantize_q8_rvv(vfloat32m8_t values, ActivationBlock &out, std::size_t vl,
                             bool round_away = false, bool block_half = false) {
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    const auto peak = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(values, vl), zero, vl);
    const float scale = __riscv_vfmv_f_s_f32m1_f32(peak) / 127;
    const auto scaled = __riscv_vfmul_vf_f32m8(values, scale ? 1 / scale : 0, vl);
    const auto q = round_away ? __riscv_vfcvt_x_f_v_i32m8_rm(scaled, __RISCV_FRM_RMM, vl)
                              : __riscv_vfcvt_x_f_v_i32m8_rm(scaled, __RISCV_FRM_RNE, vl);
    const auto halves = __riscv_vnsra_wx_i16m4(q, 0, vl);
    __riscv_vse8_v_i8m2(out.qs, __riscv_vnsra_wx_i8m2(halves, 0, vl), vl);
    out.scale = block_half ? float(static_cast<_Float16>(scale)) : scale;
    out.sum = 0;
}

inline void quantize_q8_rvv(const float *source, ActivationBlock &out, std::size_t vl,
                             bool round_away = false, bool block_half = false) {
    quantize_q8_rvv(__riscv_vle32_v_f32m8(source, vl), out, vl, round_away, block_half);
}

inline void quantize_q4_hp_rvv(const float *source, ActivationBlock *blocks, std::size_t vl,
                                  ActivationBlock *q8 = nullptr) {
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    float mean = 0.f;
    for (Index g = 0; g < 8; ++g) {
        const auto values = __riscv_vle32_v_f32m8(source + g * 32, vl);
        const auto peak = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(values, vl), zero, vl);
        auto &block = blocks[g];
        block.scale = __riscv_vfmv_f_s_f32m1_f32(peak) / 127;
        mean += block.scale;
        const auto scaled = __riscv_vfmul_vf_f32m8(values, block.scale ? 1 / block.scale : 0, vl);
        const auto q = __riscv_vfcvt_x_f_v_i32m8_rm(scaled, __RISCV_FRM_RNE, vl);
        const auto sum = __riscv_vredsum_vs_i32m8_i32m1(q, __riscv_vmv_v_x_i32m1(0, 1), vl);
        block.sum = __riscv_vmv_x_s_i32m1_i32(sum);
        const auto halves = __riscv_vnsra_wx_i16m4(q, 0, vl);
        __riscv_vse8_v_i8m2(block.qs, __riscv_vnsra_wx_i8m2(halves, 0, vl), vl);
        if (q8) {
            q8[g] = block;
            q8[g].sum = 0;
        }
    }
    mean /= 8;
    const float inverse_mean = mean ? 1 / mean : 0;
    const float half_mean = float(static_cast<_Float16>(mean));
    for (Index g = 0; g < 8; ++g) {
        blocks[g].scale = float(static_cast<_Float16>(blocks[g].scale * inverse_mean)) * half_mean;
    }
}
#endif

inline void quantize_into(const Tensor &x, bool q4, std::string_view mode,
                          std::span<ActivationBlock> blocks) {
    const bool relative_half = mode == "q8_1_rne_hp";
    const bool block_half = mode == "ggml_q8_1";
    const bool round_away = block_half || mode == "ggml_q8_1_fp32";
    const Index width = x.width(), group = relative_half ? 8 : 1;
    if (width % (group * 32)) throw std::invalid_argument("incomplete activation block");
    auto *worker = arch::a100_team();
    const bool fast = x.dense_f32();
#if defined(FTT_RVV)
    const auto q8_vl = fast && !q4 && !relative_half && x.size() == width ? __riscv_vsetvl_e32m8(32) : 0;
    const auto q4_vl = fast && q4 && relative_half ? __riscv_vsetvl_e32m8(32) : 0;
#endif
    const auto quantize_tile = [&](Index tile) {
#if defined(FTT_RVV)
        if (q8_vl == 32) {
            quantize_q8_rvv(x.floats() + tile * 32, blocks[tile], q8_vl, round_away, block_half);
            return;
        }
        if (q4_vl == 32) {
            quantize_q4_hp_rvv(x.floats() + tile * 256, blocks.data() + tile * 8, q4_vl);
            return;
        }
#endif
        float scales[8];
        float mean = 0;
        for (Index g = 0; g < group; ++g) {
            float peak = 0;
            const Index start = (tile * group + g) * 32;
#if defined(FTT_RVV)
            if (fast) {
                const auto *row = x.floats() + start;
                auto maximum = __riscv_vfmv_v_f_f32m1(0.f, 1);
                for (int k = 0; k < 32;) {
                    const auto vl = __riscv_vsetvl_e32m4(32 - k);
                    const auto v = __riscv_vle32_v_f32m4(row + k, vl);
                    maximum = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), maximum, vl);
                    k += vl;
                }
                peak = __riscv_vfmv_f_s_f32m1_f32(maximum);
            } else
#endif
            {
                for (int k = 0; k < 32; ++k) {
                    const float value = fast ? x.floats()[start + k] : x.get(start + k);
                    peak = std::max(peak, std::abs(value));
                }
            }
            scales[g] = peak / 127;
            if (relative_half) mean += scales[g];
        }
        mean /= group;
        const float inverse_mean = mean ? 1 / mean : 0;
        for (Index g = 0; g < group; ++g) {
            auto &out = blocks[tile * group + g];
            const float inv = scales[g] ? 1 / scales[g] : 0;
            out.scale = scales[g];
            if (relative_half) {
                out.scale = float(static_cast<_Float16>(scales[g] * inverse_mean)) *
                            float(static_cast<_Float16>(mean));
            } else if (block_half) {
                out.scale = float(static_cast<_Float16>(scales[g]));
            }
            out.sum = 0;
            const Index start = (tile * group + g) * 32;
#if defined(FTT_RVV)
            if (fast) {
                auto sum = __riscv_vmv_v_x_i32m1(0, 1);
                for (int k = 0; k < 32;) {
                    const auto vl = __riscv_vsetvl_e32m4(32 - k);
                    const auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(x.floats() + start + k, vl), inv, vl);
                    const auto q = round_away ? __riscv_vfcvt_x_f_v_i32m4_rm(v, __RISCV_FRM_RMM, vl)
                                              : __riscv_vfcvt_x_f_v_i32m4_rm(v, __RISCV_FRM_RNE, vl);
                    if (q4) sum = __riscv_vredsum_vs_i32m4_i32m1(q, sum, vl);
                    const auto halves = __riscv_vnsra_wx_i16m2(q, 0, vl);
                    __riscv_vse8_v_i8m1(out.qs + k, __riscv_vnsra_wx_i8m1(halves, 0, vl), vl);
                    k += vl;
                }
                out.sum = __riscv_vmv_x_s_i32m1_i32(sum);
                continue;
            }
#endif
            for (int k = 0; k < 32; ++k) {
                const float value = fast ? x.floats()[start + k] : x.get(start + k);
                const float scaled = value * inv;
                const int q = int(round_away ? std::round(scaled) : std::nearbyint(scaled));
                out.qs[k] = static_cast<std::int8_t>(q);
                if (q4) out.sum += q;
            }
        }
    };
    const Index tiles = blocks.size() / group;
    if (worker && width < 1024) {
        worker->run_single([&] {
            for (Index tile = 0; tile < tiles; ++tile) quantize_tile(tile);
        });
    } else if (worker) {
        arch::parallel_for(tiles, quantize_tile);
#if defined(FTT_RVV)
    } else if (q8_vl == 32) {
        static const bool parallel_decode = [] {
            const char *setting = std::getenv("FLAGMEGA_K3_Q8_QUANTIZE_X100");
            return !setting || std::string_view(setting) != "0";
        }();
        if (parallel_decode && width >= 4096) arch::parallel_for_x100(0, tiles, quantize_tile);
        else for (Index tile = 0; tile < tiles; ++tile) quantize_tile(tile);
#endif
    } else if (tiles >= 512) {
        arch::parallel_for_all_16(tiles, quantize_tile);
    } else if (x.size() / width < 4 || (q4 && tiles <= 16)) {
        for (Index tile = 0; tile < tiles; ++tile) quantize_tile(tile);
    } else {
        arch::parallel_for(tiles, quantize_tile);
    }
}

inline std::span<ActivationBlock> quantize(const Tensor &x, bool q4, std::string_view mode,
                                           std::size_t team_slot = 0) {
    thread_local Scratch<ActivationBlock> storage;
    auto *worker = arch::a100_team();
    const auto blocks = worker ? worker->team->shared_scratch<ActivationBlock>(x.size() / 32, team_slot)
                               : storage.get(x.size() / 32);
    quantize_into(x, q4, mode, blocks);
    return blocks;
}

inline Q4Bank q4_bank(const Tensor &w) {
    return {w.data, reinterpret_cast<const Q4PanelV2 *>(w.panel),
            w.rank == 3 ? w.stride[0] : 0, w.stride[w.rank - 2]};
}

inline bool q4_projection_mode(std::string_view encoding, std::string_view mode, Index width) {
    return encoding == "Q4_K" && width % 256 == 0 &&
           (mode.empty() || mode == "ggml_q8_1" || mode == "ggml_q8_1_fp32" || mode == "q8_1_rne_hp");
}

inline void q4_matmul(const Tensor &a, const Tensor &w, const Tensor &out, std::string_view mode) {
    const Index cols = w.shape[0], width = a.width(), rows = a.size() / width;
    const auto activation = quantize(a, true, mode);
    const Index expert = 0;
    const auto group = [&](Index) { return rows; };
    const auto row = [](Index, Index index) { return index; };
    q4_project<1>({q4_bank(w)}, activation.data(), width / 256, cols, rows,
                  std::span(&expert, 1), group, row,
                  [&](Index, Index r, Index col, Index lanes, const float *value, const float *) {
        const Index start = r * cols + col;
        if (out.dense_f32()) std::copy_n(value, lanes, out.floats() + start);
        else for (Index n = 0; n < lanes; ++n) out.set(start + n, value[n]);
    });
}

[[gnu::noinline]] inline void quantized_matmul(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &a = arg(inputs, 0), &w = arg(inputs, 1), &out = *outputs.begin();
    const Index cols = w.shape[0], width = a.width(), rows = a.size() / width;
    if (encoding == "Q8_0" && width % 32 == 0 &&
        (mode.empty() || mode == "q8_0_rne_f32" || mode == "ggml_q8_1" || mode == "ggml_q8_1_fp32")) {
        if (rows == 1 && w.panel && out.dense_f32() && !arch::a100_team()) {
            if (width >= 4096 && mode == "q8_0_rne_f32" && a.dense_f32()) {
                q8_matmul_f32_a100_quant(reinterpret_cast<const Q8PanelV2 *>(w.panel),
                                         a.floats(), cols, width / 32, out.floats());
                return;
            }
            thread_local Scratch<ActivationBlock> storage;
            const auto activation = storage.get(a.size() / 32);
            q8_matmul(w.data, reinterpret_cast<const Q8PanelV2 *>(w.panel), w.stride[0], activation.data(),
                      rows, cols, width / 32, out.floats(),
                      [&](Index row, Index col, float value) { out.set(row * cols + col, value); },
                      [&] { quantize_into(a, false, mode, activation); });
            return;
        }
        const auto activation = quantize(a, false, mode);
        q8_matmul(w.data, reinterpret_cast<const Q8PanelV2 *>(w.panel), w.stride[0], activation.data(),
                  rows, cols, width / 32, out.dense_f32() ? out.floats() : nullptr,
                  [&](Index row, Index col, float value) { out.set(row * cols + col, value); });
        return;
    }
    if (q4_projection_mode(encoding, mode, width)) {
        q4_matmul(a, w, out, mode);
        return;
    }
    const auto activation = activations(a, rows, width, mode);
    with_encoding(encoding, [&]<GGML Encoding> {
        arch::parallel_for(cols, [&](Index col) {
            thread_local Scratch<float> storage;
            auto weight = storage.get(width);
            quantized::decode_row<Encoding>(w.data + col * w.stride[0], weight.data(), width);
            for (Index row = 0; row < rows; ++row) {
                out.set(row * cols + col, dot(activation.data() + row * width, weight.data(), width));
            }
        });
    });
}

template<class Store>
inline bool project_q8_pair(Args inputs, std::string_view encoding, std::string_view mode, Store store) {
    const auto &x = arg(inputs, 0), &first = arg(inputs, 1), &second = arg(inputs, 3);
    const Index width = x.width(), rows = x.size() / width, cols = first.shape[0];
    if (rows >= prefill_rows || encoding != "Q8_0" || mode != "q8_0_rne_f32" ||
        !first.panel || !second.panel || width % 32 || cols % q8_panel_n || cols != second.shape[0]) return false;
    const Index blocks = width / 32;
    const auto a = quantize(x, false, mode);
    const auto *w0 = reinterpret_cast<const Q8PanelV2 *>(first.panel);
    const auto *w1 = reinterpret_cast<const Q8PanelV2 *>(second.panel);
    for (Index row = 0; row < rows; ++row) {
        if (!q8_project_pair_row(w0, w1, a.data() + row * blocks, blocks, cols / q8_panel_n,
                [&](Index col, const float *y0, const float *y1) { store(row * cols + col, y0, y1); })) return false;
    }
    return true;
}

[[gnu::noinline]] inline void quantized_matmul_pair(Args inputs, Args outputs, std::string_view encoding,
                                                   std::string_view mode) {
    const auto &x = arg(inputs, 0), &first = arg(outputs, 0), &second = arg(outputs, 1);
    if (first.dense_f32() && second.dense_f32() && project_q8_pair(inputs, encoding, mode,
            [&](Index at, const float *y0, const float *y1) {
                std::copy_n(y0, q8_panel_n, first.floats() + at);
                std::copy_n(y1, q8_panel_n, second.floats() + at);
            })) return;
    quantized_matmul({x, arg(inputs, 1), arg(inputs, 2)}, {first}, encoding, mode);
    quantized_matmul({x, arg(inputs, 3), arg(inputs, 4)}, {second}, encoding, mode);
}

inline Scratch<float> &q8_pair_value_storage() {
    thread_local Scratch<float> storage;
    return storage;
}

[[gnu::noinline]] inline void quantized_matmul_pair_staged(Args inputs, Args outputs, std::string_view encoding,
                                                          std::string_view mode) {
    const auto &x = arg(inputs, 0), &first = arg(outputs, 0);
    const Index rows = x.size() / x.width(), cols = arg(inputs, 3).shape[0];
    if (rows >= prefill_rows) {
        quantized_matmul({x, arg(inputs, 1), arg(inputs, 2)}, {first}, encoding, mode);
        return;
    }
    auto *worker = arch::a100_team();
    auto value = worker ? worker->team->shared_scratch<float>(rows * cols, 2)
                        : q8_pair_value_storage().get(rows * cols);
    const Tensor second(reinterpret_cast<Byte *>(value.data()), Type::f32, {rows, cols}, {cols, 1});
    quantized_matmul_pair(inputs, {first, second}, encoding, mode);
}

[[gnu::noinline]] inline void quantized_matmul_pair_finish(Args inputs, Args outputs, std::string_view encoding,
                                                          std::string_view mode) {
    const auto &x = arg(inputs, 0), &out = arg(outputs, 0);
    const Index rows = x.size() / x.width();
    if (rows >= prefill_rows) quantized_matmul(inputs, outputs, encoding, mode);
    else if (auto *worker = arch::a100_team()) {
        auto value = worker->team->shared_scratch<float>(out.size(), 2);
        worker->run_single([&] { std::copy_n(value.data(), out.size(), out.floats()); });
    } else {
        std::copy_n(q8_pair_value_storage().get(out.size()).data(), out.size(), out.floats());
    }
}

[[gnu::noinline]] inline void embedding(Args inputs, Args outputs, std::string_view encoding) {
    const auto &ids = arg(inputs, 0), &weight = arg(inputs, 1), &out = *outputs.begin();
    const Index width = out.size() / ids.size();
    arch::parallel_for(ids.size(), [&](Index row) {
        const auto id = ids.integer(row);
        if (encoding.empty()) {
            if (weight.contiguous && out.dense_f32()) {
                read_floats(weight, id * width, out.floats() + row * width, width);
            } else {
                for (Index col = 0; col < width; ++col) out.set(row * width + col, weight.get(id * width + col));
            }
        } else {
            with_encoding(encoding, [&]<GGML Encoding> {
                thread_local Scratch<float> storage;
                auto decoded = storage.get(width);
                quantized::decode_row<Encoding>(weight.data + id * weight.stride[0], decoded.data(), width);
                if (out.dense_f32()) std::copy_n(decoded.data(), width, out.floats() + row * width);
                else for (Index col = 0; col < width; ++col) out.set(row * width + col, decoded[col]);
            });
        }
    });
}

inline Index argmax_f32(const float *values, Index count) {
    Index best = 0;
    float maximum = values[0];
#if defined(FTT_RVV)
    for (Index i = 0; i < count;) {
        const auto vl = __riscv_vsetvl_e32m4(count - i);
        const auto v = __riscv_vle32_v_f32m4(values + i, vl);
        const auto seed = __riscv_vfmv_v_f_f32m1(maximum, 1);
        const float peak = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(v, seed, vl));
        if (peak > maximum) {
            maximum = peak;
            best = i + __riscv_vfirst_m_b8(__riscv_vmfeq_vf_f32m4_b8(v, peak, vl), vl);
        }
        i += vl;
    }
#else
    for (Index i = 1; i < count; ++i) {
        if (values[i] > maximum) {
            maximum = values[i];
            best = i;
        }
    }
#endif
    return best;
}

[[gnu::noinline]] inline void greedy(Args inputs, Args outputs) {
    const auto &logits = *inputs.begin(), &out = *outputs.begin();
    if (out.size() == 1 && logits.dense_f32() && logits.width() >= 8192 &&
        !std::isnan(logits.floats()[0])) {
        constexpr Index partitions = 16;
        const Index width = logits.width();
        const auto *values = logits.floats();
        Index local_candidates[partitions];
        auto *worker = arch::a100_team();
        auto candidates = worker ? worker->team->shared_scratch<Index>(partitions)
                                 : std::span<Index>(local_candidates);
        arch::parallel_for_x100(0, partitions, [&](Index part) {
            const Index begin = part * width / partitions, end = (part + 1) * width / partitions;
            // Seed each partition with the first non-NaN to preserve greedy's
            // original comparison semantics across partition boundaries.
            Index first = begin;
            while (first + 1 < end && std::isnan(values[first])) ++first;
            candidates[part] = first + argmax_f32(values + first, end - first);
        });
        arch::a100_single([&] {
            Index best = 0;
            for (Index candidate : candidates) if (values[candidate] > values[best]) best = candidate;
            out.set_int(0, best);
        });
        return;
    }
    arch::parallel_for(out.size(), [&](Index row) {
        if (logits.dense_f32() && logits.width()) {
            const auto *begin = logits.floats() + row * logits.width();
            out.set_int(row, argmax_f32(begin, logits.width()));
            return;
        }
        Index best = 0;
        for (Index col = 1; col < logits.width(); ++col) {
            if (logits.get(row * logits.width() + col) > logits.get(row * logits.width() + best)) best = col;
        }
        out.set_int(row, best);
    });
}

using RouteScore = std::pair<float, Index>;

inline bool route_before(RouteScore left, RouteScore right) {
    return left.first == right.first ? left.second < right.second : left.first > right.first;
}

inline RouteScore route_insert(RouteScore *first, RouteScore *end, RouteScore score) {
    const auto dropped = end[-1];
    auto *pos = end - 1;
    for (; pos != first && route_before(score, pos[-1]); --pos) *pos = pos[-1];
    *pos = score;
    return dropped;
}

template<bool Top8 = false>
inline void route_row(const Tensor &x, const Tensor &weights, const Tensor &ids, Index row,
                      int k, float scaling, std::string_view scoring, bool normalize) {
    thread_local Scratch<RouteScore> storage;
    auto scores = storage.get(x.width());
    const auto *source = x.dense_f32() ? x.floats() + row * x.width() : nullptr;
    const auto at = [&](Index i) { return source ? source[i] : x.get(row * x.width() + i); };
    const bool softmax = scoring == "softmax";
    float maximum = -std::numeric_limits<float>::infinity();
    if (softmax) for (Index i = 0; i < x.width(); ++i) maximum = std::max(maximum, at(i));
    const auto select = [&](Index count) {
        if constexpr (Top8) {
            auto *begin = scores.data(), *end = begin + count;
            std::sort(begin, end, route_before);
            for (Index i = count; i < x.width(); ++i) {
                // Later indices lose score ties to the existing prefix.
                if (scores[i].first > end[-1].first) scores[i] = route_insert(begin, end, scores[i]);
            }
        } else {
            std::partial_sort(scores.begin(), scores.begin() + count, scores.end(), route_before);
        }
    };
    const auto scalar_scores = [&] {
        for (Index i = 0; i < x.width(); ++i) {
            const float value = at(i);
            scores[i] = {softmax ? std::exp(value - maximum) : ftt::sigmoid(value), i};
        }
    };
#if defined(FTT_RVV)
    if (source && (!softmax || std::isfinite(maximum))) {
        thread_local Scratch<float> score_storage;
        auto values = score_storage.get(x.width());
        if (softmax) {
            for (Index i = 0; i < x.width();) {
                const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(128, x.width() - i));
                const auto logits = __riscv_vle32_v_f32m4(source + i, vl);
                const auto magnitude = __riscv_vfrsub_vf_f32m4(logits, maximum, vl);
                const auto scores = exp_negative_rvv(__riscv_vfmin_vf_f32m4(magnitude, 87.f, vl), vl);
                const auto finite = __riscv_vmfle_vf_f32m4_b8(magnitude, 87.f, vl);
                __riscv_vse32_v_f32m4(values.data() + i, __riscv_vmerge_vvm_f32m4(
                    __riscv_vfmv_v_f_f32m4(0.f, vl), scores, finite, vl), vl);
                i += vl;
            }
        } else {
            sigmoid_range<false>(source, values.data(), x.width());
        }
        for (Index i = 0; i < x.width(); ++i) scores[i] = {values[i], i};
        const Index inspected = std::min<Index>(x.width(), k + 1);
        select(inspected);
        // Re-evaluate ambiguous ranks, including the top-k cutoff, with
        // scalar scores. Distinct logits can round to the same score.
        bool ambiguous = false;
        const float margin = softmax ? 6e-6f : 2e-6f;
        for (Index i = 1; i < inspected; ++i) {
            if (!(scores[i - 1].first - scores[i].first > margin)) {
                ambiguous = true;
                break;
            }
        }
        if (ambiguous) {
            scalar_scores();
            select(k);
        } else {
            for (Index i = 0; i < k; ++i) {
                const float logit = source[scores[i].second];
                scores[i].first = softmax ? std::exp(logit - maximum) : ftt::sigmoid(logit);
            }
        }
    } else
#endif
    {
        scalar_scores();
        select(k);
    }
    float sum = 0;
    if (normalize || scoring == "softmax") {
        for (Index i = 0; i < (normalize ? k : x.width()); ++i) sum += scores[i].first;
    } else {
        sum = 1;
    }
    for (Index i = 0; i < k; ++i) {
        weights.set(row * k + i, scaling * scores[i].first / sum);
        ids.set_int(row * k + i, scores[i].second);
    }
}

[[gnu::noinline]] inline void routing(Args inputs, Args outputs, int k, float scaling, std::string_view scoring, bool normalize) {
    const auto &x = arg(inputs, 0), &weights = arg(outputs, 0), &ids = arg(outputs, 1);
    const Index rows = x.size() / x.width();
    const auto route = [&](Index row) { route_row(x, weights, ids, row, k, scaling, scoring, normalize); };
    if (arch::a100_team()) {
        arch::a100_single([&] {
            for (Index row = 0; row < rows; ++row) route(row);
        });
    } else if (rows < prefill_rows) {
        for (Index row = 0; row < rows; ++row) route(row);
    } else {
        arch::parallel_for(rows, route);
    }
}

struct ExpertRows {
    std::span<Index> offsets, routes, active;

    ExpertRows(const Tensor &ids, Index expert_count) {
        thread_local Scratch<Index> storage;
        auto memory = storage.get(3 * expert_count + 1 + ids.size());
        offsets = memory.first(expert_count + 1);
        auto cursor = memory.subspan(expert_count + 1, expert_count);
        active = memory.subspan(2 * expert_count + 1, expert_count);
        routes = memory.last(ids.size());
        std::fill(offsets.begin(), offsets.end(), 0);
        for (Index i = 0; i < ids.size(); ++i) {
            const auto expert = ids.integer(i);
            if (expert < 0 || expert >= expert_count) throw std::out_of_range("expert ID");
            ++offsets[expert + 1];
        }
        Index count = 0;
        for (Index expert = 0; expert < expert_count; ++expert) {
            if (offsets[expert + 1]) active[count++] = expert;
            offsets[expert + 1] += offsets[expert];
            cursor[expert] = offsets[expert];
        }
        active = active.first(count);
        for (Index i = 0; i < ids.size(); ++i) routes[cursor[ids.integer(i)]++] = i;
    }

    std::span<const Index> rows(Index expert) const {
        return routes.subspan(offsets[expert], offsets[expert + 1] - offsets[expert]);
    }
};

// A single projection with the same routing and activation contract as gate/up.
inline void q4_k_routed(const Tensor &x, const Tensor &ids, const Tensor &weight, const Tensor &out) {
    const Index cols = out.width(), k = ids.width();
    const ExpertRows experts(ids, weight.shape[0]);
    const auto activation = quantize(x, true, "q8_1_rne_hp");
    q4_project<1>({q4_bank(weight)}, activation.data(), x.width() / 256, cols, ids.size() / k,
                  experts.active, [&](Index e) { return experts.rows(e).size(); },
                  [&](Index e, Index r) { return experts.rows(e)[r] / k; },
                  [&](Index e, Index r, Index col, Index lanes, const float *value, const float *) {
        const Index offset = experts.rows(e)[r] * cols + col;
        if (out.dense_f32()) std::copy_n(value, lanes, out.floats() + offset);
        else for (Index n = 0; n < lanes; ++n) out.set(offset + n, value[n]);
    });
}

inline void q4_routed_gate_up(const Tensor &x, const Tensor &ids, const Tensor &gate, const Tensor &up,
                              const Tensor &out, std::string_view mode, const ExpertRows &experts) {
    const Index width = x.width(), inner = out.width(), k = ids.width();
    const auto activation = quantize(x, true, mode);
    q4_project<2>({q4_bank(gate), q4_bank(up)}, activation.data(), width / 256, inner, ids.size() / k,
                  experts.active, [&](Index e) { return experts.rows(e).size(); },
                  [&](Index e, Index r) { return experts.rows(e)[r] / k; },
                  [&](Index e, Index r, Index col, Index lanes, const float *g, const float *u) {
        const Index offset = experts.rows(e)[r] * inner + col;
        if (out.dense_f32()) sigmoid_range<true>(g, out.floats() + offset, lanes, u);
        else for (Index n = 0; n < lanes; ++n) out.set(offset + n, ftt::silu(g[n]) * u[n]);
    });
}

[[gnu::noinline]] inline void routed_gate_up(Args inputs, Args outputs, std::string_view encoding,
                                             std::string_view mode) {
    const auto &x = arg(inputs, 0), &ids = arg(inputs, 1), &gate = arg(inputs, 2), &up = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = x.width(), inner = out.width(), k = ids.width();
    const ExpertRows experts(ids, gate.shape[0]);
    if (q4_projection_mode(encoding, mode, width)) {
        q4_routed_gate_up(x, ids, gate, up, out, mode, experts);
        return;
    }
    const auto activation = activations(x, ids.size() / k, width, mode);
    with_encoding(encoding, [&]<GGML Encoding> {
        arch::parallel_for_dynamic(Index(experts.active.size()) * inner, [&](Index i) {
            const auto expert = experts.active[i / inner];
            const Index channel = i % inner;
            thread_local Scratch<float> storage;
            auto decoded = storage.get(2 * width);
            float *g = decoded.data(), *u = g + width;
            quantized::decode_row<Encoding>(gate.data + expert * gate.stride[0] + channel * gate.stride[1], g, width);
            quantized::decode_row<Encoding>(up.data + expert * up.stride[0] + channel * up.stride[1], u, width);
            for (const auto route : experts.rows(expert)) {
                const auto *a = activation.data() + route / k * width;
                out.set(route * inner + channel, ftt::silu(dot(a, g, width)) * dot(a, u, width));
            }
        });
    });
}

inline void reduce_routed_down(std::span<const float> partial, const Tensor &routes, const Tensor &out,
                               Index tokens, Index k) {
    const Index cols = out.width();
    const Index tiles = (cols + 255) / 256;
    const auto reduce_tile = [&](Index task) {
        const Index token = task / tiles, col = task % tiles * 256;
        const Index lanes = std::min<Index>(cols - col, 256), base = token * cols + col;
#if defined(FTT_RVV)
        if (out.dense_f32() && k >= 1 && k <= 8) {
            float weights[8];
            for (Index slot = 0; slot < k; ++slot) {
                const Index route = token * k + slot;
                weights[slot] = routes.dense_f32() ? routes.floats()[route] : routes.get(route);
            }
            for (Index j = 0; j < lanes;) {
                const auto vl = __riscv_vsetvl_e32m8(lanes - j);
                auto sum = __riscv_vfmv_v_f_f32m8(0.f, vl);
                for (Index slot = 0; slot < k; ++slot) {
                    const auto *source = partial.data() + (token * k + slot) * cols + col + j;
                    const auto value = __riscv_vle32_v_f32m8(source, vl);
                    const auto weighted = __riscv_vfmul_vf_f32m8(value, weights[slot], vl);
                    sum = __riscv_vfadd_vv_f32m8(sum, weighted, vl);
                }
                __riscv_vse32_v_f32m8(out.floats() + base + j, sum, vl);
                j += vl;
            }
            return;
        }
#endif
        float values[256]{};
        for (Index slot = 0; slot < k; ++slot) {
            const Index route = token * k + slot;
            const float weight = routes.dense_f32() ? routes.floats()[route] : routes.get(route);
            scale_add(values, partial.data() + route * cols + col, weight, lanes);
        }
        if (out.dense_f32()) std::copy_n(values, lanes, out.floats() + base);
        else for (Index n = 0; n < lanes; ++n) out.set(base + n, values[n]);
    };
    if (arch::a100_team()) {
        decode_for(tokens * tiles, reduce_tile);
    } else if (tokens == 1) {
        for (Index tile = 0; tile < tiles; ++tile) reduce_tile(tile);
    } else if (tokens >= 32) {
        arch::parallel_for_all_16(tokens * tiles, reduce_tile);
    } else {
        arch::parallel_for(tokens * tiles, reduce_tile);
    }
}

inline void q4_routed_down(const Tensor &x, const Tensor &ids, const Tensor &weight, const Tensor &routes,
                           const Tensor &out, std::string_view mode, const ExpertRows &experts) {
    const Index width = x.width(), k = ids.width(), cols = out.width();
    const auto activation = quantize(x, true, mode);
    if (ids.size() == routed_q4::routes && k == routed_q4::routes &&
        width == routed_q4::inner && cols == routed_q4::columns && out.dense_f32()) {
        std::array<Index, routed_q4::routes> expert_ids;
        std::array<float, routed_q4::routes> scores;
        for (Index slot = 0; slot < k; ++slot) {
            expert_ids[slot] = ids.integer(slot);
            scores[slot] = routes.get(slot);
        }
        q4_down_colmajor_tcm(q4_bank(weight), activation.data(), expert_ids, scores, out.floats());
        return;
    }
    // Experts own disjoint route slots. Reduce in routing order after
    // dispatch so repeated IDs and concurrent experts need no atomics.
    thread_local Scratch<float> storage;
    auto *worker = arch::a100_team();
    const auto partial = worker ? worker->team->shared_scratch<float>(ids.size() * cols, 1)
                                : storage.get(ids.size() * cols);
    const Index tokens = ids.size() / k;
    q4_project<1>({q4_bank(weight)}, activation.data(), width / 256, cols, tokens,
                  experts.active, [&](Index e) { return experts.rows(e).size(); },
                  [&](Index e, Index r) { return experts.rows(e)[r]; },
                  [&](Index e, Index r, Index col, Index lanes, const float *value, const float *) {
        const Index route = experts.rows(e)[r];
        std::copy_n(value, lanes, partial.data() + route * cols + col);
    });
    reduce_routed_down(partial, routes, out, tokens, k);
}

[[gnu::noinline]] inline void routed_down(Args inputs, Args outputs, std::string_view encoding,
                                          std::string_view mode) {
    const auto &x = arg(inputs, 0), &ids = arg(inputs, 1), &weight = arg(inputs, 2), &routes = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = x.width(), k = ids.width(), cols = out.width();
    const ExpertRows experts(ids, weight.shape[0]);
    if (q4_projection_mode(encoding, mode, width)) {
        q4_routed_down(x, ids, weight, routes, out, mode, experts);
        return;
    }
    const auto activation = activations(x, ids.size(), width, mode);
    with_encoding(encoding, [&]<GGML Encoding> {
        arch::parallel_for_dynamic(cols, [&](Index col) {
            thread_local Scratch<float> storage;
            auto memory = storage.get(width + ids.size());
            auto partial = memory.subspan(width);
            for (const auto expert : experts.active) {
                const Index offset = expert * weight.stride[0] + col * weight.stride[1];
                quantized::decode_row<Encoding>(weight.data + offset, memory.data(), width);
                for (const auto route : experts.rows(expert)) {
                    partial[route] = dot(activation.data() + route * width, memory.data(), width) * routes.get(route);
                }
            }
            for (Index start = 0; start < ids.size(); start += k) {
                float sum = 0;
                for (Index route = 0; route < k; ++route) sum += partial[start + route];
                out.set(start / k * cols + col, sum);
            }
        });
    });
}
}

namespace ftt::k3 {
// recurrent.h supplies the preferred non-template overload when super workers
// are available. Dependent arguments defer lookup of the recurrent kernels.
template<class RecurrentArgs = Args>
inline void gdn_conv_recurrent_out(Args inputs, Args outputs, int taps, std::string_view conv_order,
                                   int key_heads, int value_heads, int kd, int vd, float qk_epsilon,
                                   float epsilon, std::string_view value_order, std::string_view output_gate,
                                   std::string_view norm_mode, bool preprojected) {
    const auto &x = arg(inputs, 0), &conv_next = arg(outputs, 0), &rec_next = arg(outputs, 1);
    const Index qkv_width = x.width(), value_width = value_heads * vd, rows = x.size() / qkv_width;
    const Index qkv_size = rows * qkv_width;
    thread_local Scratch<float> storage;
    const auto count = qkv_size + rows * value_width;
    auto *worker = arch::a100_team();
    const auto memory = worker ? worker->team->shared_scratch<float>(count, 2) : storage.get(count);
    const Tensor qkv(reinterpret_cast<Byte *>(memory.data()), Type::f32, {rows, qkv_width}, {qkv_width, 1});
    const Tensor value(reinterpret_cast<Byte *>(memory.data() + qkv_size), Type::f32,
                       {rows, value_width}, {value_width, 1});
    gdn_convolution(RecurrentArgs{x, arg(inputs, 1), arg(inputs, 2), arg(inputs, 3)},
                    RecurrentArgs{qkv, conv_next, arg(inputs, 2)}, taps, conv_order);
    gdn_recurrent(RecurrentArgs{arg(inputs, 4), arg(inputs, 5), qkv, arg(inputs, 6), arg(inputs, 7), arg(inputs, 8),
                                arg(inputs, 9), arg(inputs, 10), arg(inputs, 11), arg(inputs, 12)},
                  RecurrentArgs{value, conv_next, rec_next}, key_heads, value_heads, kd, vd, qk_epsilon, epsilon,
                  value_order, output_gate, norm_mode, preprojected);
    quantized_matmul({value, arg(inputs, 13)}, {arg(outputs, 2)},
                     "Q8_0", "q8_0_rne_f32");
}
}

#include "fused_kernels.h"
