// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The steps between two projections of a prefill chunk, one pass over a token's row. Each reproduces the separate
// steps bit for bit: sums add in the same order and products that were stored are rounded before they are added.
#pragma once

#include "../ftt.h"

namespace ftt::token_rows {

// A product rounded to FP32 before its use: the compiler may not join it with a following sum or FP16 conversion.
FTT_DEVICE_INLINE float rounded_product(float a, float b) {
    float product = a * b;
#if defined(__AMDGCN__)
    __asm__("" : "+v"(product));
#endif
    return product;
}

// 256 threads, one token; a warp takes kHeads / 8 heads. A lane holds columns lane + 32 k, so a value and its
// rotation partner 32 columns away meet in one thread. projection holds (query, gate) head pairs.
template <int kHeads, int kWidth>
FTT_DEVICE_INLINE void query_norm_rope(const float *__restrict__ projection, const float *__restrict__ scale,
                                       const float *__restrict__ cosine, const float *__restrict__ sine, float epsilon,
                                       float *__restrict__ result) {
    constexpr int kRuns = kWidth / 32;
    const int warp = (int)threadIdx.x / 32, lane = (int)threadIdx.x % 32;
    for (int head = warp; head < kHeads; head += 8) {
        float value[kRuns], sum = 0.0f;
        FTT_UNROLL
        for (int k = 0; k < kRuns; ++k) {
            value[k] = projection[head * 2 * kWidth + k * 32 + lane];
            sum = __builtin_fmaf(value[k], value[k], sum);
        }
        sum = ftt::arch::warp_reduce_sum(sum);
        const float inverse = ftt::rsqrt(ftt::max(sum / (float)kWidth, 0.0f) + epsilon);
        FTT_UNROLL
        for (int k = 0; k < kRuns; ++k) value[k] = (value[k] * inverse) * scale[k * 32 + lane];
        const float low = value[0], high = value[1];
        // The fused form that the compiler makes of rope/decode on this target; keep decode and prefill equal.
        value[0] = __builtin_fmaf(low, cosine[lane], rounded_product(-high, sine[lane]));
        value[1] = __builtin_fmaf(high, cosine[32 + lane], rounded_product(low, sine[32 + lane]));
        FTT_UNROLL
        for (int k = 0; k < kRuns; ++k) result[head * kWidth + k * 32 + lane] = value[k];
    }
}

// 256 threads, one token: result = fp16(attention * sigmoid(gate)).
template <int kHeads, int kWidth>
FTT_DEVICE_INLINE void gated_attention(const float *__restrict__ attention, const float *__restrict__ projection,
                                       _Float16 *__restrict__ result) {
    static_assert(kWidth == 256, "a thread takes one column of every head");
    const int column = (int)threadIdx.x;
    FTT_UNROLL
    for (int head = 0; head < kHeads; ++head) {
        const float gate = projection[(2 * head + 1) * kWidth + column];
        result[head * kWidth + column] = (_Float16)rounded_product(attention[head * kWidth + column], ftt::sigmoid(gate));
    }
}

// One warp, one token: *result = sigmoid(value . weight).
template <int kWidth>
FTT_DEVICE_INLINE void gate_dot(const float *__restrict__ value, const float *__restrict__ weight, float *__restrict__ result) {
    const int lane = (int)threadIdx.x % 32;
    float loaded[kWidth / 32], sum = 0.0f;  // all loads start before the first product waits for one
    FTT_UNROLL
    for (int k = 0; k < kWidth / 32; ++k) loaded[k] = value[k * 32 + lane];
    FTT_UNROLL
    for (int k = 0; k < kWidth / 32; ++k) sum += rounded_product(loaded[k], weight[k * 32 + lane]);
    sum = ftt::arch::warp_reduce_sum(sum);
    if (lane == 0) *result = ftt::sigmoid(sum);
}

}  // namespace ftt::token_rows
