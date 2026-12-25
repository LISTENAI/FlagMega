// Copyright 2025- FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet recurrence of one value head over a prefill chunk, FP32 throughout.
//
// Each lane keeps one value row of the [128 values, 128 keys] state in registers, so a token needs no
// shuffle and no barrier: its key and query arrive as scalar loads that broadcast to the warp, and one pass
// over the row updates the state, forms the output and recalls the next token's key.
#pragma once

#include "../ftt.h"

namespace ftt::gdn_broadcast {

constexpr int kBlock = 32, kDim = 128;
typedef float float16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) float16 *uniform_rows;  // constant memory: scalar loads
typedef const __attribute__((address_space(4))) int *uniform_words;

struct Shared {
    float core[kBlock][kDim];
    float beta[kBlock], decay[kBlock], key_scale[kBlock], query_scale[kBlock];
};

// A pointer every lane agrees on, in scalar registers even when it arrived as a function argument.
FTT_DEVICE_INLINE const float *uniform(const float *pointer) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned long long bits = (unsigned long long)pointer;
    const unsigned low = (unsigned)__builtin_amdgcn_readfirstlane((int)(unsigned)bits);
    const unsigned high = (unsigned)__builtin_amdgcn_readfirstlane((int)(unsigned)(bits >> 32));
    return (const float *)((unsigned long long)high << 32 | low);
#else
    return pointer;
#endif
}

FTT_DEVICE_INLINE float sum4(const float (&part)[4]) { return (part[0] + part[1]) + (part[2] + part[3]); }

// 128 threads. `query`/`key`/`value` point at this head's columns of token 0, `qkv_stride` floats per token.
// gates(token, beta, decay) and finish(token, column, core, inverse) supply the head's gates and output.
template <class Gates, class Finish>
FTT_DEVICE_INLINE void head(int tokens, const float *query, const float *key, const float *value, long long qkv_stride,
                            float *state, float qk_epsilon, float query_unit, float epsilon, Shared &shared,
                            Gates gates, Finish finish) {
    const int thread = (int)threadIdx.x, lane = thread & 31, warp = thread >> 5;
    query = uniform(query);
    key = uniform(key);
    float row[kDim];
    FTT_UNROLL
    for (int c = 0; c < kDim; c += 4) {
        const float4 x = *reinterpret_cast<const float4 *>(state + thread * kDim + c);
        row[c] = x.x; row[c + 1] = x.y; row[c + 2] = x.z; row[c + 3] = x.w;
    }
    float recalled = 0.0f;  // row . key of the next token, before its decay and key scale
    #pragma unroll 1
    for (int first = 0; first < tokens; first += kBlock) {
        const int count = tokens - first < kBlock ? tokens - first : kBlock;
        #pragma unroll 1
        for (int i = warp; i < count; i += 4) {
            const float4 q = *reinterpret_cast<const float4 *>(query + (first + i) * qkv_stride + lane * 4);
            const float4 k = *reinterpret_cast<const float4 *>(key + (first + i) * qkv_stride + lane * 4);
            const float q_square = ftt::arch::warp_reduce_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            const float k_square = ftt::arch::warp_reduce_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
            if (lane == 0) {
                shared.query_scale[i] = ftt::rsqrt(q_square + qk_epsilon) * query_unit;
                shared.key_scale[i] = ftt::rsqrt(k_square + qk_epsilon);
                gates(first + i, &shared.beta[i], &shared.decay[i]);
            }
        }
        __syncthreads();
        if (first == 0) {
            const uniform_rows k = (uniform_rows)key;
            float part[4] = {};
            FTT_UNROLL
            for (int c = 0; c < kDim / 16; ++c) {
                const float16 x = k[c];
                FTT_UNROLL
                for (int j = 0; j < 16; ++j) part[j & 3] = __builtin_fmaf(row[c * 16 + j], x[j], part[j & 3]);
            }
            recalled = sum4(part);
        }
        #pragma unroll 1
        for (int i = 0; i < count; ++i) {
            const long long at = (first + i) * qkv_stride;
            const long long following = (first + i + 1 < tokens ? first + i + 1 : tokens - 1) * qkv_stride;
            const uniform_rows k = (uniform_rows)(key + at), q = (uniform_rows)(query + at);
            const uniform_rows next = (uniform_rows)(key + following);
            const float decay = shared.decay[i], scale = shared.key_scale[i];
            const float delta = (value[at + thread] - recalled * decay * scale) * shared.beta[i] * scale;
            // Touch every cache line first: the misses overlap instead of following one another.
            int touched = 0;
            FTT_UNROLL
            for (int c = 0; c < kDim; c += 16) touched |= ((uniform_words)q)[c] | ((uniform_words)next)[c];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" :: "s"(touched));
#endif
            float part[4] = {}, core[4] = {};
            FTT_UNROLL
            for (int c = 0; c < kDim / 16; ++c) {
                const float16 x = k[c], y = q[c], z = next[c];
                FTT_UNROLL
                for (int j = 0; j < 16; ++j) {
                    const float updated = __builtin_fmaf(delta, x[j], row[c * 16 + j] * decay);
                    row[c * 16 + j] = updated;
                    core[j & 3] = __builtin_fmaf(updated, y[j], core[j & 3]);
                    part[j & 3] = __builtin_fmaf(updated, z[j], part[j & 3]);
                }
            }
            recalled = sum4(part);
            shared.core[i][thread] = sum4(core) * shared.query_scale[i];
        }
        __syncthreads();
        #pragma unroll 1
        for (int i = warp; i < count; i += 4) {
            float x[kDim / 32], square = 0.0f;
            FTT_UNROLL
            for (int v = 0; v < kDim / 32; ++v) {
                x[v] = shared.core[i][v * 32 + lane];
                square += x[v] * x[v];
            }
            const float inverse = ftt::rsqrt(ftt::arch::warp_reduce_sum(square) / (float)kDim + epsilon);
            FTT_UNROLL
            for (int v = 0; v < kDim / 32; ++v) finish(first + i, v * 32 + lane, x[v], inverse);
        }
        __syncthreads();
    }
    FTT_UNROLL
    for (int c = 0; c < kDim; c += 4)
        *reinterpret_cast<float4 *>(state + thread * kDim + c) = make_float4(row[c], row[c + 1], row[c + 2], row[c + 3]);
}

}  // namespace ftt::gdn_broadcast
