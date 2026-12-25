// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// One hyper-connection stream of one prefill token: gated injection, RMS norm and the FP16 projection input in a
// single pass over the stream, as memory traffic is all these steps cost.
#pragma once

#include "../ftt.h"

namespace ftt::hc_rows {

// 256 threads. x = stream + delta * gate when `updated` is given (and is stored there), else x = stream.
// half_norm = fp16(x * inverse * (weight + bias)) and *inverse_out = inverse = 1 / sqrt(mean(x^2) + epsilon).
template <int kWidth, class Weight>
FTT_DEVICE_INLINE void inject_norm(const float *__restrict__ stream, const float *__restrict__ delta, float gate,
                                   float *__restrict__ updated, const Weight *__restrict__ weight, float bias,
                                   float epsilon, _Float16 *__restrict__ half_norm, float *__restrict__ inverse_out,
                                   float *shared) {
    static_assert(kWidth % 256 == 0, "one stream covers whole 256-thread runs");
    const int thread = (int)threadIdx.x;
    if constexpr (kWidth % 1024 == 0) {
        constexpr int kVecRuns = kWidth / 1024;
        float4 value[kVecRuns], affine[kVecRuns];
        float sum = 0.0f;
        FTT_UNROLL
        for (int i = 0; i < kVecRuns; ++i) {
            const int col = i * 1024 + thread * 4;
            float4 v = *reinterpret_cast<const float4 *>(stream + col);
            if (updated) {
                const float4 d = *reinterpret_cast<const float4 *>(delta + col);
                v.x += d.x * gate; v.y += d.y * gate; v.z += d.z * gate; v.w += d.w * gate;
            }
            value[i] = v;
            if constexpr (sizeof(Weight) == 4) {
                const float4 w = *reinterpret_cast<const float4 *>(weight + col);
                affine[i] = make_float4(w.x + bias, w.y + bias, w.z + bias, w.w + bias);
            } else {
                affine[i] = make_float4(ftt::to_float(weight[col]) + bias, ftt::to_float(weight[col + 1]) + bias,
                                        ftt::to_float(weight[col + 2]) + bias, ftt::to_float(weight[col + 3]) + bias);
            }
        }
        FTT_UNROLL
        for (int i = 0; i < kVecRuns; ++i) {
            const float4 v = value[i];
            if (updated) *reinterpret_cast<float4 *>(updated + i * 1024 + thread * 4) = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = ftt::arch::warp_reduce_sum(sum);
        if (thread % 32 == 0) shared[thread / 32] = sum;
        __syncthreads();
        sum = 0.0f;
        FTT_UNROLL
        for (int warp = 0; warp < 8; ++warp) sum += shared[warp];
        const float inverse = ftt::rsqrt(sum * (1.0f / kWidth) + epsilon);
        if (thread == 0) *inverse_out = inverse;
        struct alignas(8) half4 { _Float16 h[4]; };
        FTT_UNROLL
        for (int i = 0; i < kVecRuns; ++i) {
            const float4 v = value[i], a = affine[i];
            half4 out;
            out.h[0] = (_Float16)((v.x * inverse) * a.x);
            out.h[1] = (_Float16)((v.y * inverse) * a.y);
            out.h[2] = (_Float16)((v.z * inverse) * a.z);
            out.h[3] = (_Float16)((v.w * inverse) * a.w);
            *reinterpret_cast<half4 *>(half_norm + i * 1024 + thread * 4) = out;
        }
    } else {
        constexpr int kRuns = kWidth / 256;
        float value[kRuns], affine[kRuns], sum = 0.0f;
        FTT_UNROLL
        for (int i = 0; i < kRuns; ++i) {
            const int column = i * 256 + thread;
            value[i] = stream[column];
            if (updated) value[i] += delta[column] * gate;
            affine[i] = ftt::to_float(weight[column]) + bias;
        }
        FTT_UNROLL
        for (int i = 0; i < kRuns; ++i) {
            if (updated) updated[i * 256 + thread] = value[i];
            sum += value[i] * value[i];
        }
        sum = ftt::arch::warp_reduce_sum(sum);
        if (thread % 32 == 0) shared[thread / 32] = sum;
        __syncthreads();
        sum = 0.0f;
        FTT_UNROLL
        for (int warp = 0; warp < 8; ++warp) sum += shared[warp];
        const float inverse = ftt::rsqrt(sum * (1.0f / kWidth) + epsilon);
        if (thread == 0) *inverse_out = inverse;
        FTT_UNROLL
        for (int i = 0; i < kRuns; ++i) half_norm[i * 256 + thread] = (_Float16)((value[i] * inverse) * affine[i]);
    }
}

// 256 threads. updated[s] = streams[s] + (routes[0] + ... + routes[kRoutes - 1] + shared * shared_gate) * gates[s] for
// the four streams of one token; routes add in order, so the sum is the one a separate reduction makes.
template <class Route>
FTT_DEVICE_INLINE float4 load_route4(const Route *p) {
    if constexpr (sizeof(Route) == 2 && __is_same(Route, _Float16)) {
        struct alignas(8) half4 { _Float16 h[4]; };
        const half4 v = *reinterpret_cast<const half4 *>(p);
        return make_float4((float)v.h[0], (float)v.h[1], (float)v.h[2], (float)v.h[3]);
    } else {
        static_assert(__is_same(Route, float), "load_route4 requires float or _Float16 routes");
        return *reinterpret_cast<const float4 *>(p);
    }
}

template <int kWidth, int kRoutes, class Route = float>
FTT_DEVICE_INLINE void inject_routes(const float *__restrict__ streams, const Route *__restrict__ routes,
                                     const float *__restrict__ shared, float shared_gate,
                                     const float *__restrict__ gates, float *__restrict__ updated) {
    static_assert(kWidth % 256 == 0, "one row covers whole 256-thread runs");
    const int thread = (int)threadIdx.x;
    if constexpr (kWidth % 1024 == 0) {
        constexpr int kVecRuns = kWidth / 1024;
        float4 value[kVecRuns], old[4][kVecRuns];
        FTT_UNROLL
        for (int i = 0; i < kVecRuns; ++i)
            value[i] = load_route4(routes + i * 1024 + thread * 4);
        FTT_UNROLL
        for (int r = 1; r < kRoutes; ++r)
            FTT_UNROLL
            for (int i = 0; i < kVecRuns; ++i) {
                const float4 rv = load_route4(routes + r * kWidth + i * 1024 + thread * 4);
                value[i].x += rv.x; value[i].y += rv.y; value[i].z += rv.z; value[i].w += rv.w;
            }
        FTT_UNROLL
        for (int i = 0; i < kVecRuns; ++i) {
            const float4 sv = *reinterpret_cast<const float4 *>(shared + i * 1024 + thread * 4);
            value[i].x += sv.x * shared_gate; value[i].y += sv.y * shared_gate;
            value[i].z += sv.z * shared_gate; value[i].w += sv.w * shared_gate;
        }
        FTT_UNROLL
        for (int s = 0; s < 4; ++s)
            FTT_UNROLL
            for (int i = 0; i < kVecRuns; ++i)
                old[s][i] = *reinterpret_cast<const float4 *>(streams + s * kWidth + i * 1024 + thread * 4);
        FTT_UNROLL
        for (int s = 0; s < 4; ++s) {
            const float g = gates[s];
            FTT_UNROLL
            for (int i = 0; i < kVecRuns; ++i) {
                float4 o = old[s][i];
                const float4 v = value[i];
                o.x += v.x * g; o.y += v.y * g; o.z += v.z * g; o.w += v.w * g;
                *reinterpret_cast<float4 *>(updated + s * kWidth + i * 1024 + thread * 4) = o;
            }
        }
    } else {
        constexpr int kRuns = kWidth / 256;
        float value[kRuns], old[4][kRuns];
        FTT_UNROLL
        for (int i = 0; i < kRuns; ++i) value[i] = ftt::to_float(routes[i * 256 + thread]);
        FTT_UNROLL
        for (int r = 1; r < kRoutes; ++r)
            FTT_UNROLL
            for (int i = 0; i < kRuns; ++i) value[i] += ftt::to_float(routes[r * kWidth + i * 256 + thread]);
        FTT_UNROLL
        for (int i = 0; i < kRuns; ++i) value[i] += shared[i * 256 + thread] * shared_gate;
        FTT_UNROLL
        for (int s = 0; s < 4; ++s)
            FTT_UNROLL
            for (int i = 0; i < kRuns; ++i) old[s][i] = streams[s * kWidth + i * 256 + thread];
        FTT_UNROLL
        for (int s = 0; s < 4; ++s)
            FTT_UNROLL
            for (int i = 0; i < kRuns; ++i) updated[s * kWidth + i * 256 + thread] = old[s][i] + value[i] * gates[s];
    }
}

}  // namespace ftt::hc_rows
