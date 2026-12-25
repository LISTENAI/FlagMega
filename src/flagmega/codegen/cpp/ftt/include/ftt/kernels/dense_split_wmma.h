// Copyright 2025- FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// C[M, N] = A[M, K] * W[N, K]' for prefill chunks on gfx11 matrix cores.
// Operands are rounded to single FP16 for WMMA inputs and accumulated in FP32
// (disabled under floating_point_contract="strict").
#pragma once

#include "../ftt.h"
#include <hip/hip_fp16.h>

namespace ftt::dense_split_wmma {

typedef int v4i __attribute__((ext_vector_type(4)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
constexpr int kRows = 64, kColumns = 32, kDepth = 64, kStride = kDepth + 8;

struct Shared {
    alignas(16) _Float16 input[kRows][kStride];
    alignas(16) _Float16 weight[kColumns][kStride];
};

FTT_DEVICE_INLINE float8 wmma(half16 a, half16 b, float8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) \
    || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
#error "ftt::dense_split_wmma requires an AMD gfx11 (RDNA 3 / 3.5) target with WMMA support"
#endif
#else
    return c;
#endif
}

template <class T>
FTT_DEVICE_INLINE v4i load_eight_f16(const T *src) {
    if constexpr (sizeof(T) == 2 && __is_same(T, _Float16)) {
        return *reinterpret_cast<const v4i *>(src);
    } else if constexpr (sizeof(T) == 4 && __is_same(T, float)) {
        const float4 a = *reinterpret_cast<const float4 *>(src);
        const float4 b = *reinterpret_cast<const float4 *>(src + 4);
        __half2 h[4] = {
            __float22half2_rn(make_float2(a.x, a.y)), __float22half2_rn(make_float2(a.z, a.w)),
            __float22half2_rn(make_float2(b.x, b.y)), __float22half2_rn(make_float2(b.z, b.w)),
        };
        return *reinterpret_cast<const v4i *>(h);
    } else {
        _Float16 v[8];
        FTT_UNROLL
        for (int i = 0; i < 8; ++i) v[i] = (_Float16)ftt::to_float(src[i]);
        return *reinterpret_cast<const v4i *>(v);
    }
}

// The 64 x 32 tile at (row bm, column bn); 256 threads, warp = (16 rows, 16 columns). K % 64 == 0.
// Single-FP16 WMMA with FP32 accumulation + float4 register prefetch (13.8 KB LDS, full occupancy).
template <class In, class Weight, class Out>
FTT_DEVICE void tile(const In *__restrict__ A, long long lda, const Weight *__restrict__ W, long long ldw,
                     Out *__restrict__ C, long long ldc, int M, int K, int bm, int bn, Shared &shared) {
    const int thread = (int)threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int r = lane & 15, upper = lane >> 4, rows = (warp >> 1) * 16, columns = (warp & 1) * 16;
    const int a_row = thread >> 2, a_column = (thread & 3) * 16, w_row = thread >> 3, w_column = (thread & 7) * 8;
    const bool a_ok = bm + a_row < M;
    const In *const a_ptr = A + (long long)(a_ok ? bm + a_row : 0) * lda + a_column;
    const Weight *const w_ptr = W + (long long)(bn + w_row) * ldw + w_column;
    float8 acc = (float8)(0.0f);
    v4i a0 = a_ok ? load_eight_f16(a_ptr) : v4i{0, 0, 0, 0};
    v4i a1 = a_ok ? load_eight_f16(a_ptr + 8) : v4i{0, 0, 0, 0};
    v4i w0 = load_eight_f16(w_ptr);
    #pragma unroll 1
    for (int k = 0; k < K; k += kDepth) {
        *reinterpret_cast<v4i *>(&shared.input[a_row][a_column]) = a0;
        *reinterpret_cast<v4i *>(&shared.input[a_row][a_column + 8]) = a1;
        *reinterpret_cast<v4i *>(&shared.weight[w_row][w_column]) = w0;
        __syncthreads();
        if (k + kDepth < K) {
            a0 = a_ok ? load_eight_f16(a_ptr + k + kDepth) : v4i{0, 0, 0, 0};
            a1 = a_ok ? load_eight_f16(a_ptr + k + kDepth + 8) : v4i{0, 0, 0, 0};
            w0 = load_eight_f16(w_ptr + k + kDepth);
        }
        FTT_UNROLL
        for (int kk = 0; kk < kDepth; kk += 16) {
            const half16 x = *reinterpret_cast<const half16 *>(&shared.input[rows + r][kk]);
            const half16 y = *reinterpret_cast<const half16 *>(&shared.weight[columns + r][kk]);
            acc = wmma(x, y, acc);
        }
        if (k + kDepth < K) __syncthreads();
    }
    FTT_UNROLL
    for (int e = 0; e < 8; ++e) {
        const int m = bm + rows + e * 2 + upper;
        if (m < M) C[(long long)m * ldc + bn + columns + r] = ftt::store_as(C, acc[e]);
    }
}

}  // namespace ftt::dense_split_wmma
