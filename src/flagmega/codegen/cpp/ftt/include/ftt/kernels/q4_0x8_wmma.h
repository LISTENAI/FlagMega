// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Q4_0X8 x FP16 matrix-core tiles for prefill rows (AMD RDNA3/3.5 WMMA, wave32).
//
// One 256-thread CTA computes a 128x128 output tile of C[M, N] = A[M, K] * W[N, K]^T:
// A rounds to FP16 as it is staged, each 32-element weight group decodes to FP16 as
// (code - 8) * scale (one FP16 rounding), and products accumulate in FP32
// (activation_quantization = fp16_operands).
#pragma once

#include "../ftt.h"
#include <hip/hip_fp16.h>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) \
    || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FTT_Q4_0X8_WMMA 1
#else
#error "ftt::q4_0x8_wmma requires an AMD gfx11 (RDNA 3 / 3.5) target with WMMA support"
#endif
#endif

namespace ftt::q4_0x8_wmma {

typedef int v4i __attribute__((ext_vector_type(4)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kBlockM = 128, kBlockN = 128, kBlockK = 64, kThreads = 256;
constexpr int kStride = kBlockK + 8;  // 144 B rows: 16 B aligned, no bank conflict on the half16 reads
constexpr int kSharedHalves = 2 * kBlockM * kStride;

// Group g (32 elements) of a Q4_0X8 row: 8 FP16 scales, then 4 segments of 32 bytes; a segment
// holds an even group in its low nibbles and the next odd group in its high nibbles. Returns the
// 32 codes as 16 bytes, element 2j in the low and 2j+1 in the high nibble of byte j.
FTT_DEVICE_INLINE v4i group_codes(const unsigned char *row, int g) {
    const v4i *segment = reinterpret_cast<const v4i *>(row + (long long)(g >> 3) * 144 + 16 + ((g & 7) >> 1) * 32);
    const v4i half[2] = {segment[0], segment[1]};
    const int shift = (g & 1) * 4;
    v4i result;
    FTT_UNROLL
    for (int i = 0; i < 4; ++i) {
        unsigned word[2];
        FTT_UNROLL
        for (int j = 0; j < 2; ++j) {
            unsigned t = (unsigned(half[i >> 1][(i & 1) * 2 + j]) >> shift) & 0x0F0F0F0Fu;
            t = (t | (t >> 4)) & 0x00FF00FFu;
            word[j] = (t | (t >> 8)) & 0xFFFFu;
        }
        result[i] = int(word[0] | (word[1] << 16));
    }
    return result;
}

FTT_DEVICE_INLINE __half group_scale(const unsigned char *row, int g) {
    return reinterpret_cast<const __half *>(row + (long long)(g >> 3) * 144)[g & 7];
}

// 32 codes of one group to FP16 (code - 8) * scale in shared memory: 0x6400 | q is 1024 + q exactly.
FTT_DEVICE_INLINE void decode_group(v4i codes, __half scale, _Float16 *destination) {
    const __half2 bias = __floats2half2_rn(-1032.0f, -1032.0f);
    const __half2 scale2 = __halves2half2(scale, scale);
    FTT_UNROLL
    for (int i = 0; i < 4; ++i) {
        const unsigned word = unsigned(codes[i]);
        __half2 h[4];
        FTT_UNROLL
        for (int b = 0; b < 4; ++b) {
            const unsigned byte = (word >> (b * 8)) & 0xFFu;
            const unsigned packed = (0x6400u | (byte & 15u)) | ((0x6400u | ((byte >> 4) & 15u)) << 16);
            __half2 pair;
            __builtin_memcpy(&pair, &packed, 4);
            h[b] = __hmul2(__hadd2(pair, bias), scale2);
        }
        *reinterpret_cast<v4i *>(destination + i * 8) = *reinterpret_cast<const v4i *>(h);
    }
}

// Decode one 16-byte half-segment (low nibbles = 16 even-group elems, high nibbles = 16 odd-group elems)
// directly to FP16 in shared memory with zero duplicate loads and zero nibble repacking.
FTT_DEVICE_INLINE void decode_half_seg(v4i seg_half, __half2 scales, _Float16 *dst_even, _Float16 *dst_odd) {
    const __half2 bias = __floats2half2_rn(-1032.0f, -1032.0f);
    const __half2 sc_even = __halves2half2(__low2half(scales), __low2half(scales));
    const __half2 sc_odd = __halves2half2(__high2half(scales), __high2half(scales));
    constexpr unsigned int kBase = 0x64006400u;
    FTT_UNROLL
    for (int i = 0; i < 2; ++i) {
        const unsigned int w0 = (unsigned int)seg_half[i * 2 + 0];
        const unsigned int w1 = (unsigned int)seg_half[i * 2 + 1];
        const unsigned int lo0 = w0 & 0x0F0F0F0Fu, lo1 = w1 & 0x0F0F0F0Fu;
        const unsigned int hi0 = (w0 >> 4) & 0x0F0F0F0Fu, hi1 = (w1 >> 4) & 0x0F0F0F0Fu;
#if FTT_Q4_0X8_WMMA
        const unsigned int pe[4] = {
            __builtin_amdgcn_perm(kBase, lo0, 0x05010500u), __builtin_amdgcn_perm(kBase, lo0, 0x05030502u),
            __builtin_amdgcn_perm(kBase, lo1, 0x05010500u), __builtin_amdgcn_perm(kBase, lo1, 0x05030502u),
        };
        const unsigned int po[4] = {
            __builtin_amdgcn_perm(kBase, hi0, 0x05010500u), __builtin_amdgcn_perm(kBase, hi0, 0x05030502u),
            __builtin_amdgcn_perm(kBase, hi1, 0x05010500u), __builtin_amdgcn_perm(kBase, hi1, 0x05030502u),
        };
#else
        const unsigned int pe[4] = {
            ((lo0 & 0x000Fu) | ((lo0 & 0x0F00u) << 8)) | kBase,
            (((lo0 >> 16) & 0x000Fu) | ((lo0 >> 8) & 0x0F0000u)) | kBase,
            ((lo1 & 0x000Fu) | ((lo1 & 0x0F00u) << 8)) | kBase,
            (((lo1 >> 16) & 0x000Fu) | ((lo1 >> 8) & 0x0F0000u)) | kBase,
        };
        const unsigned int po[4] = {
            ((hi0 & 0x000Fu) | ((hi0 & 0x0F00u) << 8)) | kBase,
            (((hi0 >> 16) & 0x000Fu) | ((hi0 >> 8) & 0x0F0000u)) | kBase,
            ((hi1 & 0x000Fu) | ((hi1 & 0x0F00u) << 8)) | kBase,
            (((hi1 >> 16) & 0x000Fu) | ((hi1 >> 8) & 0x0F0000u)) | kBase,
        };
#endif
        __half2 he[4], ho[4];
        FTT_UNROLL
        for (int b = 0; b < 4; ++b) {
            __half2 p_e, p_o;
            __builtin_memcpy(&p_e, &pe[b], 4);
            __builtin_memcpy(&p_o, &po[b], 4);
            he[b] = __hmul2(__hadd2(p_e, bias), sc_even);
            ho[b] = __hmul2(__hadd2(p_o, bias), sc_odd);
        }
        *reinterpret_cast<v4i *>(dst_even + i * 8) = *reinterpret_cast<const v4i *>(he);
        *reinterpret_cast<v4i *>(dst_odd + i * 8) = *reinterpret_cast<const v4i *>(ho);
    }
}

template <class Out>
FTT_DEVICE_INLINE void store_nt(Out *dst, float value) {
    const Out v = ftt::store_as(dst, value);
#if FTT_Q4_0X8_WMMA
    if constexpr (__is_same(Out, float) || __is_same(Out, _Float16)) {
        __builtin_nontemporal_store(v, dst);
        return;
    }
#endif
    *dst = v;
}

template <class In>
FTT_DEVICE_INLINE v4i load_eight(const In *source) {
    if constexpr (sizeof(In) == 2 && __is_same(In, _Float16)) {
        return *reinterpret_cast<const v4i *>(source);
    } else if constexpr (sizeof(In) == 4 && __is_same(In, float)) {
        const float4 a = *reinterpret_cast<const float4 *>(source);
        const float4 b = *reinterpret_cast<const float4 *>(source + 4);
        __half2 h[4];
        h[0] = __float22half2_rn(make_float2(a.x, a.y));
        h[1] = __float22half2_rn(make_float2(a.z, a.w));
        h[2] = __float22half2_rn(make_float2(b.x, b.y));
        h[3] = __float22half2_rn(make_float2(b.z, b.w));
        return *reinterpret_cast<const v4i *>(h);
    } else {
        _Float16 values[8];
        FTT_UNROLL
        for (int i = 0; i < 8; ++i) values[i] = (_Float16)ftt::to_float(source[i]);
        return *reinterpret_cast<const v4i *>(values);
    }
}

// The tile at (row bm, column bn). A rows are `lda` elements apart, C rows `ldc`; weight rows
// are `row_bytes` apart. `shared` holds kSharedHalves halves.
template <class In, class Out>
FTT_DEVICE_INLINE void dense_tile(const In *__restrict__ A, long long lda, const unsigned char *__restrict__ W,
                           long long row_bytes, Out *__restrict__ C, long long ldc, int M, int N, int K,
                           int bm, int bn, _Float16 *shared) {
#if FTT_Q4_0X8_WMMA
    constexpr int WM = 32, WN = 64, TM = 2, TN = 4;
    _Float16 *const sA = shared, *const sB = shared + kBlockM * kStride;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wy = wid >> 1, wx = wid & 1;
    float8 acc[TM][TN];
    FTT_UNROLL
    for (int i = 0; i < TM; ++i)
        FTT_UNROLL
        for (int j = 0; j < TN; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    const int a_row = tid >> 3, a_col = (tid & 7) * 8, b_row = tid >> 1, half_seg = tid & 1;
    const int n = bn + b_row;
    const bool b_valid = n < N;
    const unsigned char *const w_row = W + (long long)(b_valid ? n : 0) * row_bytes;
    _Float16 *const b_dst_e = sB + b_row * kStride + half_seg * 16;
    _Float16 *const b_dst_o = sB + b_row * kStride + 32 + half_seg * 16;
    const int k_tiles = K / kBlockK, lane_r = lane & 15, lane_h = lane >> 4;
    auto load_w = [&](int kt, v4i &w_reg, __half2 &sc_reg) {
        if (b_valid) {
            const unsigned char *const bp = w_row + (long long)(kt >> 2) * 144;
            const int pair = kt & 3;
            w_reg = *reinterpret_cast<const v4i *>(bp + 16 + pair * 32 + half_seg * 16);
            sc_reg = *reinterpret_cast<const __half2 *>(bp + pair * 4);
        } else {
            w_reg = v4i{0, 0, 0, 0};
            sc_reg = __floats2half2_rn(0.0f, 0.0f);
        }
    };
    v4i a_reg[4], w_reg;
    __half2 sc_reg;
    FTT_UNROLL
    for (int r = 0; r < 4; ++r) {
        const int m = bm + r * 32 + a_row;
        a_reg[r] = m < M ? load_eight(A + (long long)m * lda + a_col) : v4i{0, 0, 0, 0};
    }
    load_w(0, w_reg, sc_reg);
    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        FTT_UNROLL
        for (int r = 0; r < 4; ++r) *reinterpret_cast<v4i *>(sA + (r * 32 + a_row) * kStride + a_col) = a_reg[r];
        if (b_valid) {
            decode_half_seg(w_reg, sc_reg, b_dst_e, b_dst_o);
        } else {
            *reinterpret_cast<v4i *>(b_dst_e) = v4i{0, 0, 0, 0};
            *reinterpret_cast<v4i *>(b_dst_e + 8) = v4i{0, 0, 0, 0};
            *reinterpret_cast<v4i *>(b_dst_o) = v4i{0, 0, 0, 0};
            *reinterpret_cast<v4i *>(b_dst_o + 8) = v4i{0, 0, 0, 0};
        }
        __syncthreads();
        if (kt + 1 < k_tiles) {
            const int k_next = (kt + 1) * kBlockK;
            FTT_UNROLL
            for (int r = 0; r < 4; ++r) {
                const int m = bm + r * 32 + a_row;
                a_reg[r] = m < M ? load_eight(A + (long long)m * lda + k_next + a_col) : v4i{0, 0, 0, 0};
            }
            load_w(kt + 1, w_reg, sc_reg);
        }
        #pragma unroll 1
        for (int kk = 0; kk < kBlockK; kk += 16) {
            const half16 a0 = *reinterpret_cast<const half16 *>(sA + (wy * WM + lane_r) * kStride + kk);
            const half16 a1 = *reinterpret_cast<const half16 *>(sA + (wy * WM + 16 + lane_r) * kStride + kk);
            FTT_UNROLL
            for (int j = 0; j < TN; ++j) {
                const half16 b = *reinterpret_cast<const half16 *>(sB + (wx * WN + j * 16 + lane_r) * kStride + kk);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
            }
        }
        if (kt + 1 < k_tiles) __syncthreads();
    }
    FTT_UNROLL
    for (int i = 0; i < TM; ++i)
        FTT_UNROLL
        for (int j = 0; j < TN; ++j) {
            const int col = bn + wx * WN + j * 16 + lane_r;
            if (col < N)
                FTT_UNROLL
                for (int e = 0; e < 8; ++e) {
                    const int row = bm + wy * WM + i * 16 + e * 2 + lane_h;
                    if (row < M) store_nt(&C[(long long)row * ldc + col], acc[i][j][e]);
                }
        }
#endif
}


// ---------------------------------------------------------------------------------------------
// Hyper-connection projections of a prefill chunk.

constexpr int kNarrowM = 32, kNarrowN = 272;
constexpr int kNarrowSharedHalves = (kNarrowM + kNarrowN) * kStride;

// Rows bm..bm+31 of C[M, N] = A[M, K] * W[N, K]^T for the 256 < N <= 272 columns of a down projection: one pass
// over A. Small row tiles keep more of its cache lines in flight. 256 threads.
template <class In, class Out>
FTT_DEVICE_INLINE void narrow_tile(const In *__restrict__ A, long long lda, const unsigned char *__restrict__ W,
                            long long row_bytes, Out *__restrict__ C, long long ldc, int M, int N, int K,
                            int bm, _Float16 *shared) {
#if FTT_Q4_0X8_WMMA
    _Float16 *const sA = shared, *const sB = shared + kNarrowM * kStride;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wy = wid >> 2, wx = wid & 3;
    const int lane_r = lane & 15, lane_h = lane >> 4;
    const int a_row = tid >> 3, a_col = (tid & 7) * 8;
    const bool a_valid = bm + a_row < M, extra = tid < 32, extra_valid = extra && 256 + (tid >> 1) < N;
    const int half_seg = tid & 1;
    const In *const a_source = A + (long long)(a_valid ? bm + a_row : 0) * lda + a_col;
    const unsigned char *const w_row = W + (long long)tid * row_bytes;
    const unsigned char *const w_extra = W + (long long)(extra_valid ? 256 + (tid >> 1) : 0) * row_bytes;
    float8 acc[4], acc_extra = float8{0, 0, 0, 0, 0, 0, 0, 0};
    FTT_UNROLL
    for (int j = 0; j < 4; ++j) acc[j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    const int k_tiles = K / kBlockK;
    v4i a_reg, w_reg[2], e_reg{0, 0, 0, 0};
    __half2 s_reg, es_reg = __floats2half2_rn(0.0f, 0.0f);
    auto load = [&](int kt) {
        const int k0 = kt * kBlockK;
        const int blk = kt >> 2, pair = kt & 3;
        a_reg = a_valid ? load_eight(a_source + k0) : v4i{0, 0, 0, 0};
        const unsigned char *const bp = w_row + (long long)blk * 144;
        w_reg[0] = *reinterpret_cast<const v4i *>(bp + 16 + pair * 32);
        w_reg[1] = *reinterpret_cast<const v4i *>(bp + 16 + pair * 32 + 16);
        s_reg = *reinterpret_cast<const __half2 *>(bp + pair * 4);
        if (extra_valid) {
            const unsigned char *const ep = w_extra + (long long)blk * 144;
            e_reg = *reinterpret_cast<const v4i *>(ep + 16 + pair * 32 + half_seg * 16);
            es_reg = *reinterpret_cast<const __half2 *>(ep + pair * 4);
        }
    };
    load(0);
    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        *reinterpret_cast<v4i *>(sA + a_row * kStride + a_col) = a_reg;
        decode_half_seg(w_reg[0], s_reg, sB + tid * kStride, sB + tid * kStride + 32);
        decode_half_seg(w_reg[1], s_reg, sB + tid * kStride + 16, sB + tid * kStride + 48);
        if (extra) {
            _Float16 *const eb = sB + (256 + (tid >> 1)) * kStride;
            decode_half_seg(e_reg, es_reg, eb + half_seg * 16, eb + 32 + half_seg * 16);
        }
        __syncthreads();
        if (kt + 1 < k_tiles) load(kt + 1);
        #pragma unroll 1
        for (int kk = 0; kk < kBlockK; kk += 16) {
            const half16 a = *reinterpret_cast<const half16 *>(sA + (wy * 16 + lane_r) * kStride + kk);
            FTT_UNROLL
            for (int j = 0; j < 4; ++j) {
                const half16 b = *reinterpret_cast<const half16 *>(sB + (wx * 64 + j * 16 + lane_r) * kStride + kk);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[j]);
            }
            if (wx == 0) {
                const half16 b = *reinterpret_cast<const half16 *>(sB + (256 + lane_r) * kStride + kk);
                acc_extra = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc_extra);
            }
        }
        if (kt + 1 < k_tiles) __syncthreads();
    }
    FTT_UNROLL
    for (int e = 0; e < 8; ++e) {
        const int row = bm + wy * 16 + e * 2 + lane_h;
        if (row >= M) continue;
        FTT_UNROLL
        for (int j = 0; j < 4; ++j) store_nt(&C[(long long)row * ldc + wx * 64 + j * 16 + lane_r], acc[j][e]);
        if (wx == 0 && 256 + lane_r < N) store_nt(&C[(long long)row * ldc + 256 + lane_r], acc_extra[e]);
    }
#endif
}

constexpr int kCollapseM = 64, kCollapseN = 64;
constexpr int kCollapseSharedHalves = (kCollapseM + 2 * kCollapseN) * kStride;

// mixed[row, c] = scale * sum over 4 streams of norm(row, s, c) * sigmoid(head[row] . up[s * width + c]),
// for rows bm..bm+63 and columns bn..bn+63: all 256 threads load 2 streams at once with register prefetch.
template <class Head, class Out, class Norm>
FTT_DEVICE void up_collapse_tile(const Head *__restrict__ head, int rank, const unsigned char *__restrict__ W,
                                 long long row_bytes, int width, float scale, Out *__restrict__ mixed, int M,
                                 int bm, int bn, _Float16 *shared, Norm norm) {
#if FTT_Q4_0X8_WMMA
    _Float16 *const sA = shared;
    _Float16 *const sB0 = shared + kCollapseM * kStride;
    _Float16 *const sB1 = sB0 + kCollapseN * kStride;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wy = wid >> 1, wx = wid & 1;
    const int lane_r = lane & 15, lane_h = lane >> 4, a_row = tid >> 2, a_col = (tid & 3) * 16;
    const int s_pair = tid >> 7, b_row = (tid & 127) >> 1, half_seg = tid & 1;
    _Float16 *const my_sB = s_pair ? sB1 : sB0;
    float8 acc[4][2];
    FTT_UNROLL
    for (int s = 0; s < 4; ++s)
        FTT_UNROLL
        for (int j = 0; j < 2; ++j) acc[s][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    const int k_tiles = rank / kBlockK;
    auto load_a = [&](int k0, v4i &a0, v4i &a1) {
        if (bm + a_row < M) {
            a0 = load_eight(head + (long long)(bm + a_row) * rank + k0 + a_col);
            a1 = load_eight(head + (long long)(bm + a_row) * rank + k0 + a_col + 8);
        } else {
            a0 = v4i{0, 0, 0, 0};
            a1 = v4i{0, 0, 0, 0};
        }
    };
    auto load_w2 = [&](int kt, int s_base, v4i &w_reg, __half2 &sc_reg) {
        const unsigned char *const bp = W + ((long long)(s_base + s_pair) * width + bn + b_row) * row_bytes
            + (long long)(kt >> 2) * 144;
        const int pair = kt & 3;
        w_reg = *reinterpret_cast<const v4i *>(bp + 16 + pair * 32 + half_seg * 16);
        sc_reg = *reinterpret_cast<const __half2 *>(bp + pair * 4);
    };
    v4i a0, a1, w01, w23;
    __half2 sc01, sc23;
    load_a(0, a0, a1);
    load_w2(0, 0, w01, sc01);
    load_w2(0, 2, w23, sc23);
    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        *reinterpret_cast<v4i *>(sA + a_row * kStride + a_col) = a0;
        *reinterpret_cast<v4i *>(sA + a_row * kStride + a_col + 8) = a1;
        decode_half_seg(w01, sc01, my_sB + b_row * kStride + half_seg * 16, my_sB + b_row * kStride + 32 + half_seg * 16);
        __syncthreads();
        if (kt + 1 < k_tiles) load_a((kt + 1) * kBlockK, a0, a1);
        #pragma unroll 1
        for (int kk = 0; kk < kBlockK; kk += 16) {
            const half16 a = *reinterpret_cast<const half16 *>(sA + (wy * 16 + lane_r) * kStride + kk);
            FTT_UNROLL
            for (int j = 0; j < 2; ++j) {
                const half16 b0 = *reinterpret_cast<const half16 *>(sB0 + (wx * 32 + j * 16 + lane_r) * kStride + kk);
                const half16 b1 = *reinterpret_cast<const half16 *>(sB1 + (wx * 32 + j * 16 + lane_r) * kStride + kk);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[1][j]);
            }
        }
        __syncthreads();
        decode_half_seg(w23, sc23, my_sB + b_row * kStride + half_seg * 16, my_sB + b_row * kStride + 32 + half_seg * 16);
        __syncthreads();
        if (kt + 1 < k_tiles) {
            load_w2(kt + 1, 0, w01, sc01);
            load_w2(kt + 1, 2, w23, sc23);
        }
        #pragma unroll 1
        for (int kk = 0; kk < kBlockK; kk += 16) {
            const half16 a = *reinterpret_cast<const half16 *>(sA + (wy * 16 + lane_r) * kStride + kk);
            FTT_UNROLL
            for (int j = 0; j < 2; ++j) {
                const half16 b0 = *reinterpret_cast<const half16 *>(sB0 + (wx * 32 + j * 16 + lane_r) * kStride + kk);
                const half16 b1 = *reinterpret_cast<const half16 *>(sB1 + (wx * 32 + j * 16 + lane_r) * kStride + kk);
                acc[2][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[2][j]);
                acc[3][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[3][j]);
            }
        }
        if (kt + 1 < k_tiles) __syncthreads();
    }
    FTT_UNROLL
    for (int e = 0; e < 8; ++e) {
        const int row = bm + wy * 16 + e * 2 + lane_h;
        if (row >= M) continue;
        FTT_UNROLL
        for (int j = 0; j < 2; ++j) {
            const int column = bn + wx * 32 + j * 16 + lane_r;
            float sum = 0.0f;
            FTT_UNROLL
            for (int s = 0; s < 4; ++s)
                sum += norm(row, s, column) * ftt::sigmoid(acc[s][j][e]);
            store_nt(&mixed[(long long)row * width + column], sum * scale);
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------
// Routed experts of a prefill chunk. A few experts hold most of the routes, so one CTA first groups the
// routes by expert and cuts them into tiles; a gate/up or down CTA then owns one tile of at most Rows routes
// of one expert and 64 or 128 output columns. Result rows are addressed by route, so the order of the
// routes inside an expert does not matter.

constexpr int kRoutedWeightRows = 128;
template <int Rows>
constexpr int kRoutedSharedHalves = (Rows + kRoutedWeightRows) * kStride;

// `groups`: [first position of each expert and the end; tile count; expert << 16 | part per tile; route order].
template <int Experts, int Rows, class Id>
FTT_DEVICE_INLINE void group_routes(const Id *__restrict__ ids, int routes, int *__restrict__ groups, int table, int order,
                                    int *count, int *cursor) {
    const int tid = threadIdx.x;
    for (int e = tid; e < Experts; e += kThreads) count[e] = 0;
    __syncthreads();
    for (int r = tid; r < routes; r += kThreads) atomicAdd(count + (int)ids[r], 1);
    __syncthreads();
    for (int target = tid; target < Experts; target += kThreads) {
        int first = 0, first_tile = 0;
        for (int e = 0; e < target; ++e) {
            const int n = count[e];
            first += n;
            first_tile += (n + Rows - 1) / Rows;
        }
        cursor[target] = groups[target] = first;
        for (int part = 0; part * Rows < count[target]; ++part)
            groups[table + first_tile + part] = target << 16 | part;
    }
    if (tid == 0) {
        int tiles = 0;
        for (int e = 0; e < Experts; ++e) tiles += (count[e] + Rows - 1) / Rows;
        groups[Experts] = routes;
        groups[Experts + 1] = tiles;
    }
    __syncthreads();
    for (int r = tid; r < routes; r += kThreads) groups[order + atomicAdd(cursor + (int)ids[r], 1)] = r;
}

struct RouteTile {
    int expert, found;  // found = 0: the launch has more CTAs than tiles
};

template <int Rows>
FTT_DEVICE_INLINE RouteTile route_tile(const int *__restrict__ groups, int table, int order, int tile, int *routes) {
    if (tile >= groups[table - 1]) return {0, 0};
    const int entry = groups[table + tile], expert = entry >> 16;
    const int first = groups[expert] + (entry & 0xFFFF) * Rows, found = ftt::min(groups[expert + 1] - first, Rows);
    const int tid = threadIdx.x;
    if (tid < Rows) routes[tid] = tid < found ? groups[order + first + tid] : -1;
    __syncthreads();
    return {expert, found};
}

// One CTA's product of `found` <= Rows rows with 128 weight rows. activation(m) is input row m, weight(r) the
// r-th weight row; warp (wy, wx) owns result rows wy * 32 + 0..31 of each 64 and the weight rows
// column(wx, j) + 0..15 for j < 2. The next 64 features load while the matrix cores work on the current ones.
template <int Rows, class In, class Activation, class Weight, class Column, class Emit>
FTT_DEVICE_INLINE void routed_tile(int K, int found, _Float16 *shared, Activation activation, Weight weight,
                                   Column column, Emit emit) {
#if FTT_Q4_0X8_WMMA
    constexpr int Halves = Rows / 64, Loads = Rows / 32;
    _Float16 *const sA = shared, *const sB = shared + Rows * kStride;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wy = wid >> 2, wx = wid & 3;
    const int lane_r = lane & 15, lane_h = lane >> 4;
    const int b_row = tid >> 1, half_seg = tid & 1, a_row = tid >> 3, a_col = (tid & 7) * 8;
    const int loads = found > 64 ? Loads : 2;
    const unsigned char *const w_row = weight(b_row);
    _Float16 *const b_dst_e = sB + b_row * kStride + half_seg * 16;
    _Float16 *const b_dst_o = sB + b_row * kStride + 32 + half_seg * 16;
    const In *source[Loads];
    float8 acc[2 * Halves][2];
    FTT_UNROLL
    for (int r = 0; r < Loads; ++r) source[r] = r * 32 + a_row < found ? activation(r * 32 + a_row) + a_col : nullptr;
    FTT_UNROLL
    for (int i = 0; i < 2 * Halves; ++i)
        FTT_UNROLL
        for (int j = 0; j < 2; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};
    const int k_tiles = K / kBlockK;
    v4i a_reg[Loads], w_reg;
    __half2 sc_reg;
    auto load = [&](int kt) {
        const int k0 = kt * kBlockK;
        FTT_UNROLL
        for (int r = 0; r < Loads; ++r)
            if (r < loads) a_reg[r] = source[r] ? load_eight(source[r] + k0) : v4i{0, 0, 0, 0};
        const unsigned char *const bp = w_row + (long long)(kt >> 2) * 144;
        const int pair = kt & 3;
        w_reg = *reinterpret_cast<const v4i *>(bp + 16 + pair * 32 + half_seg * 16);
        sc_reg = *reinterpret_cast<const __half2 *>(bp + pair * 4);
    };
    load(0);
    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        FTT_UNROLL
        for (int r = 0; r < Loads; ++r)
            if (r < loads) *reinterpret_cast<v4i *>(sA + (r * 32 + a_row) * kStride + a_col) = a_reg[r];
        decode_half_seg(w_reg, sc_reg, b_dst_e, b_dst_o);
        __syncthreads();
        if (kt + 1 < k_tiles) load(kt + 1);
        #pragma unroll 1
        for (int kk = 0; kk < kBlockK; kk += 16) {
            half16 b[2];
            FTT_UNROLL
            for (int j = 0; j < 2; ++j) b[j] = *reinterpret_cast<const half16 *>(sB + (column(wx, j) + lane_r) * kStride + kk);
            FTT_UNROLL
            for (int half = 0; half < Halves; ++half) {
                if (half * 64 + wy * 32 >= found) break;
                FTT_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const half16 a = *reinterpret_cast<const half16 *>(
                        sA + (half * 64 + wy * 32 + i * 16 + lane_r) * kStride + kk);
                    FTT_UNROLL
                    for (int j = 0; j < 2; ++j)
                        acc[half * 2 + i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[j], acc[half * 2 + i][j]);
                }
            }
        }
        if (kt + 1 < k_tiles) __syncthreads();
    }
    FTT_UNROLL
    for (int i = 0; i < 2 * Halves; ++i)
        FTT_UNROLL
        for (int e = 0; e < 8; ++e) {
            const int m = (i >> 1) * 64 + wy * 32 + (i & 1) * 16 + e * 2 + lane_h;
            if (m < found) emit(m, wx, lane_r, acc[i][0][e], acc[i][1][e]);
        }
#endif
}

// result[route, bn + c] = silu(gate . A[route / per]) * (up . A[route / per]) for the tile's routes, c < 64.
template <int Rows, class In, class Out = float>
FTT_DEVICE_INLINE void routed_gate_up_tile(const In *__restrict__ A, int K, int per, const unsigned char *__restrict__ gate,
                                           const unsigned char *__restrict__ up, int rows, Out *__restrict__ C,
                                           RouteTile tile, int bn, _Float16 *shared, const int *list) {
    if (tile.found == 0) return;
    const long long row_bytes = (long long)K / 256 * 144;
    routed_tile<Rows, In>(K, tile.found, shared,
        [&](int m) { return A + (long long)(list[m] / per) * K; },
        [&](int r) { return (r < 64 ? gate : up) + ((long long)tile.expert * rows + bn + (r & 63)) * row_bytes; },
        [](int wx, int j) { return j * 64 + wx * 16; },
        [&](int m, int wx, int lane, float g, float u) {
            store_nt(&C[(long long)list[m] * rows + bn + wx * 16 + lane], g / (1.0f + ftt::exp(-g)) * u);
        });
}

// result[route, bn + c] = score[route] * (down . A[route]) for the tile's routes, c < 128.
template <int Rows, class In = float, class Out = float>
FTT_DEVICE_INLINE void routed_down_tile(const In *__restrict__ A, int K, const float *__restrict__ scores,
                                        const unsigned char *__restrict__ down, int rows, Out *__restrict__ C,
                                        RouteTile tile, int bn, _Float16 *shared, const int *list) {
    if (tile.found == 0) return;
    const long long row_bytes = (long long)K / 256 * 144;
    routed_tile<Rows, In>(K, tile.found, shared,
        [&](int m) { return A + (long long)list[m] * K; },
        [&](int r) { return down + ((long long)tile.expert * rows + bn + r) * row_bytes; },
        [](int wx, int j) { return wx * 32 + j * 16; },
        [&](int m, int wx, int lane, float left, float right) {
            const int route = list[m];
            const float score = scores[route];
            Out *const row = C + (long long)route * rows + bn + wx * 32 + lane;
            store_nt(row, left * score);
            store_nt(row + 16, right * score);
        });
}

}  // namespace ftt::q4_0x8_wmma
