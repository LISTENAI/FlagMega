// Copyright 2025- FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Dense causal or selected-token attention of four query rows x eight query heads over one shared KV head (256 dims)
// on the gfx11 matrix cores. One pass over blocks of 16 keys with a running maximum.
// Queries and softmax weights are cast to FP16 for WMMA matrix-core inputs against an FP16 KV cache,
// with FP32 score and output accumulation.
#pragma once

#include "../ftt.h"

namespace ftt::dense_attention_wmma {

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

struct Shared {
    float score[4][8][2][32];  // [side][key / 2][tile][lane]
    alignas(32) _Float16 value[256][20];
};

FTT_DEVICE_INLINE float8 wmma(half16 a, half16 b, float8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
    || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
#error "ftt::dense_attention_wmma requires an AMD gfx11 (RDNA 3 / 3.5) target with WMMA support"
#endif
#else
    return c;
#endif
}

struct alignas(16) half8 { _Float16 at[8]; };

// Every row attends to its whole prefix.
struct CausalKeys {
    int first_position;
    FTT_DEVICE_INLINE int count() const { return first_position + 4; }
    FTT_DEVICE_INLINE int token(int index) const { return min(index, first_position + 3); }
    FTT_DEVICE_INLINE bool visible(int index, int row) const { return index <= first_position + row; }
};

// Every row attends to its own selected tokens: the keys are the ascending union of the four selections in
// runs of four tokens, and nibble t of a run's 16-bit word holds the 4 rows that selected token t.
// MaxRuns bounds the union size (<= 4 * ceil(topk/4) + 4), keeping total LDS under 32 KB (2 CTAs/CU).
template <int Runs, int MaxRuns = Runs>
struct SelectedShared {
    alignas(4) unsigned short rows[(Runs + 1) & ~1];
    unsigned short run[MaxRuns];
};

template <int Runs, int MaxRuns = Runs>
struct SelectedKeys {
    const SelectedShared<Runs, MaxRuns> &shared;
    int runs;
    FTT_DEVICE_INLINE int count() const { return runs * 4; }
    FTT_DEVICE_INLINE int token(int index) const { return shared.run[min(index >> 2, runs - 1)] * 4 + (index & 3); }
    FTT_DEVICE_INLINE bool visible(int index, int row) const {
        return (index >> 2) < runs && ((shared.rows[shared.run[index >> 2]] >> ((index & 3) * 4 + row)) & 1u);
    }
};

// Two warps per row split its slots; 256 threads. `wsum` is 8 ints borrowed from `Shared::score`.
template <int Runs, int MaxRuns, class TokenAt>
FTT_DEVICE_INLINE SelectedKeys<Runs, MaxRuns> select_keys(SelectedShared<Runs, MaxRuns> &shared, int slots, int active_runs,
                                                          int *wsum, TokenAt token_at) {
    const int thread = (int)threadIdx.x, lane = thread & 31, warp = thread >> 5, row = warp & 3;
    const int limit_runs = min(Runs, active_runs);
    const int words = (limit_runs + 1) >> 1;
    unsigned int *const row_words = reinterpret_cast<unsigned int *>(shared.rows);
    for (int w = thread; w < words; w += 256) row_words[w] = 0u;
    __syncthreads();
    for (int slot = (warp >> 2) * 32 + lane; slot < slots; slot += 64) {
        const int token = token_at(slot);
        if (token >= 0) {
            const int r = token >> 2;
            if (r < limit_runs) {
                const unsigned int bit = (1u << ((token & 3) * 4 + row)) << ((r & 1) * 16);
                atomicOr(row_words + (r >> 1), bit);
            }
        }
    }
    __syncthreads();
    const int share = (limit_runs + 255) >> 8;
    const int begin = thread * share, end = min(begin + share, limit_runs);
    int used = 0;
    for (int r = begin; r < end; ++r) used += shared.rows[r] != 0;
    int s = used;
    FTT_UNROLL
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up(s, off, 32);
        if (lane >= off) s += up;
    }
    if (lane == 31) wsum[warp] = s;
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? wsum[lane] : 0;
        FTT_UNROLL
        for (int off = 1; off < 8; off <<= 1) {
            int up = __shfl_up(ws, off, 32);
            if (lane >= off) ws += up;
        }
        if (lane < 8) wsum[lane] = ws;
    }
    __syncthreads();
    int at = ((warp > 0) ? wsum[warp - 1] : 0) + s - used;
    const int runs = min(wsum[7], MaxRuns);
    for (int r = begin; r < end; ++r) {
        if (shared.rows[r] != 0) {
            if (at < MaxRuns) shared.run[at] = (unsigned short)r;
            ++at;
        }
    }
    __syncthreads();
    return {shared, runs};
}

// Warp = (quarter of the dims, tile of 16 queries), 256 threads; query = row * 8 + head. A quarter keeps the
// queries, keys and sums of one warp in registers.
template <class Query, class Cache, class TokenBase, class Keys, class Result>
FTT_DEVICE_INLINE void rows4_heads8(
    const Query *query, long long query_row, long long query_head, const Cache *cache, TokenBase token_base,
    long long value_offset, const Keys &key_set, float scale, Result *result, long long result_row,
    long long result_head, Shared &shared) {
    static_assert(__is_same(Cache, _Float16), "the matrix cores require an FP16 (_Float16) cache");
    const int thread = (int)threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int column = lane & 15, upper = lane >> 4, tile = warp & 1, side = warp >> 1;
    const int own = tile * 16 + column;
    half16 high[4];
    float8 total[4];
    const Query *const own_query = query + (own >> 3) * query_row + (own & 7) * query_head + side * 64;
FTT_UNROLL
    for (int c = 0; c < 4; ++c) {
FTT_UNROLL
        for (int d = 0; d < 16; ++d) {
            high[c][d] = (_Float16)ftt::to_float(own_query[c * 16 + d]);
        }
        total[c] = (float8)(0.0f);
    }
    const float scale_log2 = scale * 1.4426950408889634f;
    float maximum = -__builtin_inff(), sum = 0.0f;
    const int row = own >> 3, keys = key_set.count();
    for (int first = 0; first < keys; first += 16) {
        const long long tok_off = token_base(key_set.token(first + column));
        {   // The values of 16 keys, transposed: [dim][key].
            const int key = column;
FTT_UNROLL
            for (int part = warp * 2 + upper; part < 32; part += 16) {
                const half8 *at = reinterpret_cast<const half8 *>(
                    cache + tok_off + value_offset + part * 8);
                const half8 run = *at;
FTT_UNROLL
                for (int d = 0; d < 8; ++d) shared.value[part * 8 + d][key] = run.at[d];
            }
        }
        // The matrix cores do not round their accumulator to nearest: short chains, joined by FP32 adds.
        // Keys are the left operand, so a query's thread already holds its scores of every other key.
        float8 parts[2];
FTT_UNROLL
        for (int c = 0; c < 2; ++c) parts[c] = (float8)(0.0f);
        const half16 *const key = reinterpret_cast<const half16 *>(cache + tok_off + side * 64);
FTT_UNROLL
        for (int c = 0; c < 4; ++c) {
            parts[c >> 1] = wmma(key[c], high[c], parts[c >> 1]);
        }
        const float8 score = parts[0] + parts[1];
FTT_UNROLL
        for (int e = 0; e < 8; ++e) shared.score[side][e][tile][lane] = score[e];
        __syncthreads();
        float s[8], best = maximum;
        bool visible[8];
FTT_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int at = k * 2 + upper;
            visible[k] = key_set.visible(first + at, row);
            s[k] = visible[k] ? ((shared.score[0][k][tile][lane] + shared.score[1][k][tile][lane])
                + (shared.score[2][k][tile][lane] + shared.score[3][k][tile][lane])) * scale_log2 : -__builtin_inff();
            best = fmaxf(best, s[k]);
        }
        best = fmaxf(best, __shfl_xor(best, 16));
        const float offset = best == -__builtin_inff() ? 0.0f : best;
        const float keep = sum > 0.0f ? exp2f(maximum - offset) : 0.0f;
        maximum = best;
        half16 weight_high;
        float added = 0.0f, weight[16];
FTT_UNROLL
        for (int k = 0; k < 8; ++k) {
            const float mine = visible[k] ? exp2f(s[k] - offset) : 0.0f;
            const float other = __shfl_xor(mine, 16);
            weight[k * 2] = upper ? other : mine;
            weight[k * 2 + 1] = upper ? mine : other;
        }
FTT_UNROLL
        for (int k = 0; k < 8; ++k) added += weight[k] + weight[8 + k];
FTT_UNROLL
        for (int k = 0; k < 16; ++k) weight_high[k] = (_Float16)weight[k];
        sum = sum * keep + added;
FTT_UNROLL
        for (int c = 0; c < 4; ++c) {
            const half16 v = *reinterpret_cast<const half16 *>(shared.value[side * 64 + c * 16 + column]);
            total[c] = total[c] * keep + wmma(v, weight_high, (float8)(0.0f));
        }
        __syncthreads();
    }
    const float inverse = 1.0f / fmaxf(sum, 1e-20f);
    Result *const out = result + (own >> 3) * result_row + (own & 7) * result_head + side * 64;
FTT_UNROLL
    for (int c = 0; c < 4; ++c)
FTT_UNROLL
        for (int e = 0; e < 8; ++e) out[c * 16 + e * 2 + upper] = ftt::store_as(out, total[c][e] * inverse);
}

}  // namespace ftt::dense_attention_wmma
