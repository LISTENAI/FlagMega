/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

struct packed_row_shard {
    const uint8_t *data;
    size_t row_end;
};

int gather_verify_packed_rows(
    const int64_t *tokens, size_t token_count, const int64_t *context, size_t context_size,
    int64_t eos, const int64_t *multipliers, const int64_t *sizes, const int64_t *offsets,
    size_t heads_per_ngram, const struct packed_row_shard *shards, size_t shard_count,
    size_t ple_stride, const uint8_t *embedding, size_t vocab_size, size_t embedding_stride,
    int64_t padding, int32_t *ids, uint8_t *ple_out, uint8_t *embedding_out)
{
    for (size_t t = 0; t < token_count; ++t) {
        int64_t token = tokens[t];
        if (token < 0 || (uint64_t)token >= vocab_size || token > INT32_MAX)
            return 0;
        ids[t] = (int32_t)token;
        if (token == padding)
            memset(embedding_out, 0, embedding_stride);
        else
            memcpy(embedding_out, embedding + (size_t)token * embedding_stride, embedding_stride);
        embedding_out += embedding_stride;

        uint64_t hash = (uint64_t)token * (uint64_t)multipliers[0];
        int boundary = 0;
        for (size_t distance = 1; distance <= context_size; ++distance) {
            int64_t previous = t >= distance ? tokens[t - distance] : context[context_size - (distance - t)];
            boundary |= previous == eos;
            hash ^= (uint64_t)(boundary ? eos : previous) * (uint64_t)multipliers[distance];
            size_t first_head = (distance - 1) * heads_per_ngram;
            for (size_t head = first_head; head < first_head + heads_per_ngram; ++head) {
                uint64_t size = (uint64_t)sizes[head];
                /* Python's signed modulo with a positive divisor, including INT64_MIN. */
                uint64_t rem = hash <= INT64_MAX ? hash % size : size - 1 - (~hash % size);
                uint64_t row = (uint64_t)offsets[head] + rem;
                size_t shard = 0, row_start = 0;
                while (shard < shard_count && row >= shards[shard].row_end)
                    row_start = shards[shard++].row_end;
                if (shard == shard_count)
                    return 0;
                memcpy(ple_out, shards[shard].data + (row - row_start) * ple_stride, ple_stride);
                ple_out += ple_stride;
            }
        }
    }
    return 1;
}

static float decode_binary16(uint16_t half)
{
    unsigned int exponent = (half >> 10) & 31, significand = half & 1023;
    if (exponent == 0) {
        float value = ldexpf((float)significand, -24);
        return half & 0x8000 ? -value : value;
    }
    uint32_t bits = ((uint32_t)(half & 0x8000) << 16)
        | ((uint32_t)(exponent == 31 ? 255 : exponent + 112) << 23) | ((uint32_t)significand << 13);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

void dequant_q8_0_row_to_bf16(const uint8_t *packed, uint8_t *result, size_t blocks)
{
    for (size_t block = 0; block < blocks; ++block, packed += 34) {
        float scale = decode_binary16((uint16_t)(packed[0] | (packed[1] << 8)));
        for (size_t i = 2; i < 34; ++i) {
            int code = (int)packed[i] - (packed[i] >= 128 ? 256 : 0);
            float value = scale * (float)code;
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            uint16_t rounded = (bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000)
                ? 0x7fc0 : (uint16_t)((bits + UINT32_C(0x7fff) + ((bits >> 16) & 1)) >> 16);
            *result++ = (uint8_t)rounded;
            *result++ = (uint8_t)(rounded >> 8);
        }
    }
}

static struct {
    int (*copy)(uint64_t, const void *, size_t, void *);
    int (*record)(void *, void *);
    int (*wait)(void *, void *, unsigned int);
    int (*launch)(void *, void *);
} cuda_submit;

static void init_cuda_submit(void)
{
    void *driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (driver == NULL)
        return;
    cuda_submit.copy = dlsym(driver, "cuMemcpyHtoDAsync_v2");
    cuda_submit.record = dlsym(driver, "cuEventRecord");
    cuda_submit.wait = dlsym(driver, "cuStreamWaitEvent");
    cuda_submit.launch = dlsym(driver, "cuGraphLaunch");
}

int dflash_cuda_submit_available(void)
{
    static pthread_once_t initialized = PTHREAD_ONCE_INIT;
    pthread_once(&initialized, init_cuda_submit);
    return cuda_submit.copy && cuda_submit.record && cuda_submit.wait && cuda_submit.launch;
}

int dflash_copy_submit(uint64_t dst, const void *src, size_t size, void *stream,
                       void *after, void *ready, void *graph)
{
    int status = after ? cuda_submit.wait(stream, after, 0) : 0;
    if (!status)
        status = cuda_submit.copy(dst, src, size, stream);
    if (!status)
        status = cuda_submit.record(ready, stream);
    if (!status && graph)
        status = cuda_submit.launch(graph, stream);
    return status;
}

int dflash_commit_submit(void *stream, void *producer, void *previous, void *graph, void *done, void *latest)
{
    int status = producer ? cuda_submit.wait(stream, producer, 0) : 0;
    if (!status && previous)
        status = cuda_submit.wait(stream, previous, 0);
    if (!status)
        status = cuda_submit.launch(graph, stream);
    if (!status)
        status = cuda_submit.record(done, stream);
    if (!status)
        status = cuda_submit.record(latest, stream);
    return status;
}

int dflash_anchor_and_draft_launch(uint64_t dst, uint8_t *host, size_t size, const uint8_t *table,
                                   size_t blocks, int32_t padding, int32_t *words, int32_t token, int32_t position,
                                   void *stream, void *previous, void *graph, void *visible)
{
    if (token == padding)
        memset(host, 0, size);
    else
        dequant_q8_0_row_to_bf16(table + (size_t)token * blocks * 34, host, blocks);
    words[0] = token;
    words[1] = position;
    int status = cuda_submit.wait(stream, previous, 0);
    if (!status)
        status = cuda_submit.copy(dst, host, size, stream);
    if (!status)
        status = cuda_submit.launch(graph, stream);
    if (!status)
        status = cuda_submit.record(visible, stream);
    if (!status)
        status = cuda_submit.record(previous, stream);
    return status;
}

struct verify_row_tables {
    const int64_t *multipliers, *sizes, *offsets;
    const struct packed_row_shard *shards;
    const uint8_t *embedding;
    size_t heads, shard_count, ple_stride, vocab_size, embedding_stride, context_size;
    int64_t eos, padding;
};

int dflash_verify_submit(const struct verify_row_tables *tables, const int64_t *tokens, size_t count,
                         const int64_t *context, uint64_t dst, uint8_t *host, size_t size,
                         size_t ple_offset, size_t embedding_offset, void *stream, void *ready, void *graph)
{
    if (!gather_verify_packed_rows(tokens, count, context, tables->context_size, tables->eos,
                                  tables->multipliers, tables->sizes, tables->offsets, tables->heads,
                                  tables->shards, tables->shard_count, tables->ple_stride, tables->embedding,
                                  tables->vocab_size, tables->embedding_stride, tables->padding,
                                  (int32_t *)host, host + ple_offset, host + embedding_offset))
        return -1;
    return dflash_copy_submit(dst, host, size, stream, NULL, ready, graph);
}

int dflash_verify_submit_chain(const struct verify_row_tables *tables, const int64_t *tokens, size_t count,
                               const int64_t *context, uint64_t dst, uint8_t *host, size_t size,
                               size_t ple_offset, size_t embedding_offset, void *stream, void *ready,
                               void *unpack, void *verify, void *taps, void *head, void *visible)
{
    int status = dflash_verify_submit(tables, tokens, count, context, dst, host, size,
                                      ple_offset, embedding_offset, stream, ready, unpack);
    if (!status)
        status = cuda_submit.launch(verify, stream);
    if (!status)
        status = cuda_submit.record(taps, stream);
    if (!status)
        status = cuda_submit.launch(head, stream);
    if (!status)
        status = cuda_submit.record(visible, stream);
    return status;
}

#define TOKEN_TILE 8
#define ROW_TILE 64
#define FLAG_STRIDE 16

#if !defined(__AVX2__) || !defined(__F16C__)
static const float e2m1[16] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6
};
#endif

struct projection {
    const uint8_t *weights, *scales;
    float global;
};

static struct projection projection(const uint8_t *weights, int rows, int width)
{
    struct projection p = {weights, weights + (size_t)rows * (width / 2), 0};
    memcpy(&p.global, p.scales + (size_t)rows * (width / 16), sizeof(p.global));
    return p;
}

#ifdef __AVX2__
#ifndef __F16C__
static inline __m256 unpack8(const uint8_t *bytes, float scale)
{
    uint32_t packed;
    memcpy(&packed, bytes, sizeof(packed));
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i codes = _mm256_srlv_epi32(_mm256_set1_epi32((int)packed), shifts);
    const __m256 magnitude = _mm256_permutevar8x32_ps(_mm256_loadu_ps(e2m1), codes);
    const __m256i signs = _mm256_slli_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(8)), 28);
    return _mm256_mul_ps(_mm256_xor_ps(magnitude, _mm256_castsi256_ps(signs)), _mm256_set1_ps(scale));
}
#endif

static inline void unpack16(const uint8_t *bytes, float scale, __m256 *lo, __m256 *hi)
{
#ifdef __F16C__
    /* E2M1 values fit in the high byte of binary16. Decode both halves
     * from one packed load and table shuffle before widening to FP32. */
    const __m128i high_bytes = _mm_setr_epi8(
        0x00, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46,
        -128, -72, -68, -66, -64, -62, -60, -58);
    const __m128i packed = _mm_loadl_epi64((const __m128i *)bytes);
    const __m128i nibbles = _mm_unpacklo_epi8(packed, _mm_srli_epi16(packed, 4));
    const __m128i values = _mm_shuffle_epi8(high_bytes, _mm_and_si128(nibbles, _mm_set1_epi8(15)));
    const __m128i zero = _mm_setzero_si128();
    const __m256 factor = _mm256_set1_ps(scale);
    *lo = _mm256_mul_ps(_mm256_cvtph_ps(_mm_unpacklo_epi8(zero, values)), factor);
    *hi = _mm256_mul_ps(_mm256_cvtph_ps(_mm_unpackhi_epi8(zero, values)), factor);
#else
    *lo = unpack8(bytes, scale);
    *hi = unpack8(bytes + 4, scale);
#endif
}

static inline __m256 accumulate(__m256 weights, __m256 input, __m256 sum)
{
#ifdef __FMA__
    return _mm256_fmadd_ps(weights, input, sum);
#else
    return _mm256_add_ps(sum, _mm256_mul_ps(weights, input));
#endif
}

static inline float reduce8(__m256 values)
{
    __m128 pair = _mm_add_ps(_mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    pair = _mm_hadd_ps(pair, pair);
    return _mm_cvtss_f32(_mm_hadd_ps(pair, pair));
}
#endif

static inline __attribute__((always_inline))
void project_row(struct projection p, int row, int width, const float *scale_values,
                 const float *const *inputs, int count, int tile, float *result)
{
    const int groups = width / 16;
    const uint8_t *packed = p.weights + (size_t)row * (width / 2);
    const uint8_t *codes = p.scales + (size_t)row * groups;
#ifdef __AVX2__
    __m256 sum[TOKEN_TILE];
    #pragma GCC unroll 8
    for (int t = 0; t < tile; ++t)
        sum[t] = _mm256_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        const float scale = scale_values[codes[g]];
        __m256 lo, hi;
        unpack16(packed + 8 * g, scale, &lo, &hi);
        #pragma GCC unroll 8
        for (int t = 0; t < tile; ++t) {
            if (t < count) {
                const float *block = inputs[t] + 16 * g;
                sum[t] = accumulate(lo, _mm256_loadu_ps(block), sum[t]);
                sum[t] = accumulate(hi, _mm256_loadu_ps(block + 8), sum[t]);
            }
        }
    }
    #pragma GCC unroll 8
    for (int t = 0; t < tile; ++t)
        if (t < count)
            result[t] = reduce8(sum[t]) * p.global;
#else
    float sum[TOKEN_TILE] = {0};
    for (int k = 0; k < width; ++k) {
        const unsigned code = (packed[k / 2] >> (4 * (k % 2))) & 15;
        const float w = e2m1[code] * scale_values[codes[k / 16]];
        for (int t = 0; t < count; ++t)
            sum[t] += w * inputs[t][k];
    }
    for (int t = 0; t < count; ++t)
        result[t] = sum[t] * p.global;
    (void)tile;
#endif
}

static inline void dot_row(struct projection p, int row, int width, const float *scale_values,
                           const float *const *inputs, int count, float *result)
{
    if (count == 1)
        project_row(p, row, width, scale_values, inputs, 1, 1, result);
    else if (count == 2)
        project_row(p, row, width, scale_values, inputs, 2, 2, result);
    else if (count <= 4)
        project_row(p, row, width, scale_values, inputs, count, 4, result);
    else
        project_row(p, row, width, scale_values, inputs, count, TOKEN_TILE, result);
}

#ifdef __AVX2__
static inline __attribute__((always_inline))
void dot_pair(struct projection gate, struct projection up, int row, int width, const float *scale_values,
              const float *const *inputs, int count, int tile, float *gates, float *ups)
{
    const int groups = width / 16;
    const size_t packed_offset = (size_t)row * (width / 2);
    const size_t scale_offset = (size_t)row * groups;
    __m256 gsum[4], usum[4];
    #pragma GCC unroll 4
    for (int t = 0; t < tile; ++t)
        gsum[t] = usum[t] = _mm256_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        const size_t offset = packed_offset + 8 * g;
        const float gscale = scale_values[gate.scales[scale_offset + g]];
        const float uscale = scale_values[up.scales[scale_offset + g]];
        __m256 g0, g1, u0, u1;
        unpack16(gate.weights + offset, gscale, &g0, &g1);
        unpack16(up.weights + offset, uscale, &u0, &u1);
        #pragma GCC unroll 4
        for (int t = 0; t < tile; ++t) {
            if (t < count) {
                const __m256 lo = _mm256_loadu_ps(inputs[t] + 16 * g);
                const __m256 hi = _mm256_loadu_ps(inputs[t] + 16 * g + 8);
                gsum[t] = accumulate(g1, hi, accumulate(g0, lo, gsum[t]));
                usum[t] = accumulate(u1, hi, accumulate(u0, lo, usum[t]));
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        gates[t] = reduce8(gsum[t]) * gate.global;
        ups[t] = reduce8(usum[t]) * up.global;
    }
}
#endif

static inline int minimum(int left, int right)
{
    return left < right ? left : right;
}

static int tiles(int rows)
{
    return (rows - 1) / ROW_TILE + 1;
}

static int gate_tile_rows(int rows, int experts, int threads)
{
    const int tiles_per_expert = (threads - 1) / experts + 1;
    return minimum(ROW_TILE, (rows - 1) / tiles_per_expert + 1);
}

static void gate_up_tile(const uint8_t *slot, size_t up_offset, const float *scales,
                         const float *hidden, const int32_t *tokens, const float *input_globals,
                         int width, int rows, int count, float *activation, float *up, int row_begin, int row_end)
{
    struct projection g = projection(slot, rows, width);
    struct projection u = projection(slot + up_offset, rows, width);
    const float g_global = g.global, u_global = u.global;
    if (input_globals)
        g.global = u.global = 1.f;
    for (int start = 0; start < count; start += TOKEN_TILE) {
        const int size = minimum(count - start, TOKEN_TILE);
        const float *inputs[TOKEN_TILE];
        float gate_scale[TOKEN_TILE], up_scale[TOKEN_TILE];
        for (int t = 0; t < size; ++t) {
            const int token = tokens ? tokens[start + t] : start + t;
            inputs[t] = hidden + (size_t)token * width;
            if (input_globals) {
                gate_scale[t] = input_globals[token] * g_global;
                up_scale[t] = input_globals[token] * u_global;
            }
        }
        for (int row = row_begin; row < row_end; ++row) {
            float gates[TOKEN_TILE], ups[TOKEN_TILE];
#ifdef __AVX2__
            if (size == 1)
                dot_pair(g, u, row, width, scales, inputs, 1, 1, gates, ups);
            else if (size == 2)
                dot_pair(g, u, row, width, scales, inputs, 2, 2, gates, ups);
            else if (size <= 4)
                dot_pair(g, u, row, width, scales, inputs, size, 4, gates, ups);
            else if (size == TOKEN_TILE) {
                dot_pair(g, u, row, width, scales, inputs, 4, 4, gates, ups);
                dot_pair(g, u, row, width, scales, inputs + 4, 4, 4, gates + 4, ups + 4);
            } else
#endif
            {
                dot_row(g, row, width, scales, inputs, size, gates);
                dot_row(u, row, width, scales, inputs, size, ups);
            }
            for (int t = 0; t < size; ++t) {
                const size_t index = (size_t)(start + t) * rows + row;
                if (input_globals) {
                    gates[t] *= gate_scale[t];
                    ups[t] *= up_scale[t];
                }
                activation[index] = (gates[t] / (1.f + expf(-gates[t]))) * ups[t];
                if (up)
                    up[index] = ups[t];
            }
        }
    }
}

static void down_tile(const uint8_t *weights, const float *scales, const float *activation,
                      int count, int width, int inner, float *out, const int32_t *tokens,
                      const float *scores, const float *input_globals, int write_parts, int row_begin, int row_end)
{
    struct projection p = projection(weights, width, inner);
    const float weight_global = p.global;
    if (input_globals)
        p.global = 1.f;
    for (int start = 0; start < count; start += TOKEN_TILE) {
        const int size = minimum(count - start, TOKEN_TILE);
        const float *inputs[TOKEN_TILE];
        float route_scale[TOKEN_TILE];
        for (int t = 0; t < size; ++t) {
            inputs[t] = activation + (size_t)(start + t) * inner;
            if (write_parts)
                route_scale[t] = input_globals
                    ? (input_globals[start + t] * weight_global) * scores[start + t] : scores[start + t];
        }
        for (int row = row_begin; row < row_end; ++row) {
            float values[TOKEN_TILE];
            dot_row(p, row, inner, scales, inputs, size, values);
            for (int t = 0; t < size; ++t) {
                if (write_parts)
                    out[(size_t)tokens[start + t] * width + row] = route_scale[t] * values[t];
                else if (tokens)
                    out[(size_t)tokens[start + t] * width + row] += scores[start + t] * values[t];
                else
                    out[(size_t)(start + t) * width + row] = values[t];
            }
        }
    }
}

void cpu_nvfp4_experts(const uint8_t *bank, const int64_t *offsets, const int32_t *ends,
                       const float *scale_values, const float *input, float *gate, float *up,
                       float *output, int experts, int width, int intermediate, int threads,
                       size_t up_offset, size_t down_offset)
{
    if (experts <= 0)
        return;
    const int gate_tile = gate_tile_rows(intermediate, experts, threads);
    const int gt = (intermediate - 1) / gate_tile + 1;
    const int dt = tiles(width);
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for (int job = 0; job < experts * gt; ++job) {
            const int e = job / gt, row = job % gt * gate_tile, begin = ends[e];
            const size_t inner_start = (size_t)begin * intermediate;
            gate_up_tile(bank + offsets[e], up_offset, scale_values, input + (size_t)begin * width,
                         NULL, NULL, width, intermediate, ends[e + 1] - begin, gate + inner_start,
                         up + inner_start, row, minimum(row + gate_tile, intermediate));
        }
        #pragma omp for schedule(static)
        for (int job = 0; job < experts * dt; ++job) {
            const int e = job / dt, row = job % dt * ROW_TILE, begin = ends[e];
            down_tile(bank + offsets[e] + down_offset, scale_values, gate + (size_t)begin * intermediate,
                      ends[e + 1] - begin, width, intermediate, output + (size_t)begin * width,
                      NULL, NULL, NULL, 0, row, minimum(row + ROW_TILE, width));
        }
    }
}

/* The publisher owns one plan/hidden buffer until the consumer finishes the
 * current layer. The release/acquire doorbell and done words transfer ownership.
 * The plan consists of two counts, offsets[R] (int64), ends[R+1], tokens[R],
 * scores[R] (float32), and expert IDs or output route indices[R] (int32),
 * with R = max_tokens * top_k.
 */
#define MAX_STEP_MISSES 256

struct ring {
    const uint8_t *bank;
    size_t bank_bytes, slot_bytes, up_offset, down_offset;
    const float *scales, *hidden;
    const int32_t *plan;
    float *output, *activation, *quantized_hidden, *hidden_globals, *activation_globals;
    const uint32_t *doorbell;
    uint32_t *done, *abort;
    const int32_t *ends, *tokens, *ids;
    int record_misses, miss_count, quantize, write_parts, active_tokens;
    int32_t misses[MAX_STEP_MISSES][3];
    const float *scores;
    int width, inner, layers, max_tokens, capacity, threads, experts, gate_tile;
    unsigned generation;
    int phase, remaining;
    pthread_t coordinator;
    struct worker *workers;
};

struct worker {
    struct ring *ring;
    pthread_t thread;
    int id, cpu;
};

static void pause_cpu(unsigned *spins)
{
    if (*spins >= 100000) {
        const struct timespec idle = {0, 50000};
        nanosleep(&idle, NULL);
    } else {
        ++*spins;
#ifdef __AVX2__
        _mm_pause();
#else
        if (*spins % 64 == 0)
            sched_yield();
#endif
    }
}

static void pin_worker(int cpu)
{
    if (cpu >= 0 && cpu < CPU_SETSIZE) {
        cpu_set_t affinity;
        CPU_ZERO(&affinity);
        CPU_SET(cpu, &affinity);
        pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
    }
}

static size_t bank_offset(const struct ring *r, int expert)
{
    uint64_t offset;
    memcpy(&offset, r->plan + 2 + 2 * expert, sizeof(offset));
    return offset;
}

static int validate_plan(struct ring *r)
{
    r->experts = r->plan[0];
    const int routes = r->plan[1];
    if (r->experts <= 0 || routes < r->experts || routes > r->capacity ||
        r->ends[0] != 0 || r->ends[r->experts] != routes)
        return 0;
    for (int e = 0; e < r->experts; ++e)
        if (r->ends[e] >= r->ends[e + 1] || bank_offset(r, e) > r->bank_bytes - r->slot_bytes)
            return 0;
    r->active_tokens = 0;
    const int write_parts = __atomic_load_n(&r->write_parts, __ATOMIC_ACQUIRE);
    for (int i = 0; i < routes; ++i) {
        if ((unsigned)r->tokens[i] >= (unsigned)r->max_tokens ||
            (write_parts && (unsigned)r->ids[i] >= (unsigned)r->capacity))
            return 0;
        if (r->active_tokens <= r->tokens[i])
            r->active_tokens = r->tokens[i] + 1;
    }
    return 1;
}

static float round_e4m3(float value, const float *values)
{
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (value > values[mid])
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo > 0) {
        const float midpoint = 0.5f * (values[lo - 1] + values[lo]);
        if (value < midpoint || (value == midpoint && (lo & 1)))
            --lo;
    }
    return values[lo];
}

/* Reconstruct E2M1 with its block scale, keeping the row scale separate when requested. */
static float quantize_row(const float *source, float *target, int width, const float *scales, int separate_global)
{
    float maximum = 0.f;
    for (int i = 0; i < width; ++i)
        maximum = fmaxf(maximum, fabsf(source[i]));
    const float global = fmaxf(maximum / 2688.f, 1e-12f);
    for (int group = 0; group < width; group += 16) {
        float peak = 0.f;
        for (int i = 0; i < 16; ++i)
            peak = fmaxf(peak, fabsf(source[group + i]));
        const float block_scale = round_e4m3(peak / (6.f * global), scales);
        const float factor = block_scale * global;
        const float inverse = factor > 0.f ? 1.f / factor : 0.f;
        for (int i = 0; i < 16; ++i) {
            const float x = source[group + i] * inverse;
            const float magnitude = fabsf(x);
            /* Boundaries between consecutive E2M1 values, with ties to even codes. */
            const float decoded = 0.5f * (magnitude > 0.25f) + 0.5f * (magnitude >= 0.75f)
                                + 0.5f * (magnitude > 1.25f) + 0.5f * (magnitude >= 1.75f)
                                + (magnitude > 2.5f) + (magnitude >= 3.5f) + 2.f * (magnitude > 5.f);
            target[group + i] = copysignf(decoded, x) * (separate_global ? block_scale : factor);
        }
    }
    return global;
}

static void ring_work(struct ring *r, int phase, int worker)
{
    const int write_parts = __atomic_load_n(&r->write_parts, __ATOMIC_ACQUIRE);
    const int separate_global = write_parts && __atomic_load_n(&r->quantize, __ATOMIC_ACQUIRE);
    if (phase == 3) {
        for (int row = worker; row < r->active_tokens; row += r->threads)
            r->hidden_globals[row] = quantize_row(
                r->hidden + (size_t)row * r->width, r->quantized_hidden + (size_t)row * r->width,
                r->width, r->scales, separate_global);
    } else if (phase == 4) {
        for (int row = worker; row < r->ends[r->experts]; row += r->threads) {
            float *activation = r->activation + (size_t)row * r->inner;
            r->activation_globals[row] = quantize_row(activation, activation, r->inner, r->scales, separate_global);
        }
    } else if (phase == 1) {
        const float *hidden = __atomic_load_n(&r->quantize, __ATOMIC_ACQUIRE) ? r->quantized_hidden : r->hidden;
        const int per_expert = (r->inner - 1) / r->gate_tile + 1;
        for (int job = worker; job < r->experts * per_expert; job += r->threads) {
            const int e = job / per_expert, row = job % per_expert * r->gate_tile, begin = r->ends[e];
            gate_up_tile(r->bank + bank_offset(r, e), r->up_offset, r->scales, hidden,
                         r->tokens + begin, separate_global ? r->hidden_globals : NULL,
                         r->width, r->inner, r->ends[e + 1] - begin,
                         r->activation + (size_t)begin * r->inner, NULL,
                         row, minimum(row + r->gate_tile, r->inner));
        }
    } else {
        /* An output tile has one writer even when several experts share tokens. */
        for (int job = worker; job < tiles(r->width); job += r->threads) {
            const int row = job * ROW_TILE, end = minimum(row + ROW_TILE, r->width);
            for (int t = 0; !write_parts && t < r->max_tokens; ++t)
                memset(r->output + (size_t)t * r->width + row, 0, (end - row) * sizeof(float));
            for (int e = 0; e < r->experts; ++e) {
                const int begin = r->ends[e];
                down_tile(r->bank + bank_offset(r, e) + r->down_offset, r->scales,
                          r->activation + (size_t)begin * r->inner, r->ends[e + 1] - begin,
                          r->width, r->inner, r->output, (write_parts ? r->ids : r->tokens) + begin,
                          r->scores + begin, separate_global ? r->activation_globals + begin : NULL,
                          write_parts, row, end);
            }
        }
    }
}

static void *ring_worker(void *argument)
{
    struct worker *w = argument;
    struct ring *r = w->ring;
    unsigned seen = 0, spins = 0;
    pin_worker(w->cpu);
    for (;;) {
        const unsigned generation = __atomic_load_n(&r->generation, __ATOMIC_ACQUIRE);
        if (generation == seen) {
            pause_cpu(&spins);
            continue;
        }
        if (!r->phase)
            return NULL;
        seen = generation;
        spins = 0;
        ring_work(r, r->phase, w->id);
        __atomic_sub_fetch(&r->remaining, 1, __ATOMIC_ACQ_REL);
    }
}

static void ring_phase(struct ring *r, int phase)
{
    r->phase = phase;
    __atomic_store_n(&r->remaining, r->threads - 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&r->generation, 1, __ATOMIC_RELEASE);
    ring_work(r, phase, 0);
    unsigned spins = 0;
    while (__atomic_load_n(&r->remaining, __ATOMIC_ACQUIRE))
        pause_cpu(&spins);
}

static void ring_quantize(struct ring *r, int phase, int rows)
{
    /* With only one row, no other worker participates in this phase. */
    if (rows <= 1)
        ring_work(r, phase, 0);
    else
        ring_phase(r, phase);
}

static void *ring_coordinator(void *argument)
{
    struct worker *w = argument;
    struct ring *r = w->ring;
    int first = 0;
    unsigned spins = 0;
    pin_worker(w->cpu);
    while (!__atomic_load_n(r->abort, __ATOMIC_ACQUIRE)) {
        int layer = first;
        for (int i = 0; i < r->layers; ++i) {
            const int index = layer * FLAG_STRIDE;
            const uint32_t token = __atomic_load_n(r->doorbell + index, __ATOMIC_ACQUIRE);
            if (token != __atomic_load_n(r->done + index, __ATOMIC_RELAXED)) {
                if (!validate_plan(r)) {
                    __atomic_store_n(r->abort, 1, __ATOMIC_RELEASE);
                    return NULL;
                }
                if (__atomic_load_n(&r->record_misses, __ATOMIC_RELAXED)) {
                    int count = __atomic_load_n(&r->miss_count, __ATOMIC_RELAXED);
                    for (int e = 0; e < r->experts && count < MAX_STEP_MISSES; ++e) {
                        r->misses[count][0] = layer;
                        r->misses[count][1] = r->ids[e];
                        r->misses[count][2] = r->ends[e + 1] - r->ends[e];
                        ++count;
                    }
                    __atomic_store_n(&r->miss_count, count, __ATOMIC_RELEASE);
                }
                r->gate_tile = gate_tile_rows(r->inner, r->experts, r->threads);
                const int quantize = __atomic_load_n(&r->quantize, __ATOMIC_ACQUIRE);
                if (quantize)
                    ring_quantize(r, 3, r->active_tokens);
                ring_phase(r, 1);
                if (quantize)
                    ring_quantize(r, 4, r->ends[r->experts]);
                ring_phase(r, 2);
                __atomic_store_n(r->done + index, token, __ATOMIC_RELEASE);
                first = (layer + 1) % r->layers;
                spins = 0;
                break;
            }
            layer = (layer + 1) % r->layers;
        }
        pause_cpu(&spins);
    }
    return NULL;
}

static void join_workers(struct ring *r, int threads)
{
    r->phase = 0;
    __atomic_add_fetch(&r->generation, 1, __ATOMIC_RELEASE);
    for (int i = 1; i < threads; ++i)
        pthread_join(r->workers[i].thread, NULL);
    free(r->workers);
    free(r->activation);
    free(r->quantized_hidden);
    free(r->hidden_globals);
    free(r->activation_globals);
    free(r);
}

struct ring *cpu_nvfp4_ring_create(const uint8_t *bank, size_t bank_bytes, size_t slot_bytes,
                                  size_t up_offset, size_t down_offset, const float *scales,
                                  const float *hidden, const int32_t *plan, float *output,
                                  const uint32_t *doorbell, uint32_t *done, uint32_t *abort,
                                  int layers, int max_tokens, int top_k, int width, int inner,
                                  int threads, const int32_t *cpus)
{
    if (layers <= 0 || max_tokens <= 0 || top_k <= 0 || max_tokens > INT_MAX / top_k ||
        width <= 0 || width % 16 || inner <= 0 || inner % 16 || threads <= 0 || bank_bytes < slot_bytes)
        return NULL;
    struct ring *r = calloc(1, sizeof(*r));
    if (!r)
        return NULL;
    const int capacity = max_tokens * top_k;
    *r = (struct ring){
        .bank = bank, .bank_bytes = bank_bytes, .slot_bytes = slot_bytes,
        .up_offset = up_offset, .down_offset = down_offset, .scales = scales,
        .hidden = hidden, .plan = plan, .output = output, .doorbell = doorbell,
        .done = done, .abort = abort, .layers = layers, .max_tokens = max_tokens,
        .width = width, .inner = inner, .capacity = capacity, .threads = threads,
        .ends = plan + 2 + 2 * capacity, .tokens = plan + 3 + 3 * capacity,
        .scores = (const float *)(plan + 3 + 4 * capacity),
        .ids = plan + 3 + 5 * capacity,
    };
    r->activation = calloc((size_t)capacity * inner, sizeof(float));
    r->workers = calloc(threads, sizeof(*r->workers));
    r->hidden_globals = calloc(max_tokens, sizeof(float));
    r->activation_globals = calloc(capacity, sizeof(float));
    if (!r->activation || !r->workers || !r->hidden_globals || !r->activation_globals) {
        join_workers(r, 1);
        return NULL;
    }
    for (int i = 0; i < threads; ++i)
        r->workers[i] = (struct worker){.ring = r, .id = i, .cpu = cpus[i]};
    for (int i = 1; i < threads; ++i) {
        if (pthread_create(&r->workers[i].thread, NULL, ring_worker, &r->workers[i])) {
            join_workers(r, i);
            return NULL;
        }
    }
    if (pthread_create(&r->coordinator, NULL, ring_coordinator, r->workers)) {
        join_workers(r, threads);
        return NULL;
    }
    return r;
}

int cpu_nvfp4_has_avx2(void)
{
#ifdef __AVX2__
    return 1;
#else
    return 0;
#endif
}

/* The consumer drains the log only after the last GPU use of the step. */
int cpu_nvfp4_ring_enable_quantization(struct ring *r)
{
    r->quantized_hidden = calloc((size_t)r->max_tokens * r->width, sizeof(float));
    if (!r->quantized_hidden)
        return 0;
    __atomic_store_n(&r->quantize, 1, __ATOMIC_RELEASE);
    return 1;
}

void cpu_nvfp4_ring_enable_route_parts(struct ring *r)
{
    __atomic_store_n(&r->write_parts, 1, __ATOMIC_RELEASE);
}

void cpu_nvfp4_ring_enable_misses(struct ring *r)
{
    __atomic_store_n(&r->record_misses, 1, __ATOMIC_RELAXED);
}

int cpu_nvfp4_ring_take_misses(struct ring *r, int32_t *output)
{
    int count = __atomic_exchange_n(&r->miss_count, 0, __ATOMIC_ACQUIRE);
    memcpy(output, r->misses, (size_t)count * sizeof(r->misses[0]));
    return count;
}

void cpu_nvfp4_ring_destroy(struct ring *r)
{
    __atomic_store_n(r->abort, 1, __ATOMIC_RELEASE);
    pthread_join(r->coordinator, NULL);
    join_workers(r, r->threads);
}
