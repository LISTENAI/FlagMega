/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../ftt.h"

// Q4_0X8: eight GGML Q4_0 blocks packed as one 144-byte block of 256 elements,
// 8 FP16 scales followed by 128 code bytes. Segment p (32 bytes) holds group
// 2p in the low nibbles and group 2p+1 in the high nibbles; the stored code is
// biased by 8. Activations use ggml's Q8_1 rule: one FP16-rounded scale and
// the scaled code sum per 32 elements.
namespace ftt {
namespace q4_0x8 {

constexpr int block_bytes = 144;

#if defined(FTT_ARCH_AMD)
typedef int vec4i __attribute__((ext_vector_type(4)));

FTT_DEVICE_INLINE int dot4(int codes, int values, int accumulator) {
#if defined(FTT_DEVICE_PASS)
    return __builtin_amdgcn_sudot4(true, codes, true, values, accumulator, false);
#else
    (void)codes; (void)values;
    return accumulator;
#endif
}

FTT_DEVICE_INLINE float half_bits(unsigned int bits) {
    const unsigned short narrow = static_cast<unsigned short>(bits);
    _Float16 value;
    __builtin_memcpy(&value, &narrow, sizeof(value));
    return static_cast<float>(value);
}

// One warp quantizes one 32-element group.
template <class Words, class Scales>
FTT_DEVICE_INLINE void quantize_group(float value, Words *words, Scales *scale, Scales *sum) {
#if defined(FTT_DEVICE_PASS)
    const int lane = arch::lane_id();
    const float maximum = arch::warp_reduce_max(__builtin_fabsf(value));
    const float raw = maximum * (1.0f / 127.0f);
    const int code = static_cast<int>(__builtin_roundf(value / (raw > 0.0f ? raw : 1.0f)));
    unsigned int word = 0;
    FTT_UNROLL
    for (int byte = 0; byte < 4; ++byte)
        word |= (static_cast<unsigned int>(__shfl(code, (lane * 4 + byte) & 31, 32)) & 255u) << (8 * byte);
    if (lane < 8)
        words[lane] = static_cast<int>(word);
    int total = code;
    FTT_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_xor(total, offset, 32);
    if (lane == 0) {
        const float rounded = static_cast<float>(static_cast<_Float16>(raw));
        *scale = rounded;
        *sum = static_cast<float>(total) * rounded;
    }
#endif
}

// The whole CTA quantizes K elements into (words, scales, sums).
template <int K, class T, class Words, class Scales>
FTT_DEVICE_INLINE void quantize(const T *source, Words *words, Scales *scales, Scales *sums, int warps) {
    const int lane = arch::lane_id();
    for (int group = arch::warp_id(); group < K / 32; group += warps)
        quantize_group(to_float(source[group * 32 + lane]), words + group * 8, scales + group, sums + group);
}

// Shared quantized activation: words[K / 4], scales[K / 32], sums[K / 32] in
// resident-grid scratch. The producer publishes it in the epoch that writes the
// float value, so the next grid barrier also releases it to every consumer.
template <int K>
FTT_DEVICE_INLINE void publish_group(float value, unsigned char *region, dim_t group) {
    int *const words = reinterpret_cast<int *>(region);
    float *const scales = reinterpret_cast<float *>(region + K);
    quantize_group(value, words + group * 8, scales + group, scales + K / 32 + group);
}

// Sums N values over the warp in one tree: after log2(N) levels every lane carries the sum of one value,
// so eight sums take 9 exchanges instead of 40. Each sum adds in warp_reduce_sum's order.
// Lane l returns the sum of value `reduced_index<N>(l)`.
template <int N>
FTT_DEVICE_INLINE float warp_reduce_sums(float (&values)[N]) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8, "A reduction tree holds 1, 2, 4 or 8 sums.");
#if defined(FTT_DEVICE_PASS)
    const int lane = arch::lane_id();
    int count = N;
    FTT_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1) {
        if (count == 1) {
            values[0] += __shfl_xor(values[0], offset, 32);
            continue;
        }
        count /= 2;
        const bool low = (lane & offset) == 0;
        FTT_UNROLL
        for (int pair = 0; pair < count; ++pair) {
            const float keep = low ? values[2 * pair] : values[2 * pair + 1];
            const float give = low ? values[2 * pair + 1] : values[2 * pair];
            values[pair] = keep + __shfl_xor(give, offset, 32);
        }
    }
#endif
    return values[0];
}

template <int N>
FTT_DEVICE_INLINE int reduced_index(int lane) {
    int index = 0;
    FTT_UNROLL
    for (int bit = 0; (1 << bit) < N; ++bit) index |= ((lane >> (4 - bit)) & 1) << bit;
    return index;
}

// One lane's share of a row: 64 activation elements, held across rows.
struct Activation {
    vec4i values[4];
    float scale[2], bias[2];
};

// The same share of an activation that is not quantized.
typedef float vec4f __attribute__((ext_vector_type(4)));
struct FloatActivation {
    vec4f values[16];
};

struct Payload {
    unsigned int header;
    vec4i code[2];
};

template <class Words, class Scales>
FTT_DEVICE_INLINE Activation load_activation(const Words *words, const Scales *scales, const Scales *sums, int pair) {
    Activation result;
    const vec4i *source = reinterpret_cast<const vec4i *>(words + pair * 16);
    FTT_UNROLL
    for (int part = 0; part < 4; ++part) result.values[part] = source[part];
    FTT_UNROLL
    for (int half = 0; half < 2; ++half) {
        result.scale[half] = scales[pair * 2 + half];
        result.bias[half] = 8.0f * sums[pair * 2 + half];
    }
    return result;
}

// Loading several payloads before the first `dot` keeps them in flight together.
FTT_DEVICE_INLINE Payload load_payload(const unsigned char *row, int pair) {
    const unsigned char *block = row + (pair >> 2) * block_bytes;
    const vec4i *codes = reinterpret_cast<const vec4i *>(block + 16 + (pair & 3) * 32);
    Payload result;
    result.header = reinterpret_cast<const unsigned int *>(block)[pair & 3];
    result.code[0] = codes[0];
    result.code[1] = codes[1];
    return result;
}

FTT_DEVICE_INLINE float dot(const Payload &payload, const Activation &activation) {
    int dot_even = 0, dot_odd = 0;
    FTT_UNROLL
    for (int half = 0; half < 2; ++half)
        FTT_UNROLL
        for (int word = 0; word < 4; ++word) {
            dot_even = dot4(payload.code[half][word] & 0x0f0f0f0f, activation.values[half][word], dot_even);
            dot_odd = dot4((payload.code[half][word] >> 4) & 0x0f0f0f0f, activation.values[half + 2][word], dot_odd);
        }
    return half_bits(payload.header & 0xffffu) * (static_cast<float>(dot_even) * activation.scale[0] - activation.bias[0])
         + half_bits(payload.header >> 16) * (static_cast<float>(dot_odd) * activation.scale[1] - activation.bias[1]);
}

template <class T>
FTT_DEVICE_INLINE FloatActivation load_activation(const T *source, int pair) {
    FloatActivation result;
    if constexpr (sizeof(T) == sizeof(float)) {
        const vec4f *values = reinterpret_cast<const vec4f *>(source + pair * 64);
        FTT_UNROLL
        for (int part = 0; part < 16; ++part) result.values[part] = values[part];
    } else {
        FTT_UNROLL
        for (int index = 0; index < 64; ++index) result.values[index / 4][index % 4] = to_float(source[pair * 64 + index]);
    }
    return result;
}

FTT_DEVICE_INLINE float dot(const Payload &payload, const FloatActivation &activation) {
    float even = 0.0f, odd = 0.0f;
    FTT_UNROLL
    for (int half = 0; half < 2; ++half)
        FTT_UNROLL
        for (int word = 0; word < 4; ++word) {
            const unsigned int low = payload.code[half][word] & 0x0f0f0f0f, high = (payload.code[half][word] >> 4) & 0x0f0f0f0f;
            FTT_UNROLL
            for (int byte = 0; byte < 4; ++byte) {
                even += (static_cast<float>((low >> (8 * byte)) & 255u) - 8.0f) * activation.values[half * 4 + word][byte];
                odd += (static_cast<float>((high >> (8 * byte)) & 255u) - 8.0f) * activation.values[half * 4 + word + 8][byte];
            }
        }
    return half_bits(payload.header & 0xffffu) * even + half_bits(payload.header >> 16) * odd;
}
#endif

} // namespace q4_0x8
} // namespace ftt
