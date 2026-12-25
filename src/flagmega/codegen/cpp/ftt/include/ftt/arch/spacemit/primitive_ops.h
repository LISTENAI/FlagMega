#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

#include "../../compiler_defs.h"

namespace ftt::arch {
FTT_DEVICE_INLINE constexpr dim_t thread_id() { return 0; }
FTT_DEVICE_INLINE constexpr dim_t block_id() { return 0; }
FTT_DEVICE_INLINE void cta_sync() {}
FTT_DEVICE_INLINE float fma_f32(float a, float b, float c) { return std::fma(a, b, c); }

template <unsigned Count, class T>
FTT_DEVICE_INLINE void load_run(T (&destination)[Count], const T *source) {
    std::memcpy(destination, source, Count * sizeof(T));
}

inline float load_half(const void *source) {
    _Float16 value;
    std::memcpy(&value, source, sizeof(value));
    return static_cast<float>(value);
}
}

namespace ftt::quantized {
enum class GGML { Q4_K, Q8_0, Q6_K, Q5_K, IQ4_NL, Q4_0 };

inline constexpr int kvalues_iq4nl[] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

template <GGML Encoding>
inline constexpr int block_elements = Encoding == GGML::Q4_K || Encoding == GGML::Q5_K
                                   || Encoding == GGML::Q6_K ? 256 : 32;

template <GGML Encoding>
inline constexpr int block_bytes = [] {
    if constexpr (Encoding == GGML::Q4_K) return 144;
    if constexpr (Encoding == GGML::Q5_K) return 176;
    if constexpr (Encoding == GGML::Q6_K) return 210;
    if constexpr (Encoding == GGML::Q8_0) return 34;
    return 18;
}();

inline std::pair<int, int> k_scale_min(const std::uint8_t *scales, int group) {
    if (group < 4) return {scales[group] & 63, scales[group + 4] & 63};
    return {
        (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
        (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
    };
}

template <GGML Encoding>
inline void decode_block(const std::uint8_t *source, float *destination) {
    if constexpr (Encoding == GGML::Q6_K) {
        const float d = arch::load_half(source + 208);
        for (int i = 0; i < 256; ++i) {
            const int half = i / 128;
            const int quarter = i % 128 / 32;
            const int lane = i % 32;
            const int low = (source[half * 64 + (quarter % 2) * 32 + lane] >> (quarter / 2 * 4)) & 15;
            const int high = (source[128 + half * 32 + lane] >> (2 * quarter)) & 3;
            const auto scale = static_cast<std::int8_t>(source[192 + i / 16]);
            destination[i] = d * scale * ((high << 4 | low) - 32);
        }
    } else if constexpr (Encoding == GGML::Q4_K || Encoding == GGML::Q5_K) {
        const float d = arch::load_half(source);
        const float dmin = arch::load_half(source + 2);
        const auto *scales = source + 4;
        constexpr int quant_offset = Encoding == GGML::Q4_K ? 16 : 48;
        for (int group = 0; group < 8; ++group) {
            const auto [scale, min] = k_scale_min(scales, group);
            for (int lane = 0; lane < 32; ++lane) {
                int q = (source[quant_offset + group / 2 * 32 + lane] >> (group % 2 * 4)) & 15;
                if constexpr (Encoding == GGML::Q5_K) q |= ((source[16 + lane] >> group) & 1) << 4;
                destination[group * 32 + lane] = (d * scale) * q - dmin * min;
            }
        }
    } else {
        const float d = arch::load_half(source);
        for (int i = 0; i < 32; ++i) {
            int q;
            if constexpr (Encoding == GGML::Q8_0) {
                q = static_cast<std::int8_t>(source[2 + i]);
            } else {
                const int nibble = (source[2 + i % 16] >> (i / 16 * 4)) & 15;
                q = Encoding == GGML::IQ4_NL ? kvalues_iq4nl[nibble] : nibble - 8;
            }
            destination[i] = d * q;
        }
    }
}

template <GGML Encoding>
inline void decode_row(const std::uint8_t *source, float *destination, int width) {
    for (int i = 0; i < width; i += block_elements<Encoding>) {
        decode_block<Encoding>(source, destination + i);
        source += block_bytes<Encoding>;
    }
}
}
