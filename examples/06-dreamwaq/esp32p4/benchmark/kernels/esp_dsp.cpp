/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <cstring>
#include "layout.h"

using OperatorEvent = void (*)(void *, unsigned, int);
extern "C" int dsps_dotprod_f32_ansi(const float *, const float *, float *, int);

template <bool Profile, class Body>
static inline void op(OperatorEvent event, void *context, unsigned &index, Body body) {
    if constexpr (Profile) event(context, index, 0);
    body();
    if constexpr (Profile) event(context, index++, 1);
}

template <bool Profile>
static int inference(void **args, OperatorEvent event, void *context) {
    const float *value = static_cast<const float *>(args[0]);
    const float *obs = static_cast<const float *>(args[1]);
    float *output = static_cast<float *>(args[2]);
    const float *weights = static_cast<const float *>(args[3]);
    alignas(16) float scratch[2][MAX_WIDTH];
    float *next = scratch[0];
    auto advance = [&] {
        value = next;
        next = next == scratch[0] ? scratch[1] : scratch[0];
    };
    unsigned index = 0;
    for (unsigned layer = 0; layer < sizeof(DIMENSIONS) / sizeof(DIMENSIONS[0]); ++layer) {
        if (layer == ENCODER_LAYERS) {
            op<Profile>(event, context, index, [&] {
                std::memcpy(next, value, CODE_WIDTH * sizeof(float));
                std::memcpy(next + CODE_WIDTH, obs, OBS_WIDTH * sizeof(float));
            });
            advance();
        }
        if (layer + 1 == sizeof(DIMENSIONS) / sizeof(DIMENSIONS[0]))
            next = output;
        const unsigned in = DIMENSIONS[layer][0];
        const unsigned out = DIMENSIONS[layer][1];
        const float *bias = weights + in * out;
        op<Profile>(event, context, index, [&] {
            for (unsigned i = 0; i < out; ++i)
                dsps_dotprod_f32_ansi(value, weights + i * in, &next[i], in);
        });
        op<Profile>(event, context, index, [&] {
            for (unsigned i = 0; i < out; ++i)
                next[i] += bias[i];
        });
        if (DIMENSIONS[layer][2]) {
            op<Profile>(event, context, index, [&] {
                for (unsigned i = 0; i < out; ++i) {
                    if (next[i] < 0.0f)
                        next[i] = expf(next[i]) - 1.0f;
                }
            });
        }
        weights = bias + out;
        advance();
    }
    return 0;
}

extern "C" int flagmega_launch(void **arguments, void *) {
    return inference<false>(arguments, nullptr, nullptr);
}

extern "C" int flagmega_launch_profiled(void **arguments, OperatorEvent event, void *context) {
    return inference<true>(arguments, event, context);
}

extern "C" int flagmega_argument_count() { return 4; }
extern "C" unsigned flagmega_operator_count() { return OPERATOR_COUNT; }

extern "C" void flagmega_argument_layout(unsigned index, unsigned *bytes, unsigned *alignment, char *role) {
    constexpr unsigned sizes[] = { HISTORY_WIDTH * 4, OBS_WIDTH * 4, OUTPUT_WIDTH * 4, PARAMS * 4 };
    *bytes = sizes[index];
    *alignment = 16;
    *role = "iior"[index];
}
