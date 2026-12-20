/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace ftt {
namespace arch {
struct esp32p4 {
    static constexpr int warp_size = 1;
    static constexpr bool has_flat_sme_count_wait = false;
};
using current = esp32p4;
} // namespace arch

struct bfloat16_t { unsigned short bits; };
using float32_t = float;
using int32_t_ = int;
} // namespace ftt
