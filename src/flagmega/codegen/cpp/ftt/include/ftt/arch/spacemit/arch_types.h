#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cstdint>

namespace ftt {
namespace arch {
struct spacemit_k3 {
    static constexpr int warp_size = 1;
    static constexpr bool has_flat_sme_count_wait = false;
};
using current = spacemit_k3;
}

struct bfloat16_t { std::uint16_t bits; };
using float32_t = float;
using int32_t_ = std::int32_t;
}
