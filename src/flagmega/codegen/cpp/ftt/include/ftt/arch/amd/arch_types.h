/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace ftt {
namespace arch {

// RDNA3/3.5 in wave32 and the default WGP mode: one workgroup spans both
// compute units of a workgroup processor, which have separate L0 caches.
struct amd_rdna {
    static constexpr int warp_size = 32;
    static constexpr bool has_flat_sme_count_wait = false;
};
using current = amd_rdna;

} // namespace arch
using bfloat16_t = __hip_bfloat16;
using float32_t = float;
using int32_t_ = int;
} // namespace ftt
