#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>

namespace ftt::k3 {
using Byte = std::uint8_t;

// V2 bucket libraries can share the runner's worker group through the
// existing resolver callback, preserving the LaunchContext memory layout.
inline constexpr std::uint64_t shared_pool_request = UINT64_MAX;

struct LaunchContext {
    void *user;
    Byte *(*resolve)(void *, std::uint64_t);
    std::uint64_t *spans;
    std::size_t ordinal = 0;

    Byte *readonly_at(std::uint64_t offset) const { return resolve(user, offset); }
};

inline std::uint64_t monotonic_ns() {
    timespec value{};
    clock_gettime(CLOCK_MONOTONIC, &value);
    return std::uint64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
}

struct OperatorTimer {
    LaunchContext &context;
    std::uint64_t start = context.spans ? monotonic_ns() : 0;

    ~OperatorTimer() {
        if (context.spans) {
            context.spans[2 * context.ordinal] = start;
            context.spans[2 * context.ordinal + 1] = monotonic_ns();
        }
        ++context.ordinal;
    }
};
}
