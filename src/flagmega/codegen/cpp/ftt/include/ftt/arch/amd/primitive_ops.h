/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"
#include <cstdint>

namespace ftt {
namespace arch {

// 100 MHz realtime counter shared by all compute units. Diagnostic only.
FTT_DEVICE_INLINE unsigned long long global_timer64() {
#if defined(FTT_DEVICE_PASS)
    return __builtin_readsteadycounter();
#else
    return 0ull;
#endif
}

FTT_DEVICE_INLINE int thread_id() {
#if defined(FTT_DEVICE_PASS)
    return static_cast<int>(threadIdx.x);
#else
    return 0;
#endif
}
FTT_DEVICE_INLINE int lane_id() { return thread_id() % amd_rdna::warp_size; }
FTT_DEVICE_INLINE int warp_id() { return thread_id() / amd_rdna::warp_size; }
FTT_DEVICE_INLINE int block_id() {
#if defined(FTT_DEVICE_PASS)
    return static_cast<int>(blockIdx.x);
#else
    return 0;
#endif
}
FTT_DEVICE_INLINE void cta_sync() {
#if defined(FTT_DEVICE_PASS)
    __syncthreads();
#endif
}
FTT_DEVICE_INLINE void cta_sync_alu() { cta_sync(); }
FTT_DEVICE_INLINE void warp_sync() {}
FTT_DEVICE_INLINE void release_fence() {
#if defined(FTT_DEVICE_PASS)
    __threadfence();
#endif
}
FTT_DEVICE_INLINE float shuffle(float value, int src_lane) {
#if defined(FTT_DEVICE_PASS)
    return __shfl(value, src_lane, amd_rdna::warp_size);
#else
    (void)src_lane;
    return value;
#endif
}
template <int Width>
FTT_DEVICE_INLINE float lane_group_reduce_sum(float value) {
    static_assert(Width > 0 && (Width & (Width - 1)) == 0 && Width <= amd_rdna::warp_size,
                  "Lane-group width must be a power of two within a warp.");
#if defined(FTT_DEVICE_PASS)
    FTT_UNROLL
    for (int offset = Width / 2; offset > 0; offset >>= 1)
        value += __shfl_xor(value, offset, Width);
#endif
    return value;
}
FTT_DEVICE_INLINE float warp_reduce_sum(float value) {
    return lane_group_reduce_sum<amd_rdna::warp_size>(value);
}
FTT_DEVICE_INLINE float warp_reduce_max(float value) {
#if defined(FTT_DEVICE_PASS)
    FTT_UNROLL
    for (int offset = amd_rdna::warp_size / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_xor(value, offset, amd_rdna::warp_size);
        value = value > other ? value : other;
    }
#endif
    return value;
}
template <int Axis, class... Extents>
FTT_DEVICE_INLINE dim_t mesh_shard_id(Extents... extents) {
    constexpr int rank = sizeof...(Extents);
    static_assert(Axis >= 0 && Axis < rank, "Mesh axis is outside the mesh rank.");
    const dim_t sizes[rank] = {static_cast<dim_t>(extents)...};
    dim_t stride = 1;
    for (int axis = Axis + 1; axis < rank; ++axis)
        stride *= sizes[axis];
    return (static_cast<dim_t>(block_id()) / stride) % sizes[Axis];
}

// The host admits the complete resident grid before launch. Every thread
// releases its writes before the leader publishes the arrival, and acquires
// afterwards: in WGP mode the leader's acquire only covers its own L0 cache.
// A sense-reversing bit in bit 31 keeps the counter wrap-free for any grid
// size (including non-power-of-2 block counts) without per-launch resets.
FTT_DEVICE_INLINE void grid_barrier(unsigned int *counter, int blocks) {
#if defined(FTT_DEVICE_PASS)
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    cta_sync();
    if (thread_id() == 0) {
        // The fences around the two CTA barriers order the data; the counter
        // itself needs no ordering, and each ordered access would drop a cache.
        const unsigned int count = static_cast<unsigned int>(blocks);
        const unsigned int prev = __hip_atomic_fetch_add(
            counter, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int sense = prev >> 31;
        const unsigned int arrived = (prev & 0x7fffffffu) + 1u;
        if (arrived == count) {
            __hip_atomic_store(
                counter, (sense ^ 1u) << 31, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while ((__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >> 31) == sense) {
            }
        }
    }
    cta_sync();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    (void)counter;
    (void)blocks;
#endif
}

// Read the program's code back into L2. A layer streams several times the L2 capacity of weights,
// which also evicts instructions; fetching them again one line at a time costs about 2% of a step.
// Only addresses strictly within [begin, here) are touched so we never read past the mapped .text page.
FTT_DEVICE_INLINE void prefetch_code(const void *begin, int warps) {
#if defined(FTT_DEVICE_PASS)
    constexpr int line = 128;
    unsigned long long here;
    __asm__ __volatile__("s_getpc_b64 %0" : "=s"(here));
    const unsigned long long first = reinterpret_cast<unsigned long long>(begin) & ~static_cast<unsigned long long>(line - 1);
    const int lane = thread_id() % amd_rdna::warp_size, warp = warp_id();
    unsigned long long address = here;
    if (warp == warps - 2 || warp == warps - 1) {
        const unsigned long long slot =
            static_cast<unsigned long long>((block_id() * 2 + (warp == warps - 1 ? 1 : 0)) * amd_rdna::warp_size + lane);
        address = first + slot * line;
    }
    if (address >= first && address + sizeof(unsigned int) <= here) {
        const unsigned int value = *reinterpret_cast<const volatile unsigned int *>(address);
        __asm__ __volatile__("" : : "v"(value));
    }
#else
    (void)begin; (void)warps;
#endif
}

// A grid barrier whose waiting warps read the first weights of the next call.
// Each call starts with loads that miss L2, so DRAM would idle for one latency
// after every barrier. `bytes` from each of `segments` slabs, `stride` apart.
FTT_DEVICE_INLINE void grid_barrier_prefetch(unsigned int *counter, int blocks, const void *base, int segments,
                                             long long stride, int bytes) {
#if defined(FTT_DEVICE_PASS)
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    cta_sync();
    if (thread_id() == 0) {
        const unsigned int count = static_cast<unsigned int>(blocks);
        const unsigned int prev = __hip_atomic_fetch_add(
            counter, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int sense = prev >> 31;
        const unsigned int arrived = (prev & 0x7fffffffu) + 1u;
        if (arrived == count) {
            __hip_atomic_store(
                counter, (sense ^ 1u) << 31, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while ((__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >> 31) == sense) {
            }
        }
    } else if (warp_id() > 0) {
        constexpr int line = 128;
        const int lines = bytes / line, index = thread_id() - 32;
        if (index < segments * lines) {
            const unsigned int value = *reinterpret_cast<const volatile unsigned int *>(
                static_cast<const unsigned char *>(base) + (index / lines) * stride + (index % lines) * line);
            __asm__ __volatile__("" : : "v"(value));
        }
    }
    cta_sync();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    (void)counter; (void)blocks; (void)base; (void)segments; (void)stride; (void)bytes;
#endif
}

} // namespace arch
} // namespace ftt
