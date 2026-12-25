/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <hip/hip_runtime.h>
#include <type_traits>

// The generated host launch shim is written against the CUDA runtime names.
// Resident grids use an ordinary launch here: the prepared runtime admits the
// complete grid against the measured occupancy first, which is the guarantee
// the software grid barrier needs.
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
constexpr hipError_t cudaSuccess = hipSuccess;
constexpr hipError_t cudaErrorCooperativeLaunchTooLarge = hipErrorCooperativeLaunchTooLarge;
constexpr hipError_t cudaErrorLaunchOutOfResources = hipErrorLaunchOutOfResources;

inline hipError_t cudaGetDevice(int *device) { return hipGetDevice(device); }
inline hipError_t cudaGetDeviceProperties(hipDeviceProp_t *properties, int device) {
    return hipGetDeviceProperties(properties, device);
}
inline hipError_t cudaFuncGetAttributes(hipFuncAttributes *attributes, const void *kernel) {
    return hipFuncGetAttributes(attributes, kernel);
}
// Workgroups of one kernel that fit a workgroup processor at the same time.
// HIP's occupancy query budgets 64 KiB of LDS, the per-workgroup limit, while
// an RDNA3 WGP holds 128 KiB, so derive the bound from the hardware resources:
// 4 SIMDs x 16 wave slots, 1536 wave32 VGPRs per SIMD in granules of 24.
inline hipError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, const void *kernel, int threads, size_t shared) {
    if (!blocks || threads <= 0) return hipErrorInvalidValue;
    hipFuncAttributes attributes{};
    const hipError_t status = hipFuncGetAttributes(&attributes, kernel);
    if (status != hipSuccess) return status;
    const size_t total_wg_lds = static_cast<size_t>(attributes.sharedSizeBytes) + shared;
    if (total_wg_lds > 65536u) {
        *blocks = 0;
        return hipSuccess;
    }
    const int waves = (threads + 31) / 32;
    const int registers = (attributes.numRegs > 0 ? attributes.numRegs + 23 : 24) / 24 * 24;
    const int waves_per_simd = 1536 / registers < 16 ? 1536 / registers : 16;
    const size_t lds = (total_wg_lds + 1023) / 1024 * 1024;
    const int by_waves = 4 * waves_per_simd / waves;
    const int by_lds = lds ? static_cast<int>(131072 / lds) : by_waves;
    *blocks = by_waves < by_lds ? by_waves : by_lds;
    return hipSuccess;
}
inline hipError_t cudaMemsetAsync(void *target, int value, size_t bytes, hipStream_t stream) {
    return hipMemsetAsync(target, value, bytes, stream);
}
inline hipError_t cudaLaunchKernel(const void *kernel, dim3 grid, dim3 block, void **arguments, size_t shared, hipStream_t stream) {
    return hipLaunchKernel(kernel, grid, block, arguments, shared, stream);
}
inline hipError_t cudaLaunchCooperativeKernel(const void *kernel, dim3 grid, dim3 block, void **arguments, size_t shared, hipStream_t stream) {
    return hipLaunchKernel(kernel, grid, block, arguments, shared, stream);
}
