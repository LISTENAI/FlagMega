#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "../../compiler_defs.h"
#include "thread_pool.h"

namespace ftt::k3 {
inline bool tcm_ntl_enabled() {
    static const bool enabled = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_NTL");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    return enabled;
}

#if defined(FTT_RVV)
// NTL.ALL is ADD x0, x0, x5 (Zihintntl). The hint applies to the next
// instruction only. Hint the DRAM side of the copy, leaving TCM accesses alone.
// t0 is the byte count of one LMUL8 unit-stride transfer.
#define FTT_K3_TCM_ACCESS(hint, op, reg, ptr) \
    ".if %[" #hint "]\n\t.word 0x00500033\n\t.endif\n\t" \
    #op ".v " #reg ", (" #ptr ")\n\t"

template<bool HintLoad, bool HintStore, bool WholeRegisters = !HintLoad && !HintStore>
inline void tcm_copy_rvv(void *dst, const void *src, std::size_t bytes, bool u4) {
    asm volatile(
        "vsetvli t0, zero, e8, m8, ta, ma\n\t"
        "slli t1, t0, 1\n\t"
        "slli t2, t0, 2\n\t"
        "beqz %[u4], 2f\n\t"
        "bltu %[bytes], t2, 2f\n\t"
        ".p2align 4\n1:\n\t"
        "add t3, %[src], t0\n\tadd t4, %[src], t1\n\tadd t5, t4, t0\n\t"
        ".if %[whole]\n\t"
        FTT_K3_TCM_ACCESS(hint_load, vl8r, v0, %[src])
        FTT_K3_TCM_ACCESS(hint_load, vl8r, v8, t3)
        FTT_K3_TCM_ACCESS(hint_load, vl8r, v16, t4)
        FTT_K3_TCM_ACCESS(hint_load, vl8r, v24, t5)
        ".else\n\t"
        FTT_K3_TCM_ACCESS(hint_load, vle8, v0, %[src])
        FTT_K3_TCM_ACCESS(hint_load, vle8, v8, t3)
        FTT_K3_TCM_ACCESS(hint_load, vle8, v16, t4)
        FTT_K3_TCM_ACCESS(hint_load, vle8, v24, t5)
        ".endif\n\t"
        "add t3, %[dst], t0\n\tadd t4, %[dst], t1\n\tadd t5, t4, t0\n\t"
        ".if %[whole]\n\t"
        FTT_K3_TCM_ACCESS(hint_store, vs8r, v0, %[dst])
        FTT_K3_TCM_ACCESS(hint_store, vs8r, v8, t3)
        FTT_K3_TCM_ACCESS(hint_store, vs8r, v16, t4)
        FTT_K3_TCM_ACCESS(hint_store, vs8r, v24, t5)
        ".else\n\t"
        FTT_K3_TCM_ACCESS(hint_store, vse8, v0, %[dst])
        FTT_K3_TCM_ACCESS(hint_store, vse8, v8, t3)
        FTT_K3_TCM_ACCESS(hint_store, vse8, v16, t4)
        FTT_K3_TCM_ACCESS(hint_store, vse8, v24, t5)
        ".endif\n\t"
        "add %[src], %[src], t2\n\tadd %[dst], %[dst], t2\n\tsub %[bytes], %[bytes], t2\n\t"
        "bgeu %[bytes], t2, 1b\n\t"
        "2: bltu %[bytes], t1, 3f\n\t"
        "add t3, %[src], t0\n\tadd t4, %[dst], t0\n\t"
        FTT_K3_TCM_ACCESS(hint_load, vle8, v0, %[src])
        FTT_K3_TCM_ACCESS(hint_load, vle8, v8, t3)
        FTT_K3_TCM_ACCESS(hint_store, vse8, v0, %[dst])
        FTT_K3_TCM_ACCESS(hint_store, vse8, v8, t4)
        "add %[src], %[src], t1\n\tadd %[dst], %[dst], t1\n\tsub %[bytes], %[bytes], t1\n\tj 2b\n\t"
        "3: beqz %[bytes], 4f\n\t"
        "vsetvli t0, %[bytes], e8, m8, ta, ma\n\t"
        FTT_K3_TCM_ACCESS(hint_load, vle8, v0, %[src])
        FTT_K3_TCM_ACCESS(hint_store, vse8, v0, %[dst])
        "add %[src], %[src], t0\n\tadd %[dst], %[dst], t0\n\tsub %[bytes], %[bytes], t0\n\tj 3b\n4:\n\t"
        : [dst] "+&r"(dst), [src] "+&r"(src), [bytes] "+&r"(bytes)
        : [u4] "r"(u4), [hint_load] "i"(HintLoad), [hint_store] "i"(HintStore),
          [whole] "i"(WholeRegisters)
        : "t0", "t1", "t2", "t3", "t4", "t5", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
#undef FTT_K3_TCM_ACCESS

enum class TcmCopyMode { u2, vle8_u4, u4, libc };

inline TcmCopyMode tcm_copy_mode() {
    static const auto mode = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_TCM_COPY");
        if (setting && std::strcmp(setting, "vle8_u4") == 0) return TcmCopyMode::vle8_u4;
        if (setting && std::strcmp(setting, "u4") == 0) return TcmCopyMode::u4;
        if (setting && std::strcmp(setting, "memcpy") == 0) return TcmCopyMode::libc;
        return TcmCopyMode::u2;
    }();
    return mode;
}

template<bool HintLoad, bool HintStore>
inline void tcm_copy_rvv_mode(void *dst, const void *src, std::size_t bytes, TcmCopyMode mode) {
    if (mode == TcmCopyMode::u4) return tcm_copy_rvv<HintLoad, HintStore, true>(dst, src, bytes, true);
    tcm_copy_rvv<HintLoad, HintStore, false>(dst, src, bytes, mode != TcmCopyMode::u2);
}
#endif

inline void memcpy_tcm_u4(void *dst, const void *src, std::size_t bytes) {
    if (!bytes) return;
#if defined(FTT_RVV)
    const auto mode = tcm_copy_mode();
    if (mode != TcmCopyMode::libc) {
        if (tcm_ntl_enabled()) tcm_copy_rvv_mode<true, false>(dst, src, bytes, mode);
        else tcm_copy_rvv_mode<false, false>(dst, src, bytes, mode);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

inline void memcpy_tcm_store_u4(void *dst, const void *src, std::size_t bytes,
                               [[maybe_unused]] bool non_temporal) {
    if (!bytes) return;
#if defined(FTT_RVV)
    const auto mode = tcm_copy_mode();
    if (mode != TcmCopyMode::libc) {
        if (non_temporal) tcm_copy_rvv_mode<false, true>(dst, src, bytes, mode);
        else tcm_copy_rvv_mode<false, false>(dst, src, bytes, mode);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

inline bool tcm_pair_streams() {
    static const bool pairs = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_STREAM_RING");
        return !setting || std::strcmp(setting, "4") == 0;
    }();
    return pairs;
}

class ClusterCopyRing {
public:
    explicit ClusterCopyRing(bool enabled = true, bool pairs = tcm_pair_streams())
        : worker_(arch::a100_team()), enabled_(enabled), pairs_(pairs) {
        // The operation's completion barrier separates reuse of each bank.
        // Using the other bank lets a fast worker enter the next operation
        // while peers are still finishing the previous ring's epilogue.
        if (worker_) parity_ = (worker_->copy_parity ^= 1);
    }

    template<class Copy>
    void burst(int id, Copy copy) {
        if (!enabled_) {
            copy();
            return;
        }
        const int cidx = arch::g_a100_core_idx;
        const int core = cidx >= 0 && cidx < 8 ? cidx : id;
        const int cluster = core >> 2, slot = core & 3;
        const int index = pairs_ ? 2 * cluster + (slot >> 1) : cluster;
        auto &state = (worker_ ? worker_->team->shared_turns(parity_) : turns_)[index].value;
        const auto check_cancelled = [&] {
            if (worker_ && worker_->team->failed.load(std::memory_order_acquire))
                throw arch::A100TeamCancelled{};
        };
        const int bit = 1 << slot;
        // The low two bits name an owner in the pending mask. Enrollment
        // keeps that owner, and release removes it and picks the next set bit.
        // Workers between bursts, skipped by dispatch, or finished never own a turn.
        int current = state.load(std::memory_order_relaxed);
        for (;;) {
            check_cancelled();
            const int owner = current ? current & 3 : slot;
            const int joined = ((current >> 2 | bit) << 2) | owner;
            if (state.compare_exchange_weak(current, joined, std::memory_order_acq_rel)) break;
        }
        while ((state.load(std::memory_order_acquire) & 3) != slot) {
            check_cancelled();
#if defined(__riscv) || defined(__x86_64__)
            asm volatile("pause");
#elif defined(__aarch64__)
            asm volatile("yield");
#else
            std::this_thread::yield();
#endif
        }
        struct Release {
            std::atomic<int> &state;
            int slot;
            int bit;
            ~Release() {
                int current = state.load(std::memory_order_relaxed);
                for (;;) {
                    const int pending = (current >> 2) & ~bit;
                    int next = 0;
                    if (pending) {
                        int owner = slot;
                        do { owner = (owner + 1) & 3; } while (!(pending & (1 << owner)));
                        next = (pending << 2) | owner;
                    }
                    if (state.compare_exchange_weak(current, next, std::memory_order_release,
                                                    std::memory_order_relaxed)) return;
                }
            }
        } release{state, slot, bit};
        check_cancelled();
        copy();
    }

    // Each worker writes its own entry. Read the bank after the dispatch barrier.
    void set_unstageable(int id, bool value) { status()[id] = value; }
    bool unstageable() const {
        const auto &values = status();
        return std::any_of(values.begin(), values.end(), [](bool value) { return value; });
    }

private:
    std::array<bool, arch::a100_workers> &status() {
        return worker_ ? worker_->team->shared_copy_status(parity_) : status_;
    }
    const std::array<bool, arch::a100_workers> &status() const {
        return worker_ ? worker_->team->shared_copy_status(parity_) : status_;
    }

    arch::A100TeamWorker *worker_;
    std::array<arch::A100Team::Turn, 4> turns_{};
    std::array<bool, arch::a100_workers> status_{};
    int parity_ = 0;
    bool enabled_;
    bool pairs_;
};
}
