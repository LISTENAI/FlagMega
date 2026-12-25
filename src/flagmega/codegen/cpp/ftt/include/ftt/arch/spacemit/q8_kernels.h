#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "panels.h"
#include "scratch.h"
#include "tcm_copy.h"

#if defined(FTT_RVV)
#include <riscv_vector.h>
#endif

namespace ftt::k3 {
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
#define FTT_SPACEMIT_SUPER_WORKERS 1
inline vfloat32m4_t sigmoid_rvv(vfloat32m4_t x, std::size_t vl);
#endif

struct alignas(8) ActivationBlock {
    std::int8_t qs[32];
    float scale;
    int sum;
};

// The caller owns the activation buffer and fills it from prepare(). The
// dispatch releases its copy-ring turn before waiting on that publication.
// During standalone overlap prepare() runs on X100 while A100 is occupied.
template<class Prepare>
class ActivationReady {
public:
    explicit ActivationReady(Prepare &prepare) : prepare_(prepare) {}

    bool enabled() const {
        if constexpr (std::is_same_v<Prepare, std::nullptr_t>) return false;
        else if constexpr (std::is_pointer_v<Prepare>) return prepare_ != nullptr;
        else return true;
    }

    void run() {
        if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
            if (!enabled() || ready_.load(std::memory_order_relaxed)) return;
            try {
                // A resident-team caller supplies a collective preparation,
                // just as it would when quantizing before the projection.
                prepare_();
            } catch (...) {
                failed_.store(true, std::memory_order_release);
                ready_.store(true, std::memory_order_release);
                throw;
            }
            ready_.store(true, std::memory_order_release);
        }
    }

    bool wait() const {
        while (!ready_.load(std::memory_order_acquire)) arch::a100_pause();
        return !failed_.load(std::memory_order_acquire);
    }

private:
    Prepare &prepare_;
    std::atomic<bool> ready_{false};
    std::atomic<bool> failed_{false};
};

static_assert(sizeof(ActivationBlock) == 40 && offsetof(ActivationBlock, scale) == 32);

#if defined(FTT_RVV)
#define FTT_Q8_X100_GROUP(acc)                                            \
    "vsetvli zero, t3, e8, m4, ta, ma\n\t"                                 \
    "vle8.v v20, (t0)\n\t" "addi t0, t0, 128\n\t"                          \
    "vwmul.vv v24, v8, v20\n\t"                                           \
    "vle8.v v20, (t0)\n\t" "addi t0, t0, 128\n\t"                          \
    "vwmacc.vv v24, v12, v20\n\t"                                         \
    "vsetvli zero, t4, e32, m8, ta, ma\n\t"                                \
    "vsra.vi v16, v24, 16\n\t"                                            \
    "vsll.vi v24, v24, 16\n\t" "vsra.vi v24, v24, 16\n\t"                  \
    "vadd.vv v16, v16, v24\n\t"                                           \
    "vslidedown.vi v24, v16, 4\n\t" "vadd.vv v16, v16, v24\n\t"           \
    "vslidedown.vi v24, v16, 2\n\t" "vadd.vv v16, v16, v24\n\t"           \
    "vslidedown.vi v24, v16, 1\n\t" "vadd.vv v16, v16, v24\n\t"           \
    "vcompress.vm v24, v16, v0\n\t"                                       \
    "vsetivli zero, 8, e16, mf2, ta, ma\n\t"                               \
    "vle16.v v1, (t1)\n\t" "addi t1, t1, 16\n\t"                          \
    "vfwcvt.f.f.v v2, v1\n\t"                                             \
    "vsetivli zero, 8, e32, m1, ta, ma\n\t"                                \
    "vfcvt.f.x.v v3, v24\n\t"                                            \
    "vfmul.vf v2, v2, ft0\n\t"                                            \
    "vfmul.vv v3, v3, v2\n\t"                                             \
    "vfadd.vv " #acc ", " #acc ", v3\n\t"
#endif

[[gnu::noinline]] inline void q8_dot(const Q8PanelV2 *panels, const ActivationBlock *a,
                                    std::int64_t blocks, float *out) {
#if defined(FTT_RVV)
    if (blocks && __riscv_vsetvl_e8m4(128) == 128) {
        // Keep the four FP32 output vectors live across K. The low and
        // high K halves contribute at most two products per int16 lane
        // before the segmented reduction widens to int32.
        asm volatile(
            "li t3, 128\n\t" "li t4, 64\n\t"
            "vsetvli zero, t4, e32, m8, ta, ma\n\t"
            "vid.v v16\n\t" "vand.vi v16, v16, 7\n\t" "vmseq.vi v0, v16, 0\n\t"
            "vsetivli zero, 8, e32, m1, ta, ma\n\t"
            "vmv.v.i v4, 0\n\t" "vmv.v.i v5, 0\n\t" "vmv.v.i v6, 0\n\t" "vmv.v.i v7, 0\n\t"
            ".p2align 4\n1:\n\t"
#if defined(__riscv_zicbop)
            "li t2, 4\n\t" "ble %[blocks], t2, 2f\n\t"
            "li t2, 4352\n\t" "add t2, %[b], t2\n\t"
            "prefetch.r 0(t2)\n\t" "prefetch.r 256(t2)\n\t"
            "prefetch.r 512(t2)\n\t" "prefetch.r 768(t2)\n\t"
            "2:\n\t"
#endif
            "addi t0, %[b], 64\n\t" "mv t1, %[b]\n\t"
            "vsetivli zero, 2, e64, m4, ta, ma\n\t"
            "addi t2, %[a], 16\n\t" "vle64.v v20, (%[a])\n\t" "vle64.v v24, (t2)\n\t"
            "flw ft0, 32(%[a])\n\t"
            "vsetivli zero, 16, e64, m4, ta, ma\n\t"
            "vid.v v16\n\t" "vand.vi v16, v16, 1\n\t"
            "vrgather.vv v8, v20, v16\n\t" "vrgather.vv v12, v24, v16\n\t"
            FTT_Q8_X100_GROUP(v4)
            FTT_Q8_X100_GROUP(v5)
            FTT_Q8_X100_GROUP(v6)
            FTT_Q8_X100_GROUP(v7)
            "addi %[a], %[a], 40\n\t" "addi %[b], %[b], 1088\n\t"
            "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
            "vse32.v v4, (%[out])\n\t" "addi t0, %[out], 32\n\t"
            "vse32.v v5, (t0)\n\t" "addi t0, t0, 32\n\t"
            "vse32.v v6, (t0)\n\t" "addi t0, t0, 32\n\t"
            "vse32.v v7, (t0)\n\t"
            : [a] "+&r"(a), [b] "+&r"(panels), [blocks] "+&r"(blocks)
            : [out] "r"(out)
            : "t0", "t1", "t2", "t3", "t4", "ft0", "memory",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        return;
    }
#endif
    std::fill_n(out, q8_panel_n, 0.f);
    for (std::int64_t k = 0; k < blocks; ++k) {
        const auto &panel = panels[k];
        for (int n = 0; n < q8_panel_n; ++n) {
            int dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += a[k].qs[j] * panel.qs[n / 8][0][n % 8][j]
                     + a[k].qs[j + 16] * panel.qs[n / 8][1][n % 8][j];
            }
            const float product = float(dot) * (a[k].scale * float(panel.scale[n]));
            out[n] += product;
        }
    }
}

#if defined(FTT_RVV)
#undef FTT_Q8_X100_GROUP
#endif

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
struct alignas(64) Q8ActivationTile {
    float scale[8];
    std::int8_t qs[8][32];
};

static_assert(sizeof(Q8ActivationTile) == 320);
static_assert(offsetof(Q8ActivationTile, qs) == 32);

// IME2's eight-output register pairs hold one 16-byte K half per
// register. vpack rearranges the four pairs into rows of 32 outputs.
#define FTT_Q8_IME2_LOAD                                                  \
    "addi t0, %[b], 64\n\t" "addi t1, %[b], 576\n\t"                     \
    "vl4r.v v4, (t0)\n\t" "vl4r.v v8, (t1)\n\t"

#define FTT_Q8_IME2_PRODUCTS                                              \
    "vmadot v16, v2, v4, i8\n\t" "vmadot v18, v2, v6, i8\n\t"             \
    "vmadot v20, v2, v8, i8\n\t" "vmadot v22, v2, v10, i8\n\t"            \
    "vmadot v16, v3, v5, i8\n\t" "vmadot v18, v3, v7, i8\n\t"             \
    "vmadot v20, v3, v9, i8\n\t" "vmadot v22, v3, v11, i8\n\t"            \
    "vpack.vv v0, v16, v18, 2\n\t" "vpack.vv v2, v20, v22, 2\n\t"

#define FTT_Q8_IME2_DOTS                                                  \
    "vmv2r.v v16, v12\n\t" "vmv2r.v v18, v12\n\t"                         \
    "vmv2r.v v20, v12\n\t" "vmv2r.v v22, v12\n\t"                         \
    FTT_Q8_IME2_PRODUCTS

#define FTT_Q8_IME2_DECODE_DOTS                                           \
    "vxor.vv v16, v16, v16\n\t" "vxor.vv v18, v18, v18\n\t"                  \
    "vxor.vv v20, v20, v20\n\t" "vxor.vv v22, v22, v22\n\t"                  \
    FTT_Q8_IME2_PRODUCTS                                                 \
    "vpack.vv v16, v0, v2, 3\n\t"

#define FTT_Q8_IME2_DECODE_SCALE                                          \
    "vsetvli zero, zero, e16, mf2, ta, ma\n\t"                             \
    "vfwcvt.f.f.v v14, v15\n\t"                                            \
    "vsetvli zero, zero, e32, m1, ta, ma\n\t"                              \
    "vfcvt.f.x.v v16, v16\n\t"                                            \
    "vfmul.vf v0, v14, ft0\n\t"

#define FTT_Q8_IME2_DECODE_ACCUMULATE                                      \
    FTT_Q8_IME2_DECODE_SCALE                                             \
    "vfmacc.vv v24, v0, v16\n\t"

#define FTT_Q8_VECTOR_CLOBBERS                                            \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",                        \
    "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",                  \
    "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",                \
    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

#if defined(__riscv_zicbop)
#define FTT_Q8_IME2_PREFETCH                                            \
    "ble %[blocks], %[lookahead], 2f\n\t"                                \
    "add t0, %[b], %[ahead_bytes]\n\t"                                   \
    ".if %[stride] == 128\n\t"                                          \
    "prefetch.r 128(t0)\n\t" "prefetch.r 384(t0)\n\t"                      \
    "prefetch.r 640(t0)\n\t" "prefetch.r 896(t0)\n\t"                      \
    ".endif\n\t"                                                        \
    "prefetch.r 256(t0)\n\t" "prefetch.r 768(t0)\n\t"                      \
    "prefetch.r 0(t0)\n\t" "prefetch.r 512(t0)\n\t" "prefetch.r 1024(t0)\n\t" \
    "j 3f\n2:\n\t"                                                     \
    "beqz %[next], 3f\n\t" "prefetch.r 0(%[next])\n\t"                     \
    "prefetch.r 256(%[next])\n\t" "prefetch.r 512(%[next])\n\t"             \
    "addi %[next], %[next], 1088\n\t" "3:\n\t"
#else
#define FTT_Q8_IME2_PREFETCH
#endif

#define FTT_Q8_IME2_STEP                                                \
    FTT_Q8_IME2_PREFETCH                                                \
    "vle8.v v2, (%[a])\n\t" "vslidedown.vi v3, v2, 4\n\t"                \
    "vle16.v v15, (%[b])\n\t"                                           \
    FTT_Q8_IME2_DECODE_DOTS                                             \
    "addi %[b], %[b], 1088\n\t" "addi %[blocks], %[blocks], -1\n\t"

#define FTT_Q8_IME2_FINISH                                              \
    "flw ft0, 32(%[a])\n\t"                                              \
    FTT_Q8_IME2_DECODE_ACCUMULATE                                       \
    "addi %[a], %[a], 40\n\t"

template<int Lookahead = 2, int PrefetchStride = 256, bool Unroll = false>
[[gnu::always_inline]] inline void q8_ime2_dot(const Q8PanelV2 *b, const ActivationBlock *a, std::int64_t blocks, float *out,
                        const Q8PanelV2 *next = nullptr, std::int64_t lanes = q8_panel_n) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t"
        FTT_Q8_IME2_LOAD
        ".if %[unroll]\n\t"
        "li t2, 1\n\t" "ble %[blocks], t2, 5f\n\t"
        ".endif\n\t"
        ".p2align 4\n1:\n\t"
        ".if %[unroll]\n\t"
        FTT_Q8_IME2_STEP
        FTT_Q8_IME2_LOAD
        FTT_Q8_IME2_FINISH
        ".endif\n\t"
        FTT_Q8_IME2_STEP
        "beqz %[blocks], 6f\n\t"
        FTT_Q8_IME2_LOAD
        FTT_Q8_IME2_FINISH
        ".if %[unroll]\n\t"
        "bgt %[blocks], t2, 1b\n5:\n\t"
        FTT_Q8_IME2_STEP
        ".else\n\t"
        "j 1b\n\t"
        ".endif\n6:\n\t"
        FTT_Q8_IME2_FINISH
        "vsetvli zero, %[lanes], e32, m1, ta, ma\n\t"
        "vse32.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks), [next] "+&r"(next)
        : [out] "r"(out), [lanes] "r"(lanes), [lookahead] "r"(std::int64_t(Lookahead)),
          [ahead_bytes] "r"(Lookahead * sizeof(Q8PanelV2)),
          [stride] "i"(PrefetchStride), [unroll] "i"(Unroll)
        : "t0", "t1", "t2", "ft0", FTT_Q8_VECTOR_CLOBBERS, "memory");
}

#undef FTT_Q8_IME2_PREFETCH
#undef FTT_Q8_IME2_STEP
#undef FTT_Q8_IME2_FINISH

template<bool SplitK = false, bool ContinueK = false>
inline void q8_ime2_dot_tcm(const Q8PanelV2 *b_tcm, const ActivationBlock *a_tcm,
                           std::int64_t blocks, float *out, std::int64_t cols_left, std::int64_t n_tiles,
                           std::int64_t out_stride = 0) {
    const ActivationBlock *a;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        ".p2align 4\n1:\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        ".if %[continue_k]\n\t"
        "vle32.v v24, (%[out])\n\t"
        ".else\n\t"
        "vmv.v.i v24, 0\n\t"
        ".endif\n\t"
        "mv t2, %[blocks]\n\t" "mv %[a], %[a_tcm]\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q8_IME2_LOAD
        "vle16.v v15, (%[b])\n\t" "vle8.v v2, (%[a])\n\t" "flw ft0, 32(%[a])\n\t"
        "vslidedown.vi v3, v2, 4\n\t"
        FTT_Q8_IME2_DECODE_DOTS
        ".if %[split_k]\n\t"
        FTT_Q8_IME2_DECODE_SCALE
        "vfmul.vv v0, v0, v16\n\t"
        "vse32.v v0, (%[out])\n\t" "addi %[out], %[out], 128\n\t"
        ".else\n\t"
        FTT_Q8_IME2_DECODE_ACCUMULATE
        ".endif\n\t"
        "addi %[b], %[b], 1088\n\t" "addi %[a], %[a], 40\n\t"
        "addi t2, t2, -1\n\t" "bnez t2, 2b\n\t"
        ".if %[split_k]\n\t"
        "add %[out], %[out], %[out_stride]\n\t"
        ".else\n\t"
        "li t1, 32\n\t" "min t0, %[cols], t1\n\t"
        "vsetvli t0, t0, e32, m1, ta, ma\n\t"
        "vse32.v v24, (%[out])\n\t"
        "addi %[out], %[out], 128\n\t" "addi %[cols], %[cols], -32\n\t"
        ".endif\n\t"
        "addi %[tiles], %[tiles], -1\n\t" "bnez %[tiles], 1b\n\t"
        ".option pop\n\t"
        : [b] "+&r"(b_tcm), [a] "=&r"(a), [out] "+&r"(out),
          [cols] "+&r"(cols_left), [tiles] "+&r"(n_tiles)
        : [a_tcm] "r"(a_tcm), [blocks] "r"(blocks), [split_k] "i"(SplitK), [continue_k] "i"(ContinueK),
          [out_stride] "r"(out_stride)
        : "t0", "t1", "t2", "ft0", FTT_Q8_VECTOR_CLOBBERS, "memory");
}

#undef FTT_Q8_IME2_DECODE_ACCUMULATE
#undef FTT_Q8_IME2_DECODE_SCALE
#undef FTT_Q8_IME2_DECODE_DOTS

inline void q8_ime2_gemm(const Q8PanelV2 *b, const Q8ActivationTile *a, std::int64_t blocks,
                         float *out, std::int64_t stride, std::int64_t lanes) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t" "vmv.v.i v24, 0\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t"
        ".p2align 4\n1:\n\t"
        "addi t0, %[a], 32\n\t" "addi t1, %[a], 160\n\t"
        "vl1r.v v0, (t0)\n\t" "vl1r.v v1, (t1)\n\t" "vupack.vv v2, v0, v1, 1\n\t"
        FTT_Q8_IME2_LOAD
        FTT_Q8_IME2_DOTS
        "vpack.vv v4, v17, v19, 2\n\t" "vpack.vv v6, v21, v23, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t" "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t" "vpack.vv v22, v5, v7, 3\n\t"
        "vsetvli t0, zero, e16, mf2, ta, ma\n\t"
        "vle16.v v15, (%[b])\n\t" "vfwcvt.f.f.v v14, v15\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "flw fa0, 0(%[a])\n\t" "vfcvt.f.x.v v16, v16\n\t"
        "flw fa1, 4(%[a])\n\t" "vfcvt.f.x.v v17, v17\n\t"
        "flw fa2, 8(%[a])\n\t" "vfcvt.f.x.v v18, v18\n\t"
        "flw fa3, 12(%[a])\n\t" "vfcvt.f.x.v v19, v19\n\t"
        "flw fa4, 16(%[a])\n\t" "vfcvt.f.x.v v20, v20\n\t"
        "flw fa5, 20(%[a])\n\t" "vfcvt.f.x.v v21, v21\n\t"
        "flw fa6, 24(%[a])\n\t" "vfcvt.f.x.v v22, v22\n\t"
        "flw fa7, 28(%[a])\n\t" "vfcvt.f.x.v v23, v23\n\t"
        "vfmul.vf v0, v14, fa0\n\t"
        "vfmul.vf v1, v14, fa1\n\t"
        "vfmul.vf v2, v14, fa2\n\t"
        "vfmul.vf v3, v14, fa3\n\t"
        "vfmul.vf v4, v14, fa4\n\t"
        "vfmul.vf v5, v14, fa5\n\t"
        "vfmul.vf v6, v14, fa6\n\t"
        "vfmul.vf v7, v14, fa7\n\t"
        "vfmul.vv v0, v0, v16\n\t"
        "vfmul.vv v1, v1, v17\n\t"
        "vfmul.vv v2, v2, v18\n\t"
        "vfmul.vv v3, v3, v19\n\t"
        "vfmul.vv v4, v4, v20\n\t"
        "vfmul.vv v5, v5, v21\n\t"
        "vfmul.vv v6, v6, v22\n\t"
        "vfmul.vv v7, v7, v23\n\t"
        "vfadd.vv v24, v24, v0\n\t"
        "vfadd.vv v25, v25, v1\n\t"
        "vfadd.vv v26, v26, v2\n\t"
        "vfadd.vv v27, v27, v3\n\t"
        "vfadd.vv v28, v28, v4\n\t"
        "vfadd.vv v29, v29, v5\n\t"
        "vfadd.vv v30, v30, v6\n\t"
        "vfadd.vv v31, v31, v7\n\t"
        "addi %[a], %[a], 320\n\t" "addi %[b], %[b], 1088\n\t"
        "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
        "vsetvli zero, %[lanes], e32, m1, ta, ma\n\t"
        "vse32.v v24, (%[out])\n\t" "add t0, %[out], %[stride]\n\t"
        "vse32.v v25, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v26, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v27, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v28, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v29, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v30, (t0)\n\t" "add t0, t0, %[stride]\n\t"
        "vse32.v v31, (t0)\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [stride] "r"(stride * sizeof(float)), [lanes] "r"(lanes)
        : "t0", "t1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", FTT_Q8_VECTOR_CLOBBERS, "memory");
}

#undef FTT_Q8_IME2_DOTS
#undef FTT_Q8_IME2_PRODUCTS
#undef FTT_Q8_IME2_LOAD
#undef FTT_Q8_VECTOR_CLOBBERS

#endif

// Each worker stages one tile from each projection per burst and reuses
// its activation panel across both projections and all its tiles.
template<class Store>
inline bool q8_project_pair_row(const Q8PanelV2 *first, const Q8PanelV2 *second, const ActivationBlock *a,
                                std::int64_t blocks, std::int64_t tiles, Store store) {
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream()) {
        const std::size_t a_bytes = blocks * sizeof(ActivationBlock);
        const std::size_t a_aligned = (a_bytes + 63) & ~std::size_t(63);
        const std::size_t tile_bytes = blocks * sizeof(Q8PanelV2);
        ClusterCopyRing copy_ring;
        const auto dispatch = [&](std::int64_t begin, std::int64_t end, spert::Context *ctx) {
            const auto shared = ctx->shared_buffer();
            auto *tcm = static_cast<std::uint8_t *>(shared.data);
            const auto id = ctx->program_id();
            const bool stage = tcm && shared.size >= a_aligned + 2 * tile_bytes;
            for (auto tile = begin; tile < end; ++tile) {
                const auto *w0 = first + tile * blocks, *w1 = second + tile * blocks;
                alignas(64) float y0[q8_panel_n], y1[q8_panel_n];
                if (stage) {
                    auto *weights = tcm + a_aligned;
                    copy_ring.burst(id, [&] {
                        if (tile == begin) memcpy_tcm_u4(tcm, a, a_bytes);
                        memcpy_tcm_u4(weights, w0, tile_bytes);
                        memcpy_tcm_u4(weights + tile_bytes, w1, tile_bytes);
                    });
                    const auto *activation = reinterpret_cast<const ActivationBlock *>(tcm);
                    const auto *packed = reinterpret_cast<const Q8PanelV2 *>(weights);
                    q8_ime2_dot_tcm(packed, activation, blocks, y0, q8_panel_n, 1);
                    q8_ime2_dot_tcm(packed + blocks, activation, blocks, y1, q8_panel_n, 1);
                } else {
                    q8_ime2_dot<4>(w0, a, blocks, y0, nullptr, q8_panel_n);
                    q8_ime2_dot<4>(w1, a, blocks, y1, nullptr, q8_panel_n);
                }
                store(tile * q8_panel_n, y0, y1);
            }
        };
        auto work = arch::launch_a100(*stream, 0, tiles, dispatch, arch::resident_dispatch);
        if (work.sync() == spert::Status::Ok) return true;
    }
#endif
    arch::parallel_for(tiles, [&](std::int64_t tile) {
        float y0[q8_panel_n], y1[q8_panel_n];
        q8_dot(first + tile * blocks, a, blocks, y0);
        q8_dot(second + tile * blocks, a, blocks, y1);
        store(tile * q8_panel_n, y0, y1);
    });
    return true;
}

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
inline int q8_shared_gate_batch() {
    static const int gate_batch = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_SHARED_GATE_BURST");
        return setting && std::string_view(setting) == "2" ? 2 : 1;
    }();
    return gate_batch;
}

inline void q8_quantize_f32_block(const float *x, ActivationBlock &out);

template<class Prepare, class GateActivation>
inline bool q8_shared_gate_up_slice(int id, ClusterCopyRing &ring,
                                    const Q8PanelV2 *gate, const Q8PanelV2 *up, const ActivationBlock *a,
                                    ActivationBlock *hidden_q8, int hidden, int blocks,
                                    ActivationReady<Prepare> &ready, bool overlap,
                                    ActivationBlock *activation, Q8PanelV2 *weights,
                                    GateActivation activate_and_quantize) {
    const int tiles = hidden / (arch::a100_workers * q8_panel_n);
    if (tiles != 2) throw std::invalid_argument("K3 shared gate worker shape");
    const int first = id * tiles;
    const int batch = q8_shared_gate_batch();
    const auto a_bytes = blocks * sizeof(ActivationBlock);
    const auto stage = [&](const Q8PanelV2 *source, int tile, int count, bool copy_input = false) {
        if (!weights) return;
        ring.burst(id, [&] {
            if (copy_input) memcpy_tcm_u4(activation, a, a_bytes);
            memcpy_tcm_u4(weights, source + tile * blocks, count * blocks * sizeof(Q8PanelV2));
        });
    };
    stage(gate, first, std::min(batch, tiles), !overlap);
    if (overlap) {
        if (!ready.wait()) return false;
        if (weights) memcpy_tcm_u4(activation, a, a_bytes);
    }
    // Shared decode assigns exactly two output tiles to each worker.
    float g[2 * q8_panel_n], u[2 * q8_panel_n];
    for (int i = 0; i < tiles; i += batch) {
        const int count = std::min(batch, tiles - i);
        if (i != 0) stage(gate, first + i, count);
        if (weights) {
            q8_ime2_dot_tcm(weights, activation, blocks, g + i * q8_panel_n, count * q8_panel_n, count);
        } else {
            for (int j = 0; j < count; ++j)
                q8_ime2_dot<4>(gate + (first + i + j) * blocks, a, blocks, g + (i + j) * q8_panel_n);
        }
    }
    for (int i = 0; i < tiles; i += batch) {
        const int count = std::min(batch, tiles - i);
        stage(up, first + i, count);
        if (weights) {
            q8_ime2_dot_tcm(weights, activation, blocks, u, count * q8_panel_n, count);
        } else {
            for (int j = 0; j < count; ++j)
                q8_ime2_dot<4>(up + (first + i + j) * blocks, a, blocks, u + j * q8_panel_n);
        }
        for (int j = 0; j < count; ++j)
            activate_and_quantize(g + (i + j) * q8_panel_n, u + j * q8_panel_n, hidden_q8[first + i + j]);
    }
    return true;
}

template<class Prepare>
inline void q8_shared_gate_up_worker(int id, spert::Context *ctx, ClusterCopyRing &ring,
                                     const Q8PanelV2 *gate_packed, const Q8PanelV2 *up_packed,
                                     const ActivationBlock *a, ActivationBlock *hidden_q8,
                                     int hidden, int in_blocks, ActivationReady<Prepare> &ready) {
    const auto shared = ctx->shared_buffer();
    const auto required = in_blocks * (sizeof(ActivationBlock) + q8_shared_gate_batch() * sizeof(Q8PanelV2));
    const bool stage = shared.data && shared.size >= required;
    auto *activation = stage ? static_cast<ActivationBlock *>(shared.data) : nullptr;
    auto *weights = stage ? reinterpret_cast<Q8PanelV2 *>(activation + in_blocks) : nullptr;
    q8_shared_gate_up_slice(id, ring, gate_packed, up_packed, a, hidden_q8, hidden, in_blocks,
                            ready, ready.enabled(), activation, weights,
        [](const float *gate, const float *up, ActivationBlock &result) {
            alignas(64) float values[q8_panel_n];
            for (int j = 0; j < q8_panel_n;) {
                const auto vl = __riscv_vsetvl_e32m4(q8_panel_n - j);
                const auto g = __riscv_vle32_v_f32m4(gate + j, vl);
                const auto silu = __riscv_vfmul_vv_f32m4(g, sigmoid_rvv(g, vl), vl);
                __riscv_vse32_v_f32m4(values + j,
                    __riscv_vfmul_vv_f32m4(silu, __riscv_vle32_v_f32m4(up + j, vl), vl), vl);
                j += int(vl);
            }
            q8_quantize_f32_block(values, result);
        });
    asm volatile("" ::: "memory");
}

inline void q8_shared_down_slice(int id, ClusterCopyRing &ring, const Q8PanelV2 *source,
                                 const ActivationBlock *hidden_q8, float *out_slice, int tiles,
                                 int blocks, ActivationBlock *activation, Q8PanelV2 *weights,
                                 bool first_staged) {
    if (!weights) {
        for (int t = 0; t < tiles; ++t)
            q8_ime2_dot<4>(source + t * blocks, hidden_q8, blocks, out_slice + t * q8_panel_n);
        return;
    }
    const int batch = std::max(1, tiles / 2);
    const auto a_bytes = blocks * sizeof(ActivationBlock);
    if (first_staged) memcpy_tcm_u4(activation, hidden_q8, a_bytes);
    for (int t = 0; t < tiles; t += batch) {
        const int count = std::min(batch, tiles - t);
        if (t || !first_staged) {
            ring.burst(id, [&] {
                if (t == 0) memcpy_tcm_u4(activation, hidden_q8, a_bytes);
                memcpy_tcm_u4(weights, source + t * blocks, count * blocks * sizeof(Q8PanelV2));
            });
        }
        q8_ime2_dot_tcm(weights, activation, blocks, out_slice + t * q8_panel_n, count * q8_panel_n, count);
    }
}

inline void q8_shared_down_worker(int id, spert::Context *ctx, ClusterCopyRing &ring,
                                  const Q8PanelV2 *down_packed, const ActivationBlock *hidden_q8,
                                  float *out_slice, int out_cols, int hidden_blocks) {
    const int tiles = out_cols / (arch::a100_workers * q8_panel_n);
    const auto shared = ctx->shared_buffer();
    const auto required = hidden_blocks * (sizeof(ActivationBlock) + std::max(1, tiles / 2) * sizeof(Q8PanelV2));
    const bool stage = shared.data && shared.size >= required;
    auto *activation = stage ? static_cast<ActivationBlock *>(shared.data) : nullptr;
    auto *weights = stage ? reinterpret_cast<Q8PanelV2 *>(activation + hidden_blocks) : nullptr;
    q8_shared_down_slice(id, ring, down_packed + id * tiles * hidden_blocks,
                         hidden_q8, out_slice, tiles, hidden_blocks, activation, weights, false);
    asm volatile("" ::: "memory");
}

template<class GateActivation, class Prepare = std::nullptr_t, class Epilogue = std::nullptr_t>
inline bool q8_shared_mlp_row(spert::Stream &stream, const Q8PanelV2 *gate, const Q8PanelV2 *up, const Q8PanelV2 *down,
                              const ActivationBlock *a, float *out, GateActivation activate_and_quantize,
                              Prepare prepare = nullptr, Epilogue epilogue = nullptr) {
    ActivationReady ready(prepare);
    auto *worker = arch::a100_team();
    const bool overlap = ready.enabled() && !worker;
    if (!overlap) ready.run();
    constexpr int workers = arch::a100_workers;
    constexpr int gate_blocks = 2048 / 32, down_blocks = 512 / 32;
    constexpr int down_tiles = (2048 / q8_panel_n) / workers, down_batch = down_tiles / 2;
    constexpr auto activation_bytes = gate_blocks * sizeof(ActivationBlock);
    const int gate_batch = q8_shared_gate_batch();
    const auto gate_bytes = gate_batch * gate_blocks * sizeof(Q8PanelV2);
    constexpr auto down_bytes = down_batch * down_blocks * sizeof(Q8PanelV2);
    const auto required = activation_bytes + std::max(gate_bytes, down_bytes);
    alignas(64) ActivationBlock local_hidden[down_blocks];
    auto *hidden = worker ? worker->team->shared_scratch<ActivationBlock>(down_blocks, 5).data() : local_hidden;
    arch::A100Team team;
    ClusterCopyRing ring;
    const auto dispatch = [&](std::int64_t id, std::int64_t, spert::Context *ctx) {
        int sense = 0;
        const auto shared = ctx->shared_buffer();
        const bool stage = shared.data && shared.size >= required;
        ring.set_unstageable(id, !stage);
        auto *activation = static_cast<ActivationBlock *>(shared.data);
        auto *weights = stage ? reinterpret_cast<Q8PanelV2 *>(activation + gate_blocks) : nullptr;
        const auto *down_weights = down + id * down_tiles * down_blocks;
        try {
            if (stage) {
                if (!q8_shared_gate_up_slice(id, ring, gate, up, a, hidden, 512, gate_blocks,
                                              ready, overlap, activation, weights, activate_and_quantize)) return;
                ring.burst(id, [&] { memcpy_tcm_u4(weights, down_weights, down_bytes); });
            } else if (overlap && !ready.wait()) {
                return;
            }
        } catch (...) {
            if (!worker) team.failed.store(true, std::memory_order_release);
            throw;
        }
        if (worker) worker->barrier();
        else team.barrier(sense);
        if (ring.unstageable()) return;

        const auto project = [&](float *dest) {
            q8_shared_down_slice(id, ring, down_weights, hidden, dest, down_tiles, down_blocks,
                                 activation, weights, true);
        };
        constexpr int columns = down_tiles * q8_panel_n;
        const int col = id * columns;
        if constexpr (!std::is_same_v<Epilogue, std::nullptr_t>) {
            const auto finish = [&] {
                alignas(64) float tile_out[columns];
                project(tile_out);
                epilogue(col, columns, tile_out);
            };
            if constexpr (std::is_pointer_v<Epilogue>) {
                if (epilogue) finish();
                else project(out + col);
            } else {
                finish();
            }
        } else {
            project(out + col);
        }
        asm volatile("" ::: "memory");
    };
    auto work = arch::launch_a100(stream, 0, workers, dispatch, arch::resident_dispatch);
    ready.run();
    return work.sync() == spert::Status::Ok && !ring.unstageable();
}

template<class ApplySigmoid, class Prepare>
[[gnu::noinline]] inline void q8_hc_up_pre_mix_slice(
    int id, spert::Context *ctx, ClusterCopyRing &ring, const Q8PanelV2 *packed,
    const ActivationBlock *a, const float *streams, const float *scale,
    bool uniform_scale, float uniform_alpha, float *out, ApplySigmoid apply_sigmoid,
    ActivationReady<Prepare> &ready, bool overlap) {
    constexpr int blocks = 8, width = 2048, columns = 256, tiles = columns / q8_panel_n;
    static_assert(arch::a100_workers * columns == width);
    constexpr auto activation_bytes = blocks * sizeof(ActivationBlock);
    constexpr auto sum_offset = (activation_bytes + 63) & ~std::size_t(63);
    constexpr auto workspace_bytes = sum_offset + 2 * columns * sizeof(float);
    constexpr auto weight_bytes = tiles * blocks * sizeof(Q8PanelV2);
    const auto shared = ctx->shared_buffer();
    const bool stage = shared.data && shared.size >= workspace_bytes + weight_bytes;
    auto *base = static_cast<std::byte *>(shared.data);
    auto *activation = stage ? reinterpret_cast<ActivationBlock *>(base) : nullptr;
    auto *weights = stage ? reinterpret_cast<Q8PanelV2 *>(base + workspace_bytes) : nullptr;
    const int col = id * columns;
    alignas(64) float local_gate[columns], local_sum[columns];
    auto *gate = stage ? reinterpret_cast<float *>(base + sum_offset) : local_gate;
    auto *sum = stage ? gate + columns : local_sum;
    for (int s = 0; s < 4; ++s) {
        const auto *source = packed + (s * (width / q8_panel_n) + id * tiles) * blocks;
        const int batch = s == 3 ? tiles / 2 : tiles;
        const auto stage_weights = [&](int first) {
            ring.burst(id, [&] { memcpy_tcm_u4(weights, source + first * blocks,
                                               batch * blocks * sizeof(Q8PanelV2)); });
        };
        if (stage) stage_weights(0);
        if (s == 0) {
            if (overlap && !ready.wait()) return;
            if (stage) memcpy_tcm_u4(activation, a, activation_bytes);
        }
        if (stage) {
            q8_ime2_dot_tcm(weights, activation, blocks, gate, batch * q8_panel_n, batch);
            if (batch < tiles) {
                stage_weights(batch);
                q8_ime2_dot_tcm(weights, activation, blocks, gate + batch * q8_panel_n,
                                batch * q8_panel_n, batch);
            }
        } else {
            for (int tile = 0; tile < tiles; ++tile)
                q8_ime2_dot<4>(source + tile * blocks, a, blocks, gate + tile * q8_panel_n);
        }
        apply_sigmoid(gate, columns);
        const auto *values = streams + s * width + col;
        for (int j = 0; j < columns;) {
            const auto vl = __riscv_vsetvl_e32m4(columns - j);
            const auto v = __riscv_vle32_v_f32m4(values + j, vl);
            const auto g = __riscv_vle32_v_f32m4(gate + j, vl);
            auto acc = s == 0 ? __riscv_vfmul_vv_f32m4(v, g, vl)
                              : __riscv_vfmacc_vv_f32m4(__riscv_vle32_v_f32m4(sum + j, vl), v, g, vl);
            if (s == 3) {
                if (uniform_scale) acc = __riscv_vfmul_vf_f32m4(acc, uniform_alpha, vl);
                else if (scale) acc = __riscv_vfmul_vv_f32m4(acc, __riscv_vle32_v_f32m4(scale + col + j, vl), vl);
                __riscv_vse32_v_f32m4(out + col + j, acc, vl);
            } else {
                __riscv_vse32_v_f32m4(sum + j, acc, vl);
            }
            j += int(vl);
        }
    }
    asm volatile("" ::: "memory");
}

inline void q8_hc_up_pre_mix_worker(int id, spert::Context *ctx, ClusterCopyRing &ring,
                                    const Q8PanelV2 *packed, const ActivationBlock *a,
                                    const float *streams, const float *mix_scale, float *out) {
    std::nullptr_t prepare = nullptr;
    ActivationReady ready(prepare);
    q8_hc_up_pre_mix_slice(id, ctx, ring, packed, a, streams, mix_scale, false, 0.f, out,
        [](float *gate, int count) {
            for (int j = 0; j < count;) {
                const auto vl = __riscv_vsetvl_e32m4(count - j);
                const auto value = __riscv_vle32_v_f32m4(gate + j, vl);
                __riscv_vse32_v_f32m4(gate + j, sigmoid_rvv(value, vl), vl);
                j += int(vl);
            }
        }, ready, false);
    asm volatile("" ::: "memory");
}

template<class ApplySigmoid, class Prepare = std::nullptr_t>
inline bool q8_hc_up_pre_mix_row(spert::Stream &stream, const Q8PanelV2 *packed,
                                 const ActivationBlock *a, const float *streams,
                                 const float *scale, bool uniform_scale, float uniform_alpha,
                                 float *out, ApplySigmoid apply_sigmoid, Prepare prepare = nullptr) {
    ActivationReady ready(prepare);
    const bool overlap = ready.enabled() && !arch::a100_team();
    if (!overlap) ready.run();
    ClusterCopyRing ring;
    const auto dispatch = [&](int id, int, spert::Context *ctx) {
        q8_hc_up_pre_mix_slice(id, ctx, ring, packed, a, streams, scale,
                               uniform_scale, uniform_alpha, out, apply_sigmoid, ready, overlap);
        asm volatile("" ::: "memory");
    };
    auto work = arch::launch_a100(stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
    ready.run();
    return work.sync() == spert::Status::Ok;
}

#endif

// The packed tail holds one 16-byte slice per K half and output lane.
inline void q8_hc_down_tail_range(const Q8PanelV2 *panels, const ActivationBlock *a,
                                  std::int64_t blocks, int first, int end, float *out) {
#if defined(FTT_RVV)
    const auto zero = __riscv_vmv_v_x_i32m1(0, 1);
    const auto vl = __riscv_vsetvl_e8m1(16);
#endif
    for (int n = first; n < end; ++n) {
        float acc = 0.f;
        for (std::int64_t k = 0; k < blocks; ++k) {
            const auto &panel = panels[k];
            const auto &weights = panel.qs[n / 8];
            const auto *low = weights[0][n % 8];
            const auto *high = weights[1][n % 8];
#if defined(FTT_RVV)
            if (k + 2 < blocks) {
                const auto &ahead = panels[k + 2];
                __builtin_prefetch(ahead.scale + n, 0, 0);
                __builtin_prefetch(ahead.qs[n / 8][0][n % 8], 0, 0);
                __builtin_prefetch(ahead.qs[n / 8][1][n % 8], 0, 0);
            }
            const auto x0 = __riscv_vle8_v_i8m1(a[k].qs, vl);
            const auto x1 = __riscv_vle8_v_i8m1(a[k].qs + 16, vl);
            auto p = __riscv_vwmul_vv_i16m2(x0, __riscv_vle8_v_i8m1(low, vl), vl);
            p = __riscv_vwmacc_vv_i16m2(p, x1, __riscv_vle8_v_i8m1(high, vl), vl);
            const auto sum = __riscv_vwredsum_vs_i16m2_i32m1(p, zero, vl);
            // Two (-128)*(-128) products are the only sum that wraps.
            const auto wrapped = __riscv_vmseq_vx_i16m2_b8(p, -32768, vl);
            const int dot = __riscv_vmv_x_s_i32m1_i32(sum) + int(__riscv_vcpop_m_b8(wrapped, vl)) * 65536;
#else
            int dot = 0;
            for (int j = 0; j < 16; ++j) dot += a[k].qs[j] * low[j] + a[k].qs[j + 16] * high[j];
#endif
            acc = std::fma(float(dot), a[k].scale * float(panel.scale[n]), acc);
        }
        out[n] = acc;
    }
}

inline void q8_hc_down_tail(const Q8PanelV2 *panels, const ActivationBlock *a,
                            std::int64_t blocks, int lanes, float *out) {
    q8_hc_down_tail_range(panels, a, blocks, 0, lanes, out);
}

template<int Lanes>
inline void q8_hc_down_compact_group(const std::uint8_t *tail, const ActivationBlock *a,
                                     std::int64_t blocks, float *out) {
#if defined(FTT_RVV)
    const auto vl = __riscv_vsetvl_e8m1(16);
    const auto zero = __riscv_vmv_v_x_i32m1(0, 1);
#endif
    float acc[Lanes]{};
    for (std::int64_t k = 0; k < blocks; ++k) {
        const auto &input = a[k];
        const auto *base = tail + k * q8_block_bytes;
#if defined(FTT_RVV)
        const auto x0 = __riscv_vle8_v_i8m1(input.qs, vl);
        const auto x1 = __riscv_vle8_v_i8m1(input.qs + 16, vl);
#endif
        for (int n = 0; n < Lanes; ++n) {
            const auto *block = base + n * blocks * q8_block_bytes;
            _Float16 scale;
            std::memcpy(&scale, block, sizeof(scale));
            const auto *weights = reinterpret_cast<const std::int8_t *>(block + sizeof(scale));
            int dot = 0;
#if defined(FTT_RVV)
            const auto low = __riscv_vle8_v_i8m1(weights, vl);
            const auto high = __riscv_vle8_v_i8m1(weights + 16, vl);
            auto products = __riscv_vwmul_vv_i16m2(x0, low, vl);
            products = __riscv_vwmacc_vv_i16m2(products, x1, high, vl);
            const auto sum = __riscv_vwredsum_vs_i16m2_i32m1(products, zero, vl);
            // Two (-128)*(-128) products are the only sum that wraps.
            const auto wrapped = __riscv_vmseq_vx_i16m2_b8(products, -32768, vl);
            dot = __riscv_vmv_x_s_i32m1_i32(sum) + int(__riscv_vcpop_m_b8(wrapped, vl)) * 65536;
#else
            for (int j = 0; j < 32; ++j) dot += input.qs[j] * weights[j];
#endif
            acc[n] = std::fma(float(dot), input.scale * float(scale), acc[n]);
        }
    }
    std::copy_n(acc, Lanes, out);
}

inline void q8_hc_down_compact_tail(const std::uint8_t *tail, const ActivationBlock *a,
                                    std::int64_t blocks, int lanes, float *out) {
    for (; lanes >= 4; lanes -= 4) {
        q8_hc_down_compact_group<4>(tail, a, blocks, out);
        tail += 4 * blocks * q8_block_bytes;
        out += 4;
    }
    switch (lanes) {
    case 3: q8_hc_down_compact_group<3>(tail, a, blocks, out); break;
    case 2: q8_hc_down_compact_group<2>(tail, a, blocks, out); break;
    case 1: q8_hc_down_compact_group<1>(tail, a, blocks, out); break;
    default: break;
    }
}

inline void q8_hc_down_tail_host(const Q8PanelV2 *packed, const ActivationBlock *a, int cols, float *out) {
    constexpr int blocks = q8_hc_down_blocks;
    const int lanes = cols - q8_hc_down_cols;
    if (lanes <= 0) return;
    if (const auto *tail = q8_hc_down_compact_tail_ptr(packed, cols, blocks))
        q8_hc_down_compact_tail(tail, a, blocks, lanes, out);
    else
        q8_hc_down_tail(packed + (q8_hc_down_cols / q8_panel_n) * blocks, a, blocks, lanes, out);
}
#ifdef FTT_SPACEMIT_SUPER_WORKERS
// out_tail points to the beginning of the tail, and each worker owns one slot.
inline void q8_hc_down_tail_col_worker(int col_idx, const Q8PanelV2 *packed, const ActivationBlock *a,
                                       int cols, float *out_tail) {
    constexpr int blocks = q8_hc_down_blocks;
    if (col_idx < 0 || col_idx >= cols - q8_hc_down_cols) return;
    if (const auto *tail = q8_hc_down_compact_tail_ptr(packed, cols, blocks)) {
        q8_hc_down_compact_group<1>(tail + col_idx * blocks * q8_block_bytes, a, blocks, out_tail + col_idx);
    } else {
        q8_hc_down_tail_range(packed + (q8_hc_down_cols / q8_panel_n) * blocks, a,
                               blocks, col_idx, col_idx + 1, out_tail);
    }
}
#endif

inline void q8_hc_down_packed_tail(const Q8PanelV2 *packed, const ActivationBlock *a, int cols, float *out) {
    q8_hc_down_tail_host(packed, a, cols, out);
}

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
template<class Prepare>
inline void q8_hc_down_slice(int id, spert::Context *ctx, ClusterCopyRing &ring,
                              const Q8PanelV2 *packed, const ActivationBlock *a,
                              float *out, int cols, ActivationReady<Prepare> &ready, bool overlap) {
    constexpr int blocks = q8_hc_down_blocks;
    static_assert(q8_hc_down_cols == arch::a100_workers * q8_panel_n);
    if ((id + 1) * q8_panel_n > cols) return;
    static const int chunk = [] {
        const auto *value = std::getenv("FLAGMEGA_K3_Q8_HC_DOWN_BURST");
        if (!value) value = std::getenv("FLAGMEGA_K3_Q8_HC_DOWN_CHUNK");
        if (value) {
            const std::string_view setting(value);
            if (setting == "128") return 128;
            if (setting == "256") return 256;
            return 64;
        }
        const auto *legacy = std::getenv("FLAGMEGA_K3_Q8_HC_DOWN_SINGLE_BURST");
        return legacy && std::string_view(legacy) != "0" ? 256 : 64;
    }();
    constexpr auto a_bytes = blocks * sizeof(ActivationBlock);
    const auto b_bytes = chunk * sizeof(Q8PanelV2);
    constexpr auto sum_bytes = q8_panel_n * sizeof(float);
    const auto shared = ctx->shared_buffer();
    auto *tcm = static_cast<std::uint8_t *>(shared.data);
    const auto *weights = packed + id * blocks;
    auto *out_tile = out + id * q8_panel_n;
    if (!tcm || shared.size < a_bytes + b_bytes + sum_bytes) {
        if (overlap && !ready.wait()) return;
        q8_ime2_dot<4>(weights, a, blocks, out_tile, nullptr, q8_panel_n);
        return;
    }
    auto *staged = reinterpret_cast<Q8PanelV2 *>(tcm + a_bytes);
    auto *sum = reinterpret_cast<float *>(tcm + a_bytes + b_bytes);
    const auto *activation = reinterpret_cast<const ActivationBlock *>(tcm);
    ring.burst(id, [&] {
        if (!overlap) memcpy_tcm_u4(tcm, a, a_bytes);
        memcpy_tcm_u4(staged, weights, b_bytes);
    });
    if (overlap) {
        if (!ready.wait()) return;
        memcpy_tcm_u4(tcm, a, a_bytes);
    }
    q8_ime2_dot_tcm(staged, activation, chunk, sum, q8_panel_n, 1);
    for (int first = chunk; first < blocks; first += chunk) {
        ring.burst(id, [&] { memcpy_tcm_u4(staged, weights + first, b_bytes); });
        q8_ime2_dot_tcm<false, true>(staged, activation + first, chunk, sum, q8_panel_n, 1);
    }
    std::copy_n(sum, q8_panel_n, out_tile);
    asm volatile("" ::: "memory");
}

template<class Prepare>
inline void q8_hc_down_worker(int id, spert::Context *ctx, ClusterCopyRing &ring,
                              const Q8PanelV2 *packed, const ActivationBlock *a,
                              float *out, int cols, ActivationReady<Prepare> &ready) {
    q8_hc_down_slice(id, ctx, ring, packed, a, out, cols, ready, ready.enabled());
    asm volatile("" ::: "memory");
}

template<class Prepare>
inline bool q8_hc_down_row_impl(spert::Stream &stream, const Q8PanelV2 *packed,
                                const ActivationBlock *a, float *out, int cols,
                                ActivationReady<Prepare> &ready) {
    auto *worker = arch::a100_team();
    const bool overlap = ready.enabled() && !worker;
    if (!overlap) ready.run();
    ClusterCopyRing copy_ring;
    const auto dispatch = [&](int id, int, spert::Context *ctx) {
        q8_hc_down_slice(id, ctx, copy_ring, packed, a, out, cols, ready, overlap);
        asm volatile("" ::: "memory");
    };
    auto work = arch::launch_a100(stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
    ready.run();
    if (!work.valid()) return false;
    if ((!worker || worker->id == 0) && cols > q8_hc_down_cols)
        q8_hc_down_packed_tail(packed, a, cols, out + q8_hc_down_cols);
    return work.sync() == spert::Status::Ok;
}
#endif

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
inline bool q8_decode_stagger() {
    static const bool enabled = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q8_TCM_STAGGER");
        return !setting || std::string_view(setting) != "0";
    }();
    return enabled;
}

inline std::int64_t q8_decode_tiles_per_burst(std::int64_t tile_bytes, std::int64_t max_fit,
                                               std::int64_t tiles_per_worker) {
    static const int override_tiles = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q8_TCM_TILES");
        if (setting && std::strcmp(setting, "1") == 0) return 1;
        if (setting && std::strcmp(setting, "2") == 0) return 2;
        if (setting && std::strcmp(setting, "4") == 0) return 4;
        return 0;
    }();
    static const std::int64_t budget = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q8_TCM_BUDGET_KB");
        if (!setting) return 100 * 1024L;
        char *end = nullptr;
        const long kb = std::strtol(setting, &end, 10);
        return (end != setting && !*end ? std::clamp(kb, 16L, 320L) : 100L) * 1024;
    }();
    const auto target = std::clamp<std::int64_t>(override_tiles ? override_tiles : budget / tile_bytes, 1, max_fit);
    return std::min(target, std::max<std::int64_t>(1, tiles_per_worker / 2));
}
template<class Wait>
inline void q8_decode_tcm_range(int id, spert::Context *ctx, ClusterCopyRing &ring,
                                const Q8PanelV2 *packed, const ActivationBlock *a,
                                std::int64_t cols, std::int64_t blocks, float *dense,
                                std::int64_t begin, std::int64_t end, bool overlap, bool qkv, Wait wait) {
    if (begin == end) return;
    const auto shared = ctx->shared_buffer();
    auto *tcm = static_cast<std::byte *>(shared.data);
    const auto a_bytes = blocks * sizeof(ActivationBlock);
    const auto a_aligned = (a_bytes + 63) & ~std::size_t(63);
    const auto tile_bytes = blocks * sizeof(Q8PanelV2);
    if (!tcm || shared.size < a_aligned + tile_bytes) {
        if (overlap && !wait()) return;
        for (auto n = begin; n < end; ++n) {
            const auto col = n * q8_panel_n;
            const auto lanes = std::min<std::int64_t>(q8_panel_n, cols - col);
            const auto *b = packed + n * blocks;
            const auto *next = n + 1 < end && blocks >= 4 ? b + blocks : nullptr;
            if (qkv) q8_ime2_dot<4, 128, true>(b, a, blocks, dense + col, next, lanes);
            else q8_ime2_dot<4>(b, a, blocks, dense + col, next, lanes);
        }
        return;
    }
    const auto fit = (shared.size - a_aligned) / tile_bytes;
    const auto chunk = q8_decode_tiles_per_burst(tile_bytes, fit, end - begin);
    auto *weights = reinterpret_cast<Q8PanelV2 *>(tcm + a_aligned);
    for (auto n = begin; n < end;) {
        const auto count = std::min(chunk, end - n);
        ring.burst(id, [&] {
            if (n == begin && !overlap) memcpy_tcm_u4(tcm, a, a_bytes);
            memcpy_tcm_u4(weights, packed + n * blocks, count * tile_bytes);
        });
        if (n == begin && overlap) {
            if (!wait()) return;
            memcpy_tcm_u4(tcm, a, a_bytes);
        }
        const auto col = n * q8_panel_n;
        q8_ime2_dot_tcm(weights, reinterpret_cast<const ActivationBlock *>(tcm), blocks,
                         dense + col, cols - col, count);
        n += count;
    }
}

inline void q8_decode_tcm_worker(int id, spert::Context *ctx, ClusterCopyRing &ring,
                                 const Q8PanelV2 *packed, const ActivationBlock *a,
                                 std::int64_t cols, std::int64_t blocks, float *dense) {
    const auto tiles = (cols + q8_panel_n - 1) / q8_panel_n;
    if (blocks <= 0) return;
    q8_decode_tcm_range(id, ctx, ring, packed, a, cols, blocks, dense,
                        id * tiles / arch::a100_workers, (id + 1) * tiles / arch::a100_workers,
                        false, cols == 12288 && blocks == 64, [] { return true; });
    asm volatile("" ::: "memory");
}

#endif

template<class Store, class Prepare = std::nullptr_t>
inline void q8_matmul_impl(const std::uint8_t *canonical, const Q8PanelV2 *packed, std::int64_t stride,
                           const ActivationBlock *a, std::int64_t rows, std::int64_t cols, std::int64_t blocks,
                           float *dense, Store store, Prepare prepare = nullptr) {
    using Index = std::int64_t;
    ActivationReady ready(prepare);
    const Index tiles = (cols + q8_panel_n - 1) / q8_panel_n;
    const auto host = [&](Index tile) {
        const Index col = tile * q8_panel_n, lanes = std::min<Index>(q8_panel_n, cols - col);
        const Q8PanelV2 *b;
        if (packed) {
            b = packed + tile * blocks;
        } else {
            thread_local Scratch<Q8PanelV2> scratch;
            auto panel = scratch.get(blocks);
            for (Index k = 0; k < blocks; ++k) pack_q8(panel[k], canonical + col * stride + k * 34, stride, lanes);
            b = panel.data();
        }
        for (Index r = 0; r < rows; ++r) {
            float result[q8_panel_n];
            if (blocks == 256 && cols > 256 && cols < 288 && col == 256)
                q8_hc_down_tail(b, a + r * blocks, blocks, lanes, result);
            else
                q8_dot(b, a + r * blocks, blocks, result);
            if (dense) std::copy_n(result, lanes, dense + r * cols + col);
            else for (Index n = 0; n < lanes; ++n) store(r, col + n, result[n]);
        }
    };

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (packed && dense && blocks && tiles && (rows == 1 || (rows >= 4 && !arch::a100_team()))) {
        if (auto *stream = arch::a100_stream()) {
            if (rows == 1) {
                const bool hc_down = blocks == 256 && cols > 256 && cols < 288;
                if (hc_down && q8_hc_down_row_impl(*stream, packed, a, dense, cols, ready)) return;
                const bool overlap = !hc_down && ready.enabled() && !arch::a100_team();
                if (!overlap) ready.run();
                static const double host_weight = arch::k3_x100_weight() / 1.15;
                static const double share_override = arch::k3_decode_share("FLAGMEGA_K3_Q8_SHARE", -1);
                const bool qkv = cols == 12288 && blocks == 64;
                constexpr double default_share = 0.0;
                const double base_share = share_override >= 0 ? share_override : default_share;
                const double weight = base_share / (1 - base_share) * host_weight;
                auto *worker = arch::a100_team();
                const Index host_tiles = !worker && tiles >= 32 ? Index(tiles * (weight / (1 + weight))) : 0;
                const bool split_k = tiles < 8 && blocks >= 64;
                const Index dispatch_end = split_k ? arch::a100_workers : tiles;
                // Preserve the K fold when workers split a tile's blocks.
                thread_local Scratch<float> products_storage;
                const auto count = split_k ? tiles * blocks * q8_panel_n : 0;
                const auto products = worker && split_k ? worker->team->shared_scratch<float>(count, 1)
                                                        : products_storage.get(count);
                ClusterCopyRing copy_ring(q8_decode_stagger());
                const auto dispatch = [&](Index begin, Index end, spert::Context *ctx) {
                    const Index id = ctx->program_id();
                    if (!split_k) {
                        q8_decode_tcm_range(id, ctx, copy_ring, packed, a, cols, blocks, dense,
                                            begin, end, overlap, qkv, [&] { return ready.wait(); });
                        return;
                    }
                    const auto shared = ctx->shared_buffer();
                    auto *tcm = static_cast<std::byte *>(shared.data);
                    const Index k_first = id * blocks / arch::a100_workers;
                    const Index k_count = (id + 1) * blocks / arch::a100_workers - k_first;
                    const auto a_bytes = k_count * sizeof(ActivationBlock);
                    const auto a_bytes_aligned = (a_bytes + 63) & ~std::size_t(63);
                    const auto tile_bytes = k_count * sizeof(Q8PanelV2);
                    const bool stage = tcm && shared.size >= a_bytes_aligned + tile_bytes;
                    copy_ring.set_unstageable(id, !stage);
                    if (!stage) return;
                    const Index max_fit = (shared.size - a_bytes_aligned) / tile_bytes;
                    const Index max_chunk = q8_decode_tiles_per_burst(tile_bytes, max_fit, tiles);
                    auto *weights = tcm + a_bytes_aligned;
                    for (Index n = 0; n < tiles;) {
                        const Index count = std::min(max_chunk, tiles - n);
                        copy_ring.burst(id, [&] {
                            if (n == 0 && !overlap) memcpy_tcm_u4(tcm, a + k_first, a_bytes);
                            for (Index i = 0; i < count; ++i)
                                memcpy_tcm_u4(weights + i * tile_bytes, packed + (n + i) * blocks + k_first, tile_bytes);
                        });
                        if (n == 0 && overlap) {
                            if (!ready.wait()) return;
                            memcpy_tcm_u4(tcm, a + k_first, a_bytes);
                        }
                        q8_ime2_dot_tcm<true>(reinterpret_cast<const Q8PanelV2 *>(weights),
                            reinterpret_cast<const ActivationBlock *>(tcm), k_count,
                            products.data() + (n * blocks + k_first) * q8_panel_n, 0, count,
                            (blocks - k_count) * q8_panel_n * sizeof(float));
                        n += count;
                    }
                };
                auto work = arch::launch_a100(*stream, host_tiles, dispatch_end, dispatch, arch::resident_dispatch);
                try {
                    ready.run();
                    arch::parallel_for_x100(0, host_tiles, [&](Index tile) {
                        const Index col = tile * q8_panel_n;
                        q8_dot(packed + tile * blocks, a, blocks, dense + col);
                    });
                } catch (...) {
                    (void)work.sync();
                    throw;
                }
                if (work.sync() != spert::Status::Ok || (split_k && copy_ring.unstageable())) {
                    arch::parallel_for_16(0, tiles, host);
                } else if (split_k) {
                    arch::parallel_for_x100(0, tiles, [&](Index tile) {
                        const Index col = tile * q8_panel_n;
                        const auto *terms = products.data() + tile * blocks * q8_panel_n;
                        const Index lanes = std::min<Index>(q8_panel_n, cols - col);
                        for (Index lane = 0; lane < lanes;) {
                            const auto vl = __riscv_vsetvl_e32m4(lanes - lane);
                            auto sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
                            for (Index k = 0; k < blocks; ++k)
                                sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(terms + k * q8_panel_n + lane, vl), vl);
                            __riscv_vse32_v_f32m4(dense + col + lane, sum, vl);
                            lane += vl;
                        }
                    });
                }
                return;
            }
            ready.run();
            const Index m_tiles = (rows + 7) / 8;
            thread_local Scratch<Q8ActivationTile> storage;
            const auto activation = storage.get(m_tiles * blocks);
            arch::parallel_for(m_tiles, [&](Index m) {
                for (Index k = 0; k < blocks; ++k) {
                    auto &tile = activation[m * blocks + k];
                    for (int r = 0; r < 8; ++r) {
                        if (m * 8 + r < rows) {
                            const auto &block = a[(m * 8 + r) * blocks + k];
                            tile.scale[r] = block.scale;
                            std::memcpy(tile.qs[r], block.qs, 32);
                        } else {
                            tile.scale[r] = 0.f;
                            std::memset(tile.qs[r], 0, 32);
                        }
                    }
                }
            });
            const auto dispatch = [&](Index begin, Index end, spert::Context *ctx) {
                const auto shared = ctx->shared_buffer();
                auto *tcm = static_cast<std::uint8_t *>(shared.data);
                const std::size_t b_bytes = blocks * sizeof(Q8PanelV2);
                const std::size_t a_bytes = blocks * sizeof(Q8ActivationTile);
                // The runtime grants exclusive per-worker TCM. The
                // original aligned buffers also serve as a heap fallback.
                const bool use_tcm = tcm && shared.size >= b_bytes + a_bytes;
                const Index batch = use_tcm ? Index((shared.size - b_bytes) / a_bytes) : m_tiles;
                for (Index m = 0; m < m_tiles; m += batch) {
                    const Index count = std::min(batch, m_tiles - m);
                    const auto *acts = activation.data() + m * blocks;
                    if (use_tcm) {
                        std::memcpy(tcm + b_bytes, acts, count * a_bytes);
                        acts = reinterpret_cast<const Q8ActivationTile *>(tcm + b_bytes);
                    }
                    for (Index n = begin; n < end; ++n) {
                        const auto *panel = packed + n * blocks;
                        if (use_tcm) {
                            std::memcpy(shared.data, panel, b_bytes);
                            panel = reinterpret_cast<const Q8PanelV2 *>(shared.data);
                        }
                        const Index col = n * q8_panel_n;
                        const Index lanes = std::min<Index>(q8_panel_n, cols - col);
                        for (Index i = 0; i < count; ++i) {
                            const Index row = (m + i) * 8;
                            const auto *tile = acts + i * blocks;
                            if (row + 8 <= rows) {
                                q8_ime2_gemm(panel, tile, blocks, dense + row * cols + col, cols, lanes);
                            } else {
                                float tail[8][q8_panel_n];
                                q8_ime2_gemm(panel, tile, blocks, tail[0], q8_panel_n, lanes);
                                for (Index r = 0; r < rows - row; ++r) {
                                    std::copy_n(tail[r], lanes, dense + (row + r) * cols + col);
                                }
                            }
                        }
                    }
                }
            };
            auto work = arch::launch_a100(*stream, 0, tiles, dispatch, arch::resident_dispatch);
            if (work.sync() == spert::Status::Ok) return;
        }
    }
#endif

    ready.run();
    arch::parallel_for_16(0, tiles, host);
}

template<class Store, class Prepare = std::nullptr_t>
inline void q8_matmul(const std::uint8_t *canonical, const Q8PanelV2 *packed, std::int64_t stride,
                      const ActivationBlock *a, std::int64_t rows, std::int64_t cols, std::int64_t blocks,
                      float *dense, Store store, Prepare prepare = nullptr) {
    using Index = std::int64_t;
    if (rows > 1 && rows < 32 && dense) {
        ActivationReady ready(prepare);
        ready.run();
        for (Index row = 0; row < rows; ++row)
            q8_matmul_impl(canonical, packed, stride, a + row * blocks, 1, cols, blocks,
                           dense + row * cols, store);
        return;
    }
    q8_matmul_impl(canonical, packed, stride, a, rows, cols, blocks, dense, store, std::move(prepare));
}

// q8_0_rne_f32 uses an FP32 scale and rounds each scaled value to nearest even.
inline void q8_quantize_f32_block(const float *x, ActivationBlock &out) {
    constexpr int count = 32;
    out.sum = 0;
#if defined(FTT_RVV)
    // LMUL=8 fits the whole block even at the minimum V-extension VLEN.
    const auto vl = __riscv_vsetvl_e32m8(count);
    const auto values = __riscv_vle32_v_f32m8(x, vl);
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    const auto peak = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(values, vl), zero, vl);
    out.scale = __riscv_vfmv_f_s_f32m1_f32(peak) / 127;
    const auto scaled = __riscv_vfmul_vf_f32m8(values, out.scale ? 1 / out.scale : 0, vl);
    const auto ints = __riscv_vfcvt_x_f_v_i32m8_rm(scaled, __RISCV_FRM_RNE, vl);
    const auto halves = __riscv_vnsra_wx_i16m4(ints, 0, vl);
    __riscv_vse8_v_i8m2(out.qs, __riscv_vnsra_wx_i8m2(halves, 0, vl), vl);
#else
    float peak = 0;
    for (int j = 0; j < count; ++j) peak = std::max(peak, std::abs(x[j]));
    out.scale = peak / 127;
    const float inv = out.scale ? 1 / out.scale : 0;
    for (int j = 0; j < count; ++j) out.qs[j] = static_cast<std::int8_t>(std::nearbyint(x[j] * inv));
#endif
}

inline void q8_matmul_f32_a100_quant(const Q8PanelV2 *packed, const float *x, std::int64_t cols,
                                    std::int64_t blocks, float *dense) {
    if (cols <= 0 || blocks <= 0) return;
    using Index = std::int64_t;
    alignas(64) ActivationBlock local[128];
    thread_local Scratch<ActivationBlock> storage;
    auto *worker = arch::a100_team();
    auto *a = worker ? worker->team->shared_scratch<ActivationBlock>(blocks, 1).data()
                     : blocks <= std::ssize(local) ? local : storage.get(blocks).data();
    const auto quantize = [&](Index first, Index end) {
        for (Index k = first; k < end; ++k) q8_quantize_f32_block(x + k * 32, a[k]);
    };
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream(); stream && blocks >= 64 && cols > 7 * q8_panel_n) {
        constexpr int workers = arch::a100_workers;
        arch::A100Team team;
        ClusterCopyRing ring(q8_decode_stagger());
        const auto dispatch = [&](Index id, Index, spert::Context *ctx) {
            quantize(id * blocks / workers, (id + 1) * blocks / workers);
            int sense = 0;
            if (worker) worker->barrier();
            else team.barrier(sense);

            q8_decode_tcm_worker(id, ctx, ring, packed, a, cols, blocks, dense);
            asm volatile("" ::: "memory");
        };
        auto work = arch::launch_a100(*stream, 0, workers, dispatch, arch::resident_dispatch);
        if (work.sync() == spert::Status::Ok) return;
    }
#endif
    if (worker) worker->run_parallel(blocks, quantize);
    else quantize(0, blocks);
    q8_matmul(nullptr, packed, 0, a, 1, cols, blocks, dense, [](auto, auto, auto) {});
}
}
