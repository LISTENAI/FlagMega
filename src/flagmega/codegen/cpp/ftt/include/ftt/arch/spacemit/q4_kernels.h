#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "../../ftt.h"
#include "bf16_kernels.h"
#include "panels.h"
#include "q8_kernels.h"
#include "scratch.h"
#include "tcm_copy.h"

namespace ftt::k3 {
inline constexpr int q4_tile_m = 8;

#if defined(FTT_RVV)
#define FTT_Q4_X100_GROUP(acc) \
    "vsetvli zero, %[bytes], e8, m4, ta, ma\n\t" \
    "vle8.v v16, (t0)\n\t" "addi t0, t0, 128\n\t" \
    "vsrl.vi v20, v16, 4\n\t" "vand.vi v16, v16, 15\n\t" \
    "vwmul.vv v24, v8, v16\n\t" "vwmacc.vv v24, v12, v20\n\t" \
    "vsetvli zero, %[pairs], e32, m8, ta, ma\n\t" \
    "vsra.vi v16, v24, 16\n\t" \
    "vsll.vi v24, v24, 16\n\t" "vsra.vi v24, v24, 16\n\t" \
    "vadd.vv v16, v16, v24\n\t" \
    "vslidedown.vi v24, v16, 4\n\t" "vadd.vv v16, v16, v24\n\t" \
    "vslidedown.vi v24, v16, 2\n\t" "vadd.vv v16, v16, v24\n\t" \
    "vslidedown.vi v24, v16, 1\n\t" "vadd.vv v16, v16, v24\n\t" \
    "vcompress.vm v24, v16, v0\n\t" \
    "vsetivli zero, 8, e16, mf2, ta, ma\n\t" \
    "vle16.v v1, (t3)\n\t" "addi t3, t3, 16\n\t" \
    "vle16.v v16, (t4)\n\t" "addi t4, t4, 16\n\t" \
    "vfwcvt.f.f.v v2, v1\n\t" "vfwcvt.f.f.v v3, v16\n\t" \
    "vsetivli zero, 8, e32, m1, ta, ma\n\t" \
    "vle8.v v1, (t1)\n\t" "addi t1, t1, 8\n\t" "vzext.vf4 v16, v1\n\t" \
    "vle8.v v1, (t2)\n\t" "addi t2, t2, 8\n\t" "vzext.vf4 v17, v1\n\t" \
    "vfcvt.f.xu.v v16, v16\n\t" "vfcvt.f.xu.v v17, v17\n\t" \
    "vfmul.vv v2, v2, v16\n\t" "vfmul.vv v3, v3, v17\n\t" \
    "vfcvt.f.x.v v24, v24\n\t" "vfmul.vv v24, v24, v2\n\t" \
    "vfmacc.vf v24, ft1, v3\n\t" "vfmacc.vf " #acc ", ft0, v24\n\t"

inline void q4_x100_dot(const Q4PanelV2 *panels, const ActivationBlock *a,
                        std::int64_t blocks, float *out) {
    // Four output groups stay in v4-v7. The widened nibble products and
    // reduction share v16-v31, so neither inputs nor accumulators spill.
    asm volatile(
        "vsetvli zero, %[pairs], e32, m8, ta, ma\n\t"
        "vid.v v16\n\t" "vand.vi v16, v16, 7\n\t" "vmseq.vi v0, v16, 0\n\t"
        "vsetivli zero, 8, e32, m1, ta, ma\n\t"
        "vmv.v.i v4, 0\n\t" "vmv.v.i v5, 0\n\t" "vmv.v.i v6, 0\n\t" "vmv.v.i v7, 0\n\t"
        "beqz %[blocks], 5f\n\t"
        ".p2align 4\n1:\n\t"
#if defined(__riscv_zicbop)
        "prefetch.r 512(%[b])\n\t" "prefetch.r 1024(%[b])\n\t" "prefetch.r 1536(%[b])\n\t"
        "li t6, 1\n\t" "beq %[blocks], t6, 3f\n\t"
        "li t6, 4736\n\t" "add t6, %[b], t6\n\t" "prefetch.r 0(t6)\n\t"
        "3:\n\t"
#endif
        "addi t0, %[b], 640\n\t" "addi t1, %[b], 128\n\t" "addi t2, %[b], 384\n\t"
        "li t5, 8\n\t"
        ".p2align 4\n2:\n\t"
#if defined(__riscv_zicbop)
        "li t6, 2\n\t" "ble t5, t6, 4f\n\t" "prefetch.r 1024(t0)\n\t" "4:\n\t"
#endif
        "mv t3, %[b]\n\t" "addi t4, %[b], 64\n\t"
        "flw ft0, 32(%[a])\n\t" "lw t6, 36(%[a])\n\t"
        "negw t6, t6\n\t" "fcvt.s.w ft1, t6\n\t"
        "li t6, 2\n\t"
        "vsetivli zero, 16, e8, m4, ta, ma\n\t"
        "vlse8.v v16, (%[a]), t6\n\t"
        "addi %[a], %[a], 1\n\t" "vlse8.v v20, (%[a]), t6\n\t"
        "addi %[a], %[a], 39\n\t"
        "vsetvli zero, %[bytes], e8, m4, ta, ma\n\t"
        "vid.v v24\n\t" "vand.vi v24, v24, 15\n\t"
        "vrgather.vv v8, v16, v24\n\t" "vrgather.vv v12, v20, v24\n\t"
        FTT_Q4_X100_GROUP(v4)
        FTT_Q4_X100_GROUP(v5)
        FTT_Q4_X100_GROUP(v6)
        FTT_Q4_X100_GROUP(v7)
        "addi t5, t5, -1\n\t" "bnez t5, 2b\n\t"
        "mv %[b], t0\n\t" "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
        "5:\n\t"
        "vse32.v v4, (%[out])\n\t" "addi t0, %[out], 32\n\t"
        "vse32.v v5, (t0)\n\t" "addi t0, t0, 32\n\t"
        "vse32.v v6, (t0)\n\t" "addi t0, t0, 32\n\t"
        "vse32.v v7, (t0)\n\t"
        : [a] "+&r"(a), [b] "+&r"(panels), [blocks] "+&r"(blocks)
        : [out] "r"(out), [bytes] "r"(128), [pairs] "r"(64)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

#undef FTT_Q4_X100_GROUP

// Four rows share each unpacked weight vector on X100. Each int16
// accumulator covers 16 products and widens before combining K halves.
inline void q4_x100_gemm(const Q4PanelV2 *panels, const ActivationBlock *const (&a)[4],
                         std::int64_t blocks, float out[4][q4_panel_n]) {
    const auto vl = __riscv_vsetvl_e8m1(q4_panel_n);
    for (int r = 0; r < 4; ++r) std::fill_n(out[r], q4_panel_n, 0.f);
    for (std::int64_t b = 0; b < blocks; ++b) {
        const auto &panel = panels[b];
        const auto d = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(panel.d, vl), vl);
        const auto dmin = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(panel.dmin, vl), vl);
        for (int g = 0; g < 8; ++g) {
            const auto offset = b * 8 + g;
            const auto &a0 = a[0][offset], &a1 = a[1][offset], &a2 = a[2][offset], &a3 = a[3][offset];
            const auto sc = __riscv_vfcvt_f_xu_v_f32m4(
                __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(panel.scale[g], vl), vl), vl);
            const auto mn = __riscv_vfcvt_f_xu_v_f32m4(
                __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(panel.min[g], vl), vl), vl);
            const auto ds = __riscv_vfmul_vv_f32m4(d, sc, vl);
            const auto dm = __riscv_vfmul_vv_f32m4(dmin, mn, vl);

            auto partial = [&](int first) __attribute__((always_inline)) {
                auto r0 = __riscv_vmv_v_x_i16m2(0, vl), r1 = r0, r2 = r0, r3 = r0;
                for (int k = first; k < first + 8; ++k) {
                    const auto bits = __riscv_vlse8_v_u8m1(panel.qs[g][0] + k, 16, vl);
                    const auto lo = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vand_vx_u8m1(bits, 15, vl));
                    const auto hi = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsrl_vx_u8m1(bits, 4, vl));
                    r0 = __riscv_vwmacc_vx_i16m2(r0, a0.qs[2 * k], lo, vl);
                    r1 = __riscv_vwmacc_vx_i16m2(r1, a1.qs[2 * k], lo, vl);
                    r2 = __riscv_vwmacc_vx_i16m2(r2, a2.qs[2 * k], lo, vl);
                    r3 = __riscv_vwmacc_vx_i16m2(r3, a3.qs[2 * k], lo, vl);
                    r0 = __riscv_vwmacc_vx_i16m2(r0, a0.qs[2 * k + 1], hi, vl);
                    r1 = __riscv_vwmacc_vx_i16m2(r1, a1.qs[2 * k + 1], hi, vl);
                    r2 = __riscv_vwmacc_vx_i16m2(r2, a2.qs[2 * k + 1], hi, vl);
                    r3 = __riscv_vwmacc_vx_i16m2(r3, a3.qs[2 * k + 1], hi, vl);
                }
                return __riscv_vcreate_v_i16m4_i16m8(
                    __riscv_vcreate_v_i16m2_i16m4(r0, r1), __riscv_vcreate_v_i16m2_i16m4(r2, r3));
            };
            const auto low = partial(0), high = partial(8);
            const auto store = [&](vint16m2_t lo, vint16m2_t hi, int r) {
                const auto &x = a[r][offset];
                const auto dot = __riscv_vfcvt_f_x_v_f32m4(__riscv_vwadd_vv_i32m4(lo, hi, vl), vl);
                const auto value = __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vv_f32m4(ds, dot, vl), -float(x.sum), dm, vl);
                const auto acc = __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(out[r], vl), x.scale, value, vl);
                __riscv_vse32_v_f32m4(out[r], acc, vl);
            };
            store(__riscv_vget_v_i16m8_i16m2(low, 0), __riscv_vget_v_i16m8_i16m2(high, 0), 0);
            store(__riscv_vget_v_i16m8_i16m2(low, 1), __riscv_vget_v_i16m8_i16m2(high, 1), 1);
            store(__riscv_vget_v_i16m8_i16m2(low, 2), __riscv_vget_v_i16m8_i16m2(high, 2), 2);
            store(__riscv_vget_v_i16m8_i16m2(low, 3), __riscv_vget_v_i16m8_i16m2(high, 3), 3);
        }
    }
}
#endif

inline void q4_dot(const Q4PanelV2 *panels, const ActivationBlock *a, std::int64_t blocks, float *out) {
#if defined(FTT_RVV)
    if (__riscv_vsetvl_e8m4(128) == 128) {
        q4_x100_dot(panels, a, blocks, out);
        return;
    }
#endif
    std::fill_n(out, q4_panel_n, 0.f);
    for (std::int64_t k = 0; k < blocks; ++k) {
        const auto &p = panels[k];
        for (int g = 0; g < 8; ++g) {
            const auto &x = a[k * 8 + g];
            for (int n = 0; n < q4_panel_n; ++n) {
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const auto bits = p.qs[g][n][j];
                    dot += x.qs[2 * j] * (bits & 15) + x.qs[2 * j + 1] * (bits >> 4);
                }
                out[n] += x.scale * (dot * (float(p.d[n]) * p.scale[g][n])
                                  - x.sum * (float(p.dmin[n]) * p.min[g][n]));
            }
        }
    }
}

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
struct alignas(64) Q4ActivationTile {
    float scale[8];
    float neg_sum[8];
    std::int8_t qs[2][q4_tile_m][16]; // even and odd K planes for two IME2 registers
};
static_assert(sizeof(Q4ActivationTile) == 320 && offsetof(Q4ActivationTile, qs) == 64);

// IME2 i4 takes signed high and unsigned low activation nibbles. Recombine
// their integer dots before applying the two independent Q4_K coefficients.
#define FTT_Q4_IME2_DOTS(lo, hi, w0, w1, w2, w3) \
    ".if %[prefetch] < 0\n\t" \
    "vxor.vv v16, v16, v16\n\t" "vxor.vv v18, v18, v18\n\t" \
    "vxor.vv v20, v20, v20\n\t" "vxor.vv v22, v22, v22\n\t" \
    ".else\n\t" \
    "vmv2r.v v16, v10\n\t" "vmv2r.v v18, v10\n\t" \
    "vmv2r.v v20, v10\n\t" "vmv2r.v v22, v10\n\t" \
    ".endif\n\t" \
    "vmadotsu v16, " #hi ", " #w0 ", i4\n\t" "vmadotsu v18, " #hi ", " #w1 ", i4\n\t" \
    "vmadotsu v20, " #hi ", " #w2 ", i4\n\t" "vmadotsu v22, " #hi ", " #w3 ", i4\n\t" \
    "vsll.vi v16, v16, 4\n\t" "vsll.vi v18, v18, 4\n\t" \
    "vsll.vi v20, v20, 4\n\t" "vsll.vi v22, v22, 4\n\t" \
    "vmadotu v16, " #lo ", " #w0 ", i4\n\t" "vmadotu v18, " #lo ", " #w1 ", i4\n\t" \
    "vmadotu v20, " #lo ", " #w2 ", i4\n\t" "vmadotu v22, " #lo ", " #w3 ", i4\n\t"

#define FTT_Q4_IME2_PACK(first, second, dot) \
    "vpack.vv " #first ", v16, v18, 2\n\t" "vpack.vv " #second ", v20, v22, 2\n\t" \
    "vpack.vv " #dot ", " #first ", " #second ", 3\n\t"

#define FTT_Q4_IME2_COEFFS(scale_ptr, min_ptr, scale, min, d, dmin) \
    "vle8.v v0, (" #scale_ptr ")\n\t" "vzext.vf4 " #scale ", v0\n\t" \
    "vle8.v v0, (" #min_ptr ")\n\t" "vzext.vf4 " #min ", v0\n\t" \
    "vfcvt.f.xu.v " #scale ", " #scale "\n\t" "vfcvt.f.xu.v " #min ", " #min "\n\t" \
    "vfmul.vv " #scale ", " #scale ", " #d "\n\t" "vfmul.vv " #min ", " #min ", " #dmin "\n\t" \
    "addi " #scale_ptr ", " #scale_ptr ", 32\n\t" "addi " #min_ptr ", " #min_ptr ", 32\n\t"

#define FTT_Q4_IME2_COEFFICIENTS FTT_Q4_IME2_COEFFS(t1, t2, v12, v13, v14, v15)

#define FTT_Q4_IME2_HEADER \
    "vsetvli t0, zero, e16, mf2, ta, ma\n\t" \
    "vle16.v v0, (%[b])\n\t" "addi t0, %[b], 64\n\t" "vle16.v v1, (t0)\n\t" \
    "vfwcvt.f.f.v v14, v0\n\t" "vfwcvt.f.f.v v15, v1\n\t" \
    "addi t1, %[b], 128\n\t" "addi t2, %[b], 384\n\t" "addi t3, %[b], 640\n\t" \
    "li t4, 8\n\t"

#define FTT_Q4_IME2_LOAD \
    "vl4r.v v4, (t3)\n\t" "addi t3, t3, 512\n\t"

#define FTT_Q4_IME2_NEXT \
    "addi t4, t4, -1\n\t" "bnez t4, 2b\n\t" \
    "mv %[b], t3\n\t" "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"

#define FTT_Q4_IME2_ACCUMULATE(dot, acc, scale, min) \
    "vfcvt.f.x.v " #dot ", " #dot "\n\t" \
    "vfmul.vv " #dot ", " #dot ", " #scale "\n\t" \
    "vfmacc.vf " #dot ", ft1, " #min "\n\t" \
    "vfmacc.vf " #acc ", ft0, " #dot "\n\t"

#define FTT_Q4_VECTOR_CLOBBERS \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
    "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
    "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

#define FTT_Q4_IME2_UNPACK \
    "vsetvli t0, zero, e8, m1, ta, ma\n\t" "vsrl.vi v1, v0, 4\n\t" \
    "vnpack4.vv v8, v0, v0, 3\n\t" "vnpack4.vv v9, v1, v1, 3\n\t"

#define FTT_Q4_IME2_ACTIVATION \
    "vsetvli t0, zero, e8, mf4, ta, ma\n\t" "vle8.v v0, (%[a])\n\t" \
    "flw ft0, 32(%[a])\n\t" "lw t0, 36(%[a])\n\t" "negw t0, t0\n\t" "fcvt.s.w ft1, t0\n\t" \
    "addi %[a], %[a], 40\n\t" \
    FTT_Q4_IME2_UNPACK \
    "vsetvli t0, zero, e32, m1, ta, ma\n\t"

// One K subblock on A100 (VLEN = 1024 bits). Whole-register loads
// require only element alignment and every record is 16-byte aligned.
struct alignas(16) PackedQ4Act {
    std::uint8_t lo[128], hi[128];
    float scale, neg_sum;
};
static_assert(sizeof(PackedQ4Act) == 272 && offsetof(PackedQ4Act, hi) == 128 &&
              offsetof(PackedQ4Act, scale) == 256 && offsetof(PackedQ4Act, neg_sum) == 260);

inline void pack_q4_act_tcm(const ActivationBlock *src, PackedQ4Act *dst, std::int64_t count) {
    if (count <= 0) return;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        ".p2align 4\n1:\n\t"
        "vsetvli t0, zero, e8, mf4, ta, ma\n\t" "vle8.v v0, (%[src])\n\t"
        "flw ft0, 32(%[src])\n\t" "lw t0, 36(%[src])\n\t" "negw t0, t0\n\t" "fcvt.s.w ft1, t0\n\t"
        FTT_Q4_IME2_UNPACK
        "vs2r.v v8, (%[dst])\n\t"
        "fsw ft0, 256(%[dst])\n\t" "fsw ft1, 260(%[dst])\n\t"
        "addi %[src], %[src], 40\n\t" "addi %[dst], %[dst], 272\n\t"
        "addi %[count], %[count], -1\n\t" "bnez %[count], 1b\n\t"
        ".option pop\n\t"
        : [src] "+&r"(src), [dst] "+&r"(dst), [count] "+&r"(count)
        :
        : "t0", "ft0", "ft1", "v0", "v1", "v8", "v9", "memory");
}

inline void q4_ime2_dot_tcm_prepacked(const Q4PanelV2 *b, const PackedQ4Act *pa,
                                      std::int64_t blocks, float *out) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t" "blez %[blocks], 3f\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_IME2_HEADER
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q4_IME2_LOAD
        "vl2r.v v8, (%[pa])\n\t"
        "flw ft0, 256(%[pa])\n\t" "flw ft1, 260(%[pa])\n\t"
        "addi %[pa], %[pa], 272\n\t"
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v0, v2, v16)
        FTT_Q4_IME2_ACCUMULATE(v16, v24, v12, v13)
        FTT_Q4_IME2_NEXT
        "3:\n\t"
        "vse32.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [pa] "+&r"(pa), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [prefetch] "i"(-1)
        : "t0", "t1", "t2", "t3", "t4", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

[[gnu::noinline]] inline void q4_ime2_dot2_tcm_prepacked(const Q4PanelV2 *w0, const Q4PanelV2 *w1,
    const PackedQ4Act *pa, std::int64_t blocks, float *out0, float *out1) {
    std::int64_t groups;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t" "vmv.v.i v25, 0\n\t"
        "blez %[blocks], 3f\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_IME2_HEADER
        "vle16.v v0, (%[up])\n\t" "addi t0, %[up], 64\n\t" "vle16.v v1, (t0)\n\t"
        "vfwcvt.f.f.v v28, v0\n\t" "vfwcvt.f.f.v v29, v1\n\t"
        "addi t4, %[up], 128\n\t" "addi t5, %[up], 384\n\t" "addi t6, %[up], 640\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "li %[groups], 8\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q4_IME2_LOAD
        "vl2r.v v8, (%[pa])\n\t"
        "flw ft0, 256(%[pa])\n\t" "flw ft1, 260(%[pa])\n\t"
        "addi %[pa], %[pa], 272\n\t"
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_COEFFS(t4, t5, v30, v31, v28, v29)
        "vl4r.v v0, (t6)\n\t" "addi t6, t6, 512\n\t"
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v4, v6, v26)
        FTT_Q4_IME2_DOTS(v8, v9, v0, v1, v2, v3)
        FTT_Q4_IME2_PACK(v4, v6, v16)
        FTT_Q4_IME2_ACCUMULATE(v26, v24, v12, v13)
        FTT_Q4_IME2_ACCUMULATE(v16, v25, v30, v31)
        "addi %[groups], %[groups], -1\n\t" "bnez %[groups], 2b\n\t"
        "mv %[b], t3\n\t" "mv %[up], t6\n\t"
        "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
        "3:\n\t"
        "vse32.v v24, (%[out0])\n\t" "vse32.v v25, (%[out1])\n\t"
        ".option pop\n\t"
        : [pa] "+&r"(pa), [b] "+&r"(w0), [up] "+&r"(w1), [blocks] "+&r"(blocks), [groups] "=&r"(groups)
        : [out0] "r"(out0), [out1] "r"(out1), [prefetch] "i"(-1)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

#if defined(__riscv_zicbop)
#define FTT_Q4_PREFETCH_HEADER(base) \
    ".if %[prefetch] > 0\n\t" \
    "li t0, 1\n\t" "beq %[blocks], t0, 3f\n\t" \
    "li t0, 4736\n\t" "add t0, %[" #base "], t0\n\t" "prefetch.r 0(t0)\n\t" \
    "3:\n\t" \
    ".endif\n\t"
#define FTT_Q4_PREFETCH_SUBBLOCK(payload_ptr, remaining) \
    ".if %[prefetch] == 2\n\t" \
    "li t0, 1\n\t" "beq " #remaining ", t0, 4f\n\t" \
    "prefetch.r 512(" #payload_ptr ")\n\t" "4:\n\t" \
    ".endif\n\t"
#else
#define FTT_Q4_PREFETCH_HEADER(base)
#define FTT_Q4_PREFETCH_SUBBLOCK(payload_ptr, remaining)
#endif

template<int Prefetch>
[[gnu::always_inline]] inline void q4_ime2_dot_impl(const Q4PanelV2 *b, const ActivationBlock *a,
                                              std::int64_t blocks, float *out) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t"
        ".if %[prefetch] >= 0\n\t"
        "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t"
        ".endif\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_PREFETCH_HEADER(b)
        FTT_Q4_IME2_HEADER
        ".p2align 4\n2:\n\t"
        FTT_Q4_PREFETCH_SUBBLOCK(t3, t4)
        FTT_Q4_IME2_LOAD
        FTT_Q4_IME2_ACTIVATION
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v0, v2, v16)
        FTT_Q4_IME2_ACCUMULATE(v16, v24, v12, v13)
        FTT_Q4_IME2_NEXT
        "vse32.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [prefetch] "i"(Prefetch)
        : "t0", "t1", "t2", "t3", "t4", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

template<int Prefetch>
[[gnu::noinline]] inline void q4_ime2_dot_pair_impl(const Q4PanelV2 *b, const Q4PanelV2 *up,
    const ActivationBlock *a, std::int64_t blocks, float *out0, float *out1) {
    std::int64_t groups;
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vmv.v.i v24, 0\n\t" "vmv.v.i v25, 0\n\t"
        ".if %[prefetch] >= 0\n\t"
        "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t"
        ".endif\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_PREFETCH_HEADER(b)
        FTT_Q4_PREFETCH_HEADER(up)
        FTT_Q4_IME2_HEADER
        "vle16.v v0, (%[up])\n\t" "addi t0, %[up], 64\n\t" "vle16.v v1, (t0)\n\t"
        "vfwcvt.f.f.v v28, v0\n\t" "vfwcvt.f.f.v v29, v1\n\t"
        "addi t4, %[up], 128\n\t" "addi t5, %[up], 384\n\t" "addi t6, %[up], 640\n\t"
        "li %[groups], 8\n\t"
        ".p2align 4\n2:\n\t"
        FTT_Q4_PREFETCH_SUBBLOCK(t3, %[groups])
        FTT_Q4_PREFETCH_SUBBLOCK(t6, %[groups])
        FTT_Q4_IME2_LOAD
        FTT_Q4_IME2_ACTIVATION
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_COEFFS(t4, t5, v30, v31, v28, v29)
        "vl4r.v v0, (t6)\n\t" "addi t6, t6, 512\n\t"
        FTT_Q4_IME2_DOTS(v8, v9, v4, v5, v6, v7)
        FTT_Q4_IME2_PACK(v4, v6, v26)
        FTT_Q4_IME2_DOTS(v8, v9, v0, v1, v2, v3)
        FTT_Q4_IME2_PACK(v4, v6, v16)
        FTT_Q4_IME2_ACCUMULATE(v26, v24, v12, v13)
        FTT_Q4_IME2_ACCUMULATE(v16, v25, v30, v31)
        "addi %[groups], %[groups], -1\n\t" "bnez %[groups], 2b\n\t"
        "mv %[b], t3\n\t" "mv %[up], t6\n\t"
        "addi %[blocks], %[blocks], -1\n\t" "bnez %[blocks], 1b\n\t"
        "vse32.v v24, (%[out0])\n\t" "vse32.v v25, (%[out1])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [up] "+&r"(up), [blocks] "+&r"(blocks), [groups] "=&r"(groups)
        : [out0] "r"(out0), [out1] "r"(out1), [prefetch] "i"(Prefetch)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

inline void q4_ime2_dot_tcm(const Q4PanelV2 *b, const ActivationBlock *a, std::int64_t blocks, float *out) {
    q4_ime2_dot_impl<-1>(b, a, blocks, out);
}

inline void q4_ime2_dot_pair_tcm(const Q4PanelV2 *b, const Q4PanelV2 *up, const ActivationBlock *a,
                                std::int64_t blocks, float *out0, float *out1) {
    q4_ime2_dot_pair_impl<-1>(b, up, a, blocks, out0, out1);
}

inline int q4_ime2_prefetch(int fallback) {
    static const int policy = [] {
        const char *value = std::getenv("FLAGMEGA_K3_Q4_PREFETCH");
        if (value && std::string_view(value) == "none") return 0;
        if (value && std::string_view(value) == "header") return 1;
        if (value && std::string_view(value) == "512") return 2;
        return -1;
    }();
    return policy >= 0 ? policy : fallback;
}

template<int Prefetch>
[[gnu::noinline]] inline void q4_ime2_dot_dram(const Q4PanelV2 *b, const ActivationBlock *a,
                                             std::int64_t blocks, float *out) {
    q4_ime2_dot_impl<Prefetch>(b, a, blocks, out);
}

inline void q4_ime2_dot(const Q4PanelV2 *b, const ActivationBlock *a, std::int64_t blocks, float *out) {
    switch (q4_ime2_prefetch(1)) {
    case 1: return q4_ime2_dot_dram<1>(b, a, blocks, out);
    case 2: return q4_ime2_dot_dram<2>(b, a, blocks, out);
    default: return q4_ime2_dot_dram<0>(b, a, blocks, out);
    }
}

inline void q4_ime2_dot_pair(const Q4PanelV2 *b0, const Q4PanelV2 *b1, const ActivationBlock *a,
                            std::int64_t blocks, float *out0, float *out1) {
    switch (q4_ime2_prefetch(2)) {
    case 1: return q4_ime2_dot_pair_impl<1>(b0, b1, a, blocks, out0, out1);
    case 2: return q4_ime2_dot_pair_impl<2>(b0, b1, a, blocks, out0, out1);
    default: return q4_ime2_dot_pair_impl<0>(b0, b1, a, blocks, out0, out1);
    }
}

#undef FTT_Q4_PREFETCH_HEADER
#undef FTT_Q4_PREFETCH_SUBBLOCK
#undef FTT_Q4_IME2_ACTIVATION
#undef FTT_Q4_IME2_UNPACK

#define FTT_Q4_IME2_LOAD_ROW(scale, sum, fa, ft) \
    "flw " #fa ", " #scale "(%[a])\n\t" "flw " #ft ", " #sum "(%[a])\n\t"

#define FTT_Q4_IME2_SCALE_ROWS(d0, d1, d2, d3, a0, a1, a2, a3, f0, f1, f2, f3, s0, s1, s2, s3) \
    "vfmul.vv " #d0 ", " #d0 ", v12\n\t" "vfmul.vv " #d1 ", " #d1 ", v12\n\t" \
    "vfmul.vv " #d2 ", " #d2 ", v12\n\t" "vfmul.vv " #d3 ", " #d3 ", v12\n\t" \
    "vfmacc.vf " #d0 ", " #s0 ", v13\n\t" "vfmacc.vf " #d1 ", " #s1 ", v13\n\t" \
    "vfmacc.vf " #d2 ", " #s2 ", v13\n\t" "vfmacc.vf " #d3 ", " #s3 ", v13\n\t" \
    "vfmacc.vf " #a0 ", " #f0 ", " #d0 "\n\t" "vfmacc.vf " #a1 ", " #f1 ", " #d1 "\n\t" \
    "vfmacc.vf " #a2 ", " #f2 ", " #d2 "\n\t" "vfmacc.vf " #a3 ", " #f3 ", " #d3 "\n\t"

// For eight rows the i8 instruction processes both M halves at once.
// Expand the packed even and odd weight nibbles in registers and dot each
// against its matching half of the gathered activation tile.
#define FTT_Q4_IME2_M8 \
    "vsetvli t0, zero, e8, m4, ta, ma\n\t" \
    "vand.vi v0, v4, 15\n\t" "vsrl.vi v4, v4, 4\n\t" \
    "addi t5, %[a], 64\n\t" "vl2r.v v8, (t5)\n\t" \
    "vsetvli t0, zero, e32, m1, ta, ma\n\t" \
    "vmv2r.v v16, v10\n\t" "vmv2r.v v18, v10\n\t" \
    "vmv2r.v v20, v10\n\t" "vmv2r.v v22, v10\n\t" \
    "vmadotsu v16, v8, v0, i8\n\t" "vmadotsu v18, v8, v1, i8\n\t" \
    "vmadotsu v20, v8, v2, i8\n\t" "vmadotsu v22, v8, v3, i8\n\t" \
    "vmadotsu v16, v9, v4, i8\n\t" "vmadotsu v18, v9, v5, i8\n\t" \
    "vmadotsu v20, v9, v6, i8\n\t" "vmadotsu v22, v9, v7, i8\n\t" \
    "vpack.vv v0, v16, v18, 2\n\t" "vpack.vv v2, v20, v22, 2\n\t" \
    "vpack.vv v4, v17, v19, 2\n\t" "vpack.vv v6, v21, v23, 2\n\t" \
    "vpack.vv v16, v0, v2, 3\n\t" "vpack.vv v18, v1, v3, 3\n\t" \
    "vpack.vv v20, v4, v6, 3\n\t" "vpack.vv v22, v5, v7, 3\n\t"

inline void q4_ime2_gemm(const Q4PanelV2 *b, const Q4ActivationTile *a, std::int64_t blocks,
                         float out[q4_tile_m][q4_panel_n]) {
    asm volatile(
        ".option push\n.option arch, +xsmtvdotii\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t" "vmv.v.i v24, 0\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t" "vmv.v.i v10, 0\n\t"
        ".p2align 4\n1:\n\t"
        FTT_Q4_IME2_HEADER
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        FTT_Q4_IME2_LOAD
        ".p2align 4\n2:\n\t"
        FTT_Q4_IME2_COEFFICIENTS
        FTT_Q4_IME2_LOAD_ROW(0, 32, fa0, ft0)
        FTT_Q4_IME2_LOAD_ROW(4, 36, fa1, ft1)
        FTT_Q4_IME2_LOAD_ROW(8, 40, fa2, ft2)
        FTT_Q4_IME2_LOAD_ROW(12, 44, fa3, ft3)
        FTT_Q4_IME2_LOAD_ROW(16, 48, fa4, ft4)
        FTT_Q4_IME2_LOAD_ROW(20, 52, fa5, ft5)
        FTT_Q4_IME2_LOAD_ROW(24, 56, fa6, ft6)
        FTT_Q4_IME2_LOAD_ROW(28, 60, fa7, ft7)
        FTT_Q4_IME2_M8
        "li t0, 1\n\t" "beq t4, t0, 3f\n\t"
        FTT_Q4_IME2_LOAD
        "3: vsetvli t0, zero, e32, m8, ta, ma\n\t" "vfcvt.f.x.v v16, v16\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        FTT_Q4_IME2_SCALE_ROWS(v16, v17, v18, v19, v24, v25, v26, v27, fa0, fa1, fa2, fa3, ft0, ft1, ft2, ft3)
        FTT_Q4_IME2_SCALE_ROWS(v20, v21, v22, v23, v28, v29, v30, v31, fa4, fa5, fa6, fa7, ft4, ft5, ft6, ft7)
        "addi %[a], %[a], 320\n\t"
        FTT_Q4_IME2_NEXT
        "vs8r.v v24, (%[out])\n\t"
        ".option pop\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out)
        : "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
          "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", FTT_Q4_VECTOR_CLOBBERS, "memory");
}

#undef FTT_Q4_IME2_DOTS
#undef FTT_Q4_IME2_PACK
#undef FTT_Q4_IME2_COEFFICIENTS
#undef FTT_Q4_IME2_COEFFS
#undef FTT_Q4_IME2_HEADER
#undef FTT_Q4_IME2_LOAD
#undef FTT_Q4_IME2_NEXT
#undef FTT_Q4_IME2_ACCUMULATE
#undef FTT_Q4_IME2_LOAD_ROW
#undef FTT_Q4_IME2_SCALE_ROWS
#undef FTT_Q4_IME2_M8
#undef FTT_Q4_VECTOR_CLOBBERS
#endif

struct Q4Bank {
    const std::uint8_t *canonical;
    const Q4PanelV2 *packed;
    std::int64_t expert_stride, row_stride;
};

namespace routed_q4 {
inline constexpr int routes = 8, inner = 512, columns = 2048;
inline constexpr int down_blocks = inner / 256, down_tiles = columns / q4_panel_n;
inline constexpr int tiles_per_worker = down_tiles / routes;

inline const Q4PanelV2 *panel(const Q4Bank &bank, std::int64_t expert, std::int64_t tile,
                              std::int64_t tiles, std::int64_t blocks, int lanes,
                              Q4PanelV2 *scratch) {
    if (bank.packed) return bank.packed + (expert * tiles + tile) * blocks;
    const auto *raw = bank.canonical + expert * bank.expert_stride + tile * q4_panel_n * bank.row_stride;
    for (std::int64_t b = 0; b < blocks; ++b) pack_q4(scratch[b], raw + b * 144, bank.row_stride, lanes);
    return scratch;
}

inline void add(float *out, const float *source, float weight, int count) {
#if defined(FTT_RVV)
    for (int i = 0; i < count;) {
        const auto vl = __riscv_vsetvl_e32m4(count - i);
        const auto y = __riscv_vle32_v_f32m4(out + i, vl);
        const auto value = __riscv_vle32_v_f32m4(source + i, vl);
        __riscv_vse32_v_f32m4(out + i, __riscv_vfmacc_vf_f32m4(y, weight, value, vl), vl);
        i += vl;
    }
#else
    for (int i = 0; i < count; ++i) {
        const float product = source[i] * weight;
        out[i] += product;
    }
#endif
}

inline void quantize_rne_hp_block(const float *x, ActivationBlock *out) {
    float scales[8], mean = 0.f;
    const auto store_scales = [&] {
        const float average = mean / 8;
        const float inverse_mean = average ? 1 / average : 0;
        const float rounded_mean = static_cast<_Float16>(average);
        for (int g = 0; g < 8; ++g)
            out[g].scale = float(static_cast<_Float16>(scales[g] * inverse_mean)) * rounded_mean;
    };
#if defined(FTT_RVV)
    if (__riscv_vsetvlmax_e32m1() >= 32) {
        constexpr std::size_t vl = 32;
        const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
        const auto zero_sum = __riscv_vmv_v_x_i32m1(0, 1);
        for (int g = 0; g < 8; ++g) {
            const auto values = __riscv_vle32_v_f32m1(x + g * vl, vl);
            const auto peak = __riscv_vfredmax_vs_f32m1_f32m1(__riscv_vfabs_v_f32m1(values, vl), zero, vl);
            const float scale = __riscv_vfmv_f_s_f32m1_f32(peak) / 127;
            scales[g] = scale;
            mean += scale;
            const float inverse = scale ? 1 / scale : 0;
            const auto v = __riscv_vfmul_vf_f32m1(values, inverse, vl);
            const auto q = __riscv_vfcvt_x_f_v_i32m1_rm(v, __RISCV_FRM_RNE, vl);
            const auto sum = __riscv_vredsum_vs_i32m1_i32m1(q, zero_sum, vl);
            out[g].sum = __riscv_vmv_x_s_i32m1_i32(sum);
            const auto half = __riscv_vnsra_wx_i16mf2(q, 0, vl);
            __riscv_vse8_v_i8mf4(out[g].qs, __riscv_vnsra_wx_i8mf4(half, 0, vl), vl);
        }
        store_scales();
        return;
    }
#endif
    for (int g = 0; g < 8; ++g) {
        const auto *source = x + g * 32;
#if defined(FTT_RVV)
        auto peak_vector = __riscv_vfmv_v_f_f32m1(0.f, 1);
        for (int k = 0; k < 32;) {
            const auto vl = __riscv_vsetvl_e32m4(32 - k);
            const auto values = __riscv_vle32_v_f32m4(source + k, vl);
            peak_vector = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(values, vl), peak_vector, vl);
            k += vl;
        }
        const float peak = __riscv_vfmv_f_s_f32m1_f32(peak_vector);
#else
        float peak = 0.f;
        for (int k = 0; k < 32; ++k) peak = std::max(peak, std::abs(source[k]));
#endif
        scales[g] = peak / 127;
        mean += scales[g];
    }
    store_scales();
    for (int g = 0; g < 8; ++g) {
        auto &a = out[g];
        const float inverse = scales[g] ? 1 / scales[g] : 0;
        a.sum = 0;
        const auto *source = x + g * 32;
#if defined(FTT_RVV)
        auto sum = __riscv_vmv_v_x_i32m1(0, 1);
        for (int k = 0; k < 32;) {
            const auto vl = __riscv_vsetvl_e32m4(32 - k);
            const auto v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(source + k, vl), inverse, vl);
            const auto q = __riscv_vfcvt_x_f_v_i32m4_rm(v, __RISCV_FRM_RNE, vl);
            sum = __riscv_vredsum_vs_i32m4_i32m1(q, sum, vl);
            const auto half = __riscv_vnsra_wx_i16m2(q, 0, vl);
            __riscv_vse8_v_i8m1(a.qs + k, __riscv_vnsra_wx_i8m1(half, 0, vl), vl);
            k += vl;
        }
        a.sum = __riscv_vmv_x_s_i32m1_i32(sum);
#else
        for (int k = 0; k < 32; ++k) {
            const int q = int(std::nearbyint(source[k] * inverse));
            a.qs[k] = static_cast<std::int8_t>(q);
            a.sum += q;
        }
#endif
    }
}
} // namespace routed_q4

// Decode contract: eight routing slots, K=512 and N=2048. Each activation
// row belongs to a slot, including when more than one slot names an expert.
inline void q4_down_colmajor_tcm(const Q4Bank &bank, const ActivationBlock *activation,
                                 std::span<const std::int64_t, 8> experts,
                                 std::span<const float, 8> route_weight, float *out) {
    using namespace routed_q4;
    struct alignas(64) Workspace {
        Q4PanelV2 weights[tiles_per_worker * down_blocks];
        ActivationBlock a[down_blocks * 8];
        float sum[tiles_per_worker * q4_panel_n];
    };
    static_assert(sizeof(Workspace::weights) == 75776);
    const auto run = [&](int worker, Workspace &scratch, [[maybe_unused]] bool staged,
                         [[maybe_unused]] ClusterCopyRing *ring) {
        const int first_tile = worker * tiles_per_worker;
        std::fill(std::begin(scratch.sum), std::end(scratch.sum), 0.f);
        for (int slot = 0; slot < routes; ++slot) {
            const auto *a = activation + slot * down_blocks * 8;
            const auto expert = experts[slot];
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
            if (staged) {
                ring->burst(worker, [&] {
                    memcpy_tcm_u4(scratch.a, a, sizeof(scratch.a));
                    memcpy_tcm_u4(scratch.weights, bank.packed + (expert * down_tiles + first_tile) * down_blocks,
                                  sizeof(scratch.weights));
                });
                for (int t = 0; t < tiles_per_worker; ++t) {
                    float dot[q4_panel_n];
                    q4_ime2_dot_tcm(scratch.weights + t * down_blocks, scratch.a, down_blocks, dot);
                    add(scratch.sum + t * q4_panel_n, dot, route_weight[slot], q4_panel_n);
                }
                continue;
            }
#endif
            for (int t = 0; t < tiles_per_worker; ++t) {
                const auto *w = panel(bank, expert, first_tile + t, down_tiles, down_blocks,
                                      q4_panel_n, scratch.weights);
                float dot[q4_panel_n];
                q4_dot(w, a, down_blocks, dot);
                add(scratch.sum + t * q4_panel_n, dot, route_weight[slot], q4_panel_n);
            }
        }
        std::copy_n(scratch.sum, tiles_per_worker * q4_panel_n, out + first_tile * q4_panel_n);
    };
    const auto host = [&](int worker) {
        thread_local Workspace scratch;
        run(worker, scratch, false, nullptr);
    };
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream(); stream && bank.packed) {
        ClusterCopyRing ring;
        const auto dispatch = [&](int worker, int, spert::Context *ctx) {
            const auto shared = ctx->shared_buffer();
            if (shared.data && shared.size >= sizeof(Workspace))
                run(worker, *::new (shared.data) Workspace, true, &ring);
            else
                host(worker);
        };
        auto work = arch::launch_a100(*stream, 0, routes, dispatch, arch::resident_dispatch);
        if (work.sync() == spert::Status::Ok) return;
    }
#endif
    arch::parallel_for_16(0, routes, host);
}

inline void q4_scalar_gate_activation(const float *gate, const float *up, float *out) {
    for (int n = 0; n < q4_panel_n; ++n) out[n] = ftt::silu(gate[n]) * up[n];
}

template<class GateActivation>
inline void q4_activate_gate(GateActivation &activate, const float *g, const float *u, float *out, int count) {
    if constexpr (std::is_invocable_v<GateActivation &, const float *, const float *, float *, int>) {
        activate(g, u, out, count);
    } else {
        for (int i = 0; i < count; i += q4_panel_n)
            activate(g + i, u + i, out + i);
    }
}

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
template<class GateActivation>
inline bool q4_routed_moe_stream(spert::Stream &stream, const Q4Bank &gate, const Q4Bank &up, const Q4Bank &down,
                                const ActivationBlock *activation, std::int64_t gate_blocks,
                                std::span<const std::int64_t, 8> experts, std::span<const float, 8> route_weight,
                                float *out, GateActivation activate_gate) {
    using namespace routed_q4;
    static_assert(routes == arch::a100_workers);
    constexpr int gate_tiles = inner / q4_panel_n, gate_per_worker = gate_tiles / routes;
    constexpr auto down_panels = tiles_per_worker * down_blocks;
    struct alignas(64) Workspace {
        float sum[tiles_per_worker * q4_panel_n];
        float gate[gate_per_worker * q4_panel_n];
    };
    const auto a_bytes = gate_blocks * 8 * sizeof(ActivationBlock);
    const auto weight_offset = (sizeof(Workspace) + a_bytes + 63) & ~std::size_t(63);
    const auto panels = std::max<std::int64_t>(gate_per_worker * gate_blocks, down_panels);
    const auto bytes = weight_offset + panels * sizeof(Q4PanelV2);
    alignas(64) float hidden[inner];
    alignas(64) ActivationBlock down_activation[down_blocks * 8];
    // Resident dispatch assigns exactly one range item to each core.
    arch::A100Team team;
    std::atomic<bool> stage{true};
    ClusterCopyRing ring;
    const auto dispatch = [&](std::int64_t worker, std::int64_t, spert::Context *ctx) {
        int sense = 0;
        const auto buffer = ctx->shared_buffer();
        if (!buffer.data || buffer.size < bytes) stage.store(false, std::memory_order_relaxed);
        team.barrier(sense);
        if (!stage.load(std::memory_order_relaxed)) return;
        auto *base = static_cast<std::byte *>(buffer.data);
        auto &scratch = *::new (base) Workspace{};
        auto *a = reinterpret_cast<ActivationBlock *>(base + sizeof(Workspace));
        auto *weights = reinterpret_cast<Q4PanelV2 *>(base + weight_offset);
        const auto stage_weights = [&](const Q4PanelV2 *bank, std::int64_t tile, std::int64_t count) {
            ring.burst(worker, [&] { memcpy_tcm_u4(weights, bank + tile, count * sizeof(Q4PanelV2)); });
        };
        memcpy_tcm_u4(a, activation, a_bytes);
        for (int route = 0; route < routes; ++route) {
            const auto expert = experts[route];
            const auto gate_at = (expert * gate_tiles + worker * gate_per_worker) * gate_blocks;
            stage_weights(gate.packed, gate_at, gate_per_worker * gate_blocks);
            for (int t = 0; t < gate_per_worker; ++t)
                q4_ime2_dot_tcm(weights + t * gate_blocks, a, gate_blocks, scratch.gate + t * q4_panel_n);
            team.barrier(sense);
            stage_weights(up.packed, gate_at, gate_per_worker * gate_blocks);
            for (int t = 0; t < gate_per_worker; ++t) {
                float dot[q4_panel_n];
                q4_ime2_dot_tcm(weights + t * gate_blocks, a, gate_blocks, dot);
                q4_activate_gate(activate_gate, scratch.gate + t * q4_panel_n, dot,
                                 hidden + (worker * gate_per_worker + t) * q4_panel_n, q4_panel_n);
            }
            team.barrier(sense);
            if (worker < down_blocks)
                quantize_rne_hp_block(hidden + worker * 256, down_activation + worker * 8);
            const auto down_at = (expert * down_tiles + worker * tiles_per_worker) * down_blocks;
            stage_weights(down.packed, down_at, down_panels);
            team.barrier(sense);
            for (int t = 0; t < tiles_per_worker; ++t) {
                float dot[q4_panel_n];
                q4_ime2_dot_tcm(weights + t * down_blocks, down_activation, down_blocks, dot);
                auto *sum = scratch.sum + t * q4_panel_n;
                const auto vl = __riscv_vsetvl_e32m4(q4_panel_n);
                const auto acc = __riscv_vle32_v_f32m4(sum, vl);
                const auto value = __riscv_vle32_v_f32m4(dot, vl);
                __riscv_vse32_v_f32m4(sum, __riscv_vfmacc_vf_f32m4(acc, route_weight[route], value, vl), vl);
            }
            team.barrier(sense);
        }
        std::copy_n(scratch.sum, tiles_per_worker * q4_panel_n, out + worker * tiles_per_worker * q4_panel_n);
    };
    auto work = arch::launch_a100(stream, 0, routes, dispatch, arch::resident_dispatch);
    return work.sync() == spert::Status::Ok && stage.load(std::memory_order_relaxed);
}
#endif

using Q4Panel = Q4PanelV2;

namespace routed_q4 {
inline constexpr int gate_batch = 4;
inline constexpr int wide_gate_batch = 8;
struct alignas(64) ExpertWorkspace {
    float hidden[inner];
    ActivationBlock quantized[down_blocks * 8];
    float g[wide_gate_batch * q4_panel_n], u[wide_gate_batch * q4_panel_n];
};

inline void quantize_expert_hidden(ExpertWorkspace &scratch) {
    for (int block = 0; block < down_blocks; ++block)
        quantize_rne_hp_block(scratch.hidden + block * 256, scratch.quantized + block * 8);
}

template<class GateActivation>
inline void expert_host(const Q4Bank &gate, const Q4Bank &up, const Q4Bank &down,
                        const ActivationBlock *activation, std::int64_t gate_blocks,
                        std::int64_t expert, float *result, GateActivation &activate_gate) {
    constexpr int gate_tiles = inner / q4_panel_n;
    thread_local ExpertWorkspace scratch;
    thread_local Scratch<Q4PanelV2> storage;
    auto *weights = gate.packed && up.packed && down.packed
        ? nullptr : storage.get(std::max<std::int64_t>(2 * gate_blocks, down_blocks)).data();
    for (int t = 0; t < gate_tiles; t += gate_batch) {
        for (int i = 0; i < gate_batch; ++i) {
            const auto *g = panel(gate, expert, t + i, gate_tiles, gate_blocks, q4_panel_n, weights);
            const auto *u = panel(up, expert, t + i, gate_tiles, gate_blocks, q4_panel_n,
                                  up.packed ? nullptr : weights + gate_blocks);
            q4_dot(g, activation, gate_blocks, scratch.g + i * q4_panel_n);
            q4_dot(u, activation, gate_blocks, scratch.u + i * q4_panel_n);
        }
        q4_activate_gate(activate_gate, scratch.g, scratch.u, scratch.hidden + t * q4_panel_n,
                         gate_batch * q4_panel_n);
    }
    quantize_expert_hidden(scratch);
    for (int t = 0; t < down_tiles; ++t) {
        const auto *w = panel(down, expert, t, down_tiles, down_blocks, q4_panel_n, weights);
        q4_dot(w, scratch.quantized, down_blocks, result + t * q4_panel_n);
    }
}

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
template<class GateActivation, class Wait>
inline bool expert_worker(int slot, spert::Context *ctx, ClusterCopyRing &ring,
                          const Q4Panel *gate, const Q4Panel *up, const Q4Panel *down,
                          const ActivationBlock *activation, std::int64_t expert, float *result,
                          std::int64_t gate_blocks, GateActivation &activate_gate, Wait wait, bool overlap) {
    constexpr int gate_tiles = inner / q4_panel_n, down_batch = 16;
    static_assert(gate_tiles % gate_batch == 0 && down_tiles == 4 * down_batch);
    static const bool prepack = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q4_PREPACK");
        return !setting || std::string_view(setting) != "0";
    }();
    static const bool four_bursts = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q4_DOWN_SCHEDULE");
        return !setting || std::string_view(setting) != "5burst";
    }();
    static const bool dot2 = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q4_DOT2");
        return !setting || std::string_view(setting) != "0";
    }();
    static const bool wide_requested = [] {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q4_WIDE_BATCH");
        return setting && std::string_view(setting) == "1";
    }();
    const auto act_bytes = std::max(gate_blocks, std::int64_t(down_blocks)) * 8
                         * (prepack ? sizeof(PackedQ4Act) : sizeof(ActivationBlock));
    const auto offset = (sizeof(ExpertWorkspace) + act_bytes + 63) & ~std::size_t(63);
    const auto fits = [&](std::size_t size, int gate_count, int down_count) {
        return size >= offset + std::max<std::int64_t>(gate_count * gate_blocks, down_count * down_blocks)
                              * sizeof(Q4Panel);
    };
    const auto shared = ctx->shared_buffer();
    if (!shared.data || !fits(shared.size, gate_batch, down_batch)) return false;
    const bool wide = wide_requested && fits(shared.size, wide_gate_batch, 32);
    const int gate_count = wide ? wide_gate_batch : gate_batch;

    auto *base = static_cast<std::byte *>(shared.data);
    auto &scratch = *::new (base) ExpertWorkspace;
    auto *a = reinterpret_cast<ActivationBlock *>(base + sizeof(ExpertWorkspace));
    auto *packed_a = reinterpret_cast<PackedQ4Act *>(a);
    auto *weights = reinterpret_cast<Q4Panel *>(base + offset);
    const auto stage_activation = [&](const ActivationBlock *src, std::int64_t blocks) {
        if (prepack) pack_q4_act_tcm(src, packed_a, blocks * 8);
        else memcpy_tcm_u4(a, src, blocks * 8 * sizeof(*a));
    };
    const auto stage = [&](const Q4Panel *source, std::int64_t panels) {
        ring.burst(slot, [&] { memcpy_tcm_u4(weights, source, panels * sizeof(*weights)); });
    };
    const auto project = [&](int count, std::int64_t blocks, float *dst) {
        if (prepack && dot2) {
            for (int i = 0; i < count; i += 2)
                q4_ime2_dot2_tcm_prepacked(weights + i * blocks, weights + (i + 1) * blocks,
                                          packed_a, blocks, dst + i * q4_panel_n, dst + (i + 1) * q4_panel_n);
        } else {
            for (int i = 0; i < count; ++i) {
                const auto *w = weights + i * blocks;
                if (prepack) q4_ime2_dot_tcm_prepacked(w, packed_a, blocks, dst + i * q4_panel_n);
                else q4_ime2_dot_tcm(w, a, blocks, dst + i * q4_panel_n);
            }
        }
    };
    if (!overlap) stage_activation(activation, gate_blocks);
    const auto *g = gate + expert * gate_tiles * gate_blocks;
    const auto *u = up + expert * gate_tiles * gate_blocks;
    for (int t = 0; t < gate_tiles; t += gate_count) {
        stage(g + t * gate_blocks, gate_count * gate_blocks);
        if (t == 0 && overlap) {
            if (!wait()) return false;
            stage_activation(activation, gate_blocks);
        }
        project(gate_count, gate_blocks, scratch.g);
        stage(u + t * gate_blocks, gate_count * gate_blocks);
        project(gate_count, gate_blocks, scratch.u);
        q4_activate_gate(activate_gate, scratch.g, scratch.u, scratch.hidden + t * q4_panel_n,
                         gate_count * q4_panel_n);
    }
    quantize_expert_hidden(scratch);
    const auto *d = down + expert * down_tiles * down_blocks;
    stage_activation(scratch.quantized, down_blocks);
    constexpr int wide_down[] = {32, 24, 8};
    static_assert(wide_down[0] + wide_down[1] + wide_down[2] == down_tiles);
    for (int t = 0, burst = 0; t < down_tiles; ++burst) {
        const int batch = wide ? wide_down[burst]
            : (four_bursts || t < 3 * down_batch ? down_batch : down_batch / 2);
        stage(d + t * down_blocks, batch * down_blocks);
        project(batch, down_blocks, result + t * q4_panel_n);
        t += batch;
    }
    return true;
}
#endif
} // namespace routed_q4

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
inline void q4_routed_moe_worker(int id, spert::Context *ctx, ClusterCopyRing &ring,
                                 const Q4Panel *gate_bank, const Q4Panel *up_bank, const Q4Panel *down_bank,
                                 const ActivationBlock *x_q4, const std::int64_t *ids,
                                 float *partial_row, int hidden, int out_cols, int in_blocks) {
    using namespace routed_q4;
    if (hidden != inner || out_cols != columns || in_blocks <= 0)
        throw std::invalid_argument("K3 routed expert worker shape");
    const auto activate = [](const float *g, const float *u, float *y, int count) {
        for (int i = 0; i < count;) {
            const auto vl = __riscv_vsetvl_e32m4(count - i);
            const auto value = __riscv_vle32_v_f32m4(g + i, vl);
            const auto silu = __riscv_vfmul_vv_f32m4(value, sigmoid_rvv(value, vl), vl);
            __riscv_vse32_v_f32m4(y + i,
                __riscv_vfmul_vv_f32m4(silu, __riscv_vle32_v_f32m4(u + i, vl), vl), vl);
            i += int(vl);
        }
    };
    if (!expert_worker(id, ctx, ring, gate_bank, up_bank, down_bank, x_q4, ids[id],
                       partial_row, in_blocks, activate, [] { return true; }, false)) {
        expert_host({nullptr, gate_bank, 0, 0}, {nullptr, up_bank, 0, 0}, {nullptr, down_bank, 0, 0},
                    x_q4, in_blocks, ids[id], partial_row, activate);
    }
    asm volatile("" ::: "memory");
}
#endif

template<class GateActivation = decltype(&q4_scalar_gate_activation), class Prepare = std::nullptr_t>
inline void q4_routed_moe_decode(const Q4Bank &gate, const Q4Bank &up, const Q4Bank &down,
                                 const ActivationBlock *activation, std::int64_t gate_blocks,
                                 std::span<const std::int64_t, 8> experts,
                                 std::span<const float, 8> route_weight, float *out,
                                 GateActivation activate_gate = q4_scalar_gate_activation, Prepare prepare = nullptr) {
    using namespace routed_q4;
    ActivationReady ready(prepare);
    if (gate_blocks <= 0) throw std::invalid_argument("Q4 gate/up requires complete input blocks");
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    static const bool stream_experts = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ROUTED_EXPERT_STREAM");
        return setting && std::string_view(setting) != "0";
    }();
    if (auto *stream = arch::a100_stream(); stream_experts && stream && !ready.enabled() && !arch::a100_team() &&
        gate.packed && up.packed && down.packed &&
        q4_routed_moe_stream(*stream, gate, up, down, activation, gate_blocks, experts, route_weight, out, activate_gate)) return;
#endif
    thread_local Scratch<float> partial_storage;
    auto *worker = arch::a100_team();
    const auto partial = worker ? worker->team->shared_scratch<float>(routes * columns, 1)
                                : partial_storage.get(routes * columns);
    const auto host = [&](int slot) {
        expert_host(gate, up, down, activation, gate_blocks, experts[slot],
                    partial.data() + slot * columns, activate_gate);
    };
    const auto reduce = [&](int id) {
        constexpr int count = columns / routes;
        const int col = id * count;
#if defined(FTT_RVV)
        for (int i = col; i < col + count;) {
            const auto vl = __riscv_vsetvl_e32m4(col + count - i);
            const auto *source = partial.data() + i;
            auto acc = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(source, vl), route_weight[0], vl);
            for (int slot = 1; slot < routes; ++slot)
                acc = __riscv_vfmacc_vf_f32m4(acc, route_weight[slot],
                                               __riscv_vle32_v_f32m4(source + slot * columns, vl), vl);
            __riscv_vse32_v_f32m4(out + i, acc, vl);
            i += int(vl);
        }
#else
        std::fill_n(out + col, count, 0.f);
        for (int slot = 0; slot < routes; ++slot)
            add(out + col, partial.data() + slot * columns + col, route_weight[slot], count);
#endif
    };
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream(); stream && gate.packed && up.packed && down.packed) {
        static_assert(routes == arch::a100_workers);
        const bool overlap = ready.enabled() && !worker;
        if (!overlap) ready.run();
        arch::A100Team team;
        ClusterCopyRing copy_ring;
        const auto dispatch = [&](int slot, int, spert::Context *ctx) {
            try {
                if (!routed_q4::expert_worker(slot, ctx, copy_ring, gate.packed, up.packed, down.packed,
                                              activation, experts[slot], partial.data() + slot * columns,
                                              gate_blocks, activate_gate, [&] { return !overlap || ready.wait(); },
                                              overlap)) {
                    if (overlap && !ready.wait()) return;
                    host(slot);
                }
            } catch (...) {
                if (!worker) team.failed.store(true, std::memory_order_release);
                throw;
            }
            // The launch owns the team in standalone decode. Persistent workers
            // already share a team and must advance their existing barrier sense.
            if (worker) worker->barrier();
            else {
                int sense = 0;
                team.barrier(sense);
            }
            // Keep the reduction inline without a sibling tail-call: GCC 15 RVV
            // epilogue codegen clobbers t1 with 8*vlenb before jr t1.
            reduce(slot);
            asm volatile("" ::: "memory");
        };
        auto work = arch::launch_a100(*stream, 0, routes, dispatch, arch::resident_dispatch);
        ready.run();
        if (work.sync() == spert::Status::Ok) return;
    }
#endif
    ready.run();
    arch::parallel_for_16(0, routes, host);
    arch::parallel_for_16(0, routes, reduce);
}

template<int Banks, class Count, class Row, class Store>
inline void q4_project_impl(const std::array<Q4Bank, Banks> &banks, const ActivationBlock *a,
                       std::int64_t blocks, std::int64_t cols, std::int64_t tokens,
                       std::span<const std::int64_t> experts, Count count, Row row, Store store) {
    using Index = std::int64_t;
    const Index tiles = (cols + q4_panel_n - 1) / q4_panel_n;
    const Index tasks = experts.size() * tiles;
    if (!tasks || !blocks) return;
    const auto panel = [&](int bank, Index expert, Index tile, std::span<Q4PanelV2> scratch) {
        const Index lanes = std::min<Index>(q4_panel_n, cols - tile * q4_panel_n);
        return routed_q4::panel(banks[bank], expert, tile, tiles, blocks, lanes, scratch.data());
    };

    const auto gemv = [&](Index task, [[maybe_unused]] bool ime2) {
        const Index expert = experts[task / tiles], tile = task % tiles, col = tile * q4_panel_n;
        const Index lanes = std::min<Index>(q4_panel_n, cols - col);
        const Q4PanelV2 *weights[Banks];
        for (int i = 0; i < Banks; ++i) {
            thread_local Scratch<Q4PanelV2> memory[Banks];
            weights[i] = panel(i, expert, tile, memory[i].get(banks[i].packed ? 0 : blocks));
        }
        for (Index r = 0; r < Index(count(expert)); ++r) {
            const auto *activation = a + row(expert, r) * blocks * 8;
            alignas(64) float result[Banks][q4_panel_n];
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
            if (ime2) {
                if constexpr (Banks == 2)
                    q4_ime2_dot_pair(weights[0], weights[1], activation, blocks, result[0], result[1]);
                else
                    q4_ime2_dot(weights[0], activation, blocks, result[0]);
            } else
#endif
            {
                for (int i = 0; i < Banks; ++i) q4_dot(weights[i], activation, blocks, result[i]);
            }
            store(expert, r, col, lanes, result[0], Banks == 2 ? result[1] : nullptr);
        }
    };

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (auto *stream = arch::a100_stream();
        stream && (!arch::a100_team() || tokens == 1) && std::all_of(banks.begin(), banks.end(), [](auto b) {
        return b.packed != nullptr;
    })) {
        static const double share_override = arch::k3_decode_share("FLAGMEGA_K3_Q4_SHARE", -1);
        constexpr double default_share = 0.0;
        const double decode_share = share_override >= 0 ? share_override : default_share;
        const double relative_weight = decode_share / (1 - decode_share) * arch::k3_x100_weight() / 1.15;
        const double x100_share = relative_weight / (1 + relative_weight);
        if (tokens == 1) {
            const Index host = !arch::a100_team() && tasks >= 32 ? Index(tasks * x100_share) : 0;
            static const bool stagger = tcm_setting("FLAGMEGA_K3_Q4_TCM_STAGGER", 1, 0, 1);
            static const int chunk_override = Banks == 2
                ? tcm_setting("FLAGMEGA_K3_Q4_GATE_UP_CHUNK", 0, 0, 4)
                : tcm_setting("FLAGMEGA_K3_Q4_DOWN_CHUNK", 0, 0, 32);
            const std::size_t activation_bytes = blocks * 8 * sizeof(ActivationBlock);
            const std::size_t tile_bytes = blocks * sizeof(Q4PanelV2);
            const Index target = chunk_override ? chunk_override
                : std::max<Index>(1, (152 * 1024) / (Banks * tile_bytes));
            const std::size_t weight_offset = (activation_bytes + 63) & ~std::size_t(63);
            ClusterCopyRing copy_ring(stagger);
            const auto dispatch = [&](Index worker, Index, spert::Context *ctx) {
                auto first = host + (tasks - host) * worker / arch::a100_workers;
                const auto last = host + (tasks - host) * (worker + 1) / arch::a100_workers;
                const auto shared = ctx->shared_buffer();
                const Index capacity = shared.data && shared.size >= weight_offset
                    ? (shared.size - weight_offset) / (Banks * tile_bytes) : 0;
                if (!capacity) {
                    for (; first < last; ++first) gemv(first, true);
                    return;
                }
                auto *a_tcm = static_cast<ActivationBlock *>(shared.data);
                auto *w_tcm = reinterpret_cast<Q4PanelV2 *>(static_cast<std::byte *>(shared.data) + weight_offset);
                const Index chunk_limit = std::min({target, capacity, std::max<Index>(1, (last - first) / 2)});
                const ActivationBlock *last_activation = nullptr;
                while (first < last) {
                    const Index expert = experts[first / tiles], tile = first % tiles;
                    const Index chunk = std::min({chunk_limit, last - first, tiles - tile});
                    const Index panels = chunk * blocks;
                    const Index rows = count(expert);
                    const auto stage_activation = [&](const ActivationBlock *activation) {
                        if (activation != last_activation) {
                            memcpy_tcm_u4(a_tcm, activation, activation_bytes);
                            last_activation = activation;
                        }
                    };
                    copy_ring.burst(worker, [&] {
                        if (rows) stage_activation(a + row(expert, 0) * blocks * 8);
                        for (int bank = 0; bank < Banks; ++bank) {
                            const auto *source = banks[bank].packed + (expert * tiles + tile) * blocks;
                            memcpy_tcm_u4(w_tcm + bank * panels, source, chunk * tile_bytes);
                        }
                    });
                    for (Index r = 0; r < rows; ++r) {
                        if (r) stage_activation(a + row(expert, r) * blocks * 8);
                        for (Index i = 0; i < chunk; ++i) {
                            alignas(64) float result[Banks][q4_panel_n];
                            const auto *weights = w_tcm + i * blocks;
                            if constexpr (Banks == 2)
                                q4_ime2_dot_pair_tcm(weights, weights + panels, a_tcm, blocks, result[0], result[1]);
                            else
                                q4_ime2_dot_tcm(weights, a_tcm, blocks, result[0]);
                            const auto col = (tile + i) * q4_panel_n;
                            store(expert, r, col, std::min<Index>(q4_panel_n, cols - col),
                                  result[0], Banks == 2 ? result[1] : nullptr);
                        }
                    }
                    first += chunk;
                }
            };
            auto work = arch::launch_a100(*stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
            try {
                arch::parallel_for_x100(0, host, [&](Index task) { gemv(task, false); });
            } catch (...) {
                (void)work.sync();
                throw;
            }
            if (work.sync() == spert::Status::Ok) return;
        } else {
            thread_local Scratch<Index> offsets_storage;
            const auto offsets = offsets_storage.get(experts.size() + 1);
            offsets[0] = 0;
            for (std::size_t i = 0; i < experts.size(); ++i) {
                offsets[i + 1] = offsets[i] + (count(experts[i]) + q4_tile_m - 1) / q4_tile_m;
            }
            thread_local Scratch<Q4ActivationTile> storage;
            const auto packed = storage.get(offsets.back() * blocks * 8);
            arch::parallel_for(experts.size(), [&](Index i) {
                const Index expert = experts[i], rows = count(expert);
                auto *dest = packed.data() + offsets[i] * blocks * 8;
                for (Index m = 0; m < rows; m += q4_tile_m) {
                    for (Index k = 0; k < blocks * 8; ++k, ++dest) {
                        for (int r = 0; r < q4_tile_m; ++r) {
                            if (m + r < rows) {
                                const auto &src = a[row(expert, m + r) * blocks * 8 + k];
                                dest->scale[r] = src.scale;
                                dest->neg_sum[r] = -float(src.sum);
                                for (int j = 0; j < 16; ++j) {
                                    dest->qs[0][r][j] = src.qs[2 * j];
                                    dest->qs[1][r][j] = src.qs[2 * j + 1];
                                }
                            } else {
                                dest->scale[r] = dest->neg_sum[r] = 0.f;
                                std::memset(dest->qs[0][r], 0, 16);
                                std::memset(dest->qs[1][r], 0, 16);
                            }
                        }
                    }
                }
            });
            // Expert-major order lets adjacent N tiles share gathered activation
            // rows. Split the range by M-tile work to handle skewed routing.
            const auto host_gemm = [&](Index task) {
                const Index expert = experts[task / tiles], tile = task % tiles, col = tile * q4_panel_n;
                const Index rows = count(expert), lanes = std::min<Index>(q4_panel_n, cols - col);
                const Q4PanelV2 *weights[Banks];
                for (int b = 0; b < Banks; ++b) weights[b] = panel(b, expert, tile, {});
                for (Index m = 0; m < rows; m += 4) {
                    const ActivationBlock *activation[4];
                    const Index active_rows = std::min<Index>(rows - m, 4);
                    for (int r = 0; r < 4; ++r) {
                        activation[r] = a + row(expert, m + std::min<Index>(r, active_rows - 1)) * blocks * 8;
                    }
                    alignas(64) float result[Banks][4][q4_panel_n];
                    for (int b = 0; b < Banks; ++b) q4_x100_gemm(weights[b], activation, blocks, result[b]);
                    for (Index r = 0; r < active_rows; ++r) {
                        store(expert, m + r, col, lanes, result[0][r], Banks == 2 ? result[1][r] : nullptr);
                    }
                }
            };
            const Index total_work = offsets.back() * tiles;
            constexpr double base_share = 0.12;
            static const double prefill_share = std::min(
                0.04, arch::k3_decode_share("FLAGMEGA_K3_Q4_PREFILL_SHARE", 0.02));
            const bool limited_assist = tokens == 512 && prefill_share > 0 && arch::thread_pool().x100_workers() >= 4;
            const double assist_share = limited_assist ? prefill_share : tokens < 64 && tasks >= 256 ? base_share : 0;
            const Index host_work = Index(total_work * assist_share);
            const auto task_at = [&](Index work) {
                if (work == total_work) return tasks;
                const Index expert = std::upper_bound(offsets.begin(), offsets.end(), work / tiles) - offsets.begin() - 1;
                const Index m_tiles = offsets[expert + 1] - offsets[expert];
                return expert * tiles + (work - offsets[expert] * tiles) / m_tiles;
            };
            const Index a100_work = total_work - host_work;
            const Index a100_tasks = task_at(a100_work);
            const auto task_boundary = [&](Index worker) { return task_at(worker * a100_work / arch::a100_workers); };
            const auto dispatch = [&](Index first, Index last, spert::Context *ctx) {
                const auto shared = ctx->shared_buffer();
                auto *tcm = static_cast<std::uint8_t *>(shared.data);
                const std::size_t a_bytes = blocks * 8 * sizeof(Q4ActivationTile);
                const std::size_t b_bytes = blocks * sizeof(Q4PanelV2);
                Index resident = -1;
                const Index begin = task_boundary(first), end = task_boundary(last);
                for (Index task = begin; task < end; ++task) {
                    const Index i = task / tiles, expert = experts[i], tile = task % tiles, col = tile * q4_panel_n;
                    const Index rows = count(expert), lanes = std::min<Index>(q4_panel_n, cols - col);
                    const Index m_tiles = offsets[i + 1] - offsets[i];
                    if (rows == 1) {
                        gemv(task, true);
                        continue;
                    }
                    const auto *activation = packed.data() + offsets[i] * blocks * 8;
                    const std::size_t activation_bytes = m_tiles * a_bytes;
                    if (tcm && shared.size >= activation_bytes) {
                        if (resident != i) memcpy_tcm_u4(tcm, activation, activation_bytes);
                        resident = i;
                        activation = reinterpret_cast<const Q4ActivationTile *>(tcm);
                    }
                    const Q4PanelV2 *weights[Banks];
                    for (int b = 0; b < Banks; ++b) weights[b] = panel(b, expert, tile, {});
                    // A wide single-bank panel can be larger than L1.
                    // Cache it in TCM when two or more M tiles will reuse it.
                    if constexpr (Banks == 1) {
                        if (blocks >= 8 && m_tiles > 1 && tcm && shared.size >= activation_bytes + b_bytes) {
                            auto *dest = tcm + activation_bytes;
                            const auto *source = reinterpret_cast<const std::uint8_t *>(weights[0]);
                            memcpy_tcm_u4(dest, source, b_bytes);
                            weights[0] = reinterpret_cast<const Q4PanelV2 *>(dest);
                        }
                    }
                    for (Index m = 0; m < m_tiles; ++m) {
                        alignas(64) float result[Banks][q4_tile_m][q4_panel_n];
                        for (int b = 0; b < Banks; ++b) {
                            q4_ime2_gemm(weights[b], activation + m * blocks * 8, blocks, result[b]);
                        }
                        const Index base = m * q4_tile_m, lanes_m = std::min<Index>(rows - base, q4_tile_m);
                        for (Index r = 0; r < lanes_m; ++r) {
                            store(expert, base + r, col, lanes, result[0][r], Banks == 2 ? result[1][r] : nullptr);
                        }
                    }
                }
            };
            auto work = arch::launch_a100(*stream, 0, arch::a100_workers, dispatch, arch::resident_dispatch);
            try {
                if (limited_assist && a100_tasks < tasks) {
                    // Bound concurrent X100 work during prefill.
                    arch::parallel_for_x100(0, 2, [&](Index worker) {
                        const Index count = tasks - a100_tasks;
                        const Index first = a100_tasks + count * worker / 2;
                        const Index last = a100_tasks + count * (worker + 1) / 2;
                        for (Index task = first; task < last; ++task) host_gemm(task);
                    });
                } else {
                    arch::parallel_for_x100(a100_tasks, tasks, host_gemm);
                }
            } catch (...) {
                (void)work.sync();
                throw;
            }
            if (work.sync() == spert::Status::Ok) return;
        }
    }
#else
    (void)tokens;
#endif
    arch::parallel_for_16(0, tasks, [&](Index task) { gemv(task, arch::ThreadPool::on_a100_worker()); });
}

template<int Banks, class Count, class Row, class Store>
inline void q4_project(const std::array<Q4Bank, Banks> &banks, const ActivationBlock *a,
                       std::int64_t blocks, std::int64_t cols, std::int64_t tokens,
                       std::span<const std::int64_t> experts, Count count, Row row, Store store) {
    using Index = std::int64_t;
    if (tokens <= 1 || tokens >= 32 || experts.empty())
        return q4_project_impl<Banks>(banks, a, blocks, cols, tokens, experts, count, row, store);

    // Gate/up and dense projections index activations by token. Down indexes
    // by route, with a fixed number of consecutive routes per token.
    Index activation_rows = 0;
    for (const Index expert : experts) {
        const Index size = count(expert);
        if (size) activation_rows = std::max(activation_rows, row(expert, size - 1) + 1);
    }
    const Index rows_per_token = activation_rows / tokens;
    std::vector<Index> active;
    active.reserve(experts.size());
    struct Range { Index first = 0, end = 0; };
    const Index max_expert = *std::max_element(experts.begin(), experts.end());
    std::vector<Range> ranges(max_expert + 1);
    for (Index token = 0; token < tokens; ++token) {
        const Index row_end = (token + 1) * rows_per_token;
        active.clear();
        for (const Index expert : experts) {
            auto &range = ranges[expert];
            range.first = range.end;
            while (range.end < Index(count(expert)) && row(expert, range.end) < row_end) ++range.end;
            if (range.first != range.end) active.push_back(expert);
        }
        q4_project_impl<Banks>(banks, a, blocks, cols, 1, active,
            [&](Index expert) { return ranges[expert].end - ranges[expert].first; },
            [&](Index expert, Index r) { return row(expert, ranges[expert].first + r); },
            [&](Index expert, Index r, Index col, Index lanes, const float *g, const float *u) {
                store(expert, ranges[expert].first + r, col, lanes, g, u);
            });
    }
}

}
