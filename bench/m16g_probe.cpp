// m16g_probe.cpp - wave 11: amortize the f16 tile zero/widen/fold over a group of
// four k-blocks by quantizing the A activation with one scale per 128 elements.
//
// Modes (same harness as m16k_probe.cpp):
//   0  vendor m4 path, 4 x gemm_kernel_i8i4 (reference, per-32 A scales)
//   1  m16 kernel (wave 9/10), per-32 A scales, A16 in global memory
//   2  m16 kernel, A16 in the per-program TCM
//   3  m16g kernel, per-128 A scales, 4 f16 tiles per 8-row group accumulating
//      four k-blocks before one widening vfwmacc fold; A16 (K/128 groups,
//      2304 B each) in global memory
//
//   6  m16m (wave 17): one pass over B for both 8-row groups
//   11 m32 probe (wave 20): gemm32m, two 16-row packs run lo then hi over the
//      same 32-column B tile; bitwise equal to mode 13. Answer: 1.01-1.04x, i.e.
//      the kernel is per-core issue bound, B bytes are irrelevant (mode 12).
//   12 m16m with the B pointer pinned to the first k-block (L1-hot, wrong
//      results, timing-only control for the bandwidth question)
//   13 two m16m calls in one launch, the 32-row baseline for mode 11
// run8 (bottom of main): two 4-core spert streams, each worker runs the full N
//      (the engine block-mode shape), modes 6/11/12/13.
// A16 layout per 128-element group (g is the 8-row group, 0 = rows 0-7):
//   g block (1152 B): [lo 4x128][hi 4x128][va 64 f16 = 128 B]
//   group total 2304 B, groups are consecutive.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <riscv_vector.h>
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "spert.hpp"

using namespace spacemit_kernels;

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

static _Float16 c16v = (_Float16)16.0f;
static _Float16 c1v[64];
static uint8_t c88[128];
static size_t g_sb[4];

static inline void pack128(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
    size_t vl = __riscv_vsetvl_e8m1(128);
    vuint8m1_t v  = __riscv_vle8_v_u8m1(src, vl);
    vuint8m1_t vh = __riscv_vsrl_vx_u8m1(v, 4, vl);
    vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
    vuint8m1_t ie = __riscv_vsll_vx_u8m1(vid, 1, vl);
    vuint8m1_t io = __riscv_vadd_vx_u8m1(ie, 1, vl);
    vl = __riscv_vsetvl_e8m1(64);
    vuint8m1_t e = __riscv_vrgather_vv_u8m1(v, ie, vl);
    vuint8m1_t o = __riscv_vrgather_vv_u8m1(v, io, vl);
    vuint8m1_t lo = __riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e, 15, vl), __riscv_vsll_vx_u8m1(o, 4, vl), vl);
    __riscv_vse8_v_u8m1(dlo, lo, vl);
    e = __riscv_vrgather_vv_u8m1(vh, ie, vl);
    o = __riscv_vrgather_vv_u8m1(vh, io, vl);
    vuint8m1_t hi = __riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e, 15, vl), __riscv_vsll_vx_u8m1(o, 4, vl), vl);
    __riscv_vse8_v_u8m1(dhi, hi, vl);
}

// q8[4]: four 4-row blocks, each k_blks*152 B.
// out per k-block (1024 B): lo g0 | lo g1 | hi g0 | hi g1 | va g0 lo | va g0 hi | va g1 lo | va g1 hi
static void prep16(const uint8_t * q8[4], uint8_t * out, int k_blks) {
    const size_t blk = 4 * q8_blk_size(32, true);   // 152 per k-block of a 4-row group
    for (int kb = 0; kb < k_blks; ++kb) {
        for (int g = 0; g < 2; ++g) {
            uint8_t * lo_base = out + (size_t)kb * 256;
            uint8_t * hi_base = out + (size_t)k_blks * 256 + (size_t)kb * 256;
            uint8_t * va_base = out + (size_t)k_blks * 512 + (size_t)kb * 512;
            uint8_t * o_lo = lo_base + g * 128;
            uint8_t * o_hi = hi_base + g * 128;
            uint8_t * o_va = va_base + g * 256;
            const uint8_t * b0 = q8[2 * g] + kb * blk;
            const uint8_t * b1 = q8[2 * g + 1] + kb * blk;
            pack128(b0 + 24, o_lo, o_hi);
            pack128(b1 + 24, o_lo + 64, o_hi + 64);
            const float * s0 = (const float *)b0;
            const float * s1 = (const float *)b1;
            float * vl_ = (float *)o_va;
            float * vh_ = (float *)(o_va + 128);
            for (int r = 0; r < 4; ++r)
                for (int c2 = 0; c2 < 8; ++c2) { vl_[r * 8 + c2] = s0[r]; vh_[r * 8 + c2] = s1[r]; }
        }
    }
}

// ---- m16 kernel (modes 1/2, unchanged from wave 9/10) ----------------------
#define VHP(ACC0, ACC1, BREG, T) \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vmv.v.i v8, 0\n\t" \
    "vmadotus.hp v8, v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   v8, v3, " BREG ", v1, " #T ", i4\n\t" \
    "vfwmul.vv   v10, v8, v15\n\t" \
    "vsetvli t0, x0, e32, m1\n\t" \
    "vfmacc.vv " ACC0 ", v10, v12\n\t" \
    "vfmacc.vv " ACC1 ", v11, v13\n\t"

#define VZERO(R) "vxor.vv " R ", " R ", " R "\n\t"

#define VSTR(ACC) \
    "vse32.v " ACC ", (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 8\n\t" \
    "vse32.v v9, (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 16\n\t" \
    "vse32.v v9, (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 24\n\t" \
    "vse32.v v9, (t5)\n\t"

#define AGROUP(LO, HI, VA) \
    "vsetvli t0, x0, e8, m1\n\t" \
    "vle8.v v2, (" LO ")\n\t" \
    "vle8.v v3, (" HI ")\n\t" \
    "vsetvli t0, x0, e32, m1\n\t" \
    "vle32.v v12, (" VA ")\n\t" \
    "addi t1, " VA ", 128\n\t" \
    "vle32.v v13, (t1)\n\t" \
    "addi " LO ", " LO ", 128\n\t" \
    "addi " HI ", " HI ", 128\n\t" \
    "addi " VA ", " VA ", 256\n\t" \
    "vsetvli t0, x0, e16, m1\n\t"

static void gemm16(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v14, (%[C88])\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vle16.v v15, (%[C1])\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21")
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27")
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31")
            "mv s1, %[BP]\n\t"
            "mv s2, %[AP]\n\t"
            "li t1, 256\n\t"
            "mul t2, %[BK], t1\n\t"
            "add s3, s2, t2\n\t"
            "add s4, s3, t2\n\t"
            "mv t4, %[BK]\n\t"
            "1:\n\t"
            "li t1, 32\n\t"
            "vsetvli t0, t1, e16, m1\n\t"
            "vle16.v v0, (s1)\n\t"
            "addi s1, s1, 64\n\t"
            "flh fa5, (%[S16])\n\t"
            "vfmul.vf v1, v0, fa5\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl4r.v v4, (s1)\n\t"
            "addi s1, s1, 512\n\t"
            "vxor.vv v4, v4, v14\n\t"
            "vxor.vv v5, v5, v14\n\t"
            "vxor.vv v6, v6, v14\n\t"
            "vxor.vv v7, v7, v14\n\t"
            AGROUP("s2", "s3", "s4")
            VHP("v16", "v17", "v4", 0) VHP("v18", "v19", "v5", 1) VHP("v20", "v21", "v6", 2) VHP("v22", "v23", "v7", 3)
            AGROUP("s2", "s3", "s4")
            VHP("v24", "v25", "v4", 0) VHP("v26", "v27", "v5", 1) VHP("v28", "v29", "v6", 2) VHP("v30", "v31", "v7", 3)
            "addi t4, t4, -1\n\t"
            "bnez t4, 1b\n\t"
            "li t6, 8\n\t"
            "mul s3, %[LDC], t6\n\t"
            "add s3, %[DST], s3\n\t"
            "li t6, 4\n\t"
            "mul t4, %[LDC], t6\n\t"
            "vsetivli t0, 8, e32, m1\n\t"
            "addi t5, %[DST], 0\n\t"   VSTR("v16")
            "add t5, %[DST], t4\n\t"   VSTR("v17")
            "addi t5, %[DST], 32\n\t"  VSTR("v18")
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19")
            "addi t5, %[DST], 64\n\t"  VSTR("v20")
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21")
            "addi t5, %[DST], 96\n\t"  VSTR("v22")
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23")
            "addi t5, s3, 0\n\t"       VSTR("v24")
            "addi t5, s3, 0\n\t"       "add t5, t5, t4\n\t" VSTR("v25")
            "addi t5, s3, 32\n\t"      VSTR("v26")
            "addi t5, s3, 32\n\t"      "add t5, t5, t4\n\t" VSTR("v27")
            "addi t5, s3, 64\n\t"      VSTR("v28")
            "addi t5, s3, 64\n\t"      "add t5, t5, t4\n\t" VSTR("v29")
            "addi t5, s3, 96\n\t"      VSTR("v30")
            "addi t5, s3, 96\n\t"      "add t5, t5, t4\n\t" VSTR("v31")
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst)
            : [BK] "r"(k_blks), [LDC] "r"(ldc_b), [S16] "r"(&c16v), [C1] "r"(&c1v), [C88] "r"(c88)
            : "t0", "t1", "t2", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "fa5",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "memory");
    }
}

// ---- m16g kernel (mode 3) --------------------------------------------------
// one 8-row group over a 128-element k group: four f16 tiles accumulate four
// k-blocks, then one vfwmacc folds the shared A row scale into the f32 ACCs.
#define VMAD(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"

#define VG(A0, A1, A2, A3) \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v12, (s4)\n\t" \
    "vmv.v.i v8, 0\n\t" "vmv.v.i v9, 0\n\t" "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "li t1, 32\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    "vxor.vv v4, v4, v14\n\t" "vxor.vv v5, v5, v14\n\t" \
    "vxor.vv v6, v6, v14\n\t" "vxor.vv v7, v7, v14\n\t" \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMAD("v8", "v4", 0) VMAD("v9", "v5", 1) VMAD("v10", "v6", 2) VMAD("v11", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vfwmacc.vv " A0 ", v8, v12\n\t" \
    "vfwmacc.vv " A1 ", v9, v12\n\t" \
    "vfwmacc.vv " A2 ", v10, v12\n\t" \
    "vfwmacc.vv " A3 ", v11, v12\n\t" \
    "addi s2, s2, 640\n\t"

#define VGX(A0, A1, A2, A3) \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v12, (s4)\n\t" \
    "vmv.v.i v8, 0\n\t" "vmv.v.i v9, 0\n\t" "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "li t1, 32\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMAD("v8", "v4", 0) VMAD("v9", "v5", 1) VMAD("v10", "v6", 2) VMAD("v11", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vfwmacc.vv " A0 ", v8, v12\n\t" \
    "vfwmacc.vv " A1 ", v9, v12\n\t" \
    "vfwmacc.vv " A2 ", v10, v12\n\t" \
    "vfwmacc.vv " A3 ", v11, v12\n\t" \
    "addi s2, s2, 640\n\t"


// mode 5: B pre-XORed with 0x88 at repack time, so the inner loop drops
// four vxor per k block. Weight bytes double? No: same bytes, same layout.
static void gemm16g(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v14, (%[C88])\n\t"
            "flh fa5, (%[S16])\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21")
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27")
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31")
            "mv s1, %[BP]\n\t"
            "mv s2, %[AP]\n\t"
            "mv t4, %[NG]\n\t"
            "1:\n\t"
            "mv s5, s1\n\t"
            VG("v16", "v18", "v20", "v22")
            "mv s1, s5\n\t"
            VG("v24", "v26", "v28", "v30")
            "addi t4, t4, -1\n\t"
            "bnez t4, 1b\n\t"
            "li t6, 8\n\t"
            "mul s3, %[LDC], t6\n\t"
            "add s3, %[DST], s3\n\t"
            "li t6, 4\n\t"
            "mul t4, %[LDC], t6\n\t"
            "vsetivli t0, 8, e32, m1\n\t"
            "addi t5, %[DST], 0\n\t"   VSTR("v16")
            "add t5, %[DST], t4\n\t"   VSTR("v17")
            "addi t5, %[DST], 32\n\t"  VSTR("v18")
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19")
            "addi t5, %[DST], 64\n\t"  VSTR("v20")
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21")
            "addi t5, %[DST], 96\n\t"  VSTR("v22")
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23")
            "addi t5, s3, 0\n\t"       VSTR("v24")
            "addi t5, s3, 0\n\t"       "add t5, t5, t4\n\t" VSTR("v25")
            "addi t5, s3, 32\n\t"      VSTR("v26")
            "addi t5, s3, 32\n\t"      "add t5, t5, t4\n\t" VSTR("v27")
            "addi t5, s3, 64\n\t"      VSTR("v28")
            "addi t5, s3, 64\n\t"      "add t5, t5, t4\n\t" VSTR("v29")
            "addi t5, s3, 96\n\t"      VSTR("v30")
            "addi t5, s3, 96\n\t"      "add t5, t5, t4\n\t" VSTR("v31")
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst)
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v), [C88] "r"(c88)
            : "t0", "t1", "t2", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "fa5",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v14",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "memory");
    }
}
static void gemm16g_nox(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "flh fa5, (%[S16])\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21")
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27")
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31")
            "mv s1, %[BP]\n\t"
            "mv s2, %[AP]\n\t"
            "mv t4, %[NG]\n\t"
            "1:\n\t"
            "mv s5, s1\n\t"
            VGX("v16", "v18", "v20", "v22")
            "mv s1, s5\n\t"
            VGX("v24", "v26", "v28", "v30")
            "addi t4, t4, -1\n\t"
            "bnez t4, 1b\n\t"
            "li t6, 8\n\t"
            "mul s3, %[LDC], t6\n\t"
            "add s3, %[DST], s3\n\t"
            "li t6, 4\n\t"
            "mul t4, %[LDC], t6\n\t"
            "vsetivli t0, 8, e32, m1\n\t"
            "addi t5, %[DST], 0\n\t"   VSTR("v16")
            "add t5, %[DST], t4\n\t"   VSTR("v17")
            "addi t5, %[DST], 32\n\t"  VSTR("v18")
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19")
            "addi t5, %[DST], 64\n\t"  VSTR("v20")
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21")
            "addi t5, %[DST], 96\n\t"  VSTR("v22")
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23")
            "addi t5, s3, 0\n\t"       VSTR("v24")
            "addi t5, s3, 0\n\t"       "add t5, t5, t4\n\t" VSTR("v25")
            "addi t5, s3, 32\n\t"      VSTR("v26")
            "addi t5, s3, 32\n\t"      "add t5, t5, t4\n\t" VSTR("v27")
            "addi t5, s3, 64\n\t"      VSTR("v28")
            "addi t5, s3, 64\n\t"      "add t5, t5, t4\n\t" VSTR("v29")
            "addi t5, s3, 96\n\t"      VSTR("v30")
            "addi t5, s3, 96\n\t"      "add t5, t5, t4\n\t" VSTR("v31")
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst)
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v)
            : "t0", "t1", "t2", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "fa5",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "memory");
    }
}




// reference: the wave-11 kernel with only the first 8-row group (diagnostic)
static void gemm16g_g0(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v14, (%[C88])\n\t"
            "flh fa5, (%[S16])\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21")
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27")
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31")
            "mv s1, %[BP]\n\t"
            "mv s2, %[AP]\n\t"
            "mv t4, %[NG]\n\t"
            "1:\n\t"
            "mv s5, s1\n\t"
            VG("v16", "v18", "v20", "v22")
            "addi s2, s2, 1152\n\t"
            "addi t4, t4, -1\n\t"
            "bnez t4, 1b\n\t"
            "li t6, 8\n\t"
            "mul s3, %[LDC], t6\n\t"
            "add s3, %[DST], s3\n\t"
            "li t6, 4\n\t"
            "mul t4, %[LDC], t6\n\t"
            "vsetivli t0, 8, e32, m1\n\t"
            "addi t5, %[DST], 0\n\t"   VSTR("v16")
            "add t5, %[DST], t4\n\t"   VSTR("v17")
            "addi t5, %[DST], 32\n\t"  VSTR("v18")
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19")
            "addi t5, %[DST], 64\n\t"  VSTR("v20")
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21")
            "addi t5, %[DST], 96\n\t"  VSTR("v22")
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23")
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst)
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v), [C88] "r"(c88)
            : "t0", "t1", "t2", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "fa5",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v14",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "memory");
    }
}

// ---- modes 6/8/9: m16m, both 8-row groups in one pass over B -----------------
// wave 17: the wave-11 kernel rewinds s1 (mv s5/s1) and re-reads the same B
// tile plus its 64 B scale header for the second 8-row group.  One k-block
// iteration can load B once, run the g0 vmadot block into v8-v11, reload the A
// pair for g1 (A16 group lo/hi live at +1152/+1664) and run v12-v15 with the
// same B.  Bias XOR uses vxor.vx (vxor.vi cannot encode 0x88), so no vector
// register is spent on the constant; va is loaded after the loop into v0/v1.
// Measured 1.17-1.22x over m16g at K=1024/N=3072, but NOT equivalent: the
// merged kernel and a g0-only control both differ from m16g on rows 0-7 by
// 2.0-2.6, i.e. in the wave-11 kernel the second A16 group contributes to
// rows 0-7.  Do not use this kernel until that group-to-row mapping is
// reproduced; see BUILD_NOTES 48.  Mode 8 = g0 only, 9 = g1 only, 10 = the
// wave-11 kernel with its second group deleted (controls).  Every group must
// re-issue addi s3, s2, 512 or the hi-nibble A loads read wild addresses.
#define VMADM(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"

#define VPE16 "vsetvli t0, x0, e16, m1\n\t"

#define VGM(A0, A1, A2, A3, B0, B1, B2, B3, PRE1, PRE2) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t" \
    "vmv.v.i v9, 0\n\t" \
    "vmv.v.i v10, 0\n\t" \
    "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" \
    "vmv.v.i v13, 0\n\t" \
    "vmv.v.i v14, 0\n\t" \
    "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    "vxor.vx v4, v4, t3\n\t" \
    "vxor.vx v5, v5, t3\n\t" \
    "vxor.vx v6, v6, t3\n\t" \
    "vxor.vx v7, v7, t3\n\t" \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    PRE1 \
    VMADM("v8", "v4", 0) VMADM("v9", "v5", 1) VMADM("v10", "v6", 2) VMADM("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    PRE2 \
    VMADM("v12", "v4", 0) VMADM("v13", "v5", 1) VMADM("v14", "v6", 2) VMADM("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv " A0 ", v8, v0\n\t" \
    "vfwmacc.vv " A1 ", v9, v0\n\t" \
    "vfwmacc.vv " A2 ", v10, v0\n\t" \
    "vfwmacc.vv " A3 ", v11, v0\n\t" \
    "vfwmacc.vv " B0 ", v12, v1\n\t" \
    "vfwmacc.vv " B1 ", v13, v1\n\t" \
    "vfwmacc.vv " B2 ", v14, v1\n\t" \
    "vfwmacc.vv " B3 ", v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"

#define VGM0(A0, A1, A2, A3, B0, B1, B2, B3, PRE1, PRE2) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t" \
    "vmv.v.i v9, 0\n\t" \
    "vmv.v.i v10, 0\n\t" \
    "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" \
    "vmv.v.i v13, 0\n\t" \
    "vmv.v.i v14, 0\n\t" \
    "vmv.v.i v15, 0\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v12, (s4)\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    "vxor.vx v4, v4, t3\n\t" \
    "vxor.vx v5, v5, t3\n\t" \
    "vxor.vx v6, v6, t3\n\t" \
    "vxor.vx v7, v7, t3\n\t" \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    PRE1 \
    VMADM("v8", "v4", 0) VMADM("v9", "v5", 1) VMADM("v10", "v6", 2) VMADM("v11", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vfwmacc.vv " A0 ", v8, v12\n\t" \
    "vfwmacc.vv " A1 ", v9, v12\n\t" \
    "vfwmacc.vv " A2 ", v10, v12\n\t" \
    "vfwmacc.vv " A3 ", v11, v12\n\t" \
    "vfwmacc.vv " B0 ", v12, v1\n\t" \
    "vfwmacc.vv " B1 ", v13, v1\n\t" \
    "vfwmacc.vv " B2 ", v14, v1\n\t" \
    "vfwmacc.vv " B3 ", v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"

#define VGM1(A0, A1, A2, A3, B0, B1, B2, B3, PRE1, PRE2) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t" \
    "vmv.v.i v9, 0\n\t" \
    "vmv.v.i v10, 0\n\t" \
    "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" \
    "vmv.v.i v13, 0\n\t" \
    "vmv.v.i v14, 0\n\t" \
    "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    "vxor.vx v4, v4, t3\n\t" \
    "vxor.vx v5, v5, t3\n\t" \
    "vxor.vx v6, v6, t3\n\t" \
    "vxor.vx v7, v7, t3\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    PRE2 \
    VMADM("v12", "v4", 0) VMADM("v13", "v5", 1) VMADM("v14", "v6", 2) VMADM("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv " A0 ", v8, v0\n\t" \
    "vfwmacc.vv " A1 ", v9, v0\n\t" \
    "vfwmacc.vv " A2 ", v10, v0\n\t" \
    "vfwmacc.vv " A3 ", v11, v0\n\t" \
    "vfwmacc.vv " B0 ", v12, v1\n\t" \
    "vfwmacc.vv " B1 ", v13, v1\n\t" \
    "vfwmacc.vv " B2 ", v14, v1\n\t" \
    "vfwmacc.vv " B3 ", v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"



#define PROLOG16 \
            "vsetvli t0, x0, e8, m1\n\t" \
            "flh fa5, (%[S16])\n\t" \
            "li t3, 0x88\n\t" \
            "vsetvli t0, x0, e32, m1\n\t" \
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21") \
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27") \
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31") \
            "mv s1, %[BP]\n\t" \
            "mv s2, %[AP]\n\t" \
            "mv t4, %[NG]\n\t" \
            "1:\n\t"

#define EPILOG16 \
            "addi t4, t4, -1\n\t" \
            "bnez t4, 1b\n\t" \
            "li t6, 8\n\t" \
            "mul s3, %[LDC], t6\n\t" \
            "add s3, %[DST], s3\n\t" \
            "li t6, 4\n\t" \
            "mul t4, %[LDC], t6\n\t" \
            "vsetivli t0, 8, e32, m1\n\t" \
            "addi t5, %[DST], 0\n\t"   VSTR("v16") \
            "add t5, %[DST], t4\n\t"   VSTR("v17") \
            "addi t5, %[DST], 32\n\t"  VSTR("v18") \
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19") \
            "addi t5, %[DST], 64\n\t"  VSTR("v20") \
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21") \
            "addi t5, %[DST], 96\n\t"  VSTR("v22") \
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23") \
            "addi t5, s3, 0\n\t"       VSTR("v24") \
            "addi t5, s3, 0\n\t"       "add t5, t5, t4\n\t" VSTR("v25") \
            "addi t5, s3, 32\n\t"      VSTR("v26") \
            "addi t5, s3, 32\n\t"      "add t5, t5, t4\n\t" VSTR("v27") \
            "addi t5, s3, 64\n\t"      VSTR("v28") \
            "addi t5, s3, 64\n\t"      "add t5, t5, t4\n\t" VSTR("v29") \
            "addi t5, s3, 96\n\t"      VSTR("v30") \
            "addi t5, s3, 96\n\t"      "add t5, t5, t4\n\t" VSTR("v31")

#define CLOBBER16 \
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst) \
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v) \
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "fa5", \
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
              "v28", "v29", "v30", "v31", "memory"

static void gemm16m(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc, int part, int alias = 0) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (alias ? 0 : (ni / 32) * k_blks * 576);
        float * dst = c + ni;
        if (part == 0) {
            asm volatile(PROLOG16
                VGM("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        } else if (part == 1) {
            asm volatile(PROLOG16
                VGM0("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        } else {
            asm volatile(PROLOG16
                VGM1("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        }
    }
}

// ---- wave 20 probe: m32, two 16-row packs share one pass over B ------------
// Same micro-kernel as gemm16m; the n-tile loop runs pack lo and then pack hi
// over the same B tile. Pass hi re-reads the B tile from cache, so DDR bytes
// per row halve if the tile survives between the two passes.
static void gemm32m(const uint8_t * a16l, const uint8_t * a16h, const uint8_t * b,
                    float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const size_t boff = (ni / 32) * k_blks * 576;
        {
            const uint8_t * a16 = a16l;
            const uint8_t * bp = b + boff;
            float * dst = c + ni;
            asm volatile(PROLOG16
                VGM("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        }
        {
            const uint8_t * a16 = a16h;
            const uint8_t * bp = b + boff;
            float * dst = c + (size_t)16 * ldc + ni;
            asm volatile(PROLOG16
                VGM("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        }
    }
}

// ---- wave 20 probe: m32 with the B stream staged in the per-program TCM ----
// Same two-pack structure as gemm32m; each n tile's B stream (k_blks*576 B) is
// copied to TCM once and both packs read it from there (TCM streams at ~30
// GB/s per core, the normal load path measures ~6-7 GB/s).
static void gemm32t(const uint8_t * a16l, const uint8_t * a16h, const uint8_t * b,
                    float * c, size_t count_n, size_t k_blks, size_t ldc, uint8_t * tcm) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    const size_t nb = k_blks * 576;
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp0 = b + (ni / 32) * nb;
        for (size_t o = 0; o < nb; o += 128) {
            size_t rem = nb - o; if (rem > 128) rem = 128;
            size_t vl = __riscv_vsetvl_e8m1(rem);
            __riscv_vse8_v_u8m1(tcm + o, __riscv_vle8_v_u8m1(bp0 + o, vl), vl);
        }
        asm volatile("fence rw, rw" ::: "memory");
        {
            const uint8_t * a16 = a16l;
            const uint8_t * bp = tcm;
            float * dst = c + ni;
            asm volatile(PROLOG16
                VGM("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        }
        {
            const uint8_t * a16 = a16h;
            const uint8_t * bp = tcm;
            float * dst = c + (size_t)16 * ldc + ni;
            asm volatile(PROLOG16
                VGM("v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", VPE16, VPE16)
                EPILOG16 CLOBBER16);
        }
    }
}

// ---- m16h kernel (mode 4): same A layout, fold the tiles every two k-blocks --
#define VMADH(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"

#define VGH(A0, A1, A2, A3) \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v12, (s4)\n\t" \
    "li t3, 2\n\t" \
    "3:\n\t" \
    "vmv.v.i v8, 0\n\t" "vmv.v.i v9, 0\n\t" "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "li t2, 2\n\t" \
    "2:\n\t" \
    "li t1, 32\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    "vxor.vv v4, v4, v14\n\t" "vxor.vv v5, v5, v14\n\t" \
    "vxor.vv v6, v6, v14\n\t" "vxor.vv v7, v7, v14\n\t" \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADH("v8", "v4", 0) VMADH("v9", "v5", 1) VMADH("v10", "v6", 2) VMADH("v11", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vfwmacc.vv " A0 ", v8, v12\n\t" \
    "vfwmacc.vv " A1 ", v9, v12\n\t" \
    "vfwmacc.vv " A2 ", v10, v12\n\t" \
    "vfwmacc.vv " A3 ", v11, v12\n\t" \
    "addi t3, t3, -1\n\t" \
    "bnez t3, 3b\n\t" \
    "addi s2, s2, 640\n\t"

static void gemm16h(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v14, (%[C88])\n\t"
            "flh fa5, (%[S16])\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21")
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27")
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31")
            "mv s1, %[BP]\n\t"
            "mv s2, %[AP]\n\t"
            "mv t4, %[NG]\n\t"
            "1:\n\t"
            "mv s5, s1\n\t"
            VGH("v16", "v18", "v20", "v22")
            "mv s1, s5\n\t"
            VGH("v24", "v26", "v28", "v30")
            "addi t4, t4, -1\n\t"
            "bnez t4, 1b\n\t"
            "li t6, 8\n\t"
            "mul s3, %[LDC], t6\n\t"
            "add s3, %[DST], s3\n\t"
            "li t6, 4\n\t"
            "mul t4, %[LDC], t6\n\t"
            "vsetivli t0, 8, e32, m1\n\t"
            "addi t5, %[DST], 0\n\t"   VSTR("v16")
            "add t5, %[DST], t4\n\t"   VSTR("v17")
            "addi t5, %[DST], 32\n\t"  VSTR("v18")
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19")
            "addi t5, %[DST], 64\n\t"  VSTR("v20")
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21")
            "addi t5, %[DST], 96\n\t"  VSTR("v22")
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23")
            "addi t5, s3, 0\n\t"       VSTR("v24")
            "addi t5, s3, 0\n\t"       "add t5, t5, t4\n\t" VSTR("v25")
            "addi t5, s3, 32\n\t"      VSTR("v26")
            "addi t5, s3, 32\n\t"      "add t5, t5, t4\n\t" VSTR("v27")
            "addi t5, s3, 64\n\t"      VSTR("v28")
            "addi t5, s3, 64\n\t"      "add t5, t5, t4\n\t" VSTR("v29")
            "addi t5, s3, 96\n\t"      VSTR("v30")
            "addi t5, s3, 96\n\t"      "add t5, t5, t4\n\t" VSTR("v31")
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst)
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v), [C88] "r"(c88)
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "fa5",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v14",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "memory");
    }
}

// pack 16 x K f32 rows into the per-128 group layout (2304 B per group)
static void qpack128(const float * a, int K, uint8_t * out) {
    const int ng = K / 128;
    uint8_t t[128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        _Float16 sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * row = a + (size_t)r * K + (size_t)gi * 128;
            float mx = 0.f;
            for (int i = 0; i < 128; ++i) mx = std::max(mx, fabsf(row[i]));
            float s = mx > 1e-12f ? mx / 127.0f : 1.0f;
            _Float16 h = (_Float16)s;
            if ((float)h <= 0.f) h = (_Float16)1.0f;
            sc[r] = h;
        }
        for (int g = 0; g < 2; ++g) {
            for (int kb = 0; kb < 4; ++kb) {
                for (int sub = 0; sub < 2; ++sub) {
                    for (int r = 0; r < 4; ++r) {
                        const int rr = g * 8 + sub * 4 + r;
                        const float * row = a + (size_t)rr * K + (size_t)gi * 128 + (size_t)kb * 32;
                        const float s = (float)sc[rr];
                        for (int j = 0; j < 32; ++j) {
                            long q = lrintf(row[j] / s);
                            q = q < -127 ? -127 : (q > 127 ? 127 : q);
                            t[r * 32 + j] = (uint8_t)(int8_t)q;
                        }
                    }
                    uint8_t * lo = gb + g * 1152 + kb * 128 + sub * 64;
                    uint8_t * hi = gb + g * 1152 + 512 + kb * 128 + sub * 64;
                    pack128(t, lo, hi);
                }
            }
            _Float16 * va = (_Float16 *)(gb + g * 1152 + 1024);
            for (int r = 0; r < 8; ++r)
                for (int j = 0; j < 8; ++j) va[r * 8 + j] = sc[g * 8 + r];
        }
    }
}


// replace A by the values our per-128 quantizer actually represents (dequantized),
// so mode 3/4 see an A that is already on their grid (kernel-only error test)
static void prequantize(float * a, int K) {
    for (int gi = 0; gi < K / 128; ++gi)
        for (int r = 0; r < 16; ++r) {
            float * row = a + (size_t)r * K + (size_t)gi * 128;
            float mx = 0.f;
            for (int i = 0; i < 128; ++i) mx = std::max(mx, fabsf(row[i]));
            float s = mx > 1e-12f ? mx / 127.0f : 1.0f;
            _Float16 h = (_Float16)s;
            if ((float)h <= 0.f) h = (_Float16)1.0f;
            s = (float)h;
            for (int i = 0; i < 128; ++i) {
                long q = lrintf(row[i] / s);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                row[i] = (float)q * s;
            }
        }
}

struct P {
    const uint8_t * B;
    float * A;          // 16 x K
    uint8_t * qa[8];    // per-worker q8 blocks (4 x k_blks*152)
    uint8_t * a16[8];   // per-worker packed u4
    uint8_t * a16g[8];  // per-worker per-128 group packing
    float * C;
    float * Cref;
    float * C2;
    float * C3;
    float * C4;
    float * C5;
    float * C6;
    float * C8;
    float * C9;
    float * C11;
    float * C12;
    float * C13;
    float * C14;
    float * Ahi;
    uint8_t * a16h[8];
    uint8_t * Bx;
    float * tms;        // [0]=ref [1]=m16 [2]=m16 tcm [3]=m16g
    int K, N, kb, nblk;
};

int main(int argc, char ** argv) {
    int K = argc > 1 ? atoi(argv[1]) : 1024;
    int N = argc > 2 ? atoi(argv[2]) : 3072;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    int kb = K / 32, nblk = N / 32;
    memset(c88, 0x88, sizeof(c88));
    for (int i = 0; i < 64; ++i) c1v[i] = (_Float16)1.0f;

    size_t b_bytes = (size_t)nblk * kb * 576;
    uint8_t * B = (uint8_t *)aligned_alloc(64, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t * blk = B + ((size_t)t * kb + k) * 576;
            _Float16 * scl = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) scl[n] = (_Float16)(0.002f + 0.0005f * (n % 7));
            for (int i = 64; i < 576; ++i) blk[i] = (uint8_t)((i * 37 + k * 11 + t) & 0xFF);
        }
    uint8_t * Bx = (uint8_t *)aligned_alloc(64, b_bytes);
    memcpy(Bx, B, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t * blk = Bx + ((size_t)t * kb + k) * 576;
            for (int i = 64; i < 576; ++i) blk[i] ^= 0x88;
        }
    float * A = (float *)aligned_alloc(64, (size_t)16 * K * 4);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) A[(size_t)r * K + k] = frand() * (1.0f + 0.1f * r);
    float * Ahi = (float *)aligned_alloc(64, (size_t)16 * K * 4);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) Ahi[(size_t)r * K + k] = frand() * (1.0f + 0.1f * r);

    if (getenv("PREQ")) prequantize(A, K);
    P p{};
    size_t a_row = (size_t)kb * q8_blk_size(32, true);
    for (int w = 0; w < 8; ++w) {
        p.qa[w] = (uint8_t *)aligned_alloc(64, a_row * 16);
        p.a16[w] = (uint8_t *)aligned_alloc(64, (size_t)kb * 1024);
        p.a16g[w] = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
        p.a16h[w] = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
    }
    p.B = B; p.A = A; p.Ahi = Ahi; p.K = K; p.N = N; p.kb = kb; p.nblk = nblk;
    p.C = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.Cref = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C2 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C3 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C4 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C5 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C6 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C8 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C9 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C11 = (float *)aligned_alloc(64, (size_t)32 * N * 4);
    p.C12 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C13 = (float *)aligned_alloc(64, (size_t)32 * N * 4);
    p.C14 = (float *)aligned_alloc(64, (size_t)32 * N * 4);
    p.Bx = Bx;
    p.tms = (float *)aligned_alloc(64, 64);

    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }

    auto run = [&](int mode) {
        auto fut = st.launch(
            spert::Grid{4u},
            [](spert::Context * ctx, P * p, int mode) {
                const uint32_t ith = ctx->program_id(0);
                int per = (p->N + 3) / 4, n0 = ith * per, n1 = std::min(p->N, n0 + per);
                if (n0 >= n1) return;
                const uint8_t * q8[4];
                for (int g = 0; g < 4; ++g) {
                    q8[g] = p->qa[ith] + (size_t)g * p->kb * q8_blk_size(32, true) * 4;
                    rvv::quantize_a_4row_i8(32, p->A + (size_t)g * 4 * p->K, p->K, (uint8_t *)q8[g]);
                }
                if (getenv("QUANTONLY")) return;
                if (mode >= 3) {
                    qpack128(p->A, p->K, p->a16g[ith]);
                    qpack128(p->Ahi, p->K, p->a16h[ith]);
                    if (getenv("ZG1"))
                        for (int gi = 0; gi < p->K / 128; ++gi)
                            memset(p->a16g[ith] + (size_t)gi * 2304 + 1152, 0, 1152);
                    if (getenv("PREPONLY")) return;
                    if (!getenv("NOSYNC")) ctx->sync();
                    double t0 = now_ms();
                    if (mode == 3)
                        gemm16g(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C3 + n0, (size_t)(n1 - n0), p->kb, p->N);
                    else if (mode == 4)
                        gemm16h(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C4 + n0, (size_t)(n1 - n0), p->kb, p->N);
                    else if (mode == 6)
                        gemm16m(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C6 + n0, (size_t)(n1 - n0), p->kb, p->N, 0);
                    else if (mode == 8)
                        gemm16m(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C8 + n0, (size_t)(n1 - n0), p->kb, p->N, 1);
                    else if (mode == 9)
                        gemm16m(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C9 + n0, (size_t)(n1 - n0), p->kb, p->N, 2);
                    else if (mode == 10)
                        gemm16g_g0(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                   p->C8 + n0, (size_t)(n1 - n0), p->kb, p->N);
                    else if (mode == 11)
                        gemm32m(p->a16g[ith], p->a16h[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C11 + n0, (size_t)(n1 - n0), p->kb, p->N);
                    else if (mode == 12)
                        gemm16m(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C12 + n0, (size_t)(n1 - n0), p->kb, p->N, 0, 1);
                    else if (mode == 13) {
                        gemm16m(p->a16g[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C13 + n0, (size_t)(n1 - n0), p->kb, p->N, 0);
                        gemm16m(p->a16h[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C13 + (size_t)16 * p->N + n0, (size_t)(n1 - n0), p->kb, p->N, 0);
                    }
                    else if (mode == 14) {
                        auto sb = ctx->shared_buffer();
                        if (!sb.data || sb.size < (size_t)p->kb * 576) return;
                        gemm32t(p->a16g[ith], p->a16h[ith], p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C14 + (size_t)n0, (size_t)(n1 - n0), p->kb, p->N, (uint8_t *)sb.data);
                    }
                    else
                        gemm16g_nox(p->a16g[ith], p->Bx + (size_t)(n0 / 32) * p->kb * 576,
                                    p->C5 + n0, (size_t)(n1 - n0), p->kb, p->N);
                    double t1 = now_ms();
                    if (ith == 0) p->tms[mode] = (float)(t1 - t0);
                    return;
                }
                prep16(q8, p->a16[ith], p->kb);
                uint8_t * a16p = p->a16[ith];
                if (mode == 2) {
                    auto sb = ctx->shared_buffer();
                    g_sb[ith] = sb.size;
                    if (sb.size < (size_t)p->kb * 1024) return;
                    memcpy(sb.data, p->a16[ith], (size_t)p->kb * 1024);
                    a16p = (uint8_t *)sb.data;
                }
                if (getenv("PREPONLY")) return;
                if (!getenv("NOSYNC")) ctx->sync();
                double t0 = now_ms();
                if (mode == 0) {
                    const uint8_t * ba = p->B + (size_t)(n0 / 32) * p->kb * 576;
                    for (int g = 0; g < 4; ++g)
                        ime2::gemm_kernel_i8i4(32, q8[g], ba, nullptr,
                                               p->Cref + (size_t)g * 4 * p->N + n0, 4,
                                               (size_t)(n1 - n0), p->kb, p->N);
                } else {
                    gemm16(a16p, p->B + (size_t)(n0 / 32) * p->kb * 576, (mode == 2 ? p->C2 : p->C) + n0, (size_t)(n1 - n0), p->kb, p->N);
                }
                double t1 = now_ms();
                if (ith == 0) p->tms[mode] = (float)(t1 - t0);
            },
            &p, mode);
        return fut.sync();
    };
    spert::StreamConfig c2; c2.n_cores = 4;
    spert::Stream st2(c2);
    const int st2ok = st2.valid();

    auto run8 = [&](int mode) {
        auto body = [](spert::Context * ctx, P * p, int mode, int wbase) {
            const uint32_t ith = (uint32_t)wbase + ctx->program_id(0);
            qpack128(p->A, p->K, p->a16g[ith]);
            qpack128(p->Ahi, p->K, p->a16h[ith]);
            const uint8_t * bp = p->B;
            if (mode == 6 || mode == 12)
                gemm16m(p->a16g[ith], bp, p->C6, (size_t)p->N, p->kb, p->N, 0, (mode == 12));
            else if (mode == 11)
                gemm32m(p->a16g[ith], p->a16h[ith], bp, p->C11, (size_t)p->N, p->kb, p->N);
            else if (mode == 14) {
                auto sb = ctx->shared_buffer();
                if (!sb.data || sb.size < (size_t)p->kb * 576) return;
                gemm32t(p->a16g[ith], p->a16h[ith], bp, p->C14, (size_t)p->N, p->kb, p->N, (uint8_t *)sb.data);
            }
            else {
                gemm16m(p->a16g[ith], bp, p->C13, (size_t)p->N, p->kb, p->N, 0);
                gemm16m(p->a16h[ith], bp, p->C13 + (size_t)16 * p->N, (size_t)p->N, p->kb, p->N, 0);
            }
        };
        double t0 = now_ms();
        auto fa = st.launch(spert::Grid{4u}, body, &p, mode, 0);
        auto fb = st2.launch(spert::Grid{4u}, body, &p, mode, 4);
        fa.sync();
        if (st2ok) fb.sync();
        return now_ms() - t0;
    };

    double md = 0, mc = 0;
    memset(p.C, 0, (size_t)16 * N * 4); memset(p.Cref, 0, (size_t)16 * N * 4);
    memset(p.C2, 0, (size_t)16 * N * 4); memset(p.C3, 0, (size_t)16 * N * 4); memset(p.C4, 0, (size_t)16 * N * 4); memset(p.C5, 0, (size_t)16 * N * 4); memset(p.C6, 0, (size_t)16 * N * 4); memset(p.C8, 0, (size_t)16 * N * 4); memset(p.C9, 0, (size_t)16 * N * 4); memset(p.C11, 0, (size_t)32 * N * 4); memset(p.C13, 0, (size_t)32 * N * 4); memset(p.C14, 0, (size_t)32 * N * 4);
    run(0); if (!getenv("ONLYREF")) { run(1); run(2); run(3); run(4); run(5); run(6); run(8); run(9); if (getenv("M10")) run(10); run(11); run(12); run(13); run(14); }
    for (size_t i = 0; i < (size_t)16 * N; ++i) {
        md = std::max(md, fabs((double)p.Cref[i] - p.C[i]));
        mc = std::max(mc, fabs((double)p.Cref[i]));
    }
    printf("K=%d N=%d  m16 maxabs %.3e  |C|max %.2f  rel %.2e\n", K, N, md, mc, md / (mc + 1e-9));
    double m2 = 0, m3 = 0;
    for (size_t i = 0; i < (size_t)16 * N; ++i) {
        m2 = std::max(m2, fabs((double)p.Cref[i] - p.C2[i]));
        m3 = std::max(m3, fabs((double)p.Cref[i] - p.C3[i]));
    }
    double m4e = 0;
    for (size_t i = 0; i < (size_t)16 * N; ++i) m4e = std::max(m4e, fabs((double)p.Cref[i] - p.C4[i]));
    double m5 = 0;
    for (size_t i = 0; i < (size_t)16 * N; ++i) m5 = std::max(m5, fabs((double)p.Cref[i] - p.C5[i]));
    printf("  tcm maxabs %.3e rel %.2e   m16g maxabs %.3e rel %.2e   m16h maxabs %.3e rel %.2e  m16nox maxabs %.3e rel %.2e  sb_size %zu\n",
           m2, m2 / (mc + 1e-9), m3, m3 / (mc + 1e-9), m4e, m4e / (mc + 1e-9), m5, m5 / (mc + 1e-9), g_sb[0]);
    for (int i = 0; i < 4; ++i) printf("  C[%d] %.4f  Cref[%d] %.4f  C3[%d] %.4f\n", i, p.C[i], i, p.Cref[i], i, p.C3[i]);
    double m11 = 0;
    for (size_t i = 0; i < (size_t)32 * N; ++i) m11 = std::max(m11, fabs((double)p.C13[i] - p.C11[i]));
    double m14e = 0;
    for (size_t i = 0; i < (size_t)32 * N; ++i) m14e = std::max(m14e, fabs((double)p.C13[i] - p.C14[i]));
    printf("  m32 vs two m16m passes maxabs %.3e (%s)   m32tcm vs 2x m16m maxabs %.3e\n", m11, m11 == 0 ? "bitwise equal" : "DIFFERS", m14e);
    if (getenv("DIAG")) {
        for (int r = 0; r < 16; ++r) {
            double d6 = 0, d8 = 0, d9 = 0;
            for (int n = 0; n < N; ++n) {
                d6 = std::max(d6, fabs((double)p.C6[r * N + n] - p.C3[r * N + n]));
                d8 = std::max(d8, fabs((double)p.C8[r * N + n] - p.C3[r * N + n]));
                d9 = std::max(d9, fabs((double)p.C9[r * N + n] - p.C3[r * N + n]));
            }
            double dr = 0;
            for (int n = 0; n < N; ++n) dr = std::max(dr, fabs((double)p.C8[r * N + n] - p.C3[r * N + n]));
            printf("  row %2d  both %.3e  g0only %.3e  g1only %.3e\n", r, d6, d8, d9);
        }
    }

    double best[10] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
    for (int r = 0; r < reps + 1; ++r) {
        for (int mode = 0; mode < (getenv("ONLYREF") ? 1 : 7); ++mode) {
            p.tms[mode] = 0;
            run(mode);
            if (r > 0) best[mode] = std::min(best[mode], (double)p.tms[mode]);
        }
    }
    printf("B %.2f MB  m4x4 %.3f ms  m16 %.3f  m16tcm %.3f  m16g %.3f  m16h %.3f  m16nox %.3f  m16m %.3f ms\n",
           b_bytes / 1e6, best[0], best[1], best[2], best[3], best[4], best[5], best[6]);
    printf("  speedup vs m4: %.2fx %.2fx %.2fx %.2fx   vs m16: %.2fx %.2fx %.2fx\n",
           best[0] / best[1], best[0] / best[2], best[0] / best[3], best[0] / best[4],
           best[1] / best[2], best[1] / best[3], best[1] / best[4]);
    printf("  m16g_nox vs m16g: %.2fx  (pre-XOR B)\n", best[3] / best[5]);
    double b32 = 1e30, balias = 1e30, b2x = 1e30, b14 = 1e30;
    for (int r = 0; r < reps + 1; ++r) {
        p.tms[11] = 0; run(11); if (r > 0) b32 = std::min(b32, (double)p.tms[11]);
        p.tms[12] = 0; run(12); if (r > 0) balias = std::min(balias, (double)p.tms[12]);
        p.tms[13] = 0; run(13); if (r > 0) b2x = std::min(b2x, (double)p.tms[13]);
        p.tms[14] = 0; run(14); if (r > 0) b14 = std::min(b14, (double)p.tms[14]);
    }
    printf("  m32 %.3f ms vs 2x m16m %.3f ms (%.2fx)   m16m B-alias %.3f ms (%.2fx vs m16m)\n",
           b32, b2x, b2x / b32, balias, best[6] / balias);
    printf("  m32tcm %.3f ms vs 2x m16m %.3f ms (%.2fx)\n", b14, b2x, b2x / b14);
    double w6 = 1e30, w11 = 1e30, w13 = 1e30, w12 = 1e30, w14 = 1e30;
    for (int r = 0; r < reps + 1; ++r) {
        double t;
        t = run8(6); if (r > 0) w6 = std::min(w6, t);
        t = run8(11); if (r > 0) w11 = std::min(w11, t);
        t = run8(13); if (r > 0) w13 = std::min(w13, t);
        t = run8(12); if (r > 0) w12 = std::min(w12, t);
        t = run8(14); if (r > 0) w14 = std::min(w14, t);
    }
    printf("  8w full-N per worker: m16m %.3f ms  m32 %.3f ms vs 2x m16m %.3f ms (%.2fx)  m16m B-alias %.3f ms (%.2fx)  st2 %d\n",
           w6, w11, w13, w13 / w11, w12, w6 / w12, st2ok);
    printf("  8w m32tcm %.3f ms vs 2x m16m %.3f ms (%.2fx)\n", w14, w13, w13 / w14);
    return 0;
}
