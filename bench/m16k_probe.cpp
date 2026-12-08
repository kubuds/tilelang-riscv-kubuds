// m16k_probe.cpp - 16-token Q4_0 GEMM on the A100 cluster (wave 8)
// wave 10 adds mode 2: the same m16 kernel with A16 staged in the per-program TCM
// (ctx->shared_buffer(), 384 KB); mode 1 keeps the global A16 for comparison.
//
// A: 16 int8 rows from four quantize_a_4row_i8 blocks, repacked per 8-row group
//    per k-block into [lo 8 rows][hi 8 rows] u4 (128 B each, 32 nibbles per row)
//    plus per-row scale broadcast vectors va_lo / va_hi (32 f32 each).
// B: vendor Q4_0 repack (576 B per 32 columns per 32 k: 32 f16 scales + 512 B).
// Per 32-column tile: per k-block one vmadotus.hp (unsigned lo x signed B) and
//    one vmadot.hp (signed hi x signed B) accumulate into the same f16 8x8 tile;
//    V0 holds the 32 column scales, V1 = 16*V0.  B nibbles are XORed with 0x88
//    (Q4_0 stores w+8 as two's complement, so XOR 8 recovers w), which removes
//    the zero-point/asum correction entirely.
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

// one 8-row group on one column tile: zero the f16 tile, accumulate lo and hi,
// widen to f32 and fold the A row scales into the f32 accumulators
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

struct P {
    const uint8_t * B;
    float * A;          // 16 x K
    uint8_t * qa[4];    // per-worker q8 blocks (4 x k_blks*152)
    uint8_t * a16[4];   // per-worker packed u4
    float * C;
    float * Cref;
    float * C2;
    float * tms;        // [0]=ref [1]=m16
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
    float * A = (float *)aligned_alloc(64, (size_t)16 * K * 4);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) A[(size_t)r * K + k] = frand() * (1.0f + 0.1f * r);

    P p{};
    size_t a_row = (size_t)kb * q8_blk_size(32, true);
    for (int w = 0; w < 4; ++w) {
        p.qa[w] = (uint8_t *)aligned_alloc(64, a_row * 16);
        p.a16[w] = (uint8_t *)aligned_alloc(64, (size_t)kb * 1024);
    }
    p.B = B; p.A = A; p.K = K; p.N = N; p.kb = kb; p.nblk = nblk;
    p.C = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.Cref = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    p.C2 = (float *)aligned_alloc(64, (size_t)16 * N * 4);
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

    memset(p.C, 0, (size_t)16 * N * 4); memset(p.Cref, 0, (size_t)16 * N * 4); memset(p.C2, 0, (size_t)16 * N * 4);
    run(0); if (!getenv("ONLYREF")) { run(1); run(2); }
    double md = 0, mc = 0;
    for (size_t i = 0; i < (size_t)16 * N; ++i) {
        md = std::max(md, fabs((double)p.Cref[i] - p.C[i]));
        mc = std::max(mc, fabs((double)p.Cref[i]));
    }
    printf("K=%d N=%d  maxabs %.3e  |C|max %.2f  rel %.2e\n", K, N, md, mc, md / (mc + 1e-9));
    double m2 = 0;
    for (size_t i = 0; i < (size_t)16 * N; ++i) m2 = std::max(m2, fabs((double)p.Cref[i] - p.C2[i]));
    printf("  tcm  maxabs %.3e  rel %.2e   sb_size %zu\n", m2, m2 / (mc + 1e-9), g_sb[0]);
    for (int i = 0; i < 4; ++i) printf("  C[%d] %.4f  Cref[%d] %.4f\n", i, p.C[i], i, p.Cref[i]);
    { float * va = (float *)(p.a16[0] + (size_t)p.kb * 512); printf("  va0 %.6f %.6f %.6f  va_g1 %.6f  lo0 %02x %02x\n", va[0], va[1], va[8], va[32], p.a16[0][0], p.a16[0][1]); }

    double best[3] = {1e30, 1e30, 1e30};
    for (int r = 0; r < reps + 1; ++r) {
        for (int mode = 0; mode < (getenv("ONLYREF") ? 1 : 3); ++mode) {
            p.tms[mode] = 0;
            run(mode);
            if (r > 0) best[mode] = std::min(best[mode], (double)p.tms[mode]);
        }
    }
    printf("B %.2f MB  m4x4 %.3f ms  m16 %.3f ms  m16tcm %.3f ms  speedup %.2fx -> %.2fx  (GB/s: %.1f -> %.1f -> %.1f)\n",
           b_bytes / 1e6, best[0], best[1], best[2], best[0] / best[1], best[0] / best[2],
           b_bytes / (best[0] * 1e6), b_bytes / (best[1] * 1e6), b_bytes / (best[2] * 1e6));
    return 0;
}
