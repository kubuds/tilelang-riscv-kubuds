// w27_probe.cpp - wave 27: is the m16 prefill GEMM wall per load instruction or per byte?
// Arm A: engine kernel (wave 17, nox): per k-block 1 vle16 (B scales 64 B) + 1 vl4r (B nibbles 512 B)
//        + 4 vle8 (A16 512 B) = 6 load instructions, 1088 B.
// Arm B: same bytes, same 16 vmadot, A16 relaid as [g0lo 128][g0hi 128][g1lo 128][g1hi 128] per k-block
//        (group = 4 k-blocks * 512 B + va g0 128 + va g1 128 = 2304 B, the same size as today), so A is
//        one vl4r and B two vl2r (16 columns each): 1 vle16 + 1 vl4r + 2 vl2r = 4 load instructions.
// Outputs are compared bitwise (same arithmetic order per output element).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <riscv_vector.h>
#include "spert.hpp"

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

static _Float16 c16v = (_Float16)16.0f;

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
static inline float absmax128(const float * src) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    vfloat32m1_t m = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), seed, vl);
    return __riscv_vfmv_f_s_f32m1_f32(m);
}
static inline void quant128(const float * src, float scale, int8_t * dst) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m4_t q = __riscv_vfmul_vf_f32m4(v, 1.0f / scale, vl);
    vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(q, vl);
    qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
    qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
    vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
    vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
    __riscv_vse8_v_i8m1(dst, q8, vl);
}
// lo/hi destination callback: new=false -> old layout (lo block 512, hi block 512 per group)
//                              new=true  -> per-k-block [lo 128][hi 128] for each group
template <bool NEW>
static void qpack(const float * a, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    uint8_t blk[128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * row = a + (size_t)r * K + (size_t)gi * 128;
            float mx = absmax128(row);
            _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
            if ((float)h <= 0.f) h = (_Float16)1.0f;
            float s = (float)h;
            sc[r] = s;
            quant128(row, s, tmp + r * 128);
        }
        for (int g = 0; g < 2; ++g) {
            for (int kb = 0; kb < 4; ++kb) {
                for (int sub = 0; sub < 2; ++sub) {
                    for (int r = 0; r < 4; ++r) {
                        const int8_t * src = tmp + (g * 8 + sub * 4 + r) * 128 + kb * 32;
                        for (int j = 0; j < 32; ++j) blk[r * 32 + j] = (uint8_t)src[j];
                    }
                    uint8_t * lo, * hi;
                    if (NEW) {
                        lo = gb + kb * 512 + g * 256 + sub * 64;
                        hi = lo + 128;
                    } else {
                        lo = gb + g * 1152 + kb * 128 + sub * 64;
                        hi = gb + g * 1152 + 512 + kb * 128 + sub * 64;
                    }
                    pack128(blk, lo, hi);
                }
            }
            _Float16 * va = (_Float16 *)(gb + (NEW ? 2048 + g * 128 : g * 1152 + 1024));
            for (int r = 0; r < 8; ++r) {
                _Float16 h = (_Float16)sc[g * 8 + r];
                for (int j = 0; j < 8; ++j) va[r * 8 + j] = h;
            }
        }
    }
}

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
#define VMAD(ACC, BREG, TS) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " TS ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " TS ", i4\n\t"

// ---- arm A: engine kernel, nox (verbatim wave-17 shape) ----
#define VGM_A \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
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
    VMAD("v8", "v4", "0") VMAD("v9", "v5", "1") VMAD("v10", "v6", "2") VMAD("v11", "v7", "3") \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMAD("v12", "v4", "0") VMAD("v13", "v5", "1") VMAD("v14", "v6", "2") VMAD("v15", "v7", "3") \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"

// ---- arm B: A one vl4r into v2-v5 [g0lo g0hi g1lo g1hi], B two vl2r into v6/v7 ----
#define VMAD2(ACC, ALO, AHI, BREG, TS) \
    "vmadotus.hp " ACC ", " ALO ", " BREG ", v0, " TS ", i4\n\t" \
    "vmadot.hp   " ACC ", " AHI ", " BREG ", v1, " TS ", i4\n\t"
#define VGM_B \
    "li t1, 32\n\t" \
    "li t3, 2048\n\t" \
    "add s4, s2, t3\n\t" \
    "addi s5, s4, 128\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s2)\n\t" \
    "vle8.v v2, (s1)\n\t" \
    "addi t3, s1, 128\n\t" \
    "vle8.v v3, (t3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMAD2("v8",  "v4", "v5", "v2", "0") \
    VMAD2("v9",  "v4", "v5", "v3", "1") \
    VMAD2("v12", "v6", "v7", "v2", "0") \
    VMAD2("v13", "v6", "v7", "v3", "1") \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s1)\n\t" \
    "addi t3, s1, 128\n\t" \
    "vle8.v v3, (t3)\n\t" \
    "addi s1, s1, 256\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMAD2("v10", "v4", "v5", "v2", "2") \
    VMAD2("v11", "v4", "v5", "v3", "3") \
    VMAD2("v14", "v6", "v7", "v2", "2") \
    VMAD2("v15", "v6", "v7", "v3", "3") \
    "addi s1, s1, 256\n\t" \
    "addi s2, s2, 512\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 256\n\t"

#define CLOB \
    : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst) \
    : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v) \
    : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "fa5", \
      "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
      "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
      "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
      "v28", "v29", "v30", "v31", "memory"

#define PROLOG \
    "vsetvli t0, x0, e8, m1\n\t" \
    "flh fa5, (%[S16])\n\t" \
    "vsetvli t0, x0, e32, m1\n\t" \
    VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21") \
    VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27") \
    VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31") \
    "mv s1, %[BP]\n\t" \
    "mv s2, %[AP]\n\t" \
    "mv t4, %[NG]\n\t" \
    "1:\n\t"

#define EPILOG \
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

static void gemm_a(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(PROLOG VGM_A EPILOG CLOB);
    }
}
static void gemm_b(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n, size_t k_blks, size_t ldc) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        asm volatile(PROLOG VGM_B EPILOG CLOB);
    }
}

struct P {
    const uint8_t * B;
    float * scratch;
    const float * A;
    uint8_t * a16o[8];
    uint8_t * a16n[8];
    float * Co[8];
    float * Cn[8];
    int K, N, kb, nblk;
    float ms[2][2];   // [4w|8w][armA|armB]
    float stld[4];    // read / write / 2r+1w / store+read, ns per 512 B
};

// store->load turnaround probe: 512 B chunks, 2 MB per arm, all four workers timed by worker 0
static void stld_run(spert::Context * ctx, P * p) {
    const uint32_t wid = ctx->program_id(0);
    float * b = p->scratch + (size_t)wid * (1 << 19);
    const int NCH = 4096;           // 4096 * 512 B = 2 MB
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    ctx->sync();
    // (a) streaming read, four independent accumulators
    double t0 = now_ms();
    vfloat32m4_t s0 = z, s1 = z, s2 = z, s3 = z;
    for (int i = 0; i < NCH; i += 4) {
        s0 = __riscv_vfadd_vv_f32m4(s0, __riscv_vle32_v_f32m4(b + (size_t)i * 128, vl), vl);
        s1 = __riscv_vfadd_vv_f32m4(s1, __riscv_vle32_v_f32m4(b + (size_t)(i + 1) * 128, vl), vl);
        s2 = __riscv_vfadd_vv_f32m4(s2, __riscv_vle32_v_f32m4(b + (size_t)(i + 2) * 128, vl), vl);
        s3 = __riscv_vfadd_vv_f32m4(s3, __riscv_vle32_v_f32m4(b + (size_t)(i + 3) * 128, vl), vl);
    }
    double t1 = now_ms();
    s0 = __riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(s0, s1, vl), __riscv_vfadd_vv_f32m4(s2, s3, vl), vl);
    __riscv_vse32_v_f32m4(b + 262144, s0, vl);
    asm volatile("fence rw, rw" ::: "memory");
    double t2 = now_ms();
    // (b) streaming write only
    for (int i = 0; i < NCH; ++i)
        __riscv_vse32_v_f32m4(b + (size_t)i * 128, s0, vl);
    asm volatile("fence rw, rw" ::: "memory");
    double t3 = now_ms();
    // (c) 2 reads + 1 write on 512 B chunks (the silu pattern), addresses offset to avoid aliasing
    for (int i = 0; i < NCH; ++i) {
        float * q = b + (size_t)i * 128;
        vfloat32m4_t x = __riscv_vle32_v_f32m4(q, vl);
        vfloat32m4_t y = __riscv_vle32_v_f32m4(q + 65536, vl);
        __riscv_vse32_v_f32m4(q, __riscv_vfadd_vv_f32m4(x, y, vl), vl);
    }
    asm volatile("fence rw, rw" ::: "memory");
    double t4 = now_ms();
    // (d) store then immediate read of the same 512 B (turnaround)
    for (int i = 0; i < NCH; ++i) {
        float * q = b + (size_t)i * 128;
        __riscv_vse32_v_f32m4(q, s0, vl);
        asm volatile("fence rw, rw" ::: "memory");
        s1 = __riscv_vfadd_vv_f32m4(s1, __riscv_vle32_v_f32m4(q, vl), vl);
    }
    double t5 = now_ms();
    __riscv_vse32_v_f32m4(b + 262144, s1, vl);
    if (wid == 0) {
        p->stld[0] = (float)((t1 - t0) * 1e6 / NCH);
        p->stld[1] = (float)((t3 - t2) * 1e6 / NCH);
        p->stld[2] = (float)((t4 - t3) * 1e6 / NCH);
        p->stld[3] = (float)((t5 - t4) * 1e6 / NCH);
    }
    ctx->sync();
}

int main(int argc, char ** argv) {
    int K = argc > 1 ? atoi(argv[1]) : 1024;
    int N = argc > 2 ? atoi(argv[2]) : 3072;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    int kb = K / 32, nblk = N / 32;

    size_t b_bytes = (size_t)nblk * kb * 576;
    uint8_t * B = (uint8_t *)aligned_alloc(64, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t * blk = B + ((size_t)t * kb + k) * 576;
            _Float16 * scl = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) scl[n] = (_Float16)(0.002f + 0.0005f * (n % 7));
            for (int i = 64; i < 576; ++i) blk[i] = (uint8_t)(((i * 37 + k * 11 + t) & 0xFF) ^ 0x88);  // pre-XORed like the engine
        }
    float * A = (float *)aligned_alloc(64, (size_t)16 * K * 4);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) A[(size_t)r * K + k] = frand() * (1.0f + 0.1f * r);

    P p{};
    p.B = B; p.A = A; p.K = K; p.N = N; p.kb = kb; p.nblk = nblk;
    p.scratch = (float *)aligned_alloc(64, (size_t)8 * (1 << 19) * 4);
    for (int w = 0; w < 8; ++w) {
        p.a16o[w] = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
        p.a16n[w] = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
        p.Co[w] = (float *)aligned_alloc(64, (size_t)16 * N * 4);
        p.Cn[w] = (float *)aligned_alloc(64, (size_t)16 * N * 4);
        memset(p.Co[w], 0, (size_t)16 * N * 4);
        memset(p.Cn[w], 0, (size_t)16 * N * 4);
    }

    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    spert::StreamConfig c2; c2.n_cores = 4; spert::Stream st2(c2);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    const int st2ok = st2.valid();

    if (argc > 4 && !strcmp(argv[4], "stld")) {
        auto f = st.launch(spert::Grid{4u}, stld_run, &p);
        f.sync();
        printf("stld 512B per access: read %.0f ns  write %.0f ns  2r+1w %.0f ns  store+read %.0f ns (4 workers)\n",
               p.stld[0] * 1.0f, p.stld[1] * 1.0f, p.stld[2] * 1.0f, p.stld[3] * 1.0f);
        return 0;
    }
    auto pack = [](spert::Context * ctx, P * p) {
        const uint32_t wid = ctx->program_id(0);
        qpack<false>(p->A, p->K, p->a16o[wid]);
        qpack<true>(p->A, p->K, p->a16n[wid]);
    };
    auto body = [](spert::Context * ctx, P * p, int arm, int wbase, int full) {
        const uint32_t wid = (uint32_t)wbase + ctx->program_id(0);
        const int per = full ? p->N : (p->N + 3) / 4;
        const int n0 = full ? 0 : (int)wid * per;
        const int n1 = full ? p->N : std::min(p->N, n0 + per);
        if (n0 >= n1) return;
        const size_t bl = (size_t)p->kb * 576;
        const uint8_t * b = p->B + (size_t)(n0 / 32) * bl;
        if (arm == 0) gemm_a(p->a16o[wid], b, p->Co[wid] + n0, (size_t)(n1 - n0), p->kb, p->N);
        else          gemm_b(p->a16n[wid], b, p->Cn[wid] + n0, (size_t)(n1 - n0), p->kb, p->N);
    };
    {
        auto f1 = st.launch(spert::Grid{4u}, pack, &p);
        f1.sync();
        if (st2ok) { auto f2 = st2.launch(spert::Grid{4u}, pack, &p); f2.sync(); }
    }
    for (int wmode = 0; wmode < (st2ok ? 2 : 1); ++wmode) {
        for (int arm = 0; arm < 2; ++arm) {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                double t0 = now_ms();
                auto f1 = st.launch(spert::Grid{4u}, body, &p, arm, 0, wmode == 1);
                if (wmode == 1) {
                    auto f2 = st2.launch(spert::Grid{4u}, body, &p, arm, 4, 1);
                    f1.sync(); f2.sync();
                } else {
                    f1.sync();
                }
                double dt = now_ms() - t0;
                if (dt < best) best = dt;
            }
            p.ms[wmode][arm] = (float)best;
        }
        // bitwise check: arm B (worker 0 full N slice) vs arm A on the same columns
        double maxd = 0;
        int ncols = (wmode == 1) ? N : N / 4;
        for (size_t i = 0; i < (size_t)16 * ncols; ++i) {
            float d = fabsf(p.Co[0][i] - p.Cn[0][i]);
            if (d > maxd) maxd = d;
        }
        int nkb = 0;
        if (wmode == 0) nkb = (N / 4 / 32) * kb; else nkb = nblk * kb;
        printf("%s K=%d N=%d: A %.4f ms (%.1f ns/kb/core)  B %.4f ms (%.1f ns/kb/core)  ratio %.3fx  maxabs %.3e\n",
               wmode ? "8w" : "4w", K, N,
               p.ms[wmode][0], p.ms[wmode][0] * 1e6 / nkb,
               p.ms[wmode][1], p.ms[wmode][1] * 1e6 / nkb,
               p.ms[wmode][0] / p.ms[wmode][1], maxd);
    }
    return 0;
}
