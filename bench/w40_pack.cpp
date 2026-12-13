// w40 pack probe: A16 pack path (m16_qpack128, silu_qpack16_f32) at the
// Qwen3-0.6B prefill shapes.  v0 = tree code (per-row absmax -> scalar ->
// quantize serial chain); v1 = same math with the 16 row reductions grouped
// four at a time so the reduction latency overlaps.  Bitwise equal.
#include <riscv_vector.h>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <cmath>
#include "spert.hpp"

static inline double now_ms() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static inline vfloat32m1_t amax128(const float * src) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    return __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), seed, vl);
}
static inline float scale_of(float mx) {
    _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
    if ((float)h <= 0.f) h = (_Float16)1.0f;
    return (float)h;
}
static inline float m16_absmax128(const float * src) {
    return __riscv_vfmv_f_s_f32m1_f32(amax128(src));
}
static inline void m16_quant128(const float * src, float scale, int8_t * dst) {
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
static inline void m16_pack128(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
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
static inline void pack_group(const int8_t * tmp, const float * sc, uint8_t * gb) {
    uint8_t blk[128] __attribute__((aligned(64)));
    for (int g = 0; g < 2; ++g) {
        for (int kb = 0; kb < 4; ++kb) {
            for (int sub = 0; sub < 2; ++sub) {
                for (int r = 0; r < 4; ++r) {
                    const int8_t * src = tmp + (g * 8 + sub * 4 + r) * 128 + kb * 32;
                    for (int j = 0; j < 32; ++j) blk[r * 32 + j] = (uint8_t)src[j];
                }
                m16_pack128(blk, gb + g * 1152 + kb * 128 + sub * 64,
                            gb + g * 1152 + 512 + kb * 128 + sub * 64);
            }
        }
        _Float16 * va = (_Float16 *)(gb + g * 1152 + 1024);
        for (int r = 0; r < 8; ++r) {
            _Float16 h = (_Float16)sc[g * 8 + r];
            for (int j = 0; j < 8; ++j) va[r * 8 + j] = h;
        }
    }
}

// ---- v0: tree code -------------------------------------------------------
static void qpack_v0(const float * a, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * row = a + (size_t)r * K + (size_t)gi * 128;
            float mx = m16_absmax128(row);
            float s = scale_of(mx);
            sc[r] = s;
            m16_quant128(row, s, tmp + r * 128);
        }
        pack_group(tmp, sc, gb);
    }
}

// ---- v1: reductions grouped 4 rows at a time -----------------------------
static void qpack_v1(const float * a, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        const size_t off = (size_t)gi * 128;
        for (int r0 = 0; r0 < 16; r0 += 4) {
            vfloat32m1_t m0 = amax128(a + (size_t)(r0 + 0) * K + off);
            vfloat32m1_t m1 = amax128(a + (size_t)(r0 + 1) * K + off);
            vfloat32m1_t m2 = amax128(a + (size_t)(r0 + 2) * K + off);
            vfloat32m1_t m3 = amax128(a + (size_t)(r0 + 3) * K + off);
            sc[r0 + 0] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m0));
            sc[r0 + 1] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m1));
            sc[r0 + 2] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m2));
            sc[r0 + 3] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m3));
        }
        for (int r = 0; r < 16; ++r)
            m16_quant128(a + (size_t)r * K + off, sc[r], tmp + r * 128);
        pack_group(tmp, sc, gb);
    }
}

// ---- silu variants -------------------------------------------------------
static inline void silu_core_row(const float * gr, const float * ur, float * row) {
    const float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    int i = 0;
    while (i < 128) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(128 - i));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(gr + i, vl);
        vfloat32m4_t uu = __riscv_vle32_v_f32m4(ur + i, vl);
        vfloat32m4_t t = __riscv_vfneg_v_f32m4(x, vl);
        vfloat32m4_t kl = __riscv_vfmul_vf_f32m4(t, L2E, vl);
        kl = __riscv_vfmax_vf_f32m4(kl, -126.0f, vl);
        kl = __riscv_vfmin_vf_f32m4(kl, 126.0f, vl);
        vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4(kl, vl);
        vfloat32m4_t kf = __riscv_vfcvt_f_x_v_f32m4(ki, vl);
        vfloat32m4_t rr = __riscv_vfsub_vv_f32m4(t, __riscv_vfmul_vf_f32m4(kf, LN2, vl), vl);
        vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 720.0f, vl);
        p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 120.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 24.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 6.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(0.5f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        ki = __riscv_vadd_vx_i32m4(ki, 127, vl);
        ki = __riscv_vsll_vx_i32m4(ki, 23, vl);
        vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(ki), vl);
        vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
        vfloat32m4_t sig = __riscv_vfrdiv_vf_f32m4(den, 1.0f, vl);
        __riscv_vse32_v_f32m4(row + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl), vl);
        i += (int)vl;
    }
}
static void silu_v0(const float * g, const float * u, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float row[128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            silu_core_row(g + (size_t)r * K + (size_t)gi * 128, u + (size_t)r * K + (size_t)gi * 128, row);
            float mx = m16_absmax128(row);
            float s = scale_of(mx);
            sc[r] = s;
            m16_quant128(row, s, tmp + r * 128);
        }
        pack_group(tmp, sc, gb);
    }
}
static void silu_v1(const float * g, const float * u, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float buf[16 * 128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r)
            silu_core_row(g + (size_t)r * K + (size_t)gi * 128,
                          u + (size_t)r * K + (size_t)gi * 128, buf + r * 128);
        for (int r0 = 0; r0 < 16; r0 += 4) {
            vfloat32m1_t m0 = amax128(buf + (r0 + 0) * 128);
            vfloat32m1_t m1 = amax128(buf + (r0 + 1) * 128);
            vfloat32m1_t m2 = amax128(buf + (r0 + 2) * 128);
            vfloat32m1_t m3 = amax128(buf + (r0 + 3) * 128);
            sc[r0 + 0] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m0));
            sc[r0 + 1] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m1));
            sc[r0 + 2] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m2));
            sc[r0 + 3] = scale_of(__riscv_vfmv_f_s_f32m1_f32(m3));
        }
        for (int r = 0; r < 16; ++r)
            m16_quant128(buf + r * 128, sc[r], tmp + r * 128);
        pack_group(tmp, sc, gb);
    }
}

// ---- rmsnorm 16-row batched ---------------------------------------------
static inline vfloat32m1_t rsum1(const float * __restrict x, int n) {
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    return red;
}
static inline void rscale1(const float * __restrict x, const float * __restrict w,
                           float * __restrict y, int n, float r) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t wv = __riscv_vle32_v_f32m4(w + i, vl);
        __riscv_vse32_v_f32m4(y + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v, r, vl), wv, vl), vl);
        i += (int)vl;
    }
}
static inline void rmsnorm1(const float * __restrict x, const float * __restrict w,
                            float * __restrict y, int n) {
    float s = __riscv_vfmv_f_s_f32m1_f32(rsum1(x, n));
    rscale1(x, w, y, n, 1.0f / sqrtf(s / (float)n + 1e-6f));
}
static void rms16_v0(const float * x, const float * w, float * y, int n) {
    for (int r = 0; r < 16; ++r) rmsnorm1(x + (size_t)r * n, w, y + (size_t)r * n, n);
}
static void rms16_v1(const float * x, const float * w, float * y, int n) {
    float rr[16];
    for (int r0 = 0; r0 < 16; r0 += 4) {
        vfloat32m1_t s0 = rsum1(x + (size_t)(r0 + 0) * n, n);
        vfloat32m1_t s1 = rsum1(x + (size_t)(r0 + 1) * n, n);
        vfloat32m1_t s2 = rsum1(x + (size_t)(r0 + 2) * n, n);
        vfloat32m1_t s3 = rsum1(x + (size_t)(r0 + 3) * n, n);
        rr[r0 + 0] = __riscv_vfmv_f_s_f32m1_f32(s0);
        rr[r0 + 1] = __riscv_vfmv_f_s_f32m1_f32(s1);
        rr[r0 + 2] = __riscv_vfmv_f_s_f32m1_f32(s2);
        rr[r0 + 3] = __riscv_vfmv_f_s_f32m1_f32(s3);
    }
    for (int r = 0; r < 16; ++r)
        rscale1(x + (size_t)r * n, w, y + (size_t)r * n, n, 1.0f / sqrtf(rr[r] / (float)n + 1e-6f));
}

// ---- probe buffers (engine shapes) --------------------------------------
static float g_pa[256 * 2048];        // 2 MB, 64-row windows of K=2048
static float g_a16k[64 * 1024];       // 256 KB, 16-row windows of K=1024
static float g_gu[2][16 * 3072];      // gate/up staging (192 KB each)
static float g_rx[16 * 1024], g_ry[16 * 1024], g_rw[1024];
static uint8_t g_out0[(3072 / 128) * 2304 + 4096];
static uint8_t g_out1[(3072 / 128) * 2304 + 4096];
static double g_ph[16];

extern "C" void w40_get_ph(double * o) { memcpy(o, g_ph, sizeof(g_ph)); }

static void probe_prog(spert::Context * ctx, int reps) {
    if (ctx->program_id(0) != 0) return;
    uint32_t s = 12345u;
    for (size_t i = 0; i < sizeof(g_pa) / 4; ++i) { s = s * 1664525u + 1013904223u; g_pa[i] = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 8.0f; }
    for (size_t i = 0; i < sizeof(g_a16k) / 4; ++i) { s = s * 1664525u + 1013904223u; g_a16k[i] = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 8.0f; }
    for (size_t i = 0; i < sizeof(g_gu[0]) / 4; ++i) {
        s = s * 1664525u + 1013904223u; g_gu[0][i] = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 8.0f;
        s = s * 1664525u + 1013904223u; g_gu[1][i] = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 8.0f;
    }
    for (size_t i = 0; i < sizeof(g_rx) / 4; ++i) { s = s * 1664525u + 1013904223u; g_rx[i] = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 4.0f; }
    for (int i = 0; i < 1024; ++i) g_rw[i] = 0.5f + 0.5f * (float)((i * 37) % 13) / 13.0f;

    double t;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack_v0(g_a16k + (size_t)(r % 4) * 16 * 1024, 1024, g_out0);
    g_ph[0] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack_v1(g_a16k + (size_t)(r % 4) * 16 * 1024, 1024, g_out1);
    g_ph[1] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack_v0(g_pa + (size_t)(r % 4) * 16 * 2048, 2048, g_out0);
    g_ph[2] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack_v1(g_pa + (size_t)(r % 4) * 16 * 2048, 2048, g_out1);
    g_ph[3] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) silu_v0(g_gu[0], g_gu[1], 3072, g_out0);
    g_ph[4] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) silu_v1(g_gu[0], g_gu[1], 3072, g_out1);
    g_ph[5] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) rms16_v0(g_rx, g_rw, g_ry, 1024);
    g_ph[6] = (now_ms() - t) / reps;
    t = now_ms();
    for (int r = 0; r < reps; ++r) rms16_v1(g_rx, g_rw, g_ry, 1024);
    g_ph[7] = (now_ms() - t) / reps;
    qpack_v0(g_pa, 2048, g_out0);
    qpack_v1(g_pa, 2048, g_out1);
    g_ph[8] = (double)(memcmp(g_out0, g_out1, (2048 / 128) * 2304) == 0);
    silu_v0(g_gu[0], g_gu[1], 3072, g_out0);
    silu_v1(g_gu[0], g_gu[1], 3072, g_out1);
    g_ph[9] = (double)(memcmp(g_out0, g_out1, (3072 / 128) * 2304) == 0);
}

extern "C" int w40_run(void * stream, int reps) {
    spert::Stream * st = (spert::Stream *)stream;
    auto f = st->launch(spert::Grid{4u}, probe_prog, reps);
    f.sync();
    return 0;
}
