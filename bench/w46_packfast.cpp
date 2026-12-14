// wave 46 probe: replace m16_pack128's four vrgathers with 16-bit nibble math +
// vnsrl narrowing. Bitwise check and timing on one A100 core, engine shapes.
#include <riscv_vector.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <ctime>
#include <cmath>
#include "spert.hpp"

static inline double now_ms() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static inline float scale_of(float mx) {
    _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
    if ((float)h <= 0.f) h = (_Float16)1.0f;
    return (float)h;
}
static inline float amax128(const float * src) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), seed, vl));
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
static inline void pack_old(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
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
static inline void pack_new(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
    size_t vl8 = __riscv_vsetvl_e8m1(128);
    vuint8m1_t vb = __riscv_vle8_v_u8m1(src, vl8);
    size_t vl16 = __riscv_vsetvl_e16m1(64);
    vuint16m1_t u = __riscv_vreinterpret_v_u8m1_u16m1(vb);
    vuint16m1_t lo16 = __riscv_vor_vv_u16m1(
        __riscv_vand_vx_u16m1(u, 0x000F, vl16),
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x00F0, vl16), vl16);
    vuint16m1_t hi16 = __riscv_vor_vv_u16m1(
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x000F, vl16),
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 8, vl16), 0x00F0, vl16), vl16);
    vuint8mf2_t lo8 = __riscv_vnsrl_wx_u8mf2(lo16, 0, vl16);
    vuint8mf2_t hi8 = __riscv_vnsrl_wx_u8mf2(hi16, 0, vl16);
    __riscv_vse8_v_u8mf2(dlo, lo8, vl16);
    __riscv_vse8_v_u8mf2(dhi, hi8, vl16);
}
template <int NEW>
static inline void pack_group(const int8_t * tmp, const float * sc, uint8_t * gb) {
    uint8_t blk[128] __attribute__((aligned(64)));
    for (int g = 0; g < 2; ++g) {
        for (int kb = 0; kb < 4; ++kb) {
            for (int sub = 0; sub < 2; ++sub) {
                for (int r = 0; r < 4; ++r) {
                    const int8_t * src = tmp + (g * 8 + sub * 4 + r) * 128 + kb * 32;
                    for (int j = 0; j < 32; ++j) blk[r * 32 + j] = (uint8_t)src[j];
                }
                if (NEW) pack_new(blk, gb + g * 1152 + kb * 128 + sub * 64,
                                  gb + g * 1152 + 512 + kb * 128 + sub * 64);
                else pack_old(blk, gb + g * 1152 + kb * 128 + sub * 64,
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
template <int NEW>
static void qpack(const float * a, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * row = a + (size_t)r * K + (size_t)gi * 128;
            float s = scale_of(amax128(row));
            sc[r] = s;
            quant128(row, s, tmp + r * 128);
        }
        pack_group<NEW>(tmp, sc, gb);
    }
}

static float g_in[16 * 2048];
static uint8_t g_o0[(2048 / 128) * 2304 + 4096], g_o1[(2048 / 128) * 2304 + 4096];
static double g_ph[16];
extern "C" void w46p_get_ph(double * o) { memcpy(o, g_ph, sizeof(g_ph)); }
static void probe_prog(spert::Context * ctx, int reps) {
    if (ctx->program_id(0) != 0) return;
    uint32_t s = 777u;
    for (size_t i = 0; i < sizeof(g_in) / 4; ++i) {
        s = s * 1664525u + 1013904223u;
        g_in[i] = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 8.0f;
    }
    // byte-exact pack check over 64 random blocks (include negative int8 bit patterns)
    int bad = 0;
    for (int b = 0; b < 64; ++b) {
        uint8_t src[128], d0lo[64], d0hi[64], d1lo[64], d1hi[64];
        for (int i = 0; i < 128; ++i) { s = s * 1664525u + 1013904223u; src[i] = (uint8_t)(s >> 16); }
        pack_old(src, d0lo, d0hi);
        pack_new(src, d1lo, d1hi);
        if (memcmp(d0lo, d1lo, 64) || memcmp(d0hi, d1hi, 64)) bad++;
    }
    g_ph[8] = bad;
    // full qpack bitwise on 16 rows x K=1024 and x K=2048
    qpack<0>(g_in, 1024, g_o0);
    qpack<1>(g_in, 1024, g_o1);
    g_ph[9] = (double)(memcmp(g_o0, g_o1, (1024 / 128) * 2304) == 0);
    qpack<0>(g_in, 2048, g_o0);
    qpack<1>(g_in, 2048, g_o1);
    g_ph[10] = (double)(memcmp(g_o0, g_o1, (2048 / 128) * 2304) == 0);
    // pack-only timing: 16 blks per group
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float sc[16];
    for (int i = 0; i < 16; ++i) sc[i] = 0.03125f + i * 0.001f;
    for (int i = 0; i < 16 * 128; ++i) tmp[i] = (int8_t)((i * 37) & 127);
    double t = now_ms();
    for (int r = 0; r < reps; ++r) pack_group<0>(tmp, sc, g_o0);
    g_ph[11] = (now_ms() - t) / reps * 1e3;   // us per group
    t = now_ms();
    for (int r = 0; r < reps; ++r) pack_group<1>(tmp, sc, g_o1);
    g_ph[12] = (now_ms() - t) / reps * 1e3;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack<0>(g_in, 1024, g_o0);
    g_ph[0] = (now_ms() - t) / reps * 1e3;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack<1>(g_in, 1024, g_o1);
    g_ph[1] = (now_ms() - t) / reps * 1e3;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack<0>(g_in, 2048, g_o0);
    g_ph[2] = (now_ms() - t) / reps * 1e3;
    t = now_ms();
    for (int r = 0; r < reps; ++r) qpack<1>(g_in, 2048, g_o1);
    g_ph[3] = (now_ms() - t) / reps * 1e3;
}
int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 32;
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto f = st.launch(spert::Grid{4u}, probe_prog, reps);
    f.sync();
    double ph[16]; w46p_get_ph(ph);
    printf("pack128 byte-mismatch blocks %d/64\n", (int)ph[8]);
    printf("qpack K=1024 bitwise %s, K=2048 bitwise %s\n",
           ph[9] > 0.5 ? "EQUAL" : "DIFF", ph[10] > 0.5 ? "EQUAL" : "DIFF");
    printf("pack_group/group   old %7.1f us  new %7.1f us  speedup %.2fx\n",
           ph[11], ph[12], ph[11] / ph[12]);
    printf("qpack K=1024       old %7.1f us  new %7.1f us  speedup %.2fx\n",
           ph[0], ph[1], ph[0] / ph[1]);
    printf("qpack K=2048       old %7.1f us  new %7.1f us  speedup %.2fx\n",
           ph[2], ph[3], ph[2] / ph[3]);
    return 0;
}
