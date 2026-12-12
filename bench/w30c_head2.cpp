// w30c_head2.cpp - A100 worker probe: two-pass q/k head stage.  Pass 1 is the
// engine's sumsq loop verbatim; pass 2 fuses scale+weight, rope and the
// fp16/fp32 head-major stores in m4 chunk pairs (d, d+64), so the f32 staging
// round trip and the separate rope/f16 passes disappear without holding the
// whole row in registers.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <riscv_vector.h>
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "spert.hpp"

enum { HD = 128 };
static int NPAD = 1024;
static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }

static inline void rmsnorm_v(const float * __restrict x, const float * __restrict w,
                             float * __restrict y, int n, float eps) {
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)n + eps);
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t wv = __riscv_vle32_v_f32m4(w + i, vl);
        __riscv_vse32_v_f32m4(y + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v, r, vl), wv, vl), vl);
        i += (int)vl;
    }
}
static inline void rope_v(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    const int half = hd / 2;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(half - d));
        vfloat32m2_t av = __riscv_vle32_v_f32m2(v + d, vl);
        vfloat32m2_t bv = __riscv_vle32_v_f32m2(v + half + d, vl);
        vfloat32m2_t c = __riscv_vle32_v_f32m2(cosT + (size_t)pos * half + d, vl);
        vfloat32m2_t s = __riscv_vle32_v_f32m2(sinT + (size_t)pos * half + d, vl);
        __riscv_vse32_v_f32m2(v + d,
            __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(av, c, vl), __riscv_vfmul_vv_f32m2(bv, s, vl), vl), vl);
        __riscv_vse32_v_f32m2(v + half + d,
            __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(av, s, vl), __riscv_vfmul_vv_f32m2(bv, c, vl), vl), vl);
        d += (int)vl;
    }
}
static inline void f32_to_f16_v(_Float16 * __restrict d, const float * __restrict s, int n) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(s + i, vl);
        __riscv_vse16_v_f16m2(d + i, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
        i += (int)vl;
    }
}

// two-pass: sumsq (engine order) then one fused scale/rope/store pass
static inline void head_2pass(const float * __restrict x, const float * __restrict w,
                              const float * cosT, const float * sinT, int pos,
                              _Float16 * __restrict out16, float * __restrict out32) {
    const int half = HD / 2;
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    int i = 0;
    while (i < HD) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(HD - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)HD + 1e-6f);
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    for (int c = 0; c < 2; ++c) {
        const size_t vl = __riscv_vsetvl_e32m4(32);
        const int o = c * 32;
        vfloat32m4_t a = __riscv_vle32_v_f32m4(x + o, vl);
        vfloat32m4_t b = __riscv_vle32_v_f32m4(x + o + half, vl);
        vfloat32m4_t ya = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(a, r, vl),
                                                 __riscv_vle32_v_f32m4(w + o, vl), vl);
        vfloat32m4_t yb = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(b, r, vl),
                                                 __riscv_vle32_v_f32m4(w + o + half, vl), vl);
        vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs + o, vl);
        vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn + o, vl);
        vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, cc, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, ss, vl), vl);
        vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, ss, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, cc, vl), vl);
        if (out32) {
            __riscv_vse32_v_f32m4(out32 + o, oa, vl);
            __riscv_vse32_v_f32m4(out32 + o + half, ob, vl);
        }
        __riscv_vse16_v_f16m2(out16 + o, __riscv_vfncvt_f_f_w_f16m2(oa, vl), vl);
        __riscv_vse16_v_f16m2(out16 + o + half, __riscv_vfncvt_f_f_w_f16m2(ob, vl), vl);
    }
}

struct R {
    float *row0, *cosT, *sinT, *wq, *wk, *tmpA;
    _Float16 *o16a, *o16b;
    float *o32a, *o32b;
    double t[4];
    int md[4];
    int calls;
};

int main(int argc, char ** argv) {
    const int calls = argc > 1 ? atoi(argv[1]) : 2048;
    R r{};
    r.row0 = (float *)aligned_alloc(64, HD * 4);
    r.cosT = (float *)aligned_alloc(64, (size_t)NPAD * 64 * 4);
    r.sinT = (float *)aligned_alloc(64, (size_t)NPAD * 64 * 4);
    r.wq = (float *)aligned_alloc(64, HD * 4);
    r.wk = (float *)aligned_alloc(64, HD * 4);
    r.tmpA = (float *)aligned_alloc(64, HD * 4);
    r.o32a = (float *)aligned_alloc(64, HD * 4);
    r.o32b = (float *)aligned_alloc(64, HD * 4);
    r.o16a = (_Float16 *)aligned_alloc(64, HD * 2);
    r.o16b = (_Float16 *)aligned_alloc(64, HD * 2);
    unsigned s = 13;
    auto fr = [&]() { s = s * 1664525u + 1013904223u; return (s >> 8) * (1.0f / 16777216.0f) * 4.0f - 2.0f; };
    for (int i = 0; i < HD; ++i) { r.row0[i] = fr(); r.wq[i] = 0.5f + 0.1f * fr(); r.wk[i] = 0.5f + 0.1f * fr(); }
    for (int i = 0; i < NPAD * 64; ++i) { float ang = 0.001f * (float)i; r.cosT[i] = cosf(ang); r.sinT[i] = sinf(ang); }
    r.calls = calls;
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, R * p) {
        int pos = 7;
        // bitwise, q arm (no fp32 copy)
        memcpy(p->tmpA, p->row0, HD * 4);
        rmsnorm_v(p->tmpA, p->wq, p->tmpA, HD, 1e-6f);
        rope_v(p->tmpA, HD, pos, p->cosT, p->sinT);
        f32_to_f16_v(p->o16a, p->tmpA, HD);
        head_2pass(p->row0, p->wq, p->cosT, p->sinT, pos, p->o16b, nullptr);
        p->md[0] = memcmp(p->o16a, p->o16b, HD * 2);
        // bitwise, k arm (fp32 copy + f16)
        memcpy(p->tmpA, p->row0, HD * 4);
        rmsnorm_v(p->tmpA, p->wk, p->tmpA, HD, 1e-6f);
        rope_v(p->tmpA, HD, pos, p->cosT, p->sinT);
        memcpy(p->o32a, p->tmpA, HD * 4);
        f32_to_f16_v(p->o16a, p->tmpA, HD);
        head_2pass(p->row0, p->wk, p->cosT, p->sinT, pos, p->o16b, p->o32b);
        p->md[1] = memcmp(p->o16a, p->o16b, HD * 2) | memcmp(p->o32a, p->o32b, HD * 4);
        ctx->sync();
        double a = now_ms();
        for (int i = 0; i < p->calls; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            rmsnorm_v(p->tmpA, p->wq, p->tmpA, HD, 1e-6f);
            rope_v(p->tmpA, HD, i & (NPAD - 1), p->cosT, p->sinT);
            f32_to_f16_v(p->o16a, p->tmpA, HD);
        }
        p->t[0] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < p->calls; ++i)
            head_2pass(p->row0, p->wq, p->cosT, p->sinT, i & (NPAD - 1), p->o16a, nullptr);
        p->t[1] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < p->calls; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            rmsnorm_v(p->tmpA, p->wk, p->tmpA, HD, 1e-6f);
            rope_v(p->tmpA, HD, i & (NPAD - 1), p->cosT, p->sinT);
            memcpy(p->o32a, p->tmpA, HD * 4);
            f32_to_f16_v(p->o16a, p->tmpA, HD);
        }
        p->t[2] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < p->calls; ++i)
            head_2pass(p->row0, p->wk, p->cosT, p->sinT, i & (NPAD - 1), p->o16a, p->o32a);
        p->t[3] = now_ms() - a;
        ctx->sync();
    }, &r);
    fut.sync();
    printf("calls=%d\n", calls);
    printf("  q arm old %6.3f us  2pass %6.3f us  ratio %.3f\n", 1e3*r.t[0]/calls, 1e3*r.t[1]/calls, r.t[0]/r.t[1]);
    printf("  k arm old %6.3f us  2pass %6.3f us  ratio %.3f\n", 1e3*r.t[2]/calls, 1e3*r.t[3]/calls, r.t[2]/r.t[3]);
    printf("  memcmp q %d k %d\n", r.md[0], r.md[1]);
    return 0;
}
