// w30b_head.cpp - A100 worker probe: the prefill q/k head stage (qk-norm +
// rope + head-major store) as the engine runs it (three passes over the 128
// f32 row) against one fused register-resident pass.  Component split too.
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

enum { HD = 128, NHP = 16, NKVP = 8 };
static int NPAD = 1024;
static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }

// ---- engine copies (qwen_graph.cpp) ----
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

// ---- fused: qk-norm + rope + fp32/f16 head-major stores, one load of the row ----
static inline void head_fused(const float * __restrict x, const float * __restrict w,
                              const float * cosT, const float * sinT, int pos,
                              _Float16 * __restrict out16, float * __restrict out32) {
    const int half = HD / 2;
    const size_t vl = __riscv_vsetvl_e32m4(32);
    vfloat32m4_t v0 = __riscv_vle32_v_f32m4(x + 0, vl);
    vfloat32m4_t v1 = __riscv_vle32_v_f32m4(x + 32, vl);
    vfloat32m4_t v2 = __riscv_vle32_v_f32m4(x + 64, vl);
    vfloat32m4_t v3 = __riscv_vle32_v_f32m4(x + 96, vl);
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v0, v0, vl), red, vl);
    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v1, v1, vl), red, vl);
    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v2, v2, vl), red, vl);
    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v3, v3, vl), red, vl);
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)HD + 1e-6f);
    vfloat32m4_t y0 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v0, r, vl), __riscv_vle32_v_f32m4(w + 0, vl), vl);
    vfloat32m4_t y1 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v1, r, vl), __riscv_vle32_v_f32m4(w + 32, vl), vl);
    vfloat32m4_t y2 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v2, r, vl), __riscv_vle32_v_f32m4(w + 64, vl), vl);
    vfloat32m4_t y3 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v3, r, vl), __riscv_vle32_v_f32m4(w + 96, vl), vl);
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    vfloat32m4_t c0 = __riscv_vle32_v_f32m4(cs + 0, vl);
    vfloat32m4_t s0 = __riscv_vle32_v_f32m4(sn + 0, vl);
    vfloat32m4_t c1 = __riscv_vle32_v_f32m4(cs + 32, vl);
    vfloat32m4_t s1 = __riscv_vle32_v_f32m4(sn + 32, vl);
    vfloat32m4_t o0 = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(y0, c0, vl), __riscv_vfmul_vv_f32m4(y2, s0, vl), vl);
    vfloat32m4_t o2 = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(y0, s0, vl), __riscv_vfmul_vv_f32m4(y2, c0, vl), vl);
    vfloat32m4_t o1 = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(y1, c1, vl), __riscv_vfmul_vv_f32m4(y3, s1, vl), vl);
    vfloat32m4_t o3 = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(y1, s1, vl), __riscv_vfmul_vv_f32m4(y3, c1, vl), vl);
    if (out32) {
        __riscv_vse32_v_f32m4(out32 + 0, o0, vl);
        __riscv_vse32_v_f32m4(out32 + 32, o1, vl);
        __riscv_vse32_v_f32m4(out32 + 64, o2, vl);
        __riscv_vse32_v_f32m4(out32 + 96, o3, vl);
    }
    __riscv_vse16_v_f16m2(out16 + 0, __riscv_vfncvt_f_f_w_f16m2(o0, vl), vl);
    __riscv_vse16_v_f16m2(out16 + 32, __riscv_vfncvt_f_f_w_f16m2(o1, vl), vl);
    __riscv_vse16_v_f16m2(out16 + 64, __riscv_vfncvt_f_f_w_f16m2(o2, vl), vl);
    __riscv_vse16_v_f16m2(out16 + 96, __riscv_vfncvt_f_f_w_f16m2(o3, vl), vl);
}

// fused V copy: f32 row -> f32 copy + f16 copy in one read
static inline void vcopy_fused(const float * __restrict x, _Float16 * __restrict out16,
                               float * __restrict out32) {
    const size_t vl = __riscv_vsetvl_e32m4(32);
    for (int c = 0; c < 4; ++c) {
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + 32 * c, vl);
        if (out32) __riscv_vse32_v_f32m4(out32 + 32 * c, v, vl);
        __riscv_vse16_v_f16m2(out16 + 32 * c, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
    }
}

struct R {
    // workspace: rows of 128 f32; q heads (16 heads x 1024 pos) and kv (8 x 1024)
    float *row0;      // pristine raw row
    float *cosT, *sinT, *wq, *wk;
    _Float16 *out16a, *out16b;
    float *out32a, *out32b;
    float *tmpA, *tmpB;
    double t[8];      // 0 old q, 1 fused q, 2 old k, 3 fused k, 4 comp norm, 5 comp rope, 6 comp f16, 7 old v/fused v (2 slots via extra)
    double t2[2];     // old v, fused v
    int md_q16, md_q32, md_k16, md_k32, md_v16, md_v32;
    int calls;
};

int main(int argc, char ** argv) {
    const int calls = argc > 1 ? atoi(argv[1]) : 2048;   // 16 rows x 128 heads
    R r{};
    r.row0 = (float *)aligned_alloc(64, HD * 4);
    r.cosT = (float *)aligned_alloc(64, (size_t)NPAD * 64 * 4);
    r.sinT = (float *)aligned_alloc(64, (size_t)NPAD * 64 * 4);
    r.wq = (float *)aligned_alloc(64, HD * 4);
    r.wk = (float *)aligned_alloc(64, HD * 4);
    r.tmpA = (float *)aligned_alloc(64, HD * 4);
    r.tmpB = (float *)aligned_alloc(64, HD * 4);
    r.out32a = (float *)aligned_alloc(64, HD * 4);
    r.out32b = (float *)aligned_alloc(64, HD * 4);
    r.out16a = (_Float16 *)aligned_alloc(64, HD * 2);
    r.out16b = (_Float16 *)aligned_alloc(64, HD * 2);
    unsigned s = 13;
    auto fr = [&]() { s = s * 1664525u + 1013904223u; return (s >> 8) * (1.0f / 16777216.0f) * 4.0f - 2.0f; };
    for (int i = 0; i < HD; ++i) { r.row0[i] = fr(); r.wq[i] = 0.5f + 0.1f * fr(); r.wk[i] = 0.5f + 0.1f * fr(); }
    for (int i = 0; i < NPAD * 64; ++i) {
        float ang = 0.001f * (float)i;
        r.cosT[i] = cosf(ang); r.sinT[i] = sinf(ang);
    }
    r.calls = calls;
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, R * p) {
        const float * wq = p->wq, * wk = p->wk;
        const int N = p->calls;
        // bitwise checks first (one call each)
        int pos = 7;
        memcpy(p->tmpA, p->row0, HD * 4);
        rmsnorm_v(p->tmpA, wq, p->tmpA, HD, 1e-6f);
        rope_v(p->tmpA, HD, pos, p->cosT, p->sinT);
        f32_to_f16_v(p->out16a, p->tmpA, HD);
        memcpy(p->out32a, p->tmpA, HD * 4);
        head_fused(p->row0, wq, p->cosT, p->sinT, pos, p->out16b, p->out32b);
        p->md_q16 = memcmp(p->out16a, p->out16b, HD * 2);
        p->md_q32 = memcmp(p->out32a, p->out32b, HD * 4);
        // k arm: same + fp32 copy
        memcpy(p->tmpA, p->row0, HD * 4);
        rmsnorm_v(p->tmpA, wk, p->tmpA, HD, 1e-6f);
        rope_v(p->tmpA, HD, pos, p->cosT, p->sinT);
        memcpy(p->out32a, p->tmpA, HD * 4);
        f32_to_f16_v(p->out16a, p->tmpA, HD);
        head_fused(p->row0, wk, p->cosT, p->sinT, pos, p->out16b, p->out32b);
        p->md_k16 = memcmp(p->out16a, p->out16b, HD * 2);
        p->md_k32 = memcmp(p->out32a, p->out32b, HD * 4);
        // v arm
        memcpy(p->out32a, p->row0, HD * 4);
        f32_to_f16_v(p->out16a, p->row0, HD);
        vcopy_fused(p->row0, p->out16b, p->out32b);
        p->md_v16 = memcmp(p->out16a, p->out16b, HD * 2);
        p->md_v32 = memcmp(p->out32a, p->out32b, HD * 4);
        ctx->sync();
        // timing: q arm old vs fused
        double a = now_ms();
        for (int i = 0; i < N; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            rmsnorm_v(p->tmpA, wq, p->tmpA, HD, 1e-6f);
            rope_v(p->tmpA, HD, i & (NPAD - 1), p->cosT, p->sinT);
            f32_to_f16_v(p->out16a, p->tmpA, HD);
        }
        p->t[0] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < N; ++i)
            head_fused(p->row0, wq, p->cosT, p->sinT, i & (NPAD - 1), p->out16a, nullptr);
        p->t[1] = now_ms() - a;
        // k arm
        a = now_ms();
        for (int i = 0; i < N; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            rmsnorm_v(p->tmpA, wk, p->tmpA, HD, 1e-6f);
            rope_v(p->tmpA, HD, i & (NPAD - 1), p->cosT, p->sinT);
            memcpy(p->out32a, p->tmpA, HD * 4);
            f32_to_f16_v(p->out16a, p->tmpA, HD);
        }
        p->t[2] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < N; ++i)
            head_fused(p->row0, wk, p->cosT, p->sinT, i & (NPAD - 1), p->out16a, p->out32a);
        p->t[3] = now_ms() - a;
        // components: norm alone, rope alone, f16 alone
        a = now_ms();
        for (int i = 0; i < N; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            rmsnorm_v(p->tmpA, wq, p->tmpA, HD, 1e-6f);
        }
        p->t[4] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < N; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            rope_v(p->tmpA, HD, i & (NPAD - 1), p->cosT, p->sinT);
        }
        p->t[5] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < N; ++i) {
            memcpy(p->tmpA, p->row0, HD * 4);
            f32_to_f16_v(p->out16a, p->tmpA, HD);
        }
        p->t[6] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < N; ++i) { memcpy(p->out32a, p->row0, HD * 4); f32_to_f16_v(p->out16a, p->row0, HD); }
        p->t2[0] = now_ms() - a;
        a = now_ms();
        for (int i = 0; i < N; ++i) vcopy_fused(p->row0, p->out16a, p->out32a);
        p->t2[1] = now_ms() - a;
        ctx->sync();
    }, &r);
    fut.sync();
    printf("calls=%d (per-call us)\n", calls);
    printf("  q arm   old %6.3f us  fused %6.3f us  ratio %.3f\n", 1e3*r.t[0]/calls, 1e3*r.t[1]/calls, r.t[0]/r.t[1]);
    printf("  k arm   old %6.3f us  fused %6.3f us  ratio %.3f\n", 1e3*r.t[2]/calls, 1e3*r.t[3]/calls, r.t[2]/r.t[3]);
    printf("  components: norm %6.3f  rope %6.3f  f16 %6.3f us (incl. 512 B memcpy each)\n",
           1e3*r.t[4]/calls, 1e3*r.t[5]/calls, 1e3*r.t[6]/calls);
    printf("  v arm   old %6.3f us  fused %6.3f us  ratio %.3f\n", 1e3*r.t2[0]/calls, 1e3*r.t2[1]/calls, r.t2[0]/r.t2[1]);
    printf("  memcmp q16 %d q32 %d  k16 %d k32 %d  v16 %d v32 %d\n",
           r.md_q16, r.md_q32, r.md_k16, r.md_k32, r.md_v16, r.md_v32);
    return 0;
}
