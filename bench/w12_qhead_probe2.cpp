// w12_qhead_probe2: component split + vectorized variants of the prefill
// q/k head stage (qk-norm + rope + head-major stores).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <omp.h>
#include <riscv_vector.h>
#include "spert.hpp"

enum { NL = 28, HID = 1024, NH = 16, HD = 128 };
static int N = 1024, NPAD;
static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }

static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}
static inline void rope(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    int half = hd / 2;
    for (int d = 0; d < half; ++d) {
        float a = v[d], b = v[d + half];
        float c = cosT[(size_t)pos * half + d], s = sinT[(size_t)pos * half + d];
        v[d] = a * c - b * s;
        v[d + half] = a * s + b * c;
    }
}
// ---- vectorized variants (VLEN-agnostic, HD=128) ----
static inline void rmsnorm_v(const float * x, const float * w, float * y, int n, float eps) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(x, vl);
    vfloat32m1_t s0 = __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvl_e32m1(32));
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), s0, vl);
    float s = __riscv_vfmv_f_s_f32m1_f32(red);
    float r = 1.0f / sqrtf(s / (float)n + eps);
    vfloat32m4_t wv = __riscv_vle32_v_f32m4(w, vl);
    __riscv_vse32_v_f32m4(y, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v, r, vl), wv, vl), vl);
}
static inline void rope_v(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    int half = hd / 2;
    size_t vl = __riscv_vsetvl_e32m2((size_t)half);
    float *a = v, *b = v + half;
    vfloat32m2_t av = __riscv_vle32_v_f32m2(a, vl);
    vfloat32m2_t bv = __riscv_vle32_v_f32m2(b, vl);
    vfloat32m2_t c = __riscv_vle32_v_f32m2(cosT + (size_t)pos * half, vl);
    vfloat32m2_t s = __riscv_vle32_v_f32m2(sinT + (size_t)pos * half, vl);
    vfloat32m2_t na = __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(av, c, vl), __riscv_vfmul_vv_f32m2(bv, s, vl), vl);
    vfloat32m2_t nb = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(av, s, vl), __riscv_vfmul_vv_f32m2(bv, c, vl), vl);
    __riscv_vse32_v_f32m2(a, na, vl);
    __riscv_vse32_v_f32m2(b, nb, vl);
}
static inline void f32_to_f16_v(_Float16 * d, const float * s, int n) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(s, vl);
    __riscv_vse16_v_f16m2(d, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
}

static float *Q4, *PQ, *qn, *cosTv, *sinTv;
static _Float16 *PQH;
struct WA { float *q4; float *pq; _Float16 *pqh; const float *qn, *cosT, *sinT; int n, npad, mode; };
static double g_wall[4];

// mode 0 scalar; 1 vector math; 2 vector math, PQ write skipped (SMT path)
static inline void one(float *q4, float *pq, _Float16 *pqh, const float *qn, const float *cosT,
                       const float *sinT, int n, int npad, int mode, int i, int h) {
    float *qv = q4 + (size_t)(i & 15) * (NH * HD) + h * HD;
    if (mode == 1 || mode == 2) {
        rmsnorm_v(qv, qn, qv, HD, 1e-6f);
        rope_v(qv, HD, i, cosT, sinT);
        if (mode == 1) memcpy(pq + ((size_t)h * n + i) * HD, qv, HD * sizeof(float));
        f32_to_f16_v(pqh + ((size_t)h * npad + i) * HD, qv, HD);
    } else {
        rmsnorm(qv, qn, qv, HD, 1e-6f);
        rope(qv, HD, i, cosT, sinT);
        memcpy(pq + ((size_t)h * n + i) * HD, qv, HD * sizeof(float));
        _Float16 *qd = pqh + ((size_t)h * npad + i) * HD;
        for (int d = 0; d < HD; ++d) qd[d] = (_Float16)qv[d];
    }
}

int main(int argc, char **argv) {
    if (argc > 1) N = atoi(argv[1]);
    NPAD = (N + 63) & ~63;
    Q4 = (float *)aligned_alloc(64, (size_t)16 * NH * HD * 4);
    PQ = (float *)aligned_alloc(64, (size_t)NH * N * HD * 4);
    PQH = (_Float16 *)aligned_alloc(64, (size_t)NH * NPAD * HD * 2);
    qn = (float *)aligned_alloc(64, HID * 4);
    cosTv = (float *)aligned_alloc(64, (size_t)NPAD * HD * 4);
    sinTv = (float *)aligned_alloc(64, (size_t)NPAD * HD * 4);
    for (int i = 0; i < 16 * NH * HD; ++i) Q4[i] = (float)((i * 37 % 100) - 50) * 0.01f;
    for (int i = 0; i < HID; ++i) qn[i] = 1.0f + (i % 7) * 0.01f;
    for (int i = 0; i < NPAD * HD; ++i) { cosTv[i] = cosf(i * 1e-3f); sinTv[i] = sinf(i * 1e-3f); }

    for (int mode = 0; mode <= 2; ++mode) {
        for (int nt : {1, 8}) {
            omp_set_num_threads(nt);
            double t0 = now_ms();
            for (int l = 0; l < NL; ++l) {
                #pragma omp parallel for schedule(static)
                for (int h = 0; h < NH; ++h)
                    for (int i = 0; i < N; ++i)
                        one(Q4, PQ, PQH, qn, cosTv, sinTv, N, NPAD, mode, i, h);
            }
            double t1 = now_ms();
            printf("mode=%d host omp=%d  %.2f ms\n", mode, nt, t1 - t0);
        }
    }
    for (int mode = 0; mode <= 2; ++mode) {
        spert::Stream st(spert::StreamConfig{4u});
        if (!st.valid()) { printf("stream invalid\n"); return 2; }
        WA a{Q4, PQ, PQH, qn, cosTv, sinTv, N, NPAD, mode};
        double t0 = now_ms();
        auto fut = st.launch(spert::Grid{4u}, [](spert::Context *ctx, WA a) {
            const uint32_t ith = ctx->program_id(0);
            double w0 = now_ms();
            for (int l = 0; l < NL; ++l)
                for (int h = (int)ith; h < NH; h += 4)
                    for (int i = 0; i < a.n; ++i)
                        one(a.q4, a.pq, a.pqh, a.qn, a.cosT, a.sinT, a.n, a.npad, a.mode, i, h);
            g_wall[ith] = now_ms() - w0;
        }, a);
        fut.sync();
        printf("mode=%d a100 4w wall %.2f ms (w0 %.2f)\n", mode, now_ms() - t0, g_wall[0]);
    }
    return 0;
}
