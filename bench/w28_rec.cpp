// w28_rec.cpp - is vfrdiv the cost in silu_mul_v? A100 worker, 16x3072.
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

enum { HID = 1024, NH = 16, NKV = 8, HD = 128, FF = 3072, NL = 28, VOCAB = 151936 };
#include "../riscv/prefill_m16.h"

static float frand2(unsigned & s) { s = s * 1664525u + 1013904223u; return (s >> 8) * (1.0f / 16777216.0f) * 16.0f - 8.0f; }

static void silu_rec(float * __restrict g, const float * __restrict u, int n) {
    const float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(g + i, vl);
        vfloat32m4_t uu = __riscv_vle32_v_f32m4(u + i, vl);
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
        vfloat32m4_t r0 = __riscv_vfrec7_v_f32m4(den, vl);
        vfloat32m4_t t2 = __riscv_vfsub_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.0f, vl), __riscv_vfmul_vv_f32m4(den, r0, vl), vl);
        vfloat32m4_t sig = __riscv_vfmul_vv_f32m4(r0, t2, vl);
        __riscv_vse32_v_f32m4(g + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl), vl);
        i += (int)vl;
    }
}

struct R { float * g; float * u; float * g0; float * u0; double ta, tb; float md, md2; int K, reps; };

int main(int argc, char ** argv) {
    const int K = FF, reps = argc > 1 ? atoi(argv[1]) : 10;
    const size_t ne = (size_t)16 * K;
    R r{};
    r.g = (float *)aligned_alloc(64, ne * 4);
    r.u = (float *)aligned_alloc(64, ne * 4);
    r.g0 = (float *)aligned_alloc(64, ne * 4);
    r.u0 = (float *)aligned_alloc(64, ne * 4);
    unsigned s = 7;
    for (size_t i = 0; i < ne; ++i) { r.g0[i] = frand2(s); r.u0[i] = frand2(s); }
    memcpy(r.u, r.u0, ne * 4);
    r.K = K; r.reps = reps;
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, R * p) {
        memcpy(p->g, p->g0, (size_t)16 * p->K * 4);
        ctx->sync();
        double t0 = now_ms();
        for (int r = 0; r < p->reps; ++r) {
            for (int mi = 0; mi < 16; ++mi) silu_mul_v(p->g + (size_t)mi * p->K, p->u + (size_t)mi * p->K, p->K);
            memcpy(p->g, p->g0, (size_t)16 * p->K * 4);
        }
        double t1 = now_ms();
        for (int r = 0; r < p->reps; ++r) {
            for (int mi = 0; mi < 16; ++mi) silu_rec(p->g + (size_t)mi * p->K, p->u + (size_t)mi * p->K, p->K);
            memcpy(p->g, p->g0, (size_t)16 * p->K * 4);
        }
        double t2 = now_ms();
        for (int mi = 0; mi < 16; ++mi) silu_mul_v(p->g + (size_t)mi * p->K, p->u + (size_t)mi * p->K, p->K);
        memcpy(p->u0, p->u, (size_t)16 * p->K * 4);
        memcpy(p->u, p->g, (size_t)16 * p->K * 4);
        memcpy(p->g, p->g0, (size_t)16 * p->K * 4);
        for (int mi = 0; mi < 16; ++mi) silu_rec(p->g + (size_t)mi * p->K, p->u0 + (size_t)mi * p->K, p->K);
        float md = 0.f;
        for (size_t i = 0; i < (size_t)16 * p->K; ++i) { float d = fabsf(p->g[i] - p->u[i]); if (d > md) md = d; }
        p->ta = t1 - t0; p->tb = t2 - t1; p->md = md;
        ctx->sync();
    }, &r);
    fut.sync();
    printf("silu 16x%d reps %d: vfrdiv %.3f ms  vfrec7+NR %.3f ms  ratio %.3f  maxabs %.3e\n", K, reps, r.ta / reps, r.tb / reps, r.ta / r.tb, r.md);
    return 0;
}
