// silu_test.cpp - vectorized silu(x)*u for RVV (VLEN 256 X100 / 1024 A100),
// polynomial exp with range reduction; compares against scalar expf.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <ctime>
#include <riscv_vector.h>

static void silu_mul_v(float * __restrict g, const float * __restrict u, int n) {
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
        vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4(kl, vl);        // rne
        vfloat32m4_t kf = __riscv_vfcvt_f_x_v_f32m4(ki, vl);
        vfloat32m4_t r = __riscv_vfsub_vv_f32m4(t, __riscv_vfmul_vf_f32m4(kf, LN2, vl), vl);
        vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 720.0f, vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 120.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 24.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 6.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(0.5f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        ki = __riscv_vadd_vx_i32m4(ki, 127, vl);
        ki = __riscv_vsll_vx_i32m4(ki, 23, vl);
        vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(ki), vl);
        vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
        vfloat32m4_t sig = __riscv_vfrdiv_vf_f32m4(den, 1.0f, vl);
        vfloat32m4_t y = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl);
        __riscv_vse32_v_f32m4(g + i, y, vl);
        i += (int)vl;
    }
}

static void silu_mul_ref(float * g, const float * u, int n) {
    for (int i = 0; i < n; ++i) {
        float x = g[i];
        g[i] = (x / (1.0f + expf(-x))) * u[i];
    }
}

int main() {
    const int N = 1 << 20;
    float * a = (float *)aligned_alloc(64, N * 4);
    float * b = (float *)aligned_alloc(64, N * 4);
    float * c = (float *)aligned_alloc(64, N * 4);
    float * u = (float *)aligned_alloc(64, N * 4);
    unsigned rng = 7u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f); };
    for (int i = 0; i < N; ++i) {
        float x;
        int mode = i % 4;
        if (mode == 0) x = rnd() * 40.0f - 20.0f;       // typical activations
        else if (mode == 1) x = rnd() * 2.0f - 1.0f;    // small
        else if (mode == 2) x = rnd() * 200.0f - 100.0f;// extremes
        else x = -rnd() * 30.0f;                        // strongly negative
        a[i] = b[i] = x;
        u[i] = rnd() * 4.0f - 2.0f;
    }
    silu_mul_ref(a, u, N);
    silu_mul_v(b, u, N);
    double mx = 0, mxr = 0; int bad = 0;
    for (int i = 0; i < N; ++i) {
        double d = fabs((double)a[i] - b[i]);
        double r = d / (fabs((double)a[i]) + 1e-6);
        mx = fmax(mx, d); mxr = fmax(mxr, r);
        if (!(r < 1e-4) && fabs(a[i]) > 1e-3) ++bad;
    }
    printf("silu maxabs %.3e maxrel %.3e bad %d\n", mx, mxr, bad);

    double best_ref = 1e30, best_v = 1e30;
    for (int rep = 0; rep < 8; ++rep) {
        memcpy(c, a, 0); // no-op
        memcpy(b, a, 0);
        memcpy(b, b, 0);
        // restore inputs
        for (int i = 0; i < N; ++i) b[i] = a[i] = (i % 2) ? 0.5f : -0.5f;
        double t0 = clock() * 1e3 / CLOCKS_PER_SEC;
        silu_mul_ref(a, u, N);
        double t1 = clock() * 1e3 / CLOCKS_PER_SEC;
        silu_mul_v(b, u, N);
        double t2 = clock() * 1e3 / CLOCKS_PER_SEC;
        if (rep > 1) { best_ref = fmin(best_ref, t1 - t0); best_v = fmin(best_v, t2 - t1); }
    }
    printf("time per 1M: scalar %.2f ms  rvv %.2f ms  speedup %.1fx\n", best_ref, best_v, best_ref / best_v);
    return 0;
}
