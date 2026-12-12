// w30_normq.cpp - A100 worker probe: is the block-mode prefill's residual +
// rmsnorm + A16-pack staging round trip worth fusing?
//
// Old (engine today, three passes over a 16xK block):
//   1. residual add  xb += o4
//   2. rmsnorm_v     xb -> xs (f32 staging)
//   3. m16_qpack128  xs -> A16
// New (one walk): residual + rms scale + per-128-group scale/quantize straight
// into the A16 layout, no xs round trip.  Same ops, so A16 and xb must match
// bitwise; the probe checks memcmp and times both arms.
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

// Fused residual (optional) + rmsnorm + A16 pack.  m rows are live; the rest
// are packed as zeros with scale 1.0 exactly like the engine's memset path.
static void resid_rmsnorm_qpack16(float * x, const float * resid, int m, int K,
                                  const float * w, uint8_t * out) {
    float r[16];
    for (int row = 0; row < m; ++row) {
        float * xr = x + (size_t)row * K;
        if (resid) {
            const float * o = resid + (size_t)row * K;
            int i = 0;
            while (i < K) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(K - i));
                vfloat32m4_t v = __riscv_vle32_v_f32m4(xr + i, vl);
                v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(o + i, vl), vl);
                __riscv_vse32_v_f32m4(xr + i, v, vl);
                i += (int)vl;
            }
        }
        vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
        int i = 0;
        while (i < K) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(K - i));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(xr + i, vl);
            red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
            i += (int)vl;
        }
        r[row] = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)K + 1e-6f);
    }
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float y[128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int row = 0; row < 16; ++row) {
            if (row < m) {
                const float * xr = x + (size_t)row * K + (size_t)gi * 128;
                const float * wr = w + (size_t)gi * 128;
                int i = 0;
                while (i < 128) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(128 - i));
                    vfloat32m4_t v = __riscv_vle32_v_f32m4(xr + i, vl);
                    v = __riscv_vfmul_vf_f32m4(v, r[row], vl);
                    v = __riscv_vfmul_vv_f32m4(v, __riscv_vle32_v_f32m4(wr + i, vl), vl);
                    __riscv_vse32_v_f32m4(y + i, v, vl);
                    i += (int)vl;
                }
                float mx = m16_absmax128(y);
                _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
                if ((float)h <= 0.f) h = (_Float16)1.0f;
                sc[row] = (float)h;
                m16_quant128(y, (float)h, tmp + row * 128);
            } else {
                memset(tmp + row * 128, 0, 128);
                sc[row] = 1.0f;
            }
        }
        m16_qpack_group(tmp, sc, gb);
    }
}

static void old_path(float * xb, const float * o4, int m, int K, const float * w,
                     float * xs, uint8_t * out) {
    if (o4)
        for (int mi = 0; mi < m; ++mi)
            for (int j = 0; j < K; ++j) xb[(size_t)mi * K + j] += o4[(size_t)mi * K + j];
    for (int mi = 0; mi < 16; ++mi) {
        if (mi < m) rmsnorm_v(xb + (size_t)mi * K, w, xs + (size_t)mi * K, K, 1e-6f);
        else memset(xs + (size_t)mi * K, 0, K * sizeof(float));
    }
    m16_qpack128(xs, K, out);
}

struct R {
    float *xb, *xb0, *o4, *w, *xs, *xbo;
    uint8_t *a_old, *a_new;
    double ta[4], tb[4];   // [0]=m16 resid [1]=m16 noresid [2]=m8 resid [3]=m8 noresid
    int md16r, md16n, md8r, md8n; float md_xb;
    int K, reps;
};

int main(int argc, char ** argv) {
    const int K = argc > 1 ? atoi(argv[1]) : HID;
    const int reps = argc > 2 ? atoi(argv[2]) : 30;
    const size_t ne = (size_t)16 * K;
    R r{};
    r.xb = (float *)aligned_alloc(64, ne * 4);
    r.xb0 = (float *)aligned_alloc(64, ne * 4);
    r.o4 = (float *)aligned_alloc(64, ne * 4);
    r.w = (float *)aligned_alloc(64, (size_t)K * 4);
    r.xs = (float *)aligned_alloc(64, ne * 4);
    r.xbo = (float *)aligned_alloc(64, ne * 4);
    r.a_old = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
    r.a_new = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
    unsigned s = 11;
    for (size_t i = 0; i < ne; ++i) { r.xb0[i] = frand2(s) * 0.25f; r.o4[i] = frand2(s) * 0.25f; }
    for (int i = 0; i < K; ++i) r.w[i] = 0.5f + 0.5f * fabsf(frand2(s) * 0.1f);
    r.K = K; r.reps = reps;
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, R * p) {
        const int K = p->K;
        const size_t ne = (size_t)16 * K;
        for (int mi8 = 0; mi8 < 2; ++mi8) {
            const int m = mi8 ? 8 : 16;
            const int slot = mi8 * 2;
            for (int rep = 0; rep < p->reps; ++rep) {
                memcpy(p->xb, p->xb0, ne * 4);
                double a = now_ms();
                old_path(p->xb, p->o4, m, K, p->w, p->xs, p->a_old);
                p->ta[slot] += now_ms() - a;
            }
            for (int rep = 0; rep < p->reps; ++rep) {
                memcpy(p->xb, p->xb0, ne * 4);
                double a = now_ms();
                resid_rmsnorm_qpack16(p->xb, p->o4, m, K, p->w, p->a_new);
                p->tb[slot] += now_ms() - a;
            }
            for (int rep = 0; rep < p->reps; ++rep) {
                memcpy(p->xb, p->xb0, ne * 4);
                double a = now_ms();
                old_path(p->xb, nullptr, m, K, p->w, p->xs, p->a_old);
                p->ta[slot + 1] += now_ms() - a;
            }
            for (int rep = 0; rep < p->reps; ++rep) {
                memcpy(p->xb, p->xb0, ne * 4);
                double a = now_ms();
                resid_rmsnorm_qpack16(p->xb, nullptr, m, K, p->w, p->a_new);
                p->tb[slot + 1] += now_ms() - a;
            }
        }
        // bitwise: A16 and xb, m=16
        memcpy(p->xb, p->xb0, ne * 4);
        old_path(p->xb, p->o4, 16, K, p->w, p->xs, p->a_old);
        memcpy(p->xbo, p->xb, ne * 4);
        memcpy(p->xb, p->xb0, ne * 4);
        resid_rmsnorm_qpack16(p->xb, p->o4, 16, K, p->w, p->a_new);
        p->md16r = memcmp(p->a_old, p->a_new, (size_t)(K / 128) * 2304);
        p->md_xb = 0.f;
        for (size_t i = 0; i < ne; ++i) {
            float d = fabsf(p->xb[i] - p->xbo[i]);
            if (d > p->md_xb) p->md_xb = d;
        }
        // bitwise: A16, m=16 no-residual
        memcpy(p->xb, p->xb0, ne * 4);
        old_path(p->xb, nullptr, 16, K, p->w, p->xs, p->a_old);
        memcpy(p->xb, p->xb0, ne * 4);
        resid_rmsnorm_qpack16(p->xb, nullptr, 16, K, p->w, p->a_new);
        p->md16n = memcmp(p->a_old, p->a_new, (size_t)(K / 128) * 2304);
        // bitwise: A16, m=8 both arms
        memcpy(p->xb, p->xb0, ne * 4);
        old_path(p->xb, p->o4, 8, K, p->w, p->xs, p->a_old);
        memcpy(p->xb, p->xb0, ne * 4);
        resid_rmsnorm_qpack16(p->xb, p->o4, 8, K, p->w, p->a_new);
        p->md8r = memcmp(p->a_old, p->a_new, (size_t)(K / 128) * 2304);
        memcpy(p->xb, p->xb0, ne * 4);
        old_path(p->xb, nullptr, 8, K, p->w, p->xs, p->a_old);
        memcpy(p->xb, p->xb0, ne * 4);
        resid_rmsnorm_qpack16(p->xb, nullptr, 8, K, p->w, p->a_new);
        p->md8n = memcmp(p->a_old, p->a_new, (size_t)(K / 128) * 2304);
        ctx->sync();
    }, &r);
    fut.sync();
    printf("K=%d reps=%d\n", K, reps);
    const char * nm[4] = {"m16+resid", "m16+nore", "m8+resid", "m8+nore"};
    for (int i = 0; i < 4; ++i)
        printf("  %-10s old %8.3f ms  new %8.3f ms  ratio %.3f\n", nm[i],
               r.ta[i] / reps, r.tb[i] / reps, r.ta[i] / r.tb[i]);
    printf("  A16 memcmp m16r %d m16n %d m8r %d m8n %d   xb_memcmp %s\n",
           r.md16r, r.md16n, r.md8r, r.md8n, r.md_xb == 0.f ? "equal" : "DIFF");
    return 0;
}
