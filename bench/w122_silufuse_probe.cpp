// wave 122: X100 FFN stage E+F (silu(g)*u -> a8 quantize) fusion probe.
// Old: silu_mul_row_f16 writes the whole FF row into the per-thread g_S
// scratch (12 KB for FF=3072), then a8_set_row reads it twice (absmax +
// quantize) -> ~13 MB of extra L2/DDR traffic per layer at x=16.
// New: per BK=256 block, silu into a 1 KB L1-resident buf, absmax and
// quantize straight into the A8 layout.  Same per-element arithmetic.
#include "riscv/x100_ffn.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <sched.h>
using namespace x100ffn;

static uint8_t *A_old, *A_new;
static _Float16 *G, *U;
static float *S;
static int FF, XB, REPS;
static pthread_barrier_t bar;
static double t_old, t_new;
static int nbad;

static void silu_a8_row_f16(uint8_t * A8, int K, int row,
                            const _Float16 * g, const _Float16 * u) {
    const int nb = K / BK;
    const int r8 = row % 8, rg = r8 / 4, rl = r8 % 4;
    const float INV127 = 1.0f / 127.0f;
    float buf[BK] __attribute__((aligned(64)));
    for (int blk = 0; blk < nb; ++blk) {
        const _Float16 * gp = g + (size_t)blk * BK;
        const _Float16 * up = u + (size_t)blk * BK;
        int j = 0;
        while (j < BK) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t)(BK - j));
            const float NL2E = -1.4426950408889634f;
            const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
            vfloat16m2_t gh = __riscv_vle16_v_f16m2(gp + j, vl);
            vfloat16m2_t uh = __riscv_vle16_v_f16m2(up + j, vl);
            vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(gh, vl);
            vfloat32m4_t uu = __riscv_vfwcvt_f_f_v_f32m4(uh, vl);
            vfloat32m4_t z = __riscv_vfmul_vf_f32m4(x, NL2E, vl);
            z = __riscv_vfmax_vf_f32m4(z, -115.4156f, vl);
            z = __riscv_vfmin_vf_f32m4(z, 115.4156f, vl);
            vint32m4_t ni = __riscv_vfcvt_x_f_v_i32m4(z, vl);
            vfloat32m4_t f = __riscv_vfsub_vv_f32m4(z, __riscv_vfcvt_f_x_v_f32m4(ni, vl), vl);
            vfloat32m4_t p = __riscv_vfmul_vf_f32m4(f, EC0, vl);
            p = __riscv_vfadd_vf_f32m4(p, EC1, vl);
            p = __riscv_vfmul_vv_f32m4(p, f, vl);
            p = __riscv_vfadd_vf_f32m4(p, EC2, vl);
            p = __riscv_vfmul_vv_f32m4(p, f, vl);
            p = __riscv_vfadd_vf_f32m4(p, 1.0f, vl);
            vint32m4_t eb = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(ni, 127, vl), 23, vl);
            vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(eb), vl);
            vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
            vfloat32m4_t sig = __riscv_vfrec7_v_f32m4(den, vl);
            sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
            sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
            vfloat32m4_t r = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl);
            __riscv_vse32_v_f32m4(buf + j, r, vl);
            j += (int)vl;
        }
        uint8_t * base = A8 + (((size_t)(row / 8) * nb) + blk) * BLK_BYTES;
        float * sc = (float *)(base + (size_t)K16B * 128);
        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)BK);
        vfloat32m4_t vmx = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        int k = 0;
        while (k < BK) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t)(BK - k));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(buf + k, vl);
            vmx = __riscv_vfmax_vv_f32m4(vmx, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int)vl;
        }
        const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m4_f32m1(vmx, vz, vlmax);
        const float mx = __riscv_vfmv_f_s_f32m1_f32(vred);
        float d = mx * INV127;
        const float invd = (d < 1e-30f) ? 1e30f : (127.0f / mx);
        if (d < 1e-30f) d = 1e-30f;
        sc[r8] = d;
        k = 0;
        while (k < BK) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t)(BK - k < 32 ? BK - k : 32));
            vfloat32m4_t xv = __riscv_vle32_v_f32m4(buf + k, vl);
            vfloat32m4_t qv = __riscv_vfmul_vf_f32m4(xv, invd, vl);
            vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(qv, vl);
            qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
            qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
            vint16m2_t hi = __riscv_vncvt_x_x_w_i16m2(qi, vl);
            vint8m1_t bi = __riscv_vncvt_x_x_w_i8m1(hi, vl);
            const int c = k / 16;
            int8_t * p0 = (int8_t *)(base + (size_t)c * 128 + (size_t)(rg * 2) * 32 + rl * 8);
            int8_t * p1 = (int8_t *)(base + (size_t)c * 128 + (size_t)(rg * 2 + 1) * 32 + rl * 8);
            int8_t * p2 = (int8_t *)(base + (size_t)(c + 1) * 128 + (size_t)(rg * 2) * 32 + rl * 8);
            int8_t * p3 = (int8_t *)(base + (size_t)(c + 1) * 128 + (size_t)(rg * 2 + 1) * 32 + rl * 8);
            const size_t vl32 = __riscv_vsetvl_e8m1((size_t)32);
            __riscv_vse8_v_i8m1(p0, bi, 8);
            vint8m1_t b1 = __riscv_vslidedown_vx_i8m1(bi, 8, vl32);
            __riscv_vse8_v_i8m1(p1, b1, 8);
            vint8m1_t b2 = __riscv_vslidedown_vx_i8m1(bi, 16, vl32);
            __riscv_vse8_v_i8m1(p2, b2, 8);
            vint8m1_t b3 = __riscv_vslidedown_vx_i8m1(bi, 24, vl32);
            __riscv_vse8_v_i8m1(p3, b3, 8);
            k += 32;
        }
    }
}

struct TA { int tid; double old_ms, new_ms; };
static void *th(void *v) {
    TA *a = (TA *)v;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    const int nrows = XB * 16;
    pthread_barrier_wait(&bar);
    double t0 = now_ms();
    for (int rep = 0; rep < REPS; ++rep)
        for (int rbi = a->tid; rbi < nrows; rbi += NW) {
            const int b = rbi >> 4, r = rbi & 15;
            const size_t off = (size_t)b * (16 * FF) + (size_t)r * FF;
            float *sr = S + (size_t)a->tid * FF;
            silu_mul_row_f16(G + off, U + off, sr, FF);
            a8_set_row(A_old + (size_t)b * D_A8STRIDE, FF, r, sr, 1);
        }
    double t1 = now_ms();
    for (int rep = 0; rep < REPS; ++rep)
        for (int rbi = a->tid; rbi < nrows; rbi += NW) {
            const int b = rbi >> 4, r = rbi & 15;
            const size_t off = (size_t)b * (16 * FF) + (size_t)r * FF;
            silu_a8_row_f16(A_new + (size_t)b * D_A8STRIDE, FF, r, G + off, U + off);
        }
    double t2 = now_ms();
    a->old_ms = t1 - t0; a->new_ms = t2 - t1;
    return nullptr;
}

static void run_shape(int ff, int xb, int reps) {
    FF = ff; XB = xb; REPS = reps;
    x100_set_dims(1024, 16, 8, ff, 28);
    const size_t nrows = (size_t)xb * 16;
    const size_t ystride = (size_t)16 * ff;
    G = (_Float16 *)aligned_alloc(64, nrows * ff * sizeof(_Float16));
    U = (_Float16 *)aligned_alloc(64, nrows * ff * sizeof(_Float16));
    A_old = (uint8_t *)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    A_new = (uint8_t *)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    S = (float *)aligned_alloc(64, (size_t)NW * ff * sizeof(float));
    uint32_t rng = 12345;
    for (size_t i = 0; i < nrows * ff; ++i) {
        rng = rng * 1664525u + 1013904223u;
        float v = ((int32_t)(rng >> 8) / 8388608.0f - 1.0f) * 6.0f;
        G[i] = (_Float16)v;
        rng = rng * 1664525u + 1013904223u;
        float vu = ((int32_t)(rng >> 8) / 8388608.0f) * 4.0f;
        U[i] = (_Float16)vu;
    }
    // zero rows in block 1 rows 3 and 9 to hit the d < 1e-30 branch
    if (xb > 1) {
        memset(G + (1 * 16 + 3) * ff, 0, ff * sizeof(_Float16));
        memset(U + (1 * 16 + 3) * ff, 0, ff * sizeof(_Float16));
        memset(G + (1 * 16 + 9) * ff, 0, ff * sizeof(_Float16));
        memset(U + (1 * 16 + 9) * ff, 0, ff * sizeof(_Float16));
    }
    memset(A_old, 0xA5, (size_t)XMAX * D_A8STRIDE);
    memset(A_new, 0xA5, (size_t)XMAX * D_A8STRIDE);
    pthread_barrier_init(&bar, nullptr, NW);
    pthread_t ths[NW]; TA ta[NW];
    // correctness pass (one layer)
    REPS = 1;
    for (int i = 0; i < NW; ++i) { ta[i].tid = i; pthread_create(&ths[i], nullptr, th, &ta[i]); }
    for (int i = 0; i < NW; ++i) pthread_join(ths[i], nullptr);
    int bad = 0, bscale = 0;
    const size_t abytes = (size_t)xb * D_A8STRIDE;
    for (size_t i = 0; i < abytes; ++i) if (A_old[i] != A_new[i]) bad++;
    // timed passes: alternate 3 rounds old/new? thread function times both in one run
    REPS = reps;
    double olds = 0, news = 0;
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < NW; ++i) { ta[i].tid = i; pthread_create(&ths[i], nullptr, th, &ta[i]); }
        double om = 0, nm = 0;
        for (int i = 0; i < NW; ++i) { pthread_join(ths[i], nullptr); if (ta[i].old_ms > om) om = ta[i].old_ms; if (ta[i].new_ms > nm) nm = ta[i].new_ms; }
        olds += om; news += nm;
    }
    printf("shape ff=%d xb=%d rows=%zu: bytes=%zu diff_bytes=%d | old %.1f us/layer new %.1f us/layer (3 rounds avg, max-thread) speedup %.2fx\n",
           ff, xb, nrows, abytes, bad, olds / 3 * 1000 / reps, news / 3 * 1000 / reps, olds / news);
    pthread_barrier_destroy(&bar);
    free(G); free(U); free(A_old); free(A_new); free(S);
}

int main() {
    run_shape(3072, 16, 40);   // qwen06 x=16
    run_shape(8960, 16, 20);   // ds1b x=16
    run_shape(9728, 8, 20);    // qwen4 x=8
    return 0;
}
