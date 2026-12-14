// wave 44: isolated m16_gemm_x (f32 C) vs m16_gemm_x16 (f16 C) timing on the
// dense gate/up shapes. Built and run in /work/mahiru/tl-campaign/work/w44:
//   g++ -O3 -ffast-math -fPIC -march=rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb_xsmtvdotii \
//       -I/work/mahiru/tools/spine-runtime.riscv64.0.6.3/include bench/w44_gemm.cpp \
//       -L.../lib -lspert -Wl,-rpath,... -o w44_gemm
//   tlrun.sh ./w44_gemm 5
#include <riscv_vector.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <algorithm>
#include "spert.hpp"
enum { FF = 12288 };
#include "../riscv/prefill_m16.h"

static double w44_now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }
static unsigned rng = 987654321u;
static float frand() { rng = rng*1664525u + 1013904223u; return (rng>>8)*(1.0f/16777216.0f)*2.0f - 1.0f; }

struct P {
    uint8_t * a16;
    uint8_t * B;
    float * C32;
    _Float16 * C16;
    double * ms;   // [shape][kernel]
    int K, N;
    int reps;
};

static void run_shape(int K, int N, int reps, double * out /* 2: x, x16 */) {
    const int kb = K/32, nblk = N/32;
    uint8_t * A = (uint8_t *)aligned_alloc(64, ((size_t)(FF/128)*2304 + 63) & ~(size_t)63);
    uint8_t * B = (uint8_t *)aligned_alloc(64, ((size_t)nblk*kb*576 + 63) & ~(size_t)63);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t * blk = B + ((size_t)t*kb + k)*576;
            _Float16 * sc = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) sc[n] = (_Float16)(0.002f + 0.0005f*(n%7));
            for (int i = 64; i < 576; ++i) blk[i] = (uint8_t)((i*37 + k*11 + t) & 0xFF);
        }
    static float Ar[16 * 4096] __attribute__((aligned(64)));
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) Ar[r*K + k] = frand() * (1.0f + 0.1f*r);
    m16_init_consts();
    m16_qpack128(Ar, K, A);
    float * C32 = (float *)aligned_alloc(64, (size_t)16*N*4);
    _Float16 * C16 = (_Float16 *)aligned_alloc(64, (size_t)16*N*2);
    memset(C32, 0, (size_t)16*N*4); memset(C16, 0, (size_t)16*N*2);

    P p{A, B, C32, C16, out, K, N, reps};
    spert::StreamConfig c; c.n_cores = 4; spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); exit(1); }
    auto fut = st.launch(spert::Grid{4u},
        [](spert::Context * ctx, P * p) {
            if (ctx->program_id(0) != 0) return;
            // correctness pass
            m16_gemm_x(p->a16, p->B, p->C32, p->N, p->K/32, p->N, false);
            m16_gemm_x16(p->a16, p->B, p->C16, p->N, p->K/32, p->N, false);
            double t0 = w44_now();
            for (int r = 0; r < p->reps; ++r)
                m16_gemm_x(p->a16, p->B, p->C32, p->N, p->K/32, p->N, false);
            p->ms[0] = (w44_now() - t0)/p->reps;
            t0 = w44_now();
            for (int r = 0; r < p->reps; ++r)
                m16_gemm_x16(p->a16, p->B, p->C16, p->N, p->K/32, p->N, false);
            p->ms[1] = (w44_now() - t0)/p->reps;
        }, &p);
    fut.sync();
    double md = 0, mx = 0;
    int diffn = 0;
    for (size_t i = 0; i < (size_t)16*N; ++i) {
        double a = p.C32[i], b = (double)p.C16[i];
        double d = fabs(a-b); if (d > md) md = d; if (fabs(a) > mx) mx = fabs(a); if (d > 0) ++diffn;
    }
    printf("K=%d N=%d  x %.2f ms  x16 %.2f ms  ratio %.3f  maxdiff %.3e rel %.2e nz %d\n",
           K, N, out[0], out[1], out[1]/out[0], md, md/(mx+1e-12), diffn);
    free(A); free(B); free(C32); free(C16);
}

int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 5;
    int shapes[][2] = {{1024,3072},{2048,3072},{1024,6144},{2048,6144},{2048,9728},{2048,11008},{3072,8192},{4096,12288}};
    static double ms[2];
    for (int i = 0; i < 8; ++i) run_shape(shapes[i][0], shapes[i][1], reps, ms);
    return 0;
}
