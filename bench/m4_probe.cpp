// m4_probe.cpp - check ime2 gemm m4 (4 rows at once) against 4x m1 on the same
// quantized A rows, then time both. Must run inside a spert stream: the IME2
// instructions only exist on A100 cores. B is a synthetic repacked Q4_0 buffer.
#include <cstdint>
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "spert.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <algorithm>

using namespace spacemit_kernels;

static double now_ms() {
    timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static unsigned rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

struct P {
    unsigned char * qa[4];
    unsigned char * qa4;
    unsigned char * B;
    float * C1;
    float * C4;
    int N, kb;
};

int main(int argc, char ** argv) {
    int K = argc > 1 ? atoi(argv[1]) : 1024;
    int N = argc > 2 ? atoi(argv[2]) : 2048;
    int reps = argc > 3 ? atoi(argv[3]) : 10;
    int kb = K / 32, nblk = (N + 31) / 32;

    size_t b_bytes = (size_t)nblk * kb * 576;
    unsigned char * B = (unsigned char *)aligned_alloc(64, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            unsigned char * blk = B + ((size_t)t * kb + k) * 576;
            _Float16 * scl = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) scl[n] = (_Float16)(0.002f + 0.0005f * (n % 7));
            for (int i = 64; i < 576; ++i) blk[i] = (unsigned char)((i * 37 + k * 11 + t) & 0xFF);
        }

    float * A = (float *)aligned_alloc(64, (size_t)4 * K * 4);
    for (int m = 0; m < 4; ++m)
        for (int k = 0; k < K; ++k) A[m * K + k] = frand() * (1.0f + 0.1f * m);

    P p{};
    size_t arow = (size_t)kb * q8_blk_size(32, true);
    for (int m = 0; m < 4; ++m) {
        p.qa[m] = (unsigned char *)aligned_alloc(64, arow);
        rvv::quantize_a_row_i8(32, A + m * K, K, p.qa[m]);
    }
    size_t a4row = (size_t)kb * q8_blk_size(32, true) * 4;
    p.qa4 = (unsigned char *)aligned_alloc(64, a4row);
    rvv::quantize_a_4row_i8(32, A, K, p.qa4);
    p.B = B;
    p.C1 = (float *)aligned_alloc(64, (size_t)4 * N * 4);
    p.C4 = (float *)aligned_alloc(64, (size_t)4 * N * 4);
    p.N = N; p.kb = kb;
    memset(p.C1, 0, (size_t)4 * N * 4);
    memset(p.C4, 0, (size_t)4 * N * 4);

    spert::StreamConfig c;
    c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }

    auto run = [&](int which) {  // 0 = 4x m1, 1 = m4
        auto fut = st.launch(
            spert::Grid{4u},
            [](spert::Context * ctx, P * p, int which) {
                const uint32_t ith = ctx->program_id(0);
                int per = (p->N + 3) / 4, n0 = ith * per, n1 = std::min(p->N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)p->kb * 576;
                const unsigned char * b = p->B + (size_t)(n0 / 32) * g;
                if (which == 0) {
                    for (int m = 0; m < 4; ++m)
                        ime2::gemm_kernel_i8i4(32, p->qa[m], b, nullptr,
                                               p->C1 + (size_t)m * p->N + n0, 1,
                                               (size_t)(n1 - n0), p->kb, p->N);
                } else {
                    ime2::gemm_kernel_i8i4(32, p->qa4, b, nullptr,
                                           p->C4 + n0, 4, (size_t)(n1 - n0), p->kb, p->N);
                }
            },
            &p, which);
        return fut.sync();
    };

    run(0);
    run(1);
    double maxd = 0, maxc = 0;
    for (size_t i = 0; i < (size_t)4 * N; ++i) {
        maxd = fmax(maxd, fabs((double)p.C1[i] - p.C4[i]));
        maxc = fmax(maxc, fabs((double)p.C1[i]));
    }
    printf("shape K=%d N=%d  maxabs m1-vs-m4 %.3e  rel %.2e  |C|max %.3f\n",
           K, N, maxd, maxd / (maxc + 1e-9), maxc);

    double t1 = 1e30, t4 = 1e30;
    for (int r = 0; r < reps + 2; ++r) {
        double a0 = now_ms();
        run(0);
        double a1 = now_ms();
        run(1);
        double a2 = now_ms();
        if (r >= 2) { t1 = fmin(t1, a1 - a0); t4 = fmin(t4, a2 - a1); }
    }
    printf("time 4x m1 %.3f ms   1x m4 %.3f ms   speedup %.2fx   B %.2f MB  m4 GB/s %.1f\n",
           t1, t4, t1 / t4, b_bytes / 1e6, b_bytes / (t4 * 1e6));
    return 0;
}
