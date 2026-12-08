// m16_probe.cpp - can the m4 IME2 gemm be reused as a wider token batch by
// keeping each N32 B tile hot while several 4-row A groups run against it?
// Modes: 1 = group-major (one full-N call per 4 tokens, today's engine),
//        2 = tile-major  (per N32 tile, G groups back to back -> B tile in L1),
//        reference = 4x m1 on every group. B is a real-size FFN gate matrix
// (K=1024, N=3072, 1.77 MB) and is flushed from cache between reps.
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
    unsigned char * qa[8];      // one 4-row q8 block per group
    unsigned char * qa1[8][4];  // single-row q8 blocks (m1 reference)
    unsigned char * B;
    float * C;                  // G groups x 4 rows x N
    float * Cref;               // same, from 4x m1
    float * tms;                // per-mode worker time output
    int N, K, kb, G;
};

int main(int argc, char ** argv) {
    int K = argc > 1 ? atoi(argv[1]) : 1024;
    int N = argc > 2 ? atoi(argv[2]) : 3072;
    int G = argc > 3 ? atoi(argv[3]) : 4;
    int reps = argc > 4 ? atoi(argv[4]) : 5;
    int kb = K / 32, nblk = (N + 31) / 32;
    if (G > 8) { printf("G <= 8\n"); return 1; }

    size_t b_bytes = (size_t)nblk * kb * 576;
    unsigned char * B = (unsigned char *)aligned_alloc(64, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            unsigned char * blk = B + ((size_t)t * kb + k) * 576;
            _Float16 * scl = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) scl[n] = (_Float16)(0.002f + 0.0005f * (n % 7));
            for (int i = 64; i < 576; ++i) blk[i] = (unsigned char)((i * 37 + k * 11 + t) & 0xFF);
        }

    size_t cap = 64u << 20;
    char * flush = (char *)aligned_alloc(64, cap);

    float * A = (float *)aligned_alloc(64, (size_t)G * 4 * K * 4);
    for (int g = 0; g < G; ++g)
        for (int m = 0; m < 4; ++m)
            for (int k = 0; k < K; ++k) A[((size_t)g * 4 + m) * K + k] = frand() * (1.0f + 0.1f * m);

    P p{};
    size_t arow = (size_t)kb * q8_blk_size(32, true);
    for (int g = 0; g < G; ++g) {
        p.qa[g] = (unsigned char *)aligned_alloc(64, arow * 4);
        rvv::quantize_a_4row_i8(32, A + (size_t)g * 4 * K, K, p.qa[g]);
        for (int m = 0; m < 4; ++m) {
            p.qa1[g][m] = (unsigned char *)aligned_alloc(64, arow);
            rvv::quantize_a_row_i8(32, A + ((size_t)g * 4 + m) * K, K, p.qa1[g][m]);
        }
    }
    p.B = B;
    p.C = (float *)aligned_alloc(64, (size_t)G * 4 * N * 4);
    p.Cref = (float *)aligned_alloc(64, (size_t)G * 4 * N * 4);
    p.tms = (float *)aligned_alloc(64, 64 * 4);
    p.N = N; p.K = K; p.kb = kb; p.G = G;
    memset(p.C, 0, (size_t)G * 4 * N * 4);
    memset(p.Cref, 0, (size_t)G * 4 * N * 4);

    spert::StreamConfig c;
    c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }

    // mode 0: 4x m1 reference per group; 1: group-major m4; 2: tile-major m4
    auto run = [&](int mode) {
        auto fut = st.launch(
            spert::Grid{4u},
            [](spert::Context * ctx, P * p, int mode) {
                const uint32_t ith = ctx->program_id(0);
                int per = (p->N + 3) / 4, n0 = ith * per, n1 = std::min(p->N, n0 + per);
                if (n0 >= n1) return;
                double t0 = now_ms();
                for (int g = 0; g < p->G; ++g) {
                    const uint8_t * ba = p->B + (size_t)(n0 / 32) * p->kb * 576;
                    float * cg = p->C + ((size_t)g * 4) * p->N + n0;
                    int nw = n1 - n0;
                    if (mode == 0) {
                        for (int m = 0; m < 4; ++m)
                            ime2::gemm_kernel_i8i4(32, p->qa[g] + (size_t)m * p->kb * q8_blk_size(32, true), ba, nullptr,
                                                   cg + (size_t)m * p->N, 1, (size_t)nw, p->kb, p->N);
                    } else if (mode == 1) {
                        ime2::gemm_kernel_i8i4(32, p->qa[g], ba, nullptr, cg, 4, (size_t)nw, p->kb, p->N);
                    } else {
                        for (int t = 0; t < nw; t += 32) {
                            int tw = std::min(32, nw - t);
                            for (int gg = 0; gg < p->G; ++gg) {
                                const uint8_t * bt = p->B + (size_t)((n0 + t) / 32) * p->kb * 576;
                                float * ct = p->C + ((size_t)gg * 4) * p->N + n0 + t;
                                ime2::gemm_kernel_i8i4(32, p->qa[gg], bt, nullptr, ct, 4, (size_t)tw, p->kb, p->N);
                            }
                        }
                    }
                }
                if (ith == 0) p->tms[mode] = (float)(now_ms() - t0);
            },
            &p, mode);
        return fut.sync();
    };

    auto runref = [&]() {
        auto fut = st.launch(
            spert::Grid{4u},
            [](spert::Context * ctx, P * p) {
                const uint32_t ith = ctx->program_id(0);
                int per = (p->N + 3) / 4, n0 = ith * per, n1 = std::min(p->N, n0 + per);
                if (n0 >= n1) return;
                double t0 = now_ms();
                for (int g = 0; g < p->G; ++g) {
                    const uint8_t * ba = p->B + (size_t)(n0 / 32) * p->kb * 576;
                    for (int m = 0; m < 4; ++m)
                        ime2::gemm_kernel_i8i4(32, p->qa1[g][m], ba, nullptr,
                                               p->Cref + ((size_t)g * 4 + m) * p->N + n0, 1,
                                               (size_t)(n1 - n0), p->kb, p->N);
                }
                if (ith == 0) p->tms[3] = (float)(now_ms() - t0);
            },
            &p);
        return fut.sync();
    };

    auto cmp = [&]() {
        double d = 0;
        for (size_t i = 0; i < (size_t)G * 4 * N; ++i) d = fmax(d, fabs((double)p.Cref[i] - p.C[i]));
        return d;
    };
    runref();
    memset(p.C, 0, (size_t)G * 4 * N * 4); run(1); double md1 = cmp();
    memset(p.C, 0, (size_t)G * 4 * N * 4); run(2); double md2 = cmp();
    double mc = 0;
    for (size_t i = 0; i < (size_t)G * 4 * N; ++i) mc = fmax(mc, fabs((double)p.Cref[i]));
    printf("K=%d N=%d G=%d  maxabs vs 4xm1: group-major %.2e  tile-major %.2e  |C|max %.2f\n",
           K, N, G, md1, md2, mc);

    double best[3] = {1e30, 1e30, 1e30};
    for (int r = 0; r < reps + 1; ++r) {
        for (int mode = 0; mode < 3; ++mode) {
            memset(flush, 0x5a, cap);           // evict B from L2/L3
            p.tms[mode] = 0;
            if (mode == 0) runref(); else run(mode);
            if (r > 0) best[mode] = std::min(best[mode], (double)p.tms[mode == 0 ? 3 : mode]);
        }
    }
    printf("B %.2f MB  per-layer (G x 4 tokens): m1 %.3f ms  group-major-m4 %.3f  tile-major-m4 %.3f\n",
           b_bytes / 1e6, best[0], best[1], best[2]);
    printf("effective GB/s (B read once): %.1f / %.1f / %.1f\n",
           b_bytes / (best[0] * 1e6), b_bytes / (best[1] * 1e6), b_bytes / (best[2] * 1e6));
    printf("per 4-token group: %.3f / %.3f / %.3f ms\n", best[0] / G, best[1] / G, best[2] / G);
    return 0;
}
