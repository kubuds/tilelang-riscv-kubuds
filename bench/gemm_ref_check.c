// m16t4.c - vendor m1/m4 kernel vs an independent float reference on random data
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "spert.hpp"
using namespace spacemit_kernels;

struct P { float * A; uint8_t * qa; uint8_t * B; float * C; int K, N; };

int main() {
    int K = 1024, N = 128, kb = K / 32;
    P p{};
    p.K = K; p.N = N;
    p.A = (float *)aligned_alloc(64, 16 * K * sizeof(float));
    unsigned rng = 7;
    for (int i = 0; i < 16 * K; ++i) { rng = rng * 1664525u + 1013904223u; p.A[i] = (rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
    p.qa = (uint8_t *)aligned_alloc(64, 4 * kb * q8_blk_size(32, true));
    p.B = (uint8_t *)aligned_alloc(64, (size_t)(N / 32) * kb * 576);
    memset(p.B, 0, (size_t)(N / 32) * kb * 576);
    for (int t = 0; t < N / 32; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t * blk = p.B + ((size_t)t * kb + k) * 576;
            _Float16 * scl = (_Float16 *)blk;
            for (int j = 0; j < 32; ++j) scl[j] = (_Float16)(0.002f + 0.001f * (j % 5));
            for (int j = 0; j < 512; ++j) { rng = rng * 1664525u + 1013904223u; blk[64 + j] = (uint8_t)(rng >> 24); }
        }
    p.C = (float *)aligned_alloc(64, (size_t)16 * N * sizeof(float));

    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, P * p) {
        rvv::quantize_a_4row_i8(32, p->A, p->K, p->qa);
        ime2::gemm_kernel_i8i4(32, p->qa, p->B, nullptr, p->C, 4, p->N, p->K / 32, p->N);
    }, &p);
    fut.sync();

    // float reference from the quantized A (4 rows) and dequantized B
    double md = 0, mc = 0;
    for (int r = 0; r < 4; ++r) {
        const float * scl = (const float *)(p.qa + r * q8_blk_size(32, true) * 1);  // per-k block below
        for (int j = 0; j < N; ++j) {
            double acc = 0;
            for (int k = 0; k < kb; ++k) {
                const uint8_t * ab = p.qa + (size_t)k * 152;
                float sa = ((const float *)ab)[r];
                const int8_t * ad = (const int8_t *)(ab + 24) + r * 32;
                const uint8_t * bb = p.B + ((size_t)(j / 32) * kb + k) * 576;
                float sb = (float)((_Float16 *)bb)[j % 32];
                for (int q = 0; q < 32; q += 2) {
                    uint8_t byte = bb[64 + (j % 32) * 16 + q / 2];
                    int lo = (byte & 0xF) - 8, hi = (byte >> 4) - 8;
                    acc += (double)ad[q] * lo + (double)ad[q + 1] * hi;
                }
                acc *= 1.0;  // scale applied per element below
                (void)sa; (void)sb;
            }
            // redo with scales properly
            acc = 0;
            for (int k = 0; k < kb; ++k) {
                const uint8_t * ab = p.qa + (size_t)k * 152;
                float sa = ((const float *)ab)[r];
                const int8_t * ad = (const int8_t *)(ab + 24) + r * 32;
                const uint8_t * bb = p.B + ((size_t)(j / 32) * kb + k) * 576;
                float sb = (float)((_Float16 *)bb)[j % 32];
                int32_t d = 0;
                for (int q = 0; q < 32; q += 2) {
                    uint8_t byte = bb[64 + (j % 32) * 16 + q / 2];
                    d += (int32_t)ad[q] * ((byte & 0xF) - 8) + (int32_t)ad[q + 1] * ((byte >> 4) - 8);
                }
                acc += (double)d * sa * sb;
            }
            double got = p.C[r * N + j];
            md = std::max(md, fabs(got - acc));
            mc = std::max(mc, fabs(acc));
        }
    }
    printf("vendor m4 vs float ref: maxabs %.3e  |ref|max %.3f  rel %.2e\n", md, mc, md / mc);
    return 0;
}
