// w83_acc_probe.cpp - wave 83: verify that a K-split down GEMM using
// m16_gemm_x + m16_gemm_x_acc (f32 C loaded into v16..v31 by VLD16) is bitwise
// equal to one full-K m16_gemm_x call, for both the in-kernel XOR B path and
// the pre-XOR B path, and that bkstride indexing hits the same weight tiles as
// a contiguous layout.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <riscv_vector.h>
#include "ggml.h"
#include "ime_kernels.h"
#include "spert.hpp"

namespace w83 {
enum { FF = 1024, HID = 512 };
#include "prefill_m16.h"
}

static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

struct P {
    const uint8_t *B, *Bx;
    float *A;
    uint8_t *a16;
    float *Cf, *Cs;
    int K, N;
};

int main(int argc, char **argv) {
    using namespace w83;
    const int K = argc > 1 ? atoi(argv[1]) : 1024;
    const int N = argc > 2 ? atoi(argv[2]) : 256;
    const int kb = K / 32, nblk = N / 32;
    m16_init_consts();
    size_t b_bytes = (size_t)nblk * kb * 576;
    uint8_t *B = (uint8_t *)aligned_alloc(64, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t *blk = B + ((size_t)t * kb + k) * 576;
            _Float16 *scl = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) scl[n] = (_Float16)(0.002f + 0.0005f * (n % 7));
            for (int i = 64; i < 576; ++i) blk[i] = (uint8_t)((i * 37 + k * 11 + t) & 0xFF);
        }
    uint8_t *Bx = (uint8_t *)aligned_alloc(64, b_bytes);
    memcpy(Bx, B, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t *blk = Bx + ((size_t)t * kb + k) * 576;
            for (int i = 64; i < 576; ++i) blk[i] ^= 0x88;
        }
    float *A = (float *)aligned_alloc(64, (size_t)16 * K * 4);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) A[(size_t)r * K + k] = frand() * (1.0f + 0.1f * r);
    uint8_t *a16 = (uint8_t *)aligned_alloc(64, (size_t)(K / 128) * 2304);
    float *Cf = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    float *Cs = (float *)aligned_alloc(64, (size_t)16 * N * 4);
    memset(Cf, 0, (size_t)16 * N * 4);
    memset(Cs, 0, (size_t)16 * N * 4);
    P p{B, Bx, A, a16, Cf, Cs, K, N};

    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto run_arm = [&](int arm) {
        auto fut = st.launch(spert::Grid{4u},
            [](spert::Context *ctx, P *p, int arm) {
                if (ctx->program_id(0) != 0) return;
                const int K1 = p->K / 2;
                const size_t kb1 = (size_t)(K1 / 32);
                const size_t kbt = (size_t)(p->K / 32);
                const uint8_t *b = arm == 0 ? p->B : p->Bx;
                const bool nox = arm != 0;
                m16_qpack128(p->A, p->K, p->a16);
                m16_gemm_x(p->a16, b, p->Cf, (size_t)p->N, kbt, (size_t)p->N, nox);
                m16_gemm_x(p->a16, b, p->Cs, (size_t)p->N, kb1, (size_t)p->N, nox, kbt);
                m16_gemm_x_acc(p->a16 + (size_t)(K1 / 128) * 2304, b + kb1 * 576, p->Cs,
                               (size_t)p->N, kb1, (size_t)p->N, nox, kbt);
                ctx->sync();
            }, &p, arm);
        if (!fut.valid()) return -1;
        fut.sync();
        return 0;
    };
    const int arm = argc > 3 ? atoi(argv[3]) : 0;
    memset(Cf, 0, (size_t)16 * N * 4);
    memset(Cs, 0, (size_t)16 * N * 4);
    int rc = run_arm(arm);
    int eq = memcmp(Cf, Cs, (size_t)16 * N * 4) == 0;
    float md = 0;
    for (int i = 0; i < 16 * N; ++i) md = std::max(md, fabsf(Cf[i] - Cs[i]));
    printf("K=%d N=%d %s: %s maxdiff %.3e C0 %.5f %.5f rc %d\n",
           K, N, arm == 0 ? "in-kernel-XOR" : "pre-XOR      ", eq ? "BITWISE" : "DIFF",
           md, Cf[0], Cs[0], rc);
    return (eq && rc == 0) ? 0 : 2;
}
