// wave 95: synthetic probe for the X100 FFN helper team GEMM (riscv/x100_ffn.h).
// Build (on K3): g++ -O3 -ffast-math -fopenmp -pthread
//   -march=rv64gcv_zfh_xsmtvdotii -I<repo> bench/w95_x100_team_probe.cpp -o w95_probe
// Usage: w95_probe <N> <K> <xb> <P> <reps>   (N=3072 K=1024 xb=8 P=16: ~865 GFLOPS
// on 7 X100 threads; strided nt handoff was 441 GFLOPS before the contiguous
// panel loop).
#include "riscv/x100_ffn.h"
#include <cstdio>
using namespace x100ffn;
static int8_t* pA; static int8_t* pB; static float* pY; static pthread_barrier_t pb;
static int gP, gN, gK, gxb, greps;
struct TA { int tid; double ms; };
static void gemm_panel(const uint8_t* A8, const uint8_t* B8, int N, int K, float* Y, int tid, int xb, int P) {
    const int nb = K / BK, ntl = N / 8;
    const size_t tile_bytes = (size_t)nb * BLK_BYTES;
    const int nt0 = (ntl * tid) / NW, nt1 = (ntl * (tid + 1)) / NW;
    for (int p = nt0; p < nt1; p += P) {
        const int pe = (p + P < nt1) ? p + P : nt1;
        for (int b = 0; b < xb; ++b) {
            const uint8_t* ab = A8 + (size_t)b * D_A8STRIDE;
            float* yb = Y + (size_t)b * D_YSTRIDE;
            for (int nt = p; nt < pe; ++nt) {
                const uint8_t* bn = B8 + (size_t)nt * tile_bytes;
                for (int rg = 0; rg < 2; ++rg)
                    x100_gemm_m8n8_i8_blk((const int8_t*)(ab + (size_t)rg * tile_bytes),
                                          (const int8_t*)bn, yb + (size_t)(rg * 8) * N + nt * 8, N, K16B, nb);
            }
        }
    }
}
static void* th(void* v) {
    TA* a = (TA*)v;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    pthread_barrier_wait(&pb);
    double t0 = now_ms();
    for (int r = 0; r < greps; ++r)
        gemm_panel((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY, a->tid, gxb, gP);
    a->ms = now_ms() - t0;
    return nullptr;
}
int main(int argc, char** argv) {
    gN = atoi(argv[1]); gK = atoi(argv[2]); gxb = atoi(argv[3]); gP = atoi(argv[4]); greps = atoi(argv[5]);
    size_t nb = gK / BK, ntl = gN / 8, bsz = ntl * nb * BLK_BYTES;
    pA = (int8_t*)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    pB = (int8_t*)aligned_alloc(64, bsz);
    pY = (float*)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    uint32_t rng = 12345;
    for (size_t i = 0; i < (size_t)XMAX * D_A8STRIDE; ++i) { rng = rng*1664525u+1013904223u; pA[i] = (int8_t)((int)((rng>>8)%255)-127); }
    for (size_t i = 0; i < bsz; ++i) { rng = rng*1664525u+1013904223u; pB[i] = (int8_t)((int)((rng>>8)%255)-127); }
    for (size_t t = 0; t < ntl; ++t) for (size_t blk = 0; blk < nb; ++blk) {
        float* sc = (float*)(pB + (t*nb+blk)*BLK_BYTES + (size_t)K16B*128);
        for (int j = 0; j < 8; ++j) sc[j] = 0.004f;
    }
    for (int b = 0; b < XMAX; ++b) {
        uint8_t* ab = (uint8_t*)pA + (size_t)b * D_A8STRIDE;
        for (int t = 0; t < 2; ++t) for (size_t blk = 0; blk < nb; ++blk) {
            float* sc = (float*)(ab + ((size_t)t*nb+blk)*BLK_BYTES + (size_t)K16B*128);
            for (int j = 0; j < 8; ++j) sc[j] = 0.002f;
        }
    }
    pthread_barrier_init(&pb, nullptr, NW);
    for (int trial = 0; trial < 2; ++trial) {
        pthread_t ths[NW]; TA a[NW];
        for (int t = 0; t < NW; ++t) { a[t] = {t, 0}; pthread_create(&ths[t], nullptr, th, &a[t]); }
        double mx = 0;
        for (int t = 0; t < NW; ++t) { pthread_join(ths[t], nullptr); if (a[t].ms > mx) mx = a[t].ms; }
        if (trial) {
            double fl = (double)greps * gxb * 16.0 * gN * gK * 2.0;
            printf("N=%d K=%d xb=%d P=%d: %.2f ms/round  %.1f GFLOPS\n", gN, gK, gxb, gP, mx/greps, fl/(mx*1e6));
        }
    }
    return 0;
}
