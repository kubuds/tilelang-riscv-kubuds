// wave 103: probe for the K-chunked X100 down GEMM (riscv/x100_ffn.h).
// Build (on K3): g++ -O3 -ffast-math -fopenmp -pthread \
//   -march=rv64gcv_zfh_xsmtvdotii -I<repo> bench/w103_x100_down_probe.cpp -o w103_probe
// Usage: w103_probe verify <N> <K> <xb>
//        w103_probe bench <N> <K> <xb> <dchunk> <KC> <P> <reps>
// verify runs the old P=1 path into Y0 and the chunked path into Y1 on the
// same random A8/B8 and reports maxdiff / mismatch count.
#include "riscv/x100_ffn.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace x100ffn;
static int gN, gK, gxb;
static int8_t *pA; static int8_t *pB; static float *pY0; static float *pY1;
static pthread_barrier_t pb;
static int gmode_bench, gdchunk, gKC, gP, greps;
static double gms[NW];

static void init_buffers() {
    x100_set_dims(gN, 16, 8, gK, 1);
    const size_t nb = gK / BK, ntl = gN / 8, bsz = ntl * nb * BLK_BYTES;
    pA = (int8_t*)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    pB = (int8_t*)aligned_alloc(64, bsz);
    pY0 = (float*)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    pY1 = (float*)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    uint32_t rng = 12345;
    for (size_t i = 0; i < (size_t)XMAX * D_A8STRIDE; ++i) { rng = rng*1664525u+1013904223u; pA[i] = (int8_t)((int)((rng>>8)%255)-127); }
    for (size_t i = 0; i < bsz; ++i) { rng = rng*1664525u+1013904223u; pB[i] = (int8_t)((int)((rng>>8)%255)-127); }
    // varied scales per block / row / col so chunk-offset bugs show up
    for (size_t t = 0; t < ntl; ++t) for (size_t blk = 0; blk < nb; ++blk) {
        float* sc = (float*)((uint8_t*)pB + (t*nb+blk)*BLK_BYTES + (size_t)K16B*128);
        for (int j = 0; j < 8; ++j) sc[j] = 0.002f + 0.0001f*(float)(blk % 11) + 0.00001f*j + 0.000001f*(float)(t % 13);
    }
    for (int b = 0; b < XMAX; ++b) {
        uint8_t* ab = (uint8_t*)pA + (size_t)b * D_A8STRIDE;
        for (int t = 0; t < 2; ++t) for (size_t blk = 0; blk < nb; ++blk) {
            float* sc = (float*)(ab + ((size_t)t*nb+blk)*BLK_BYTES + (size_t)K16B*128);
            for (int j = 0; j < 8; ++j) sc[j] = 0.001f + 0.00007f*(float)(blk % 13) + 0.00001f*j + 0.000001f*(float)(b % 7);
        }
    }
    memset(pY0, 0, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    memset(pY1, 0, (size_t)XMAX * D_YSTRIDE * sizeof(float));
}

struct TA { int tid; double ms; };
static void* th(void* v) {
    TA* a = (TA*)v;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    pthread_barrier_wait(&pb);
    if (!gmode_bench) {
        set_dchunk(0);
        team_gemm_multi((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY0, a->tid, gxb);
        set_dchunk(1); set_dkc(gKC); set_dpanel(gP);
        team_gemm_multi((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY1, a->tid, gxb);
        a->ms = 0;
    } else {
        set_dchunk(gdchunk); set_dkc(gKC); set_dpanel(gP);
        double t0 = now_ms();
        for (int r = 0; r < greps; ++r)
            team_gemm_multi((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY0, a->tid, gxb);
        a->ms = now_ms() - t0;
    }
    return nullptr;
}
static void run_threads() {
    pthread_barrier_init(&pb, nullptr, NW);
    pthread_t ths[NW]; TA a[NW];
    for (int t = 0; t < NW; ++t) { a[t] = {t, 0}; pthread_create(&ths[t], nullptr, th, &a[t]); }
    for (int t = 0; t < NW; ++t) pthread_join(ths[t], nullptr);
    for (int t = 0; t < NW; ++t) gms[t] = a[t].ms;
}
int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: verify|bench ...\n"); return 2; }
    int is_verify = strcmp(argv[1], "verify") == 0;
    gN = atoi(argv[2]); gK = atoi(argv[3]); gxb = atoi(argv[4]);
    if (!is_verify) {
        if (argc < 9) return 2;
        gdchunk = atoi(argv[5]); gKC = atoi(argv[6]); gP = atoi(argv[7]); greps = atoi(argv[8]);
    } else { gKC = 4; gP = 0; greps = 1; }
    init_buffers();
    gmode_bench = !is_verify;
    if (is_verify) {
        run_threads();
        double md = 0; long mis = 0; float mn = 1e30f, mx = -1e30f;
        size_t tot = (size_t)gxb * D_YSTRIDE;
        for (size_t i = 0; i < tot; ++i) {
            float d = fabsf(pY1[i] - pY0[i]);
            if (d > md) md = d;
            if (pY0[i] != pY1[i]) ++mis;
            if (pY0[i] < mn) mn = pY0[i];
            if (pY0[i] > mx) mx = pY0[i];
        }
        printf("verify N=%d K=%d xb=%d: maxdiff %.9g mismatches %ld/%zu (range %.4g..%.4g)\n",
               gN, gK, gxb, md, mis, tot, mn, mx);
        return mis ? 1 : 0;
    }
    // one warmup then timed reps
    run_threads();
    run_threads();
    double mx = 0; for (int t = 0; t < NW; ++t) if (gms[t] > mx) mx = gms[t];
    double fl = (double)greps * gxb * 16.0 * gN * gK * 2.0;
    double hash = 0; for (size_t i = 0; i < (size_t)gxb * D_YSTRIDE; i += 997) hash += pY0[i];
    printf("bench N=%d K=%d xb=%d dchunk=%d KC=%d P=%d: %.2f ms/round  %.1f GFLOPS  (hash %.6f)\n",
           gN, gK, gxb, gdchunk, gKC, gP, mx / greps, fl / (mx * 1e6), hash);
    return 0;
}
