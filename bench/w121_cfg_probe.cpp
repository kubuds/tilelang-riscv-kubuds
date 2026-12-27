// wave 121 probe: X100 team GEMM config sweep using the real x100_ffn.h
// functions (o_proj shape via team_gemm_multi, down shape via the chunked
// path), plus the residual-add variants.
#include "riscv/x100_ffn.h"
#include <cstdio>
#include <cstdlib>
using namespace x100ffn;
static int8_t* pA; static int8_t* pB; static float* pY; static float* pR;
static pthread_barrier_t pb;
static int gN, gK, gxb, greps, gmode, grgo, gdkc, gdpan, gbud, gres;
struct TA { int tid; double ms; };
static void one(int tid) {
    if (gmode == 0) {
        if (gres) team_gemm_multi_res((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pR,
                                      (size_t)16 * gN, gxb * 16, tid, gxb);
        else team_gemm_multi((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY, tid, gxb);
    } else {
        if (gres) team_gemm_multi_res((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pR,
                                      (size_t)16 * gN, gxb * 16, tid, gxb);
        else team_gemm_down_chunked((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY, tid, gxb);
    }
}
static void* th(void* v) {
    TA* a = (TA*)v;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    pthread_barrier_wait(&pb);
    double t0 = now_ms();
    for (int r = 0; r < greps; ++r) one(a->tid);
    a->ms = now_ms() - t0;
    return nullptr;
}
int main(int argc, char** argv) {
    // mode 0 = o_proj/gate path (team_gemm_multi), 1 = down chunked
    gmode = atoi(argv[1]); gN = atoi(argv[2]); gK = atoi(argv[3]); gxb = atoi(argv[4]);
    greps = atoi(argv[5]); grgo = atoi(argv[6]); gdkc = atoi(argv[7]); gdpan = atoi(argv[8]);
    gbud = atoi(argv[9]); gres = atoi(argv[10]);
    x100_set_dims(1024, 16, 8, 3072, 28);
    set_rgo(grgo); set_dkc(gdkc); set_dpanel(gdpan);
    if (gbud) set_panel_budget((size_t)gbud);
    size_t nb = gK / BK, ntl = gN / 8, bsz = ntl * nb * BLK_BYTES;
    pA = (int8_t*)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    pB = (int8_t*)aligned_alloc(64, bsz);
    pY = (float*)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    pR = (float*)aligned_alloc(64, (size_t)XMAX * 16 * gN * sizeof(float));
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
    for (size_t i = 0; i < (size_t)XMAX * 16 * gN; ++i) pR[i] = 1.0f;
    pthread_barrier_init(&pb, nullptr, NW);
    for (int trial = 0; trial < 2; ++trial) {
        pthread_t ths[NW]; TA a[NW];
        for (int t = 0; t < NW; ++t) { a[t] = {t, 0}; pthread_create(&ths[t], nullptr, th, &a[t]); }
        double mx = 0;
        for (int t = 0; t < NW; ++t) { pthread_join(ths[t], nullptr); if (a[t].ms > mx) mx = a[t].ms; }
        if (trial) {
            double fl = (double)greps * gxb * 16.0 * gN * gK * 2.0;
            printf("mode=%d N=%d K=%d xb=%d rgo=%d dkc=%d dpanel=%d bud=%d res=%d: %.3f ms/round %.1f GFLOPS\n",
                   gmode, gN, gK, gxb, grgo, gdkc, gdpan, gbud, gres, mx/greps, fl/(mx*1e6));
        }
    }
    return 0;
}
