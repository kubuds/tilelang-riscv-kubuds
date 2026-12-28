// wave 125 probe: X100 team GEMM config sweep for dense-model shapes using
// the real x100_ffn.h functions.  argv: hid nh nkv ff nl mode N K xb reps rgo dkc dpanel bud res
#include "riscv/x100_ffn.h"
#include <cstdio>
#include <cstdlib>
using namespace x100ffn;
static int8_t* pA; static int8_t* pB; static float* pY; static float* pR;
static pthread_barrier_t pb;
static int gN, gK, gxb, greps, gmode, grgo, gdkc, gdpan, gbud, gres, gYmax;
struct TA { int tid; double ms; };
static void one(int tid) {
    if (gmode == 0) {
        team_gemm_multi((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY, tid, gxb);
    } else {
        team_gemm_down_chunked((const uint8_t*)pA, (const uint8_t*)pB, gN, gK, pY, tid, gxb);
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
    int hid = atoi(argv[1]), nh = atoi(argv[2]), nkv = atoi(argv[3]);
    int ff = atoi(argv[4]), nl = atoi(argv[5]);
    gmode = atoi(argv[6]); gN = atoi(argv[7]); gK = atoi(argv[8]); gxb = atoi(argv[9]);
    greps = atoi(argv[10]); grgo = atoi(argv[11]); gdkc = atoi(argv[12]);
    gdpan = atoi(argv[13]); gbud = atoi(argv[14]); gres = atoi(argv[15]);
    x100_set_dims(hid, nh, nkv, ff, nl);
    set_rgo(grgo); set_dkc(gdkc); set_dpanel(gdpan);
    if (gbud) set_panel_budget((size_t)gbud);
    gYmax = (D_YSTRIDE > (size_t)16 * gN) ? (int)D_YSTRIDE : 16 * gN;
    size_t nb = gK / BK, ntl = gN / 8, bsz = ntl * nb * BLK_BYTES;
    pA = (int8_t*)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    pB = (int8_t*)aligned_alloc(64, bsz);
    pY = (float*)aligned_alloc(64, (size_t)XMAX * gYmax * sizeof(float));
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
        int nt2 = (int)(D_A8STRIDE / (nb * BLK_BYTES)); if (nt2 > 8) nt2 = 8;
        for (int t = 0; t < nt2; ++t) for (size_t blk = 0; blk < nb; ++blk) {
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
            printf("mode=%d N=%d K=%d xb=%d rgo=%d bud=%d: %.3f ms/round %.1f GFLOPS\n",
                   gmode, gN, gK, gxb, grgo, gbud, mx/greps, fl/(mx*1e6));
        }
    }
    return 0;
}
