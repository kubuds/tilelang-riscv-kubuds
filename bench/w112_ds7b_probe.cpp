// wave 112: X100 FFN job probe for DeepSeek-R1-Distill-Qwen-7B dims (HID 3584,
// NH 28, NKV 4, FF 18944, NL 28).  Runs the exact run_team() stage sequence
// with synthetic int8 weights for one layer (236.7 MB), NW=7 threads pinned to
// cores 0..6, and reports per-stage and total ms/layer per xb token blocks.
// Build (K3): g++ -O3 -ffast-math -fopenmp -pthread \
//   -march=rv64gcv_zfh_xsmtvdotii -I<repo> bench/w112_ds7b_probe.cpp -o w112_probe
#include "riscv/x100_ffn.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace x100ffn;
static const int HID = 3584, NH = 28, NKV = 4, FF = 18944, NL = 1;
static int8_t *wbuf[7];
static float *pa, *fn, *xbout;
static int gxb, greps;
static pthread_barrier_t pb;
struct TA { int tid; double ms; };
static void *th(void *v) {
    TA *a = (TA *)v;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    Job J{};
    J.kind = 0; J.layer = 0; J.pa = pa; J.fn = fn; J.xb = xbout;
    J.b0 = 0; J.nblk = gxb; J.n = 16 * gxb;
    pthread_barrier_wait(&pb);
    double best = 1e30;
    for (int r = 0; r < greps; ++r) {
        double t0 = now_ms();
        run_team(a->tid, J);
        double dt = now_ms() - t0;
        if (dt < best) best = dt;
        a->ms = dt;
    }
    a->ms = best;
    return nullptr;
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <xb> <reps>\n", argv[0]); return 2; }
    gxb = atoi(argv[1]); greps = atoi(argv[2]);
    if (gxb < 1 || gxb > XMAX) return 2;
    x100_set_dims(HID, NH, NKV, FF, NL);
    const int mn[7] = {D_QW, D_KW, D_KW, D_HID, D_FF, D_FF, D_HID};
    const int mk[7] = {D_HID, D_HID, D_HID, D_QW, D_HID, D_HID, D_FF};
    uint32_t rng = 12345;
    for (int m = 0; m < 7; ++m) {
        const size_t tiles = (size_t)(mn[m] / 8) * (mk[m] / BK);
        const size_t bytes = tiles * BLK_BYTES;
        wbuf[m] = (int8_t *)aligned_alloc(64, bytes);
        for (size_t i = 0; i < bytes; ++i) { rng = rng*1664525u+1013904223u; wbuf[m][i] = (int8_t)((rng>>8)&0xFF); }
        for (size_t t = 0; t < tiles; ++t) {
            float *sc = (float *)((uint8_t *)wbuf[m] + t*BLK_BYTES + (size_t)K16B*128);
            for (int j = 0; j < 8; ++j) sc[j] = 0.002f + 0.00001f*j;
        }
        g_W[0][m] = wbuf[m];
    }
    g_A8 = (uint8_t *)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    g_Y0 = (float *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    g_Y1 = (float *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    g_S = (float *)aligned_alloc(64, (size_t)NW * D_FF * sizeof(float));
    g_YH0 = (_Float16 *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(_Float16));
    g_YH1 = (_Float16 *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(_Float16));
    memset(g_A8, 0, (size_t)XMAX * D_A8STRIDE);
    memset(g_Y0, 0, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    memset(g_Y1, 0, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    pa = (float *)aligned_alloc(64, (size_t)16 * XMAX * HID * sizeof(float));
    fn = (float *)aligned_alloc(64, (size_t)HID * sizeof(float));
    xbout = (float *)aligned_alloc(64, (size_t)16 * XMAX * HID * sizeof(float));
    for (size_t i = 0; i < (size_t)16 * XMAX * HID; ++i) pa[i] = 0.1f * (float)((int)(i % 17) - 8);
    for (int i = 0; i < HID; ++i) fn[i] = 1.0f;
    memset(xbout, 0, (size_t)16 * XMAX * HID * sizeof(float));
    printf("dims HID=%d NH=%d NKV=%d FF=%d; weight MB %.1f; A8 stride %zu Y stride %zu\n",
           HID, NH, NKV, FF,
           (double)((size_t)(D_QW/8)*(HID/BK) + 2*(size_t)(D_KW/8)*(HID/BK) + (size_t)(HID/8)*(D_QW/BK)
                    + 2*(size_t)(FF/8)*(HID/BK) + (size_t)(HID/8)*(FF/BK)) * BLK_BYTES / 1048576.0,
           D_A8STRIDE, D_YSTRIDE);
    pthread_barrier_init(&pb, nullptr, NW);
    pthread_barrier_init(&g_bar, nullptr, NW);
    pthread_t ths[NW]; TA a[NW];
    for (int t = 0; t < NW; ++t) { a[t] = {t, 0}; pthread_create(&ths[t], nullptr, th, &a[t]); }
    for (int t = 0; t < NW; ++t) pthread_join(ths[t], nullptr);
    double mx = 0, sum = 0;
    for (int t = 0; t < NW; ++t) { if (a[t].ms > mx) mx = a[t].ms; sum += a[t].ms; }
    double fl = (double)gxb * 16.0 * (3.0 * HID * FF + (double)HID * D_QW) * 2.0;
    printf("xb=%d best %.2f ms/layer (avg %.2f)  %.0f GFLOPS  stages", gxb, mx, sum / NW, fl / (mx * 1e6));
    for (int k = 0; k < 8; ++k) printf(" %.2f", g_stage_ms[k]);
    printf("\n");
    return 0;
}
