// wave 110: 4-thread int8 weight build emulation (same work as
// build_weights: nl layers, 7 matrices per layer, one slot per thread),
// old auto-vectorized build_B8_q4 vs build_B8_q4_v, synthetic Q4 blobs.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <pthread.h>
#include "riscv/x100_ffn.h"
using namespace x100ffn;

static uint32_t rs = 0x9e3779b9u;
static inline uint32_t xr() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

struct Shape { int N, K; };
struct Model { const char * name; int hid, nh, nkv, ff, nl; };

static int g_nl = 0, g_nth = 4, g_new = 0;
static Shape g_sh[7];
static std::vector<uint8_t> g_in[4];
static std::vector<int8_t> g_out[4];
static size_t g_inb = 0, g_outb = 0;

static void * worker(void * arg) {
    int tid = (int)(intptr_t)arg;
    const uint8_t * in = g_in[tid].data();
    int8_t * out = g_out[tid].data();
    for (int l = tid; l < g_nl; l += g_nth) {
        size_t ioff = 0, ooff = 0;
        for (int m = 0; m < 7; ++m) {
            size_t inb = (size_t)(g_sh[m].N / 32) * (g_sh[m].K / 32) * 576;
            size_t outb = (size_t)(g_sh[m].N / 8) * (g_sh[m].K / BK) * BLK_BYTES;
            if (g_new) build_B8_q4_v(in + ioff, g_sh[m].N, g_sh[m].K, out + ooff);
            else build_B8_q4(in + ioff, g_sh[m].N, g_sh[m].K, out + ooff);
            ioff += inb; ooff += outb;
        }
    }
    return nullptr;
}

static double run_model(const Model & M, int newarm, double * bytes_out) {
    g_nl = M.nl; g_new = newarm;
    g_sh[0] = {M.nh * 128, M.hid};
    g_sh[1] = {M.nkv * 128, M.hid};
    g_sh[2] = {M.nkv * 128, M.hid};
    g_sh[3] = {M.hid, M.nh * 128};
    g_sh[4] = {M.ff, M.hid};
    g_sh[5] = {M.ff, M.hid};
    g_sh[6] = {M.hid, M.ff};
    g_inb = g_outb = 0;
    for (int m = 0; m < 7; ++m) {
        g_inb += (size_t)(g_sh[m].N / 32) * (g_sh[m].K / 32) * 576;
        g_outb += (size_t)(g_sh[m].N / 8) * (g_sh[m].K / BK) * BLK_BYTES;
    }
    for (int t = 0; t < 4; ++t) {
        g_in[t].resize(g_inb);
        g_out[t].resize(g_outb);
        for (size_t i = 0; i < g_inb; i += 4) {
            uint32_t v = xr();
            *(uint32_t *)(g_in[t].data() + i) = v;
        }
    }
    pthread_t th[4];
    double t0 = now_ms();
    for (int t = 0; t < 4; ++t) pthread_create(&th[t], nullptr, worker, (void *)(intptr_t)t);
    for (int t = 0; t < 4; ++t) pthread_join(th[t], nullptr);
    double dt = now_ms() - t0;
    if (bytes_out) *bytes_out = (double)g_outb * M.nl;
    for (int t = 0; t < 4; ++t) { g_in[t].clear(); g_in[t].shrink_to_fit(); g_out[t].clear(); g_out[t].shrink_to_fit(); }
    return dt;
}

int main() {
    Model models[] = {
        {"qwen06", 1024, 16, 8, 3072, 28},
        {"ds1b",   1536, 12, 2, 8960, 28},
        {"qwen17", 2048, 16, 8, 6144, 28},
        {"qwen25", 2048, 16, 2, 11008, 36},
        {"llama3b",3072, 24, 8, 8192, 28},
        {"qwen4",  2560, 32, 8, 9728, 36},
    };
    for (auto & M : models) {
        double b = 0, to[2], tn[2];
        for (int r = 0; r < 2; ++r) {
            tn[r] = run_model(M, 1, &b);
            to[r] = run_model(M, 0, &b);
        }
        double bo = to[0] < to[1] ? to[0] : to[1];
        double bn = tn[0] < tn[1] ? tn[0] : tn[1];
        printf("%-7s nl=%-2d blob=%6.2f GB  old %7.1f ms (%5.2f GB/s)  new %7.1f ms (%5.2f GB/s)  ratio %.2fx\n",
               M.name, M.nl, b / 1e9, bo, b / bo / 1e6, bn, b / bn / 1e6, bo / bn);
        fflush(stdout);
    }
    return 0;
}
