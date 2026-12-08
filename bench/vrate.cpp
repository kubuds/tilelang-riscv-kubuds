// vmadot rate probe (wave 10): is smt.vmadot throughput- or latency-bound?
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <riscv_vector.h>
#include "spert.hpp"

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double g_ms[4];
static uint8_t gbuf[4096] __attribute__((aligned(128)));
static _Float16 gsc[128] __attribute__((aligned(128)));

#define OP1(D) "vmadotus.hp " D ", v2, v4, v0, 0, i4\n\t" "vmadot.hp " D ", v3, v4, v1, 0, i4\n\t"
#define OP2(D0, D1) OP1(D0) OP1(D1)

int main(int argc, char ** argv) {
    int it = argc > 1 ? atoi(argv[1]) : 100000;
    memset(gbuf, 0x11, sizeof gbuf);
    for (int i = 0; i < 128; ++i) gsc[i] = (_Float16)0.01f;
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto f = st.launch(spert::Grid{4u}, [](spert::Context * ctx, int it) {
        if (ctx->program_id(0) != 0) return;
        uint8_t * p = gbuf; _Float16 * q = gsc;
        int n = it; double t0;
        t0 = now_ms();
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v2, (%[p])\n\t" "vle8.v v3, (%[p])\n\t" "vle8.v v4, (%[p])\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vle16.v v0, (%[q])\n\t" "vle16.v v1, (%[q])\n\t"
            "1:\n\t" OP1("v8")
            "addi %[n], %[n], -1\n\t" "bnez %[n], 1b\n\t"
            : [n] "+r"(n) : [p] "r"(p), [q] "r"(q)
            : "t0", "v0", "v1", "v2", "v3", "v4", "v8", "v9", "memory");
        g_ms[0] = now_ms() - t0;
        n = it; t0 = now_ms();
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v2, (%[p])\n\t" "vle8.v v3, (%[p])\n\t" "vle8.v v4, (%[p])\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vle16.v v0, (%[q])\n\t" "vle16.v v1, (%[q])\n\t"
            "1:\n\t" OP2("v8", "v10")
            "addi %[n], %[n], -1\n\t" "bnez %[n], 1b\n\t"
            : [n] "+r"(n) : [p] "r"(p), [q] "r"(q)
            : "t0", "v0", "v1", "v2", "v3", "v4", "v8", "v9", "v10", "v11", "memory");
        g_ms[1] = now_ms() - t0;
        n = it; t0 = now_ms();
        asm volatile(
            "vsetvli t0, x0, e8, m1\n\t"
            "vle8.v v2, (%[p])\n\t" "vle8.v v3, (%[p])\n\t" "vle8.v v4, (%[p])\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vle16.v v0, (%[q])\n\t" "vle16.v v1, (%[q])\n\t"
            "1:\n\t" OP2("v8", "v10") OP2("v12", "v14")
            "addi %[n], %[n], -1\n\t" "bnez %[n], 1b\n\t"
            : [n] "+r"(n) : [p] "r"(p), [q] "r"(q)
            : "t0", "v0", "v1", "v2", "v3", "v4", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
        g_ms[2] = now_ms() - t0;
    }, it);
    f.sync();
    printf("iters %d  1 chain %.3f ms (%.2f ns/vmadot)  2 chains %.3f ms (%.2f)  4 chains %.3f ms (%.2f)\n",
           it, g_ms[0], g_ms[0] * 1e6 / (2.0 * it), g_ms[1], g_ms[1] * 1e6 / (4.0 * it), g_ms[2], g_ms[2] * 1e6 / (8.0 * it));
    return 0;
}
