// w41_epi.cpp - wave 41: isolated f16 epilogue layout probe.  Fills v16-v31 with
// known values (group g lane j = g*1000 + j), runs the m16 f16 conversion + row
// stores for one 16x96 tile, and dumps the result.  Used to catch the tail-agnostic
// chained-vslidedown bug (lanes >= vl are all-ones on this core -> f16 NaN).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <riscv_vector.h>
#include "spert.hpp"
static float SRC[8][64];
static _Float16 OUT[16 * 96];
static void probe_prog(spert::Context* ctx) {
    if (ctx->program_id(0) != 0) return;
    memset(OUT, 0, sizeof(OUT));
    long ldcv = 192;
    _Float16* dstr = OUT; const float* spr = &SRC[0][0];
    asm volatile(
        "mv t0, %[SP]\n\t"
        "vsetvli t1, x0, e32, m2\n\t"
        "vle32.v v16, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v18, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v20, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v22, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v24, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v26, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v28, (t0)\n\t" "addi t0, t0, 256\n\t"
        "vle32.v v30, (t0)\n\t"
        "li t0, 64\n\t" "vsetvli t0, t0, e16, m1\n\t"
        "vfncvt.f.f.w v0, v16\n\t" "vfncvt.f.f.w v1, v18\n\t"
        "vfncvt.f.f.w v2, v20\n\t" "vfncvt.f.f.w v3, v22\n\t"
        "vfncvt.f.f.w v4, v24\n\t" "vfncvt.f.f.w v5, v26\n\t"
        "vfncvt.f.f.w v6, v28\n\t" "vfncvt.f.f.w v7, v30\n\t"
        "vsetivli t0, 8, e16, m1\n\t"
        "li t6, 8\n\t" "mul s3, %[LDC], t6\n\t" "add s3, %[DST], s3\n\t"
        "addi t5, %[DST], 0\n\t"
        "vse16.v v0, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 8\n\t"  "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 16\n\t" "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 24\n\t" "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 32\n\t" "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 40\n\t" "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 48\n\t" "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t"
        "li t3, 56\n\t" "vslidedown.vx v9, v0, t3\n\t" "vse16.v v9, (t5)\n\t"
        "addi t5, %[DST], 16\n\t"  "vse16.v v1, (t5)\n\t"
        "addi t5, s3, 0\n\t"       "vse16.v v4, (t5)\n\t"
        "addi t5, s3, 48\n\t"       "vse16.v v7, (t5)\n\t"
        : [DST] "+r"(dstr), [SP] "+r"(spr)
        : [LDC] "r"(ldcv)
        : "t0", "t1", "t3", "t5", "t6", "s3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v9", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}
extern "C" int w41_run(void* st) { auto f = ((spert::Stream*)st)->launch(spert::Grid{4u}, probe_prog); f.sync(); return 0; }
int main() {
    for (int g = 0; g < 8; ++g) for (int j = 0; j < 64; ++j) SRC[g][j] = (float)(g * 1000 + j);
    spert::StreamConfig c1; c1.n_cores = 4; spert::Stream st(c1);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    w41_run(&st);
    for (int r = 0; r < 16; ++r) { printf("r%02d:", r); for (int c = 0; c < 18; ++c) printf(" %7.0f", (double)(float)OUT[(size_t)r*96 + c]); printf("\n"); }
    printf("expect r0c0=0 r0c7=7 r0c8=1000 r0c16=1000(nope) | r1c0=8 r2c0=16 r3c0=24 r4c0=32 r5c0=40 r6c0=48 r7c0=56 r8c0=4064\n");
    return 0;
}
