// wave 52 probe: m16 GEMM inner-loop candidates (bitwise-checked, timed).
// (a) VGM_NEW: A16 layout with lo/hi pairs contiguous per k-block (one e8m2
//     256 B load per 8-row group; 4 loads per k-block vs 6). Bitwise equal,
//     but 0.979-1.020x at 4 workers and 0.972-1.022x at 8 workers over five
//     shapes (K/N 1024/3072, 3072/1024, 1024/4096, 2048/1024, 1536/8960):
//     neutral, rejected.
// (b) VGM_SCHED/B/C: old layout, reorder vmadotus before vmadot (all-lo-then-
//     all-hi and pair/wavefront variants). Bitwise equal. 4-worker K=1024
//     N=3072 0.1153 -> 0.1010 ms (1.14x); 8-worker full-N shared-B (engine
//     block-mode shape) 0.96-1.03x (no gain: both streams stream the same
//     weights and the load path is saturated). Rejected for block mode; the
//     wave's adopted change is two-stream column split in the prefill engines.
// Built with spert 0.6.3: g++ -O3 -fopenmp -ffast-math -march=... probe.cpp.
// wave 52 probe: m16 GEMM A16 layout with lo/hi pairs contiguous per k-block
// (g0 256 B, g1 256 B) so each 8-row group is one e8m2 vector load: 4 loads
// per k-block instead of 6. Arithmetic/instruction order otherwise identical.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <riscv_vector.h>
#include "spert.hpp"

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

static _Float16 c16v = (_Float16)16.0f;
static uint8_t c88[128];
static size_t g_sb[8];

#define VZERO(R) "vxor.vv " R ", " R ", " R "\n\t"
#define VMADM(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"
#define VSTR(ACC) \
    "vse32.v " ACC ", (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 8\n\t" \
    "vse32.v v9, (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 16\n\t" \
    "vse32.v v9, (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 24\n\t" \
    "vse32.v v9, (t5)\n\t"
#define VMADLO(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t"
#define VMADHI(ACC, BREG, T) \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"
#define VGM_OLD(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADM("v8", "v4", 0) VMADM("v9", "v5", 1) VMADM("v10", "v6", 2) VMADM("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADM("v12", "v4", 0) VMADM("v13", "v5", 1) VMADM("v14", "v6", 2) VMADM("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"
#define VGM_SCHED(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v8", "v4", 0) VMADLO("v9", "v5", 1) VMADLO("v10", "v6", 2) VMADLO("v11", "v7", 3) VMADHI("v8", "v4", 0) VMADHI("v9", "v5", 1) VMADHI("v10", "v6", 2) VMADHI("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v12", "v4", 0) VMADLO("v13", "v5", 1) VMADLO("v14", "v6", 2) VMADLO("v15", "v7", 3) VMADHI("v12", "v4", 0) VMADHI("v13", "v5", 1) VMADHI("v14", "v6", 2) VMADHI("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"
#define VGM_SCHEDB(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v8", "v4", 0) VMADLO("v9", "v5", 1) VMADHI("v8", "v4", 0) VMADHI("v9", "v5", 1) VMADLO("v10", "v6", 2) VMADLO("v11", "v7", 3) VMADHI("v10", "v6", 2) VMADHI("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v12", "v4", 0) VMADLO("v13", "v5", 1) VMADHI("v12", "v4", 0) VMADHI("v13", "v5", 1) VMADLO("v14", "v6", 2) VMADLO("v15", "v7", 3) VMADHI("v14", "v6", 2) VMADHI("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"
#define VGM_SCHED(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v8", "v4", 0) VMADLO("v9", "v5", 1) VMADLO("v10", "v6", 2) VMADLO("v11", "v7", 3) VMADHI("v8", "v4", 0) VMADHI("v9", "v5", 1) VMADHI("v10", "v6", 2) VMADHI("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v12", "v4", 0) VMADLO("v13", "v5", 1) VMADLO("v14", "v6", 2) VMADLO("v15", "v7", 3) VMADHI("v12", "v4", 0) VMADHI("v13", "v5", 1) VMADHI("v14", "v6", 2) VMADHI("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"
#define VGM_SCHEDC(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v8", "v4", 0) VMADLO("v9", "v5", 1) VMADHI("v8", "v4", 0) VMADLO("v10", "v6", 2) VMADHI("v9", "v5", 1) VMADLO("v11", "v7", 3) VMADHI("v10", "v6", 2) VMADHI("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v12", "v4", 0) VMADLO("v13", "v5", 1) VMADHI("v12", "v4", 0) VMADLO("v14", "v6", 2) VMADHI("v13", "v5", 1) VMADLO("v15", "v7", 3) VMADHI("v14", "v6", 2) VMADHI("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"
#define VGM_SCHED(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v8", "v4", 0) VMADLO("v9", "v5", 1) VMADLO("v10", "v6", 2) VMADLO("v11", "v7", 3) VMADHI("v8", "v4", 0) VMADHI("v9", "v5", 1) VMADHI("v10", "v6", 2) VMADHI("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADLO("v12", "v4", 0) VMADLO("v13", "v5", 1) VMADLO("v14", "v6", 2) VMADLO("v15", "v7", 3) VMADHI("v12", "v4", 0) VMADHI("v13", "v5", 1) VMADHI("v14", "v6", 2) VMADHI("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"
#define VGM_NEW(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 256\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s4, s4, 1024\n\t" \
    "addi s5, s4, 128\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vsetvli t0, x0, e8, m2\n\t" \
    "vle8.v v2, (s2)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADM("v8", "v4", 0) VMADM("v9", "v5", 1) VMADM("v10", "v6", 2) VMADM("v11", "v7", 3) \
    "vsetvli t0, x0, e8, m2\n\t" \
    "vle8.v v2, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADM("v12", "v4", 0) VMADM("v13", "v5", 1) VMADM("v14", "v6", 2) VMADM("v15", "v7", 3) \
    "addi s2, s2, 512\n\t" \
    "addi s3, s3, 512\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 256\n\t"
#define VX4 \
    "vxor.vx v4, v4, t3\n\t" "vxor.vx v5, v5, t3\n\t" \
    "vxor.vx v6, v6, t3\n\t" "vxor.vx v7, v7, t3\n\t"
#define M16M_BODY(VGM, X4, PRET3) \
            "vsetvli t0, x0, e8, m1\n\t" \
            "flh fa5, (%[S16])\n\t" \
            PRET3 \
            "vsetvli t0, x0, e32, m1\n\t" \
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21") \
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27") \
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31") \
            "mv s1, %[BP]\n\t" \
            "mv s2, %[AP]\n\t" \
            "mv t4, %[NG]\n\t" \
            "1:\n\t" \
            VGM(X4) \
            "addi t4, t4, -1\n\t" \
            "bnez t4, 1b\n\t"
#define M16M_ASM(VGM, X4, PRET3) \
            M16M_BODY(VGM, X4, PRET3) \
            "li t6, 8\n\t" \
            "mul s3, %[LDC], t6\n\t" \
            "add s3, %[DST], s3\n\t" \
            "li t6, 4\n\t" \
            "mul t4, %[LDC], t6\n\t" \
            "vsetivli t0, 8, e32, m1\n\t" \
            "addi t5, %[DST], 0\n\t"   VSTR("v16") \
            "add t5, %[DST], t4\n\t"   VSTR("v17") \
            "addi t5, %[DST], 32\n\t"  VSTR("v18") \
            "addi t5, %[DST], 32\n\t"  "add t5, t5, t4\n\t" VSTR("v19") \
            "addi t5, %[DST], 64\n\t"  VSTR("v20") \
            "addi t5, %[DST], 64\n\t"  "add t5, t5, t4\n\t" VSTR("v21") \
            "addi t5, %[DST], 96\n\t"  VSTR("v22") \
            "addi t5, %[DST], 96\n\t"  "add t5, t5, t4\n\t" VSTR("v23") \
            "addi t5, s3, 0\n\t"       VSTR("v24") \
            "addi t5, s3, 0\n\t"       "add t5, t5, t4\n\t" VSTR("v25") \
            "addi t5, s3, 32\n\t"      VSTR("v26") \
            "addi t5, s3, 32\n\t"      "add t5, t5, t4\n\t" VSTR("v27") \
            "addi t5, s3, 64\n\t"      VSTR("v28") \
            "addi t5, s3, 64\n\t"      "add t5, t5, t4\n\t" VSTR("v29") \
            "addi t5, s3, 96\n\t"      VSTR("v30") \
            "addi t5, s3, 96\n\t"      "add t5, t5, t4\n\t" VSTR("v31")
#define M16M_CLOB \
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst) \
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&c16v), [C88] "r"(c88) \
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "fa5", \
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
              "v28", "v29", "v30", "v31", "memory"

static void gemm_old(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                     size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        if (!nox) asm volatile(M16M_ASM(VGM_OLD, VX4, "li t3, 0x88\n\t") M16M_CLOB);
        else      asm volatile(M16M_ASM(VGM_OLD, "", "") M16M_CLOB);
    }
}
static void gemm_new(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                     size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        if (!nox) asm volatile(M16M_ASM(VGM_NEW, VX4, "li t3, 0x88\n\t") M16M_CLOB);
        else      asm volatile(M16M_ASM(VGM_NEW, "", "") M16M_CLOB);
    }
}
static void gemm_sched(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                       size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        if (!nox) asm volatile(M16M_ASM(VGM_SCHED, VX4, "li t3, 0x88\n\t") M16M_CLOB);
        else      asm volatile(M16M_ASM(VGM_SCHED, "", "") M16M_CLOB);
    }
}
static void gemm_schedB(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                     size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        if (!nox) asm volatile(M16M_ASM(VGM_SCHEDB, VX4, "li t3, 0x88\n\t") M16M_CLOB);
        else      asm volatile(M16M_ASM(VGM_SCHEDB, "", "") M16M_CLOB);
    }
}
static void gemm_schedC(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                     size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        if (!nox) asm volatile(M16M_ASM(VGM_SCHEDC, VX4, "li t3, 0x88\n\t") M16M_CLOB);
        else      asm volatile(M16M_ASM(VGM_SCHEDC, "", "") M16M_CLOB);
    }
}
static inline void pack128(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
    size_t vl8 = __riscv_vsetvl_e8m1(128);
    vuint8m1_t vb = __riscv_vle8_v_u8m1(src, vl8);
    size_t vl16 = __riscv_vsetvl_e16m1(64);
    vuint16m1_t u = __riscv_vreinterpret_v_u8m1_u16m1(vb);
    vuint16m1_t lo16 = __riscv_vor_vv_u16m1(
        __riscv_vand_vx_u16m1(u, 0x000F, vl16),
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x00F0, vl16), vl16);
    vuint16m1_t hi16 = __riscv_vor_vv_u16m1(
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x000F, vl16),
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 8, vl16), 0x00F0, vl16), vl16);
    vuint8mf2_t lo8 = __riscv_vnsrl_wx_u8mf2(lo16, 0, vl16);
    vuint8mf2_t hi8 = __riscv_vnsrl_wx_u8mf2(hi16, 0, vl16);
    __riscv_vse8_v_u8mf2(dlo, lo8, vl16);
    __riscv_vse8_v_u8mf2(dhi, hi8, vl16);
}
static inline float absmax128(const float * src) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    vfloat32m1_t m = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), seed, vl);
    return __riscv_vfmv_f_s_f32m1_f32(m);
}
static inline void quant128(const float * src, float scale, int8_t * dst) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m4_t q = __riscv_vfmul_vf_f32m4(v, 1.0f / scale, vl);
    vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(q, vl);
    qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
    qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
    vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
    vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
    __riscv_vse8_v_i8m1(dst, q8, vl);
}
static void qpack(const float * a, int K, uint8_t * out, bool newlayout) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    uint8_t blk[128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * row = a + (size_t)r * K + (size_t)gi * 128;
            float mx = absmax128(row);
            _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
            if ((float)h <= 0.f) h = (_Float16)1.0f;
            sc[r] = (float)h;
            quant128(row, sc[r], tmp + r * 128);
        }
        for (int g = 0; g < 2; ++g) {
            for (int kb = 0; kb < 4; ++kb)
                for (int sub = 0; sub < 2; ++sub) {
                    for (int r = 0; r < 4; ++r) {
                        const int8_t * src = tmp + (g * 8 + sub * 4 + r) * 128 + kb * 32;
                        for (int j = 0; j < 32; ++j) blk[r * 32 + j] = (uint8_t)src[j];
                    }
                    if (!newlayout)
                        pack128(blk, gb + g * 1152 + kb * 128 + sub * 64,
                                     gb + g * 1152 + 512 + kb * 128 + sub * 64);
                    else
                        pack128(blk, gb + kb * 512 + g * 256 + sub * 64,
                                     gb + kb * 512 + g * 256 + 128 + sub * 64);
                }
            _Float16 * va = newlayout ? (_Float16 *)(gb + 2048 + g * 128)
                                      : (_Float16 *)(gb + g * 1152 + 1024);
            for (int r = 0; r < 8; ++r) {
                _Float16 h = (_Float16)sc[g * 8 + r];
                for (int j = 0; j < 8; ++j) va[r * 8 + j] = h;
            }
        }
    }
}
struct P { const float * A; uint8_t * a16o[8]; uint8_t * a16n[8]; const uint8_t * B;
           float * C; float * C2; float * C3; float * C4; float * C5; int K, N, kb, nblk; float * tms; size_t asz; };

int main(int argc, char ** argv) {
    int K = argc > 1 ? atoi(argv[1]) : 1024;
    int N = argc > 2 ? atoi(argv[2]) : 3072;
    int reps = argc > 3 ? atoi(argv[3]) : 10;
    int sel = argc > 4 ? atoi(argv[4]) : -1; // -1 all, 0 old, 2 sched
    int kb = K / 32, nblk = N / 32;
    memset(c88, 0x88, sizeof(c88));
    size_t b_bytes = (size_t)nblk * kb * 576;
    uint8_t * B = (uint8_t *)aligned_alloc(64, b_bytes);
    for (int t = 0; t < nblk; ++t)
        for (int k = 0; k < kb; ++k) {
            uint8_t * blk = B + ((size_t)t * kb + k) * 576;
            _Float16 * scl = (_Float16 *)blk;
            for (int n = 0; n < 32; ++n) scl[n] = (_Float16)(0.002f + 0.0005f * (n % 7));
            for (int i = 64; i < 576; ++i) blk[i] = (uint8_t)(((i * 37 + k * 11 + t) & 0xFF) ^ 0x88);
        }
    float * A = (float *)aligned_alloc(64, (size_t)16 * K * 4);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) A[(size_t)r * K + k] = frand() * (1.0f + 0.1f * r);
    P p{};
    p.A = A; p.B = B; p.K = K; p.N = N; p.kb = kb; p.nblk = nblk;
    p.asz = (size_t)(K / 128) * 2304;
    for (int w = 0; w < 8; ++w) {
        p.a16o[w] = (uint8_t *)aligned_alloc(64, p.asz);
        p.a16n[w] = (uint8_t *)aligned_alloc(64, p.asz);
    }
    p.C = (float *)aligned_alloc(64, (size_t)8 * 16 * N * 4);
    p.C2 = (float *)aligned_alloc(64, (size_t)8 * 16 * N * 4);
    p.C3 = (float *)aligned_alloc(64, (size_t)8 * 16 * N * 4);
    p.C4 = (float *)aligned_alloc(64, (size_t)8 * 16 * N * 4);
    p.C5 = (float *)aligned_alloc(64, (size_t)8 * 16 * N * 4);
    p.tms = (float *)aligned_alloc(64, 64 * 4);
    memset(p.C, 0, (size_t)8 * 16 * N * 4);
    memset(p.C2, 0, (size_t)8 * 16 * N * 4);
    memset(p.C3, 0, (size_t)8 * 16 * N * 4);
    memset(p.C4, 0, (size_t)8 * 16 * N * 4);
    memset(p.C5, 0, (size_t)8 * 16 * N * 4);

    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    spert::StreamConfig c2; c2.n_cores = 4;
    spert::Stream st2(c2);
    const int st2ok = st2.valid();

    auto prep = st.launch(spert::Grid{4u},
        [](spert::Context * ctx, P * p) {
            const uint32_t ith = ctx->program_id(0);
            qpack(p->A, p->K, p->a16o[ith], false);
            qpack(p->A, p->K, p->a16n[ith], true);
        }, &p);
    prep.sync();

    auto run = [&](int mode, int wbase, int nw) {
        return st.launch(spert::Grid{4u},
            [](spert::Context * ctx, P * p, int mode, int wbase, int nw) {
                const uint32_t ith = (uint32_t)wbase + ctx->program_id(0);
                int per = (p->N + nw - 1) / nw;
                int n0 = (int)ith * per, n1 = std::min(p->N, n0 + per);
                if (n0 >= n1) return;
                const uint8_t * a16 = (mode != 1) ? p->a16o[ith] : p->a16n[ith];
                auto sb = ctx->shared_buffer();
                g_sb[ith] = sb.size;
                uint8_t * use = (uint8_t *)a16;
                if (sb.data && sb.size >= p->asz) {
                    memcpy(sb.data, a16, p->asz);
                    use = (uint8_t *)sb.data;
                }
                ctx->sync();
                double t0 = now_ms();
                if (mode == 0)
                    gemm_old(use, p->B + (size_t)(n0 / 32) * p->kb * 576,
                             p->C + n0, (size_t)(n1 - n0), p->kb, p->N, true);
                else if (mode == 1)
                    gemm_new(use, p->B + (size_t)(n0 / 32) * p->kb * 576,
                             p->C2 + n0, (size_t)(n1 - n0), p->kb, p->N, true);
                else if (mode == 2)
                    gemm_sched(use, p->B + (size_t)(n0 / 32) * p->kb * 576,
                               p->C3 + n0, (size_t)(n1 - n0), p->kb, p->N, true);
                else if (mode == 3)
                    gemm_schedB(use, p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C4 + n0, (size_t)(n1 - n0), p->kb, p->N, true);
                else
                    gemm_schedC(use, p->B + (size_t)(n0 / 32) * p->kb * 576,
                                p->C5 + n0, (size_t)(n1 - n0), p->kb, p->N, true);
                double t1 = now_ms();
                if (ith == 0) p->tms[mode] = (float)(t1 - t0);
            }, &p, mode, wbase, nw);
    };
    auto r0 = run(0, 0, 4); r0.sync();
    auto r1 = run(1, 0, 4); r1.sync();
    auto r2 = run(2, 0, 4); r2.sync();
    auto r3 = run(3, 0, 4); r3.sync();
    auto r4 = run(4, 0, 4); r4.sync();
    double md = 0, md3 = 0, md4 = 0, md5 = 0, mc = 0;
    for (size_t i = 0; i < (size_t)16 * N; ++i) {
        md = std::max(md, fabs((double)p.C[i] - p.C2[i]));
        md3 = std::max(md3, fabs((double)p.C[i] - p.C3[i]));
        md4 = std::max(md4, fabs((double)p.C[i] - p.C4[i]));
        md5 = std::max(md5, fabs((double)p.C[i] - p.C5[i]));
        mc = std::max(mc, fabs((double)p.C[i]));
    }
    printf("  schedB %s schedC %s\n", md4 == 0 ? "BITWISE" : "DIFFERS", md5 == 0 ? "BITWISE" : "DIFFERS");
    printf("K=%d N=%d 4w  old-vs-new maxabs %.3e %s | old-vs-sched %.3e %s  (|C|max %.2f)  sb %zu\n",
           K, N, md, md == 0 ? "BITWISE" : "DIFFERS",
           md3, md3 == 0 ? "BITWISE" : "DIFFERS", mc, g_sb[0]);

    double best0 = 1e30, best1 = 1e30, best2 = 1e30;
    for (int r = 0; r < reps; ++r) {
        if (sel == -1 || sel == 0) { p.tms[0] = 1e30f; auto f0 = run(0, 0, 4); f0.sync(); best0 = std::min(best0, (double)p.tms[0]); }
        if (sel == -1 || sel == 1) { p.tms[1] = 1e30f; auto f1 = run(1, 0, 4); f1.sync(); best1 = std::min(best1, (double)p.tms[1]); }
        if (sel == -1 || sel == 2) { p.tms[2] = 1e30f; auto f2 = run(2, 0, 4); f2.sync(); best2 = std::min(best2, (double)p.tms[2]); }
    }
    if (sel == -1 || sel == 0) printf("  4w old %.4f ms", best0);
    if (sel == -1 || sel == 1) printf("  new %.4f", best1);
    if (sel == -1 || sel == 2) printf("  sched %.4f", best2);
    if (sel == -1) {
        double b3 = 1e30, b4 = 1e30;
        for (int r = 0; r < reps; ++r) {
            p.tms[3] = 1e30f; auto f3 = run(3, 0, 4); f3.sync(); b3 = std::min(b3, (double)p.tms[3]);
            p.tms[4] = 1e30f; auto f4 = run(4, 0, 4); f4.sync(); b4 = std::min(b4, (double)p.tms[4]);
        }
        printf("  schedB %.4f (%.3fx) schedC %.4f (%.3fx)", b3, best0 / b3, b4, best0 / b4);
    }
    printf("\n");

    if (st2ok) {
        auto run8 = [&](int mode) {
            auto launch = [&](spert::Stream * s, int wbase) {
                return s->launch(spert::Grid{4u},
                    [](spert::Context * ctx, P * p, int mode, int wbase) {
                        const uint32_t ith = (uint32_t)wbase + ctx->program_id(0);
                        const uint8_t * a16 = (mode != 1) ? p->a16o[ith] : p->a16n[ith];
                        auto sb = ctx->shared_buffer();
                        uint8_t * use = (uint8_t *)a16;
                        if (sb.data && sb.size >= p->asz) {
                            memcpy(sb.data, a16, p->asz);
                            use = (uint8_t *)sb.data;
                        }
                        ctx->sync();
                        double t0 = now_ms();
                        if (mode == 0) gemm_old(use, p->B, p->C, (size_t)p->N, p->kb, p->N, true);
                        else           gemm_new(use, p->B, p->C2, (size_t)p->N, p->kb, p->N, true);
                        double t1 = now_ms();
                        if (ith == 0) p->tms[mode] = (float)(t1 - t0);
                    }, &p, mode, wbase);
            };
            auto fa = launch(&st, 0);
            auto fb = launch(&st2, 4);
            fa.sync(); fb.sync();
        };
        double w0 = 1e30, w2 = 1e30, w3 = 1e30, w4 = 1e30;
        for (int r = 0; r < reps; ++r) {
            p.tms[0] = 1e30f; run8(0); w0 = std::min(w0, (double)p.tms[0]);
            p.tms[2] = 1e30f; run8(2); w2 = std::min(w2, (double)p.tms[2]);
            p.tms[3] = 1e30f; run8(3); w3 = std::min(w3, (double)p.tms[3]);
            p.tms[4] = 1e30f; run8(4); w4 = std::min(w4, (double)p.tms[4]);
        }
        printf("  8w old %.4f  sched %.4f (%.3fx)  schedB %.4f (%.3fx)  schedC %.4f (%.3fx)\n",
               w0, w2, w0 / w2, w3, w0 / w3, w4, w0 / w4);
    }
    return 0;
}
