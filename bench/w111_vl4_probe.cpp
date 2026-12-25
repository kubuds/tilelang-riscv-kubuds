// wave 111 probe: X100 GEMM inner loop with whole-register loads (vl4re8)
// vs the wave-96 e8,m2 vle8 + vsetvli toggle loop.  Verifies bitwise equality
// of the 8x8 tile output (internal tmp layout) and benchmarks one core.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <ctime>
#include <sched.h>
#include <riscv_vector.h>
#include <initializer_list>

static inline double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static uint32_t rng = 987654321u;
static float frand(){ rng = rng*1664525u + 1013904223u; return ((int)(rng>>8) - 8388608) / 8388608.0f; }

static const int32_t kIxS01[8] __attribute__((aligned(64))) = {0,0,0,0,1,1,1,1};
static const int32_t kIxS23[8] __attribute__((aligned(64))) = {2,2,2,2,3,3,3,3};
static const int32_t kIxS45[8] __attribute__((aligned(64))) = {4,4,4,4,5,5,5,5};
static const int32_t kIxS67[8] __attribute__((aligned(64))) = {6,6,6,6,7,7,7,7};
static const int32_t kIxB0[8] __attribute__((aligned(64))) = {0,1,2,3,0,1,2,3};
static const int32_t kIxB1[8] __attribute__((aligned(64))) = {4,5,6,7,4,5,6,7};

// Old inner kernel (exact copy of wave-96 x100_gemm_m8n8_i8_tmp)
static __attribute__((noinline)) void gemm_old(const int8_t* a, const int8_t* b,
        float* tmp, int k16b, int nb) {
    __asm__ volatile(
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v10, (%[ix0])\n\t"
        "vle32.v v11, (%[ix1])\n\t"
        "vle32.v v12, (%[ix2])\n\t"
        "vle32.v v13, (%[ix3])\n\t"
        "vle32.v v14, (%[ix4])\n\t"
        "vle32.v v15, (%[ix5])\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v24, v24, v24\n\t"
        "addi t3, %[nb], 0\n\t"
        "BLOOP%=:\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "addi t1, %[k16b], 0\n\t"
        "KLOOP%=:\n\t"
        "vsetvli t0, zero, e8, m2\n\t"
        "vle8.v v2, (%[bp])\n\t"
        "addi t2, %[bp], 64\n\t"
        "vle8.v v4, (t2)\n\t"
        "addi %[bp], %[bp], 128\n\t"
        "vle8.v v6, (%[ap])\n\t"
        "addi t2, %[ap], 64\n\t"
        "vle8.v v8, (t2)\n\t"
        "addi %[ap], %[ap], 128\n\t"
        "vsetvli t0, zero, e8, m1\n\t"
        "vmadot v16, v6, v2\n\t"
        "vmadot v18, v6, v4\n\t"
        "vmadot v20, v8, v2\n\t"
        "vmadot v22, v8, v4\n\t"
        "vmadot v16, v7, v3\n\t"
        "vmadot v18, v7, v5\n\t"
        "vmadot v20, v9, v3\n\t"
        "vmadot v22, v9, v5\n\t"
        "addi t1, t1, -1\n\t"
        "bnez t1, KLOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v0, (%[ap])\n\t"
        "vrgather.vv v2, v0, v10\n\t"
        "vrgather.vv v3, v0, v11\n\t"
        "vrgather.vv v4, v0, v12\n\t"
        "vrgather.vv v5, v0, v13\n\t"
        "vle32.v v0, (%[bp])\n\t"
        "vrgather.vv v6, v0, v14\n\t"
        "vrgather.vv v7, v0, v15\n\t"
        "addi %[ap], %[ap], 32\n\t"
        "addi %[bp], %[bp], 32\n\t"
        "vfcvt.f.x.v v16, v16\n\t"
        "vfcvt.f.x.v v17, v17\n\t"
        "vfcvt.f.x.v v18, v18\n\t"
        "vfcvt.f.x.v v19, v19\n\t"
        "vfcvt.f.x.v v20, v20\n\t"
        "vfcvt.f.x.v v21, v21\n\t"
        "vfcvt.f.x.v v22, v22\n\t"
        "vfcvt.f.x.v v23, v23\n\t"
        "vfmul.vv v16, v16, v2\n\t"
        "vfmul.vv v17, v17, v3\n\t"
        "vfmul.vv v18, v18, v2\n\t"
        "vfmul.vv v19, v19, v3\n\t"
        "vfmul.vv v20, v20, v4\n\t"
        "vfmul.vv v21, v21, v5\n\t"
        "vfmul.vv v22, v22, v4\n\t"
        "vfmul.vv v23, v23, v5\n\t"
        "vfmul.vv v16, v16, v6\n\t"
        "vfmul.vv v17, v17, v6\n\t"
        "vfmul.vv v18, v18, v7\n\t"
        "vfmul.vv v19, v19, v7\n\t"
        "vfmul.vv v20, v20, v6\n\t"
        "vfmul.vv v21, v21, v6\n\t"
        "vfmul.vv v22, v22, v7\n\t"
        "vfmul.vv v23, v23, v7\n\t"
        "vfadd.vv v24, v24, v16\n\t"
        "vfadd.vv v25, v25, v17\n\t"
        "vfadd.vv v26, v26, v18\n\t"
        "vfadd.vv v27, v27, v19\n\t"
        "vfadd.vv v28, v28, v20\n\t"
        "vfadd.vv v29, v29, v21\n\t"
        "vfadd.vv v30, v30, v22\n\t"
        "vfadd.vv v31, v31, v23\n\t"
        "addi t3, t3, -1\n\t"
        "bnez t3, BLOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vse32.v v24, (%[tmp])\n\t"
        "addi t2, %[tmp], 32\n\t"
        "vse32.v v25, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v26, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v27, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v28, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v29, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v30, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v31, (t2)\n\t"
        : [ap] "+r"(a), [bp] "+r"(b)
        : [k16b] "r"(k16b), [nb] "r"(nb), [tmp] "r"(tmp),
          [ix0] "r"(kIxS01), [ix1] "r"(kIxS23), [ix2] "r"(kIxS45), [ix3] "r"(kIxS67),
          [ix4] "r"(kIxB0), [ix5] "r"(kIxB1)
        : "t0", "t1", "t2", "t3", "cc", "memory");
}

// New inner kernel: vl4re8 whole-register loads into aligned groups (A v4..v7,
// B v0..v3), e8,m1 vtype set once before KLOOP (whole-register loads ignore
// vtype, vmadot keeps e8,m1) -> 14 instr per k16 step vs 20.
static __attribute__((noinline)) void gemm_new(const int8_t* a, const int8_t* b,
        float* tmp, int k16b, int nb) {
    __asm__ volatile(
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v10, (%[ix0])\n\t"
        "vle32.v v11, (%[ix1])\n\t"
        "vle32.v v12, (%[ix2])\n\t"
        "vle32.v v13, (%[ix3])\n\t"
        "vle32.v v14, (%[ix4])\n\t"
        "vle32.v v15, (%[ix5])\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v24, v24, v24\n\t"
        "addi t3, %[nb], 0\n\t"
        "BLOOP%=:\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "addi t1, %[k16b], 0\n\t"
        "vsetvli t0, zero, e8, m1\n\t"
        "KLOOP%=:\n\t"
        "vl4re8.v v4, (%[ap])\n\t"
        "vl4re8.v v0, (%[bp])\n\t"
        "addi %[ap], %[ap], 128\n\t"
        "addi %[bp], %[bp], 128\n\t"
        "vmadot v16, v4, v0\n\t"
        "vmadot v18, v4, v2\n\t"
        "vmadot v20, v6, v0\n\t"
        "vmadot v22, v6, v2\n\t"
        "vmadot v16, v5, v1\n\t"
        "vmadot v18, v5, v3\n\t"
        "vmadot v20, v7, v1\n\t"
        "vmadot v22, v7, v3\n\t"
        "addi t1, t1, -1\n\t"
        "bnez t1, KLOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v0, (%[ap])\n\t"
        "vrgather.vv v2, v0, v10\n\t"
        "vrgather.vv v3, v0, v11\n\t"
        "vrgather.vv v4, v0, v12\n\t"
        "vrgather.vv v5, v0, v13\n\t"
        "vle32.v v0, (%[bp])\n\t"
        "vrgather.vv v6, v0, v14\n\t"
        "vrgather.vv v7, v0, v15\n\t"
        "addi %[ap], %[ap], 32\n\t"
        "addi %[bp], %[bp], 32\n\t"
        "vfcvt.f.x.v v16, v16\n\t"
        "vfcvt.f.x.v v17, v17\n\t"
        "vfcvt.f.x.v v18, v18\n\t"
        "vfcvt.f.x.v v19, v19\n\t"
        "vfcvt.f.x.v v20, v20\n\t"
        "vfcvt.f.x.v v21, v21\n\t"
        "vfcvt.f.x.v v22, v22\n\t"
        "vfcvt.f.x.v v23, v23\n\t"
        "vfmul.vv v16, v16, v2\n\t"
        "vfmul.vv v17, v17, v3\n\t"
        "vfmul.vv v18, v18, v2\n\t"
        "vfmul.vv v19, v19, v3\n\t"
        "vfmul.vv v20, v20, v4\n\t"
        "vfmul.vv v21, v21, v5\n\t"
        "vfmul.vv v22, v22, v4\n\t"
        "vfmul.vv v23, v23, v5\n\t"
        "vfmul.vv v16, v16, v6\n\t"
        "vfmul.vv v17, v17, v6\n\t"
        "vfmul.vv v18, v18, v7\n\t"
        "vfmul.vv v19, v19, v7\n\t"
        "vfmul.vv v20, v20, v6\n\t"
        "vfmul.vv v21, v21, v6\n\t"
        "vfmul.vv v22, v22, v7\n\t"
        "vfmul.vv v23, v23, v7\n\t"
        "vfadd.vv v24, v24, v16\n\t"
        "vfadd.vv v25, v25, v17\n\t"
        "vfadd.vv v26, v26, v18\n\t"
        "vfadd.vv v27, v27, v19\n\t"
        "vfadd.vv v28, v28, v20\n\t"
        "vfadd.vv v29, v29, v21\n\t"
        "vfadd.vv v30, v30, v22\n\t"
        "vfadd.vv v31, v31, v23\n\t"
        "addi t3, t3, -1\n\t"
        "bnez t3, BLOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vse32.v v24, (%[tmp])\n\t"
        "addi t2, %[tmp], 32\n\t"
        "vse32.v v25, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v26, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v27, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v28, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v29, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v30, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v31, (t2)\n\t"
        : [ap] "+r"(a), [bp] "+r"(b)
        : [k16b] "r"(k16b), [nb] "r"(nb), [tmp] "r"(tmp),
          [ix0] "r"(kIxS01), [ix1] "r"(kIxS23), [ix2] "r"(kIxS45), [ix3] "r"(kIxS67),
          [ix4] "r"(kIxB0), [ix5] "r"(kIxB1)
        : "t0", "t1", "t2", "t3", "cc", "memory");
}

// byte-level vl4re8 sanity: load 128 B into v4..v7, store with vs1r
static __attribute__((noinline)) void vl4_test(const uint8_t* src, uint8_t* dst) {
    __asm__ volatile(
        "vl4re8.v v4, (%[s])\n\t"
        "vs1r.v v4, (%[d])\n\t"
        "addi t0, %[d], 32\n\t"
        "vs1r.v v5, (t0)\n\t"
        "addi t0, %[d], 64\n\t"
        "vs1r.v v6, (t0)\n\t"
        "addi t0, %[d], 96\n\t"
        "vs1r.v v7, (t0)\n\t"
        :
        : [s] "r"(src), [d] "r"(dst)
        : "t0", "memory");
}

int main() {
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs);
    if (sched_setaffinity(0, sizeof(cs), &cs) != 0) { perror("affinity"); return 1; }
    // 1. basic vl4re8 round trip
    {
        uint8_t src[128], dst[128];
        for (int i = 0; i < 128; ++i) src[i] = (uint8_t)(i * 7 + 3);
        memset(dst, 0, sizeof(dst));
        vl4_test(src, dst);
        int bad = 0;
        for (int i = 0; i < 128; ++i) if (dst[i] != src[i]) ++bad;
        printf("vl4re8 roundtrip bad=%d\n", bad);
        if (bad) return 2;
    }
    // 2. verify vs old on random tiles, BK=256, K=1024 (nb=4)
    const int BK = 256, k16b = BK / 16;
    for (int K : {256, 1024, 3072}) {
        const int nb = K / BK;
        const size_t bytes = (size_t)nb * (k16b * 128 + 32);
        uint8_t *A = (uint8_t*)aligned_alloc(64, bytes + 64);
        uint8_t *B = (uint8_t*)aligned_alloc(64, bytes + 64);
        for (size_t i = 0; i < bytes; ++i) { A[i] = (uint8_t)((int)(frand()*120)); B[i] = (uint8_t)((int)(frand()*120)); }
        // scales: write small positive floats in the 32-byte scale tail of each block
        for (int b = 0; b < nb; ++b) {
            float* sa = (float*)(A + (size_t)b * (k16b * 128 + 32) + k16b * 128);
            float* sb = (float*)(B + (size_t)b * (k16b * 128 + 32) + k16b * 128);
            for (int i = 0; i < 8; ++i) { sa[i] = 0.005f + 0.001f * frand(); sb[i] = 0.004f + 0.001f * frand(); }
        }
        float to[64], tn[64];
        gemm_old((const int8_t*)A, (const int8_t*)B, to, k16b, nb);
        for (int i = 0; i < 64; ++i) tn[i] = -12345.0f;
        gemm_new((const int8_t*)A, (const int8_t*)B, tn, k16b, nb);
        int bad = 0; float mx = 0;
        for (int i = 0; i < 64; ++i) {
            float d = fabsf(to[i] - tn[i]);
            if (d > mx) mx = d;
            if (to[i] != tn[i]) ++bad;
        }
        printf("K=%d verify bad=%d maxdiff=%g\n", K, bad, mx);
        if (bad) return 3;
        free(A); free(B);
    }
    // 3. bench: realistic K=3072 nb=12, 2000 calls
    {
        const int K = 3072, nb = K / BK;
        const size_t bytes = (size_t)nb * (k16b * 128 + 32);
        uint8_t *A = (uint8_t*)aligned_alloc(64, bytes + 64);
        uint8_t *B = (uint8_t*)aligned_alloc(64, bytes + 64);
        memset(A, 1, bytes); memset(B, 1, bytes);
        for (int b = 0; b < nb; ++b) {
            float* sa = (float*)(A + (size_t)b * (k16b * 128 + 32) + k16b * 128);
            float* sb = (float*)(B + (size_t)b * (k16b * 128 + 32) + k16b * 128);
            for (int i = 0; i < 8; ++i) { sa[i] = 0.01f; sb[i] = 0.01f; }
        }
        float tmp[64];
        const int iters = 2000;
        double t0 = now_ms();
        for (int i = 0; i < iters; ++i) gemm_old((const int8_t*)A, (const int8_t*)B, tmp, k16b, nb);
        double t1 = now_ms();
        for (int i = 0; i < iters; ++i) gemm_new((const int8_t*)A, (const int8_t*)B, tmp, k16b, nb);
        double t2 = now_ms();
        // each call: 8x8x3072 = 196608 MAC = 393216 FLOP
        double fl = 8.0 * 8.0 * K * 2.0;
        printf("bench K=3072 old %.2f us/call (%.1f GFLOPS) new %.2f us/call (%.1f GFLOPS) ratio %.3f\n",
               (t1 - t0) * 1e3 / iters, fl * iters / ((t1 - t0) * 1e6),
               (t2 - t1) * 1e3 / iters, fl * iters / ((t2 - t1) * 1e6),
               (t1 - t0) / (t2 - t1));
        free(A); free(B);
    }
    return 0;
}
