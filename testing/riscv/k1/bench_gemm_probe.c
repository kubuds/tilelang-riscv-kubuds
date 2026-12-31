/* Where do the cycles go in tl_riscv_gemm_f32 on K1?
 *
 * Probes, in order:
 *   P1  vector FMA peak (vv form, 4 accumulators, m2)      -- the ceiling
 *   P2  same but vf form (vector * scalar), 8 accumulators -- is vf slow?
 *   P3  the kernel's inner loop only, all operands in L1   -- issue vs memory
 *   P4  the real kernel (tl::rv::gemm_f32_impl) at several shapes
 *   P5  P3 with the k loop unrolled by 4
 *   P6  the real kernel with K blocked (K_TILE) and 2 value-lengths at once
 *
 * Build: gcc -O3 -fopenmp -march=rv64gcv_zvl256b -mtune=spacemit-x60 \
 *          -I src -include tl_templates/riscv/riscv.h bench_gemm_probe.c
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tl_templates/riscv/riscv.h"

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static double gflops(double flops, double dt) { return flops / dt / 1e9; }

/* P1 / P2: pure FMA throughput. */
static void probe_peak(int vf) {
  const int iters = 2000000;
  size_t vl = __riscv_vsetvl_e32m2((size_t)16);
  const float sv[8] = {1.0f, 1.01f, 1.02f, 1.03f, 1.04f, 1.05f, 1.06f, 1.07f};
  double t0 = now_s();
  vfloat32m2_t a0 = __riscv_vfmv_v_f_f32m2(0.5f, vl);
  vfloat32m2_t a1 = __riscv_vfmv_v_f_f32m2(0.25f, vl);
  vfloat32m2_t a2 = __riscv_vfmv_v_f_f32m2(0.125f, vl);
  vfloat32m2_t a3 = __riscv_vfmv_v_f_f32m2(0.0625f, vl);
  vfloat32m2_t a4 = __riscv_vfmv_v_f_f32m2(0.1f, vl);
  vfloat32m2_t a5 = __riscv_vfmv_v_f_f32m2(0.2f, vl);
  vfloat32m2_t a6 = __riscv_vfmv_v_f_f32m2(0.3f, vl);
  vfloat32m2_t a7 = __riscv_vfmv_v_f_f32m2(0.4f, vl);
  vfloat32m2_t b = __riscv_vfmv_v_f_f32m2(1.0000001f, vl);
  if (!vf) {
    for (int i = 0; i < iters; ++i) {
      a0 = __riscv_vfmacc_vv_f32m2(a0, b, b, vl);
      a1 = __riscv_vfmacc_vv_f32m2(a1, b, b, vl);
      a2 = __riscv_vfmacc_vv_f32m2(a2, b, b, vl);
      a3 = __riscv_vfmacc_vv_f32m2(a3, b, b, vl);
    }
  } else {
    for (int i = 0; i < iters; ++i) {
      a0 = __riscv_vfmacc_vf_f32m2(a0, sv[0], b, vl);
      a1 = __riscv_vfmacc_vf_f32m2(a1, sv[1], b, vl);
      a2 = __riscv_vfmacc_vf_f32m2(a2, sv[2], b, vl);
      a3 = __riscv_vfmacc_vf_f32m2(a3, sv[3], b, vl);
      a4 = __riscv_vfmacc_vf_f32m2(a4, sv[4], b, vl);
      a5 = __riscv_vfmacc_vf_f32m2(a5, sv[5], b, vl);
      a6 = __riscv_vfmacc_vf_f32m2(a6, sv[6], b, vl);
      a7 = __riscv_vfmacc_vf_f32m2(a7, sv[7], b, vl);
    }
  }
  double dt = now_s() - t0;
  vfloat32m2_t s = __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(a0, a1, vl),
                                          __riscv_vfadd_vv_f32m2(a2, a3, vl), vl);
  float r = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(
      s, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl));
  double chains = vf ? 8.0 : 4.0;
  printf("P%d %-22s %7.1f ms  %6.2f GFLOP/s (sink %.1f)\n",
         vf ? 2 : 1, vf ? "peak vf x8 m2" : "peak vv x4 m2", dt * 1e3,
         gflops(iters * chains * 16 * 2, dt), r);
}

/* P3/P5: the kernel's k loop with everything in L1.
 * 8 rows of A (K floats each) and a K x 16 B slice: K=256 -> 8 KB + 16 KB. */
static double inner_loop(int K, int reps, int unroll) {
  static float A[8 * 256];
  static float B[256 * 16];
  static float C[8 * 16];
  for (int i = 0; i < 8 * 256; ++i) A[i] = 1.0f + i * 1e-6f;
  for (int i = 0; i < 256 * 16; ++i) B[i] = 1.0f + i * 1e-6f;
  const int lda = 256, ldb = 16, ldc = 16;
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m2((size_t)16);
    vfloat32m2_t a0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a4 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a5 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a6 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a7 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    const float *r0 = A, *r1 = A + lda, *r2 = A + 2 * lda, *r3 = A + 3 * lda;
    const float *r4 = A + 4 * lda, *r5 = A + 5 * lda, *r6 = A + 6 * lda,
                *r7 = A + 7 * lda;
    if (unroll == 0) {
      for (int k = 0; k < K; ++k) {
        vfloat32m2_t bv = __riscv_vle32_v_f32m2(B + (size_t)k * ldb, vl);
        a0 = __riscv_vfmacc_vf_f32m2(a0, r0[k], bv, vl);
        a1 = __riscv_vfmacc_vf_f32m2(a1, r1[k], bv, vl);
        a2 = __riscv_vfmacc_vf_f32m2(a2, r2[k], bv, vl);
        a3 = __riscv_vfmacc_vf_f32m2(a3, r3[k], bv, vl);
        a4 = __riscv_vfmacc_vf_f32m2(a4, r4[k], bv, vl);
        a5 = __riscv_vfmacc_vf_f32m2(a5, r5[k], bv, vl);
        a6 = __riscv_vfmacc_vf_f32m2(a6, r6[k], bv, vl);
        a7 = __riscv_vfmacc_vf_f32m2(a7, r7[k], bv, vl);
      }
    } else {
      for (int k = 0; k < K; k += 4) {
        vfloat32m2_t b0 = __riscv_vle32_v_f32m2(B + (size_t)k * ldb, vl);
        vfloat32m2_t b1 = __riscv_vle32_v_f32m2(B + (size_t)(k + 1) * ldb, vl);
        vfloat32m2_t b2 = __riscv_vle32_v_f32m2(B + (size_t)(k + 2) * ldb, vl);
        vfloat32m2_t b3 = __riscv_vle32_v_f32m2(B + (size_t)(k + 3) * ldb, vl);
        a0 = __riscv_vfmacc_vf_f32m2(a0, r0[k], b0, vl);
        a1 = __riscv_vfmacc_vf_f32m2(a1, r1[k], b0, vl);
        a2 = __riscv_vfmacc_vf_f32m2(a2, r2[k], b0, vl);
        a3 = __riscv_vfmacc_vf_f32m2(a3, r3[k], b0, vl);
        a4 = __riscv_vfmacc_vf_f32m2(a4, r4[k], b0, vl);
        a5 = __riscv_vfmacc_vf_f32m2(a5, r5[k], b0, vl);
        a6 = __riscv_vfmacc_vf_f32m2(a6, r6[k], b0, vl);
        a7 = __riscv_vfmacc_vf_f32m2(a7, r7[k], b0, vl);
        a0 = __riscv_vfmacc_vf_f32m2(a0, r0[k + 1], b1, vl);
        a1 = __riscv_vfmacc_vf_f32m2(a1, r1[k + 1], b1, vl);
        a2 = __riscv_vfmacc_vf_f32m2(a2, r2[k + 1], b1, vl);
        a3 = __riscv_vfmacc_vf_f32m2(a3, r3[k + 1], b1, vl);
        a4 = __riscv_vfmacc_vf_f32m2(a4, r4[k + 1], b1, vl);
        a5 = __riscv_vfmacc_vf_f32m2(a5, r5[k + 1], b1, vl);
        a6 = __riscv_vfmacc_vf_f32m2(a6, r6[k + 1], b1, vl);
        a7 = __riscv_vfmacc_vf_f32m2(a7, r7[k + 1], b1, vl);
        a0 = __riscv_vfmacc_vf_f32m2(a0, r0[k + 2], b2, vl);
        a1 = __riscv_vfmacc_vf_f32m2(a1, r1[k + 2], b2, vl);
        a2 = __riscv_vfmacc_vf_f32m2(a2, r2[k + 2], b2, vl);
        a3 = __riscv_vfmacc_vf_f32m2(a3, r3[k + 2], b2, vl);
        a4 = __riscv_vfmacc_vf_f32m2(a4, r4[k + 2], b2, vl);
        a5 = __riscv_vfmacc_vf_f32m2(a5, r5[k + 2], b2, vl);
        a6 = __riscv_vfmacc_vf_f32m2(a6, r6[k + 2], b2, vl);
        a7 = __riscv_vfmacc_vf_f32m2(a7, r7[k + 2], b2, vl);
        a0 = __riscv_vfmacc_vf_f32m2(a0, r0[k + 3], b3, vl);
        a1 = __riscv_vfmacc_vf_f32m2(a1, r1[k + 3], b3, vl);
        a2 = __riscv_vfmacc_vf_f32m2(a2, r2[k + 3], b3, vl);
        a3 = __riscv_vfmacc_vf_f32m2(a3, r3[k + 3], b3, vl);
        a4 = __riscv_vfmacc_vf_f32m2(a4, r4[k + 3], b3, vl);
        a5 = __riscv_vfmacc_vf_f32m2(a5, r5[k + 3], b3, vl);
        a6 = __riscv_vfmacc_vf_f32m2(a6, r6[k + 3], b3, vl);
        a7 = __riscv_vfmacc_vf_f32m2(a7, r7[k + 3], b3, vl);
      }
    }
    __riscv_vse32_v_f32m2(C, a0, vl);
    __riscv_vse32_v_f32m2(C + ldc, a1, vl);
    __riscv_vse32_v_f32m2(C + 2 * ldc, a2, vl);
    __riscv_vse32_v_f32m2(C + 3 * ldc, a3, vl);
    __riscv_vse32_v_f32m2(C + 4 * ldc, a4, vl);
    __riscv_vse32_v_f32m2(C + 5 * ldc, a5, vl);
    __riscv_vse32_v_f32m2(C + 6 * ldc, a6, vl);
    __riscv_vse32_v_f32m2(C + 7 * ldc, a7, vl);
  }
  double dt = now_s() - t0;
  return dt;
}

static void probe_inner(int K, int reps, int unroll) {
  double dt = inner_loop(K, reps, unroll);
  double flops = (double)reps * K * 8 * 16 * 2;
  printf("P%d %-22s %7.1f ms  %6.2f GFLOP/s  (K=%d reps=%d)\n",
         unroll ? 5 : 3, unroll ? "inner k-loop unroll4" : "inner k-loop as-is",
         dt * 1e3, gflops(flops, dt), K, reps);
}

/* P4: the shipped kernel, called exactly like T.gemm calls it. */
static void probe_kernel(const char *label, int M, int N, int K, int lda, int ldb,
                         int ldc, int reps) {
  float *A = (float *)aligned_alloc(64, (size_t)M * lda * sizeof(float));
  float *B = (float *)aligned_alloc(64, (size_t)K * ldb * sizeof(float));
  float *C = (float *)aligned_alloc(64, (size_t)M * ldc * sizeof(float));
  for (long i = 0; i < (long)M * lda; ++i) A[i] = 1.0f + (i % 7) * 1e-3f;
  for (long i = 0; i < (long)K * ldb; ++i) B[i] = 1.0f + (i % 5) * 1e-3f;
  memset(C, 0, (size_t)M * ldc * sizeof(float));
  tl::rv::gemm_f32_impl(M, N, K, A, lda, B, ldb, C, ldc, 0);
  double best = 1e9;
  for (int r = 0; r < reps; ++r) {
    double t0 = now_s();
    tl::rv::gemm_f32_impl(M, N, K, A, lda, B, ldb, C, ldc, 0);
    double dt = now_s() - t0;
    if (dt < best) best = dt;
  }
  double flops = 2.0 * M * N * K;
  printf("P4 %-22s %7.2f ms  %6.2f GFLOP/s  (%dx%dx%d lda=%d ldb=%d)\n", label,
         best * 1e3, gflops(flops, best), M, N, K, lda, ldb);
  printf("     C[0]=%.3f C[last]=%.3f (sink)\n", C[0], C[M * ldc - 1]);
  free(A);
  free(B);
  free(C);
}

int main(int argc, char **argv) {
  int only = argc > 1 ? atoi(argv[1]) : 0;
  printf("OMP threads = %d\n", 1);
  if (!only || only == 1) probe_peak(0);
  if (!only || only == 2) probe_peak(1);
  if (!only || only == 3) probe_inner(256, 20000, 0);
  if (!only || only == 5) probe_inner(256, 20000, 1);
  if (!only || only == 4) {
    probe_kernel("tile 128^3", 128, 128, 128, 128, 128, 128, 60);
    probe_kernel("tile 128^3 strided", 128, 128, 128, 512, 512, 512, 60);
    probe_kernel("512^3", 512, 512, 512, 512, 512, 512, 5);
    probe_kernel("8x16x1024", 8, 16, 1024, 1024, 16, 16, 200);
  }
  return 0;
}
