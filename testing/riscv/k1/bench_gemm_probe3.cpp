/* Fair comparison of accumulator register groups for the RVV GEMM k loop.
 *
 * probe2 measured the ablations with runtime branches inside the loop, which
 * penalised every variant.  This one is templated so MR and the load pattern
 * are compile-time constants and the generated loop is exactly what a kernel
 * would contain.
 *
 *   T1  m2 MR=8   as shipped
 *   T2  m2 MR=8   scalar loads only  (bv hoisted)
 *   T3  m2 MR=8   vector load only   (scalars constant)
 *   T4  m4 MR=4   (vl=32, panel stride 32)
 *   T5  m4 MR=6
 *   T6  m8 MR=2   (vl=64, panel stride 64)
 *   T7  m8 MR=3
 *   T8  m2 MR=8   two k steps per iteration (pair of independent bv loads)
 *
 * Data is L1-resident: A 8x256 floats (8 KB), B 256x64 floats (64 KB, only the
 * first 64 KB touched).  Each variant does the same 8 rows x vl lanes of work.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "tl_templates/riscv/riscv.h"

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static const int KK = 256;
static float A[8 * KK];
static float B[KK * 64];
static float C[8 * 64];

/* ---- m2, MR=8; LOADS: 0 both, 1 scalars only, 2 vector only, 3 doubled k ---- */
template <int LOADS>
static double t_m2(int reps) {
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m2((size_t)16);
    vfloat32m2_t a0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    const float *r0 = A, *r1 = A + KK, *r2 = A + 2 * KK, *r3 = A + 3 * KK;
    const float *r4 = A + 4 * KK, *r5 = A + 5 * KK, *r6 = A + 6 * KK,
                *r7 = A + 7 * KK;
    vfloat32m2_t bvh = __riscv_vle32_v_f32m2(B, vl);
    if (LOADS == 3) {
      for (int k = 0; k < KK; k += 2) {
        vfloat32m2_t b0 = __riscv_vle32_v_f32m2(B + k * 64, vl);
        vfloat32m2_t b1 = __riscv_vle32_v_f32m2(B + (k + 1) * 64, vl);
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
      }
    } else {
      for (int k = 0; k < KK; ++k) {
        vfloat32m2_t bv = (LOADS == 2) ? bvh : __riscv_vle32_v_f32m2(B + k * 64, vl);
        float s0 = (LOADS == 1) ? 1.0f : r0[k];
        float s1 = (LOADS == 1) ? 1.1f : r1[k];
        float s2 = (LOADS == 1) ? 1.2f : r2[k];
        float s3 = (LOADS == 1) ? 1.3f : r3[k];
        float s4 = (LOADS == 1) ? 1.4f : r4[k];
        float s5 = (LOADS == 1) ? 1.5f : r5[k];
        float s6 = (LOADS == 1) ? 1.6f : r6[k];
        float s7 = (LOADS == 1) ? 1.7f : r7[k];
        a0 = __riscv_vfmacc_vf_f32m2(a0, s0, bv, vl);
        a1 = __riscv_vfmacc_vf_f32m2(a1, s1, bv, vl);
        a2 = __riscv_vfmacc_vf_f32m2(a2, s2, bv, vl);
        a3 = __riscv_vfmacc_vf_f32m2(a3, s3, bv, vl);
        a4 = __riscv_vfmacc_vf_f32m2(a4, s4, bv, vl);
        a5 = __riscv_vfmacc_vf_f32m2(a5, s5, bv, vl);
        a6 = __riscv_vfmacc_vf_f32m2(a6, s6, bv, vl);
        a7 = __riscv_vfmacc_vf_f32m2(a7, s7, bv, vl);
      }
    }
    __riscv_vse32_v_f32m2(C, a0, vl);
    __riscv_vse32_v_f32m2(C + 64, a1, vl);
    __riscv_vse32_v_f32m2(C + 128, a2, vl);
    __riscv_vse32_v_f32m2(C + 192, a3, vl);
    __riscv_vse32_v_f32m2(C + 256, a4, vl);
    __riscv_vse32_v_f32m2(C + 320, a5, vl);
    __riscv_vse32_v_f32m2(C + 384, a6, vl);
    __riscv_vse32_v_f32m2(C + 448, a7, vl);
  }
  return now_s() - t0;
}

template <int MR>
static double t_m4(int reps) {
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)32);
    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    vfloat32m4_t a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
    for (int k = 0; k < KK; ++k) {
      vfloat32m4_t bv = __riscv_vle32_v_f32m4(B + k * 64, vl);
      a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * KK + k], bv, vl);
      a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * KK + k], bv, vl);
      if (MR > 2) a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * KK + k], bv, vl);
      if (MR > 3) a3 = __riscv_vfmacc_vf_f32m4(a3, A[3 * KK + k], bv, vl);
      if (MR > 4) a4 = __riscv_vfmacc_vf_f32m4(a4, A[4 * KK + k], bv, vl);
      if (MR > 5) a5 = __riscv_vfmacc_vf_f32m4(a5, A[5 * KK + k], bv, vl);
    }
    __riscv_vse32_v_f32m4(C, a0, vl);
    __riscv_vse32_v_f32m4(C + 64, a1, vl);
    __riscv_vse32_v_f32m4(C + 128, a2, vl);
    __riscv_vse32_v_f32m4(C + 192, a3, vl);
    __riscv_vse32_v_f32m4(C + 256, a4, vl);
    __riscv_vse32_v_f32m4(C + 320, a5, vl);
  }
  return now_s() - t0;
}

template <int MR>
static double t_m8(int reps) {
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m8((size_t)64);
    vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    vfloat32m8_t a1 = a0, a2 = a0;
    for (int k = 0; k < KK; ++k) {
      vfloat32m8_t bv = __riscv_vle32_v_f32m8(B + k * 64, vl);
      a0 = __riscv_vfmacc_vf_f32m8(a0, A[0 * KK + k], bv, vl);
      a1 = __riscv_vfmacc_vf_f32m8(a1, A[1 * KK + k], bv, vl);
      if (MR > 2) a2 = __riscv_vfmacc_vf_f32m8(a2, A[2 * KK + k], bv, vl);
    }
    __riscv_vse32_v_f32m8(C, a0, vl);
    __riscv_vse32_v_f32m8(C + 64, a1, vl);
    __riscv_vse32_v_f32m8(C + 128, a2, vl);
  }
  return now_s() - t0;
}

static void report(const char *name, double dt, int reps, int rows, int lanes) {
  double flops = (double)reps * KK * rows * lanes * 2;
  printf("%-28s %7.1f ms  %6.2f GFLOP/s\n", name, dt * 1e3, flops / dt / 1e9);
}

int main(void) {
  for (int i = 0; i < 8 * KK; ++i) A[i] = 1.0f + i * 1e-6f;
  for (int i = 0; i < KK * 64; ++i) B[i] = 1.0f + i * 1e-6f;
  const int reps = 20000;
  report("T1 m2 MR=8 as shipped", t_m2<0>(reps), reps, 8, 16);
  report("T2 m2 MR=8 scalars only", t_m2<1>(reps), reps, 8, 16);
  report("T3 m2 MR=8 vector only", t_m2<2>(reps), reps, 8, 16);
  report("T4 m4 MR=4", t_m4<4>(reps), reps, 4, 32);
  report("T5 m4 MR=6", t_m4<6>(reps), reps, 6, 32);
  report("T6 m8 MR=2", t_m8<2>(reps), reps, 2, 64);
  report("T7 m8 MR=3", t_m8<3>(reps), reps, 3, 64);
  report("T8 m2 MR=8 k unroll 2", t_m2<3>(reps / 2), reps / 2, 8, 16);
  printf("sink %.1f\n", C[0] + C[63]);
  return 0;
}
