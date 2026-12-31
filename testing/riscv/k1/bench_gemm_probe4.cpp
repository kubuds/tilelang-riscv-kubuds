/* Can two N-panels per k step lift the issue-bound ceiling?
 *
 * One scalar A load per vfmacc.vf is the binding constraint (see probe3):
 * X60 issues ~1 instruction/cycle and the shipped loop has 8 flw + 1 vle +
 * 8 vfmacc per k.  Sharing each scalar load between two 16-lane panels halves
 * the loads per FLOP.  Register budget: m2 accumulator = 2 registers.
 *
 *   U1  MR=8, 1 panel  (shipped shape, B stride 32)     16 acc regs
 *   U2  MR=6, 2 panels (12 accumulators)                24 acc regs
 *   U3  MR=8, 2 panels (16 accumulators)                32 acc regs + 4 bv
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
static float B[KK * 32];
static float C[8 * 32];

static double u1(int reps) {
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m2((size_t)16);
    vfloat32m2_t a0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int k = 0; k < KK; ++k) {
      vfloat32m2_t bv = __riscv_vle32_v_f32m2(B + k * 32, vl);
      a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * KK + k], bv, vl);
      a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * KK + k], bv, vl);
      a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * KK + k], bv, vl);
      a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * KK + k], bv, vl);
      a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * KK + k], bv, vl);
      a5 = __riscv_vfmacc_vf_f32m2(a5, A[5 * KK + k], bv, vl);
      a6 = __riscv_vfmacc_vf_f32m2(a6, A[6 * KK + k], bv, vl);
      a7 = __riscv_vfmacc_vf_f32m2(a7, A[7 * KK + k], bv, vl);
    }
    __riscv_vse32_v_f32m2(C, a0, vl);
    __riscv_vse32_v_f32m2(C + 32, a1, vl);
    __riscv_vse32_v_f32m2(C + 64, a2, vl);
    __riscv_vse32_v_f32m2(C + 96, a3, vl);
    __riscv_vse32_v_f32m2(C + 128, a4, vl);
    __riscv_vse32_v_f32m2(C + 160, a5, vl);
    __riscv_vse32_v_f32m2(C + 192, a6, vl);
    __riscv_vse32_v_f32m2(C + 224, a7, vl);
  }
  return now_s() - t0;
}

static double u2(int reps) { /* MR=6, 2 panels */
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m2((size_t)16);
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t p0 = z, p1 = z, p2 = z, p3 = z, p4 = z, p5 = z;
    vfloat32m2_t q0 = z, q1 = z, q2 = z, q3 = z, q4 = z, q5 = z;
    for (int k = 0; k < KK; ++k) {
      vfloat32m2_t b0 = __riscv_vle32_v_f32m2(B + k * 32, vl);
      vfloat32m2_t b1 = __riscv_vle32_v_f32m2(B + k * 32 + 16, vl);
      float s0 = A[0 * KK + k], s1 = A[1 * KK + k], s2 = A[2 * KK + k];
      float s3 = A[3 * KK + k], s4 = A[4 * KK + k], s5 = A[5 * KK + k];
      p0 = __riscv_vfmacc_vf_f32m2(p0, s0, b0, vl);
      q0 = __riscv_vfmacc_vf_f32m2(q0, s0, b1, vl);
      p1 = __riscv_vfmacc_vf_f32m2(p1, s1, b0, vl);
      q1 = __riscv_vfmacc_vf_f32m2(q1, s1, b1, vl);
      p2 = __riscv_vfmacc_vf_f32m2(p2, s2, b0, vl);
      q2 = __riscv_vfmacc_vf_f32m2(q2, s2, b1, vl);
      p3 = __riscv_vfmacc_vf_f32m2(p3, s3, b0, vl);
      q3 = __riscv_vfmacc_vf_f32m2(q3, s3, b1, vl);
      p4 = __riscv_vfmacc_vf_f32m2(p4, s4, b0, vl);
      q4 = __riscv_vfmacc_vf_f32m2(q4, s4, b1, vl);
      p5 = __riscv_vfmacc_vf_f32m2(p5, s5, b0, vl);
      q5 = __riscv_vfmacc_vf_f32m2(q5, s5, b1, vl);
    }
    __riscv_vse32_v_f32m2(C, p0, vl);
    __riscv_vse32_v_f32m2(C + 16, q0, vl);
    __riscv_vse32_v_f32m2(C + 32, p1, vl);
    __riscv_vse32_v_f32m2(C + 48, q1, vl);
    __riscv_vse32_v_f32m2(C + 64, p2, vl);
    __riscv_vse32_v_f32m2(C + 80, q2, vl);
    __riscv_vse32_v_f32m2(C + 96, p3, vl);
    __riscv_vse32_v_f32m2(C + 112, q3, vl);
    __riscv_vse32_v_f32m2(C + 128, p4, vl);
    __riscv_vse32_v_f32m2(C + 144, q4, vl);
    __riscv_vse32_v_f32m2(C + 160, p5, vl);
    __riscv_vse32_v_f32m2(C + 176, q5, vl);
  }
  return now_s() - t0;
}

static double u3(int reps) { /* MR=8, 2 panels */
  double t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    size_t vl = __riscv_vsetvl_e32m2((size_t)16);
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t p0 = z, p1 = z, p2 = z, p3 = z, p4 = z, p5 = z, p6 = z, p7 = z;
    vfloat32m2_t q0 = z, q1 = z, q2 = z, q3 = z, q4 = z, q5 = z, q6 = z, q7 = z;
    for (int k = 0; k < KK; ++k) {
      vfloat32m2_t b0 = __riscv_vle32_v_f32m2(B + k * 32, vl);
      vfloat32m2_t b1 = __riscv_vle32_v_f32m2(B + k * 32 + 16, vl);
      float s0 = A[0 * KK + k], s1 = A[1 * KK + k], s2 = A[2 * KK + k];
      float s3 = A[3 * KK + k], s4 = A[4 * KK + k], s5 = A[5 * KK + k];
      float s6 = A[6 * KK + k], s7 = A[7 * KK + k];
      p0 = __riscv_vfmacc_vf_f32m2(p0, s0, b0, vl);
      q0 = __riscv_vfmacc_vf_f32m2(q0, s0, b1, vl);
      p1 = __riscv_vfmacc_vf_f32m2(p1, s1, b0, vl);
      q1 = __riscv_vfmacc_vf_f32m2(q1, s1, b1, vl);
      p2 = __riscv_vfmacc_vf_f32m2(p2, s2, b0, vl);
      q2 = __riscv_vfmacc_vf_f32m2(q2, s2, b1, vl);
      p3 = __riscv_vfmacc_vf_f32m2(p3, s3, b0, vl);
      q3 = __riscv_vfmacc_vf_f32m2(q3, s3, b1, vl);
      p4 = __riscv_vfmacc_vf_f32m2(p4, s4, b0, vl);
      q4 = __riscv_vfmacc_vf_f32m2(q4, s4, b1, vl);
      p5 = __riscv_vfmacc_vf_f32m2(p5, s5, b0, vl);
      q5 = __riscv_vfmacc_vf_f32m2(q5, s5, b1, vl);
      p6 = __riscv_vfmacc_vf_f32m2(p6, s6, b0, vl);
      q6 = __riscv_vfmacc_vf_f32m2(q6, s6, b1, vl);
      p7 = __riscv_vfmacc_vf_f32m2(p7, s7, b0, vl);
      q7 = __riscv_vfmacc_vf_f32m2(q7, s7, b1, vl);
    }
    __riscv_vse32_v_f32m2(C, p0, vl);
    __riscv_vse32_v_f32m2(C + 16, q0, vl);
    __riscv_vse32_v_f32m2(C + 32, p1, vl);
    __riscv_vse32_v_f32m2(C + 48, q1, vl);
    __riscv_vse32_v_f32m2(C + 64, p2, vl);
    __riscv_vse32_v_f32m2(C + 80, q2, vl);
    __riscv_vse32_v_f32m2(C + 96, p3, vl);
    __riscv_vse32_v_f32m2(C + 112, q3, vl);
    __riscv_vse32_v_f32m2(C + 128, p4, vl);
    __riscv_vse32_v_f32m2(C + 144, q4, vl);
    __riscv_vse32_v_f32m2(C + 160, p5, vl);
    __riscv_vse32_v_f32m2(C + 176, q5, vl);
    __riscv_vse32_v_f32m2(C + 192, p6, vl);
    __riscv_vse32_v_f32m2(C + 208, q6, vl);
    __riscv_vse32_v_f32m2(C + 224, p7, vl);
    __riscv_vse32_v_f32m2(C + 240, q7, vl);
  }
  return now_s() - t0;
}

static void report(const char *name, double dt, int reps, int rows, int lanes) {
  double flops = (double)reps * KK * rows * lanes * 2;
  printf("%-28s %7.1f ms  %6.2f GFLOP/s\n", name, dt * 1e3, flops / dt / 1e9);
}

int main(void) {
  for (int i = 0; i < 8 * KK; ++i) A[i] = 1.0f + i * 1e-6f;
  for (int i = 0; i < KK * 32; ++i) B[i] = 1.0f + i * 1e-6f;
  const int reps = 20000;
  report("U1 MR=8 x 1 panel", u1(reps), reps, 8, 16);
  report("U2 MR=6 x 2 panels", u2(reps), reps, 6, 32);
  report("U3 MR=8 x 2 panels", u3(reps), reps, 8, 32);
  printf("sink %.1f\n", C[0] + C[31]);
  return 0;
}
