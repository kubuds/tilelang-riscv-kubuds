/* K1 probe: does the M=8 batched Q8 GEMV actually amortise the weight stream?
 *
 * Times eight M=1 calls (tl_riscv_gemv_q8) against one M=8 call
 * (tl_riscv_gemv_q8_m8) on the same weights, for the two shapes that dominate
 * prefill (qkv/o: 2048x1024, gate/up: 3072x1024).  Thread count comes from
 * OMP_NUM_THREADS.
 *
 * Build (on the board, from the repo root):
 *   gcc -O3 -march=rv64gcv -fopenmp -Isrc testing/riscv/k1/bench_gemv_m1_m8.c -o /tmp/bench_gemv
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tl_templates/riscv/llm.h"

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void run(int N, int K) {
  const int reps = 50;
  uint8_t *q = (uint8_t *)aligned_alloc(4096, (size_t)N * K);
  uint8_t *s = (uint8_t *)aligned_alloc(4096, (size_t)N * (K / 32) * 2);
  float *x8 = (float *)aligned_alloc(64, (size_t)8 * K * 4);
  float *y = (float *)aligned_alloc(64, (size_t)8 * N * 4);
  memset(q, 1, (size_t)N * K);
  for (size_t i = 0; i < (size_t)N * (K / 32); ++i) ((uint16_t *)s)[i] = 0x2C00;
  for (int i = 0; i < 8 * K; ++i) x8[i] = 0.01f * (i % 7);

  /* warmup */
  for (int m = 0; m < 8; ++m)
    tl_riscv_gemv_q8(N, K, q, s, x8 + m * K, y + m * N);
  tl_riscv_gemv_q8_m8(N, K, q, s, x8, y);

  double t0 = now();
  for (int r = 0; r < reps; ++r)
    for (int m = 0; m < 8; ++m)
      tl_riscv_gemv_q8(N, K, q, s, x8 + m * K, y + m * N);
  double d1 = now() - t0;

  t0 = now();
  for (int r = 0; r < reps; ++r) tl_riscv_gemv_q8_m8(N, K, q, s, x8, y);
  double d8 = now() - t0;

  double bytes = (double)reps * N * K;
  printf("N=%d K=%d  thread=%s  |  8xM=1 %.1f ms (%.2f GB/s eff)  "
         "|  M=8 %.1f ms (%.2f GB/s)  |  8xM=1 / M=8 = %.2fx\n",
         N, K, getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "1",
         d1 * 1e3, bytes * 8 / d1 / 1e9, d8 * 1e3, bytes / d8 / 1e9, d1 / d8);
  free(q);
  free(s);
  free(x8);
  free(y);
}

int main(void) {
  run(2048, 1024);
  run(3072, 1024);
  return 0;
}
