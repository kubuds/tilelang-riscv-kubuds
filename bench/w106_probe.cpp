#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "riscv/x100_ffn.h"
using namespace x100ffn;
static uint32_t rs = 12345u;
static uint32_t xr() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand() { return ((int32_t)(xr() % 2000001) - 1000000) * 1e-6f; }
int main() {
  int fails = 0;
  for (int nb = 1; nb <= 12; nb += 11) {
    int K = nb * BK;
    uint8_t * A = (uint8_t *)aligned_alloc(64, (size_t)nb * BLK_BYTES);
    uint8_t * B = (uint8_t *)aligned_alloc(64, (size_t)nb * BLK_BYTES);
    for (int t = 0; t < 3; ++t) {
      for (size_t i = 0; i < (size_t)nb * BLK_BYTES; ++i) A[i] = (uint8_t)(xr() & 0xFF), B[i] = (uint8_t)(xr() & 0xFF);
      for (int b = 0; b < nb; ++b) {
        float * sa = (float *)(A + (size_t)b * BLK_BYTES + (BK / 16) * 128);
        float * sb = (float *)(B + (size_t)b * BLK_BYTES + (BK / 16) * 128);
        for (int j = 0; j < 8; ++j) { sa[j] = 0.001f * (1 + (xr() % 40)); sb[j] = 0.001f * (1 + (xr() % 40)); }
      }
      float C1[64]; _Float16 C2[64];
      x100_gemm_m8n8_i8_blk((const int8_t *)A, (const int8_t *)B, C1, 8, BK / 16, nb);
      x100_gemm_m8n8_i8_blk_f16((const int8_t *)A, (const int8_t *)B, C2, 8, BK / 16, nb);
      int bad = 0; double mx = 0;
      for (int i = 0; i < 64; ++i) { float ref = (float)C2[i]; double d = fabs((double)ref - (double)(_Float16)C1[i]); if (d > mx) mx = d; if ((_Float16)C1[i] != C2[i]) { bad++; if (bad < 3) printf("  mis %d C1 %.6f C2 %.6f\n", i, C1[i], ref); } }
      printf("nb=%d t=%d bad=%d maxdiff=%.3g C1[0]=%.5f C2[0]=%.5f\n", nb, t, bad, mx, C1[0], (float)C2[0]);
      if (bad) fails++;
    }
    free(A); free(B);
  }
  float g[3072], u[3072], o1[3072], o2[3072];
  _Float16 g16[3072], u16[3072];
  for (int i = 0; i < 3072; ++i) { g[i] = frand() * 20.0f; u[i] = frand() * 20.0f; g16[i] = (_Float16)g[i]; u16[i] = (_Float16)u[i]; }
  silu_mul_row(g, u, o1, 3072);
  silu_mul_row_f16(g16, u16, o2, 3072);
  float gf[3072], uf[3072];
  for (int i = 0; i < 3072; ++i) { gf[i] = (float)g16[i]; uf[i] = (float)u16[i]; }
  silu_mul_row(gf, uf, g, 3072);
  int sbad = 0; float smx = 0;
  for (int i = 0; i < 3072; ++i) { if (g[i] != o2[i]) { sbad++; if (smx < fabsf(g[i]-o2[i])) smx = fabsf(g[i]-o2[i]); } }
  printf("silu_f16 bad=%d maxdiff=%.3g sample %.6f %.6f %.6f\n", sbad, smx, o1[0], o2[0], g[0]);
  printf("PROBE %s\n", (fails || sbad) ? "FAIL" : "OK");
  return (fails || sbad) ? 1 : 0;
}
