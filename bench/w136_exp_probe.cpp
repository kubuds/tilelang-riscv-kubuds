// wave 136 probe: f32 softmax exp pair-loop vs an f16 (e16m2) variant, timing + P diff.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <cmath>
#include <riscv_vector.h>
#include "spert.hpp"
typedef _Float16 f16;
static double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static constexpr float TL_SC2 = 0.12751743082459868f;
static constexpr float TL_C0 = 0.054602537f, TL_C1 = 0.241924296f, TL_C2 = 0.693316513f;

static void kern(spert::Context* ctx, long iters, int arm, const float* Sin, f16* Pout) {
  auto sb = ctx->shared_buffer();
  char* base = (char*)sb.data;
  float* s = (float*)(base + 0);             // 8 KB S (32 rows x 64 keys)
  f16* pt = (f16*)(base + 8192);             // 4 KB P
  float* ms = (float*)(base + 12288);        // 64 floats mv (8 rows x 8 lanes)
  memcpy(s, Sin, 8192);
  memset(pt, 0, 4096);
  const size_t vl = 64;
  float mvs[4][64];
  for (int H0 = 0; H0 < 4; H0++) {
    float mx = -1e30f;
    for (int j = 0; j < 8; j++)
      for (int i = 0; i < 64; i++) {
        float x = s[(j >> 1) * 512 + H0 * 128 + (j & 1) * 64 + i] * TL_SC2;
        if (x > mx) mx = x;
      }
    for (int i = 0; i < 64; i++) mvs[H0][i] = mx - 3.0f;
  }
  memcpy(ms, mvs[0], 256);
  for (long it = 0; it < iters; it++) {
    for (int H = 0; H < 4; H++) {
      memcpy(ms, mvs[H], 256);
      if (arm == 0) {
        vfloat32m2_t mv = __riscv_vle32_v_f32m2(ms, vl);
        const vfloat32m2_t vsc2 = __riscv_vfmv_v_f_f32m2(TL_SC2, vl);
        const vfloat32m2_t negmv = __riscv_vfneg_v_f32m2(mv, vl);
        const vfloat32m2_t vc1 = __riscv_vfmv_v_f_f32m2(TL_C1, vl);
        const vfloat32m2_t vc2 = __riscv_vfmv_v_f_f32m2(TL_C2, vl);
        const vfloat32m2_t vc3 = __riscv_vfmv_v_f_f32m2(1.0f, vl);
        vfloat32m2_t psum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        const float* sjp = s + H * 128;
        f16* ptp = pt + H * 64;
        for (int j = 0; j < 8; j += 2, sjp += 512, ptp += 512) {
          vfloat32m2_t z0 = __riscv_vfmadd_vv_f32m2(__riscv_vle32_v_f32m2(sjp, vl), vsc2, negmv, vl);
          vfloat32m2_t z1 = __riscv_vfmadd_vv_f32m2(__riscv_vle32_v_f32m2(sjp + 64, vl), vsc2, negmv, vl);
          z0 = __riscv_vfmax_vf_f32m2(z0, -120.0f, vl);
          z1 = __riscv_vfmax_vf_f32m2(z1, -120.0f, vl);
          vfloat32m2_t t0 = __riscv_vfadd_vf_f32m2(z0, 12582912.0f, vl);
          vfloat32m2_t t1 = __riscv_vfadd_vf_f32m2(z1, 12582912.0f, vl);
          vfloat32m2_t f0 = __riscv_vfsub_vv_f32m2(z0, __riscv_vfsub_vf_f32m2(t0, 12582912.0f, vl), vl);
          vfloat32m2_t f1 = __riscv_vfsub_vv_f32m2(z1, __riscv_vfsub_vf_f32m2(t1, 12582912.0f, vl), vl);
          vint32m2_t e0 = __riscv_vsll_vx_i32m2(__riscv_vreinterpret_v_f32m2_i32m2(t0), 23, vl);
          vint32m2_t e1 = __riscv_vsll_vx_i32m2(__riscv_vreinterpret_v_f32m2_i32m2(t1), 23, vl);
          vfloat32m2_t p0 = __riscv_vfmv_v_f_f32m2(TL_C0, vl);
          vfloat32m2_t p1 = __riscv_vfmv_v_f_f32m2(TL_C0, vl);
          p0 = __riscv_vfmadd_vv_f32m2(p0, f0, vc1, vl);
          p1 = __riscv_vfmadd_vv_f32m2(p1, f1, vc1, vl);
          p0 = __riscv_vfmadd_vv_f32m2(p0, f0, vc2, vl);
          p1 = __riscv_vfmadd_vv_f32m2(p1, f1, vc2, vl);
          p0 = __riscv_vfmadd_vv_f32m2(p0, f0, vc3, vl);
          p1 = __riscv_vfmadd_vv_f32m2(p1, f1, vc3, vl);
          p0 = __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vadd_vv_i32m2(
              __riscv_vreinterpret_v_f32m2_i32m2(p0), e0, vl));
          p1 = __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vadd_vv_i32m2(
              __riscv_vreinterpret_v_f32m2_i32m2(p1), e1, vl));
          psum = __riscv_vfadd_vv_f32m2(psum, p0, vl);
          psum = __riscv_vfadd_vv_f32m2(psum, p1, vl);
          vfloat16m1_t q0 = __riscv_vfncvt_f_f_w_f16m1(p0, vl);
          vfloat16m1_t q1 = __riscv_vfncvt_f_f_w_f16m1(p1, vl);
          __riscv_vse16_v_f16m1(ptp, q0, vl);
          __riscv_vse16_v_f16m1(ptp + 256, q1, vl);
        }
        __riscv_vse32_v_f32m2(ms + 64, psum, vl);
      } else {
        const size_t vl4 = 128, vl2 = 128;
        vfloat32m2_t mv = __riscv_vle32_v_f32m2(ms, vl);
        vfloat16m1_t mv16 = __riscv_vfncvt_f_f_w_f16m1(__riscv_vfneg_v_f32m2(mv, vl), vl);
        // duplicate into 128 halves via a 128-half scratch on TCM tail
        f16* sc = (f16*)(base + 13056);
        __riscv_vse16_v_f16m1(sc, mv16, vl);
        __riscv_vse16_v_f16m1(sc + 64, mv16, vl);
        vfloat16m2_t negmv16 = __riscv_vle16_v_f16m2(sc, vl2);
        const vfloat16m2_t vsc2h = __riscv_vfmv_v_f_f16m2((f16)TL_SC2, vl2);
        const vfloat16m2_t vc1h = __riscv_vfmv_v_f_f16m2((f16)TL_C1, vl2);
        const vfloat16m2_t vc2h = __riscv_vfmv_v_f_f16m2((f16)TL_C2, vl2);
        const vfloat16m2_t vc3h = __riscv_vfmv_v_f_f16m2((f16)1.0f, vl2);
        vfloat32m4_t psum4 = __riscv_vfmv_v_f_f32m4(0.0f, vl4);
        const float* sjp = s + H * 128;
        f16* ptp = pt + H * 64;
        for (int j = 0; j < 8; j += 2, sjp += 512, ptp += 512) {
          vfloat32m4_t s4 = __riscv_vle32_v_f32m4(sjp, vl4);
          vfloat16m2_t s16 = __riscv_vfncvt_f_f_w_f16m2(s4, vl4);
          vfloat16m2_t z = __riscv_vfmadd_vv_f16m2(s16, vsc2h, negmv16, vl2);
          z = __riscv_vfmax_vf_f16m2(z, (f16)-24.0f, vl2);
          vfloat16m2_t t = __riscv_vfadd_vf_f16m2(z, (f16)1536.0f, vl2);
          vfloat16m2_t n = __riscv_vfsub_vf_f16m2(t, (f16)1536.0f, vl2);
          vfloat16m2_t fr = __riscv_vfsub_vv_f16m2(z, n, vl2);
          vfloat16m2_t p = __riscv_vfmv_v_f_f16m2((f16)TL_C0, vl2);
          p = __riscv_vfmadd_vv_f16m2(p, fr, vc1h, vl2);
          p = __riscv_vfmadd_vv_f16m2(p, fr, vc2h, vl2);
          p = __riscv_vfmadd_vv_f16m2(p, fr, vc3h, vl2);
          vint16m2_t tb = __riscv_vreinterpret_v_f16m2_i16m2(t);
          vint16m2_t nb = __riscv_vand_vx_i16m2(tb, (int16_t)0x3FF, vl2);
          nb = __riscv_vsub_vx_i16m2(nb, (int16_t)512, vl2);
          vbool8_t ok = __riscv_vmsge_vx_i16m2_b8(nb, (int16_t)-13, vl2);
          vint16m2_t e = __riscv_vsll_vx_i16m2(nb, 10, vl2);
          vint16m2_t res = __riscv_vadd_vv_i16m2(__riscv_vreinterpret_v_f16m2_i16m2(p), e, vl2);
          res = __riscv_vmerge_vvm_i16m2(__riscv_vmv_v_x_i16m2(0, vl2), res, ok, vl2);
          vfloat16m2_t pf = __riscv_vreinterpret_v_i16m2_f16m2(res);
          vfloat32m4_t p4 = __riscv_vfwcvt_f_f_v_f32m4(pf, vl2);
          psum4 = __riscv_vfadd_vv_f32m4(psum4, p4, vl4);
          vfloat16m1_t q0 = __riscv_vget_v_f16m2_f16m1(pf, 0);
          vfloat16m1_t q1 = __riscv_vget_v_f16m2_f16m1(pf, 1);
          __riscv_vse16_v_f16m1(ptp, q0, vl);
          __riscv_vse16_v_f16m1(ptp + 256, q1, vl);
        }
        vfloat32m2_t lo = __riscv_vget_v_f32m4_f32m2(psum4, 0);
        vfloat32m2_t hi = __riscv_vget_v_f32m4_f32m2(psum4, 1);
        __riscv_vse32_v_f32m2(ms + 64, __riscv_vfadd_vv_f32m2(lo, hi, vl), vl);
      }
    }
  }
  memcpy(Pout, pt, 4096);
}
int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  long iters = argc > 1 ? atol(argv[1]) : 2000;
  spert::StreamConfig c; c.n_cores = 1; spert::Stream st(c);
  if (!st.valid()) { printf("stream invalid\n"); return 1; }
  uint32_t rng = 7;
  auto fr = [&]() { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) * (1.0f / 16777216.0f) - 0.5f); };
  float* Sin = (float*)aligned_alloc(64, 8192);
  for (int i = 0; i < 2048; i++) Sin[i] = fr() * 60.0f;   // S in [-30, 30]
  f16 *P0 = (f16*)aligned_alloc(64, 4096), *P1 = (f16*)aligned_alloc(64, 4096);
  for (int arm = 0; arm < 2; arm++) {
    long it = iters;
    st.launch(spert::Grid{1u}, [](spert::Context* ctx, long it, int arm, const float* Sin, f16* Pout){ kern(ctx, it, arm, Sin, Pout); }, it, arm, Sin, arm ? P1 : P0).sync();
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
      double t0 = now_ms();
      st.launch(spert::Grid{1u}, [](spert::Context* ctx, long it, int arm, const float* Sin, f16* Pout){ kern(ctx, it, arm, Sin, Pout); }, it, arm, Sin, arm ? P1 : P0).sync();
      double dt = now_ms() - t0;
      if (dt < best) best = dt;
    }
    double per_pass = best * 1e6 / iters;  // ns per pass = 4 groups x 4 pairs
    printf("arm %d: %.1f ms for %ld passes = %.2f ns/pass (32x64 exp)  %.2f ns per (8x64) group\n",
           arm, best, iters, per_pass, per_pass / 4.0);
  }
  int diff = 0, maxulp = 0; double maxrel = 0; long n = 0;
  for (int i = 0; i < 2048; i++) {
    uint16_t a, b; memcpy(&a, P0 + i, 2); memcpy(&b, P1 + i, 2);
    if (a != b) { diff++; int d = abs((int)a - (int)b); if (d > maxulp) maxulp = d; }
    float fa = (float)P0[i], fb = (float)P1[i];
    if (fa > 1e-4f) { double r = fabs(fb - fa) / fa; if (r > maxrel) maxrel = r; }
    n++;
  }
  printf("P diff: %d / %ld (%.2f%%), max ulp %d, max rel %.3e\n", diff, n, 100.0 * diff / n, maxulp, maxrel);
  return 0;
}
