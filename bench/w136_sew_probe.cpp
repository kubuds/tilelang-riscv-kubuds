// wave 136 probe: A100 vector ALU throughput per SEW/LMUL (elements per ns).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include "spert.hpp"
static double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static void kern(spert::Context* ctx, long iters, int mode, float* out) {
  (void)ctx;
  if (mode == 0) { // e32 m2 vfadd.vv, 8 chains
    __asm__ volatile(
      "vsetvli t0, zero, e32, m2\n\t"
      "vmv.v.i v8, 0\n\t vmv.v.i v10, 0\n\t vmv.v.i v12, 0\n\t vmv.v.i v14, 0\n\t"
      "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
      "vmv.v.i v24, 1\n\t vmv.v.i v26, 1\n\t vmv.v.i v28, 1\n\t vmv.v.i v30, 1\n\t"
      "1:\n\t"
      "vfadd.vv v8, v8, v24\n\t vfadd.vv v10, v10, v26\n\t vfadd.vv v12, v12, v28\n\t vfadd.vv v14, v14, v30\n\t"
      "vfadd.vv v16, v16, v24\n\t vfadd.vv v18, v18, v26\n\t vfadd.vv v20, v20, v28\n\t vfadd.vv v22, v22, v30\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse32.v v8, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
  } else if (mode == 1) { // e16 m2 vfadd.vv, 8 chains
    __asm__ volatile(
      "vsetvli t0, zero, e16, m2\n\t"
      "vmv.v.i v8, 0\n\t vmv.v.i v10, 0\n\t vmv.v.i v12, 0\n\t vmv.v.i v14, 0\n\t"
      "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
      "vmv.v.i v24, 1\n\t vmv.v.i v26, 1\n\t vmv.v.i v28, 1\n\t vmv.v.i v30, 1\n\t"
      "1:\n\t"
      "vfadd.vv v8, v8, v24\n\t vfadd.vv v10, v10, v26\n\t vfadd.vv v12, v12, v28\n\t vfadd.vv v14, v14, v30\n\t"
      "vfadd.vv v16, v16, v24\n\t vfadd.vv v18, v18, v26\n\t vfadd.vv v20, v20, v28\n\t vfadd.vv v22, v22, v30\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse16.v v8, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
  } else if (mode == 2) { // e32 m2 vfmadd.vv, 8 chains
    __asm__ volatile(
      "vsetvli t0, zero, e32, m2\n\t"
      "vmv.v.i v8, 0\n\t vmv.v.i v10, 0\n\t vmv.v.i v12, 0\n\t vmv.v.i v14, 0\n\t"
      "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
      "vmv.v.i v24, 1\n\t vmv.v.i v26, 1\n\t vmv.v.i v28, 1\n\t vmv.v.i v30, 1\n\t"
      "1:\n\t"
      "vfmadd.vv v8, v24, v30\n\t vfmadd.vv v10, v26, v30\n\t vfmadd.vv v12, v28, v30\n\t vfmadd.vv v14, v30, v30\n\t"
      "vfmadd.vv v16, v24, v26\n\t vfmadd.vv v18, v26, v28\n\t vfmadd.vv v20, v28, v24\n\t vfmadd.vv v22, v30, v26\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse32.v v8, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
  } else if (mode == 3) { // e16 m2 vfmadd.vv, 8 chains
    __asm__ volatile(
      "vsetvli t0, zero, e16, m2\n\t"
      "vmv.v.i v8, 0\n\t vmv.v.i v10, 0\n\t vmv.v.i v12, 0\n\t vmv.v.i v14, 0\n\t"
      "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
      "vmv.v.i v24, 1\n\t vmv.v.i v26, 1\n\t vmv.v.i v28, 1\n\t vmv.v.i v30, 1\n\t"
      "1:\n\t"
      "vfmadd.vv v8, v24, v30\n\t vfmadd.vv v10, v26, v30\n\t vfmadd.vv v12, v28, v30\n\t vfmadd.vv v14, v30, v30\n\t"
      "vfmadd.vv v16, v24, v26\n\t vfmadd.vv v18, v26, v28\n\t vfmadd.vv v20, v28, v24\n\t vfmadd.vv v22, v30, v26\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse16.v v8, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
  } else if (mode == 4) { // e32 m4 vfadd.vv, 2 chains
    __asm__ volatile(
      "vsetvli t0, zero, e32, m4\n\t"
      "vmv.v.i v4, 0\n\t vmv.v.i v8, 1\n\t vmv.v.i v12, 0\n\t vmv.v.i v16, 1\n\t"
      "1:\n\t"
      "vfadd.vv v4, v4, v8\n\t vfadd.vv v12, v12, v16\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse32.v v4, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19");
  } else if (mode == 5) { // e16 m4 vfadd.vv, 2 chains
    __asm__ volatile(
      "vsetvli t0, zero, e16, m4\n\t"
      "vmv.v.i v4, 0\n\t vmv.v.i v8, 1\n\t vmv.v.i v12, 0\n\t vmv.v.i v16, 1\n\t"
      "1:\n\t"
      "vfadd.vv v4, v4, v8\n\t vfadd.vv v12, v12, v16\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse16.v v4, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19");
  } else if (mode == 6) { // f32m4 -> f16m2 vfncvt, 2 chains
    __asm__ volatile(
      "vsetvli t0, zero, e16, m2\n\t"
      "vmv.v.i v4, 0\n\t vmv.v.i v8, 0\n\t"
      "1:\n\t"
      "vfncvt.f.f.w v12, v4\n\t vfncvt.f.f.w v16, v8\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse16.v v12, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19");
  } else if (mode == 7) { // f32m2 -> f16m1 vfncvt, 4 chains
    __asm__ volatile(
      "vsetvli t0, zero, e16, m1\n\t"
      "vmv.v.i v4, 0\n\t vmv.v.i v6, 0\n\t vmv.v.i v8, 0\n\t vmv.v.i v10, 0\n\t"
      "1:\n\t"
      "vfncvt.f.f.w v12, v4\n\t vfncvt.f.f.w v13, v6\n\t vfncvt.f.f.w v14, v8\n\t vfncvt.f.f.w v15, v10\n\t"
      "addi %[it], %[it], -1\n\t bnez %[it], 1b\n\t"
      "vse16.v v12, (%[o])\n\t"
      : [it]"+r"(iters) : [o]"r"(out)
      : "cc","memory","t0","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15");
  }
}
int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  spert::StreamConfig c; c.n_cores = 1; spert::Stream st(c);
  if (!st.valid()) { printf("stream invalid\n"); return 1; }
  float *out = (float*)aligned_alloc(64, 4096);
  const long iters = argc > 1 ? atol(argv[1]) : 200000;
  const char* names[8] = {"vfadd e32m2(64)", "vfadd e16m2(128)", "vfmadd e32m2(64)", "vfmadd e16m2(128)",
                          "vfadd e32m4(128)", "vfadd e16m4(256)", "vfncvt f32m4->f16m2", "vfncvt f32m2->f16m1"};
  const double ops_per_iter[8] = {8,8,8,8,2,2,2,4};
  const double lanes[8] = {64,128,64,128,128,256,128,64};
  for (int mode = 0; mode < 8; mode++) {
    long it = iters;
    st.launch(spert::Grid{1u}, [](spert::Context* ctx, long it, int mode, float* out){ kern(ctx, it, mode, out); }, it, mode, out).sync();
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
      it = iters;
      double t0 = now_ms();
      st.launch(spert::Grid{1u}, [](spert::Context* ctx, long it, int mode, float* out){ kern(ctx, it, mode, out); }, it, mode, out).sync();
      double dt = now_ms() - t0;
      if (dt < best) best = dt;
    }
    double nops = (double)iters * ops_per_iter[mode];
    double el = nops * lanes[mode];
    printf("%-24s ns/op %.3f  elem/ns %.1f  total %.0f ms\n", names[mode], best * 1e6 / nops, el / (best * 1e6), best);
  }
  return 0;
}
