// w15_probe.cpp - 16-row A-tile smt.vfwmadot check (wave 15).
// Reference: the shipped 8-row kernels (qk_block_e / pv_block) run twice.
// Candidate: 16-row versions with two A registers (v2, v3), 4 B tiles per pass.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <riscv_vector.h>
#include "spert.hpp"
// pulls in qk_block_e / pv_block / pack_q64_e / pack_k_e / pack_v_e and the engine entry
#include "/work/mahiru/src/tl/tilelang-0.1.15/riscv/prefill_attn_smt.cpp"

static double tnow() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

static float g_sref[1024];   // [half][j][64]
static float g_s16[1024];    // [pass][half][j][64]
static float g_oref[2048];   // [half][ds][64]
static float g_o16[2048];    // [half][ds][64]
static f16 g_qp[8192], g_kp[8192], g_vt[8192], g_p16[1024], g_p8[1024];
static double g_t[4];        // qk8 qk16 pv8 pv16 ms (200 reps)
static int g_rc = 0;

// 16-row QK: A halves in v2 (rows 0-7) and v3 (rows 8-15); per pass 4 key tiles
// (v8..v11, one e16 m4 load); D = 4 tiles x 2 halves = v16..v31.
static inline void w15_qk16(const f16 *q, const f16 *k, long kstride, float *s16) {
    for (int pass = 0; pass < 2; pass++) {
        const f16 *kp = k + pass * 256;
        const f16 *qp = q;
        float *sp = s16 + pass * 512;
        long cnt = 16;
        __asm__ volatile(
            "vsetvli t0, zero, e32, m2\n\t"
            "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
            "vmv.v.i v24, 0\n\t vmv.v.i v26, 0\n\t vmv.v.i v28, 0\n\t vmv.v.i v30, 0\n\t"
            "1:\n\t"
            "vsetvli t0, zero, e16, m4\n\t"
            "vle16.v v8, (%[k])\n\t"
            "vsetvli t0, zero, e16, m1\n\t"
            "vle16.v v2, (%[q])\n\t"
            "addi t1, %[q], 128\n\t"
            "vle16.v v3, (t1)\n\t"
            "smt.vfwmadot v16, v2, v8\n\t"
            "smt.vfwmadot v18, v2, v9\n\t"
            "smt.vfwmadot v20, v2, v10\n\t"
            "smt.vfwmadot v22, v2, v11\n\t"
            "smt.vfwmadot v24, v3, v8\n\t"
            "smt.vfwmadot v26, v3, v9\n\t"
            "smt.vfwmadot v28, v3, v10\n\t"
            "smt.vfwmadot v30, v3, v11\n\t"
            "add %[k], %[k], %[ks]\n\t"
            "add %[q], %[q], 1024\n\t"
            "addi %[cnt], %[cnt], -1\n\t"
            "bnez %[cnt], 1b\n\t"
            "vsetvli t0, zero, e32, m2\n\t"
            "vse32.v v16, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v18, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v20, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v22, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v24, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v26, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v28, (%[s])\n\t" "addi %[s], %[s], 256\n\t"
            "vse32.v v30, (%[s])\n\t"
            : [k]"+r"(kp), [q]"+r"(qp), [cnt]"+r"(cnt), [s]"+r"(sp)
            : [ks]"r"(kstride)
            : "cc","memory","t0","t1",
              "v2","v3","v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31");
    }
}

// 16-row PV: P tiles [kg][half][64]; 4 Vt tiles (v8..v11) per pass; two O accs.
static inline void w15_pv16(const f16 *p, const f16 *v, float *o0, float *o1) {
    const f16 *pp = p, *vv = v;
    float *a0 = o0, *a1 = o1;
    long cnt = 8;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2\n\t"
        "vle32.v v16, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
        "vle32.v v18, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
        "vle32.v v20, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
        "vle32.v v22, (%[o0])\n\t" "addi %[o0], %[o0], -768\n\t"
        "vle32.v v24, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
        "vle32.v v26, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
        "vle32.v v28, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
        "vle32.v v30, (%[o1])\n\t" "addi %[o1], %[o1], -768\n\t"
        "1:\n\t"
        "vsetvli t0, zero, e16, m4\n\t"
        "vle16.v v8, (%[v])\n\t"
        "vsetvli t0, zero, e16, m1\n\t"
        "vle16.v v2, (%[p])\n\t"
        "addi t1, %[p], 128\n\t"
        "vle16.v v3, (t1)\n\t"
        "smt.vfwmadot v16, v2, v8\n\t"
        "smt.vfwmadot v18, v2, v9\n\t"
        "smt.vfwmadot v20, v2, v10\n\t"
        "smt.vfwmadot v22, v2, v11\n\t"
        "smt.vfwmadot v24, v3, v8\n\t"
        "smt.vfwmadot v26, v3, v9\n\t"
        "smt.vfwmadot v28, v3, v10\n\t"
        "smt.vfwmadot v30, v3, v11\n\t"
        "addi %[v], %[v], 1024\n\t" "addi %[v], %[v], 1024\n\t"
        "addi %[p], %[p], 256\n\t"
        "addi %[cnt], %[cnt], -1\n\t"
        "bnez %[cnt], 1b\n\t"
        "vsetvli t0, zero, e32, m2\n\t"
        "vse32.v v16, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
        "vse32.v v18, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
        "vse32.v v20, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
        "vse32.v v22, (%[o0])\n\t"
        "vse32.v v24, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
        "vse32.v v26, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
        "vse32.v v28, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
        "vse32.v v30, (%[o1])\n\t"
        : [v]"+r"(vv), [p]"+r"(pp), [cnt]"+r"(cnt), [o0]"+r"(a0), [o1]"+r"(a1)
        :
        : "cc","memory","t0","t1",
          "v2","v3","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}

static void run_tests() {
    // correctness: reference vs 16-row
    qk_block_e(g_qp, g_kp, 8 * 128, 1024, g_sref);
    qk_block_e(g_qp + 64, g_kp, 8 * 128, 1024, g_sref + 512);
    w15_qk16(g_qp, g_kp, 8 * 128, g_s16);
    for (int h = 0; h < 2; h++) {
        pv_block(g_p8 + h * 512, g_vt, g_oref + h * 1024);
        pv_block(g_p8 + h * 512, g_vt + 512, g_oref + h * 1024 + 512);
    }
    for (int pass = 0; pass < 4; pass++)
        w15_pv16(g_p16, g_vt + pass * 256, g_o16 + pass * 256, g_o16 + 1024 + pass * 256);
    // timings (200 reps each)
    const int R = 200;
    double t0 = tnow();
    for (int r = 0; r < R; r++) {
        qk_block_e(g_qp, g_kp, 8 * 128, 1024, g_sref);
        qk_block_e(g_qp + 64, g_kp, 8 * 128, 1024, g_sref + 512);
    }
    double t1 = tnow();
    for (int r = 0; r < R; r++) w15_qk16(g_qp, g_kp, 8 * 128, g_s16);
    double t2 = tnow();
    for (int r = 0; r < R; r++)
        for (int h = 0; h < 2; h++) {
            pv_block(g_p8 + h * 512, g_vt, g_oref + h * 1024);
            pv_block(g_p8 + h * 512, g_vt + 512, g_oref + h * 1024 + 512);
        }
    double t3 = tnow();
    for (int r = 0; r < R; r++)
        for (int pass = 0; pass < 4; pass++)
            w15_pv16(g_p16, g_vt + pass * 256, g_o16 + pass * 256, g_o16 + 1024 + pass * 256);
    double t4 = tnow();
    g_t[0] = (t1 - t0) / R; g_t[1] = (t2 - t1) / R;
    g_t[2] = (t3 - t2) / R; g_t[3] = (t4 - t3) / R;
    g_rc = 1;
}

static uint64_t rs2 = 88172645463325252ull;
static float rnd2() { rs2 ^= rs2 << 13; rs2 ^= rs2 >> 7; rs2 ^= rs2 << 17; return ((int32_t)(rs2 >> 40) / 8388608.0f); }

int main() {
    // Q: 64 rows x 128 (pack_q64_e wants 64), K/V: 64 keys x 128
    static f16 Q[64 * 128], K[64 * 128], V[64 * 128];
    static float P[16 * 64];
    for (int i = 0; i < 64 * 128; i++) { Q[i] = (f16)rnd2(); K[i] = (f16)rnd2(); V[i] = (f16)rnd2(); }
    for (int i = 0; i < 16 * 64; i++) P[i] = rnd2();
    init_idx();
    pack_q64_e(Q, 64, 0, 0, g_qp);
    pack_k_e(K, 64, 0, g_kp);
    pack_v_e(V, 64, 0, g_vt);
    for (int kg = 0; kg < 8; kg++)
        for (int h = 0; h < 2; h++)
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k++) {
                    g_p16[(kg * 2 + h) * 64 + r * 8 + k] = (f16)P[(h * 8 + r) * 64 + kg * 8 + k];
                    g_p8[h * 512 + kg * 64 + r * 8 + k] = (f16)P[(h * 8 + r) * 64 + kg * 8 + k];
                }
    spert::StreamConfig c; c.n_cores = 4; spert::Stream st(c);
    printf("stream valid=%d\n", (int)st.valid());
    if (!st.valid()) return 1;
    auto fut = st.launch(spert::Grid{4u}, [](spert::Context * ctx) {
        if (ctx->program_id(0) == 0) run_tests();
    });
    fut.sync();
    if (!g_rc) { printf("kernel did not run\n"); return 1; }

    // QK compare
    double qmax = 0; long qbad = 0; float qrefmax = 0;
    for (int h = 0; h < 2; h++)
        for (int j = 0; j < 8; j++) {
            const float *a = g_sref + h * 512 + j * 64;
            const float *b = g_s16 + (j >> 2) * 512 + h * 256 + (j & 3) * 64;
            for (int i = 0; i < 64; i++) {
                double d = fabs((double)a[i] - (double)b[i]);
                if (d > qmax) qmax = d;
                if (d > 1e-3) qbad++;
                if (fabs(a[i]) > qrefmax) qrefmax = fabsf(a[i]);
            }
        }
    printf("QK  ref_max=%.4f maxabs=%.3e bad(>1e-3)=%ld\n", qrefmax, qmax, qbad);
    // print a couple of values for the record
    printf("QK  ref h0 j0: %.4f %.4f %.4f | new: %.4f %.4f %.4f\n",
           g_sref[0], g_sref[1], g_sref[9], g_s16[0], g_s16[1], g_s16[9]);
    printf("QK  ref h1 j7: %.4f %.4f | new: %.4f %.4f\n",
           g_sref[512 + 7 * 64], g_sref[512 + 7 * 64 + 1],
           g_s16[512 + 256 + 3 * 64], g_s16[512 + 256 + 3 * 64 + 1]);
    // PV compare
    double pmax = 0; long pbad = 0; float pmaxv = 0;
    for (int h = 0; h < 2; h++)
        for (int ds = 0; ds < 16; ds++)
            for (int i = 0; i < 64; i++) {
                const float a = g_oref[h * 1024 + ds * 64 + i];
                const float b = g_o16[h * 1024 + ds * 64 + i];
                double d = fabs((double)a - (double)b);
                if (d > pmax) pmax = d;
                if (d > 1e-3) pbad++;
                if (fabsf(a) > pmaxv) pmaxv = fabsf(a);
            }
    printf("PV  ref_max=%.4f maxabs=%.3e bad(>1e-3)=%ld\n", pmaxv, pmax, pbad);
    printf("qk8 %.3f ms  qk16 %.3f ms (%.2fx)   pv8 %.3f ms  pv16 %.3f ms (%.2fx)\n",
           g_t[0], g_t[1], g_t[0] / g_t[1], g_t[2], g_t[3], g_t[2] / g_t[3]);
    return 0;
}
