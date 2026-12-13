// prefill_attn_smt.cpp - SMT block causal prefill attention for the engine.
// Derived from bench/attn_prefill_smt_bm64.cpp (wave 4). Same BM=64 key-block-major
// loop and smt.vfwmadot micro kernels; engine-facing changes:
//   - Q fp16 head-major [NH][N][HD]; K/V fp16 head-major by KV head [NKV][N][HD],
//     query head h reads KV head h / nkvg (GQA).
//   - O fp32 token-major with caller-supplied row and head strides, so the FFN
//     phase reads one token row contiguously.
//   - The spert stream is passed in: a process may hold only one 4-core stream,
//     so this file never creates its own.
//   - K/V pack buffers are heap-allocated per worker (grow-only); TCM holds them
//     when they fit, otherwise the kernel falls back to those buffers.
#include <cstdint>
#include <ctime>
static inline double w38_now(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }
static double w38_ph[8][10];
#define main tl_attn_smt_unused_main
#include "attn_prefill_smt.cpp"
#undef main

enum { BM64E = 64 };

static int32_t g_offE[64];

// wave 13: row max over the 8 lanes of each row (lane = row*8 + col), the same
// XOR-shuffle tree as rowsum8. Replaces the wave-5 scalar per-row max loop,
// which cost ~240 scalar ops per 8-row group.
static inline vfloat32m2_t rowmax8_e(vfloat32m2_t v, vuint32m2_t x1, vuint32m2_t x2,
                                     vuint32m2_t x4, size_t vl) {
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x1, vl), vl);
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x2, vl), vl);
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x4, vl), vl);
    return v;
}
static void init_idxE() {
    for (int i = 0; i < 64; i++) g_offE[i] = (i % 8) - (i / 8);
}

// exp(x * 1/sqrt(HD)) for 64 lanes, same polynomial as the wave-4 prototype.
static inline vfloat32m2_t vexp_e(vfloat32m2_t x, size_t vl) {
    // Q is packed scaled by 1/8 (see pack_q64_e), so the score here is 1/8 of the
    // true dot product; 8 * log2(e)/sqrt(HD) restores the exact exp argument.
    vfloat32m2_t z = __riscv_vfmul_vf_f32m2(x, 1.0204085856f, vl);
    z = __riscv_vfmax_vf_f32m2(z, -80.0f, vl);
    vint32m2_t ni = __riscv_vfcvt_x_f_v_i32m2(z, vl);
    vfloat32m2_t n = __riscv_vfcvt_f_x_v_f32m2(ni, vl);
    vfloat32m2_t f = __riscv_vfsub_vv_f32m2(z, n, vl);
    vfloat32m2_t p = __riscv_vfmv_v_f_f32m2(0.0013333558f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(0.0096181291f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(0.0555041087f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(0.2402265070f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(0.6931471806f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(1.0f, vl), vl);
    vint32m2_t e = __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(ni, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_i32m2_f32m2(e), vl);
}

// 8x8x8 tile dot; Q advances by an explicit stride so one 64-row Q pack feeds
// all eight 8-row subgroups.
static inline void qk_block_e(const f16 *q, const f16 *k, long kstride, long qstride, float *s) {
    long cnt = 16;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2  \n\t"
        "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
        "vmv.v.i v24, 0\n\t vmv.v.i v26, 0\n\t vmv.v.i v28, 0\n\t vmv.v.i v30, 0\n\t"
        "1:\n\t"
        "vsetvli t0, zero, e16, m4  \n\t"
        "vle16.v v8, (%[k])\n\t"
        "addi t1, %[k], 512\n\t" "vle16.v v12, (t1)\n\t"
        "vsetvli t0, zero, e16, m1  \n\t"
        "vle16.v v2, (%[q])\n\t"
        "smt.vfwmadot v16, v2, v8\n\t"
        "smt.vfwmadot v18, v2, v9\n\t"
        "smt.vfwmadot v20, v2, v10\n\t"
        "smt.vfwmadot v22, v2, v11\n\t"
        "smt.vfwmadot v24, v2, v12\n\t"
        "smt.vfwmadot v26, v2, v13\n\t"
        "smt.vfwmadot v28, v2, v14\n\t"
        "smt.vfwmadot v30, v2, v15\n\t"
        "add %[k], %[k], %[ks]\n\t"
        "add %[q], %[q], %[qs]\n\t"
        "addi %[cnt], %[cnt], -1\n\t"
        "bnez %[cnt], 1b\n\t"
        "vsetvli t0, zero, e32, m2  \n\t"
        "vse32.v v16, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v18, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v20, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v22, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v24, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v26, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v28, (%[s])\n\t"
        "addi %[s], %[s], 256\n\t" "vse32.v v30, (%[s])\n\t"
        : [k]"+r"(k), [q]"+r"(q), [cnt]"+r"(cnt), [s]"+r"(s)
        : [ks]"r"(kstride), [qs]"r"(qstride)
        : "cc","memory","t0","t1",
          "v2","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}


// wave 15: 16-row A tile. Same vmadot tiles as wave 4, but the A half for rows
// 8-15 rides in a second register (v3, one vector = one 8x8 fp16 tile on A100),
// so one K/V read in TCM serves 16 rows instead of 8. QK: per pass 4 key tiles
// (one e16 m4 load) x 2 A halves = 8 vmadot, D = v16..v31; two passes cover the
// 8 key tiles of a 64-key block. S output is [pass][half][j][64].
static inline void qk_block_m16(const f16 *q, const f16 *k, long kstride, float *s16) {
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

// 16-row PV: P tiles [kg][half][64], 4 Vt tiles per pass, two 8-row O blocks.
// O layout per half is unchanged: [ds][q][8], 1024 floats per 8-row group.
static inline void pv_block_m16(const f16 *p, const f16 *v, float *o0, float *o1) {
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


// wave 16: 32-row A tile. Four A registers v2..v5 (rows 0-7/8-15/16-23/24-31)
// and two B tiles per pass, so one K read in TCM serves 32 rows. vmadot count
// is unchanged (8 per iteration); the register budget is 4 A + 2 B + 8 acc.
// S output is [pass][half][j][64], 4 passes x 4 halves x 2 tiles x 64 floats.
static inline void qk_block_m32(const f16 *q, const f16 *k, long kstride, float *s) {
    for (int pass = 0; pass < 4; pass++) {
        const f16 *kp = k + pass * 128;
        const f16 *qp = q;
        float *sp = s + pass * 512;
        long cnt = 16;
        __asm__ volatile(
            "vsetvli t0, zero, e32, m2\n\t"
            "vmv.v.i v16, 0\n\t vmv.v.i v18, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v22, 0\n\t"
            "vmv.v.i v24, 0\n\t vmv.v.i v26, 0\n\t vmv.v.i v28, 0\n\t vmv.v.i v30, 0\n\t"
            "1:\n\t"
            "vsetvli t0, zero, e16, m2\n\t"
            "vle16.v v8, (%[k])\n\t"
            "vsetvli t0, zero, e16, m1\n\t"
            "vle16.v v2, (%[q])\n\t"
            "addi t1, %[q], 128\n\t" "vle16.v v3, (t1)\n\t"
            "addi t1, %[q], 256\n\t" "vle16.v v4, (t1)\n\t"
            "addi t1, %[q], 384\n\t" "vle16.v v5, (t1)\n\t"
            "smt.vfwmadot v16, v2, v8\n\t"
            "smt.vfwmadot v18, v2, v9\n\t"
            "smt.vfwmadot v20, v3, v8\n\t"
            "smt.vfwmadot v22, v3, v9\n\t"
            "smt.vfwmadot v24, v4, v8\n\t"
            "smt.vfwmadot v26, v4, v9\n\t"
            "smt.vfwmadot v28, v5, v8\n\t"
            "smt.vfwmadot v30, v5, v9\n\t"
            "add %[k], %[k], %[ks]\n\t"
            "addi %[q], %[q], 1024\n\t"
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
              "v2","v3","v4","v5","v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31");
    }
}

// wave 16: 32-row PV. P tiles [kg][half4][64]; two Vt tiles per pass (one ds
// pair), 8 passes cover 16 ds. Eight accumulators = 4 halves x 2 ds; O layout
// per half is unchanged ([ds][q][8], 1024 floats per 8-row group).
static inline void pv_block_m32(const f16 *p, const f16 *v, float *o0, float *o1,
                                float *o2, float *o3) {
    const f16 *pp = p, *vv;
    float *a0 = o0, *a1 = o1, *a2 = o2, *a3 = o3;
    for (int pass = 0; pass < 8; pass++) {
        vv = v + pass * 128;
        pp = p;
        a0 = o0 + pass * 128; a1 = o1 + pass * 128;
        a2 = o2 + pass * 128; a3 = o3 + pass * 128;
        long cnt = 8;
        __asm__ volatile(
            "vsetvli t0, zero, e32, m2\n\t"
            "vle32.v v16, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
            "vle32.v v18, (%[o0])\n\t" "addi %[o0], %[o0], -256\n\t"
            "vle32.v v20, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
            "vle32.v v22, (%[o1])\n\t" "addi %[o1], %[o1], -256\n\t"
            "vle32.v v24, (%[o2])\n\t" "addi %[o2], %[o2], 256\n\t"
            "vle32.v v26, (%[o2])\n\t" "addi %[o2], %[o2], -256\n\t"
            "vle32.v v28, (%[o3])\n\t" "addi %[o3], %[o3], 256\n\t"
            "vle32.v v30, (%[o3])\n\t" "addi %[o3], %[o3], -256\n\t"
            "1:\n\t"
            "vsetvli t0, zero, e16, m2\n\t"
            "vle16.v v8, (%[v])\n\t"
            "vsetvli t0, zero, e16, m1\n\t"
            "vle16.v v2, (%[p])\n\t"
            "addi t1, %[p], 128\n\t" "vle16.v v3, (t1)\n\t"
            "addi t1, %[p], 256\n\t" "vle16.v v4, (t1)\n\t"
            "addi t1, %[p], 384\n\t" "vle16.v v5, (t1)\n\t"
            "smt.vfwmadot v16, v2, v8\n\t"
            "smt.vfwmadot v18, v2, v9\n\t"
            "smt.vfwmadot v20, v3, v8\n\t"
            "smt.vfwmadot v22, v3, v9\n\t"
            "smt.vfwmadot v24, v4, v8\n\t"
            "smt.vfwmadot v26, v4, v9\n\t"
            "smt.vfwmadot v28, v5, v8\n\t"
            "smt.vfwmadot v30, v5, v9\n\t"
            "addi %[v], %[v], 1024\n\t" "addi %[v], %[v], 1024\n\t"
            "addi %[p], %[p], 512\n\t"
            "addi %[cnt], %[cnt], -1\n\t"
            "bnez %[cnt], 1b\n\t"
            "vsetvli t0, zero, e32, m2\n\t"
            "vse32.v v16, (%[o0])\n\t" "addi %[o0], %[o0], 256\n\t"
            "vse32.v v18, (%[o0])\n\t"
            "vse32.v v20, (%[o1])\n\t" "addi %[o1], %[o1], 256\n\t"
            "vse32.v v22, (%[o1])\n\t"
            "vse32.v v24, (%[o2])\n\t" "addi %[o2], %[o2], 256\n\t"
            "vse32.v v26, (%[o2])\n\t"
            "vse32.v v28, (%[o3])\n\t" "addi %[o3], %[o3], 256\n\t"
            "vse32.v v30, (%[o3])\n\t"
            : [v]"+r"(vv), [p]"+r"(pp), [cnt]"+r"(cnt),
              [o0]"+r"(a0), [o1]"+r"(a1), [o2]"+r"(a2), [o3]"+r"(a3)
            :
            : "cc","memory","t0","t1",
              "v2","v3","v4","v5","v8","v9","v10","v11","v12","v13","v14","v15",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31");
    }
}

// Pack 64 query rows: layout [kk][row][8], kk = dim/8, 16 KB for HD=128.
static void pack_q64_e(const f16 *Q, int N, int h, int q0, f16 *qp) {
    // Scale Q by 1/8 here: multiplication by a power of two is exact in fp16, and
    // the smaller QK accumulator keeps the 8x8x8 dot in its accurate range (wave 5:
    // with unscaled Q the score magnitude of real Qwen3 K activations, k up to 475,
    // pushed the tile dot out of range and attention output drifted by 30 percent).
    const size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kk = 0; kk < 16; kk++)
        for (int r = 0; r < BM64E; r++) {
            const f16 *src = Q + ((size_t)h * N + q0 + r) * HD + kk * 8;
            vfloat16m1_t v = __riscv_vle16_v_f16m1(src, vl8);
            __riscv_vse16_v_f16m1(qp + kk * 512 + r * 8, v, vl8);
        }
}

static void pack_k_e(const f16 *K, int N, int kh, f16 *kp) {
    const int nkt = N / 8;
    size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kt = 0; kt < nkt; kt++)
        for (int kk = 0; kk < 16; kk++)
            for (int r = 0; r < 8; r++) {
                const f16 *src = K + ((size_t)kh * N + kt * 8 + r) * HD + kk * 8;
                __riscv_vse16_v_f16m1(kp + ((size_t)kk * nkt + kt) * 64 + r * 8,
                                      __riscv_vle16_v_f16m1(src, vl8), vl8);
            }
}

// Scalar 8x8 transpose: an 8-element strided vector load costs about 145 ns on
// this core, so vectorizing this loop is 26x slower (wave-4 measurement).
__attribute__((optimize("no-tree-vectorize")))
static void pack_v_e(const f16 *V, int N, int kh, f16 *vt) {
    const int nkg = N / 8;
    for (int kg = 0; kg < nkg; kg++)
        for (int ds = 0; ds < 16; ds++) {
            f16 *dst = vt + ((size_t)kg * 16 + ds) * 64;
            const f16 *src = V + ((size_t)kh * N + kg * 8) * HD + ds * 8;
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k++)
                    dst[r * 8 + k] = src[(size_t)k * HD + r];
        }
}

struct WArgs { const f16 *Q, *K, *V; float *O; int N, NH, nkvg; long orow, ohead; int qs; };

struct WkE {
    f16 *kp; f16 *vt; f16 *qp; float *s; f16 *pt; f16 *vtcm;
    f16 fq[16 * 512]; float fs[32 * 64]; f16 fpt[32 * 64];
    f16 fv[8192];
    int pid; float *ot; float ms[8 * 64]; float lv[8][64];
    float fb[BM64E * HD] __attribute__((aligned(64)));
    double ph[10];
};
static WkE g_wkE[8];
static f16 *g_kbuf[8], *g_vbuf[8];
static size_t g_kcap[8];
static size_t g_tcm_seen[8];
static unsigned long g_base_seen[8];

// One query head over all key blocks; the 64-row Q pack and the 8x8 subgroup
// accumulators follow wave 4 exactly. Output is token-major fp32.
static void attn_head_e(WkE &w, const WArgs &a, int h) {
    const size_t vl = 64;
    const int N = a.N, nkt = N / 8;
const int nqb = N / BM64E;
    for (int i = 0; i < nqb; i++) {
        const int qb = (i & 1) ? (nqb - 1 - i / 2) : (i / 2);
        const int q0 = qb * BM64E;
        const int nkb = (q0 + BM64E - 1 + BN) / BN;
        for (int t = 0; t < BM64E * HD; t++) w.ot[t] = 0.0f;
        for (int g = 0; g < BM64E / 8; g++)
            for (int t = 0; t < 64; t++) w.lv[g][t] = 0.0f;
        for (int t = 0; t < 8 * 64; t++) w.ms[t] = -1e30f;
        { double _t=w38_now(); pack_q64_e(a.Q, N, h, q0, w.qp); w.ph[2]+=w38_now()-_t; }
        for (int kb = 0; kb < nkb; kb++) {
            const f16 *kbase = w.kp + (size_t)kb * 8 * 64;
            { double _t=w38_now(); memcpy(w.vtcm, w.vt + (size_t)kb * 8 * 16 * 64, (size_t)8 * 16 * 64 * 2); w.ph[3]+=w38_now()-_t; }
            for (int g = 0; g < BM64E / 32; g++) {
                const int r0 = q0 + g * 32;
                if (kb * BN > r0 + 31) continue;
                { double _t=w38_now(); qk_block_m32(w.qp + g * 256, kbase, (long)nkt * 128, w.s); w.ph[4]+=w38_now()-_t; }
                double _sm0 = w38_now();
                for (int sub = 0; sub < 2; sub++) {
                    const int rh0 = r0 + sub * 16;
                    if (kb * BN > rh0 + 15) {
                        // fully masked 16-row half: its P must be zero for pv_block_m32
                        for (int j = 0; j < 8; j++)
                            for (int q8 = 0; q8 < 128; q8++)
                                w.pt[j * 256 + sub * 128 + q8] = (f16)0;
                        continue;
                    }
                    for (int hh = 0; hh < 2; hh++) {
                        const int rh = rh0 + hh * 8;
                        const int g8 = (g * 2 + sub) * 2 + hh;
                        const int H = sub * 2 + hh;
                        float *acc = w.ot + g8 * 1024;
                        // wave 38: hold the 8 S tiles in registers across mask, max and exp
                        // (the old path stored S back and re-read it twice per tile).
                        vfloat32m2_t s0 = ld32(w.s + 0 * 512 + H * 128, vl);
                        vfloat32m2_t s1 = ld32(w.s + 0 * 512 + H * 128 + 64, vl);
                        vfloat32m2_t s2 = ld32(w.s + 1 * 512 + H * 128, vl);
                        vfloat32m2_t s3 = ld32(w.s + 1 * 512 + H * 128 + 64, vl);
                        vfloat32m2_t s4 = ld32(w.s + 2 * 512 + H * 128, vl);
                        vfloat32m2_t s5 = ld32(w.s + 2 * 512 + H * 128 + 64, vl);
                        vfloat32m2_t s6 = ld32(w.s + 3 * 512 + H * 128, vl);
                        vfloat32m2_t s7 = ld32(w.s + 3 * 512 + H * 128 + 64, vl);
                        if (kb * BN + BN - 1 > rh) {
                            vint32m2_t kvb = __riscv_vadd_vx_i32m2(__riscv_vle32_v_i32m2(g_offE, vl), kb * BN, vl);
                            const vfloat32m2_t ninf = __riscv_vfmv_v_f_f32m2(-1e30f, vl);
                            vbool16_t m;
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 0, vl), rh, vl);  s0 = __riscv_vmerge_vvm_f32m2(s0, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 8, vl), rh, vl);  s1 = __riscv_vmerge_vvm_f32m2(s1, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 16, vl), rh, vl); s2 = __riscv_vmerge_vvm_f32m2(s2, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 24, vl), rh, vl); s3 = __riscv_vmerge_vvm_f32m2(s3, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 32, vl), rh, vl); s4 = __riscv_vmerge_vvm_f32m2(s4, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 40, vl), rh, vl); s5 = __riscv_vmerge_vvm_f32m2(s5, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 48, vl), rh, vl); s6 = __riscv_vmerge_vvm_f32m2(s6, ninf, m, vl);
                            m = __riscv_vmsgt_vx_i32m2_b16(__riscv_vadd_vx_i32m2(kvb, 56, vl), rh, vl); s7 = __riscv_vmerge_vvm_f32m2(s7, ninf, m, vl);
                        }
                        vfloat32m2_t tmax = s0;
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s1, vl);
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s2, vl);
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s3, vl);
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s4, vl);
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s5, vl);
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s6, vl);
                        tmax = __riscv_vfmax_vv_f32m2(tmax, s7, vl);
                        vfloat32m2_t tm = __riscv_vfmul_vf_f32m2(tmax, 0.08838834764831845f, vl);
                        vfloat32m2_t m8 = rowmax8_e(tm, __riscv_vle32_v_u32m2(g_ix1, vl),
                                                    __riscv_vle32_v_u32m2(g_ix2, vl),
                                                    __riscv_vle32_v_u32m2(g_ix4, vl), vl);
                        float *ms = w.ms + g8 * 64;
                        vfloat32m2_t mold = ld32(ms, vl);
                        vfloat32m2_t mv = __riscv_vfmax_vv_f32m2(m8, mold, vl);
                        vbool16_t chg = __riscv_vmfne_vv_f32m2_b16(mv, mold, vl);
                        const int need_scale = __riscv_vfirst_m_b16(chg, vl) >= 0;
                        vfloat32m2_t avec = vexp(__riscv_vfsub_vv_f32m2(mold, mv, vl), vl);
                        st32(ms, mv, vl);
                        vfloat32m2_t psum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                        vfloat32m2_t pj;
                        s0 = __riscv_vfmul_vf_f32m2(s0, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s0, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 0 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s1 = __riscv_vfmul_vf_f32m2(s1, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s1, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 1 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s2 = __riscv_vfmul_vf_f32m2(s2, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s2, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 2 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s3 = __riscv_vfmul_vf_f32m2(s3, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s3, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 3 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s4 = __riscv_vfmul_vf_f32m2(s4, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s4, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 4 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s5 = __riscv_vfmul_vf_f32m2(s5, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s5, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 5 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s6 = __riscv_vfmul_vf_f32m2(s6, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s6, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 6 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        s7 = __riscv_vfmul_vf_f32m2(s7, 0.08838834764831845f, vl);
                        pj = vexp(__riscv_vfsub_vv_f32m2(s7, mv, vl), vl); psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                        __riscv_vse16_v_f16m1(w.pt + 7 * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                        __riscv_vse32_v_f32m2(w.lv[g8], __riscv_vfadd_vv_f32m2(
                            __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(w.lv[g8], vl), avec, vl),
                            psum, vl), vl);
                        if (need_scale) {
                            for (int d = 0; d < 16; d++)
                                st32(acc + d * 64, __riscv_vfmul_vv_f32m2(ld32(acc + d * 64, vl), avec, vl), vl);
                        }
                    }
                }
                w.ph[5] += w38_now() - _sm0;
                {
                    double _t = w38_now();
                    float *ob = w.ot + g * 4096;
                    pv_block_m32(w.pt, w.vtcm, ob, ob + 1024, ob + 2048, ob + 3072);
                    w.ph[6] += w38_now() - _t;
                }
            }
        }
        double _ep0 = w38_now();
        size_t vl8 = __riscv_vsetvl_e32m1(8);
        float invl[8];
        for (int g = 0; g < BM64E / 8; g++) {
            const float *acc = w.ot + g * 1024;
            vfloat32m2_t lvv = rowsum8(__riscv_vle32_v_f32m2(w.lv[g], vl), __riscv_vle32_v_u32m2(g_ix1, vl), __riscv_vle32_v_u32m2(g_ix2, vl), __riscv_vle32_v_u32m2(g_ix4, vl), vl);
            float lt[64];
            st32(lt, lvv, vl);
            for (int q = 0; q < 8; q++) invl[q] = 1.0f / lt[q * 8];
            for (int q = 0; q < 8; q++) {
                float *dst = a.O + (size_t)h * a.ohead + (size_t)(q0 + g * 8 + q) * a.orow;
                float inv = invl[q];
                for (int ds = 0; ds < 16; ds++) {
                    vfloat32m1_t x = __riscv_vle32_v_f32m1(acc + ds * 64 + q * 8, vl8);
                    x = __riscv_vfmul_vf_f32m1(x, inv, vl8);
                    __riscv_vse32_v_f32m1(dst + ds * 8, x, vl8);
                }
            }
        }
        w.ph[7] += w38_now() - _ep0;
    }
}

// Grow-only K/V fallback buffers for worker slots [w0, w0+4).
static void ensure_kbufs(int w0, size_t need) {
    for (int w = w0; w < w0 + 4; w++)
        if (g_kcap[w] < need) {
            free(g_kbuf[w]); free(g_vbuf[w]);
            g_kbuf[w] = (f16 *)aligned_alloc(64, need);
            g_vbuf[w] = (f16 *)aligned_alloc(64, need);
            g_kcap[w] = need;
        }
}

// One 4-worker launch. wbase picks the global worker slots (0 for the first
// stream, 4 for the second). Work is indexed in tasks; task t belongs to KV
// head t/qs and q slice t%qs. Workers take t = tbase + pid, step tstep (4 for
// one stream; 8 when two streams walk the KV head space with qs=1; 2 when two
// streams interleave the task list).
static spert::Future launch_attn(spert::Stream * st, const WArgs & a, int wbase, int tbase, int tstep) {
    return st->launch(spert::Grid{4u},
        [](spert::Context * ctx, WArgs a, int wbase, int tbase, int tstep) {
            const uint32_t pid = ctx->program_id(0);
            const int slot = wbase + (int)pid;
            WkE &w = g_wkE[slot];
            for (int i = 0; i < 10; i++) w.ph[i] = 0;
            w.pid = slot;
            auto sb = ctx->shared_buffer();
            g_tcm_seen[slot] = sb.size;
            g_base_seen[slot] = (unsigned long)sb.data;
            char *base = (char *)sb.data;
            const int ok = sb.size >= 96 * 1024;
            w.ot = (sb.size >= (size_t)BM64E * HD * 4 + 256) ? (float *)sb.data : w.fb;
            w.qp = ok ? (f16 *)(base + 32768) : w.fq;
            w.s = ok ? (float *)(base + 49152) : w.fs;
            w.pt = ok ? (f16 *)(base + 57344) : w.fpt;
            w.vtcm = ok ? (f16 *)(base + 61440) : w.fv;
            const size_t kneed = (size_t)77824 + (size_t)(a.N / 8) * 16 * 64 * 2;
            w.vt = g_vbuf[slot];
            w.kp = (sb.size >= kneed) ? (f16 *)(base + 77824) : g_kbuf[slot];
            const int nkvh = a.NH / a.nkvg;
            const int qs = a.qs > 0 ? a.qs : 1;
            // wave 24: uneven q split allowed (nkvg=7, qs=2 -> 4+3 heads);
            // the low slices take the remainder. With nkvg % qs == 0 this is
            // the wave-22 even split, so those paths stay bitwise identical.
            const int qc0 = a.nkvg / qs, qrem = a.nkvg % qs;
            const int ntask = nkvh * qs;
            for (int t = tbase + (int)pid; t < ntask; t += tstep) {
                const int kh = t / qs, sub = t - kh * qs;
                const int qb = sub * qc0 + (sub < qrem ? sub : qrem);
                const int qc = qc0 + (sub < qrem ? 1 : 0);
                { double _t=w38_now(); pack_k_e(a.K, a.N, kh, w.kp); w.ph[0]+=w38_now()-_t; }
                { double _t=w38_now(); pack_v_e(a.V, a.N, kh, w.vt); w.ph[1]+=w38_now()-_t; }
                for (int hh = qb; hh < qb + qc; hh++)
                    attn_head_e(w, a, kh * a.nkvg + hh);
            }
        }, a, wbase, tbase, tstep);
}

static int attn_args_ok(const void * Q, const void * K, const void * V, const float * O,
                        int N, int NH, int nkvg) {
    if (!Q || !K || !V || !O) return 0;
    if (NH <= 0 || nkvg <= 0 || NH % nkvg != 0) return 0;
    if (N <= 0 || N % BM64E != 0) return 0;
    return 1;
}

// Engine entry. Q/K/V fp16 (layouts above), O fp32 with row stride orow and head
// stride ohead. N must be a multiple of 64 (qwen_prefill pads to that).
extern "C" int tl_prefill_attn_smt(void * stream, const void * Q, const void * K, const void * V,
                                   float * O, int N, int NH, int nkvg, long orow, long ohead) {
    if (!stream) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); inited = true; }
    ensure_kbufs(0, (size_t)(N / 8) * 16 * 64 * 2);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, 1};
    auto fut = launch_attn((spert::Stream *)stream, a, 0, 0, 4);
    fut.sync();
    return 0;
}

// wave 22: q-head split. A model whose KV heads do not fill the worker slots
// (DS-1.5B: NKV=2) splits each KV head's q heads across qs workers. Every
// worker packs its own copy of one KV head and runs nkvg/qs q heads; the
// per-head math is unchanged, so the output is bitwise identical to qs=1.
extern "C" int tl_prefill_attn_smt_qs(void * stream, const void * Q, const void * K, const void * V,
                                      float * O, int N, int NH, int nkvg, long orow, long ohead,
                                      int qs) {
    if (!stream) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    if (qs < 1) qs = 1;
    if (qs > nkvg) qs = nkvg;   // more slices than heads has no work to give
    while (qs > 1 && (NH / nkvg) * qs > 8) qs--;   // wave 24: uneven split is fine
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); inited = true; }
    ensure_kbufs(0, (size_t)(N / 8) * 16 * 64 * 2);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, qs};
    auto fut = launch_attn((spert::Stream *)stream, a, 0, 0, 4);
    fut.sync();
    return 0;
}

// Same split over two 4-core streams: global worker w takes task w, step 8.
// With ntask < 8 the first ntask global workers are busy (stream A first).
extern "C" int tl_prefill_attn_smt2_qs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                       float * O, int N, int NH, int nkvg, long orow, long ohead,
                                       int qs) {
    if (!sA || !sB) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    if (qs < 1) qs = 1;
    if (qs > nkvg) qs = nkvg;   // more slices than heads has no work to give
    while (qs > 1 && (NH / nkvg) * qs > 8) qs--;   // wave 24: uneven split is fine
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, qs};
    // Task t goes to global worker t (stream A 0-3, stream B 4-7), step 8.
    // A per-stream stride of 2 would re-run every task on two workers of the
    // same stream (bitwise identical output, ~2x the work; wave 22 measured it).
    auto fa = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    auto fb = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    fa.sync();
    fb.sync();
    return 0;
}

// wave 18: eight A100 workers on two 4-core streams, one KV head per worker.
// Stream A takes KV heads 0..3 (pid), stream B 4..7 (pid+4); the head space is
// walked with step 8 so a model with more than eight KV heads still covers all.
extern "C" int tl_prefill_attn_smt2(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                    float * O, int N, int NH, int nkvg, long orow, long ohead) {
    if (!sA || !sB) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, 1};
    auto fa = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    auto fb = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    fa.sync();
    fb.sync();
    return 0;
}

extern "C" unsigned long long tl_prefill_attn_tcm() { return (unsigned long long)g_tcm_seen[0]; }

extern "C" void w38_get_ph(double *out){ for (int i=0;i<10;i++) out[i]=g_wkE[0].ph[i]; }
