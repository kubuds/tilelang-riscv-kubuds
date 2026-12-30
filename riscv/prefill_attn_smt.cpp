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
#define main tl_attn_smt_unused_main
#include "../bench/attn_prefill_smt.cpp"
#undef main

enum { BM64E = 64 };

static int32_t g_offE[64];
static uint32_t g_ixbc[64];
static int32_t g_rowIx[64];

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
// wave 39: row max without the three vrgather rounds (a gather measures ~165 ns
// on this core). Prefix max inside each 8-lane row through vfslide1down plus a
// masked vfmax (seven shifts), then a single vrgather broadcasts the col-0 lane
// of every row. Max over the same eight finite values, so bitwise equal to the
// XOR-shuffle tree.
static uint64_t g_rm_mask[7];
static uint64_t g_rs_mask[3];
// wave 49: masks for the slide-up broadcast trees (row max) and for the
// value-preserving sum replication.
static uint64_t g_rm_up[3];
static uint64_t g_rs_up[3];
static void init_rm_masks() {
    for (int k = 0; k < 7; k++) {
        uint64_t m = 0;
        for (int i = 0; i < 64; i++)
            if ((i % 8) <= 6 - k) m |= (uint64_t)1 << i;
        g_rm_mask[k] = m;
    }
    for (int st = 0; st < 3; st++) {
        int mod = 1 << (st + 1);
        uint64_t m = 0;
        for (int i = 0; i < 64; i++)
            if ((i % mod) == 0) m |= (uint64_t)1 << i;
        g_rs_mask[st] = m;
    }
    for (int st = 0; st < 3; st++) {
        int lo = 1 << st;
        uint64_t m = 0;
        for (int i = 0; i < 64; i++)
            if ((i % 8) >= lo) m |= (uint64_t)1 << i;
        g_rm_up[st] = m;
    }
    {
        uint64_t m1 = 0, m23 = 0, m4 = 0;
        for (int i = 0; i < 64; i++) {
            int r = i % 8;
            if (r == 1) m1 |= (uint64_t)1 << i;
            if (r == 2 || r == 3) m23 |= (uint64_t)1 << i;
            if (r >= 4) m4 |= (uint64_t)1 << i;
        }
        g_rs_up[0] = m1; g_rs_up[1] = m23; g_rs_up[2] = m4;
    }
}
// wave 48: 3-stage slide tree (shift 1, 2, 4) instead of seven shift-1 steps.
// The masks reuse g_rm_mask[0/1/3]; lane 0 of each 8-lane row holds the full
// max.  wave 49: broadcast that max with three masked vslideup.vx stages
// (masks g_rm_up) instead of one vrgather.vv (~165 ns on this core); every lane
// only ever takes a max of the same finite values, so bitwise equal.  Kernel
// probe: 5.50 -> 5.34 ms/layer.
static inline vfloat32m2_t rowmax8_s(vfloat32m2_t v, vuint32m2_t xbc, size_t vl) {
    (void)xbc;
    vbool16_t m1 = __riscv_vlm_v_b16((const uint8_t *)&g_rm_mask[0], vl);
    vbool16_t m2 = __riscv_vlm_v_b16((const uint8_t *)&g_rm_mask[1], vl);
    vbool16_t m4 = __riscv_vlm_v_b16((const uint8_t *)&g_rm_mask[3], vl);
    vfloat32m2_t s = __riscv_vslidedown_vx_f32m2(v, 1, vl);
    v = __riscv_vfmax_vv_f32m2_m(m1, v, s, vl);
    s = __riscv_vslidedown_vx_f32m2(v, 2, vl);
    v = __riscv_vfmax_vv_f32m2_m(m2, v, s, vl);
    s = __riscv_vslidedown_vx_f32m2(v, 4, vl);
    v = __riscv_vfmax_vv_f32m2_m(m4, v, s, vl);
    vbool16_t u1 = __riscv_vlm_v_b16((const uint8_t *)&g_rm_up[0], vl);
    vbool16_t u2 = __riscv_vlm_v_b16((const uint8_t *)&g_rm_up[1], vl);
    vbool16_t u4 = __riscv_vlm_v_b16((const uint8_t *)&g_rm_up[2], vl);
    s = __riscv_vslideup_vx_f32m2(v, v, 1, vl);
    v = __riscv_vfmax_vv_f32m2_m(u1, v, s, vl);
    s = __riscv_vslideup_vx_f32m2(v, v, 2, vl);
    v = __riscv_vfmax_vv_f32m2_m(u2, v, s, vl);
    s = __riscv_vslideup_vx_f32m2(v, v, 4, vl);
    v = __riscv_vfmax_vv_f32m2_m(u4, v, s, vl);
    return v;
}
// wave 48: row sum tree with 3 masked slidedowns.  It computes
// ((x0+x1)+(x2+x3))+((x4+x5)+(x6+x7)) in the same order as the three gather
// rounds, so the result is bitwise equal.  wave 49: replicate the col-0 sum
// with three masked vslideup.vx + vmerge stages (masks g_rs_up); vmerge copies
// values without arithmetic, so the result is bitwise equal.  Epilogue probe:
// 5.58 -> 5.50 ms/layer.
static inline vfloat32m2_t rowsum8_t(vfloat32m2_t v, vuint32m2_t xbc, size_t vl) {
    (void)xbc;
    vbool16_t m2 = __riscv_vlm_v_b16((const uint8_t *)&g_rs_mask[0], vl);
    vbool16_t m4 = __riscv_vlm_v_b16((const uint8_t *)&g_rs_mask[1], vl);
    vbool16_t m8 = __riscv_vlm_v_b16((const uint8_t *)&g_rs_mask[2], vl);
    vfloat32m2_t s1 = __riscv_vslidedown_vx_f32m2(v, 1, vl);
    v = __riscv_vfadd_vv_f32m2_m(m2, v, s1, vl);
    vfloat32m2_t s2 = __riscv_vslidedown_vx_f32m2(v, 2, vl);
    v = __riscv_vfadd_vv_f32m2_m(m4, v, s2, vl);
    vfloat32m2_t s4 = __riscv_vslidedown_vx_f32m2(v, 4, vl);
    v = __riscv_vfadd_vv_f32m2_m(m8, v, s4, vl);
    vbool16_t u1 = __riscv_vlm_v_b16((const uint8_t *)&g_rs_up[0], vl);
    vbool16_t u2 = __riscv_vlm_v_b16((const uint8_t *)&g_rs_up[1], vl);
    vbool16_t u4 = __riscv_vlm_v_b16((const uint8_t *)&g_rs_up[2], vl);
    s1 = __riscv_vslideup_vx_f32m2(v, v, 1, vl);
    v = __riscv_vmerge_vvm_f32m2(v, s1, u1, vl);
    s2 = __riscv_vslideup_vx_f32m2(v, v, 2, vl);
    v = __riscv_vmerge_vvm_f32m2(v, s2, u2, vl);
    s4 = __riscv_vslideup_vx_f32m2(v, v, 4, vl);
    v = __riscv_vmerge_vvm_f32m2(v, s4, u4, vl);
    return v;
}

static void init_idxE() {
    for (int i = 0; i < 64; i++) {
        g_offE[i] = (i % 8) - (i / 8);
        g_rowIx[i] = i / 8;
    }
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
// wave 91: e16,m2 loads + 2-step k-loop unroll (31 instructions per two k steps vs 42); per-accumulator order unchanged, O/A16 bitwise equal.
static inline void qk_block_m32(const f16 *q, const f16 *k, long kstride, float *s, int npass) {
    for (int pass = 0; pass < npass; pass++) {
        const f16 *kp = k + pass * 128;
        const f16 *qp = q;
        float *sp = s + pass * 512;
        long cnt = 8;
        const long ks2 = 2 * kstride;
        __asm__ volatile(
            "vsetvli t0, zero, e32, m4\n\t"
            "vmv.v.i v16, 0\n\t vmv.v.i v20, 0\n\t vmv.v.i v24, 0\n\t vmv.v.i v28, 0\n\t"
            "1:\n\t"
            "vsetvli t0, zero, e16, m2\n\t"
            "vle16.v v2, (%[q])\n\t"
            "addi t1, %[q], 256\n\t" "vle16.v v4, (t1)\n\t"
            "vle16.v v8, (%[k])\n\t"
            "addi t1, %[q], 1024\n\t" "vle16.v v6, (t1)\n\t"
            "addi t1, t1, 256\n\t" "vle16.v v12, (t1)\n\t"
            "add t2, %[k], %[ks]\n\t" "vle16.v v10, (t2)\n\t"
            "vsetvli t0, zero, e16, m1\n\t"
            "smt.vfwmadot v16, v2, v8\n\t"
            "smt.vfwmadot v18, v2, v9\n\t"
            "smt.vfwmadot v20, v3, v8\n\t"
            "smt.vfwmadot v22, v3, v9\n\t"
            "smt.vfwmadot v24, v4, v8\n\t"
            "smt.vfwmadot v26, v4, v9\n\t"
            "smt.vfwmadot v28, v5, v8\n\t"
            "smt.vfwmadot v30, v5, v9\n\t"
            "smt.vfwmadot v16, v6, v10\n\t"
            "smt.vfwmadot v18, v6, v11\n\t"
            "smt.vfwmadot v20, v7, v10\n\t"
            "smt.vfwmadot v22, v7, v11\n\t"
            "smt.vfwmadot v24, v12, v10\n\t"
            "smt.vfwmadot v26, v12, v11\n\t"
            "smt.vfwmadot v28, v13, v10\n\t"
            "smt.vfwmadot v30, v13, v11\n\t"
            "add %[k], %[k], %[ks2]\n\t"
            "add %[q], %[q], %[q2k]\n\t"
            "addi %[cnt], %[cnt], -1\n\t"
            "bnez %[cnt], 1b\n\t"
            "vsetvli t0, zero, e32, m4\n\t"
            "vse32.v v16, (%[s])\n\t" "addi %[s], %[s], 512\n\t"
            "vse32.v v20, (%[s])\n\t" "addi %[s], %[s], 512\n\t"
            "vse32.v v24, (%[s])\n\t" "addi %[s], %[s], 512\n\t"
            "vse32.v v28, (%[s])\n\t"
            : [k]"+r"(kp), [q]"+r"(qp), [cnt]"+r"(cnt), [s]"+r"(sp)
            : [ks]"r"(kstride), [ks2]"r"(ks2), [q2k]"r"(2048L)
            : "cc","memory","t0","t1","t2",
              "v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31");
    }
}

// wave 91: e16,m2 loads + 2-step k-loop unroll; nkg is 4/8 so cnt = nkg/2; same per-accumulator order, bitwise equal.
static inline void pv_block_m32(const f16 *p, const f16 *v, float *o0, float *o1,
                                float *o2, float *o3, int nkg) {
    const f16 *pp, *vv;
    float *a0, *a1, *a2, *a3;
    for (int pass = 0; pass < 8; pass++) {
        vv = v + pass * 128;
        pp = p;
        a0 = o0 + pass * 128; a1 = o1 + pass * 128;
        a2 = o2 + pass * 128; a3 = o3 + pass * 128;
        long cnt = (long)(nkg >> 1);
        __asm__ volatile(
            "vsetvli t0, zero, e32, m4\n\t"
            "vle32.v v16, (%[o0])\n\t"
            "vle32.v v20, (%[o1])\n\t"
            "vle32.v v24, (%[o2])\n\t"
            "vle32.v v28, (%[o3])\n\t"
            "1:\n\t"
            "vsetvli t0, zero, e16, m2\n\t"
            "vle16.v v2, (%[p])\n\t"
            "addi t1, %[p], 256\n\t" "vle16.v v4, (t1)\n\t"
            "vle16.v v8, (%[v])\n\t"
            "addi t2, %[p], 512\n\t" "vle16.v v6, (t2)\n\t"
            "addi t1, t2, 256\n\t" "vle16.v v12, (t1)\n\t"
            "add t2, %[v], %[v2k]\n\t" "vle16.v v10, (t2)\n\t"
            "vsetvli t0, zero, e16, m1\n\t"
            "smt.vfwmadot v16, v2, v8\n\t"
            "smt.vfwmadot v18, v2, v9\n\t"
            "smt.vfwmadot v20, v3, v8\n\t"
            "smt.vfwmadot v22, v3, v9\n\t"
            "smt.vfwmadot v24, v4, v8\n\t"
            "smt.vfwmadot v26, v4, v9\n\t"
            "smt.vfwmadot v28, v5, v8\n\t"
            "smt.vfwmadot v30, v5, v9\n\t"
            "smt.vfwmadot v16, v6, v10\n\t"
            "smt.vfwmadot v18, v6, v11\n\t"
            "smt.vfwmadot v20, v7, v10\n\t"
            "smt.vfwmadot v22, v7, v11\n\t"
            "smt.vfwmadot v24, v12, v10\n\t"
            "smt.vfwmadot v26, v12, v11\n\t"
            "smt.vfwmadot v28, v13, v10\n\t"
            "smt.vfwmadot v30, v13, v11\n\t"
            "add %[v], %[v], %[v4k]\n\t"
            "addi %[p], %[p], 1024\n\t"
            "addi %[cnt], %[cnt], -1\n\t"
            "bnez %[cnt], 1b\n\t"
            "vsetvli t0, zero, e32, m4\n\t"
            "vse32.v v16, (%[o0])\n\t"
            "vse32.v v20, (%[o1])\n\t"
            "vse32.v v24, (%[o2])\n\t"
            "vse32.v v28, (%[o3])\n\t"
            : [v]"+r"(vv), [p]"+r"(pp), [cnt]"+r"(cnt),
              [o0]"+r"(a0), [o1]"+r"(a1), [o2]"+r"(a2), [o3]"+r"(a3)
            : [v2k]"r"(2048L), [v4k]"r"(4096L)
            : "cc","memory","t0","t1","t2",
              "v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31");
    }
}

// wave 91: same e16,m2 2-step unroll as pv_block_m32 (zero-filled accumulator start).
static inline void pv_block_m32_first(const f16 *p, const f16 *v, float *o0, float *o1,
                                float *o2, float *o3, int nkg) {
    const f16 *pp, *vv;
    float *a0, *a1, *a2, *a3;
    for (int pass = 0; pass < 8; pass++) {
        vv = v + pass * 128;
        pp = p;
        a0 = o0 + pass * 128; a1 = o1 + pass * 128;
        a2 = o2 + pass * 128; a3 = o3 + pass * 128;
        long cnt = (long)(nkg >> 1);
        __asm__ volatile(
            "vsetvli t0, zero, e32, m4\n\t"
            "vmv.v.i v16, 0\n\t"
            "vmv.v.i v20, 0\n\t"
            "vmv.v.i v24, 0\n\t"
            "vmv.v.i v28, 0\n\t"
            "1:\n\t"
            "vsetvli t0, zero, e16, m2\n\t"
            "vle16.v v2, (%[p])\n\t"
            "addi t1, %[p], 256\n\t" "vle16.v v4, (t1)\n\t"
            "vle16.v v8, (%[v])\n\t"
            "addi t2, %[p], 512\n\t" "vle16.v v6, (t2)\n\t"
            "addi t1, t2, 256\n\t" "vle16.v v12, (t1)\n\t"
            "add t2, %[v], %[v2k]\n\t" "vle16.v v10, (t2)\n\t"
            "vsetvli t0, zero, e16, m1\n\t"
            "smt.vfwmadot v16, v2, v8\n\t"
            "smt.vfwmadot v18, v2, v9\n\t"
            "smt.vfwmadot v20, v3, v8\n\t"
            "smt.vfwmadot v22, v3, v9\n\t"
            "smt.vfwmadot v24, v4, v8\n\t"
            "smt.vfwmadot v26, v4, v9\n\t"
            "smt.vfwmadot v28, v5, v8\n\t"
            "smt.vfwmadot v30, v5, v9\n\t"
            "smt.vfwmadot v16, v6, v10\n\t"
            "smt.vfwmadot v18, v6, v11\n\t"
            "smt.vfwmadot v20, v7, v10\n\t"
            "smt.vfwmadot v22, v7, v11\n\t"
            "smt.vfwmadot v24, v12, v10\n\t"
            "smt.vfwmadot v26, v12, v11\n\t"
            "smt.vfwmadot v28, v13, v10\n\t"
            "smt.vfwmadot v30, v13, v11\n\t"
            "add %[v], %[v], %[v4k]\n\t"
            "addi %[p], %[p], 1024\n\t"
            "addi %[cnt], %[cnt], -1\n\t"
            "bnez %[cnt], 1b\n\t"
            "vsetvli t0, zero, e32, m4\n\t"
            "vse32.v v16, (%[o0])\n\t"
            "vse32.v v20, (%[o1])\n\t"
            "vse32.v v24, (%[o2])\n\t"
            "vse32.v v28, (%[o3])\n\t"
            : [v]"+r"(vv), [p]"+r"(pp), [cnt]"+r"(cnt),
              [o0]"+r"(a0), [o1]"+r"(a1), [o2]"+r"(a2), [o3]"+r"(a3)
            : [v2k]"r"(2048L), [v4k]"r"(4096L)
            : "cc","memory","t0","t1","t2",
              "v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13",
              "v16","v17","v18","v19","v20","v21","v22","v23",
              "v24","v25","v26","v27","v28","v29","v30","v31");
    }
}

static int g_packmode = 2;   // wave 43: 0 = kk-outer (baseline), 1 = row-outer, 2 = row-outer vector loads (default)
extern "C" void tl_prefill_attn_set_packmode(int m) { g_packmode = m; }

// Pack 64 query rows: layout [kk][row][8], kk = dim/8, 16 KB for HD=128.
static void pack_q64_e(const f16 *Q, int N, int h, int q0, f16 *qp) {
    if (g_packmode == 1) {
        const size_t vl8 = __riscv_vsetvl_e16m1(8);
        for (int r = 0; r < BM64E; r++) {
            const f16 *row = Q + ((size_t)h * N + q0 + r) * HD;
            f16 *dst = qp + r * 8;
            for (int kk = 0; kk < 16; kk++)
                __riscv_vse16_v_f16m1(dst + kk * 512,
                                      __riscv_vle16_v_f16m1(row + kk * 8, vl8), vl8);
        }
        return;
    }
    if (g_packmode == 2) {
        // wave 74: 8x8 128-bit block transpose with smt.vpack.vv (imm2=1 =
        // 128-bit blocks; VLEN=1024 / A100).  Eight rows x 64 dims load as
        // eight m1 registers (one 64-half row = eight 128-bit blocks each);
        // three vpack stages (4 instructions each, pairing the logical row
        // bits r2 / r1 / r0) transpose the 8x8 block matrix into eight
        // 64-half registers kk 0..7, each stored as a 128 B vector at
        // qp[kk][row block][8].  Bitwise equal to mode 1; probe 15.2 -> 1.6 us
        // per 64-row call.
        for (int r0 = 0; r0 < BM64E; r0 += 8) {
            const f16 *p = Q + ((size_t)h * N + q0 + r0) * HD;
            for (int dh = 0; dh < 2; dh++) {
                const f16 *q = p + dh * 64;
                f16 *d = qp + dh * 4096 + r0 * 8;
                __asm__ volatile(
                    "vsetvli t0, zero, e16, m1\n\t"
                    "vle16.v v8, (%[p])\n\t"
                    "addi t1, %[p], 256\n\t vle16.v v9, (t1)\n\t"
                    "addi t1, %[p], 512\n\t vle16.v v10, (t1)\n\t"
                    "addi t1, %[p], 768\n\t vle16.v v11, (t1)\n\t"
                    "addi t1, %[p], 1024\n\t vle16.v v12, (t1)\n\t"
                    "addi t1, %[p], 1280\n\t vle16.v v13, (t1)\n\t"
                    "addi t1, %[p], 1536\n\t vle16.v v14, (t1)\n\t"
                    "addi t1, %[p], 1792\n\t vle16.v v15, (t1)\n\t"
                    "smt.vpack.vv v16, v8, v12, 1\n\t"
                    "smt.vpack.vv v18, v9, v13, 1\n\t"
                    "smt.vpack.vv v20, v10, v14, 1\n\t"
                    "smt.vpack.vv v22, v11, v15, 1\n\t"
                    "smt.vpack.vv v24, v16, v20, 1\n\t"
                    "smt.vpack.vv v26, v17, v21, 1\n\t"
                    "smt.vpack.vv v28, v18, v22, 1\n\t"
                    "smt.vpack.vv v30, v19, v23, 1\n\t"
                    "smt.vpack.vv v8, v24, v28, 1\n\t"
                    "smt.vpack.vv v10, v25, v29, 1\n\t"
                    "smt.vpack.vv v12, v26, v30, 1\n\t"
                    "smt.vpack.vv v14, v27, v31, 1\n\t"
                    "mv t1, %[d]\n\t vse16.v v8, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v9, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v10, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v11, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v12, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v13, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v14, (t1)\n\t"
                    "addi t1, t1, 1024\n\t vse16.v v15, (t1)\n\t"
                    : : [p]"r"(q), [d]"r"(d)
                    : "memory", "t0", "t1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                      "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                      "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
            }
        }
        return;
    }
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

// wave 43: hs is the element stride between KV heads (N*HD for the dense
// prefill buffers, maxT*HD when reading the decode fp16 mirror in place).
static void pack_k_e(const f16 *K, int N, long hs, int kh, f16 *kp, int kbmaj) {
    // wave 75: the same three-stage smt.vpack.vv 8x8 128-bit block network as
    // pack_q64_e mode 2.  One (kt, 64-dim half) block loads eight key rows as
    // eight m1 registers and produces eight 64-half registers [row 0..7][dim
    // 0..7] = the kk sub-blocks, stored at stride nkt*64 halves (the
    // [kk][kt][r][d] layout).  Same bytes as the wave-62 row-outer path, which
    // stays for g_packmode != 2 (A/B).  Kernel probe: 3.45 -> 3.37 ms/layer at
    // N=1024 with the pointer-walk tmax/exp-loop changes below.
    const int nkt = N / 8;
    if (g_packmode == 2) {
        if (kbmaj) {
            // wave 118: kb-major K layout for long N (K pack in heap, one 16 KB
            // block per 64-key kb): plane kk chunk = 512 f16, kb block = 8192 f16.
            const long kst = 1024;   // bytes between kk chunks inside one kb block
            for (int kt = 0; kt < nkt; kt++) {
                const f16 *row = K + (size_t)kh * (size_t)hs
                    + (size_t)(kt * 8) * HD;
                const size_t kbase = (size_t)(kt >> 3) * 8192;
                const size_t joff = (size_t)(kt & 7) * 64;
                for (int dh = 0; dh < 2; dh++) {
                    const f16 *p = row + dh * 64;
                    f16 *d = kp + kbase + (size_t)dh * 4096 + joff;
                    __asm__ volatile(
                        "vsetvli t0, zero, e16, m1\n\t"
                        "vle16.v v8, (%[p])\n\t"
                        "addi t1, %[p], 256\n\t vle16.v v9, (t1)\n\t"
                        "addi t1, %[p], 512\n\t vle16.v v10, (t1)\n\t"
                        "addi t1, %[p], 768\n\t vle16.v v11, (t1)\n\t"
                        "addi t1, %[p], 1024\n\t vle16.v v12, (t1)\n\t"
                        "addi t1, %[p], 1280\n\t vle16.v v13, (t1)\n\t"
                        "addi t1, %[p], 1536\n\t vle16.v v14, (t1)\n\t"
                        "addi t1, %[p], 1792\n\t vle16.v v15, (t1)\n\t"
                        "smt.vpack.vv v16, v8, v12, 1\n\t"
                        "smt.vpack.vv v18, v9, v13, 1\n\t"
                        "smt.vpack.vv v20, v10, v14, 1\n\t"
                        "smt.vpack.vv v22, v11, v15, 1\n\t"
                        "smt.vpack.vv v24, v16, v20, 1\n\t"
                        "smt.vpack.vv v26, v17, v21, 1\n\t"
                        "smt.vpack.vv v28, v18, v22, 1\n\t"
                        "smt.vpack.vv v30, v19, v23, 1\n\t"
                        "smt.vpack.vv v8, v24, v28, 1\n\t"
                        "smt.vpack.vv v10, v25, v29, 1\n\t"
                        "smt.vpack.vv v12, v26, v30, 1\n\t"
                        "smt.vpack.vv v14, v27, v31, 1\n\t"
                        "mv t1, %[d]\n\t vse16.v v8, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v9, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v10, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v11, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v12, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v13, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v14, (t1)\n\t"
                        "add t1, t1, %[st]\n\t vse16.v v15, (t1)\n\t"
                        : : [p]"r"(p), [d]"r"(d), [st]"r"(kst)
                        : "memory", "t0", "t1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
                }
            }
            return;
        }
        const long kst = (long)nkt * 128;   // bytes between kk blocks
        for (int kt = 0; kt < nkt; kt++) {
            const f16 *row = K + (size_t)kh * (size_t)hs
                + (size_t)(kt * 8) * HD;
            for (int dh = 0; dh < 2; dh++) {
                const f16 *p = row + dh * 64;
                f16 *d = kp + ((size_t)(dh * 8) * nkt + kt) * 64;
                __asm__ volatile(
                    "vsetvli t0, zero, e16, m1\n\t"
                    "vle16.v v8, (%[p])\n\t"
                    "addi t1, %[p], 256\n\t vle16.v v9, (t1)\n\t"
                    "addi t1, %[p], 512\n\t vle16.v v10, (t1)\n\t"
                    "addi t1, %[p], 768\n\t vle16.v v11, (t1)\n\t"
                    "addi t1, %[p], 1024\n\t vle16.v v12, (t1)\n\t"
                    "addi t1, %[p], 1280\n\t vle16.v v13, (t1)\n\t"
                    "addi t1, %[p], 1536\n\t vle16.v v14, (t1)\n\t"
                    "addi t1, %[p], 1792\n\t vle16.v v15, (t1)\n\t"
                    "smt.vpack.vv v16, v8, v12, 1\n\t"
                    "smt.vpack.vv v18, v9, v13, 1\n\t"
                    "smt.vpack.vv v20, v10, v14, 1\n\t"
                    "smt.vpack.vv v22, v11, v15, 1\n\t"
                    "smt.vpack.vv v24, v16, v20, 1\n\t"
                    "smt.vpack.vv v26, v17, v21, 1\n\t"
                    "smt.vpack.vv v28, v18, v22, 1\n\t"
                    "smt.vpack.vv v30, v19, v23, 1\n\t"
                    "smt.vpack.vv v8, v24, v28, 1\n\t"
                    "smt.vpack.vv v10, v25, v29, 1\n\t"
                    "smt.vpack.vv v12, v26, v30, 1\n\t"
                    "smt.vpack.vv v14, v27, v31, 1\n\t"
                    "mv t1, %[d]\n\t vse16.v v8, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v9, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v10, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v11, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v12, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v13, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v14, (t1)\n\t"
                    "add t1, t1, %[st]\n\t vse16.v v15, (t1)\n\t"
                    : : [p]"r"(p), [d]"r"(d), [st]"r"(kst)
                    : "memory", "t0", "t1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                      "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                      "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
            }
        }
        return;
    }
    // wave 62: row-outer loads (two 64-half vector loads per row, 8-half
    // chunks written with vslidedown) instead of 16-byte strided loads per
    // (kk, row); same bytes in the same layout (O bitwise equal).
    const size_t vl64 = __riscv_vsetvl_e16m1(64);
    for (int kt = 0; kt < nkt; kt++)
        for (int r = 0; r < 8; r++) {
            const f16 *row = K + (size_t)kh * (size_t)hs
                + (size_t)(kt * 8 + r) * HD;
            vfloat16m1_t va = __riscv_vle16_v_f16m1(row, vl64);
            vfloat16m1_t vb = __riscv_vle16_v_f16m1(row + 64, vl64);
            for (int k = 0; k < 8; k++) {
                size_t vl8 = __riscv_vsetvl_e16m1(8);
                __riscv_vse16_v_f16m1(kp + ((size_t)k * nkt + kt) * 64 + r * 8,
                    __riscv_vslidedown_vx_f16m1(va, (size_t)(k * 8), vl64), vl8);
                __riscv_vse16_v_f16m1(kp + ((size_t)(8 + k) * nkt + kt) * 64 + r * 8,
                    __riscv_vslidedown_vx_f16m1(vb, (size_t)(k * 8), vl64), vl8);
            }
        }
}

// wave 74: 8x8 element transpose with smt.vpack.vv (imm2=0 = interleave at
// SEW=16 bits; VLEN=1024 / A100).  The same three-stage network as
// pack_q64_e but at element granularity: [token k][ds][dim r] -> [ds][r][k].
// Eight token rows x 64 dims load as eight m1 registers; after the three
// stages (pairings k2 / k1 / k0 of the logical token bits) register ds holds
// [r 0..7][k 0..7] = the packed Vt layout.  Replaces the scalar 8x8
// transpose (wave-4 measurement: vectorizing it with narrow strided loads is
// 26x slower); bitwise equal; probe 0.177 -> 0.020 ms/head.
// wave 43: hs = KV head stride in elements, same convention as pack_k_e.
static void pack_v_e(const f16 *V, int N, long hs, int kh, f16 *vt) {
    const int nkg = N / 8;
    for (int kg = 0; kg < nkg; kg++) {
        const f16 *base = V + (size_t)kh * (size_t)hs + (size_t)(kg * 8) * HD;
        f16 *dst = vt + (size_t)kg * 1024;
        for (int h = 0; h < 2; h++) {
            const f16 *p = base + h * 64;
            f16 *d = dst + h * 512;
            __asm__ volatile(
                "vsetvli t0, zero, e16, m1\n\t"
                "vle16.v v8, (%[p])\n\t"
                "addi t1, %[p], 256\n\t vle16.v v9, (t1)\n\t"
                "addi t1, %[p], 512\n\t vle16.v v10, (t1)\n\t"
                "addi t1, %[p], 768\n\t vle16.v v11, (t1)\n\t"
                "addi t1, %[p], 1024\n\t vle16.v v12, (t1)\n\t"
                "addi t1, %[p], 1280\n\t vle16.v v13, (t1)\n\t"
                "addi t1, %[p], 1536\n\t vle16.v v14, (t1)\n\t"
                "addi t1, %[p], 1792\n\t vle16.v v15, (t1)\n\t"
                "smt.vpack.vv v16, v8, v12, 0\n\t"
                "smt.vpack.vv v18, v9, v13, 0\n\t"
                "smt.vpack.vv v20, v10, v14, 0\n\t"
                "smt.vpack.vv v22, v11, v15, 0\n\t"
                "smt.vpack.vv v24, v16, v20, 0\n\t"
                "smt.vpack.vv v26, v17, v21, 0\n\t"
                "smt.vpack.vv v28, v18, v22, 0\n\t"
                "smt.vpack.vv v30, v19, v23, 0\n\t"
                "smt.vpack.vv v8, v24, v28, 0\n\t"
                "smt.vpack.vv v10, v25, v29, 0\n\t"
                "smt.vpack.vv v12, v26, v30, 0\n\t"
                "smt.vpack.vv v14, v27, v31, 0\n\t"
                "mv t1, %[d]\n\t vse16.v v8, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v9, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v10, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v11, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v12, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v13, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v14, (t1)\n\t"
                "addi t1, t1, 128\n\t vse16.v v15, (t1)\n\t"
                : : [p]"r"(p), [d]"r"(d)
                : "memory", "t0", "t1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                  "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        }
    }
}

struct WArgs { const f16 *Q, *K, *V; float *O; int N, NH, nkvg; long orow, ohead; int qs; long khs, vhs; int qbs;
               uint8_t *a16 = nullptr; int nreal = 0; int owrite_tok0 = -1;
               // wave 114: X100 o_proj A8 direct epilogue (tl_prefill_attn_set_a8)
               uint8_t *a8 = nullptr; long a8stride = 0; int a8nb = 0, a8bk = 0, a8blkb = 0;
               int a8tok0 = -1, a8nreal = 0;
               // wave 127: qblock completion flags (overlap path)
               int prog = 0; };

struct WkE {
    f16 *kp; f16 *vt; f16 *qp; float *s; f16 *pt; f16 *vtcm;
    f16 fq[16 * 512]; float fs[32 * 64]; f16 fpt[32 * 64];
    f16 fv[8192];
    int pid; float *ot; float ms[8 * 64]; float lv[8][64];
    int kbmaj; f16 *kblk;
    f16 *qp2; float *ot2; float ms2[8 * 64]; float lv2[8][64];  // wave 65 pair head
    float fb[BM64E * HD] __attribute__((aligned(64)));
    // wave 63: direct A16 epilogue scratch (8 rows x 128 dims); wave 72
    // packs it with a 256 B vector load + nibble split + u32 gather.
    int8_t a16q[16 * 64] __attribute__((aligned(64)));
    int tcmv;   // wave 125: V pack resident in TCM (N <= 512), no copy_v16k
    // wave 126: partial V residency in spare TCM for every layout.
    // vtcs is the 16 KB staging block (vtcm may point into vtres).
    f16 *vtcs; f16 *vtres; int vtres_n;
};
static WkE g_wkE[8];
static f16 *g_kbuf[8], *g_vbuf[8];
static size_t g_kcap[8];
static size_t g_tcm_seen[8];
static unsigned long g_base_seen[8];

// wave 53: attention epilogue can emit the A16 group for o_proj directly, so
// the FFN kernel copies A16 into TCM instead of re-reading fp32 O.  a16_pack128
// is the nibble-plane split of m16_pack128 (prefill_m16.h) specialized to one
// 128-element group (one head, 16 tokens = 2304 B); wave 63 packs it straight
// from the O accumulators with the same per-row scale and rounding ops, so the
// bytes stay bitwise identical to packing the fp32 O matrix with
// quantize_pack16.
static uint8_t * g_a16_out = nullptr;
static int g_a16_nreal = 0;
extern "C" void tl_prefill_attn_set_a16(void * a16, int nreal) {
    g_a16_out = (uint8_t *)a16;
    g_a16_nreal = a16 ? nreal : 0;
}
// wave 95: when the X100 FFN helper takes the last token blocks, the attention
// A16 epilogue also writes the fp32 O rows for query blocks that intersect
// tokens >= owrite_tok0 (-1 = off, bitwise-identical default path).
static int g_owrite_tok0 = -1;
extern "C" void tl_prefill_attn_set_owrite(int tok0) { g_owrite_tok0 = tok0; }
// wave 114: X100 o_proj A8 direct epilogue.  When the X100 FFN helper takes
// the last token blocks and a KV head's q-head pair fills exactly one BK
// block of the o_proj input (nkvg=2 shapes, BK == 2*HD), the attention pair
// epilogue quantizes its fp32 O rows straight into the helper's g_A8 buffer
// instead of writing fp32 O (and the helper skips its aquant stage).  a8 =
// nullptr switches the path off (bitwise-identical default).
static uint8_t * g_a8_out = nullptr;
static long g_a8_stride = 0;
static int g_a8_nb = 0, g_a8_bk = 0, g_a8_blkb = 0, g_a8_tok0 = -1, g_a8_nreal = 0;
static int g_a8_written = 0;
extern "C" void tl_prefill_attn_set_a8(void * a8, long stride, int nb, int bk, int blkb,
                                        int tok0, int nreal) {
    g_a8_out = (uint8_t *)a8;
    g_a8_stride = stride; g_a8_nb = nb; g_a8_bk = bk; g_a8_blkb = blkb;
    g_a8_tok0 = a8 ? tok0 : -1;
    g_a8_nreal = nreal;
    g_a8_written = 0;
}
extern "C" int tl_prefill_attn_a8_written() { return g_a8_written; }
// wave 127: qblock completion flags for overlapping the X100 FFN job with
// the tail of the attention launch.  Every task sets bit qb on its slot
// after its last head slice finished qblock qb (epilogue and A8 writes
// included).  Gated by WArgs::prog (0 = default path, no writes).
static uint64_t g_qprog[8];
static int g_prog_on = 0;
static spert::Future g_afutA, g_afutB;
static int g_async_live = 0;
extern "C" void tl_prefill_attn_prog_reset() {
    for (int i = 0; i < 8; i++) __atomic_store_n(&g_qprog[i], 0ULL, __ATOMIC_RELAXED);
    g_prog_on = 1;
}
extern "C" void tl_prefill_attn_prog_off() { g_prog_on = 0; }
extern "C" int tl_prefill_attn_prog_count(int qb) {
    int c = 0;
    for (int i = 0; i < 8; i++) {
        const uint64_t v = __atomic_load_n(&g_qprog[i], __ATOMIC_ACQUIRE);
        if ((v >> qb) & 1ULL) c++;
    }
    return c;
}
// wave 72: per-kb u32 gather index for the A16 pack.  After nibble splitting a
// contiguous kb slice of a16q ([ds 4][row 8][8 dims] -> 128 bytes) the u32
// lanes are [ds][row]; the output layout wants [row][ds] (row*4 + ds).
static const uint32_t g_a16pk32[32] = {
    0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
    4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31
};
static inline void a16_pack128(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
    size_t vl8 = __riscv_vsetvl_e8m1(128);
    vuint8m1_t vb = __riscv_vle8_v_u8m1(src, vl8);
    size_t vl16 = __riscv_vsetvl_e16m1(64);
    vuint16m1_t u = __riscv_vreinterpret_v_u8m1_u16m1(vb);
    vuint16m1_t lo16 = __riscv_vor_vv_u16m1(
        __riscv_vand_vx_u16m1(u, 0x000F, vl16),
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x00F0, vl16), vl16);
    vuint16m1_t hi16 = __riscv_vor_vv_u16m1(
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x000F, vl16),
        __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 8, vl16), 0x00F0, vl16), vl16);
    vuint8mf2_t lo8 = __riscv_vnsrl_wx_u8mf2(lo16, 0, vl16);
    vuint8mf2_t hi8 = __riscv_vnsrl_wx_u8mf2(hi16, 0, vl16);
    __riscv_vse8_v_u8mf2(dlo, lo8, vl16);
    __riscv_vse8_v_u8mf2(dhi, hi8, vl16);
}
// wave 63: scale folding + exp2 polynomial with exact c0 = 1.0 + lazy max updates.
// TL_SC2 = (1/sqrt(128)) * log2(e) folds the softmax scale and the exp2 conversion
// into one fma (the score vector stays in log2 units); the degree-3 minimax fit of
// 2^f on [-0.5, 0.5] has max relative error 1.76e-4 (below the f16 P rounding) and
// p(0) = 1.0 exactly, so the rescale factor exp2(mold - mv) is exactly 1.0 on rows
// whose reference max did not change.
static constexpr float TL_SC2 = 0.12751743082459868f;
static constexpr float TL_C0 = 0.054602537f, TL_C1 = 0.241924296f, TL_C2 = 0.693316513f;
static inline vfloat32m2_t vexp2_m2(vfloat32m2_t z, size_t vl) {
    z = __riscv_vfmax_vf_f32m2(z, -120.0f, vl);
    vint32m2_t ni = __riscv_vfcvt_x_f_v_i32m2(z, vl);
    vfloat32m2_t n = __riscv_vfcvt_f_x_v_f32m2(ni, vl);
    vfloat32m2_t f = __riscv_vfsub_vv_f32m2(z, n, vl);
    vfloat32m2_t p = __riscv_vfmv_v_f_f32m2(TL_C0, vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(TL_C1, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(TL_C2, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(1.0f, vl), vl);
    vint32m2_t e = __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(ni, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_i32m2_f32m2(e), vl);
}

// wave 76: 16 KB V-block copy (e8m8, VLEN=1024 A100).  Four independent
// 1024 B register groups per iteration so the loads can overlap; clobbers all
// vector registers (no vector value is live across the V-block copy).
static inline void copy_v16k(const uint8_t *cs, uint8_t *cd) {
    long cnt = 4;
    const long st = 4096;
    __asm__ volatile(
        "vsetvli t0, zero, e8, m8\n\t"
        "1:\n\t"
        "addi t1, %[s], 1024\n\t"
        "addi t2, t1, 1024\n\t"
        "addi t3, t2, 1024\n\t"
        "vle8.v v0, (%[s])\n\t"
        "vle8.v v8, (t1)\n\t"
        "vle8.v v16, (t2)\n\t"
        "vle8.v v24, (t3)\n\t"
        "addi t1, %[d], 1024\n\t"
        "addi t2, t1, 1024\n\t"
        "addi t3, t2, 1024\n\t"
        "vse8.v v0, (%[d])\n\t"
        "vse8.v v8, (t1)\n\t"
        "vse8.v v16, (t2)\n\t"
        "vse8.v v24, (t3)\n\t"
        "add %[s], %[s], %[st]\n\t"
        "add %[d], %[d], %[st]\n\t"
        "addi %[cnt], %[cnt], -1\n\t"
        "bnez %[cnt], 1b\n\t"
        : [s]"+r"(cs), [d]"+r"(cd), [cnt]"+r"(cnt)
        : [st]"r"(st)
        : "cc","memory","t0","t1","t2","t3",
          "v0","v1","v2","v3","v4","v5","v6","v7",
          "v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}


// wave 114: quantize the fp32 O rows of a head pair (one KV head's nkvg=2 q
// heads = exactly one BK block of the o_proj input) straight into the X100 A8
// layout (x100_ffn.h: two 8-row tiles per 16-row block, each (BK/16)*128 B
// chunks + 32 f32 scales).  Same per-(row, BK block) absmax scale rules and
// element rounding as the helper's a8_set_row on the fp32 O rows, so the
// bytes are bitwise equal to the old fp32 O write + aquant stage.
static void a8_pair_block(WkE &w, const WArgs &a, const float *ot0, const float *ot1,
                          const float *lv0, const float *lv1, int q0, int b, int blk) {
    (void)w;
    const size_t vl = 64;
    const vuint32m2_t ixbc = __riscv_vle32_v_u32m2(g_ixbc, vl);
    const int bl_local = (q0 + b * 16 - a.a8tok0) / 16;
    uint8_t *blkbase = a.a8 + (size_t)bl_local * (size_t)a.a8stride;
    g_a8_written = 1;
    for (int hh = 0; hh < 2; hh++) {
        const int g = b * 2 + hh;
        const float *acc0 = ot0 + g * 1024;
        const float *acc1 = ot1 + g * 1024;
        const int rbase = q0 + g * 8;
        const int nval = a.a8nreal - rbase;
        const int partial = nval < 8;
        vbool16_t rmask;
        if (partial)
            rmask = __riscv_vmslt_vx_i32m2_b16(__riscv_vle32_v_i32m2(g_rowIx, vl), nval, vl);
        vfloat32m2_t invv0 = __riscv_vfrdiv_vf_f32m2(
            rowsum8_t(__riscv_vle32_v_f32m2(lv0 + g * 64, vl), ixbc, vl), 1.0f, vl);
        vfloat32m2_t invv1 = __riscv_vfrdiv_vf_f32m2(
            rowsum8_t(__riscv_vle32_v_f32m2(lv1 + g * 64, vl), ixbc, vl), 1.0f, vl);
        vfloat32m2_t amax = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (int ds = 0; ds < 16; ds++) {
            vfloat32m2_t x0 = __riscv_vfmul_vv_f32m2(
                __riscv_vle32_v_f32m2(acc0 + ds * 64, vl), invv0, vl);
            if (partial)
                x0 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), x0, rmask, vl);
            amax = __riscv_vfmax_vv_f32m2(amax, __riscv_vfabs_v_f32m2(x0, vl), vl);
            vfloat32m2_t x1 = __riscv_vfmul_vv_f32m2(
                __riscv_vle32_v_f32m2(acc1 + ds * 64, vl), invv1, vl);
            if (partial)
                x1 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), x1, rmask, vl);
            amax = __riscv_vfmax_vv_f32m2(amax, __riscv_vfabs_v_f32m2(x1, vl), vl);
        }
        vfloat32m2_t rmax = rowmax8_s(amax, ixbc, vl);
        float mxs[64] __attribute__((aligned(64)));
        st32(mxs, rmax, vl);
        uint8_t *bd = blkbase + (size_t)(hh * a.a8nb + blk) * (size_t)a.a8blkb;
        float *sc = (float *)(bd + a.a8blkb - 32);
        float invcs[64] __attribute__((aligned(64)));
        for (int q = 0; q < 8; q++) {
            const float mx = mxs[q * 8];
            float d = mx * (1.0f / 127.0f);
            const float invd = (d < 1e-30f) ? 1e30f : (127.0f / mx);
            if (d < 1e-30f) d = 1e-30f;
            sc[q] = d;
            for (int j = 0; j < 8; j++) invcs[q * 8 + j] = invd;
        }
        vfloat32m2_t invdv = __riscv_vle32_v_f32m2(invcs, vl);
        for (int ds = 0; ds < 16; ds++) {
            const int kh = ds & 1;
            vfloat32m2_t y0 = __riscv_vfmul_vv_f32m2(
                __riscv_vle32_v_f32m2(acc0 + ds * 64, vl), invv0, vl);
            if (partial)
                y0 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), y0, rmask, vl);
            vfloat32m2_t x0 = __riscv_vfmul_vv_f32m2(y0, invdv, vl);
            vint32m2_t q0i = __riscv_vfcvt_x_f_v_i32m2(x0, vl);
            q0i = __riscv_vmax_vx_i32m2(q0i, -127, vl);
            q0i = __riscv_vmin_vx_i32m2(q0i, 127, vl);
            vint16m1_t q016 = __riscv_vncvt_x_x_w_i16m1(q0i, vl);
            vint8mf2_t q08 = __riscv_vncvt_x_x_w_i8mf2(q016, vl);
            uint8_t *dst0 = bd + (size_t)(ds >> 1) * 128 + (size_t)kh * 32;
            __riscv_vse8_v_i8mf2((int8_t *)dst0, q08, 32);
            vint8mf2_t q08b = __riscv_vslidedown_vx_i8mf2(q08, 32, vl);
            __riscv_vse8_v_i8mf2((int8_t *)(dst0 + 64), q08b, 32);
            vfloat32m2_t y1 = __riscv_vfmul_vv_f32m2(
                __riscv_vle32_v_f32m2(acc1 + ds * 64, vl), invv1, vl);
            if (partial)
                y1 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), y1, rmask, vl);
            vfloat32m2_t x1 = __riscv_vfmul_vv_f32m2(y1, invdv, vl);
            vint32m2_t q1i = __riscv_vfcvt_x_f_v_i32m2(x1, vl);
            q1i = __riscv_vmax_vx_i32m2(q1i, -127, vl);
            q1i = __riscv_vmin_vx_i32m2(q1i, 127, vl);
            vint16m1_t q116 = __riscv_vncvt_x_x_w_i16m1(q1i, vl);
            vint8mf2_t q18 = __riscv_vncvt_x_x_w_i8mf2(q116, vl);
            uint8_t *dst1 = bd + (size_t)(HD / 16 + (ds >> 1)) * 128 + (size_t)kh * 32;
            __riscv_vse8_v_i8mf2((int8_t *)dst1, q18, 32);
            vint8mf2_t q18b = __riscv_vslidedown_vx_i8mf2(q18, 32, vl);
            __riscv_vse8_v_i8mf2((int8_t *)(dst1 + 64), q18b, 32);
        }
    }
}

// One or two query heads of a KV head over all key blocks (wave 65: h1 >= 0
// runs a pair that shares each V block copy); the 64-row Q pack and the 8x8
// subgroup accumulators follow wave 4 exactly. Output is token-major fp32.
static void attn_pair_e(WkE &w, const WArgs &a, int h0, int h1, int bs, int qbs, int mark_last) {
    const size_t vl = 64;
    const vuint32m2_t ixbc = __riscv_vle32_v_u32m2(g_ixbc, vl);
    const int N = a.N, nkt = N / 8;
const int nqb = N / BM64E;
    const int nh = h1 >= 0 ? 2 : 1;
    float *const ots[2] = { w.ot, w.ot2 };
    f16 *const qps[2] = { w.qp, w.qp2 };
    float *const mss[2] = { w.ms, w.ms2 };
    float *const lvs[2] = { &w.lv[0][0], &w.lv2[0][0] };
    const int hs[2] = { h0, h1 };
    // wave 114: when the X100 helper takes the last token blocks and this
    // pair (h0, h0+1) exactly fills one A8 K block (nkvg=2 shapes, BK == 2*HD),
    // the pair epilogue writes the int8 A8 block for those token blocks.
    const bool a8_pair = a.a8 && a.a8tok0 >= 0 && a.a8tok0 == a.owrite_tok0 &&
        nh == 2 && h1 == h0 + 1 && a.a8stride > 0 && a.a8nb > 0 && a.a8bk > 0 && a.a8blkb > 0 &&
        ((h0 * HD) % a.a8bk) == 0 && ((h0 + 2) * HD) == (((h0 * HD) / a.a8bk) + 1) * a.a8bk;
    const int a8_blk = a8_pair ? (h0 * HD) / a.a8bk : 0;
    const bool a8_pair_ok = a8_pair && a8_blk < a.a8nb;
    for (int i = 0; i < nqb; i++) {
        // wave 50: q-block pair split.  The front/back order pairs i=2k with
        // i=2k+1, i.e. qblocks {k, nqb-1-k}, whose causal work (k+1)+(nqb-k)
        // is the same nqb+1 for every k; distribute the pairs by k % qbs.
        if (qbs > 1 && (((i >> 1) % qbs) != bs)) continue;
        const int qb = (i & 1) ? (nqb - 1 - i / 2) : (i / 2);
        const int q0 = qb * BM64E;
        const int nkb = (q0 + BM64E - 1 + BN) / BN;
        float msmin[2][8];
        for (int hi = 0; hi < nh; hi++) {
            // wave 76: explicit vector fills for lv (0) and ms (-1e30): GCC
            // called memset for the zero loop on every head and every qblock.
            {
                const size_t v64 = __riscv_vsetvl_e32m2(64);
                const vfloat32m2_t vz = __riscv_vfmv_v_f_f32m2(0.0f, v64);
                const vfloat32m2_t vm1 = __riscv_vfmv_v_f_f32m2(-1e30f, v64);
                for (int g = 0; g < 8; g++)
                    __riscv_vse32_v_f32m2(lvs[hi] + g * 64, vz, v64);
                for (int g = 0; g < 8; g++)
                    __riscv_vse32_v_f32m2(mss[hi] + g * 64, vm1, v64);
            }
            for (int k = 0; k < 8; k++) msmin[hi][k] = -1e30f;
            pack_q64_e(a.Q, N, hs[hi], q0, qps[hi]);
        }
        for (int kb = 0; kb < nkb; kb++) {
            const f16 *kbase;
            long kstride = (long)nkt * 128;
            if (w.kbmaj) {
                copy_v16k((const uint8_t *)(w.kp + (size_t)kb * 8192),
                          (uint8_t *)w.kblk);
                kbase = w.kblk;
                kstride = 1024;
            } else {
                kbase = w.kp + (size_t)kb * 8 * 64;
            }
            if (w.tcmv) {
                // wave 125: V pack lives in TCM at npad <= 512; point vtcm at
                // the same 16 KB block in place instead of copying it every
                // (qblock, kb) pair (byte-identical reads, no extra pointer
                // kept live across the softmax loop).
                w.vtcm = w.vt + (size_t)kb * 8 * 16 * 64;
            } else if (w.vtres && kb < w.vtres_n) {
                // wave 126: kb is one of the V blocks resident in spare TCM
                // (filled once after pack_v_e); point vtcm at it in place.
                w.vtcm = w.vtres + (size_t)kb * 8 * 16 * 64;
            } else {
                // wave 76: 16 KB V-block copy as a 4-group m8 loop (4 KB per
                // iteration, groups v0/v8/v16/v24).  GCC unrolled the wave-38
                // intrinsic loop into 16 serial vle8->vse8 pairs on one group
                // plus ~370 instructions of address arithmetic; four
                // independent load groups overlap the load latency and the
                // pointer walk costs two addi per 4 KB.  Same bytes.
                // wave 126: restore the staging base after a resident kb.
                copy_v16k((const uint8_t *)(w.vt + (size_t)kb * 8 * 16 * 64),
                          (uint8_t *)w.vtcs);
                w.vtcm = w.vtcs;
            }
            const int diag = (kb * BN == q0);
            for (int g = 0; g < BM64E / 32; g++) {
                const int r0 = q0 + g * 32;
                if (kb * BN > r0 + 31) continue;
                const int nkg = (diag && g == 0) ? 4 : 8;
                // wave 65: a head pair reuses the V block copied above.
                for (int hi = 0; hi < nh; hi++) {
                float *ot = ots[hi];
                float *ms_all = mss[hi];
                float *lv_all = lvs[hi];
                f16 *qp = qps[hi];
                qk_block_m32(qp + g * 256, kbase, kstride, w.s, (diag && g == 0) ? 2 : 4);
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
                        float *acc = ot + g8 * 1024;
                        float *sh = w.s + H * 128;
                        int jlim = 8;
                        if (kb * BN + BN - 1 > rh) {
                            // wave 65: causal-diagonal block.  Tiles j > u are fully
                            // masked for the whole 8-row group (u = group index inside
                            // the block); skip their mask, exp and P store (P zeroed
                            // for the key groups pv_block_m32 still reads).  Skipped
                            // tiles would only have added ~2^-120 to psum, which is
                            // below f32 resolution of every row sum, and their f16 P
                            // is zero either way.
                            jlim = ((rh - kb * BN) >> 3) + 1;
                            // wave 71: only the diagonal tile j = u has any masked
                            // lane (tiles j < u have max key = kb*BN + u*8 - 1 < rh,
                            // so their mask is empty); skip the no-op stores.
                            {
                                const int j = jlim - 1;
                                float *sj = w.s + (j >> 1) * 512 + H * 128 + (j & 1) * 64;
                                vint32m2_t kv = __riscv_vadd_vx_i32m2(__riscv_vle32_v_i32m2(g_offE, vl), kb * BN + j * 8, vl);
                                vbool16_t msk = __riscv_vmsgt_vx_i32m2_b16(kv, rh, vl);
                                vfloat32m2_t tj = ld32(sj, vl);
                                tj = __riscv_vfmerge_vfm_f32m2(tj, -1e30f, msk, vl);
                                st32(sj, tj, vl);
                            }
                            vfloat16m1_t vz = __riscv_vfmv_v_f_f16m1((f16)0, vl);
                            for (int j = jlim; j < nkg; j++)
                                __riscv_vse16_v_f16m1(w.pt + j * 256 + H * 64, vz, vl);
                        }
                        // wave 75: walk the s tiles by pointer in pairs instead of
                        // rebuilding (j>>1)*512 + (j&1)*64 each step.  Same tiles in
                        // the same order; max is exact.
                        vfloat32m2_t tmax = ld32(sh, vl);
                        {
                            const float *sp = sh;
                            int j = 1;
                            for (; j + 1 < jlim; j += 2) {
                                tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(sp + 64, vl), vl);
                                tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(sp + 512, vl), vl);
                                sp += 512;
                            }
                            if (j < jlim)
                                tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(sp + 64, vl), vl);
                        }
                        float *ms = ms_all + g8 * 64;
                        // wave 64: exact fast path for the lazy block max.  The lazy
                        // rule needs a row's block max > its own reference + 8; the
                        // cheap sufficient test below checks every lane of tmax against
                        // (min reference over the group + 7.99) / TL_SC2.  When it
                        // passes, no row can update, so the rowmax slide tree, the
                        // per-row compare and the reference store are skipped with
                        // identical arithmetic.  msmin is refreshed only on an update.
                        // Gated to N >= 512: real-data hit rate is 66-78 percent at
                        // N=512/1024 but 20-45 percent below (most blocks are a
                        // qblock's uninitialised first block), so the extra compare
                        // does not pay off at small N.
                        int slow = 1;
                        if (N >= 512 && msmin[hi][g8] > -1e29f) {
                            float th = (msmin[hi][g8] + 7.99f) * (1.0f / TL_SC2);
                            vbool16_t big = __riscv_vmfgt_vf_f32m2_b16(tmax, th, vl);
                            slow = __riscv_vfirst_m_b16(big, vl) >= 0;
                        }
                        vfloat32m2_t mold = ld32(ms, vl);
                        vfloat32m2_t mv = mold;
                        int need_scale = 0;
                        if (slow) {
                            vfloat32m2_t m8 = __riscv_vfmul_vf_f32m2(rowmax8_s(tmax, ixbc, vl), TL_SC2, vl);
                            vfloat32m2_t mthr = __riscv_vfadd_vf_f32m2(mold, 8.0f, vl);
                            vbool16_t chg = __riscv_vmflt_vv_f32m2_b16(mthr, m8, vl);
                            need_scale = __riscv_vfirst_m_b16(chg, vl) >= 0;
                            mv = need_scale ? __riscv_vmerge_vvm_f32m2(mold, m8, chg, vl) : mold;
                            if (need_scale) {
                                st32(ms, mv, vl);
                                float mn = 1e30f;
                                for (int q = 0; q < 8; q++) {
                                    float x = ms_all[g8 * 64 + q * 8];
                                    if (x < mn) mn = x;
                                }
                                msmin[hi][g8] = mn;
                            }
                        }
                        vfloat32m2_t psum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                        const vfloat32m2_t vsc2 = __riscv_vfmv_v_f_f32m2(TL_SC2, vl);
                        const vfloat32m2_t negmv = __riscv_vfneg_v_f32m2(mv, vl);
                        const vfloat32m2_t vc1 = __riscv_vfmv_v_f_f32m2(TL_C1, vl);
                        const vfloat32m2_t vc2 = __riscv_vfmv_v_f_f32m2(TL_C2, vl);
                        const vfloat32m2_t vc3 = __riscv_vfmv_v_f_f32m2(1.0f, vl);
                        // wave 64: two key tiles per iteration as independent chains
                        // so the A100 vector pipeline overlaps the exp dependency
                        // chain; per-j operation order and the psum accumulation order
                        // are unchanged, so P and the row sums stay bitwise equal.
                        const int jpair = jlim & ~1;
                        const float *sjp = w.s + H * 128;
                        f16 *ptp = w.pt + H * 64;
                        for (int j = 0; j < jpair; j += 2, sjp += 512, ptp += 512) {
                            vfloat32m2_t z0 = __riscv_vfmadd_vv_f32m2(ld32(sjp, vl), vsc2, negmv, vl);
                            vfloat32m2_t z1 = __riscv_vfmadd_vv_f32m2(ld32(sjp + 64, vl), vsc2, negmv, vl);
                            z0 = __riscv_vfmax_vf_f32m2(z0, -120.0f, vl);
                            z1 = __riscv_vfmax_vf_f32m2(z1, -120.0f, vl);
                            // wave 71: round to integer via the 1.5*2^23 magic add
                            // (RNE, bitwise equal to vfcvt.x.f + vfcvt.f.x); t's low
                            // mantissa bits are ni, so (t << 23) is ni << 23.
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
                            // wave 70: psum adds first, then one e16 block converts and
                            // stores both tiles (halves the vsetvli toggles per pair;
                            // same per-j psum order and P bits, O/A16 bitwise equal).
                            psum = __riscv_vfadd_vv_f32m2(psum, p0, vl);
                            psum = __riscv_vfadd_vv_f32m2(psum, p1, vl);
                            vfloat16m1_t q0 = __riscv_vfncvt_f_f_w_f16m1(p0, vl);
                            vfloat16m1_t q1 = __riscv_vfncvt_f_f_w_f16m1(p1, vl);
                            __riscv_vse16_v_f16m1(ptp, q0, vl);
                            __riscv_vse16_v_f16m1(ptp + 256, q1, vl);
                        }
                        if (jlim & 1) {
                            const int j = jlim - 1;
                            float *sj0 = w.s + (j >> 1) * 512 + H * 128;
                            vfloat32m2_t z0 = __riscv_vfmadd_vv_f32m2(ld32(sj0, vl), vsc2, negmv, vl);
                            z0 = __riscv_vfmax_vf_f32m2(z0, -120.0f, vl);
                            vfloat32m2_t t0 = __riscv_vfadd_vf_f32m2(z0, 12582912.0f, vl);
                            vfloat32m2_t f0 = __riscv_vfsub_vv_f32m2(z0, __riscv_vfsub_vf_f32m2(t0, 12582912.0f, vl), vl);
                            vint32m2_t e0 = __riscv_vsll_vx_i32m2(__riscv_vreinterpret_v_f32m2_i32m2(t0), 23, vl);
                            vfloat32m2_t p0 = __riscv_vfmv_v_f_f32m2(TL_C0, vl);
                            p0 = __riscv_vfmadd_vv_f32m2(p0, f0, vc1, vl);
                            p0 = __riscv_vfmadd_vv_f32m2(p0, f0, vc2, vl);
                            p0 = __riscv_vfmadd_vv_f32m2(p0, f0, vc3, vl);
                            p0 = __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vadd_vv_i32m2(
                                __riscv_vreinterpret_v_f32m2_i32m2(p0), e0, vl));
                            psum = __riscv_vfadd_vv_f32m2(psum, p0, vl);
                            __riscv_vse16_v_f16m1(w.pt + j * 256 + H * 64, __riscv_vfncvt_f_f_w_f16m1(p0, vl), vl);
                        }
                        if (need_scale) {
                            // wave 70: on a qblock's first key block (kb == 0) the
                            // reference is still the -1e30 sentinel, so avec is 2^-120,
                            // lv is zero (lv = psum) and pv_block_m32_first replaces the
                            // O accumulator instead of rescaling it; skip that 16-chunk
                            // pass.  Identical bits; the nested form matters (g++ 15.2 -O3
                            // -ffast-math miscompiles the combined
                            // `need_scale && kb == 0` if/else-if form: 8192 NaN floats).
                            if (kb != 0) {
                                vfloat32m2_t avec = vexp2_m2(__riscv_vfsub_vv_f32m2(mold, mv, vl), vl);
                                __riscv_vse32_v_f32m2((lv_all + g8 * 64), __riscv_vfadd_vv_f32m2(
                                    __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2((lv_all + g8 * 64), vl), avec, vl),
                                    psum, vl), vl);
                                for (int d = 0; d < 16; d++)
                                    st32(acc + d * 64, __riscv_vfmul_vv_f32m2(ld32(acc + d * 64, vl), avec, vl), vl);
                            } else {
                                __riscv_vse32_v_f32m2((lv_all + g8 * 64), psum, vl);
                            }
                        } else {
                            __riscv_vse32_v_f32m2((lv_all + g8 * 64), __riscv_vfadd_vv_f32m2(
                                __riscv_vle32_v_f32m2((lv_all + g8 * 64), vl), psum, vl), vl);
                        }
                    }
                }
                {
                    float *ob = ot + g * 4096;
                    if (kb == 0)
                        pv_block_m32_first(w.pt, w.vtcm, ob, ob + 1024, ob + 2048, ob + 3072, nkg);
                    else
                        pv_block_m32(w.pt, w.vtcm, ob, ob + 1024, ob + 2048, ob + 3072, nkg);
                }
                }
            }
        }
        for (int hi = 0; hi < nh; hi++) {
        float *ot = ots[hi];
        const float *lv_all = lvs[hi];
        const int h = hs[hi];
        size_t vl8 = __riscv_vsetvl_e32m1(8);
        float invl[8];
        for (int b = 0; b < BM64E / 16; b++) {
            // wave 114: qualifying X100 blocks are written as A8 by
            // a8_pair_block below (both heads at once); skip the per-head
            // fp32 O / A16 work for them.
            const bool a8here = a8_pair_ok && (q0 + b * 16 >= a.a8tok0) &&
                                (q0 + b * 16 < a.a8nreal);
            if (a8here) continue;
            if (!a.a16) {
                for (int hh = 0; hh < 2; hh++) {
                    const int g = b * 2 + hh;
                    const float *acc = ot + g * 1024;
                    vfloat32m2_t lvv = rowsum8_t(__riscv_vle32_v_f32m2(lv_all + g * 64, vl), ixbc, vl);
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
            } else {
                // wave 113: per 16-row block, serve only the consumer of this
                // token block.  X100-offloaded blocks (token block >= owrite_tok0/16)
                // are read as fp32 O rows by the X100 FFN helper and their A16 group
                // is never read (the A100 FFN stops at x100_lim); A100 blocks need
                // the A16 group only.  Same arithmetic as before in both arms, so
                // A16 bytes and fp32 O values are bitwise unchanged.
                const bool xonly = (a.owrite_tok0 >= 0) && (q0 + b * 16 >= a.owrite_tok0);
                if (xonly) {
                    for (int hh = 0; hh < 2; hh++) {
                        const int g = b * 2 + hh;
                        const float *acc = ot + g * 1024;
                        vfloat32m2_t lvv = rowsum8_t(__riscv_vle32_v_f32m2(lv_all + g * 64, vl), ixbc, vl);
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
                } else {
                // wave 63: pack A16 straight from the O accumulators (layout
                // [ds][row][8]) with 64-lane m2 ops instead of writing f32 rows to
                // a16row and re-reading them in a16_qpack16_128; per-row scales and
                // per-element rounding are the same operations, so the A16 bytes are
                // bitwise identical to the wave-53 path (verified with an a16 dump).
                uint8_t *gb = a.a16 + ((size_t)((q0 >> 4) + b) * a.NH + h) * 2304;
                for (int hh = 0; hh < 2; hh++) {
                    const int g = b * 2 + hh;
                    const float *acc = ot + g * 1024;
                    // wave 69: all-vector epilogue scale.  rowsum8_t and rowmax8_s
                    // already replicate each row value across its 8 lanes, so the
                    // per-row 1/sum and f16 max/127/1/h chain run directly on the
                    // 64-lane m2 vectors (vfrdiv.vf reproduces scalar fdiv.s RNE
                    // bitwise) and the f16 scale vector stores straight from h16.
                    // Removes the scalar memory round trips and the two vrgather
                    // broadcasts of the wave-63 path; A16 bytes bitwise equal.
                    vfloat32m2_t lvv = rowsum8_t(__riscv_vle32_v_f32m2(lv_all + g * 64, vl), ixbc, vl);
                    vfloat32m2_t invv = __riscv_vfrdiv_vf_f32m2(lvv, 1.0f, vl);
                    const int rbase = q0 + g * 8;
                    const int nval = a.nreal - rbase;
                    const int partial = nval < 8;
                    vbool16_t rmask;
                    if (partial)
                        rmask = __riscv_vmslt_vx_i32m2_b16(__riscv_vle32_v_i32m2(g_rowIx, vl), nval, vl);
                    vfloat32m2_t amax = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                    for (int ds = 0; ds < 16; ds++) {
                        vfloat32m2_t x = __riscv_vfmul_vv_f32m2(
                            __riscv_vle32_v_f32m2(acc + ds * 64, vl), invv, vl);
                        if (partial)
                            x = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), x, rmask, vl);
                        amax = __riscv_vfmax_vv_f32m2(amax, __riscv_vfabs_v_f32m2(x, vl), vl);
                    }
                    vfloat32m2_t rmax = rowmax8_s(amax, ixbc, vl);
                    vfloat32m2_t hv32 = __riscv_vfmul_vf_f32m2(rmax, 1.0f / 127.0f, vl);
                    hv32 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(1.0f, vl), hv32,
                        __riscv_vmfgt_vf_f32m2_b16(rmax, 1e-12f, vl), vl);
                    vfloat16m1_t h16 = __riscv_vfncvt_f_f_w_f16m1(hv32, vl);
                    hv32 = __riscv_vfwcvt_f_f_v_f32m2(h16, vl);
                    hv32 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(1.0f, vl), hv32,
                        __riscv_vmfgt_vf_f32m2_b16(hv32, 0.0f, vl), vl);
                    h16 = __riscv_vfncvt_f_f_w_f16m1(hv32, vl);
                    vfloat32m2_t hvec = __riscv_vfrdiv_vf_f32m2(hv32, 1.0f, vl);
                    if (!partial) {
                        float sbuf[128] __attribute__((aligned(64)));
                        st32(sbuf, invv, vl);
                        st32(sbuf + 64, invv, vl);
                        const size_t vq4 = __riscv_vsetvl_e32m4(128);
                        vfloat32m4_t invv4 = __riscv_vle32_v_f32m4(sbuf, vq4);
                        st32(sbuf, hvec, vl);
                        st32(sbuf + 64, hvec, vl);
                        vfloat32m4_t hvec4 = __riscv_vle32_v_f32m4(sbuf, vq4);
                        for (int d2 = 0; d2 < 8; d2++) {
                            vfloat32m4_t y = __riscv_vfmul_vv_f32m4(
                                __riscv_vle32_v_f32m4(acc + d2 * 128, vq4), invv4, vq4);
                            vfloat32m4_t x = __riscv_vfmul_vv_f32m4(y, hvec4, vq4);
                            vint16m2_t q16 = __riscv_vfncvt_x_f_w_i16m2(x, vq4);
                            q16 = __riscv_vmax_vx_i16m2(q16, -127, vq4);
                            q16 = __riscv_vmin_vx_i16m2(q16, 127, vq4);
                            vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vq4);
                            __riscv_vse8_v_i8m1(w.a16q + d2 * 128, q8, vq4);
                        }
                    } else {
                        for (int ds = 0; ds < 16; ds++) {
                            vfloat32m2_t y = __riscv_vfmul_vv_f32m2(
                                __riscv_vle32_v_f32m2(acc + ds * 64, vl), invv, vl);
                            vfloat32m2_t x = __riscv_vfmul_vv_f32m2(y, hvec, vl);
                            x = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), x, rmask, vl);
                            vint16m1_t q16 = __riscv_vfncvt_x_f_w_i16m1(x, vl);
                            q16 = __riscv_vmax_vx_i16m1(q16, -127, vl);
                            q16 = __riscv_vmin_vx_i16m1(q16, 127, vl);
                            vint8mf2_t q8 = __riscv_vncvt_x_x_w_i8mf2(q16, vl);
                            __riscv_vse8_v_i8mf2(w.a16q + ds * 64, q8, vl);
                        }
                    }
                    {
                        _Float16 *va = (_Float16 *)(gb + hh * 1152 + 1024);
                        __riscv_vse16_v_f16m1(va, h16, vl);
                    }
                    // wave 72: 256 B kb slice (4 ds x 8 rows x 8 dims) is one
                    // contiguous e8m2 load from a16q; nibble split on e16m2
                    // gives 128 B lo and 128 B hi in [ds][row][4 packed B]
                    // order, then a 32-lane u32 vrgather (src = ds*8 + row,
                    // dst = row*4 + ds) produces both sub blocks at once.
                    {
                        const size_t vq8g = __riscv_vsetvl_e8m2(256);
                        const size_t vq16g = __riscv_vsetvl_e16m2(128);
                        const size_t vq32g = __riscv_vsetvl_e32m1(32);
                        const vuint32m1_t pkix = __riscv_vle32_v_u32m1(g_a16pk32, vq32g);
                        for (int kb = 0; kb < 4; kb++) {
                            uint8_t *dlo = gb + hh * 1152 + kb * 128;
                            uint8_t *dhi = dlo + 512;
                            vuint8m2_t vb = __riscv_vle8_v_u8m2((const uint8_t *)(w.a16q + kb * 256), vq8g);
                            vuint16m2_t u = __riscv_vreinterpret_v_u8m2_u16m2(vb);
                            vuint16m2_t lo16 = __riscv_vor_vv_u16m2(
                                __riscv_vand_vx_u16m2(u, 0x000F, vq16g),
                                __riscv_vand_vx_u16m2(__riscv_vsrl_vx_u16m2(u, 4, vq16g), 0x00F0, vq16g), vq16g);
                            vuint16m2_t hi16 = __riscv_vor_vv_u16m2(
                                __riscv_vand_vx_u16m2(__riscv_vsrl_vx_u16m2(u, 4, vq16g), 0x000F, vq16g),
                                __riscv_vand_vx_u16m2(__riscv_vsrl_vx_u16m2(u, 8, vq16g), 0x00F0, vq16g), vq16g);
                            vuint8m1_t lo8 = __riscv_vnsrl_wx_u8m1(lo16, 0, vq16g);
                            vuint8m1_t hi8 = __riscv_vnsrl_wx_u8m1(hi16, 0, vq16g);
                            vuint32m1_t lo32 = __riscv_vrgather_vv_u32m1(
                                __riscv_vreinterpret_v_u8m1_u32m1(lo8), pkix, vq32g);
                            vuint32m1_t hi32 = __riscv_vrgather_vv_u32m1(
                                __riscv_vreinterpret_v_u8m1_u32m1(hi8), pkix, vq32g);
                            __riscv_vse32_v_u32m1((uint32_t *)dlo, lo32, vq32g);
                            __riscv_vse32_v_u32m1((uint32_t *)dhi, hi32, vq32g);
                        }
                    }
                }
                if (a.owrite_tok0 >= 0 && q0 + b * 16 + 16 > a.owrite_tok0) {
                    for (int hh = 0; hh < 2; hh++) {
                        const int g = b * 2 + hh;
                        const float *acc = ot + g * 1024;
                        vfloat32m2_t lvv = rowsum8_t(__riscv_vle32_v_f32m2(lv_all + g * 64, vl), ixbc, vl);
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
                }
                }

            }
        }
        }
        if (a8_pair_ok) {
            for (int b = 0; b < BM64E / 16; b++) {
                const int s = q0 + b * 16;
                if (s >= a.a8tok0 && s < a.a8nreal)
                    a8_pair_block(w, a, ots[0], ots[1], lvs[0], lvs[1], q0, b, a8_blk);
            }
        }
        if (mark_last && a.prog) {
            // wave 127: qblock qb is complete for every head of this task
            __atomic_fetch_or(&g_qprog[w.pid], 1ULL << qb, __ATOMIC_RELEASE);
        }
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
    WArgs a2 = a;
    a2.a16 = g_a16_out;
    a2.nreal = g_a16_out ? g_a16_nreal : a.N;
    a2.owrite_tok0 = g_owrite_tok0;
    a2.a8 = g_a8_out; a2.a8stride = g_a8_stride; a2.a8nb = g_a8_nb;
    a2.a8bk = g_a8_bk; a2.a8blkb = g_a8_blkb; a2.a8tok0 = g_a8_tok0; a2.a8nreal = g_a8_nreal;
    a2.prog = g_prog_on;
    return st->launch(spert::Grid{4u},
        [](spert::Context * ctx, WArgs a, int wbase, int tbase, int tstep) {
            const uint32_t pid = ctx->program_id(0);
            const int slot = wbase + (int)pid;
            WkE &w = g_wkE[slot];
            w.pid = slot;
            auto sb = ctx->shared_buffer();
            g_tcm_seen[slot] = sb.size;
            g_base_seen[slot] = (unsigned long)sb.data;
            char *base = (char *)sb.data;
            const int ok = sb.size >= 96 * 1024;
            w.vt = g_vbuf[slot];
            w.vtcs = nullptr; w.vtres = nullptr; w.vtres_n = 0;
            const size_t kvbytes = (size_t)(a.N / 8) * 16 * 64 * 2;
            const size_t kneed = (size_t)77824 + kvbytes;
            // wave 65: shared-pair layout (ot2 65536, qp2 32768, s 8192, pt 4096,
            // vtcm 16384, kp at 126976) when both head O buffers and the full K
            // pack fit in TCM, so a KV head's two q heads share one V copy per
            // key block.  N > 1024 falls back to the wave-64 layout.
            const size_t kpair = (size_t)126976 + kvbytes;
            // wave 125: when both packs fit in TCM (npad <= 512) keep the V
            // pack there too: kp at 110592, vt right after it; the 16 KB vtcm
            // staging area is not needed.  Bytes read by pv are unchanged.
            const size_t ktcmv = (size_t)110592 + 2 * kvbytes;
            if (ok && sb.size >= ktcmv) {
                w.ot = (float *)base;
                w.ot2 = (float *)(base + 32768);
                w.qp = (f16 *)(base + 65536);
                w.qp2 = (f16 *)(base + 81920);
                w.s = (float *)(base + 98304);
                w.pt = (f16 *)(base + 106496);
                w.vtcm = (f16 *)(base + 110592);
                w.kp = (f16 *)(base + 110592);
                w.vt = (f16 *)(base + 110592 + kvbytes);
                w.kbmaj = 0;
                w.kblk = nullptr;
                w.tcmv = 1;
                w.vtcs = w.vtcm;
            } else if (ok && sb.size >= kpair) {
                w.ot = (float *)base;
                w.ot2 = (float *)(base + 32768);
                w.qp = (f16 *)(base + 65536);
                w.qp2 = (f16 *)(base + 81920);
                w.s = (float *)(base + 98304);
                w.pt = (f16 *)(base + 106496);
                w.vtcm = (f16 *)(base + 110592);
                w.kp = (f16 *)(base + 126976);
                w.kbmaj = 0;
                w.kblk = nullptr;
                w.tcmv = 0;
                w.vtcs = w.vtcm;
                {
                    // wave 126: spare TCM after kp holds the first V blocks
                    const size_t vstart = kpair;
                    const int m = (int)((sb.size - vstart) / 16384);
                    const int nkb_max = a.N / 64;
                    if (m > 0) {
                        w.vtres = (f16 *)(base + vstart);
                        w.vtres_n = m < nkb_max ? m : nkb_max;
                    }
                }
            } else if (ok && sb.size >= (size_t)143360) {
                // wave 137: shared-pair layout with the 16 KB kb-major K block
                // staged in TCM for npad > 1040 (1088..1216 and the kbmaj lengths >= 1280).
                // Same buffers and offsets as
                // the kpair layout up to vtcm; the K pack lives in the worker's
                // heap buffer (kb-major), one 16 KB block is copied into kblk
                // per (qblock, kb) and shared by both q heads of a pair, and the
                // spare TCM after kblk holds the first m V blocks.  Both heads
                // of a pair then run together as at npad <= 1024, so the direct
                // X100 A8 epilogue also applies to these lengths.
                w.ot = (float *)base;
                w.ot2 = (float *)(base + 32768);
                w.qp = (f16 *)(base + 65536);
                w.qp2 = (f16 *)(base + 81920);
                w.s = (float *)(base + 98304);
                w.pt = (f16 *)(base + 106496);
                w.vtcm = (f16 *)(base + 110592);
                w.kp = g_kbuf[slot];
                w.kbmaj = 1;
                w.kblk = (f16 *)(base + 126976);
                w.tcmv = 0;
                w.vtcs = w.vtcm;
                {
                    const size_t vstart = (size_t)143360;
                    const int m = (int)((sb.size - vstart) / 16384);
                    const int nkb_max = a.N / 64;
                    if (m > 0) {
                        w.vtres = (f16 *)(base + vstart);
                        w.vtres_n = m < nkb_max ? m : nkb_max;
                    }
                }
            } else {
                w.ot2 = nullptr;
                w.qp2 = nullptr;
                w.ot = (sb.size >= (size_t)BM64E * HD * 4 + 256) ? (float *)sb.data : w.fb;
                w.qp = ok ? (f16 *)(base + 32768) : w.fq;
                w.s = ok ? (float *)(base + 49152) : w.fs;
                w.pt = ok ? (f16 *)(base + 57344) : w.fpt;
                w.vtcm = ok ? (f16 *)(base + 61440) : w.fv;
                w.kp = (sb.size >= kneed) ? (f16 *)(base + 77824) : g_kbuf[slot];
                w.kbmaj = (ok && !(sb.size >= kneed)) ? 1 : 0;
                w.kblk = (w.kbmaj) ? (f16 *)(base + 77824) : nullptr;
                w.tcmv = 0;
                w.vtcs = w.vtcm;
                if (ok) {
                    // wave 126: kbmaj: 94208 after the 16 KB kblk slot;
                    // kp resident: right after the K pack at kneed.
                    const size_t vstart = w.kbmaj ? (size_t)94208 : kneed;
                    const int m = (int)((sb.size - vstart) / 16384);
                    const int nkb_max = a.N / 64;
                    if (m > 0) {
                        w.vtres = (f16 *)(base + vstart);
                        w.vtres_n = m < nkb_max ? m : nkb_max;
                    }
                }
            }
            const int nkvh = a.NH / a.nkvg;
            const int qs = a.qs > 0 ? a.qs : 1;
            // wave 24: uneven q split allowed (nkvg=7, qs=2 -> 4+3 heads);
            // the low slices take the remainder. With nkvg % qs == 0 this is
            // the wave-22 even split, so those paths stay bitwise identical.
            const int qbs = a.qbs > 0 ? a.qbs : 1;
            const int qc0 = a.nkvg / qs, qrem = a.nkvg % qs;
            const int ntask = nkvh * qs * qbs;
            // wave 50: with qbs=2 the tasks are ordered sub-major so worker w
            // takes its sub0 task at t=w and its sub1 task at t=w+8 with the
            // same (KV head, pair subset): one KV pack serves both and the
            // per-worker work is a balanced slice sum (DS-7B: 4+3 heads over two
            // qblock halves = 3.5 head-equivalents instead of 4).
            const int subblock = nkvh * qbs;
            int last_kh = -1;
            for (int t = tbase + (int)pid; t < ntask; t += tstep) {
                int kh, sub, bs;
                if (qbs > 1) {
                    sub = t / subblock;
                    const int r = t - sub * subblock;
                    kh = r / qbs;
                    bs = r - kh * qbs;
                } else {
                    kh = t / qs;
                    sub = t - kh * qs;
                    bs = 0;
                }
                const int qb = sub * qc0 + (sub < qrem ? sub : qrem);
                const int qc = qc0 + (sub < qrem ? 1 : 0);
                if (kh != last_kh) {
                    pack_k_e(a.K, a.N, a.khs, kh, w.kp, w.kbmaj);
                    pack_v_e(a.V, a.N, a.vhs, kh, w.vt);
                    if (w.vtres) {
                        // wave 126: move the first vtres_n V blocks into
                        // spare TCM once per task; same bytes as the
                        // per-(qblock, kb) copies they replace.
                        const int m = w.vtres_n;
                        for (int kb = 0; kb < m; kb++)
                            copy_v16k((const uint8_t *)(w.vt + (size_t)kb * 8 * 16 * 64),
                                      (uint8_t *)(w.vtres + (size_t)kb * 8 * 16 * 64));
                    }
                    last_kh = kh;
                }
                const int hbase = kh * a.nkvg;
                if (w.ot2) {
                    for (int hh = qb; hh < qb + qc; hh += 2) {
                        const int h1 = (hh + 1 < qb + qc) ? hbase + hh + 1 : -1;
                        attn_pair_e(w, a, hbase + hh, h1, bs, qbs,
                                    (hh + 2 >= qb + qc) ? 1 : 0);
                    }
                } else {
                    for (int hh = qb; hh < qb + qc; hh++)
                        attn_pair_e(w, a, hbase + hh, -1, bs, qbs,
                                    (hh + 1 >= qb + qc) ? 1 : 0);
                }
            }
        }, a2, wbase, tbase, tstep);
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
// wave 43: variant with explicit K/V head strides (elements). khs = vhs =
// N*HD is the dense [NKV][N][HD] prefill buffer; maxT*HD reads the fp16
// decode mirror of one layer directly, so the qkv pass no longer writes the
// second prefill K/V copy.
extern "C" int tl_prefill_attn_smt_hs(void * stream, const void * Q, const void * K, const void * V,
                                      float * O, int N, int NH, int nkvg, long orow, long ohead,
                                      long khs, long vhs) {
    if (!stream) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    ensure_kbufs(0, (size_t)(N / 8) * 16 * 64 * 2);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, 1, khs, vhs, 1};
    auto fut = launch_attn((spert::Stream *)stream, a, 0, 0, 4);
    fut.sync();
    return 0;
}

extern "C" int tl_prefill_attn_smt(void * stream, const void * Q, const void * K, const void * V,
                                   float * O, int N, int NH, int nkvg, long orow, long ohead) {
    return tl_prefill_attn_smt_hs(stream, Q, K, V, O, N, NH, nkvg, orow, ohead,
                                  (long)N * HD, (long)N * HD);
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
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    ensure_kbufs(0, (size_t)(N / 8) * 16 * 64 * 2);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, qs,
            (long)N * HD, (long)N * HD, 1};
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
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, qs,
            (long)N * HD, (long)N * HD, 1};
    // Task t goes to global worker t (stream A 0-3, stream B 4-7), step 8.
    // A per-stream stride of 2 would re-run every task on two workers of the
    // same stream (bitwise identical output, ~2x the work; wave 22 measured it).
    auto fa = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    auto fb = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    fa.sync();
    fb.sync();
    return 0;
}

// wave 50: q-block pair split over two streams.  Tasks are (KV head, q slice,
// pair subset); pair k = qblocks {k, nqb-1-k} has causal work nqb+1 for every
// k, and each task takes pairs with k % qbs == bs.  A model whose head count
// does not fill all eight workers (DS-1.5B: NH=12, NKV=2, qs=3 -> 6 tasks,
// two A100 idle) can use qs=2,qbs=2 -> 8 tasks, 3 q heads x half the qblocks
// each = 1.5 head-equivalents per worker.  Every qblock is computed by the
// same code on the same packed K/V, so the output is bitwise equal to the
// unsplit path.
extern "C" int tl_prefill_attn_smt2_qs_bs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                          float * O, int N, int NH, int nkvg, long orow, long ohead,
                                          int qs, int qbs) {
    if (!sA || !sB) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    if (qs < 1) qs = 1;
    if (qbs < 1) qbs = 1;
    if (qs > nkvg) qs = nkvg;
    while (qs > 1 && (NH / nkvg) * qs > 8) qs--;        // <= 8 q-slice tasks across the KV heads
    while (qbs > 1 && (NH / nkvg) * qs * qbs > 16) qbs--;
    if ((N / BM64E) < 2 * qbs) qbs = 1;   // need at least qbs full qblock pairs
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, qs,
            (long)N * HD, (long)N * HD, qbs};
    auto fa = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    auto fb = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    fa.sync();
    fb.sync();
    return 0;
}

// wave 18: eight A100 workers on two 4-core streams, one KV head per worker.
// Stream A takes KV heads 0..3 (pid), stream B 4..7 (pid+4); the head space is
// walked with step 8 so a model with more than eight KV heads still covers all.
extern "C" int tl_prefill_attn_smt2_hs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                       float * O, int N, int NH, int nkvg, long orow, long ohead,
                                       long khs, long vhs) {
    if (!sA || !sB) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, 1, khs, vhs, 1};
    auto fa = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    auto fb = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    fa.sync();
    fb.sync();
    return 0;
}

extern "C" int tl_prefill_attn_smt2(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                    float * O, int N, int NH, int nkvg, long orow, long ohead) {
    return tl_prefill_attn_smt2_hs(sA, sB, Q, K, V, O, N, NH, nkvg, orow, ohead,
                                   (long)N * HD, (long)N * HD);
}

extern "C" unsigned long long tl_prefill_attn_tcm() { return (unsigned long long)g_tcm_seen[0]; }

// wave 127: non-blocking two-stream launch for the overlap path.
extern "C" int tl_prefill_attn_smt2_hs_async(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                             float * O, int N, int NH, int nkvg, long orow, long ohead,
                                             long khs, long vhs) {
    if (!sA || !sB) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, 1, khs, vhs, 1};
    g_afutA = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    g_afutB = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    g_async_live = 1;
    if (!g_afutA.valid() || !g_afutB.valid()) {
        g_afutA.sync(); g_afutB.sync();
        g_afutA = spert::Future(); g_afutB = spert::Future();
        g_async_live = 0;
        return -1;
    }
    return 0;
}
extern "C" int tl_prefill_attn_smt2_hs_join() {
    if (!g_async_live) return 0;
    g_afutA.sync(); g_afutB.sync();
    g_afutA = spert::Future(); g_afutB = spert::Future();
    g_async_live = 0;
    return 0;
}

// wave 127: qs/qbs variant of the non-blocking launch (ds1b path).
extern "C" int tl_prefill_attn_smt2_qs_bs_async(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                                float * O, int N, int NH, int nkvg, long orow, long ohead,
                                                int qs, int qbs) {
    if (!sA || !sB) return -1;
    if (!attn_args_ok(Q, K, V, O, N, NH, nkvg)) return -1;
    if (qs < 1) qs = 1;
    if (qbs < 1) qbs = 1;
    if (qs > nkvg) qs = nkvg;
    while (qs > 1 && (NH / nkvg) * qs > 8) qs--;
    while (qbs > 1 && (NH / nkvg) * qs * qbs > 16) qbs--;
    if ((N / BM64E) < 2 * qbs) qbs = 1;
    static bool inited = false;
    if (!inited) { init_idx(); init_idxE(); init_rm_masks();
                   for (int i = 0; i < 64; i++) g_ixbc[i] = (uint32_t)((i / 8) * 8);
                   inited = true; }
    const size_t need = (size_t)(N / 8) * 16 * 64 * 2;
    ensure_kbufs(0, need);
    ensure_kbufs(4, need);
    WArgs a{(const f16 *)Q, (const f16 *)K, (const f16 *)V, O, N, NH, nkvg, orow, ohead, qs,
            (long)N * HD, (long)N * HD, qbs};
    g_afutA = launch_attn((spert::Stream *)sA, a, 0, 0, 8);
    g_afutB = launch_attn((spert::Stream *)sB, a, 4, 4, 8);
    g_async_live = 1;
    if (!g_afutA.valid() || !g_afutB.valid()) {
        g_afutA.sync(); g_afutB.sync();
        g_afutA = spert::Future(); g_afutB = spert::Future();
        g_async_live = 0;
        return -1;
    }
    return 0;
}
