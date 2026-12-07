// attn_prefill_smt.cpp - block causal prefill attention on K3 A100 using smt.vfwmadot
// (FP16 x FP16 -> FP32, 8x8x8 matrix tiles). One spert launch, 4 workers.
// Q/K/V fp16 head-major [NH][N][HD]; O fp32 [NH][N][HD]; causal.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <cblas.h>
#include <riscv_vector.h>
#include "spert.hpp"

typedef _Float16 f16;
enum { HD = 128, BM = 8, BN = 64 };

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static inline vfloat32m2_t ld32(const float *p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }
static inline void st32(float *p, vfloat32m2_t v, size_t vl) { __riscv_vse32_v_f32m2(p, v, vl); }

static uint32_t g_ix1[64], g_ix2[64], g_ix4[64]; static float g_rows[64];
static void init_idx() {
    for (int i = 0; i < 64; i++) { g_ix1[i]=i^1; g_ix2[i]=i^2; g_ix4[i]=i^4; g_rows[i]=(float)(i/8); }
}

static inline vfloat32m2_t rowmax8(vfloat32m2_t v, vuint32m2_t x1, vuint32m2_t x2, vuint32m2_t x4, size_t vl) {
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x1, vl), vl);
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x2, vl), vl);
    v = __riscv_vfmax_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x4, vl), vl);
    return v;
}
static inline vfloat32m2_t rowsum8(vfloat32m2_t v, vuint32m2_t x1, vuint32m2_t x2, vuint32m2_t x4, size_t vl) {
    v = __riscv_vfadd_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x1, vl), vl);
    v = __riscv_vfadd_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x2, vl), vl);
    v = __riscv_vfadd_vv_f32m2(v, __riscv_vrgather_vv_f32m2(v, x4, vl), vl);
    return v;
}

static inline vfloat32m2_t vexp(vfloat32m2_t x, size_t vl) {
    x = __riscv_vfmax_vf_f32m2(x, -80.0f, vl);
    vfloat32m2_t z = __riscv_vfmul_vf_f32m2(x, 1.4426950408889634f, vl);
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

// ---------------- asm micro kernels ----------------
static inline void qk_block(const f16 *q, const f16 *k, long kstride, float *s) {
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
        "addi %[q], %[q], 128\n\t"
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
        : [ks]"r"(kstride)
        : "cc","memory","t0","t1",
          "v2","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}

// A = P tile (8q x 8k), B = 8 Vt tiles (8d x 8k); C[d][q] accumulated per dsub
static inline void pv_block(const f16 *p, const f16 *v, float *o) {
    long cnt = 8;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2  \n\t"
        "vsetvli t0, zero, e32, m2  \n\t"
        "vle32.v v16, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v18, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v20, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v22, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v24, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v26, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v28, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "vle32.v v30, (%[o])\n\t" "addi %[o], %[o], 256\n\t"
        "addi %[o], %[o], -1024\n\t" "addi %[o], %[o], -1024\n\t"
        "1:\n\t"
        "vsetvli t0, zero, e16, m4  \n\t"
        "vle16.v v8, (%[v])\n\t"
        "addi t1, %[v], 512\n\t" "vle16.v v12, (t1)\n\t"
        "vsetvli t0, zero, e16, m1  \n\t"
        "vle16.v v2, (%[p])\n\t"
        "smt.vfwmadot v16, v2, v8\n\t"
        "smt.vfwmadot v18, v2, v9\n\t"
        "smt.vfwmadot v20, v2, v10\n\t"
        "smt.vfwmadot v22, v2, v11\n\t"
        "smt.vfwmadot v24, v2, v12\n\t"
        "smt.vfwmadot v26, v2, v13\n\t"
        "smt.vfwmadot v28, v2, v14\n\t"
        "smt.vfwmadot v30, v2, v15\n\t"
        "addi %[v], %[v], 1024\n\t" "addi %[v], %[v], 1024\n\t"
        "addi %[p], %[p], 128\n\t"
        "addi %[cnt], %[cnt], -1\n\t"
        "bnez %[cnt], 1b\n\t"
        "vsetvli t0, zero, e32, m2  \n\t"
        "vse32.v v16, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v18, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v20, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v22, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v24, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v26, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v28, (%[o])\n\t"
        "addi %[o], %[o], 256\n\t" "vse32.v v30, (%[o])\n\t"
        : [v]"+r"(v), [p]"+r"(p), [cnt]"+r"(cnt), [o]"+r"(o)
        : 
        : "cc","memory","t0","t1",
          "v2","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}

// ---------------- packing ----------------
static void pack_q(const f16 *Q, int N, int h, int q0, f16 *qp) {
    size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kk = 0; kk < 16; kk++)
        for (int r = 0; r < 8; r++) {
            const f16 *src = Q + ((size_t)h * N + q0 + r) * HD + kk * 8;
            __riscv_vse16_v_f16m1(qp + kk * 64 + r * 8, __riscv_vle16_v_f16m1(src, vl8), vl8);
        }
}
static void pack_k(const f16 *K, int N, int h, f16 *kp) {
    int nkt = N / 8;
    size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kt = 0; kt < nkt; kt++)
        for (int kk = 0; kk < 16; kk++)
            for (int r = 0; r < 8; r++) {
                const f16 *src = K + ((size_t)h * N + kt * 8 + r) * HD + kk * 8;
                __riscv_vse16_v_f16m1(kp + ((size_t)kk * nkt + kt) * 64 + r * 8,
                                      __riscv_vle16_v_f16m1(src, vl8), vl8);
            }
}
static void pack_v(const f16 *V, int N, int h, f16 *vt) {
    int nkg = N / 8;
    size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kg = 0; kg < nkg; kg++)
        for (int ds = 0; ds < 16; ds++)
            for (int r = 0; r < 8; r++) {
                const f16 *src = V + ((size_t)h * N + kg * 8) * HD + ds * 8 + r;
                __riscv_vse16_v_f16m1(vt + ((size_t)kg * 16 + ds) * 64 + r * 8,
                                      __riscv_vlse16_v_f16m1(src, (long)HD * 2, vl8), vl8);
            }
}

// ---------------- per task ----------------
struct Args { const f16 *Q, *K, *V; float *O; int N, NH; int do_pack; };
struct Wk {
    f16 *kp; f16 *vt;
    f16 qp[16 * 64];
    float s[8 * 64];
    f16 pt[8 * 64];
    float ot[16 * 64];
};

static int g_dbg_on = 0;
static void attn_task(Wk &w, const Args &a, int h, int q0) {
    const size_t vl = 64;
    const int N = a.N, nkt = N / 8;
    pack_q(a.Q, N, h, q0, w.qp);
    for (int i = 0; i < 16 * 64; i++) w.ot[i] = 0.0f;
    float mrow[8], lrow[8], alpha[8], mvec[64], withal[64];
    for (int q = 0; q < 8; q++) { mrow[q] = -1e30f; lrow[q] = 0.0f; }
    const int qmax = q0 + 7;
    const int nkb = (qmax + BN) / BN;
    uint32_t kidx[64];
    for (int kb = 0; kb < nkb; kb++) {
        const f16 *kbase = w.kp + (size_t)kb * 8 * 64;
        qk_block(w.qp, kbase, (long)nkt * 128, w.s);
        vfloat32m2_t tmax = ld32(w.s, vl);
        for (int j = 1; j < 8; j++) tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(w.s + j * 64, vl), vl);
        if (kb * BN + BN - 1 > q0) {
            vuint32m2_t qri = __riscv_vfcvt_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vle32_v_f32m2(g_rows, vl), (float)q0, vl), vl);
            for (int j = 0; j < 8; j++) {
                for (int i = 0; i < 64; i++) kidx[i] = (uint32_t)(kb * BN + j * 8 + (i % 8));
                vuint32m2_t kv = __riscv_vle32_v_u32m2(kidx, vl);
                vfloat32m2_t tj = ld32(w.s + j * 64, vl);
                vbool16_t msk = __riscv_vmsgtu_vv_u32m2_b16(kv, qri, vl);
                tj = __riscv_vfmerge_vfm_f32m2(tj, -1e30f, msk, vl);
                st32(w.s + j * 64, tj, vl);
            }
            tmax = ld32(w.s, vl);
            for (int j = 1; j < 8; j++) tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(w.s + j * 64, vl), vl);
        }
        float tb[64];
        st32(tb, __riscv_vfmul_vf_f32m2(tmax, 0.08838834764831845f, vl), vl);
        int need_scale = 0;
        for (int q = 0; q < 8; q++) {
            float mx = tb[q * 8];
            for (int k = 1; k < 8; k++) if (tb[q * 8 + k] > mx) mx = tb[q * 8 + k];
            float mn = mx > mrow[q] ? mx : mrow[q];
            need_scale |= (mn != mrow[q]);
            alpha[q] = mrow[q] == -1e30f ? 0.0f : expf(mrow[q] - mn);
            mrow[q] = mn;
            for (int k = 0; k < 8; k++) mvec[q * 8 + k] = mn;
        }
        vfloat32m2_t mv = __riscv_vle32_v_f32m2(mvec, vl);
        vfloat32m2_t psum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (int j = 0; j < 8; j++) {
            vfloat32m2_t sc = __riscv_vfmul_vf_f32m2(ld32(w.s + j * 64, vl), 0.08838834764831845f, vl);
            vfloat32m2_t pj = vexp(__riscv_vfsub_vv_f32m2(sc, mv, vl), vl);
            psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
            __riscv_vse16_v_f16m1(w.pt + j * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
        }
        float sb[64];
        st32(sb, psum, vl);
        for (int q = 0; q < 8; q++) {
            float s = 0.0f;
            for (int k = 0; k < 8; k++) s += sb[q * 8 + k];
            lrow[q] = lrow[q] * alpha[q] + s;
            for (int k = 0; k < 8; k++) withal[q * 8 + k] = alpha[q];
        }
        if (need_scale) {
            vfloat32m2_t av = __riscv_vle32_v_f32m2(withal, vl);
            for (int ds = 0; ds < 16; ds++)
                st32(w.ot + ds * 64, __riscv_vfmul_vv_f32m2(ld32(w.ot + ds * 64, vl), av, vl), vl);
        }
        pv_block(w.pt, w.vt + (size_t)kb * 8 * 16 * 64, w.ot);
        pv_block(w.pt, w.vt + (size_t)kb * 8 * 16 * 64 + 8 * 64, w.ot + 8 * 64);
    }
    size_t vl8 = __riscv_vsetvl_e32m1(8);
    for (int ds = 0; ds < 16; ds++)
        for (int q = 0; q < 8; q++) {
            vfloat32m1_t x = __riscv_vle32_v_f32m1(w.ot + ds * 64 + q * 8, vl8);
            x = __riscv_vfmul_vf_f32m1(x, 1.0f / lrow[q], vl8);
            __riscv_vse32_v_f32m1(a.O + ((size_t)h * N + q0 + q) * HD + ds * 8, x, vl8);
        }
}

static Wk g_wk[4];
static spert::Stream *get_stream() {
    static spert::Stream *st = nullptr;
    if (!st) { spert::StreamConfig c; c.n_cores = 4; st = new spert::Stream(c); }
    return st->valid() ? st : nullptr;
}

static int run_smt(const Args &a) {
    spert::Stream *st = get_stream();
    if (!st) { fprintf(stderr, "no stream\n"); return -1; }
    auto fut = st->launch(spert::Grid{4u},
        [](spert::Context *ctx, Args a) {
            uint32_t pid = ctx->program_id(0);
            Wk &w = g_wk[pid];
            for (int h = (int)pid; h < a.NH; h += 4) {
                if (a.do_pack) { pack_k(a.K, a.N, h, w.kp); pack_v(a.V, a.N, h, w.vt); }
                int nqb = a.N / 8;
                for (int i = 0; i < nqb; i++) {
                    int qb = (i & 1) ? (nqb - 1 - i / 2) : (i / 2);
                    attn_task(w, a, h, qb * 8);
                }
            }
        }, a);
    fut.sync();
    return 0;
}

// ---------------- reference ----------------
static void prefill_blas(const float *Q, const float *KC, const float *VC, float *O,
                         int N, int NH, int HD_, int BMt, int nthr) {
    const float scale = 1.0f / sqrtf((float)HD_);
    const int nb = (N + BMt - 1) / BMt;
    #pragma omp parallel for collapse(2) schedule(dynamic) num_threads(nthr)
    for (int h = 0; h < NH; ++h) {
        for (int b = 0; b < nb; ++b) {
            const int b0 = b * BMt, rows = std::min(BMt, N - b0), end = b0 + rows;
            const float *kh = KC + (size_t)h * N * HD_;
            const float *vh = VC + (size_t)h * N * HD_;
            std::vector<float> S((size_t)rows * end);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, end, HD_, scale,
                        Q + ((size_t)h * N + b0) * HD_, HD_, kh, HD_, 0.0f, S.data(), end);
            for (int i = 0; i < rows; ++i) {
                float *srow = S.data() + (size_t)i * end;
                const int len = b0 + i + 1;
                float mx = -1e30f;
                for (int t = 0; t < len; ++t) mx = std::max(mx, srow[t]);
                float sum = 0.0f;
                for (int t = 0; t < len; ++t) { float e = expf(srow[t] - mx); srow[t] = e; sum += e; }
                const float inv = 1.0f / sum;
                for (int t = 0; t < len; ++t) srow[t] *= inv;
                for (int t = len; t < end; ++t) srow[t] = 0.0f;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, HD_, end, 1.0f,
                        S.data(), end, vh, HD_, 0.0f, O + ((size_t)h * N + b0) * HD_, HD_);
        }
    }
}

static uint64_t rs = 88172645463325252ull;
static float rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return ((int32_t)(rs >> 40) / 8388608.0f); }

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "smt";
    int N = (argc > 2) ? atoi(argv[2]) : 128;
    int NH = (argc > 3) ? atoi(argv[3]) : 16;
    int seed = (argc > 4) ? atoi(argv[4]) : 12345;
    const char *reff = (argc > 5) ? argv[5] : "Oref.bin";
    int do_bench = (argc > 6) ? atoi(argv[6]) : 1;
    rs = 88172645463325252ull ^ (uint64_t)seed * 0x9E3779B97F4A7C15ull;
    openblas_set_num_threads(1);
    omp_set_num_threads(8);
    size_t n = (size_t)NH * N * HD;
    std::vector<float> Q(n), K(n), V(n), O(n, 0.0f);
    for (size_t i = 0; i < n; i++) { Q[i] = rnd(); K[i] = rnd(); V[i] = rnd(); }
    std::vector<f16> Qh(n), Kh(n), Vh(n);
    for (size_t i = 0; i < n; i++) { Qh[i] = (f16)Q[i]; Kh[i] = (f16)K[i]; Vh[i] = (f16)V[i]; }
    if (!strcmp(mode, "ref")) {
        std::vector<float> Qf(n), Kf(n), Vf(n);
        for (size_t i = 0; i < n; i++) { Qf[i] = (float)Qh[i]; Kf[i] = (float)Kh[i]; Vf[i] = (float)Vh[i]; }
        double t0 = now_ms();
        prefill_blas(Qf.data(), Kf.data(), Vf.data(), O.data(), N, NH, HD, 64, 8);
        double t1 = now_ms();
        FILE *f = fopen(reff, "wb"); fwrite(O.data(), sizeof(float), n, f); fclose(f);
        printf("ref N=%d NH=%d: %.1f ms -> %s\n", N, NH, t1 - t0, reff);
        return 0;
    }
    init_idx();
    for (int w = 0; w < 4; w++) {
        g_wk[w].kp = (f16 *)aligned_alloc(64, (size_t)(N / 8) * 16 * 64 * 2);
        g_wk[w].vt = (f16 *)aligned_alloc(64, (size_t)(N / 8) * 16 * 64 * 2);
    }
    Args a{Qh.data(), Kh.data(), Vh.data(), O.data(), N, NH, 1};
    if (!do_bench) {
        run_smt(a);
        FILE *f = fopen(reff, "rb"); std::vector<float> R(n); size_t got = fread(R.data(), 4, n, f); fclose(f);
        if (got != n) { printf("no ref file %s\n", reff); return 1; }
        double num = 0, den = 0; float mx = 0;
        for (size_t i = 0; i < n; i++) { float d = fabsf(O[i] - R[i]); if (d > mx) mx = d; num += d * d; den += (double)R[i] * R[i]; }
        printf("N=%d NH=%d maxabs=%.3e rel=%.3e\n", N, NH, mx, sqrt(num / den));
        return 0;
    }
    double t[3]; int packs[3] = {1, 1, 0};
    for (int r = 0; r < 3; r++) {
        a.do_pack = packs[r];
        double t0 = now_ms(); if (run_smt(a)) return 1; t[r] = now_ms() - t0;
        printf("smt run%d pack=%d N=%d NH=%d: %.2f ms\n", r, packs[r], N, NH, t[r]);
    }
    return 0;
}
