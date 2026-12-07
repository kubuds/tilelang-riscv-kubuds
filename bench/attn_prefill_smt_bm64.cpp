// attn_prefill_smt_bm64.cpp - wave 4 block causal prefill attention (K3 A100).
// Reuses the wave-3 smt.vfwmadot asm kernels by including attn_prefill_smt.cpp.
// Changes vs wave 3: BM=64 query rows per task visited key-block-major so each
// K/V block is read once per head, O accumulators live in TCM (32 KB), the
// online softmax is vector-only (no per-element scalar loops), and the 1/sqrt(HD)
// factor is folded into the exp2 constant instead of a separate scaling pass.
#define main wave3_main
#include "attn_prefill_smt.cpp"
#undef main

enum { BM64 = 64 };

static int32_t g_off[64];
static void init_idx2() {
    for (int i = 0; i < 64; i++) g_off[i] = (i % 8) - (i / 8);
}

// exp(x * 1/sqrt(HD)) for 64 lanes: z = x * scale * log2(e), then 2^z.
static inline vfloat32m2_t vexp_s(vfloat32m2_t x, size_t vl) {
    vfloat32m2_t z = __riscv_vfmul_vf_f32m2(x, 0.1275510732f, vl);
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
static inline vfloat32m4_t vexp_s4(vfloat32m4_t x, size_t vl) {
    vfloat32m4_t z = __riscv_vfmul_vf_f32m4(x, 0.1275510732f, vl);
    z = __riscv_vfmax_vf_f32m4(z, -80.0f, vl);
    vint32m4_t ni = __riscv_vfcvt_x_f_v_i32m4(z, vl);
    vfloat32m4_t n = __riscv_vfcvt_f_x_v_f32m4(ni, vl);
    vfloat32m4_t f = __riscv_vfsub_vv_f32m4(z, n, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(0.0013333558f, vl);
    p = __riscv_vfmadd_vv_f32m4(p, f, __riscv_vfmv_v_f_f32m4(0.0096181291f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, f, __riscv_vfmv_v_f_f32m4(0.0555041087f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, f, __riscv_vfmv_v_f_f32m4(0.2402265070f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, f, __riscv_vfmv_v_f_f32m4(0.6931471806f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, f, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
    vint32m4_t e = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(ni, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(e), vl);
}

// Same 8x8x8 tile dot as qk_block, but Q advances by an explicit stride so one
// 64-row Q pack can serve all eight 8-row subgroups.
static inline void qk_block_s(const f16 *q, const f16 *k, long kstride, long qstride, float *s) {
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

__attribute__((optimize("no-tree-vectorize")))
static void pack_v_fast(const f16 *V, int N, int h, f16 *vt) {
    const int nkg = N / 8;
    for (int kg = 0; kg < nkg; kg++)
        for (int ds = 0; ds < 16; ds++) {
            f16 *dst = vt + ((size_t)kg * 16 + ds) * 64;
            const f16 *src = V + ((size_t)h * N + kg * 8) * HD + ds * 8;
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k++)
                    dst[r * 8 + k] = src[(size_t)k * HD + r];
        }
}

// Pack 64 query rows: layout [kk][row][8], kk = dim/8, 16 KB for HD=128.
static void pack_q64(const f16 *Q, int N, int h, int q0, f16 *qp) {
    size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kk = 0; kk < 16; kk++)
        for (int r = 0; r < BM64; r++) {
            const f16 *src = Q + ((size_t)h * N + q0 + r) * HD + kk * 8;
            memcpy(qp + kk * 512 + r * 8, src, 16);
        }
}

struct Wk2 {
    f16 *kp;
    f16 *vt;
    f16 *qp;
    float *s;
    f16 *pt;
    f16 *vtcm;
    f16 fq[16 * 512];
    float fs[8 * 64];
    f16 fpt[8 * 64];

    f16 fv[8192];
    int pid;
    float *ot;
    float ms[8];
    float lv[8][64];
    float fb[BM64 * HD] __attribute__((aligned(64)));
};
static Wk2 g_wk2[4];
static size_t g_tcmsz[4];
static unsigned long g_base[4];
static inline uint64_t rdcy() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
#ifdef PROF
static uint64_t g_prof[4][9];
#define TICK(i) do { uint64_t _t = rdcy(); g_prof[_pid][i] += _t - _last; _last = _t; } while (0)
#else
#define TICK(i) do {} while (0)
#endif

static void copy_k_block(const f16 *kbase, int nkt, f16 *dst) {
    size_t vlm = __riscv_vsetvl_e16m8(512);
    for (int kk = 0; kk < 16; kk++)
        __riscv_vse16_v_f16m8(dst + kk * 512, __riscv_vle16_v_f16m8(kbase + (size_t)kk * nkt * 64, vlm), vlm);
}


static void attn_head2(Wk2 &w, const Args &a, int h) {
#ifdef PROF
    const int _pid = w.pid;
    uint64_t _last = rdcy();
#endif
    const size_t vl = 64;
    const int N = a.N, nkt = N / 8;
    const int nqb = N / BM64;
    for (int i = 0; i < nqb; i++) {
        const int qb = (i & 1) ? (nqb - 1 - i / 2) : (i / 2);
        const int q0 = qb * BM64;
        const int nkb = (q0 + BM64 - 1 + BN) / BN;
        for (int t = 0; t < BM64 * HD; t++) w.ot[t] = 0.0f;
        for (int g = 0; g < BM64 / 8; g++)
            for (int t = 0; t < 64; t++) w.lv[g][t] = 0.0f;
        for (int g = 0; g < BM64 / 8; g++) w.ms[g] = -1e30f;
        pack_q64(a.Q, N, h, q0, w.qp);
        TICK(4);
        for (int kb = 0; kb < nkb; kb++) {
            const f16 *kbase = w.kp + (size_t)kb * 8 * 64;
            memcpy(w.vtcm, w.vt + (size_t)kb * 8 * 16 * 64, (size_t)8 * 16 * 64 * 2);
            TICK(0);
            for (int g = 0; g < BM64 / 8; g++) {
                const int r0 = q0 + g * 8;
                if (kb * BN > r0 + 7) continue;
                float *acc = w.ot + g * 1024;
                qk_block_s(w.qp + g * 64, kbase, (long)nkt * 128, 1024, w.s);
                TICK(1);
                if (kb * BN + BN - 1 > r0) {
                    for (int j = 0; j < 8; j++) {
                        vint32m2_t kv = __riscv_vadd_vx_i32m2(__riscv_vle32_v_i32m2(g_off, vl), kb * BN + j * 8, vl);
                        vbool16_t msk = __riscv_vmsgt_vx_i32m2_b16(kv, r0, vl);
                        vfloat32m2_t tj = ld32(w.s + j * 64, vl);
                        tj = __riscv_vfmerge_vfm_f32m2(tj, -1e30f, msk, vl);
                        st32(w.s + j * 64, tj, vl);
                    }
                }
                vfloat32m2_t tmax = ld32(w.s, vl);
                for (int j = 1; j < 8; j++) tmax = __riscv_vfmax_vv_f32m2(tmax, ld32(w.s + j * 64, vl), vl);
                vfloat32m1_t red = __riscv_vfredmax_vs_f32m2_f32m1(tmax, __riscv_vfmv_v_f_f32m1(-1e30f, 1), vl);
                float mblk = __riscv_vfmv_f_s_f32m1_f32(red);
                TICK(5);
                float mold = w.ms[g];
                float mn = mblk > mold ? mblk : mold;
                w.ms[g] = mn;
                float alpha = (mold == -1e30f) ? 0.0f : __builtin_expf((mold - mn) * 0.08838834764831845f);
                vfloat32m2_t mnv = __riscv_vfmv_v_f_f32m2(mn, vl);
                TICK(6);
                vfloat32m2_t psum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int j = 0; j < 8; j++) {
                    vfloat32m2_t pj = vexp_s(__riscv_vfsub_vv_f32m2(ld32(w.s + j * 64, vl), mnv, vl), vl);
                    psum = __riscv_vfadd_vv_f32m2(psum, pj, vl);
                    __riscv_vse16_v_f16m1(w.pt + j * 64, __riscv_vfncvt_f_f_w_f16m1(pj, vl), vl);
                }
                TICK(7);
                // l accumulates per lane; the per-row reduction happens once per qblock.
                vfloat32m2_t lnew = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(w.lv[g], vl), alpha, vl);
                __riscv_vse32_v_f32m2(w.lv[g], __riscv_vfadd_vv_f32m2(lnew, psum, vl), vl);
                TICK(8);
                if (alpha != 1.0f)
                    for (int d = 0; d < 16; d++)
                        st32(acc + d * 64, __riscv_vfmul_vf_f32m2(ld32(acc + d * 64, vl), alpha, vl), vl);
                TICK(2);
                pv_block(w.pt, w.vtcm, acc);
                pv_block(w.pt, w.vtcm + 8 * 64, acc + 8 * 64);
                TICK(3);
            }
        }
        size_t vl8 = __riscv_vsetvl_e32m1(8);
        float invl[8];
        for (int g = 0; g < BM64 / 8; g++) {
            const float *acc = w.ot + g * 1024;
            vfloat32m2_t lvv = rowsum8(__riscv_vle32_v_f32m2(w.lv[g], vl), __riscv_vle32_v_u32m2(g_ix1, vl), __riscv_vle32_v_u32m2(g_ix2, vl), __riscv_vle32_v_u32m2(g_ix4, vl), vl);
            float lt[64];
            st32(lt, lvv, vl);
            for (int q = 0; q < 8; q++) invl[q] = 1.0f / lt[q * 8];
            for (int ds = 0; ds < 16; ds++)
                for (int q = 0; q < 8; q++) {
                    vfloat32m1_t x = __riscv_vle32_v_f32m1(acc + ds * 64 + q * 8, vl8);
                    x = __riscv_vfmul_vf_f32m1(x, invl[q], vl8);
                    __riscv_vse32_v_f32m1(a.O + ((size_t)h * N + q0 + g * 8 + q) * HD + ds * 8, x, vl8);
                }
        }
    }
}

static int run_smt2(const Args &a) {
    spert::Stream *st = get_stream();
    if (!st) { fprintf(stderr, "no stream\n"); return -1; }
    auto fut = st->launch(spert::Grid{4u},
        [](spert::Context *ctx, Args a) {
            uint32_t pid = ctx->program_id(0);
            Wk2 &w = g_wk2[pid];
            w.pid = pid;
            auto sb = ctx->shared_buffer();
            g_tcmsz[pid] = sb.size;
            g_base[pid] = (unsigned long)sb.data;
            w.ot = (sb.size >= (size_t)BM64 * HD * 4 + 256) ? (float *)sb.data : w.fb;
            {
                char *base = (char *)sb.data;
                int ok = sb.size >= 96 * 1024;
                w.qp = ok ? (f16 *)(base + 32768) : w.fq;
                w.s = ok ? (float *)(base + 49152) : w.fs;
                w.pt = ok ? (f16 *)(base + 51200) : w.fpt;

                w.vtcm = ok ? (f16 *)(base + 52224) : w.fv;
                size_t kneed = (size_t)68608 + (size_t)(a.N / 8) * 16 * 64 * 2;
                if (sb.size >= kneed) w.kp = (f16 *)(base + 68608);
            }
            for (int h = (int)pid; h < a.NH; h += 4) {
                if (a.do_pack) { pack_k(a.K, a.N, h, w.kp); pack_v_fast(a.V, a.N, h, w.vt); }
                attn_head2(w, a, h);
            }
        }, a);
    fut.sync();
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "smt";
    if (!strcmp(mode, "ref")) return wave3_main(argc, argv);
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
    init_idx();
    init_idx2();
    for (int w = 0; w < 4; w++) {
        g_wk2[w].kp = (f16 *)aligned_alloc(64, (size_t)(N / 8) * 16 * 64 * 2);
        g_wk2[w].vt = (f16 *)aligned_alloc(64, (size_t)(N / 8) * 16 * 64 * 2);
        g_wk2[w].ot = g_wk2[w].fb;
    }
    Args a{Qh.data(), Kh.data(), Vh.data(), O.data(), N, NH, 1};
    if (!do_bench) {
        if (run_smt2(a)) return 1;
        FILE *f = fopen(reff, "rb"); std::vector<float> R(n); size_t got = fread(R.data(), 4, n, f); fclose(f);
        if (got != n) { printf("no ref file %s\n", reff); return 1; }
        double num = 0, den = 0; float mx = 0;
        size_t mi = 0;
        for (size_t i = 0; i < n; i++) { float d = fabsf(O[i] - R[i]); if (d > mx) { mx = d; mi = i; } num += d * d; den += (double)R[i] * R[i]; }
        printf("worst i=%zu h=%zu row=%zu d=%zu O=%.6g R=%.6g\n", mi, mi / ((size_t)N * HD), (mi / HD) % N, mi % HD, O[mi], R[mi]);
        printf("bm64 N=%d NH=%d maxabs=%.3e rel=%.3e tcm=%zu/%zu/%zu/%zu\n", N, NH, mx, sqrt(num / den),
               g_tcmsz[0], g_tcmsz[1], g_tcmsz[2], g_tcmsz[3]);
        printf("bases %lx %lx %lx %lx\n", g_base[0], g_base[1], g_base[2], g_base[3]);
        return 0;
    }
    double t[3]; int packs[3] = {1, 1, 0};
    for (int r = 0; r < 3; r++) {
        a.do_pack = packs[r];
        double t0 = now_ms(); if (run_smt2(a)) return 1; t[r] = now_ms() - t0;
        printf("bm64 run%d pack=%d N=%d NH=%d: %.2f ms\n", r, packs[r], N, NH, t[r]);
    }
#ifdef PROF
    {
        uint64_t tot = 0;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 9; j++) tot += g_prof[i][j];
        const char *nm[9] = {"copykv", "qk", "rescale", "pv", "epipack", "max", "alpha", "exp", "rowsum"};
        for (int j = 0; j < 9; j++) {
            uint64_t s = 0; for (int i = 0; i < 4; i++) s += g_prof[i][j];
            printf("prof %-8s %6.2f%% %10.1f Mns\n", nm[j], 100.0 * (double)s / (double)(tot ? tot : 1), (double)s / 1e6);
        }
    }
#endif
    return 0;
}
