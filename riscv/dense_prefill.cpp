// dense_prefill.cpp - blocked prefill engine for the five libdense support-map
// graphs (Qwen3-1.7B/4B/8B, Qwen2.5-3B, Llama-3.2-3B), wave 34.
//
// One runtime-dimension clone of the qwen_graph / ds1b_prefill engine that the
// 0.6B and DS models already use: 16-token row blocks, the m16 IME2 GEMM
// (prefill_m16.h), 8 workers block round-robin over two 4-core spert streams,
// the SMT block attention kernel, KV written straight into the model's
// per-layer fp32 decode cache, lm_head on the last row only.
//
// Differences from ds1b_prefill.cpp:
//   - dims are runtime (hid, nh, nkv, ff, nl, vocab); the CALLER reports them
//     with dense_prefill_set_dims() and the ptr-layout/attention flags with
//     dense_prefill_set_flags()
//   - two per-layer layouts, matching the dense decode graphs:
//       qknorm: 7 weights + an, fn, qn, kn per layer   (Qwen3)
//       bias:   7 weights + bq, bk, bv, an, fn per layer (Qwen2.5 / Llama)
//   - the main stream is supplied by the caller (the decode graph's own
//     stream, exported by the graph TU) so a prefill+decode process holds two
//     spert streams, not three; the attention second stream is created here
//   - everything else (block schedule, staging buffers, silu, residual)
//     is the ds1b engine verbatim.
#define GGML_COMMON_DECL_CPP
#include "ggml.h"
#include "ggml-common.h"
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "ggml-spacemit/repack.h"
#include "spert.hpp"
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <riscv_vector.h>
#include "x100_ffn.h"

extern "C" int tl_prefill_attn_smt(void * stream, const void * Q, const void * K, const void * V,
                                   float * O, int N, int NH, int nkvg, long orow, long ohead);
extern "C" int tl_prefill_attn_smt2(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                    float * O, int N, int NH, int nkvg, long orow, long ohead);
extern "C" int tl_prefill_attn_smt_qs(void * stream, const void * Q, const void * K, const void * V,
                                      float * O, int N, int NH, int nkvg, long orow, long ohead,
                                      int qs);
extern "C" int tl_prefill_attn_smt2_qs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                       float * O, int N, int NH, int nkvg, long orow, long ohead,
                                       int qs);

extern "C" void tl_prefill_attn_set_a16(void * a16, int nreal);
extern "C" void tl_prefill_attn_set_owrite(int tok0);
extern "C" void tl_prefill_attn_set_a8(void * a8, long stride, int nb, int bk, int blkb,
                                        int tok0, int nreal);
extern "C" int tl_prefill_attn_a8_written();
extern "C" int tl_prefill_attn_smt2_hs_async(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                             float * O, int N, int NH, int nkvg, long orow, long ohead,
                                             long khs, long vhs);
extern "C" int tl_prefill_attn_smt2_qs_bs_async(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                                float * O, int N, int NH, int nkvg, long orow, long ohead,
                                                int qs, int qbs);
extern "C" int tl_prefill_attn_smt2_hs_join();
extern "C" void tl_prefill_attn_prog_reset();
extern "C" void tl_prefill_attn_prog_off();
extern "C" int tl_prefill_attn_prog_count(int qb);

namespace dpf {

enum { NLMAX = 64 };
enum { FF = 12288 };   // largest FF across the five models; sizes the m16 A16 fallback

struct Args {
    const void * wq[NLMAX], * wk[NLMAX], * wv[NLMAX], * wo[NLMAX], * wg[NLMAX], * wu[NLMAX], * wd[NLMAX];
    const float * bq[NLMAX], * bk[NLMAX], * bv[NLMAX];
    const float * an[NLMAX], * fn[NLMAX], * qn[NLMAX], * kn[NLMAX];
    const float * nf, * cosT, * sinT;
    const void * lm;
    float * x, * KC, * VC, * logits;
    _Float16 * KC16, * VC16;   // wave 37: mirror supplied by the decode graph
    int pos, maxT;
    int hid, nh, nkv, hd, ff, nl, vocab;
    int bias;   // 1 = add per-head q/k/v bias
};

static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

#include "prefill_m16.h"

// wave 30 two-pass q/k head stage, hd runtime (the qwen_graph version is fixed
// to HD=128).  Same chunk order as rmsnorm_v, same element ops as rope_v +
// f32_to_f16_v, so the bytes match the scalar path.
static inline void qk_head_hd(const float * __restrict x, const float * __restrict w,
                              const float * __restrict cosT, const float * __restrict sinT,
                              int pos, int hd, _Float16 * __restrict out16, float * __restrict out32) {
    const int half = hd / 2;
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    int i = 0;
    while (i < hd) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(hd - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)hd + 1e-6f);
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(half - d));
        vfloat32m4_t a = __riscv_vle32_v_f32m4(x + d, vl);
        vfloat32m4_t b = __riscv_vle32_v_f32m4(x + half + d, vl);
        vfloat32m4_t ya = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(a, r, vl),
                                                 __riscv_vle32_v_f32m4(w + d, vl), vl);
        vfloat32m4_t yb = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(b, r, vl),
                                                 __riscv_vle32_v_f32m4(w + half + d, vl), vl);
        vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs + d, vl);
        vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn + d, vl);
        vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, cc, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, ss, vl), vl);
        vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, ss, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, cc, vl), vl);
        if (out32) {
            __riscv_vse32_v_f32m4(out32 + d, oa, vl);
            __riscv_vse32_v_f32m4(out32 + half + d, ob, vl);
        }
        __riscv_vse16_v_f16m2(out16 + d, __riscv_vfncvt_f_f_w_f16m2(oa, vl), vl);
        __riscv_vse16_v_f16m2(out16 + half + d, __riscv_vfncvt_f_f_w_f16m2(ob, vl), vl);
        d += (int)vl;
    }
}

// Qwen2 q/k/v bias: one head slice of a [16][N] GEMM output.
static inline void add_bias1(float * v, const float * b, int n) {
    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(v + j, vl);
        vfloat32m4_t bv = __riscv_vle32_v_f32m4(b + j, vl);
        __riscv_vse32_v_f32m4(v + j, __riscv_vfadd_vv_f32m4(x, bv, vl), vl);
        j += (int)vl;
    }
}

// ---- runtime staging (sized on first call / when dims change) --------------
static float * g_xn = nullptr;
static float * g_xs = nullptr;
static float * g_q4 = nullptr, * g_k4 = nullptr, * g_v4 = nullptr;
static float * g_o4 = nullptr, * g_d4 = nullptr;
static _Float16 * g_o16 = nullptr, * g_d16 = nullptr;  // wave 60: f16 o_proj/down staging
static float * g_g4 = nullptr, * g_u4 = nullptr;
static float * g_at4 = nullptr;
static float * g_pa = nullptr;
static uint8_t * g_oa16_buf = nullptr;   // [npad/16][nh][2304] A16 groups from the attention epilogue
static size_t g_oa16_cap = 0;
static int g_oa16 = 1;                   // wave 53: attention epilogue writes A16 for o_proj (bitwise)
static _Float16 * g_qh = nullptr, * g_kh = nullptr, * g_vh = nullptr;
static _Float16 * g_kc16 = nullptr, * g_vc16 = nullptr;   // wave 37 mirror (per-graph, from the decode TU)
static uint8_t * g_qa = nullptr;
static size_t g_qa_bytes = 0;
static size_t g_cap_xn = 0, g_cap_xs = 0, g_cap_q4 = 0, g_cap_k4 = 0, g_cap_v4 = 0;
static size_t g_cap_o4 = 0, g_cap_d4 = 0, g_cap_g4 = 0, g_cap_u4 = 0, g_cap_at4 = 0;
static size_t g_cap_o16 = 0, g_cap_d16 = 0;
static size_t g_cap_pa = 0, g_cap_qh = 0, g_cap_kh = 0, g_cap_vh = 0;

static int g_hid = -1, g_nh = -1, g_nkv = -1, g_ff = -1, g_nl = -1, g_vocab = -1;
static int g_flags = 0;    // bit0 qk-norm layout, bit1 bias
static int g_blk = -1;
static int g_col2 = 1;             // wave 52: two-stream column mode for 2..4 token blocks (bitwise)
static int g_tail = 1;             // wave 89: column-split tail for nblk%8 in {1,2,4} (block mode)
static int g_attn_qs = -1;
static int g_attn_qs_used = 1;
static int g_overlap = 1;          // wave 133: start the X100 FFN job while attention still runs
static double g_ovwait_ms = 0.0;
static int g_hfuse = 1;   // wave 51: 1 = single-pass bias+rope+f16 head stage (bitwise)
static int g_qf16 = 1;      // wave 58: 1 = per-head f16 QKV GEMM direct into head-major homes (block mode)
static int g_of16 = 0;      // wave 60: 1 = f16 o_proj/down staging (block mode, f16 GEMM epilogue + RVV residual add); default off: dense A/B mixed (-1.0..+1.6%)
static int g_nq = 1;        // wave 67: fused rmsnorm + A16 pack for prefill norms (bitwise)
static int g_silu80 = 1;            // wave 80: fused row-major silu+quant+vpack (block mode, exp2/rec7 arithmetic)
static int g_ffnfuse = 1;            // wave 82: fused gate+up GEMM -> silu -> A16 pack in TCM (block mode, bitwise)
static int g_x100 = -1;              // wave 99: X100 host helper blocks per layer (-1 auto, 0 off, >0 force)
static int g_x100_qkv = 1;           // wave 99: X100 qkv GEMM offload for the same blocks (qk-norm models)
static int g_x100_qkvo = 1;          // wave 123: q/k/v-only offload when the FFN stays on the A100
static int g_x100_a8 = 1;            // wave 114: attention epilogue writes the X100 o_proj A8 blocks (0 disables)
static int g_ffnsync = 1;            // wave 148: per-block stream sync in the block-mode FFN kernel (phase lock)
static int g_x100_capmb = 7600;      // wave 99/141: int8 weight blob cap in MB (0 = unlimited)
                                     // wave 141: 4600 -> 7600 unlocks Qwen3-8B (7.06 GB
                                     // blob); all other dense models already fit 4600 MB.
static int g_x100_denied = 0;        // one-shot stderr guard for cap / build refusal
// wave 141: memory guard for the X100 int8 blob build (Qwen3-8B 7.06 GB).  Before a
// build, require /proc/meminfo MemAvailable >= blob MB + g_memguard_mb (default
// 8192), else fall back to the A100-only path for this process (same as the cap
// denial).  This keeps a 12 GB FlagGems pytest or another big job from racing the
// blob into the systemd-oomd kill that hit wave 100.  TL_PREFILL_X100_MEMGUARD_MB=0
// disables the check.
static long mem_avail_mb() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[160];
    long kb = -1;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb < 0 ? -1 : kb / 1024;
}
static int g_memguard_mb = -1;
static long memguard_mb() {
    if (g_memguard_mb < 0) {
        g_memguard_mb = 8192;
        if (const char * e = getenv("TL_PREFILL_X100_MEMGUARD_MB")) g_memguard_mb = atoi(e);
    }
    return g_memguard_mb;
}
// wave 139: board-state gate for the X100 FFN/qkv offload.  The X100 team
// GEMM path has two measured states (wave 128 / 138 / 139): in the slow
// state the team jobs take ~1.3-1.5x longer (large first-block intercept)
// while the A100 phases stay unchanged.  The selector measures the ratio
// between the observed job time and the wave-134 model prediction after
// each FFN job: normal (ratio <= 1.20) enables the extended x search
// (xcap 24, wave 138 intent); slow (ratio >= 1.35) keeps the wave-135 cap
// 12 picks unchanged.  g_xcal_mode: 0 unknown (cap 12), 1 normal (cap 24),
// 2 slow (cap 12).  TL_PREFILL_X100_STATE=1|2 forces the mode for tests.
static int g_xcal_mode = 0;
static int g_xcal_ok = 0, g_xcal_bad = 0;
static int g_xcal_force = 0;
static double g_xcal_xfn = 0.0, g_xcal_xpcn = 0.0, g_xcal_xpt = 0.0;
static double g_attn_ms = 0.0, g_total_ms = 0.0, g_qkv_ms = 0.0, g_ffn_ms = 0.0;
static double g_fb[8] = {0};
static double g_qb[8] = {0};

static spert::Stream * g_st2 = nullptr;
static spert::Stream * get_stream2() {
    if (!g_st2) {
        spert::StreamConfig c;
        c.n_cores = 4;
        g_st2 = new spert::Stream(c);
        if (!g_st2->valid()) { delete g_st2; g_st2 = nullptr; }
    }
    return g_st2;
}


// wave 47: pre-XOR'd packed prefill weights, runtime dims. Rebuilt when the
// model signature (dims or first weight pointer) changes. TL_PREFILL_XOR=0
// disables. Same bitwise result as the in-kernel vxor path.
static uint8_t * g_xor_blob = nullptr;
static int g_xor_want = 1;
static int g_xor_built = 0;
static int g_xor_sig[6] = {0};
static const void * g_xor_w0 = nullptr, * g_xor_wd0 = nullptr;
static const void * g_xw[NLMAX][7];
static inline bool g_xor_on() { return g_xor_want && g_xor_built; }
static inline const void * Bp(const void * orig, int l, int m) {
    return g_xor_on() ? (const void *)g_xw[l][m] : orig;
}
static int ensure_xor(const Args & a) {
    int sig[6] = {a.hid, a.nh, a.nkv, a.hd, a.ff, a.nl};
    int same = (g_xor_sig[0] != 0);
    if (!g_xor_built) same = 0;
    if (a.wq[0] != g_xor_w0) same = 0;
    if (a.wd[0] != g_xor_wd0) same = 0;
    for (int i = 0; i < 6; ++i) if (g_xor_sig[i] != sig[i]) same = 0;
    if (same) return 0;
    if (g_xor_blob) { free(g_xor_blob); g_xor_blob = nullptr; }
    g_xor_built = 0;
    int wn[7] = {a.nh * a.hd, a.nkv * a.hd, a.nkv * a.hd, a.hid, a.ff, a.ff, a.hid};
    int wk[7] = {a.hid, a.hid, a.hid, a.nh * a.hd, a.hid, a.hid, a.ff};
    size_t layer_bytes = 0;
    for (int m = 0; m < 7; ++m) layer_bytes += (size_t)wn[m] * wk[m] * 9 / 16;
    const size_t need = layer_bytes * a.nl;
    uint8_t * blob = (uint8_t *)aligned_alloc(64, need);
    if (!blob) return -1;
#pragma omp parallel for schedule(static)
    for (int l = 0; l < a.nl; ++l) {
        const void * p7[7] = {a.wq[l], a.wk[l], a.wv[l], a.wo[l], a.wg[l], a.wu[l], a.wd[l]};
        uint8_t * dst = blob + (size_t)l * layer_bytes;
        for (int m = 0; m < 7; ++m) {
            const size_t nblk = (size_t)(wn[m] / 32) * (wk[m] / 32);
            xor_copy_blocks(dst, (const uint8_t *)p7[m], nblk);
            g_xw[l][m] = dst;
            dst += nblk * 576;
        }
    }
    g_xor_blob = blob;
    g_xor_w0 = a.wq[0]; g_xor_wd0 = a.wd[0];
    for (int i = 0; i < 6; ++i) g_xor_sig[i] = sig[i];
    g_xor_built = 1;
    return 0;
}


template <class T>
static void need_buf(T *& p, size_t & cap, size_t n) {
    if (n > cap) {
        free(p);
        p = (T *)aligned_alloc(64, ((n * sizeof(T)) + 63) & ~(size_t)63);
        cap = n;
    }
}

static int pick_attn_qs(int workers, int nkvh, int nkvg) {
    int qs = nkvh > 0 ? workers / nkvh : 1;
    if (qs < 1) qs = 1;
    if (qs > nkvg) qs = nkvg;
    while (qs > 1 && nkvg % qs) qs--;
    return qs;
}

}  // namespace dpf

extern "C" void dense_prefill_set_dims(int hid, int nh, int nkv, int ff, int nl, int vocab) {
    dpf::g_hid = hid; dpf::g_nh = nh; dpf::g_nkv = nkv;
    dpf::g_ff = ff; dpf::g_nl = nl; dpf::g_vocab = vocab;
}
extern "C" void dense_prefill_set_flags(int flags) { dpf::g_flags = flags; }
extern "C" void dense_prefill_set_kv16(void * k, void * v) { dpf::g_kc16 = (_Float16 *)k; dpf::g_vc16 = (_Float16 *)v; }
extern "C" void dense_prefill_set_xor(int m) { dpf::g_xor_want = m ? 1 : 0; }
extern "C" int dense_prefill_get_xor() { return dpf::g_xor_on() ? 1 : 0; }
extern "C" void dense_prefill_set_blk(int mode) { dpf::g_blk = mode < 0 ? -1 : (mode ? 1 : 0); }
extern "C" void dense_prefill_set_silu80(int m) { dpf::g_silu80 = m ? 1 : 0; }
extern "C" void dense_prefill_set_ffnfuse(int m) { dpf::g_ffnfuse = m ? 1 : 0; }
extern "C" int dense_prefill_get_ffnfuse() { return dpf::g_ffnfuse; }
extern "C" int dense_prefill_get_silu80() { return dpf::g_silu80; }
extern "C" void dense_prefill_set_col2(int m) { dpf::g_col2 = m ? 1 : 0; }
extern "C" void dense_prefill_set_tail(int m) { dpf::g_tail = m ? 1 : 0; }
extern "C" int dense_prefill_get_tail() { return dpf::g_tail; }
extern "C" int dense_prefill_get_col2() { return dpf::g_col2; }
extern "C" void dense_prefill_set_oa16(int m) { dpf::g_oa16 = m ? 1 : 0; }
extern "C" int dense_prefill_get_oa16() { return dpf::g_oa16; }
extern "C" void dense_prefill_set_attn_qs(int qs) { dpf::g_attn_qs = qs > 0 ? qs : -1; }
extern "C" void dense_prefill_set_hfuse(int m) { dpf::g_hfuse = m ? 1 : 0; }
extern "C" void dense_prefill_set_qf16(int m) { dpf::g_qf16 = m ? 1 : 0; }
extern "C" int dense_prefill_get_qf16() { return dpf::g_qf16; }
extern "C" int dense_prefill_get_hfuse() { return dpf::g_hfuse; }
extern "C" void dense_prefill_set_of16(int m) { dpf::g_of16 = m ? 1 : 0; }
extern "C" int dense_prefill_get_of16() { return dpf::g_of16; }
extern "C" int dense_prefill_get_attn_qs() { return dpf::g_attn_qs_used; }
extern "C" int dense_prefill_get_blk() { return dpf::g_blk; }
extern "C" void dense_prefill_get_times(double * attn_ms, double * total_ms) {
    if (attn_ms) *attn_ms = dpf::g_attn_ms;
    if (total_ms) *total_ms = dpf::g_total_ms;
}
extern "C" void dense_prefill_get_phases(double * qkv_ms, double * ffn_ms) {
    if (qkv_ms) *qkv_ms = dpf::g_qkv_ms;
    if (ffn_ms) *ffn_ms = dpf::g_ffn_ms;
}
extern "C" double dense_prefill_get_ovwait() { return dpf::g_ovwait_ms; }
extern "C" void dense_prefill_get_ffn_split(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = dpf::g_fb[i];
}
extern "C" void dense_prefill_get_qkv_split(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = dpf::g_qb[i];
}
// wave 99: X100 host helper knobs and stats (same surface as qwen_prefill_*).
extern "C" void dense_prefill_set_x100(int v) { dpf::g_x100 = v; dpf::g_x100_denied = 0; }
extern "C" int dense_prefill_get_x100_cfg() { return dpf::g_x100; }
extern "C" void dense_prefill_get_x100(double * out) {
    if (!out) return;
    out[0] = x100ffn::busy_ms();
    out[1] = x100ffn::build_ms();
    out[2] = (double)x100ffn::blocks();
}
extern "C" void dense_prefill_get_x100_stages(double * out) { x100ffn::stage_ms(out); }
extern "C" void dense_prefill_set_x100_qkv(int v) { dpf::g_x100_qkv = v ? 1 : 0; }
extern "C" void * dense_prefill_x100_a8() { return x100ffn::a8_base(); }
extern "C" long dense_prefill_x100_a8_cfg(int * nb_a8, int * blkbytes, int * bk) {
    if (nb_a8) *nb_a8 = (dpf::g_nh * 128) / x100ffn::BK;
    if (blkbytes) *blkbytes = x100ffn::BLK_BYTES;
    if (bk) *bk = x100ffn::BK;
    return (long)x100ffn::a8_stride();
}
extern "C" int dense_prefill_get_x100_qkv_cfg() { return dpf::g_x100_qkv; }
extern "C" void dense_prefill_get_x100_qkv(double * out) { if (out) x100ffn::qkv_stats(out); }
extern "C" void dense_prefill_set_x100_capmb(int v) { dpf::g_x100_capmb = v; dpf::g_x100_denied = 0; }
// wave 102: X100 panel byte budget per worker (0 = default 532480 B)
extern "C" void dense_prefill_set_x100_pb(long long v) { x100ffn::set_panel_budget((size_t)v); }
extern "C" long long dense_prefill_get_x100_pb() { return (long long)x100ffn::panel_budget(); }
// wave 102: row-group-outer GEMM order (-1 auto, 0 off, 1 on)
extern "C" void dense_prefill_set_x100_rgo(int v) { x100ffn::set_rgo(v); }

// st_main: the caller's 4-core stream (the decode graph's own stream).
extern "C" int dense_prefill_fwd(void * st_main, void * const * ptrs, float * xb, int n, int maxT) {
    using namespace dpf;
    x100ffn::MainCpuPin main_cpu_pin;   // wave 144: keep the prefill caller off the X100 worker cores
    if (!st_main) return -1;
    if (g_hid <= 0 || g_nh <= 0 || g_nkv <= 0 || g_ff <= 0 || g_nl <= 0 || g_vocab <= 0) return -2;
    if (g_nl > NLMAX) return -2;
    if (g_nh % g_nkv) return -2;
    if (n <= 0 || n > maxT) return -2;
    const int npad = (n + 63) & ~63;
    if (npad > maxT) return -2;
    const int hd = 128;
    const int hid = g_hid, nh = g_nh, nkv = g_nkv, ff = g_ff, nl = g_nl, vocab = g_vocab;
    const int qknorm = (g_flags & 1) != 0, bias = (g_flags & 2) != 0;
    // alignment gate: every GEMM shape must be a multiple of 128 elements
    if ((hid & 127) || (ff & 127) || ((nh * hd) & 127) || ((nkv * hd) & 127) || (vocab & 127))
        return -2;

    m16_init_consts();
    struct timespec tt0;
    clock_gettime(CLOCK_MONOTONIC, &tt0);
    Args a{};
    int pi = 0;
    for (int l = 0; l < nl; ++l) {
        a.wq[l] = ptrs[pi++]; a.wk[l] = ptrs[pi++]; a.wv[l] = ptrs[pi++];
        a.wo[l] = ptrs[pi++]; a.wg[l] = ptrs[pi++]; a.wu[l] = ptrs[pi++];
        a.wd[l] = ptrs[pi++];
        if (qknorm) {
            a.an[l] = (const float *)ptrs[pi++];
            a.fn[l] = (const float *)ptrs[pi++];
            a.qn[l] = (const float *)ptrs[pi++];
            a.kn[l] = (const float *)ptrs[pi++];
        } else {
            a.bq[l] = (const float *)ptrs[pi++];
            a.bk[l] = (const float *)ptrs[pi++];
            a.bv[l] = (const float *)ptrs[pi++];
            a.an[l] = (const float *)ptrs[pi++];
            a.fn[l] = (const float *)ptrs[pi++];
        }
    }
    a.nf = (const float *)ptrs[pi++];
    a.cosT = (const float *)ptrs[pi++];
    a.sinT = (const float *)ptrs[pi++];
    a.lm = ptrs[pi++];
    a.x = (float *)ptrs[pi++];
    a.KC = (float *)ptrs[pi++];
    a.VC = (float *)ptrs[pi++];
    a.logits = (float *)ptrs[pi++];
    a.pos = n - 1;
    a.maxT = maxT;
#ifndef TL_KV16_OFF
    a.KC16 = g_kc16; a.VC16 = g_vc16;
#endif
    a.hid = hid; a.nh = nh; a.nkv = nkv; a.hd = hd; a.ff = ff; a.nl = nl; a.vocab = vocab;
    a.bias = bias;

    spert::Stream * st = (spert::Stream *)st_main;
    if (const char * e = getenv("TL_PREFILL_XOR")) g_xor_want = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_HFUSE")) g_hfuse = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_QF16")) g_qf16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_OF16")) g_of16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_COL2")) g_col2 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_TAIL")) g_tail = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_OA16")) g_oa16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_NQ")) g_nq = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_SILU80")) g_silu80 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_FFNFUSE")) g_ffnfuse = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100")) g_x100 = atoi(e);
    if (const char * e = getenv("TL_PREFILL_X100_QKV")) g_x100_qkv = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100_QKVO")) g_x100_qkvo = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100_A8")) g_x100_a8 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100_CAPMB")) g_x100_capmb = atoi(e);
    if (const char * e = getenv("TL_PREFILL_X100_STATE")) {
        g_xcal_force = atoi(e);
        if (g_xcal_force == 1) g_xcal_mode = 1;
        else if (g_xcal_force == 2) g_xcal_mode = 2;
    }
    if (const char * e = getenv("TL_PREFILL_X100_PB")) x100ffn::set_panel_budget((size_t)atoll(e));
    if (const char * e = getenv("TL_PREFILL_X100_RGO")) x100ffn::set_rgo(atoi(e));
    if (const char * e = getenv("TL_PREFILL_OVERLAP")) g_overlap = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_FFNSYNC")) g_ffnsync = atoi(e) ? 1 : 0;
    if (g_xor_want && ensure_xor(a) != 0 && !g_xor_built) {
        fprintf(stderr, "dense_prefill: pre-XOR weights unavailable, in-kernel XOR kept\n");
        g_xor_want = 0;
    }

    need_buf(g_xn, g_cap_xn, (size_t)8 * hid);
    need_buf(g_xs, g_cap_xs, (size_t)8 * 16 * hid);
    need_buf(g_q4, g_cap_q4, (size_t)8 * 16 * nh * hd);
    need_buf(g_k4, g_cap_k4, (size_t)8 * 16 * nkv * hd);
    need_buf(g_v4, g_cap_v4, (size_t)8 * 16 * nkv * hd);
    need_buf(g_o4, g_cap_o4, (size_t)8 * 16 * hid);
    need_buf(g_d4, g_cap_d4, (size_t)8 * 16 * hid);
    need_buf(g_o16, g_cap_o16, (size_t)8 * 16 * hid);
    need_buf(g_d16, g_cap_d16, (size_t)8 * 16 * hid);
    need_buf(g_g4, g_cap_g4, (size_t)8 * 16 * ff);
    need_buf(g_u4, g_cap_u4, (size_t)8 * 16 * ff);
    need_buf(g_at4, g_cap_at4, (size_t)8 * 16 * nh * hd);
    need_buf(g_pa, g_cap_pa, (size_t)npad * nh * hd);
    need_buf(g_oa16_buf, g_oa16_cap, (size_t)(npad / 16) * nh * 2304);
    need_buf(g_qh, g_cap_qh, (size_t)nh * npad * hd);
    need_buf(g_kh, g_cap_kh, (size_t)nkv * npad * hd);
    need_buf(g_vh, g_cap_vh, (size_t)nkv * npad * hd);
    const size_t a_row = (size_t)(ff / 32) * spacemit_kernels::q8_blk_size(32, true);
    if (a_row * 128 > g_qa_bytes) {
        free(g_qa);
        g_qa_bytes = a_row * 128;
        g_qa = (uint8_t *)aligned_alloc(64, (g_qa_bytes + 63) & ~(size_t)63);
    }
    if (npad > n) {
        for (int h = 0; h < nh; ++h)
            memset(g_qh + ((size_t)h * npad + n) * hd, 0, (size_t)(npad - n) * hd * sizeof(_Float16));
        for (int h = 0; h < nkv; ++h) {
            memset(g_kh + ((size_t)h * npad + n) * hd, 0, (size_t)(npad - n) * hd * sizeof(_Float16));
            memset(g_vh + ((size_t)h * npad + n) * hd, 0, (size_t)(npad - n) * hd * sizeof(_Float16));
        }
    }
    g_attn_ms = 0.0; g_total_ms = 0.0; g_qkv_ms = 0.0; g_ffn_ms = 0.0;
    for (int i = 0; i < 8; ++i) { g_fb[i] = 0.0; g_qb[i] = 0.0; }
    spert::Stream * st2 = get_stream2();
    int attn_qs = pick_attn_qs(st2 ? 8 : 4, nkv, nh / nkv);
    if (g_attn_qs > 0) attn_qs = g_attn_qs;
    g_attn_qs_used = attn_qs;
    // wave 99: the X100 int8 helper needs BK=256-aligned GEMM dims (all five dense models qualify).
    const int x100_align_ok = ((hid % 256) == 0) && ((ff % 256) == 0) &&
                              (((nh * hd) % 256) == 0) && (((nkv * hd) % 256) == 0);

    for (int l = 0; l < nl; ++l) {
        // A. qkv, qk-norm/rope (or bias+rope), KV append for all tokens
        struct timespec tq0, tq1;
        clock_gettime(CLOCK_MONOTONIC, &tq0);
        auto qkv_kernel = [](spert::Context * ctx, Args * a, float * xb,
                             _Float16 * pqh, _Float16 * pkh, _Float16 * pvh,
                             int n, int npad, int l, int wbase, int nw, int blk,
                             int sid, int col2, int tail_mode, int tail_b0, int x100_lim) {
            const uint32_t pid = ctx->program_id(0);
            const uint32_t wid = (uint32_t)wbase + pid;
            const bool tail = tail_mode > 0;
            const int cw = blk ? 1 : (tail ? (tail_mode == 4 ? 2 : 4) : 4);
            const int grp = (int)pid / cw;
            const int sub = (int)pid % cw;
            const int si = blk ? (int)wid
                               : ((tail && tail_mode == 4) ? (int)sid * 2 + grp : (int)sid);
            const int hid = a->hid, nh = a->nh, nkv = a->nkv, hd = a->hd, ff = a->ff;
            auto gemm16_slice = [&](const void * w, const uint8_t * a16, float * y, int N, int K) {
                int per = blk ? N : (N + cw - 1) / cw;
                int n0 = blk ? 0 : sub * per;
                int n1 = std::min(N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                m16_gemm_x(a16, b, y + n0, (size_t)(n1 - n0), K / 32, N, g_xor_on());
            };
            // wave 58: one 128-column head per GEMM call, f16 output, row stride
            // hd so the 16 token rows land contiguously in the head-major home.
            auto gemm16_head = [&](const void * w, int h, const uint8_t * a16, _Float16 * dst, int K) {
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(h * (hd / 32)) * g;
                m16_gemm_x16(a16, b, dst, hd, K / 32, hd, g_xor_on());
            };
            const int qf16 = (blk && g_qf16 && g_hfuse && hd == 128 && a->KC16 && a->VC16) ? 1 : 0;
            const int ilim = (blk && tail) ? 16 * tail_b0
                             : ((blk && x100_lim > 0) ? 16 * x100_lim : n);
            const int itail = tail ? (tail_mode == 4 ? tail_b0 + (int)sid * 2 + grp
                                                      : tail_b0 + (int)sid) : 0;
            const int istep = blk ? 16 * nw : (tail ? (1 << 20) : (col2 ? 32 : 16));
            for (int i0 = blk ? 16 * (int)wid : (tail ? 16 * itail : 16 * sid); i0 < ilim;
                 i0 += istep) {
                const int m = std::min(16, n - i0);
                double t0 = now_ms();
                if (g_nq) {
                    norm_qpack16(xb + (size_t)i0 * hid, a->an[l], m, hid,
                                 pick_a16(ctx, wid, (size_t)(ff / 128) * 2304));
                } else {
                    for (int mi = 0; mi < 16; ++mi) {
                        float * xr = g_xs + ((size_t)si * 16 + mi) * hid;
                        if (mi < m) rmsnorm_v(xb + (size_t)(i0 + mi) * hid, a->an[l], xr, hid, 1e-6f);
                        else memset(xr, 0, hid * sizeof(float));
                    }
                    quantize_pack16(g_xs + (size_t)si * 16 * hid, hid, nullptr,
                                    pick_a16(ctx, wid, (size_t)(ff / 128) * 2304));
                }
                double t1 = now_ms();
                if (wid == 0) g_qb[0] += t1 - t0;
                t0 = now_ms();
                uint8_t * a16 = pick_a16(ctx, wid, (size_t)(ff / 128) * 2304);
                float * q4 = g_q4 + (size_t)si * 16 * nh * hd;
                float * k4 = g_k4 + (size_t)si * 16 * nkv * hd;
                float * v4 = g_v4 + (size_t)si * 16 * nkv * hd;
                if (qf16) {
                    for (int h = 0; h < nh; ++h)
                        gemm16_head(Bp(a->wq[l], l, 0), h, a16,
                                    pqh + ((size_t)h * npad + i0) * hd, hid);
                    for (int h = 0; h < nkv; ++h)
                        gemm16_head(Bp(a->wk[l], l, 1), h, a16,
                                    a->KC16 + (((size_t)l * nkv + h) * a->maxT + i0) * hd, hid);
                    for (int h = 0; h < nkv; ++h)
                        gemm16_head(Bp(a->wv[l], l, 2), h, a16,
                                    a->VC16 + (((size_t)l * nkv + h) * a->maxT + i0) * hd, hid);
                } else {
                    gemm16_slice(Bp(a->wq[l], l, 0), a16, q4, nh * hd, hid);
                    gemm16_slice(Bp(a->wk[l], l, 1), a16, k4, nkv * hd, hid);
                    gemm16_slice(Bp(a->wv[l], l, 2), a16, v4, nkv * hd, hid);
                }
                t1 = now_ms();
                if (wid == 0) g_qb[1] += t1 - t0;
                t0 = now_ms();
                if (!blk) ctx->sync();
                t1 = now_ms();
                if (wid == 0) g_qb[2] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    if (a->bias) {
                        for (int h = 0; h < nh; ++h) {
                            _Float16 * qp = pqh + ((size_t)h * npad + i0) * hd;
                            bias_rope_head16_blk(qp, a->bq[l] + (size_t)h * hd, a->cosT, a->sinT,
                                                 i0, m, hd, qp, nullptr);
                        }
                    } else {
                        for (int h = 0; h < nh; ++h) {
                            _Float16 * qp = pqh + ((size_t)h * npad + i0) * hd;
                            qk_head_2pass16h_blk(qp, a->qn[l], a->cosT, a->sinT, i0, m, hd, qp, nullptr);
                        }
                    }
                } else for (int h = blk ? 0 : sub; h < nh; h += blk ? 1 : cw) {
                    for (int mi = 0; mi < m; ++mi) {
                        const int i = i0 + mi;
                        float * qv = q4 + (size_t)mi * (nh * hd) + h * hd;
                        _Float16 * qo = pqh + ((size_t)h * npad + i) * hd;
                        if (a->bias) {
                            if (g_hfuse) {
                                bias_rope_head(qv, a->bq[l] + (size_t)h * hd, a->cosT, a->sinT, i, hd, qo);
                            } else {
                                add_bias1(qv, a->bq[l] + (size_t)h * hd, hd);
                                rope_v(qv, hd, i, a->cosT, a->sinT);
                                f32_to_f16_v(qo, qv, hd);
                            }
                        } else {
                            qk_head_hd(qv, a->qn[l], a->cosT, a->sinT, i, hd, qo, nullptr);
                        }
                    }
                }
                t1 = now_ms();
                if (wid == 0) g_qb[3] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    if (a->bias) {
                        for (int h = 0; h < nkv; ++h) {
                            for (int mi = 0; mi < m; ++mi) {
                                const int i = i0 + mi;
                                _Float16 * kc16 = a->KC16 + (((size_t)l * nkv + h) * a->maxT + i) * hd;
                                _Float16 * ko = pkh + ((size_t)h * npad + i) * hd;
                                bias_rope_head16(kc16, a->bk[l] + (size_t)h * hd, a->cosT, a->sinT, i, hd, ko, kc16);
                            }
                            _Float16 * vc16 = a->VC16 + (((size_t)l * nkv + h) * a->maxT + i0) * hd;
                            _Float16 * vo = pvh + ((size_t)h * npad + i0) * hd;
                            bias_head_f16_16_blk(vc16, a->bv[l] + (size_t)h * hd, m, hd, vo, vc16);
                        }
                    } else {
                        for (int h = 0; h < nkv; ++h) {
                            _Float16 * kc16 = a->KC16 + (((size_t)l * nkv + h) * a->maxT + i0) * hd;
                            _Float16 * ko = pkh + ((size_t)h * npad + i0) * hd;
                            qk_head_2pass16h_blk(kc16, a->kn[l], a->cosT, a->sinT, i0, m, hd, kc16, ko);
                            _Float16 * vc16 = a->VC16 + (((size_t)l * nkv + h) * a->maxT + i0) * hd;
                            _Float16 * vo = pvh + ((size_t)h * npad + i0) * hd;
                            memcpy(vo, vc16, (size_t)m * hd * sizeof(_Float16));
                        }
                    }
                } else for (int h = blk ? 0 : sub; h < nkv; h += blk ? 1 : cw) {
                    for (int mi = 0; mi < m; ++mi) {
                        const int i = i0 + mi;
                        float * kv = k4 + (size_t)mi * (nkv * hd) + h * hd;
                        float * vv = v4 + (size_t)mi * (nkv * hd) + h * hd;
                        float * kc = a->KC + (((size_t)l * nkv + h) * a->maxT + i) * hd;
                        float * vc = a->VC + (((size_t)l * nkv + h) * a->maxT + i) * hd;
                        _Float16 * ko = pkh + ((size_t)h * npad + i) * hd;
                        _Float16 * vo = pvh + ((size_t)h * npad + i) * hd;
                        _Float16 * kc16 = a->KC16 ? a->KC16 + (((size_t)l * nkv + h) * a->maxT + i) * hd : nullptr;
                        _Float16 * vc16 = a->VC16 ? a->VC16 + (((size_t)l * nkv + h) * a->maxT + i) * hd : nullptr;
                        if (a->bias) {
                            if (g_hfuse) {
                                bias_rope_head(kv, a->bk[l] + (size_t)h * hd, a->cosT, a->sinT, i, hd,
                                               ko, kc16, kc16 ? nullptr : kc);
                                bias_head_f16(vv, a->bv[l] + (size_t)h * hd, hd, vo, vc16,
                                              vc16 ? nullptr : vc);
                            } else {
                                add_bias1(kv, a->bk[l] + (size_t)h * hd, hd);
                                add_bias1(vv, a->bv[l] + (size_t)h * hd, hd);
                                rope_v(kv, hd, i, a->cosT, a->sinT);
                                if (kc16) {
                                    f32_to_f16_v(ko, kv, hd, kc16);
                                } else {
                                    memcpy(kc, kv, hd * sizeof(float));
                                    f32_to_f16_v(ko, kv, hd);
                                }
                                if (vc16) {
                                    f32_to_f16_v(vo, vv, hd, vc16);
                                } else {
                                    memcpy(vc, vv, hd * sizeof(float));
                                    f32_to_f16_v(vo, vv, hd);
                                }
                            }
                        } else {
                            qk_head_hd(kv, a->kn[l], a->cosT, a->sinT, i, hd, ko, kc16 ? nullptr : kc);
                            if (kc16) memcpy(kc16, ko, hd * sizeof(_Float16));
                            if (vc16) {
                                f32_to_f16_v(vo, vv, hd, vc16);
                            } else {
                                memcpy(vc, vv, hd * sizeof(float));
                                f32_to_f16_v(vo, vv, hd);
                            }
                        }
                    }
                }
                t1 = now_ms();
                if (wid == 0) g_qb[4] += t1 - t0;
                t0 = now_ms();
                if (!blk) ctx->sync();
                t1 = now_ms();
                if (wid == 0) g_qb[2] += t1 - t0;
            }
        };
        const int nblk = (n + 15) / 16;
        int blk = (g_blk >= 0) ? g_blk : (nblk >= 4 ? 1 : 0);
        int col2 = 0;
        if (g_blk < 0 && g_col2 && st2) {
            if (nblk == 4) blk = 0;
            if (nblk >= 2 && nblk <= 4) col2 = 1;
        }
        // wave 141: Qwen3-8B (hid 4096) calibration.  The w134 FFN job fit
        // underpredicts its first-block cost (measured xbusy/layer at x=4/8/12 =
        // 52/96-107/148-150 ms), the measured wins are at the cap-12 picks
        // (N=512 -1.9 pct, 768/1024 -7.4 pct, 1280 -6.7 pct, 1536 -12.3 pct)
        // and x>=16 was not verified, so qwen8 caps at 12 in the normal/unknown
        // state and falls back to A100-only (cap 0) in the slow state.
        // wave 142: the cap-12 x sweep at N=1024/1280/1536 (q8s) has x=12 best,
        // x=16/20/24 -4.6..-49 pct, so the cap stays 12.  The slow-state
        // A100-only fallback is now limited to N<=1024 (nblk<=64), where the
        // wave-141 calibration was measured: at N=1280/1536 the normal-state
        // job ratio drifts to 1.25-1.39 and flipped the gate to slow, which
        // zeroed the cap for the rest of the prefill (q8a auto: N=1280 9383.5 ms
        // x=0 vs 8705.9 ms x=12; N=1536 12052.9 vs 11274.3).  At N>1024 x=12
        // stays profitable even with a 1.45x job slowdown (xbusy 170-183 ms/layer
        // vs A100-only ffn 233/294 ms/layer).
        // wave 143: slow-state break-even.  Normal-state K3 measurements at
        // N=1280 (nblk 80): x=12 ffn 185.15 / x=0 ffn 208.53 ms/layer (xbusy
        // 167.8); at the 1.45x slow job factor x=12 is ~244 ms/layer, so
        // A100-only wins there.  At N=1536 (nblk 96): x=12 217.21 / x=0 264.15;
        // 1.45x job ~235 still wins.  With x=0 ffn rising ~3.5 ms/layer per
        // nblk the crossing is nblk ~89, so the slow fallback boundary moves
        // from nblk<=64 to nblk<=88 (N<=1408).
        const int xcap = (hid >= 4096) ? ((g_xcal_mode == 2 && nblk <= 88) ? 0 : 12)
                                       : ((g_xcal_mode == 1) ? 24 : 12);
        // wave 99: X100 host helper (ported from qwen06 waves 95-98). The last
        // x blocks per layer run their complete o_proj+FFN sublayer (and, on
        // qk-norm models, their q/k/v GEMMs) on the otherwise idle X100 host
        // cores; the int8 weights are the engine's repacked Q4_0 blobs
        // requantized once per model.  Auto uses the qwen06 wave-98 cost fit
        // scaled by per-layer weight bytes (FFN = o_proj+3 FFN matrices, qkv =
        // q + k + v) and needs >= 0.35 ms/layer gain.
        int x100x = 0;
        if (st2 && blk && !col2 && g_x100 != 0 && x100_align_ok && !g_x100_denied) {
            if (g_x100 > 0) {
                x100x = std::min((int)g_x100, (int)nblk - 1);
            } else {
                // wave 99 cost model, fitted on qwen06/qwen17 and checked
                // against qwen4/qwen25/llama (M = millions of weights per layer;
                // the FFN bucket includes o_proj).  A100 waves are linear in M.
                // X100 job(x) = first-block DDR read of all int8 weights (14.8 GB/s)
                // + x * compute (0.075 ms/M; 0.087 on the wave-102 rgo shapes) +
                // (x-1) * DDR re-read of any matrix whose 7-worker panel set still
                // exceeds the ~4 MB L2 after the wave-102 panel cap.
                const int qw = nh * hd, kw = nkv * hd;
                const double Mff = ((double)qw * hid + 3.0 * ff * hid) / 1e6;
                const double Mq = ((double)qw * hid + 2.0 * kw * hid) / 1e6;
                const double A = 0.264 + 0.1046 * Mff, Aq = 0.111 + 0.1095 * Mq;
                // wave 102: mirrors x100_ffn.h team_gemm_multi (rgo auto when
                // 3*tile_bytes > 57344, panel byte budget 166400 there else
                // 532480), so the wave-99 thrash term drops to 0 on llama/qwen4.
                auto xpanel = [&](int K) {
                    int P = (K >= ff) ? 1 : ((K >= 2048) ? 32 : 16);
                    const double tb = (double)(K / 256) * 2080.0;
                    if (K < ff) {
                        const double budget = (3.0 * tb > 57344.0) ? 166400.0 : 532480.0;
                        const int pmax = (int)(budget / tb);
                        if (pmax >= 1 && P > pmax) P = pmax;
                    }
                    return 7.0 * (double)P * tb;
                };
                auto xthrash = [&](int Nm, int Km) {
                    return xpanel(Km) > 4.0e6 ? (double)Nm * Km * 1.016 / 1e6 / 15.0 : 0.0;
                };
                // wave 108: refit after the wave-106 f16 gate/up staging made
                // the X100 jobs faster (K3 clean window, N=1024 x-sweeps,
                // warm get_x100 busy/layer fits x1..8: qwen17 2.36+2.13x,
                // qwen4 5.29+4.83x, qwen25 3.13+3.89x, llama 5.11+5.34x ms).
                // Per-block rates: qwen17 0.0509, qwen4 0.0567, qwen25 0.0542,
                // llama 0.0628 ms/M (hid 2048 uses the qwen17/qwen25 mean).
                // XF keeps the first-block DDR term minus the measured offset.
                const double XF = Mff * 1.016 / 14.8 - 0.80;
                const double xrate = (hid >= 3072) ? 0.06284 : ((hid >= 2560) ? 0.05668 : 0.05252);
                const double XPc = xrate * Mff;
                const double XPt = xthrash(hid, qw) + xthrash(ff, hid) + xthrash(ff, hid) + xthrash(hid, ff);
                const double XQF = Mq * 1.016 / 14.8;
                const double XQPc = 0.058 * Mq;
                const double XQPt = xthrash(qw, hid) + xthrash(kw, hid) + xthrash(kw, hid);
                const double tf1 = 0.25 * A + 0.6, tf4 = 0.60 * A + 0.2;
                const double tq1 = 0.30 * Aq + 0.1, tq4 = 0.60 * Aq + 0.05;
                // wave 134: tail2 measured 0.3*tf1 + 0.7*tf4 (x=0 no-job probes,
                // K3 07:0x): qwen17 2.55 vs 2.62, qwen25 4.22 vs 4.17, qwen4
                // 4.72 vs 4.87, llama 4.85 vs 4.85 ms; 1.1*tf1 was 0.6-1.7
                // ms/layer low and made the tail-leaving picks sit on rem2.
                const double tf[8] = {0, tf1, 0.3 * tf1 + 0.7 * tf4, 0, tf4, 0, 0, 0};
                const double tq[8] = {0, tq1, 1.1 * tq1, 0, tq4, 0, 0, 0};
                const bool qkv_ok = qknorm && !bias && g_qf16 && g_hfuse &&
                                    a.KC16 && a.VC16 && g_x100_qkv;
                auto acost = [&](int nb, double wave, const double * t) {
                    const int r = nb & 7;
                    if (g_blk < 0 && g_tail && st2 && nb >= 9 &&
                        (r == 1 || r == 2 || r == 4))
                        return (double)(nb / 8) * wave + t[r];
                    return (double)((nb + 7) / 8) * wave;
                };
                const double base_f = acost((int)nblk, A, tf);
                const double base_q = acost((int)nblk, Aq, tq);
                const double base = base_f + (qkv_ok ? base_q : 0.0);
                auto xcost = [&](int x, double xf0, double xpc0) {
                    const int nr = (int)nblk - x;
                    const double jf = xf0 + (double)x * xpc0 + (double)(x - 1) * XPt;
                    const double jq = XQF + (double)x * XQPc + (double)(x - 1) * XQPt;
                    // wave 108: overlap refit (A100 waves slow by cont * job
                    // while the X100 job runs, measured x8 vs x0 phases with the
                    // unchanged A model; attention owrite adds axf per block).
                    const double wf = std::max(acost(nr, A, tf) + 0.130 * jf, jf) + 0.0131 * x;
                    const double wq = qkv_ok
                        ? std::max(acost(nr, Aq, tq) + 0.100 * jq, jq) : 0.0;
                    return wf + wq;
                };
                auto xpick = [&](double xf0, double xpc0, double * bestp) {
                    double best_ = 1e30;
                    int bx_ = 0;
                    // wave 104 capped the search at x=11 because the fp32 Y
                    // staging grows linearly with x and pushed past the 4 MB L2
                    // for FF >= 8192 (x=12 at qwen25 N=1216 was +0.25 pct).
                    // wave 106 f16 gate/up staging halves that footprint, and the
                    // x=12 arm now wins: qwen25 N=1216 -9.6 pct (3307 -> 2989 ms),
                    // qwen17 N=1088 -6.5 pct (1416 -> 1325 ms), llama N=1344
                    // -9.6 pct (3844 -> 3475 ms), greedy ids identical on all
                    // three (x 4 -> 12 removes one A100 wave for nblk = 4 mod 8).
                    for (int x = 1; x < nblk && x <= xcap; ++x) {
                        // wave 102: dense auto only takes whole-wave x values (no
                        // tail-mode reliance): qwen4 x=4 at N=512 and x=6 at N=768
                        // measured 8 and 5 pct SLOWER, qwen25 x=6 at N=1024 1.6 pct
                        // slower (the tail model undercosted the dense tail path).
                        // wave 128: tail-leaving x is searched separately below
                        // (increase-only, verified by A/B); the base pick keeps
                        // the whole-wave rule so existing selections stay anchors.
                        if ((((int)nblk - x) & 7) != 0) continue;
                        const double w = xcost(x, xf0, xpc0);
                        if (w < best_ - 1e-9) { best_ = w; bx_ = x; }
                    }
                    if (bestp) *bestp = best_;
                    return bx_;
                };
                double best = 1e30;
                const int bx_cand = xpick(XF, XPc, &best);
                const int bx_old = (best < base - 0.30) ? bx_cand : 0;
                int bx_new = bx_old;
                // wave 124: X100 FFN job cost refit.  Clean-window K3 N=1024
                // warm get_x100 busy/layer x=1..8 linear fits (independent
                // processes, tlrun) after wave 116 (A8 epilogue skips stage A)
                // and wave 121 (residual fused into o_proj/down stores):
                //   Qwen3-1.7B   hid 2048 ff  6144: 2.00 + 2.197x ms
                //   Qwen2.5-3B   hid 2048 ff 11008: 3.00 + 3.600x ms
                //   Qwen3-4B     hid 2560 ff  9728: 5.02 + 4.662x ms
                //   Llama-3.2-3B hid 3072 ff  8192: 4.61 + 5.335x ms
                // Per-block rates 0.05237 / 0.05011 / 0.05472 / 0.06282 ms/M.
                // The wave-108 formula overcharged Qwen2.5-3B by 2.5 ms/layer
                // at x=8 (XF 4.13 vs 3.00, rate 3.77 vs 3.60) and Qwen3-4B by
                // 1.4; Qwen3-1.7B and Llama matched their old constants.  The
                // new model only re-picks when its predicted gain over the
                // wave-108 pick is >= 0.25 ms/layer when it raises x (>= 0.08
                // otherwise), so existing selections remain anchors.
                // wave 134: refit from fresh xbusy/layer scans (K3 06:41-06:50,
                // 10 points per model, x=1..12 at the auto picks; independent
                // processes via tlrun).  Linear fits:
                //   Qwen3-1.7B   1.69 + 2.104x (was 2.00 + 2.196x)
                //   Qwen2.5-3B   0.00 + 4.119x (was 3.00 + 3.596x)
                //   Qwen3-4B     3.31 + 5.073x (was 5.02 + 4.447x)
                //   Llama-3.2-3B 4.04 + 5.081x (was 4.61 + 5.333x)
                // Per-block rates 0.05017 / 0.05740 / 0.05954 / 0.05985 ms/M.
                // wave 152: Qwen3-8B (hid>=4096) X100 FFN job refit after wave 144/148.
                // Measured xbusy/layer (K3 clean window, N=1024): x=4/8/12 =
                // 54.1/99.8/142.6 ms -> 9.90 + 11.06x (0.06593*Mff).  The wave-134
                // else constants (4.04+10.04x) underpredicted by 10-18 ms/layer and
                // made the tail-leaving scan over-offload odd bins (nblk 15 3->0,
                // 35 7->3, 45 9->5, 60 12->8, 64 12->8 measured -6.4..-14.5 pct;
                // wave-aligned picks 32/48/68..128 unchanged).
                double XFn = XF, XPcn = XPc;
                if (hid <= 2048 && ff >= 10240) { XFn = 0.00; XPcn = 0.05740 * Mff; }
                else if (hid <= 2048) { XFn = 1.69; XPcn = 0.05017 * Mff; }
                else if (hid <= 2560) { XFn = 3.31; XPcn = 0.05954 * Mff; }
                else if (hid >= 4096) { XFn = 9.90; XPcn = 0.06593 * Mff; }
                else { XFn = 4.04; XPcn = 0.05985 * Mff; }
                g_xcal_xfn = XFn; g_xcal_xpcn = XPcn; g_xcal_xpt = XPt;
                // wave 141: the state gate only classifies the board state; keep the
                // wave-152 pick constants for qwen8, and give the gate a calibrated
                // prediction for hid>=4096 (XFn 20.0, 0.0620*Mff) so the ratio sits
                // at 0.84-1.04 (normal) instead of the 1.15-1.4 flap that made the
                // gate toggle normal/slow every two layers on qwen8.
                if (hid >= 4096) { g_xcal_xfn = 20.0; g_xcal_xpcn = 0.0620 * Mff; }
                if (XFn != XF || XPcn != XPc) {
                    double best_n = 1e30;
                    const int bx_n = xpick(XFn, XPcn, &best_n);
                    const int newpick = (best_n < base - 0.30) ? bx_n : 0;
                    if (newpick != bx_old) {
                        const double wo = (bx_old == 0) ? base : xcost(bx_old, XFn, XPcn);
                        const double wn = (newpick == 0) ? base : best_n;
                        if (wo - wn >= (newpick > bx_old ? 0.25 : 0.08)) bx_new = newpick;
                    }
                }
                // wave 128: tail-leaving x candidates as an increase-only
                // refinement over bx_new.  The wave-102 rejection was not
                // reproduced: measured dense tail costs match the model (qwen17
                // tail1/tail2/tail4 = 1.5/2.2/3.0 ms vs 1.76/1.94/2.99, qwen4
                // 2.7/-/5.2 vs 2.90/-/5.71, llama 2.7/-/5.2 vs 2.89/-/5.69), the
                // 0.130 contention term is conservative (measured 0.06-0.12) and
                // the A100 tail only covers rem 1/2/4, so x that turns a rem
                // 3/5/6/7 into a tail also drops a full wave.  Forced-x A/B at 13
                // (model, N, x) points: 12 wins, 1 neutral; decreases rejected
                // (qwen17 n21 x 5->3 measured 434 -> 444 ms).  Gains: qwen17
                // N=176 318->266 (-16.5 pct), qwen4 N=176 780->646 (-17.2 pct),
                // llama N=176 597->498 (-16.7 pct), qwen25 N=352 926->853
                // (-7.9 pct), qwen17 N=1024 1244->1213 (-2.5 pct), qwen4 N=1024
                // 3155->3068 (-2.7 pct).
                if (bx_new < xcap && (int)nblk > bx_new + 1) {
                    const int xtop = ((int)nblk - 1 < xcap) ? (int)nblk - 1 : xcap;
                    double best_t = 1e30;
                    int bx_t = 0;
                    for (int x = bx_new + 1; x <= xtop; ++x) {
                        const double w = xcost(x, XFn, XPcn);
                        if (w < best_t - 1e-9) { best_t = w; bx_t = x; }
                    }
                    const double wcur = (bx_new == 0) ? base : xcost(bx_new, XFn, XPcn);
                    if (bx_t > bx_new && best_t < base - 0.30 &&
                        wcur - best_t >= 0.25) bx_new = bx_t;
                }
                // wave 134: the whole-wave pick can be beaten by a smaller x
                // (the tail loop only searches upward; qwen17 nblk=11 1->2
                // measured 265.0 -> 256.9 ms, qwen25 nblk=11 3->2).  Same 0.25
                // gain guard against the current pick.
                if (bx_new >= 2) {
                    double best_d = 1e30;
                    int bx_d = 0;
                    for (int x = 1; x < bx_new; ++x) {
                        const double w = xcost(x, XFn, XPcn);
                        if (w < best_d - 1e-9) { best_d = w; bx_d = x; }
                    }
                    const double wcur = xcost(bx_new, XFn, XPcn);
                    if (bx_d >= 1 && wcur - best_d >= 0.25) bx_new = bx_d;
                }
                // wave 135: measured no-job tail costs (wave-134 tailprobe) as a
                // refinement candidate.  The analytic 0.25*A+0.6 / 0.6*A+0.2
                // tails overprice llama's tail4 (5.69 vs the measured 5.55),
                // which kept the tail scan from enabling the measured win at
                // llama nblk 24/32 (forced x=4 vs auto x=0, 3 reps in-process
                // alternating: N=384 ffn 26.83 vs 27.08, N=512 34.63 vs 36.04
                // ms/layer, total -6.9 / -40.0 ms).  The measured-tail pick
                // replaces the current pick only when it wins >= 0.30 ms/layer
                // on the measured tails AND the analytic model also prefers it
                // by >= 0.15; both hold only for llama nblk 24/32, every other
                // pick (all anchors) is unchanged.
                {
                    double mtf1, mtf2, mtf4;
                    if (qknorm && hid >= 2560) { mtf1 = 2.82; mtf2 = 4.72; mtf4 = 5.32; }
                    else if (qknorm) { mtf1 = 1.75; mtf2 = 2.55; mtf4 = 3.15; }
                    else if (hid >= 3072) { mtf1 = 2.95; mtf2 = 4.85; mtf4 = 5.55; }
                    else { mtf1 = 2.62; mtf2 = 4.22; mtf4 = 4.92; }
                    const double mtf[8] = {0, mtf1, mtf2, 0, mtf4, 0, 0, 0};
                    auto acost_m = [&](int nb, double wave, const double *t) {
                        const int r = nb & 7;
                        if (g_blk < 0 && g_tail && st2 && nb >= 9 &&
                            (r == 1 || r == 2 || r == 4))
                            return (double)(nb / 8) * wave + t[r];
                        return (double)((nb + 7) / 8) * wave;
                    };
                    auto mcost = [&](int x) {
                        if (x == 0)
                            return acost_m((int)nblk, A, mtf) +
                                   (qkv_ok ? acost_m((int)nblk, Aq, tq) : 0.0);
                        const int nr = (int)nblk - x;
                        const double jf = XFn + (double)x * XPcn + (double)(x - 1) * XPt;
                        const double jq = XQF + (double)x * XQPc + (double)(x - 1) * XQPt;
                        const double wf = std::max(acost_m(nr, A, mtf) + 0.130 * jf, jf) +
                                          0.0131 * x;
                        const double wq = qkv_ok
                            ? std::max(acost_m((int)nblk - x, Aq, tq) + 0.100 * jq, jq) : 0.0;
                        return wf + wq;
                    };
                    double best_m = mcost(0);
                    int bx_m = 0;
                    for (int x = 1; x < nblk && x <= xcap; ++x) {
                        const double w = mcost(x);
                        if (w < best_m - 1e-9) { best_m = w; bx_m = x; }
                    }
                    if (bx_m != bx_new) {
                        const double wm_cur = mcost(bx_new);
                        const double wa_cur = (bx_new == 0) ? base : xcost(bx_new, XFn, XPcn);
                        const double wa_new = (bx_m == 0) ? base : xcost(bx_m, XFn, XPcn);
                        if (wm_cur - best_m >= 0.30 && wa_cur - wa_new >= 0.15) bx_new = bx_m;
                    }
                }
                if (bx_new > 0) x100x = bx_new;
            }
            if (x100x < 0) x100x = 0;
            if (x100x > 24) x100x = 24;
        }
        int qkvx = 0;
        const size_t est_full = x100ffn::int8_bytes(hid, nh, nkv, ff, nl);
        const size_t cap = (size_t)g_x100_capmb * 1024 * 1024;
        if (x100x > 0) {
            if (cap && est_full > cap) {
                if (!g_x100_denied)
                    fprintf(stderr, "dense_prefill: x100 int8 weights %.0f MB over cap %d MB, A100 only\n",
                            (double)est_full / 1048576.0, g_x100_capmb);
                g_x100_denied = 1;
                x100x = 0;
            } else if (!x100ffn::ready() &&
                       memguard_mb() > 0 && mem_avail_mb() >= 0 &&
                       mem_avail_mb() < (long)(est_full / 1048576ULL) + memguard_mb()) {
                if (!g_x100_denied)
                    fprintf(stderr, "dense_prefill: x100 int8 weights %.0f MB, %ld MB RAM avail < blob + %ld MB guard, A100 only\n",
                            (double)est_full / 1048576.0, mem_avail_mb(), memguard_mb());
                g_x100_denied = 1;
                x100x = 0;
            } else if (!x100ffn::ready() &&
                       x100ffn::build_weights(a.wq, a.wk, a.wv, a.wo, a.wg, a.wu, a.wd,
                                              hid, nh, nkv, ff, nl) != 0) {
                if (!g_x100_denied)
                    fprintf(stderr, "dense_prefill: x100 weight build failed, A100 only\n");
                g_x100_denied = 1;
                x100x = 0;
            }
        }
        // wave 111: qkv offload covers the Qwen2 bias+rope layout too
        // (qwen25_3b / llama3b) and the offloaded block count xq is chosen
        // independently of the FFN x.  The X100 qkv job runs concurrently with
        // the A100 qkv kernel and the attention launch waits for it, so its
        // wall cost is max(A100 qkv(nblk - xq), X100 qkv job(xq)).  Forced
        // block counts (g_x100 > 0) keep qkv at the same x.
        // wave 123: qkv offload no longer requires FFN x100x > 0.  With the
        // FFN on the A100 it builds only the q/k/v int8 blob, gated by the
        // same full-blob cap.  (wave 141: cap raised to 7600 MB so the qwen8
        // 7.06 GB full blob is allowed; the MemAvailable guard is the gate.)
        if (blk && !col2 && (qknorm || bias) && g_qf16 && g_hfuse &&
            a.KC16 && a.VC16 && g_x100_qkv && st2 && g_x100 != 0 &&
            x100_align_ok && !g_x100_denied &&
            (x100x > 0 || (g_x100_qkvo && !(cap && est_full > cap)))) {
            const char * qkx = getenv("TL_PREFILL_X100_QKVX");
            const int qkforce = (qkx && atoi(qkx) > 0) ? atoi(qkx) : 0;
            if (qkforce > 0) {
                qkvx = std::min(qkforce, (int)nblk - 1);
            } else if (g_x100 > 0) {
                qkvx = x100x;
            } else {
                const int qw = nh * hd, kw = nkv * hd;
                const double Mq = ((double)qw * hid + 2.0 * kw * hid) / 1e6;
                const double Aq = 0.111 + 0.1095 * Mq;
                auto xpanel = [&](int K) {
                    int P = (K >= ff) ? 1 : ((K >= 2048) ? 32 : 16);
                    const double tb = (double)(K / 256) * 2080.0;
                    if (K < ff) {
                        const double budget = (3.0 * tb > 57344.0) ? 166400.0 : 532480.0;
                        const int pmax = (int)(budget / tb);
                        if (pmax >= 1 && P > pmax) P = pmax;
                    }
                    return 7.0 * (double)P * tb;
                };
                auto xthrash = [&](int Nm, int Km) {
                    return xpanel(Km) > 4.0e6 ? (double)Nm * Km * 1.016 / 1e6 / 15.0 : 0.0;
                };
                // wave 122: X100 qkv job cost refit after wave 119's f16
                // staging (K3 clean-window xq=4/8/12 scans at N=1024:
                // qwen17 2.43/4.18/5.96, qwen4 4.76/8.18/11.64, qwen25
                // 1.69/2.79/3.98, llama 5.05/8.87/12.92 ms/layer).  Measured
                // first-block cost 0.67/1.32/0.545/1.11 ms for qk-norm
                // hid<=2048 / qk-norm hid>=2560 / bias hid<=2048 / bias
                // hid>=3072, per-block rate 0.0526/0.0547/0.0546/0.0626*Mq,
                // A100 contention factor 0.06 (fits all four models within
                // 0.05-0.35 ms/layer).  The new model replaces the wave-111
                // pick only when it improves that pick's cost by >= 0.08
                // ms/layer (>= 0.25 when it raises x, where job-bound
                // surprises are costlier).
                double XQF, xrq;
                if (qknorm && hid >= 2560) { XQF = 1.32; xrq = 0.0547; }
                else if (qknorm) { XQF = 0.67; xrq = 0.0526; }
                else if (hid >= 3072) { XQF = 1.11; xrq = 0.0626; }
                else { XQF = 0.545; xrq = 0.0546; }
                const double XQPc = xrq * Mq;
                const double XQPt = xthrash(qw, hid) + xthrash(kw, hid) + xthrash(kw, hid);
                const double tq1 = 0.30 * Aq + 0.1, tq4 = 0.60 * Aq + 0.05;
                const double tq[8] = {0, tq1, 1.1 * tq1, 0, tq4, 0, 0, 0};
                auto acost = [&](int nb, double wave, const double * t) {
                    const int r = nb & 7;
                    if (g_blk < 0 && g_tail && st2 && nb >= 9 &&
                        (r == 1 || r == 2 || r == 4))
                        return (double)(nb / 8) * wave + t[r];
                    return (double)((nb + 7) / 8) * wave;
                };
                auto qcost = [&](int x, double xqf, double xqpc, double cont) {
                    if (x == 0) return acost((int)nblk, Aq, tq);
                    const double jq = xqf + (double)x * xqpc + (double)(x - 1) * XQPt;
                    return std::max(acost((int)nblk - x, Aq, tq) + cont * jq, jq);
                };
                const double base_q = acost((int)nblk, Aq, tq);
                double best_q = base_q;
                int bqx = 0;
                for (int x = 1; x < nblk && x <= xcap; ++x) {
                    const double wq = qcost(x, XQF, XQPc, 0.06);
                    if (wq < best_q - 1e-9) { best_q = wq; bqx = x; }
                }
                const double XQFo = Mq * 1.016 / 14.8, XQPco = 0.058 * Mq;
                double best_o = base_q;
                int bqo = 0;
                for (int x = 1; x < nblk && x <= xcap; ++x) {
                    const double wq = qcost(x, XQFo, XQPco, 0.100);
                    if (wq < best_o - 1e-9) { best_o = wq; bqo = x; }
                }
                const int old_qkvx = (base_q - best_o >= 0.30) ? bqo
                                   : ((qknorm && !bias) ? x100x : 0);
                // gain threshold 0.20 (was 0.30) picks up the small-N offloads
                // that measured 0.10-0.26 ms/layer on qwen25/qwen17.
                const int new_qkvx = (base_q - best_q >= 0.20) ? bqx : 0;
                const double qd = qcost(old_qkvx, XQF, XQPc, 0.06) -
                                  qcost(new_qkvx, XQF, XQPc, 0.06);
                if (new_qkvx == old_qkvx) qkvx = new_qkvx;
                else if (qd >= (new_qkvx > old_qkvx ? 0.25 : 0.08)) qkvx = new_qkvx;
                else qkvx = old_qkvx;
                // wave 129: dense qkv A100 cost model refit from a clean-window
                // forced-xq sweep (N=256..512, xq 0/1/2/4/6/8, 3 reps, independent
                // processes, xf auto).  Pure-A100 qkv phase (xq=0) gives per-wave
                // Aq and the column-split tail extras; measured Aq/t1/t2/t4:
                //   qwen17 1.018/0.359/0.514/0.721  (old 1.030/0.409/0.450/0.668)
                //   qwen25 0.666/0.257/0.345/0.446  (old 0.685/0.306/0.336/0.461)
                //   qwen4  1.830/0.629/0.856/1.134  (old 1.833/0.650/0.715/1.150)
                //   llama  1.788/0.595/0.813/1.083  (old 1.833/0.650/0.715/1.150)
                // The old model undercharged tail2 (t2=1.1*t1) and overcharged
                // rem2 picks; the X100 job fit (XQF/slope) matched the x=12 points
                // and is kept.  A 0.08 ms/layer offload overhead is added: the
                // sweep showed A100-bound x>0 points run that much over
                // max(A100, job).  The refit pick is taken only when it beats the
                // w122/w128 pick by >= 0.15 ms/layer when raising x (>= 0.08 when
                // lowering/off), and needs the same >= 0.10 base gain (measured
                // qwen17 N=384 x=4=0.097 ml/l vs x=0 was the only enabled arm).
                double Aq2, t1n, t2n, t4n;
                if (qknorm && hid >= 2560) { Aq2 = 1.830; t1n = 0.629; t2n = 0.856; t4n = 1.134; }
                else if (qknorm) { Aq2 = 1.018; t1n = 0.359; t2n = 0.514; t4n = 0.721; }
                else if (hid >= 3072) { Aq2 = 1.788; t1n = 0.595; t2n = 0.813; t4n = 1.083; }
                else { Aq2 = 0.666; t1n = 0.257; t2n = 0.345; t4n = 0.446; }
                const double tqn[8] = {0, t1n, t2n, 0, t4n, 0, 0, 0};
                auto acq2 = [&](int nb) {
                    const int r = nb & 7;
                    if (g_blk < 0 && g_tail && st2 && nb >= 9 &&
                        (r == 1 || r == 2 || r == 4))
                        return (double)(nb / 8) * Aq2 + tqn[r];
                    return (double)((nb + 7) / 8) * Aq2;
                };
                auto qcost2 = [&](int x) {
                    if (x == 0) return acq2((int)nblk);
                    const double jq = XQF + (double)x * XQPc + (double)(x - 1) * XQPt;
                    return std::max(acq2((int)nblk - x) + 0.06 * jq, jq) + 0.08;
                };
                double b2 = qcost2(0);
                int bx2 = 0;
                for (int x = 1; x < nblk && x <= xcap; ++x) {
                    const double w = qcost2(x);
                    if (w < b2 - 1e-9) { b2 = w; bx2 = x; }
                }
                if (qcost2(0) - b2 < 0.10) bx2 = 0;
                if (bx2 != qkvx) {
                    const double wc = qcost2(qkvx);
                    const double wn = (bx2 == 0) ? qcost2(0) : b2;
                    if (wc - wn >= 0.15) qkvx = bx2;
                }
            }
        }
        if (x100x == 0 && qkvx > 0) {
            const size_t estq = x100ffn::int8_bytes_qkv(hid, nh, nkv, nl);
            if (cap && estq > cap) {
                if (!g_x100_denied)
                    fprintf(stderr, "dense_prefill: x100 qkv int8 weights %.0f MB over cap %d MB, A100 only\n",
                            (double)estq / 1048576.0, g_x100_capmb);
                g_x100_denied = 1;
                qkvx = 0;
            } else if (!x100ffn::qkv_ready() &&
                       memguard_mb() > 0 && mem_avail_mb() >= 0 &&
                       mem_avail_mb() < (long)(estq / 1048576ULL) + memguard_mb()) {
                if (!g_x100_denied)
                    fprintf(stderr, "dense_prefill: x100 qkv int8 weights %.0f MB, %ld MB RAM avail < blob + %ld MB guard, A100 only\n",
                            (double)estq / 1048576.0, mem_avail_mb(), memguard_mb());
                g_x100_denied = 1;
                qkvx = 0;
            } else if (!x100ffn::qkv_ready() &&
                       x100ffn::build_weights_qkv(a.wq, a.wk, a.wv, hid, nh, nkv, ff, nl) != 0) {
                if (!g_x100_denied)
                    fprintf(stderr, "dense_prefill: x100 qkv weight build failed, A100 only\n");
                g_x100_denied = 1;
                qkvx = 0;
            }
        }
        const int qlim = qkvx > 0 ? nblk - qkvx : 0;
        if (qkvx > 0) {
            if (!qknorm && bias)
                x100ffn::start_qkv(l, xb, a.an[l], nblk - qkvx, nblk, n,
                                   nullptr, nullptr, a.cosT, a.sinT,
                                   g_qh, a.KC16, a.VC16, 16 * (nblk - qkvx), npad, a.maxT,
                                   g_kh, g_vh, 1, a.bq[l], a.bk[l], a.bv[l]);
            else
                x100ffn::start_qkv(l, xb, a.an[l], nblk - qkvx, nblk, n,
                                   a.qn[l], a.kn[l], a.cosT, a.sinT,
                                   g_qh, a.KC16, a.VC16, 16 * (nblk - qkvx), npad, a.maxT,
                                   g_kh, g_vh);
        }
        // wave 89/98: blocks left after the full 8-worker waves run with a column
        // split so the idle workers help (rem 1: cw4 one stream, rem 2: cw4 both
        // streams, rem 4: cw2 two blocks per stream).  The tail covers the A100
        // block range only: qkv runs on nblk unless X100 offloads it, ffn on nblk-x100x.
        auto tail_of = [&](int nb, int * tm, int * tb) {
            *tm = 0; *tb = 0;
            if (!(g_blk < 0 && g_tail && st2 && !col2 && blk && nb >= 9)) return;
            const int rem = nb & 7;
            if (rem == 1) { *tm = 1; *tb = nb - 1; }
            else if (rem == 2) { *tm = 2; *tb = nb - 2; }
            else if (rem == 4) { *tm = 4; *tb = nb - 4; }
        };
        int tail_mode = 0, tail_b0 = 0;
        int tail_mode_f = 0, tail_b0_f = 0;
        tail_of((int)(qkvx > 0 ? nblk - qkvx : nblk), &tail_mode, &tail_b0);
        tail_of((int)(x100x > 0 ? nblk - x100x : nblk), &tail_mode_f, &tail_b0_f);
        const int nw = (blk && st2) ? 8 : 4;
        auto fa = st->launch(spert::Grid{4u}, qkv_kernel, &a, xb, g_qh, g_kh, g_vh,
                             n, npad, l, 0, nw, blk, 0, col2, tail_mode, tail_b0, qlim);
        if (blk && st2) {
            auto fa2 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, xb, g_qh, g_kh, g_vh,
                                   n, npad, l, 4, 8, 1, 0, 0, tail_mode, tail_b0, qlim);
            if (!fa2.valid()) fprintf(stderr, "dense_prefill: qkv stream2 launch not admitted\n");
            fa.sync();
            fa2.sync();
        } else if (col2) {
            auto fa2 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, xb, g_qh, g_kh, g_vh,
                                   n, npad, l, 4, 4, 0, 1, 1, 0, 0, qlim);
            if (!fa2.valid()) fprintf(stderr, "dense_prefill col2: qkv stream2 launch not admitted\n");
            fa.sync();
            fa2.sync();
        } else {
            fa.sync();
        }
        if (tail_mode) {
            auto ft0 = st->launch(spert::Grid{4u}, qkv_kernel, &a, xb, g_qh, g_kh, g_vh,
                                  n, npad, l, 0, 4, 0, 0, 0, tail_mode, tail_b0, qlim);
            if (!ft0.valid()) fprintf(stderr, "dense_prefill tail: qkv stream0 launch not admitted\n");
            if (tail_mode == 2 || tail_mode == 4) {
                auto ft1 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, xb, g_qh, g_kh, g_vh,
                                       n, npad, l, 4, 4, 0, 1, 0, tail_mode, tail_b0, qlim);
                if (!ft1.valid()) fprintf(stderr, "dense_prefill tail: qkv stream1 launch not admitted\n");
                ft0.sync();
                ft1.sync();
            } else {
                ft0.sync();
            }
        }
        if (qkvx > 0) x100ffn::wait();   // X100 wrote pqh / g_kh / g_vh / KC16 / VC16 for its blocks
        clock_gettime(CLOCK_MONOTONIC, &tq1);
        g_qkv_ms += (tq1.tv_sec - tq0.tv_sec) * 1e3 + (tq1.tv_nsec - tq0.tv_nsec) * 1e-6;

        // B. blocked causal attention on the A100 cluster
        struct timespec ta0, ta1;
        clock_gettime(CLOCK_MONOTONIC, &ta0);
        int arc;
        int pre_a8 = 0;   // wave 114: attention wrote the X100 A8 blocks itself
        int x100_prestarted = 0;   // wave 133: X100 FFN job started during attention
        int handled = 0;
        // wave 116: the direct A8 epilogue only needs every q-head pair (2*HD =
        // 256 = BK) to fill exactly one o_proj K block, which holds whenever a
        // KV head has an even number of q heads paired from an even index:
        // nkvg = nh/nkv = 2 (qwen17), 4 (qwen4/qwen8), and qs slices of a whole
        // even head count (qwen25_3b nkvg=8, qs=4 -> 2 heads = one pair).  Odd
        // nkvg (llama 3) and odd slices (ds1b qs=2 -> 3 heads) stay fp32 O +
        // stage A.  attn_pair_e re-checks the per-pair alignment itself, so a
        // layout that cannot pair (N > 1024 TCM fallback) writes nothing and
        // pre_a8 stays 0.
        const int nkvg = nh / nkv;
        const int a8_ok = (g_x100_a8 && x100x > 0 && x100ffn::ready() && hd == 128 &&
                           x100ffn::BK == 2 * hd && (nkvg % 2) == 0 &&
                           attn_qs >= 1 && (nkvg % attn_qs) == 0 &&
                           ((nkvg / attn_qs) % 2) == 0) ? 1 : 0;
        if (g_oa16) tl_prefill_attn_set_a16(g_oa16_buf, n);
        if (x100x > 0) tl_prefill_attn_set_owrite(16 * (nblk - x100x));
        if (a8_ok)
            tl_prefill_attn_set_a8(x100ffn::a8_base(), (long)x100ffn::a8_stride(),
                                   (nh * hd) / x100ffn::BK, x100ffn::BK, x100ffn::BLK_BYTES,
                                   16 * (nblk - x100x), n);
        // wave 38: with one task per KV head (qs == 1) the two 4-core streams still
        // apply - one KV head per worker, the same split tl_prefill_attn_smt2 uses
        // in the 0.6B engine (wave 18). The single-stream call here halved the
        // dense attention throughput on every NKV=8 graph.
        if (g_overlap && x100x > 0 && x100ffn::ready() && blk && !col2 && st2) {
            // wave 133: port of the wave-127 overlap to the dense engine.  The
            // X100 FFN job only needs the last x100x token blocks (qblocks
            // qb_first..nqb-1); launch attention without blocking, poll the
            // kernel per-slot qblock completion bits and start the X100 job
            // as soon as those qblocks are done, so it overlaps the rest of the
            // attention launch.  Same kernels and bytes, bitwise identical.
            const int qb_first = (16 * (nblk - x100x)) / 64;
            const int nqb_att = npad / 64;
            const int want = nkv * attn_qs;
            if (qb_first < nqb_att) {
                tl_prefill_attn_prog_reset();
                int lrc;
                if (attn_qs > 1)
                    lrc = tl_prefill_attn_smt2_qs_bs_async(st, st2, g_qh, g_kh, g_vh, g_pa, npad,
                                                           nh, nh / nkv, (long)nh * hd, (long)hd,
                                                           attn_qs, 1);
                else
                    lrc = tl_prefill_attn_smt2_hs_async(st, st2, g_qh, g_kh, g_vh, g_pa, npad,
                                                        nh, nh / nkv, (long)nh * hd, (long)hd,
                                                        (long)npad * hd, (long)npad * hd);
                if (lrc == 0) {
                    const double t_ov0 = now_ms();
                    int all_done = 0;
                    for (;;) {
                        all_done = 1;
                        for (int qb = qb_first; qb < nqb_att; qb++) {
                            if (tl_prefill_attn_prog_count(qb) < want) { all_done = 0; break; }
                        }
                        if (all_done || now_ms() - t_ov0 > 20000.0) break;
                        struct timespec ts_ov;
                        ts_ov.tv_sec = 0; ts_ov.tv_nsec = 50000;
                        nanosleep(&ts_ov, nullptr);
                    }
                    g_ovwait_ms += now_ms() - t_ov0;
                    if (all_done) {
                        const int ppre = (a8_ok && tl_prefill_attn_a8_written() > 0) ? 1 : 0;
                        x100ffn::start(l, g_pa, a.fn[l], xb, nblk - x100x, nblk, n, ppre);
                        x100_prestarted = 1;
                    }
                    tl_prefill_attn_smt2_hs_join();
                    tl_prefill_attn_prog_off();
                    arc = 0;
                    handled = 1;
                } else {
                    tl_prefill_attn_prog_off();
                }
            }
        }
        if (!handled) {
        if (attn_qs > 1 && st2)
            arc = tl_prefill_attn_smt2_qs(st, st2, g_qh, g_kh, g_vh, g_pa, npad, nh, nh / nkv,
                                          (long)nh * hd, (long)hd, attn_qs);
        else if (attn_qs > 1)
            arc = tl_prefill_attn_smt_qs(st, g_qh, g_kh, g_vh, g_pa, npad, nh, nh / nkv,
                                         (long)nh * hd, (long)hd, attn_qs);
        else if (st2)
            arc = tl_prefill_attn_smt2(st, st2, g_qh, g_kh, g_vh, g_pa, npad, nh, nh / nkv,
                                       (long)nh * hd, (long)hd);
        else
            arc = tl_prefill_attn_smt(st, g_qh, g_kh, g_vh, g_pa, npad, nh, nh / nkv,
                                      (long)nh * hd, (long)hd);
        }
        if (a8_ok) {
            pre_a8 = (arc == 0 && tl_prefill_attn_a8_written() > 0) ? 1 : 0;
            tl_prefill_attn_set_a8(nullptr, 0, 0, 0, 0, -1, 0);
        }
        tl_prefill_attn_set_a16(nullptr, 0);
        if (x100x > 0) tl_prefill_attn_set_owrite(-1);
        if (arc != 0) {
            fprintf(stderr, "dense_prefill: smt attention rc=%d\n", arc);
            return -3;
        }
        uint8_t * oa16p = (g_oa16 && arc == 0) ? g_oa16_buf : nullptr;
        clock_gettime(CLOCK_MONOTONIC, &ta1);
        g_attn_ms += (ta1.tv_sec - ta0.tv_sec) * 1e3 + (ta1.tv_nsec - ta0.tv_nsec) * 1e-6;

        // C. o_proj + residual + FFN for all tokens; lm_head on the last layer
        struct timespec tf0, tf1;
        clock_gettime(CLOCK_MONOTONIC, &tf0);
        auto ffn_kernel = [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
                             float * xb, float * pa, int n, int l, int wbase, int nw, int blk,
                             int sid, int col2, int tail_mode, int tail_b0, uint8_t * oa16,
                             int x100_lim) {
            const uint32_t pid = ctx->program_id(0);
            const uint32_t wid = (uint32_t)wbase + pid;
            const bool tail = tail_mode > 0;
            const int cw = blk ? 1 : (tail ? (tail_mode == 4 ? 2 : 4) : 4);
            const int grp = (int)pid / cw;
            const int sub = (int)pid % cw;
            const int si = blk ? (int)wid
                               : ((tail && tail_mode == 4) ? (int)sid * 2 + grp : (int)sid);
            const int hid = a->hid, nh = a->nh, hd = a->hd, ff = a->ff, vocab = a->vocab;
            const size_t a_row16 = a_row * 16;
            uint8_t * qai = qa + (size_t)wid * a_row16;
            auto gemv_slice1 = [&](const void * w, const float * xs, float * y, int N, int K) {
                int per = (N + 3) / 4, n0 = (int)pid * per, n1 = std::min(N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, y + n0, 1,
                                                         (size_t)(n1 - n0), K / 32, N);
            };
            auto gemm16_slice = [&](const void * w, const uint8_t * a16, float * y, int N, int K) {
                int per = blk ? N : (N + cw - 1) / cw;
                int n0 = blk ? 0 : sub * per;
                int n1 = std::min(N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                m16_gemm_x(a16, b, y + n0, (size_t)(n1 - n0), K / 32, N, g_xor_on());
            };
            auto gemm16_slice16 = [&](const void * w, const uint8_t * a16, _Float16 * y, int N, int K) {
                int per = blk ? N : (N + cw - 1) / cw;
                int n0 = blk ? 0 : sub * per;
                int n1 = std::min(N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                m16_gemm_x16(a16, b, y + n0, (size_t)(n1 - n0), K / 32, N, g_xor_on());
            };
            const bool of16 = blk && g_of16;
            const int per_o = blk ? hid : (hid + cw - 1) / cw, o0 = blk ? 0 : sub * per_o;
            const int o1 = blk ? hid : std::min(hid, o0 + per_o);
            const int per_f = blk ? ff : (ff + cw - 1) / cw, f0 = blk ? 0 : sub * per_f;
            const int f1 = blk ? ff : std::min(ff, f0 + per_f);
            const size_t ff_in_a16 = (size_t)(hid / 128) * 2304;
            const size_t ff_out_a16 = (size_t)(ff / 128) * 2304;
            auto sb82 = ctx->shared_buffer();
            const bool fuse_ffn = blk && g_ffnfuse && (ff % 128 == 0) && (hid % 128 == 0) &&
                                  sb82.data && sb82.size >= ff_in_a16 + ff_out_a16 + 16384 + 128;
            // wave 86: f32 C chunk in TCM for the o_proj/down GEMM epilogue fusion.
            // The chunk (16 x 512 f32 = 32768 B) sits at the tail of the shared
            // buffer, above every live FFN layout (input + output A16 + scratch).
            const size_t res_tcm_bytes = (size_t)16 * 512 * sizeof(float);
            const size_t res_tcm_off = sb82.data && sb82.size > res_tcm_bytes
                ? ((sb82.size - res_tcm_bytes) & ~(size_t)63) : 0;
            const size_t ffn_tcm_need = ff_in_a16 + ff_out_a16 + 16384 + 128;
            const bool tcm_res = blk && sb82.data && res_tcm_off >= ffn_tcm_need;
            float * tcm_c = tcm_res ? (float *)((uint8_t *)sb82.data + res_tcm_off) : nullptr;
            const int ilim = (blk && tail) ? 16 * tail_b0
                             : ((blk && x100_lim > 0) ? 16 * x100_lim : n);
            const int itail = tail ? (tail_mode == 4 ? tail_b0 + (int)sid * 2 + grp
                                                      : tail_b0 + (int)sid) : 0;
            const int istep = blk ? 16 * nw : (tail ? (1 << 20) : (col2 ? 32 : 16));
            for (int i0 = blk ? 16 * (int)wid : (tail ? 16 * itail : 16 * sid); i0 < ilim;
                 i0 += istep) {
                const int m = std::min(16, n - i0);
                if (blk && g_ffnsync && (((ilim + 15) / 16) % nw) == 0) ctx->sync();
                if (oa16) {
                    uint8_t *a16 = pick_a16(ctx, wid, (size_t)(ff / 128) * 2304);
                    const uint8_t *src = oa16 + (size_t)(i0 / 16) * nh * 2304;
                    const size_t nb = (size_t)nh * 2304;
                    for (size_t off = 0; off < nb; off += 1024) {
                        size_t cvl = __riscv_vsetvl_e8m8(std::min<size_t>(1024, nb - off));
                        __riscv_vse8_v_u8m8(a16 + off, __riscv_vle8_v_u8m8(src + off, cvl), cvl);
                    }
                } else if (m == 16) {
                    quantize_pack16(pa + (size_t)i0 * (nh * hd), nh * hd, nullptr,
                                    pick_a16(ctx, wid, (size_t)(ff / 128) * 2304));
                } else {
                    float * at = g_at4 + (size_t)si * 16 * nh * hd;
                    for (int mi = 0; mi < 16; ++mi) {
                        if (mi < m) memcpy(at + (size_t)mi * (nh * hd),
                                           pa + (size_t)(i0 + mi) * (nh * hd), nh * hd * sizeof(float));
                        else memset(at + (size_t)mi * (nh * hd), 0, nh * hd * sizeof(float));
                    }
                    quantize_pack16(at, nh * hd, nullptr, pick_a16(ctx, wid, (size_t)(ff / 128) * 2304));
                }
                float * o4 = g_o4 + (size_t)si * 16 * hid;
                float * d4 = g_d4 + (size_t)si * 16 * hid;
                _Float16 * o16 = g_o16 + (size_t)si * 16 * hid;
                _Float16 * d16 = g_d16 + (size_t)si * 16 * hid;
                double t0 = now_ms();
                uint8_t * a16 = pick_a16(ctx, wid, (size_t)(ff / 128) * 2304);
                bool o_res_done = false;
                if (tcm_res) {
                    m16_gemm_x_res(a16, (const uint8_t *)Bp(a->wo[l], l, 3),
                                   xb + (size_t)i0 * hid, m, hid, nh * hd,
                                   tcm_c, 512, g_xor_on(), of16);
                    o_res_done = true;
                } else if (of16)
                    gemm16_slice16(Bp(a->wo[l], l, 3), a16, o16, hid, nh * hd);
                else
                    gemm16_slice(Bp(a->wo[l], l, 3), a16, o4, hid, nh * hd);
                double t1 = now_ms();
                if (wid == 0) g_fb[0] += t1 - t0;
                if (!blk) ctx->sync();
                t0 = now_ms();
                if (!o_res_done) {
                    if (of16)
                        for (int mi = 0; mi < m; ++mi)
                            residual_add_f16_v(xb + (size_t)(i0 + mi) * hid, o16 + (size_t)mi * hid, hid);
                    else
                        for (int mi = 0; mi < m; ++mi)
                            for (int j = o0; j < o1; ++j)
                                xb[(size_t)(i0 + mi) * hid + j] += o4[(size_t)mi * hid + j];
                }
                t1 = now_ms();
                if (wid == 0) g_fb[1] += t1 - t0;
                if (!blk) ctx->sync();
                t0 = now_ms();
                if (g_nq) {
                    norm_qpack16(xb + (size_t)i0 * hid, a->fn[l], m, hid,
                                 pick_a16(ctx, wid, (size_t)(ff / 128) * 2304));
                } else {
                    for (int mi = 0; mi < 16; ++mi) {
                        float * xr = g_xs + ((size_t)si * 16 + mi) * hid;
                        if (mi < m) rmsnorm_v(xb + (size_t)(i0 + mi) * hid, a->fn[l], xr, hid, 1e-6f);
                        else memset(xr, 0, hid * sizeof(float));
                    }
                    quantize_pack16(g_xs + (size_t)si * 16 * hid, hid, nullptr,
                                    pick_a16(ctx, wid, (size_t)(ff / 128) * 2304));
                }
                t1 = now_ms();
                if (wid == 0) g_fb[2] += t1 - t0;
                t0 = now_ms();
                uint8_t * a16p;
                if (fuse_ffn) {
                    uint8_t * a16in = (uint8_t *)sb82.data;
                    uint8_t * ao = (uint8_t *)(((uintptr_t)(a16in + ff_in_a16) + 63) & ~(uintptr_t)63);
                    uint8_t * scr = (uint8_t *)(((uintptr_t)(ao + ff_out_a16) + 63) & ~(uintptr_t)63);
                    m16_ffn_silu_w82(a16in, (const uint8_t *)Bp(a->wg[l], l, 4),
                                     (const uint8_t *)Bp(a->wu[l], l, 5), ao, scr,
                                     ff, hid / 32, g_xor_on());
                    t1 = now_ms();
                    if (wid == 0) g_fb[3] += t1 - t0;
                    a16p = ao;
                } else {
                    a16p = pick_a16(ctx, wid, (size_t)(ff / 128) * 2304);
                    float * g4 = g_g4 + (size_t)si * 16 * ff;
                    float * u4 = g_u4 + (size_t)si * 16 * ff;
                    gemm16_slice(Bp(a->wg[l], l, 4), a16p, g4, ff, hid);
                    gemm16_slice(Bp(a->wu[l], l, 5), a16p, u4, ff, hid);
                    t1 = now_ms();
                    if (wid == 0) g_fb[3] += t1 - t0;
                    t0 = now_ms();
                    if (!blk) ctx->sync();
                    t1 = now_ms();
                    if (wid == 0) g_fb[6] += t1 - t0;
                    t0 = now_ms();
                    const bool silu80 = blk && g_silu80 && (ff % 128 == 0);
                    if (silu80) {
                        silu_qpack16_f32_w80(g4, u4, ff, a16p, g_silu_sc[si]);
                    } else {
                        for (int mi = 0; mi < m; ++mi)
                            silu_mul_v(g4 + (size_t)mi * ff + f0, u4 + (size_t)mi * ff + f0, f1 - f0);
                    }
                    t1 = now_ms();
                    if (wid == 0) g_fb[4] += t1 - t0;
                    t0 = now_ms();
                    if (!blk) ctx->sync();
                    t1 = now_ms();
                    if (wid == 0) g_fb[6] += t1 - t0;
                    t0 = now_ms();
                    if (!silu80) quantize_pack16(g4, ff, nullptr, a16p);
                }
                t0 = now_ms();
                if (tcm_res) {
                    m16_gemm_x_res(a16p, (const uint8_t *)Bp(a->wd[l], l, 6),
                                   xb + (size_t)i0 * hid, m, hid, ff,
                                   tcm_c, 512, g_xor_on(), of16);
                } else if (of16)
                    gemm16_slice16(Bp(a->wd[l], l, 6), a16p, d16, hid, ff);
                else
                    gemm16_slice(Bp(a->wd[l], l, 6), a16p, d4, hid, ff);
                t1 = now_ms();
                if (wid == 0) g_fb[5] += t1 - t0;
                if (!blk) ctx->sync();
                t0 = now_ms();
                if (!tcm_res) {
                    if (of16)
                        for (int mi = 0; mi < m; ++mi)
                            residual_add_f16_v(xb + (size_t)(i0 + mi) * hid, d16 + (size_t)mi * hid, hid);
                    else
                        for (int mi = 0; mi < m; ++mi)
                            for (int j = o0; j < o1; ++j)
                                xb[(size_t)(i0 + mi) * hid + j] += d4[(size_t)mi * hid + j];
                }
                t1 = now_ms();
                if (wid == 0) g_fb[1] += t1 - t0;
                if (!blk) ctx->sync();
            }
            if (l == a->nl - 1 && !blk && !tail && (!col2 || (((n - 1) / 16) & 1) == sid)) {
                const float * xl = xb + (size_t)(n - 1) * hid;
                rmsnorm(xl, a->nf, g_xn + wid * hid, hid, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn + wid * hid, hid, qai);
                gemv_slice1(a->lm, g_xn + wid * hid, a->logits, vocab, hid);
                ctx->sync();
                if (pid == 0) {
                    int best = 0;
                    float bv = a->logits[0];
                    for (int i = 1; i < vocab; ++i) if (a->logits[i] > bv) { bv = a->logits[i]; best = i; }
                    a->logits[vocab] = (float)best;
                }
            }
        };
        int x100_lim = 0;
        if (x100x > 0 && x100ffn::ready()) {
            x100_lim = nblk - x100x;
            if (!x100_prestarted)
                x100ffn::start(l, g_pa, a.fn[l], xb, nblk - x100x, nblk, n, pre_a8);
        } else if (x100x > 0) {
            x100x = 0; tail_mode_f = 0; tail_b0_f = 0;
        }
        auto fc = st->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 0, nw, blk, 0, col2, tail_mode_f, tail_b0_f, oa16p, x100_lim);
        if (blk && st2) {
            auto fc2 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 8, 1, 0, 0, tail_mode_f, tail_b0_f, oa16p, x100_lim);
            if (!fc2.valid()) fprintf(stderr, "dense_prefill: ffn stream2 launch not admitted\n");
            fc.sync();
            fc2.sync();
        } else if (col2) {
            auto fc2 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 4, 0, 1, 1, 0, 0, oa16p, x100_lim);
            if (!fc2.valid()) fprintf(stderr, "dense_prefill col2: ffn stream2 launch not admitted\n");
            fc.sync();
            fc2.sync();
        } else {
            fc.sync();
        }
        if (tail_mode_f) {
            auto ft0 = st->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 0, 4, 0, 0, 0, tail_mode_f, tail_b0_f, oa16p, x100_lim);
            if (!ft0.valid()) fprintf(stderr, "dense_prefill tail: ffn stream0 launch not admitted\n");
            if (tail_mode_f == 2 || tail_mode_f == 4) {
                auto ft1 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 4, 0, 1, 0, tail_mode_f, tail_b0_f, oa16p, x100_lim);
                if (!ft1.valid()) fprintf(stderr, "dense_prefill tail: ffn stream1 launch not admitted\n");
                ft0.sync();
                ft1.sync();
            } else {
                ft0.sync();
            }
        }
        double xcal_b = 0.0; long xcal_k = 0;
        if (x100x > 0 && g_x100 < 0) { xcal_b = x100ffn::busy_ms(); xcal_k = x100ffn::blocks(); }
        if (x100x > 0) x100ffn::wait();
        if (x100x > 0 && g_x100 < 0 && g_xcal_force == 0 && g_xcal_xpcn > 0.0) {
            const double db = x100ffn::busy_ms() - xcal_b;
            const double dk = (double)(x100ffn::blocks() - xcal_k);
            double jpred = g_xcal_xfn + dk * g_xcal_xpcn + (dk - 1.0) * g_xcal_xpt;
            // wave 142: qwen8 normal-state job cost grows past N=1024 (clean q8x/q8s
            // arms at x=12: xbusy 147-157 ms at N=1024, 170-183 ms at N=1280/1536),
            // which pushed the gate ratio to 1.25-1.39 and mislabelled normal as slow.
            // Add the measured N term so normal stays near 1.0 while a real slow
            // state (1.45x) still reads >= 1.35.
            if (hid >= 4096 && nblk > 64) jpred += (double)(nblk - 64);

            if (dk > 0.5 && db > 0.0 && jpred > 0.5) {
                const double ratio = db / jpred;
                if (ratio <= 1.20) {
                    g_xcal_bad = 0;
                    if (++g_xcal_ok >= 2 && g_xcal_mode != 1) {
                        g_xcal_mode = 1;
                        fprintf(stderr, "dense_prefill: X100 state normal (ratio %.2f), xcap %d\n", ratio, (hid >= 4096) ? 12 : 24);
                    }
                } else if (ratio >= 1.35) {
                    g_xcal_ok = 0;
                    if (++g_xcal_bad >= 2 && g_xcal_mode != 2) {
                        g_xcal_mode = 2;
                        fprintf(stderr, "dense_prefill: X100 state slow (ratio %.2f), xcap %d\n", ratio, (hid >= 4096) ? ((nblk <= 88) ? 0 : 12) : 12);
                    }
                } else {
                    g_xcal_ok = 0; g_xcal_bad = 0;
                }
            }
        }
        if ((blk || tail_mode || tail_mode_f) && l == nl - 1) {
            auto fh = st->launch(
                spert::Grid{4u},
                [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row, float * xb, int n) {
                    const uint32_t wid = ctx->program_id(0);
                    const int hid = a->hid, vocab = a->vocab;
                    uint8_t * qai = qa + (size_t)wid * a_row * 16;
                    const float * xl = xb + (size_t)(n - 1) * hid;
                    rmsnorm(xl, a->nf, g_xn + wid * hid, hid, 1e-6f);
                    spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn + wid * hid, hid, qai);
                    const int per = (vocab + 3) / 4, n0 = (int)wid * per;
                    const int n1 = std::min(vocab, n0 + per);
                    const size_t g = (size_t)(hid / 32) * 576;
                    const uint8_t * b = (const uint8_t *)a->lm + (size_t)(n0 / 32) * g;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, a->logits + n0, 1,
                                                             (size_t)(n1 - n0), hid / 32, vocab);
                    ctx->sync();
                    if (wid == 0) {
                        int best = 0;
                        float bv = a->logits[0];
                        for (int i = 1; i < vocab; ++i) if (a->logits[i] > bv) { bv = a->logits[i]; best = i; }
                        a->logits[vocab] = (float)best;
                    }
                },
                &a, g_qa, a_row, xb, n);
            if (!fh.valid()) fprintf(stderr, "dense_prefill: lm_head launch not admitted\n");
            fh.sync();
        }
        clock_gettime(CLOCK_MONOTONIC, &tf1);
        g_ffn_ms += (tf1.tv_sec - tf0.tv_sec) * 1e3 + (tf1.tv_nsec - tf0.tv_nsec) * 1e-6;
    }
    struct timespec tt1;
    clock_gettime(CLOCK_MONOTONIC, &tt1);
    g_total_ms = (tt1.tv_sec - tt0.tv_sec) * 1e3 + (tt1.tv_nsec - tt0.tv_nsec) * 1e-6;
    return 0;
}

extern "C" void * dense_prefill_stream2() { return (void *)dpf::get_stream2(); }
