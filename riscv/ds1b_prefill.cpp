// ds1b_prefill.cpp - blocked prefill for DeepSeek-R1-Distill-Qwen-1.5B (Qwen2 arch).
//
// A clone of qwen_graph.cpp's prefill entry (waves 2-19) with the Qwen2
// differences and the 1.5B dims:
//   - no qk-norm; the q/k/v F32 biases are added on the m16 GEMM output
//   - HID 1536, NH 12, NKV 2, FF 8960, VOCAB 151936 (model config)
//   - attention: tl_prefill_attn_smt2_qs (wave 22), the q heads of each KV
//     head split across workers (NKV=2 left two of the four slots idle)
//   - the main stream is shared with ds1b_graph_fwd, so prefill + decode in
//     one process still holds only two spert streams (main + attention second)
//
// Weight layout and the m16 GEMM are unchanged (ime2_repack_q4 576 B k-blocks).
// Row blocks are 16 tokens, block round-robin over 8 workers on two streams
// (wave 19); short prompts keep the 4-way column split on one stream.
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

extern "C" void * ds1b_stream();
extern "C" int ds1b_kv16_prepare(int maxT, void ** k, void ** v);   // fp16 KV mirror shared with the decode graph
extern "C" int tl_prefill_attn_smt(void * stream, const void * Q, const void * K, const void * V,
                                   float * O, int N, int NH, int nkvg, long orow, long ohead);
extern "C" int tl_prefill_attn_smt_qs(void * stream, const void * Q, const void * K, const void * V,
                                      float * O, int N, int NH, int nkvg, long orow, long ohead,
                                      int qs);
extern "C" int tl_prefill_attn_smt2_qs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                       float * O, int N, int NH, int nkvg, long orow, long ohead,
                                       int qs);
extern "C" int tl_prefill_attn_smt2_qs_bs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                          float * O, int N, int NH, int nkvg, long orow, long ohead,
                                          int qs, int qbs);
extern "C" int tl_prefill_attn_smt2_qs_bs_async(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                                float * O, int N, int NH, int nkvg, long orow, long ohead,
                                                int qs, int qbs);
extern "C" int tl_prefill_attn_smt2_hs_join();
extern "C" void tl_prefill_attn_prog_reset();
extern "C" void tl_prefill_attn_prog_off();
extern "C" int tl_prefill_attn_prog_count(int qb);

extern "C" void tl_prefill_attn_set_a16(void * a16, int nreal);
extern "C" void tl_prefill_attn_set_owrite(int tok0);

namespace dsp {
enum { NL = 28, HID = 1536, NH = 12, NKV = 2, HD = 128, FF = 8960, VOCAB = 151936 };
struct Args {
    const void * wq[NL], * wk[NL], * wv[NL], * wo[NL], * wg[NL], * wu[NL], * wd[NL];
    const float * bq[NL], * bk[NL], * bv[NL];
    const float * an[NL], * fn[NL];
    const float * nf, * cosT, * sinT;
    const void * lm;
    float * x, * KC, * VC, * logits;
    _Float16 * KC16, * VC16;   // wave 36: fp16 mirror also read by the decode graph
    int pos, maxT;
};

static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

#include "prefill_m16.h"

// wave 47: pre-XOR'd copy of the packed prefill weights (same 576 B k-block
// layout as ime2_repack_q4). The m16 GEMM inner loop drops its four vxor
// nibble-bias instructions; output is bitwise equal. Built once per process
// (one copy per weight tensor; TL_PREFILL_XOR=0 disables).
static uint8_t * g_xor_blob = nullptr;
static int g_xor_want = 1;
static int g_xor_built = 0;
static const uint8_t * g_xw[NL][7];
static const int g_wn[7] = {NH * HD, NKV * HD, NKV * HD, HID, FF, FF, HID};
static const int g_wk[7] = {HID, HID, HID, NH * HD, HID, HID, FF};
static inline bool g_xor_on() { return g_xor_want && g_xor_built; }
static inline const void * Bp(const void * orig, int l, int m) {
    return g_xor_on() ? (const void *)g_xw[l][m] : orig;
}
static int ensure_xor(const Args & a) {
    if (g_xor_built) return 0;
    size_t layer_bytes = 0;
    for (int m = 0; m < 7; ++m) layer_bytes += (size_t)g_wn[m] * g_wk[m] * 9 / 16;
    const size_t need = layer_bytes * NL;
    uint8_t * blob = (uint8_t *)aligned_alloc(64, need);
    if (!blob) return -1;
#pragma omp parallel for schedule(static)
    for (int l = 0; l < NL; ++l) {
        const void * p7[7] = {a.wq[l], a.wk[l], a.wv[l], a.wo[l], a.wg[l], a.wu[l], a.wd[l]};
        uint8_t * dst = blob + (size_t)l * layer_bytes;
        for (int m = 0; m < 7; ++m) {
            const size_t nblk = (size_t)(g_wn[m] / 32) * (g_wk[m] / 32);
            xor_copy_blocks(dst, (const uint8_t *)p7[m], nblk);
            g_xw[l][m] = dst;
            dst += nblk * 576;
        }
    }
    g_xor_blob = blob;
    g_xor_built = 1;
    return 0;
}


// 16-token staging, one private slot per worker (block round-robin)
alignas(64) static float g_xn[8][HID];
alignas(64) static float g_xs[8][16][HID];
alignas(64) static float g_q4[8][16 * NH * HD], g_k4[8][16 * NKV * HD], g_v4[8][16 * NKV * HD];
alignas(64) static float g_o4[8][16 * HID], g_d4[8][16 * HID];
alignas(64) static _Float16 g_o16[8][16 * HID], g_d16[8][16 * HID]; // wave 60: f16 o_proj/down staging
alignas(64) static float g_g4[8][16 * FF], g_u4[8][16 * FF];
alignas(64) static float g_at4[8][16 * NH * HD];
static uint8_t * g_qa = nullptr;
static size_t g_qa_bytes = 0;

static float * g_pa = nullptr;     // token-major attention output [npad][NH*HD]
static size_t g_pa_cap = 0;
static _Float16 * g_qh = nullptr;  // fp16 Q [NH][npad][HD]
static _Float16 * g_kh = nullptr;  // fp16 K [NKV][npad][HD]
static _Float16 * g_vh = nullptr;  // fp16 V [NKV][npad][HD]
static size_t g_qh_cap = 0, g_kvh_cap = 0;

static uint8_t * g_oa16_buf = nullptr;   // [npad/16][NH][2304] A16 groups from the attention epilogue
static size_t g_oa16_cap = 0;
static int g_oa16 = 1;                   // wave 53: attention epilogue writes A16 for o_proj (bitwise)

static int g_blk = -1;             // -1 auto, 0 column split, 1 block round-robin
static int g_col2 = 1;             // wave 52: two-stream column mode for 2..4 token blocks (bitwise)
static int g_tail = 1;             // wave 90: column-split tail for nblk%8 in {1,2,4} (block mode)
static int g_attn_qs = -1;         // -1 auto; >0 forces the worker split
static int g_attn_qs_used = 1;
static int g_attn_qbs = -1;        // wave 50: -1 auto, 0 off, >1 q-block pair split factor
static int g_attn_qbs_used = 1;
static int g_siluf = 0;            // wave 29: 1 = fused silu + A16 pack in block mode (measured neutral on 1.5B, slower on 7B; default off)
static int g_silu80 = 1;            // wave 80: fused row-major silu+quant+vpack (block mode, exp2/rec7 arithmetic)
static int g_ffnfuse = 1;            // wave 82: fused gate+up GEMM -> silu -> A16 pack in TCM (block mode, bitwise)
static int g_ffnsync = 1;            // wave 149: per-block stream sync in the block-mode FFN kernel (phase lock; ported from dense w148)
static int g_hfuse = 1;            // wave 51: 1 = single-pass bias+rope+f16 head stage (bitwise)
static int g_qf16 = 1;             // wave 58: 1 = per-head f16 QKV GEMM direct into head-major homes (block mode)
static int g_of16 = 1;             // wave 60: 1 = f16 o_proj/down staging (block mode, f16 GEMM epilogue + RVV residual add)
static int g_nq = 1;               // wave 67: fused rmsnorm + A16 pack for prefill norms (bitwise)
static int g_x100 = -1;            // wave 101: X100 host FFN helper blocks per layer (-1 auto, 0 off, >0 force)
static int g_x100_capmb = 4600;    // wave 101: int8 weight blob cap in MB (0 = unlimited)
static int g_x100_qkv = 1;         // wave 111: X100 qkv GEMM+head offload for the same x blocks
static int g_x100_denied = 0;      // one-shot guard for cap / build refusal
static int g_xcap = 24;            // wave 151: X100 FFN auto candidate cap (wave 150: 16); TL_PREFILL_XCAP=16 restores
static int g_overlap = 1;          // wave 127: start the X100 FFN job while attention still runs
// q workers per KV head: fill the slots, then reduce until nkvg divides.
static int pick_attn_qs(int workers, int nkvh, int nkvg) {
    int qs = nkvh > 0 ? workers / nkvh : 1;
    if (qs < 1) qs = 1;
    if (qs > nkvg) qs = nkvg;
    while (qs > 1 && nkvg % qs) qs--;
    return qs;
}
static double g_attn_ms = 0.0, g_total_ms = 0.0, g_qkv_ms = 0.0, g_ffn_ms = 0.0;
static double g_ovwait_ms = 0.0;
static double g_fb[8] = {0};       // FFN block phase split, worker 0
static double g_qb[8] = {0};       // qkv block phase split, worker 0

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

// Qwen2 q/k/v bias: GEMM output is [16][N] floats, rows >= m are not consumed.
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

// Qwen2 q/k/v bias: GEMM output is [16][N] floats, rows >= m are not consumed.
static inline void add_bias16(float * y, const float * b, int N, int m) {
    for (int r = 0; r < m; ++r) {
        float * yr = y + (size_t)r * N;
        int j = 0;
        while (j < N) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(N - j));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(yr + j, vl);
            vfloat32m4_t bv = __riscv_vle32_v_f32m4(b + j, vl);
            __riscv_vse32_v_f32m4(yr + j, __riscv_vfadd_vv_f32m4(v, bv, vl), vl);
            j += (int)vl;
        }
    }
}

}  // namespace dsp

extern "C" int ds1b_prefill_fwd(void * const * ptrs, float * xb, int n, int maxT) {
    using namespace dsp;
    x100ffn::MainCpuPin main_cpu_pin;   // wave 144: keep the prefill caller off the X100 worker cores
    if (n <= 0 || n > maxT) return -2;
    if (const char * e = getenv("TL_PREFILL_SILUF")) g_siluf = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_SILU80")) g_silu80 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_FFNFUSE")) g_ffnfuse = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_FFNSYNC")) g_ffnsync = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_ATTN_QBS")) g_attn_qbs = atoi(e);
    if (const char * e = getenv("TL_PREFILL_HFUSE")) g_hfuse = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_QF16")) g_qf16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_OF16")) g_of16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_COL2")) g_col2 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_TAIL")) g_tail = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_OA16")) g_oa16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_NQ")) g_nq = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100")) g_x100 = atoi(e);
    if (const char * e = getenv("TL_PREFILL_XCAP")) g_xcap = atoi(e);
    if (const char * e = getenv("TL_PREFILL_X100_CAPMB")) g_x100_capmb = atoi(e);
    if (const char * e = getenv("TL_PREFILL_X100_QKV")) g_x100_qkv = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_OVERLAP")) g_overlap = atoi(e) ? 1 : 0;
    const int npad = (n + 63) & ~63;
    if (npad > maxT) return -2;
    m16_init_consts();
    struct timespec tt0;
    clock_gettime(CLOCK_MONOTONIC, &tt0);
    Args a{};
    int pi = 0;
    for (int l = 0; l < NL; ++l) {
        a.wq[l] = ptrs[pi++]; a.wk[l] = ptrs[pi++]; a.wv[l] = ptrs[pi++];
        a.wo[l] = ptrs[pi++]; a.wg[l] = ptrs[pi++]; a.wu[l] = ptrs[pi++];
        a.wd[l] = ptrs[pi++];
        a.bq[l] = (const float *)ptrs[pi++];
        a.bk[l] = (const float *)ptrs[pi++];
        a.bv[l] = (const float *)ptrs[pi++];
        a.an[l] = (const float *)ptrs[pi++];
        a.fn[l] = (const float *)ptrs[pi++];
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
    a.KC16 = nullptr; a.VC16 = nullptr;
#ifndef TL_KV16_OFF
    if (ds1b_kv16_prepare(maxT, (void **)&a.KC16, (void **)&a.VC16) != 0) return -1;
#endif

    spert::Stream * st = (spert::Stream *)ds1b_stream();
    if (!st) return -1;
    if (const char * e = getenv("TL_PREFILL_XOR")) g_xor_want = atoi(e) ? 1 : 0;
    if (g_xor_want && ensure_xor(a) != 0 && !g_xor_built) {
        fprintf(stderr, "ds1b_prefill: pre-XOR weights unavailable, in-kernel XOR kept\n");
        g_xor_want = 0;
    }

    const size_t paneed = (size_t)npad * NH * HD;
    if (paneed > g_pa_cap) {
        free(g_pa);
        g_pa_cap = paneed;
        g_pa = (float *)aligned_alloc(64, paneed * sizeof(float));
    }
    const size_t oa16need = (size_t)(npad / 16) * NH * 2304;
    if (g_oa16 && oa16need > g_oa16_cap) {
        free(g_oa16_buf);
        g_oa16_cap = oa16need;
        g_oa16_buf = (uint8_t *)aligned_alloc(64, oa16need);
    }
    const size_t qneed = (size_t)NH * npad * HD, kvneed = (size_t)NKV * npad * HD;
    if (qneed > g_qh_cap) {
        free(g_qh);
        size_t qbytes = qneed * sizeof(_Float16);
        qbytes = (qbytes + 63) & ~(size_t)63;
        g_qh = (_Float16 *)aligned_alloc(64, qbytes);
        memset(g_qh, 0, qbytes);
        g_qh_cap = qneed;
    }
    if (kvneed > g_kvh_cap) {
        free(g_kh); free(g_vh);
        size_t kvbytes = kvneed * sizeof(_Float16);
        kvbytes = (kvbytes + 63) & ~(size_t)63;
        g_kh = (_Float16 *)aligned_alloc(64, kvbytes);
        g_vh = (_Float16 *)aligned_alloc(64, kvbytes);
        memset(g_kh, 0, kvbytes);
        memset(g_vh, 0, kvbytes);
        g_kvh_cap = kvneed;
    }
    if (npad > n) {
        for (int h = 0; h < NH; ++h)
            memset(g_qh + ((size_t)h * npad + n) * HD, 0,
                   (size_t)(npad - n) * HD * sizeof(_Float16));
        for (int h = 0; h < NKV; ++h) {
            memset(g_kh + ((size_t)h * npad + n) * HD, 0,
                   (size_t)(npad - n) * HD * sizeof(_Float16));
            memset(g_vh + ((size_t)h * npad + n) * HD, 0,
                   (size_t)(npad - n) * HD * sizeof(_Float16));
        }
    }
    const size_t a_row = (size_t)(FF / 32) * spacemit_kernels::q8_blk_size(32, true);
    if (a_row * 128 > g_qa_bytes) {
        free(g_qa);
        g_qa_bytes = a_row * 128;
        g_qa = (uint8_t *)aligned_alloc(64, g_qa_bytes);
    }
    g_attn_ms = 0.0; g_total_ms = 0.0; g_qkv_ms = 0.0; g_ffn_ms = 0.0;
    for (int i = 0; i < 8; ++i) { g_fb[i] = 0.0; g_qb[i] = 0.0; }
    spert::Stream * st2 = get_stream2();
    int attn_qs = pick_attn_qs(st2 ? 8 : 4, NKV, NH / NKV);
    if (g_attn_qs > 0) attn_qs = g_attn_qs;
    // wave 50: when the qs split leaves A100 slots idle (DS-1.5B: qs=3 -> 6 of
    // 8 tasks) split each q slice's q blocks in pairs instead: qs=2, qbs=2 -> 8
    // tasks, 3 q heads x half the q blocks each = 1.5 head-equivalents/worker.
    int attn_qbs = 1;
    if (g_attn_qbs > 1) {
        attn_qbs = g_attn_qbs;
        while (attn_qs > 1 && (NKV * attn_qs * attn_qbs > 8 || (NH / NKV) % attn_qs != 0))
            attn_qs--;
    } else if (g_attn_qbs < 0 && st2 && g_attn_qs <= 0 && (npad / 64) >= 4 &&
               NKV * attn_qs < 8 && (NH / NKV) % 2 == 0 && NKV * 2 * 2 <= 8) {
        attn_qs = 2;
        attn_qbs = 2;
    }
    if (attn_qbs > 1 && ((NH / NKV) % attn_qs != 0 || NKV * attn_qs * attn_qbs > 8 ||
                         (npad / 64) < 4 || !st2))
        attn_qbs = 1;
    g_attn_qs_used = attn_qs;
    g_attn_qbs_used = attn_qbs;

    for (int l = 0; l < NL; ++l) {
        // A. qkv, rope, KV append for all tokens
        struct timespec tq0, tq1;
        clock_gettime(CLOCK_MONOTONIC, &tq0);
        auto qkv_kernel = [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
                             float * xb, _Float16 * pqh, _Float16 * pkh, _Float16 * pvh,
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
            (void)qa; (void)a_row;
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
            // HD so the 16 token rows land contiguously in the head-major home.
            auto gemm16_head = [&](const void * w, int h, const uint8_t * a16, _Float16 * dst, int K) {
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(h * (HD / 32)) * g;
                m16_gemm_x16(a16, b, dst, HD, K / 32, HD, g_xor_on());
            };
            const int qf16 = (blk && g_qf16 && g_hfuse && a->KC16 && a->VC16) ? 1 : 0;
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
                    norm_qpack16(xb + (size_t)i0 * HID, a->an[l], m, HID,
                                 pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                } else {
                    for (int mi = 0; mi < 16; ++mi) {
                        if (mi < m) rmsnorm_v(xb + (size_t)(i0 + mi) * HID, a->an[l], g_xs[si][mi], HID, 1e-6f);
                        else memset(g_xs[si][mi], 0, HID * sizeof(float));
                    }
                    quantize_pack16(g_xs[si][0], HID, nullptr, pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                }
                double t1 = now_ms();
                if (wid == 0) g_qb[0] += t1 - t0;
                t0 = now_ms();
                uint8_t * a16 = pick_a16(ctx, wid, (size_t)(FF / 128) * 2304);
                if (qf16) {
                    for (int h = 0; h < NH; ++h)
                        gemm16_head(Bp(a->wq[l], l, 0), h, a16,
                                    pqh + ((size_t)h * npad + i0) * HD, HID);
                    for (int h = 0; h < NKV; ++h)
                        gemm16_head(Bp(a->wk[l], l, 1), h, a16,
                                    a->KC16 + (((size_t)l * NKV + h) * a->maxT + i0) * HD, HID);
                    for (int h = 0; h < NKV; ++h)
                        gemm16_head(Bp(a->wv[l], l, 2), h, a16,
                                    a->VC16 + (((size_t)l * NKV + h) * a->maxT + i0) * HD, HID);
                } else {
                    gemm16_slice(Bp(a->wq[l], l, 0), a16, g_q4[si], NH * HD, HID);
                    gemm16_slice(Bp(a->wk[l], l, 1), a16, g_k4[si], NKV * HD, HID);
                    gemm16_slice(Bp(a->wv[l], l, 2), a16, g_v4[si], NKV * HD, HID);
                }
                t1 = now_ms();
                if (wid == 0) g_qb[1] += t1 - t0;
                t0 = now_ms();
                if (!blk) ctx->sync();
                t1 = now_ms();
                if (wid == 0) g_qb[2] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    for (int h = 0; h < NH; ++h) {
                        _Float16 * qp = pqh + ((size_t)h * npad + i0) * HD;
                        bias_rope_head16_blk(qp, a->bq[l] + (size_t)h * HD, a->cosT, a->sinT,
                                             i0, m, HD, qp, nullptr);
                    }
                } else for (int h = blk ? 0 : sub; h < NH; h += blk ? 1 : cw) {
                    for (int mi = 0; mi < m; ++mi) {
                        const int i = i0 + mi;
                        float * qv = g_q4[si] + (size_t)mi * (NH * HD) + h * HD;
                        _Float16 * qo = pqh + ((size_t)h * npad + i) * HD;
                        if (g_hfuse) {
                            bias_rope_head(qv, a->bq[l] + (size_t)h * HD, a->cosT, a->sinT, i, HD, qo);
                        } else {
                            add_bias1(qv, a->bq[l] + (size_t)h * HD, HD);
                            rope_v(qv, HD, i, a->cosT, a->sinT);
                            f32_to_f16_v(qo, qv, HD);
                        }
                    }
                }
                t1 = now_ms();
                if (wid == 0) g_qb[3] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    for (int h = 0; h < NKV; ++h) {
                        for (int mi = 0; mi < m; ++mi) {
                            const int i = i0 + mi;
                            _Float16 * kc16 = a->KC16 + (((size_t)l * NKV + h) * a->maxT + i) * HD;
                            _Float16 * ko = pkh + ((size_t)h * npad + i) * HD;
                            bias_rope_head16(kc16, a->bk[l] + (size_t)h * HD, a->cosT, a->sinT, i, HD,
                                             ko, kc16);
                        }
                        _Float16 * vc16 = a->VC16 + (((size_t)l * NKV + h) * a->maxT + i0) * HD;
                        _Float16 * vo = pvh + ((size_t)h * npad + i0) * HD;
                        bias_head_f16_16_blk(vc16, a->bv[l] + (size_t)h * HD, m, HD, vo, vc16);
                    }
                } else for (int h = blk ? 0 : sub; h < NKV; h += blk ? 1 : cw) {
                    for (int mi = 0; mi < m; ++mi) {
                        const int i = i0 + mi;
                        float * kv = g_k4[si] + (size_t)mi * (NKV * HD) + h * HD;
                        float * vv = g_v4[si] + (size_t)mi * (NKV * HD) + h * HD;
                        _Float16 * ko = pkh + ((size_t)h * npad + i) * HD;
                        _Float16 * vo = pvh + ((size_t)h * npad + i) * HD;
#ifdef TL_KV16_OFF
                        if (g_hfuse) {
                            bias_rope_head(kv, a->bk[l] + (size_t)h * HD, a->cosT, a->sinT, i, HD,
                                           ko, nullptr, a->KC + (((size_t)l * NKV + h) * a->maxT + i) * HD);
                            bias_head_f16(vv, a->bv[l] + (size_t)h * HD, HD, vo, nullptr,
                                          a->VC + (((size_t)l * NKV + h) * a->maxT + i) * HD);
                        } else {
                            add_bias1(kv, a->bk[l] + (size_t)h * HD, HD);
                            add_bias1(vv, a->bv[l] + (size_t)h * HD, HD);
                            rope_v(kv, HD, i, a->cosT, a->sinT);
                            memcpy(a->KC + (((size_t)l * NKV + h) * a->maxT + i) * HD, kv, HD * sizeof(float));
                            memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + i) * HD, vv, HD * sizeof(float));
                            f32_to_f16_v(ko, kv, HD);
                            f32_to_f16_v(vo, vv, HD);
                        }
#else
                        _Float16 * kc16 = a->KC16 + (((size_t)l * NKV + h) * a->maxT + i) * HD;
                        _Float16 * vc16 = a->VC16 + (((size_t)l * NKV + h) * a->maxT + i) * HD;
                        if (g_hfuse) {
                            bias_rope_head(kv, a->bk[l] + (size_t)h * HD, a->cosT, a->sinT, i, HD, ko, kc16);
                            bias_head_f16(vv, a->bv[l] + (size_t)h * HD, HD, vo, vc16);
                        } else {
                            add_bias1(kv, a->bk[l] + (size_t)h * HD, HD);
                            add_bias1(vv, a->bv[l] + (size_t)h * HD, HD);
                            rope_v(kv, HD, i, a->cosT, a->sinT);
                            f32_to_f16_v(ko, kv, HD, kc16);
                            f32_to_f16_v(vo, vv, HD, vc16);
                        }
#endif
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
        // wave 90: blocks left after the full 8-worker waves run with a column
        // split so the idle workers help (rem 1: cw4 one stream, rem 2: cw4 both
        // streams, rem 4: cw2 two blocks per stream).  Full waves stay in block
        // mode with the qf16 / fused FFN fast paths.
        // wave 131: tail_of(nb) prices the wave-90 column-split tail for a
        // block count nb.  The qkv and FFN tails are derived from their own
        // remaining block counts (nblk - qkvx / nblk - x100x) so the FFN
        // selector can leave a tail on A100 (tail-leaving x) while qkv keeps
        // its tail when qkvx == 0.
        auto tail_of = [&](int nb, int * tm, int * tb) {
            *tm = 0; *tb = 0;
            if (g_blk < 0 && g_tail && st2 && !col2 && blk && nb >= 9) {
                const int rem = nb & 7;
                if (rem == 1) { *tm = 1; *tb = nb - 1; }
                else if (rem == 2) { *tm = 2; *tb = nb - 2; }
                else if (rem == 4) { *tm = 4; *tb = nb - 4; }
            }
        };
        // wave 101: X100 host FFN helper (ported from qwen06 waves 95-98 and
        // dense_prefill wave 99).  The last x blocks per layer run their whole
        // o_proj + FFN sublayer on the otherwise idle X100 host cores; the
        // int8 weights are the engine's repacked Q4_0 blobs requantized once
        // per model.  wave 130: the selector is no longer limited to
        // nblk % 8 == 0; it considers every x whose A100 remainder nblk-x is a
        // whole 8-block wave count (x = nblk % 8 + 8k), so non-wave-aligned
        // lengths offload the partial wave (or replace the wave-90 tail) and
        // run the remainder tail-free with the block kernel.  The base cost
        // keeps charging the wave-90 tail for x=0.  Tail-leaving x was tried
        // and rejected (N=768 nblk 48 x 12 was 29 ms slower than x=8), so the
        // remaining blocks stay tail-free.  Auto still needs >= 0.35 ms/layer.
        int x100x = 0;
        if (st2 && blk && !col2 && g_x100 != 0 && !g_x100_denied) {
            const int align_ok = ((HID % 256) == 0) && ((FF % 256) == 0) &&
                                 (((NH * HD) % 256) == 0) && (((NKV * HD) % 256) == 0);
            if (g_x100 > 0) {
                if (align_ok) x100x = std::min(std::min((int)g_x100, (int)nblk - 1), 24);
            } else if (align_ok) {
                // wave 109 refit after the wave-106 f16 gate/up staging made
                // the X100 FFN job ~1.4x faster (K3 warm, get_x100 busy/layer):
                // A100 FFN 8-block wave A = 4.80 ms/layer (x=0 phases 19.3 /
                // 24.2 / 38.4 at nblk 32/40/64); X100 job = 2.30 + 1.90x over
                // x=8..16 (measured 17.1-19.2 at x=8 for N=512..1152, 32.7-
                // 35.7 at x=16, 44.4 at x=24).  While the job runs the A100
                // waves slow by 0.12 * job (x8 vs x0: +1.9 ms/layer at
                // N=1024, +2.6 at N=640) and the attention owrite adds 0.006
                // ms/layer per offloaded block.  Candidates x <= g_xcap (wave 150: 16;
                // wave 151 raised to 24: forced-x sweep N=1040..2048 shows x=17..24 wins
                // 20-97 ms by leaving one fewer A100 wave while the job stays hidden;
                // TL_PREFILL_XCAP=16 restores the wave-150 picks): nblk 32/40 now pick x=8
                // (N=512 -7.8 pct, N=640 -9.1 pct), nblk 64/72 pick x=16
                // (N=1024 -6.3 pct, N=1152 -4..6 pct), nblk 48/56 stay x=8
                // (x=16 job 32.7 > 6-wave A100 28.8).
                // wave 130: base charges the wave-90 tail (rem 1/2/4, nb>=9)
                // with the ds1b tail costs implied by the wave-90/109
                // clean-window deltas (tail1 1.58, tail2 2.66, tail4 3.21
                // ms/layer vs A = 4.80 per full 8-block wave); candidates are
                // tail-free (nblk-x multiple of 8).  Other constants are the
                // wave-109 refit (job = 2.30 + 1.90x, contention 0.12*job,
                // owrite 0.006*x).
                const double A = 4.80;
                const double X0 = 2.30, XPB = 1.90, CONT = 0.12, AC = 0.006;
                const double TL[8] = {0.0, 1.58, 2.66, 0.0, 3.21, 0.0, 0.0, 0.0};
                const bool tail_ok = (g_blk < 0 && g_tail && st2);
                auto acost = [&](int nb) -> double {
                    const int r = nb & 7;
                    if (tail_ok && nb >= 9 && (r == 1 || r == 2 || r == 4))
                        return (double)(nb / 8) * A + TL[r];
                    return (double)((nb + 7) / 8) * A;
                };
                const double base = acost((int)nblk);
                double best = 1e30;
                int bx = 0;
                for (int x = 1; x < nblk && x <= g_xcap; ++x) {
                    const int nr = (int)nblk - x;
                    if (nr & 7) continue;
                    const double job = X0 + (double)x * XPB;
                    const double w = std::max((double)(nr / 8) * A + CONT * job, job) + AC * (double)x;
                    if (w < best - 1e-9) { best = w; bx = x; }
                }
                if (best < base - 0.35) x100x = bx;
                // wave 131: tail-leaving x is allowed once the wave-90 tail
                // cost under X100 concurrency is measured.  Clean-window
                // forced-x sweep (N=528/544/768/1040, ffn phase/28, qkv
                // offload off): A = 4.59 ms/layer per 8-block wave,
                // tail1/2/4 = 2.40/3.45/3.76, job = 2.82 + 1.84x, contention
                // 0.14*job (fixed phase overhead 0.79 cancels in comparisons).
                // Wave 151 also raised this scan's cap to g_xcap (24).
                // The scan considers every x (tail-free or leaving rem 1/2/4;
                // rem 3/5/6/7 costs a full wave) and only replaces the
                // wave-130 pick when the new model predicts >= 0.35 ms/layer
                // better for it: picks change at nblk 11/22/33/44 (x 3->2,
                // 6->5, 9->8, 12->11, each leaving a tail1 on A100).
                if (g_x100 < 0) {
                    const double A2 = 4.59;
                    const double X02 = 2.82, XPB2 = 1.84, CONT2 = 0.14;
                    const double TL2[8] = {0.0, 2.40, 3.45, 0.0, 3.76, 0.0, 0.0, 0.0};
                    const bool tail_ok2 = (g_blk < 0 && g_tail && st2);
                    auto acost2 = [&](int nb) -> double {
                        const int r = nb & 7;
                        if (tail_ok2 && nb >= 9 && (r == 1 || r == 2 || r == 4))
                            return (double)(nb / 8) * A2 + TL2[r];
                        return (double)((nb + 7) / 8) * A2;
                    };
                    auto cost2 = [&](int x) -> double {
                        if (x <= 0) return acost2((int)nblk);
                        const double job = X02 + (double)x * XPB2;
                        return std::max(acost2((int)nblk - x) + CONT2 * job, job) + AC * (double)x;
                    };
                    const int x_old = x100x;
                    double best2 = 1e30;
                    int bx2 = 0;
                    for (int x = 1; x < nblk && x <= g_xcap; ++x) {
                        const double w = cost2(x);
                        if (w < best2 - 1e-9) { best2 = w; bx2 = x; }
                    }
                    if (bx2 > 0 && cost2(x_old) - best2 >= 0.35) x100x = bx2;
                }
            }
            if (x100x > 0) {
                const size_t est = x100ffn::int8_bytes(HID, NH, NKV, FF, NL);
                const size_t cap = (size_t)g_x100_capmb * 1024 * 1024;
                if (cap && est > cap) {
                    if (!g_x100_denied)
                        fprintf(stderr, "ds1b_prefill: x100 int8 weights %.0f MB over cap %d MB, A100 only\n",
                                (double)est / 1048576.0, g_x100_capmb);
                    g_x100_denied = 1;
                    x100x = 0;
                } else if (!x100ffn::ready() &&
                           x100ffn::build_weights(a.wq, a.wk, a.wv, a.wo, a.wg, a.wu, a.wd,
                                                  HID, NH, NKV, FF, NL) != 0) {
                    fprintf(stderr, "ds1b_prefill: x100 weight build failed, A100 only\n");
                    g_x100_denied = 1;
                    x100x = 0;
                }
            }
        }
        // wave 111: X100 qkv GEMM+head offload for the same last x blocks as
        // the FFN job (qwen06 wave 96 / dense wave 99 path, extended to the
        // Qwen2 bias+rope head stage).  The A100 qkv kernel skips those blocks
        // and attention waits for the X100 job before launching.
        // wave 131 tied qkvx to a tail-free FFN pick (nblk % 8 == 0 and
        // nblk - x100x a whole wave count).
        // wave 132 decouples qkvx from the FFN pick with its own cost model.
        // Clean-window forced-xq sweep (N=144..1152, qkv phase/28, overlap
        // off, 2 reps, independent processes via tlrun): A100 qkv
        // A(nb) = 0.15 + 0.0493*nb ms/layer (tail1/2/4 = 0.15/0.19/0.25,
        // rem 3/5/6/7 costs a full wave); X100 qkv job J(x) = 0.42 + 0.155x
        // ms/layer; while the job runs the A100 qkv phase slows by C*job
        // with C = 0.15.  The scan takes the tail-free pick unless a
        // tail-leaving x wins by >= 0.08 ms/layer, needs >= 0.05 ms/layer
        // over x = 0 and x <= 16.  Every nblk % 8 == 0 pick stays the
        // wave-131 x100x (bitwise anchors); non-wave-aligned nblk gain a
        // qkvx (the measured optima at nblk 32..72 are x 8..16).
        int qkvx = 0;
        if (x100x > 0 && g_x100_qkv && blk && !col2 &&
            g_qf16 && g_hfuse && a.KC16 && a.VC16) {
            const char * qkx = getenv("TL_PREFILL_X100_QKVX");
            const int qkforce = (qkx && atoi(qkx) > 0) ? atoi(qkx) : 0;
            if (qkforce > 0) {
                qkvx = std::min(qkforce, (int)nblk - 1);
            } else if (g_x100 > 0) {
                qkvx = x100x;
            } else {
                const double B0 = 0.15, B1 = 0.0493;
                const double J0 = 0.42, J1 = 0.155, CQ = 0.15;
                auto qacost = [&](int nb) -> double {
                    if (nb <= 0) return 0.0;
                    const int r = nb & 7;
                    if (r == 0) return B0 + B1 * (double)nb;
                    const double t = r == 1 ? 0.15 : (r == 2 ? 0.19 : (r == 4 ? 0.25 : -1.0));
                    if (t >= 0.0) return B0 + B1 * (double)(nb - r) + t;
                    return B0 + B1 * (double)(nb + (8 - r));
                };
                auto qcost = [&](int x) -> double {
                    if (x <= 0) return qacost((int)nblk);
                    const double job = J0 + J1 * (double)x;
                    const double a100 = qacost((int)nblk - x);
                    return std::max(a100 + CQ * job, job);
                };
                const double base = qcost(0);
                double bt = 1e30, ba = 1e30;
                int bxt = 0, bxa = 0;
                for (int x = 1; x < nblk && x <= 16; ++x) {
                    const double w = qcost(x);
                    if (((nblk - x) % 8) == 0 && w < bt - 1e-9) { bt = w; bxt = x; }
                    if (w < ba - 1e-9) { ba = w; bxa = x; }
                }
                if (bxa != bxt && bt - ba < 0.08) { bxa = bxt; ba = bt; }
                if (bxa > 0 && base - ba >= 0.05) qkvx = bxa;
            }
        }
        int tail_mode = 0, tail_b0 = 0;        // qkv
        int tail_mode_f = 0, tail_b0_f = 0;    // ffn
        int ov_tail_mode = 0, ov_tail_b0 = 0;  // wave 132: overlap gate keeps
                                               // the wave-131 qkv tail rule
        {
            const int ov_nb = (x100x > 0 && (nblk % 8) == 0 && ((nblk - x100x) % 8) == 0)
                              ? (int)nblk - (int)x100x : (int)nblk;
            tail_of(ov_nb, &ov_tail_mode, &ov_tail_b0);
        }
        tail_of((int)(qkvx > 0 ? nblk - qkvx : nblk), &tail_mode, &tail_b0);
        tail_of((int)(x100x > 0 ? nblk - x100x : nblk), &tail_mode_f, &tail_b0_f);
        const int qlim = qkvx > 0 ? nblk - qkvx : 0;
        if (qkvx > 0)
            x100ffn::start_qkv(l, xb, a.an[l], nblk - qkvx, nblk, n,
                               nullptr, nullptr, a.cosT, a.sinT,
                               g_qh, a.KC16, a.VC16, 16 * (nblk - qkvx), npad, a.maxT,
                               g_kh, g_vh, 1, a.bq[l], a.bk[l], a.bv[l]);
        const int nw = (blk && st2) ? 8 : 4;
        auto fa = st->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_qh, g_kh, g_vh,
                             n, npad, l, 0, nw, blk, 0, col2, tail_mode, tail_b0, qlim);
        if (blk && st2) {
            auto fa2 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_qh, g_kh,
                                   g_vh, n, npad, l, 4, 8, 1, 0, 0, tail_mode, tail_b0, qlim);
            if (!fa2.valid()) fprintf(stderr, "ds1b_prefill: qkv stream2 launch not admitted\n");
            fa.sync();
            fa2.sync();
        } else if (col2) {
            auto fa2 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_qh, g_kh,
                                   g_vh, n, npad, l, 4, 4, 0, 1, 1, 0, 0, qlim);
            if (!fa2.valid()) fprintf(stderr, "prefill col2: qkv stream2 launch not admitted\n");
            fa.sync();
            fa2.sync();
        } else {
            fa.sync();
        }
        if (tail_mode) {
            auto ft0 = st->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_qh, g_kh,
                                  g_vh, n, npad, l, 0, 4, 0, 0, 0, tail_mode, tail_b0, qlim);
            if (!ft0.valid()) fprintf(stderr, "wave90: qkv tail stream0 launch not admitted\n");
            if (tail_mode == 2 || tail_mode == 4) {
                auto ft1 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_qh,
                                       g_kh, g_vh, n, npad, l, 4, 4, 0, 1, 0, tail_mode, tail_b0, qlim);
                if (!ft1.valid()) fprintf(stderr, "wave90: qkv tail stream1 launch not admitted\n");
                ft0.sync();
                ft1.sync();
            } else {
                ft0.sync();
            }
        }
        if (qkvx > 0) x100ffn::wait();   // X100 wrote g_qh / g_kh / g_vh / KC16 / VC16
        clock_gettime(CLOCK_MONOTONIC, &tq1);
        g_qkv_ms += (tq1.tv_sec - tq0.tv_sec) * 1e3 + (tq1.tv_nsec - tq0.tv_nsec) * 1e-6;

        // B. blocked causal attention on the A100 cluster
        struct timespec ta0, ta1;
        clock_gettime(CLOCK_MONOTONIC, &ta0);
        int arc;
        int x100_prestarted = 0;   // wave 127: X100 FFN job started during attention
        if (g_oa16) tl_prefill_attn_set_a16(g_oa16_buf, n);
        if (x100x > 0) tl_prefill_attn_set_owrite(16 * (nblk - x100x));
        int handled = 0;
        if (g_overlap && x100x > 0 && x100ffn::ready() && blk && !col2 && ov_tail_mode == 0 && st2 &&
            (attn_qbs > 1 || attn_qs > 1)) {
            const int qb_first = (16 * (nblk - x100x)) / 64;
            const int nqb_att = npad / 64;
            const int want = (NH / (NH / NKV)) * attn_qs;
            if (qb_first < nqb_att) {
                tl_prefill_attn_prog_reset();
                const int lrc = tl_prefill_attn_smt2_qs_bs_async(st, st2, g_qh, g_kh, g_vh, g_pa, npad,
                                                                 NH, NH / NKV, (long)NH * HD, (long)HD,
                                                                 attn_qs, attn_qbs);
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
                        x100ffn::start(l, g_pa, a.fn[l], xb, nblk - x100x, nblk, n);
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
            if (attn_qbs > 1 && st2)
                arc = tl_prefill_attn_smt2_qs_bs(st, st2, g_qh, g_kh, g_vh, g_pa, npad, NH, NH / NKV,
                                                 (long)NH * HD, (long)HD, attn_qs, attn_qbs);
            else if (attn_qs > 1 && st2)
                arc = tl_prefill_attn_smt2_qs(st, st2, g_qh, g_kh, g_vh, g_pa, npad, NH, NH / NKV,
                                              (long)NH * HD, (long)HD, attn_qs);
            else if (attn_qs > 1)
                arc = tl_prefill_attn_smt_qs(st, g_qh, g_kh, g_vh, g_pa, npad, NH, NH / NKV,
                                             (long)NH * HD, (long)HD, attn_qs);
            else
                arc = tl_prefill_attn_smt(st, g_qh, g_kh, g_vh, g_pa, npad, NH, NH / NKV,
                                          (long)NH * HD, (long)HD);
        }
        tl_prefill_attn_set_a16(nullptr, 0);
        if (x100x > 0) tl_prefill_attn_set_owrite(-1);
        if (arc != 0) {
            fprintf(stderr, "ds1b_prefill: smt attention rc=%d\n", arc);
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
            const int per_o = blk ? HID : (HID + cw - 1) / cw, o0 = blk ? 0 : sub * per_o;
            const int o1 = blk ? HID : std::min((int)HID, o0 + per_o);
            const int per_f = blk ? FF : (FF + cw - 1) / cw, f0 = blk ? 0 : sub * per_f;
            const int f1 = blk ? FF : std::min((int)FF, f0 + per_f);
            const size_t ff_in_a16 = (size_t)(HID / 128) * 2304;
            const size_t ff_out_a16 = (size_t)(FF / 128) * 2304;
            auto sb82 = ctx->shared_buffer();
            const bool fuse_ffn = blk && g_ffnfuse && (FF % 128 == 0) && (HID % 128 == 0) &&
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
                    uint8_t *a16 = pick_a16(ctx, wid, (size_t)(FF / 128) * 2304);
                    const uint8_t *src = oa16 + (size_t)(i0 / 16) * NH * 2304;
                    const size_t nb = (size_t)NH * 2304;
                    for (size_t off = 0; off < nb; off += 1024) {
                        size_t cvl = __riscv_vsetvl_e8m8(std::min<size_t>(1024, nb - off));
                        __riscv_vse8_v_u8m8(a16 + off, __riscv_vle8_v_u8m8(src + off, cvl), cvl);
                    }
                } else if (m == 16) {
                    quantize_pack16(pa + (size_t)i0 * (NH * HD), NH * HD, nullptr,
                                    pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                } else {
                    for (int mi = 0; mi < 16; ++mi) {
                        if (mi < m) memcpy(g_at4[si] + (size_t)mi * (NH * HD),
                                           pa + (size_t)(i0 + mi) * (NH * HD), NH * HD * sizeof(float));
                        else memset(g_at4[si] + (size_t)mi * (NH * HD), 0, NH * HD * sizeof(float));
                    }
                    quantize_pack16(g_at4[si], NH * HD, nullptr,
                                    pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                }
                double t0 = now_ms();
                uint8_t * a16 = pick_a16(ctx, wid, (size_t)(FF / 128) * 2304);
                bool o_res_done = false;
                if (tcm_res) {
                    m16_gemm_x_res(a16, (const uint8_t *)Bp(a->wo[l], l, 3),
                                   xb + (size_t)i0 * HID, m, HID, NH * HD,
                                   tcm_c, 512, g_xor_on(), of16);
                    o_res_done = true;
                } else if (of16)
                    gemm16_slice16(Bp(a->wo[l], l, 3), a16, g_o16[si], HID, NH * HD);
                else
                    gemm16_slice(Bp(a->wo[l], l, 3), a16, g_o4[si], HID, NH * HD);
                double t1 = now_ms();
                if (wid == 0) g_fb[0] += t1 - t0;
                if (!blk) ctx->sync();
                t0 = now_ms();
                if (!o_res_done) {
                    if (of16)
                        for (int mi = 0; mi < m; ++mi)
                            residual_add_f16_v(xb + (size_t)(i0 + mi) * HID, g_o16[si] + (size_t)mi * HID, HID);
                    else
                        for (int mi = 0; mi < m; ++mi)
                            for (int j = o0; j < o1; ++j)
                                xb[(size_t)(i0 + mi) * HID + j] += g_o4[si][(size_t)mi * HID + j];
                }
                t1 = now_ms();
                if (wid == 0) g_fb[1] += t1 - t0;
                if (!blk) ctx->sync();
                t0 = now_ms();
                if (g_nq) {
                    norm_qpack16(xb + (size_t)i0 * HID, a->fn[l], m, HID,
                                 pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                } else {
                    for (int mi = 0; mi < 16; ++mi) {
                        if (mi < m) rmsnorm_v(xb + (size_t)(i0 + mi) * HID, a->fn[l], g_xs[si][mi], HID, 1e-6f);
                        else memset(g_xs[si][mi], 0, HID * sizeof(float));
                    }
                    quantize_pack16(g_xs[si][0], HID, nullptr, pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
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
                                     FF, HID / 32, g_xor_on());
                    t1 = now_ms();
                    if (wid == 0) g_fb[3] += t1 - t0;
                    a16p = ao;
                } else {
                    a16p = pick_a16(ctx, wid, (size_t)(FF / 128) * 2304);
                    gemm16_slice(Bp(a->wg[l], l, 4), a16p, g_g4[si], FF, HID);
                    gemm16_slice(Bp(a->wu[l], l, 5), a16p, g_u4[si], FF, HID);
                    t1 = now_ms();
                    if (wid == 0) g_fb[3] += t1 - t0;
                    t0 = now_ms();
                    if (!blk) ctx->sync();
                    t1 = now_ms();
                    if (wid == 0) g_fb[6] += t1 - t0;
                    t0 = now_ms();
                    const bool siluf = blk && g_siluf;
                    const bool silu80 = blk && g_silu80 && (FF % 128 == 0);
                    if (silu80) {
                        silu_qpack16_f32_w80(g_g4[si], g_u4[si], FF, a16p, g_silu_sc[si]);
                    } else if (siluf) {
                        silu_qpack16_f32(g_g4[si], g_u4[si], FF, a16p);
                    } else {
                        for (int mi = 0; mi < m; ++mi)
                            silu_mul_v(g_g4[si] + (size_t)mi * FF + f0, g_u4[si] + (size_t)mi * FF + f0, f1 - f0);
                    }
                    t1 = now_ms();
                    if (wid == 0) g_fb[4] += t1 - t0;
                    t0 = now_ms();
                    if (!blk) ctx->sync();
                    t1 = now_ms();
                    if (wid == 0) g_fb[6] += t1 - t0;
                    t0 = now_ms();
                    if (!siluf && !silu80) quantize_pack16(g_g4[si], FF, nullptr, a16p);
                }
                t0 = now_ms();
                if (tcm_res) {
                    m16_gemm_x_res(a16p, (const uint8_t *)Bp(a->wd[l], l, 6),
                                   xb + (size_t)i0 * HID, m, HID, FF,
                                   tcm_c, 512, g_xor_on(), of16);
                } else if (of16)
                    gemm16_slice16(Bp(a->wd[l], l, 6), a16p, g_d16[si], HID, FF);
                else
                    gemm16_slice(Bp(a->wd[l], l, 6), a16p, g_d4[si], HID, FF);
                t1 = now_ms();
                if (wid == 0) g_fb[5] += t1 - t0;
                if (!blk) ctx->sync();
                t0 = now_ms();
                if (!tcm_res) {
                    if (of16)
                        for (int mi = 0; mi < m; ++mi)
                            residual_add_f16_v(xb + (size_t)(i0 + mi) * HID, g_d16[si] + (size_t)mi * HID, HID);
                    else
                        for (int mi = 0; mi < m; ++mi)
                            for (int j = o0; j < o1; ++j)
                                xb[(size_t)(i0 + mi) * HID + j] += g_d4[si][(size_t)mi * HID + j];
                }
                t1 = now_ms();
                if (wid == 0) g_fb[1] += t1 - t0;
                if (!blk) ctx->sync();
            }
            if (l == NL - 1 && !blk && !tail && (!col2 || (((n - 1) / 16) & 1) == sid)) {
                const float * xl = xb + (size_t)(n - 1) * HID;
                rmsnorm(xl, a->nf, g_xn[wid], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[wid], HID, qai);
                gemv_slice1(a->lm, g_xn[wid], a->logits, VOCAB, HID);
                ctx->sync();
                if (pid == 0) {
                    int best = 0;
                    float bv = a->logits[0];
                    for (int i = 1; i < VOCAB; ++i) if (a->logits[i] > bv) { bv = a->logits[i]; best = i; }
                    a->logits[VOCAB] = (float)best;
                }
            }
        };
        int x100_lim = 0;
        if (x100x > 0 && x100ffn::ready()) {
            x100_lim = nblk - x100x;
            if (!x100_prestarted)
                x100ffn::start(l, g_pa, a.fn[l], xb, nblk - x100x, nblk, n);
        } else if (x100x > 0) {
            x100x = 0;
            tail_of((int)nblk, &tail_mode_f, &tail_b0_f);
        }
        auto fc = st->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 0, nw, blk, 0, col2,
                             tail_mode_f, tail_b0_f, oa16p, x100_lim);
        if (blk && st2) {
            auto fc2 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 8, 1, 0, 0,
                                   tail_mode_f, tail_b0_f, oa16p, x100_lim);
            if (!fc2.valid()) fprintf(stderr, "ds1b_prefill: ffn stream2 launch not admitted\n");
            fc.sync();
            fc2.sync();
        } else if (col2) {
            auto fc2 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 4, 0, 1, 1,
                                   0, 0, oa16p, x100_lim);
            if (!fc2.valid()) fprintf(stderr, "prefill col2: ffn stream2 launch not admitted\n");
            fc.sync();
            fc2.sync();
        } else {
            fc.sync();
        }
        if (tail_mode_f) {
            auto ft0 = st->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l,
                                  0, 4, 0, 0, 0, tail_mode_f, tail_b0_f, oa16p, x100_lim);
            if (!ft0.valid()) fprintf(stderr, "wave90: ffn tail stream0 launch not admitted\n");
            if (tail_mode_f == 2 || tail_mode_f == 4) {
                auto ft1 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l,
                                       4, 4, 0, 1, 0, tail_mode_f, tail_b0_f, oa16p, x100_lim);
                if (!ft1.valid()) fprintf(stderr, "wave90: ffn tail stream1 launch not admitted\n");
                ft0.sync();
                ft1.sync();
            } else {
                ft0.sync();
            }
        }
        if (x100x > 0) x100ffn::wait();
        if ((blk || tail_mode_f) && l == NL - 1) {
            auto fh = st->launch(
                spert::Grid{4u},
                [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row, float * xb, int n) {
                    const uint32_t wid = ctx->program_id(0);
                    uint8_t * qai = qa + (size_t)wid * a_row * 16;
                    const float * xl = xb + (size_t)(n - 1) * HID;
                    rmsnorm(xl, a->nf, g_xn[wid], HID, 1e-6f);
                    spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[wid], HID, qai);
                    const int per = (VOCAB + 3) / 4, n0 = (int)wid * per;
                    const int n1 = std::min((int)VOCAB, n0 + per);
                    const size_t g = (size_t)(HID / 32) * 576;
                    const uint8_t * b = (const uint8_t *)a->lm + (size_t)(n0 / 32) * g;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, a->logits + n0, 1,
                                                             (size_t)(n1 - n0), HID / 32, VOCAB);
                    ctx->sync();
                    if (wid == 0) {
                        int best = 0;
                        float bv = a->logits[0];
                        for (int i = 1; i < VOCAB; ++i) if (a->logits[i] > bv) { bv = a->logits[i]; best = i; }
                        a->logits[VOCAB] = (float)best;
                    }
                },
                &a, g_qa, a_row, xb, n);
            if (!fh.valid()) fprintf(stderr, "ds1b_prefill: lm_head launch not admitted\n");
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

extern "C" void ds1b_prefill_set_blk(int mode) { dsp::g_blk = mode < 0 ? -1 : (mode ? 1 : 0); }
extern "C" void ds1b_prefill_set_col2(int m) { dsp::g_col2 = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_col2() { return dsp::g_col2; }
extern "C" void ds1b_prefill_set_tail(int m) { dsp::g_tail = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_tail() { return dsp::g_tail; }
extern "C" void ds1b_prefill_set_oa16(int m) { dsp::g_oa16 = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_oa16() { return dsp::g_oa16; }
extern "C" void ds1b_prefill_set_attn_qs(int qs) { dsp::g_attn_qs = qs > 0 ? qs : -1; }
extern "C" void ds1b_prefill_set_xor(int m) { dsp::g_xor_want = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_xor() { return dsp::g_xor_on() ? 1 : 0; }
extern "C" void ds1b_prefill_set_siluf(int m) { dsp::g_siluf = m ? 1 : 0; }
extern "C" void ds1b_prefill_set_silu80(int m) { dsp::g_silu80 = m ? 1 : 0; }
extern "C" void ds1b_prefill_set_ffnfuse(int m) { dsp::g_ffnfuse = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_ffnfuse() { return dsp::g_ffnfuse; }
extern "C" void ds1b_prefill_set_hfuse(int m) { dsp::g_hfuse = m ? 1 : 0; }
extern "C" void ds1b_prefill_set_qf16(int m) { dsp::g_qf16 = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_qf16() { return dsp::g_qf16; }
extern "C" int ds1b_prefill_get_hfuse() { return dsp::g_hfuse; }
extern "C" void ds1b_prefill_set_of16(int m) { dsp::g_of16 = m ? 1 : 0; }
extern "C" int ds1b_prefill_get_of16() { return dsp::g_of16; }
extern "C" int ds1b_prefill_get_siluf() { return dsp::g_siluf; }
extern "C" int ds1b_prefill_get_silu80() { return dsp::g_silu80; }
extern "C" void ds1b_prefill_set_attn_qbs(int b) { dsp::g_attn_qbs = b; }
extern "C" int ds1b_prefill_get_attn_qbs() { return dsp::g_attn_qbs_used; }
extern "C" int ds1b_prefill_get_attn_qs() { return dsp::g_attn_qs_used; }
extern "C" int ds1b_prefill_get_blk() { return dsp::g_blk; }
extern "C" void ds1b_prefill_get_times(double * attn_ms, double * total_ms) {
    if (attn_ms) *attn_ms = dsp::g_attn_ms;
    if (total_ms) *total_ms = dsp::g_total_ms;
}
extern "C" void ds1b_prefill_get_phases(double * qkv_ms, double * ffn_ms) {
    if (qkv_ms) *qkv_ms = dsp::g_qkv_ms;
    if (ffn_ms) *ffn_ms = dsp::g_ffn_ms;
}
extern "C" void ds1b_prefill_get_ffn_split(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = dsp::g_fb[i];
}
extern "C" void ds1b_prefill_get_qkv_split(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = dsp::g_qb[i];
}

extern "C" double ds1b_prefill_get_ovwait() { return dsp::g_ovwait_ms; }
extern "C" void ds1b_prefill_set_x100(int v) { dsp::g_x100 = v; dsp::g_x100_denied = 0; }
extern "C" int ds1b_prefill_get_x100_cfg() { return dsp::g_x100; }
extern "C" void ds1b_prefill_get_x100(double * out) {
    if (!out) return;
    out[0] = x100ffn::busy_ms();
    out[1] = x100ffn::build_ms();
    out[2] = (double)x100ffn::blocks();
}
extern "C" void ds1b_prefill_get_x100_stages(double * out) { if (out) x100ffn::stage_ms(out); }
extern "C" void ds1b_prefill_set_x100_capmb(int v) { dsp::g_x100_capmb = v; dsp::g_x100_denied = 0; }
extern "C" void ds1b_prefill_set_x100_qkv(int v) { dsp::g_x100_qkv = v ? 1 : 0; }
extern "C" int ds1b_prefill_get_x100_qkv_cfg() { return dsp::g_x100_qkv; }
extern "C" void ds1b_prefill_get_x100_qkv(double * out) { if (out) x100ffn::qkv_stats(out); }

extern "C" void * ds1b_prefill_stream2() { return (void *)dsp::get_stream2(); }
