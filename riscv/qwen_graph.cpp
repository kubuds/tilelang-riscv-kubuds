// qwen_graph.cpp - whole 28-layer Qwen3-0.6B decode in ONE spert launch.
// Weights are random/real Q4_0 already repacked to IME2 layout.
#define GGML_COMMON_DECL_CPP
#include "ggml.h"
#include "ggml-common.h"
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "ggml-spacemit/repack.h"
#include "spert.hpp"
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cblas.h>

namespace qg {
enum { NL = 28, HID = 1024, NH = 16, NKV = 8, HD = 128, FF = 3072, VOCAB = 151936 };
struct Args {
    const void * wq[NL], * wk[NL], * wv[NL], * wo[NL], * wg[NL], * wu[NL], * wd[NL];
    const float * an[NL], * fn[NL], * qn[NL], * kn[NL];
    const float * nf, * cosT, * sinT;
    const void * lm;
    float * x, * KC, * VC, * logits;
    int pos, maxT;
};

static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

static inline void rope(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    int half = hd / 2;
    for (int d = 0; d < half; ++d) {
        float a = v[d], b = v[d + half];
        float c = cosT[(size_t)pos * half + d], s = sinT[(size_t)pos * half + d];
        v[d] = a * c - b * s;
        v[d + half] = a * s + b * c;
    }
}

// per-worker scratch in global memory (4 workers)
static float g_xn[4][HID];
static float g_q[NH * HD], g_k[NKV * HD], g_v[NKV * HD], g_att[NH * HD];
static float g_g[FF], g_u[FF], g_o[HID], g_d[HID];
static float g_sc[4][8192];
static uint8_t * g_qa = nullptr;
static size_t g_qa_bytes = 0;

static spert::Stream * get_stream() {
    // One stream per process: the backend grants at most 4 A100 cores total,
    // so decode and prefill must share the same stream (a second checkout fails).
    static spert::Stream * st = nullptr;
    if (!st) {
        spert::StreamConfig c;
        c.n_cores = 4;
        st = new spert::Stream(c);
    }
    return st->valid() ? st : nullptr;
}

}  // namespace qg

extern "C" int qwen_graph_fwd(void * const * ptrs, int pos, int maxT) {
    using namespace qg;
    Args a{};
    int pi = 0;
    for (int l = 0; l < NL; ++l) {
        a.wq[l] = ptrs[pi++]; a.wk[l] = ptrs[pi++]; a.wv[l] = ptrs[pi++];
        a.wo[l] = ptrs[pi++]; a.wg[l] = ptrs[pi++]; a.wu[l] = ptrs[pi++];
        a.wd[l] = ptrs[pi++];
        a.an[l] = (const float *)ptrs[pi++];
        a.fn[l] = (const float *)ptrs[pi++];
        a.qn[l] = (const float *)ptrs[pi++];
        a.kn[l] = (const float *)ptrs[pi++];
    }
    a.nf = (const float *)ptrs[pi++];
    a.cosT = (const float *)ptrs[pi++];
    a.sinT = (const float *)ptrs[pi++];
    a.lm = ptrs[pi++];
    a.x = (float *)ptrs[pi++];
    a.KC = (float *)ptrs[pi++];
    a.VC = (float *)ptrs[pi++];
    a.logits = (float *)ptrs[pi++];
    a.pos = pos;
    a.maxT = maxT;

    spert::Stream * st = get_stream();
    if (!st) return -1;
    const size_t a_row = (size_t)(FF / 32) * spacemit_kernels::q8_blk_size(32, true);
    if (a_row * 4 > g_qa_bytes) {
        free(g_qa);
        g_qa_bytes = a_row * 4;
        g_qa = (uint8_t *)aligned_alloc(64, g_qa_bytes);
    }

    auto fut = st->launch(
        spert::Grid{4u},
        [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row) {
            const uint32_t ith = ctx->program_id(0);
            uint8_t * qai = qa + (size_t)ith * a_row;
            const size_t group = (size_t)(HID / 32) * 576;
            const size_t groupFF = (size_t)(FF / 32) * 576;

            auto gemv_slice = [&](const void * w, const float * xs, float * y, int N, int K) {
                int per = (N + 3) / 4, n0 = ith * per, n1 = std::min(N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, y + n0, 1,
                                                         (size_t)(n1 - n0), K / 32, N);
            };

            for (int l = 0; l < NL; ++l) {
                // 1. input rmsnorm (redundant per worker)
                rmsnorm(a->x, a->an[l], g_xn[ith], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[ith], HID, qai);
                gemv_slice(a->wq[l], g_xn[ith], g_q, NH * HD, HID);
                gemv_slice(a->wk[l], g_xn[ith], g_k, NKV * HD, HID);
                gemv_slice(a->wv[l], g_xn[ith], g_v, NKV * HD, HID);
                ctx->sync();
                // 2. q/k norm + rope, kv append (heads split)
                for (int h = ith; h < NH; h += 4) {
                    rmsnorm(g_q + h * HD, a->qn[l], g_q + h * HD, HD, 1e-6f);
                    rope(g_q + h * HD, HD, a->pos, a->cosT, a->sinT);
                }
                for (int h = ith; h < NKV; h += 4) {
                    rmsnorm(g_k + h * HD, a->kn[l], g_k + h * HD, HD, 1e-6f);
                    rope(g_k + h * HD, HD, a->pos, a->cosT, a->sinT);
                    memcpy(a->KC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_k + h * HD, HD * sizeof(float));
                    memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_v + h * HD, HD * sizeof(float));
                }
                ctx->sync();
                // 3. attention, 4 heads per worker
                for (int h = ith; h < NH; h += 4) {
                    const float * qh = g_q + h * HD;
                    const int kvh = h * NKV / NH;
                    const float * kh = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    const float * vh = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    float * sc = g_sc[ith];
                    float mx = -1e30f;
                    for (int t = 0; t <= a->pos; ++t) {
                        const float * kt = kh + (size_t)t * HD;
                        float s = 0.0f;
                        for (int dd = 0; dd < HD; ++dd) s += qh[dd] * kt[dd];
                        sc[t] = s * 0.08838834764831845f;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    float sum = 0.0f;
                    for (int t = 0; t <= a->pos; ++t) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                    float inv = 1.0f / sum;
                    float * oh = g_att + h * HD;
                    for (int dd = 0; dd < HD; ++dd) oh[dd] = 0.0f;
                    for (int t = 0; t <= a->pos; ++t) {
                        float w = sc[t] * inv;
                        const float * vt = vh + (size_t)t * HD;
                        for (int dd = 0; dd < HD; ++dd) oh[dd] += w * vt[dd];
                    }
                }
                ctx->sync();
                // 4. o_proj + residual
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_att, NH * HD, qai);
                gemv_slice(a->wo[l], g_att, g_o, HID, NH * HD);
                ctx->sync();
                {
                    int per = (HID + 3) / 4, n0 = ith * per, n1 = std::min((int)HID, n0 + per);
                    for (int i = n0; i < n1; ++i) a->x[i] += g_o[i];
                }
                ctx->sync();
                // 5. post-attention rmsnorm + gate/up + silu
                rmsnorm(a->x, a->fn[l], g_xn[ith], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[ith], HID, qai);
                gemv_slice(a->wg[l], g_xn[ith], g_g, FF, HID);
                gemv_slice(a->wu[l], g_xn[ith], g_u, FF, HID);
                ctx->sync();
                {
                    int per = (FF + 3) / 4, n0 = ith * per, n1 = std::min((int)FF, n0 + per);
                    for (int i = n0; i < n1; ++i) g_g[i] = (g_g[i] / (1.0f + expf(-g_g[i]))) * g_u[i];
                }
                ctx->sync();
                // 6. down + residual
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_g, FF, qai);
                gemv_slice(a->wd[l], g_g, g_d, HID, FF);
                ctx->sync();
                {
                    int per = (HID + 3) / 4, n0 = ith * per, n1 = std::min((int)HID, n0 + per);
                    for (int i = n0; i < n1; ++i) a->x[i] += g_d[i];
                }
                ctx->sync();
            }
            // final norm + lm_head (split), argmax by worker 0
            rmsnorm(a->x, a->nf, g_xn[ith], HID, 1e-6f);
            spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[ith], HID, qai);
            gemv_slice(a->lm, g_xn[ith], a->logits, VOCAB, HID);
            ctx->sync();
            if (ith == 0) {
                int best = 0;
                float bv = a->logits[0];
                for (int i = 1; i < VOCAB; ++i) if (a->logits[i] > bv) { bv = a->logits[i]; best = i; }
                a->logits[VOCAB] = (float)best;
            }
        },
        &a, g_qa, a_row);
    fut.sync();
    return 0;
}

// ---------------------------------------------------------------------------
// Blocked prefill entry (wave 2, 2026-12-07).
// Layer-major over the prompt: A) q/k/v for all n tokens, KV appended to the
// decode cache; B) causal attention in host OpenBLAS SGEMM blocks (BM=64);
// C) o_proj + FFN for all n tokens and, on the last layer, final norm + lm_head
// for the last token only. Decode (qwen_graph_fwd) is unchanged and resumes at
// pos = n. Q is head-major [NH][n][HD] so each SGEMM row block is contiguous.
// ---------------------------------------------------------------------------
namespace qg {

static float * g_pq = nullptr;   // head-major Q      [NH][n][HD]
static float * g_pa = nullptr;   // token-major attn  [n][NH*HD]
static size_t  g_pq_cap = 0;     // elements per buffer

static void prefill_attn(const float * Q, const float * KC, const float * VC, float * O,
                         int n, int maxT, int BM) {
    const float scale = 1.0f / sqrtf((float)HD);
    const int nb = (n + BM - 1) / BM;
    #pragma omp parallel num_threads(8)
    {
        std::vector<float> S((size_t)BM * n);
        #pragma omp for collapse(2) schedule(dynamic)
        for (int h = 0; h < NH; ++h) {
            for (int b = 0; b < nb; ++b) {
                const int b0 = b * BM;
                const int rows = std::min(BM, n - b0);
                const int end = b0 + rows;
                const float * kh = KC + (size_t)(h * NKV / NH) * maxT * HD;
                const float * vh = VC + (size_t)(h * NKV / NH) * maxT * HD;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            rows, end, HD, scale,
                            Q + ((size_t)h * n + b0) * HD, HD,
                            kh, HD, 0.0f, S.data(), end);
                for (int i = 0; i < rows; ++i) {
                    float * srow = S.data() + (size_t)i * end;
                    const int len = b0 + i + 1;
                    float mx = -1e30f;
                    for (int t = 0; t < len; ++t) mx = std::max(mx, srow[t]);
                    float sum = 0.0f;
                    for (int t = 0; t < len; ++t) {
                        float e = expf(srow[t] - mx);
                        srow[t] = e;
                        sum += e;
                    }
                    const float inv = 1.0f / sum;
                    for (int t = 0; t < len; ++t) srow[t] *= inv;
                    for (int t = len; t < end; ++t) srow[t] = 0.0f;
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            rows, HD, end, 1.0f,
                            S.data(), end, vh, HD, 0.0f,
                            O + ((size_t)b0 * NH + h) * HD, NH * HD);
            }
        }
    }
}

}  // namespace qg

extern "C" int qwen_prefill_fwd(void * const * ptrs, float * xb, int n, int maxT) {
    using namespace qg;
    if (n <= 0 || n > maxT) return -2;
    Args a{};
    int pi = 0;
    for (int l = 0; l < NL; ++l) {
        a.wq[l] = ptrs[pi++]; a.wk[l] = ptrs[pi++]; a.wv[l] = ptrs[pi++];
        a.wo[l] = ptrs[pi++]; a.wg[l] = ptrs[pi++]; a.wu[l] = ptrs[pi++];
        a.wd[l] = ptrs[pi++];
        a.an[l] = (const float *)ptrs[pi++];
        a.fn[l] = (const float *)ptrs[pi++];
        a.qn[l] = (const float *)ptrs[pi++];
        a.kn[l] = (const float *)ptrs[pi++];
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

    spert::Stream * st = get_stream();
    if (!st) return -1;
    const size_t need = (size_t)n * NH * HD;
    if (need > g_pq_cap) {
        free(g_pq);
        free(g_pa);
        g_pq_cap = need;
        g_pq = (float *)aligned_alloc(64, need * sizeof(float));
        g_pa = (float *)aligned_alloc(64, need * sizeof(float));
    }
    const size_t a_row = (size_t)(FF / 32) * spacemit_kernels::q8_blk_size(32, true);
    if (a_row * 4 > g_qa_bytes) {
        free(g_qa);
        g_qa_bytes = a_row * 4;
        g_qa = (uint8_t *)aligned_alloc(64, g_qa_bytes);
    }
    openblas_set_num_threads(1);

    for (int l = 0; l < NL; ++l) {
        // A. qkv, qk-norm/rope, KV append for all tokens
        auto fa = st->launch(
            spert::Grid{4u},
            [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
               float * xb, float * pq, int n, int l) {
                const uint32_t ith = ctx->program_id(0);
                uint8_t * qai = qa + (size_t)ith * a_row;
                auto gemv_slice = [&](const void * w, const float * xs, float * y, int N, int K) {
                    int per = (N + 3) / 4, n0 = ith * per, n1 = std::min(N, n0 + per);
                    if (n0 >= n1) return;
                    const size_t g = (size_t)(K / 32) * 576;
                    const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, y + n0, 1,
                                                             (size_t)(n1 - n0), K / 32, N);
                };
                for (int i = 0; i < n; ++i) {
                    const float * x = xb + (size_t)i * HID;
                    rmsnorm(x, a->an[l], g_xn[ith], HID, 1e-6f);
                    spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[ith], HID, qai);
                    gemv_slice(a->wq[l], g_xn[ith], g_q, NH * HD, HID);
                    gemv_slice(a->wk[l], g_xn[ith], g_k, NKV * HD, HID);
                    gemv_slice(a->wv[l], g_xn[ith], g_v, NKV * HD, HID);
                    ctx->sync();
                    for (int h = ith; h < NH; h += 4) {
                        rmsnorm(g_q + h * HD, a->qn[l], g_q + h * HD, HD, 1e-6f);
                        rope(g_q + h * HD, HD, i, a->cosT, a->sinT);
                        memcpy(pq + ((size_t)h * n + i) * HD, g_q + h * HD, HD * sizeof(float));
                    }
                    for (int h = ith; h < NKV; h += 4) {
                        rmsnorm(g_k + h * HD, a->kn[l], g_k + h * HD, HD, 1e-6f);
                        rope(g_k + h * HD, HD, i, a->cosT, a->sinT);
                        memcpy(a->KC + (((size_t)l * NKV + h) * a->maxT + i) * HD,
                               g_k + h * HD, HD * sizeof(float));
                        memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + i) * HD,
                               g_v + h * HD, HD * sizeof(float));
                    }
                    ctx->sync();
                }
            },
            &a, g_qa, a_row, xb, g_pq, n, l);
        fa.sync();

        // B. blocked causal attention on the host
        prefill_attn(g_pq, a.KC + (size_t)l * NKV * maxT * HD,
                     a.VC + (size_t)l * NKV * maxT * HD, g_pa, n, maxT, 64);

        // C. o_proj + residual + FFN for all tokens; lm_head once on the last layer
        auto fc = st->launch(
            spert::Grid{4u},
            [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
               float * xb, float * pa, int n, int l) {
                const uint32_t ith = ctx->program_id(0);
                uint8_t * qai = qa + (size_t)ith * a_row;
                auto gemv_slice = [&](const void * w, const float * xs, float * y, int N, int K) {
                    int per = (N + 3) / 4, n0 = ith * per, n1 = std::min(N, n0 + per);
                    if (n0 >= n1) return;
                    const size_t g = (size_t)(K / 32) * 576;
                    const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, y + n0, 1,
                                                             (size_t)(n1 - n0), K / 32, N);
                };
                for (int i = 0; i < n; ++i) {
                    float * x = xb + (size_t)i * HID;
                    const float * att = pa + (size_t)i * NH * HD;
                    spacemit_kernels::rvv::quantize_a_row_i8(32, att, NH * HD, qai);
                    gemv_slice(a->wo[l], att, g_o, HID, NH * HD);
                    ctx->sync();
                    {
                        int per = (HID + 3) / 4, n0 = ith * per, n1 = std::min((int)HID, n0 + per);
                        for (int j = n0; j < n1; ++j) x[j] += g_o[j];
                    }
                    ctx->sync();
                    rmsnorm(x, a->fn[l], g_xn[ith], HID, 1e-6f);
                    spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[ith], HID, qai);
                    gemv_slice(a->wg[l], g_xn[ith], g_g, FF, HID);
                    gemv_slice(a->wu[l], g_xn[ith], g_u, FF, HID);
                    ctx->sync();
                    {
                        int per = (FF + 3) / 4, n0 = ith * per, n1 = std::min((int)FF, n0 + per);
                        for (int j = n0; j < n1; ++j)
                            g_g[j] = (g_g[j] / (1.0f + expf(-g_g[j]))) * g_u[j];
                    }
                    ctx->sync();
                    spacemit_kernels::rvv::quantize_a_row_i8(32, g_g, FF, qai);
                    gemv_slice(a->wd[l], g_g, g_d, HID, FF);
                    ctx->sync();
                    {
                        int per = (HID + 3) / 4, n0 = ith * per, n1 = std::min((int)HID, n0 + per);
                        for (int j = n0; j < n1; ++j) x[j] += g_d[j];
                    }
                    ctx->sync();
                }
                if (l == NL - 1) {
                    const float * xl = xb + (size_t)(n - 1) * HID;
                    rmsnorm(xl, a->nf, g_xn[ith], HID, 1e-6f);
                    spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[ith], HID, qai);
                    gemv_slice(a->lm, g_xn[ith], a->logits, VOCAB, HID);
                    ctx->sync();
                    if (ith == 0) {
                        int best = 0;
                        float bv = a->logits[0];
                        for (int i = 1; i < VOCAB; ++i) if (a->logits[i] > bv) { bv = a->logits[i]; best = i; }
                        a->logits[VOCAB] = (float)best;
                    }
                }
            },
            &a, g_qa, a_row, xb, g_pa, n, l);
        fc.sync();
    }
    return 0;
}
