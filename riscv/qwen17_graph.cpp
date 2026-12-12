// qwen17_graph.cpp - Qwen3-1.7B decode in ONE spert launch.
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
#include <riscv_vector.h>

namespace qg17 {
enum { NL = 28, HID = 2048, NH = 16, NKV = 8, HD = 128, FF = 6144, VOCAB = 151936 };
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
static spert::Stream * g_stream = nullptr;
// Shared 4-core stream: dense_prefill.cpp launches on the same stream the
// decode graph uses, so a prefill+decode process holds two spert streams
// (main + prefill attention second), not three.
static spert::Stream * stream() {
    if (!g_stream) {
        spert::StreamConfig c;
        c.n_cores = 4;
        g_stream = new spert::Stream(c);
        if (!g_stream->valid()) { delete g_stream; g_stream = nullptr; }
    }
    return g_stream;
}

}  // namespace qg17

extern "C" void * qwen17_stream() { return (void *)qg17::stream(); }

extern "C" int qwen17_graph_fwd(void * const * ptrs, int pos, int maxT) {
    using namespace qg17;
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

    spert::Stream * st = stream();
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
                // 3. attention, 4 heads per worker (wave 33: RVV m4 over HD=128)
                const size_t vla = __riscv_vsetvl_e32m4((size_t)HD);
                for (int h = ith; h < NH; h += 4) {
                    const float * qh = g_q + h * HD;
                    const int kvh = h * NKV / NH;
                    const float * kh = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    const float * vh = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    float * sc = g_sc[ith];
                    float mx = -1e30f;
                    vfloat32m4_t qv = __riscv_vle32_v_f32m4(qh, vla);
                    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
                    int t = 0;
                    for (; t + 1 <= a->pos; t += 2) {
                        vfloat32m4_t k0 = __riscv_vle32_v_f32m4(kh + (size_t)t * HD, vla);
                        vfloat32m4_t k1 = __riscv_vle32_v_f32m4(kh + (size_t)(t + 1) * HD, vla);
                        vfloat32m4_t p0 = __riscv_vfmul_vv_f32m4(qv, k0, vla);
                        vfloat32m4_t p1 = __riscv_vfmul_vv_f32m4(qv, k1, vla);
                        float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p0, seed, vla));
                        float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p1, seed, vla));
                        sc[t] = s0 * 0.08838834764831845f;
                        sc[t + 1] = s1 * 0.08838834764831845f;
                        if (sc[t] > mx) mx = sc[t];
                        if (sc[t + 1] > mx) mx = sc[t + 1];
                    }
                    for (; t <= a->pos; ++t) {
                        vfloat32m4_t kv = __riscv_vle32_v_f32m4(kh + (size_t)t * HD, vla);
                        vfloat32m4_t pr = __riscv_vfmul_vv_f32m4(qv, kv, vla);
                        float s = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(pr, seed, vla));
                        sc[t] = s * 0.08838834764831845f;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    float sum = 0.0f;
                    for (int t2 = 0; t2 <= a->pos; ++t2) { sc[t2] = expf(sc[t2] - mx); sum += sc[t2]; }
                    float inv = 1.0f / sum;
                    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vla);
                    int u = 0;
                    for (; u + 1 <= a->pos; u += 2) {
                        float w0 = sc[u] * inv, w1 = sc[u + 1] * inv;
                        acc = __riscv_vfmacc_vf_f32m4(acc, w0, __riscv_vle32_v_f32m4(vh + (size_t)u * HD, vla), vla);
                        acc = __riscv_vfmacc_vf_f32m4(acc, w1, __riscv_vle32_v_f32m4(vh + (size_t)(u + 1) * HD, vla), vla);
                    }
                    for (; u <= a->pos; ++u) {
                        float w = sc[u] * inv;
                        acc = __riscv_vfmacc_vf_f32m4(acc, w, __riscv_vle32_v_f32m4(vh + (size_t)u * HD, vla), vla);
                    }
                    __riscv_vse32_v_f32m4(g_att + h * HD, acc, vla);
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
