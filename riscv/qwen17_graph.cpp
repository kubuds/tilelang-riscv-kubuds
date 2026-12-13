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
    _Float16 * KC16, * VC16;   // wave 37: fp16 KV mirror read by the decode attention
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

// wave 37: vector exp for the decode softmax (same degree-5 2^f polynomial as
// the prefill attention kernel; the dense decode still used a scalar expf loop).
static inline vfloat32m4_t vexp32(vfloat32m4_t x, size_t vl) {
    vfloat32m4_t z = __riscv_vfmul_vf_f32m4(x, 1.4426950408889634f, vl);
    z = __riscv_vfmax_vf_f32m4(z, -126.0f, vl);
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

// wave 37: fp32 to fp16 conversion with an optional second destination (the
// decode KV mirror). Same rounding as the prefill staging copy.
static inline void f32_to_f16_v(_Float16 * __restrict d, const float * __restrict s, int n,
                                _Float16 * __restrict d2 = nullptr) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(s + i, vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(v, vl);
        __riscv_vse16_v_f16m2(d + i, h, vl);
        if (d2) __riscv_vse16_v_f16m2(d2 + i, h, vl);
        i += (int)vl;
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

#ifndef TL_KV16_OFF
// wave 37: fp16 KV mirror, written at KV append time (decode and the blocked
// prefill) and read by the decode attention with e16m2 + vfwcvt.
static _Float16 * g_kc16 = nullptr, * g_vc16 = nullptr;
static size_t g_kv16_cap = 0;
static int ensure_kv16(int maxT) {
    const size_t need = (size_t)NL * NKV * maxT * HD;
    if (need > g_kv16_cap) {
        free(g_kc16); free(g_vc16);
        g_kc16 = (_Float16 *)aligned_alloc(64, need * sizeof(_Float16));
        g_vc16 = (_Float16 *)aligned_alloc(64, need * sizeof(_Float16));
        if (!g_kc16 || !g_vc16) { g_kv16_cap = 0; return -1; }
        memset(g_kc16, 0, need * sizeof(_Float16));
        memset(g_vc16, 0, need * sizeof(_Float16));
        g_kv16_cap = need;
    }
    return 0;
}
#endif

}  // namespace qg17

extern "C" void * qwen17_stream() { return (void *)qg17::stream(); }

// wave 37: the blocked prefill (dense_prefill.cpp) fills the mirror through this hook.
extern "C" int qwen17_kv16_prepare(int maxT, void ** k, void ** v) {
#ifndef TL_KV16_OFF
    using namespace qg17;
    if (ensure_kv16(maxT) != 0) return -1;
    *k = (void *)g_kc16; *v = (void *)g_vc16;
    return 0;
#else
    (void)maxT; (void)k; (void)v; return -1;
#endif
}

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
#ifndef TL_KV16_OFF
    if (qwen17_kv16_prepare(maxT, (void **)&a.KC16, (void **)&a.VC16) != 0) return -1;
#endif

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
#ifndef TL_KV16_DROP32
                    memcpy(a->KC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_k + h * HD, HD * sizeof(float));
                    memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_v + h * HD, HD * sizeof(float));
#endif
#ifndef TL_KV16_OFF
                    f32_to_f16_v(a->KC16 + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_k + h * HD, HD);
                    f32_to_f16_v(a->VC16 + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_v + h * HD, HD);
#endif
                }
                ctx->sync();
                // 3. attention, 4 heads per worker (wave 33: RVV m4 over HD=128)
                const size_t vla = __riscv_vsetvl_e32m4((size_t)HD);
                for (int h = ith; h < NH; h += 4) {
                    const float * qh = g_q + h * HD;
                    const int kvh = h * NKV / NH;
#ifndef TL_KV16_OFF
                    const _Float16 * kh16 = a->KC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    const _Float16 * vh16 = a->VC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    const size_t vl16 = __riscv_vsetvl_e16m2((size_t)HD);
#define LOADK(t) __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(kh16 + (size_t)(t) * HD, vl16), vl16)
#define LOADV(t) __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(vh16 + (size_t)(t) * HD, vl16), vl16)
#else
                    const float * kh = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    const float * vh = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
#define LOADK(t) __riscv_vle32_v_f32m4(kh + (size_t)(t) * HD, vla)
#define LOADV(t) __riscv_vle32_v_f32m4(vh + (size_t)(t) * HD, vla)
#endif
                    float * sc = g_sc[ith];
                    float mx = -1e30f;
                    vfloat32m4_t qv = __riscv_vle32_v_f32m4(qh, vla);
                    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
                    int t = 0;
                    for (; t + 1 <= a->pos; t += 2) {
                        vfloat32m4_t k0 = LOADK(t);
                        vfloat32m4_t k1 = LOADK(t + 1);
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
                        vfloat32m4_t kv = LOADK(t);
                        vfloat32m4_t pr = __riscv_vfmul_vv_f32m4(qv, kv, vla);
                        float s = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(pr, seed, vla));
                        sc[t] = s * 0.08838834764831845f;
                        if (sc[t] > mx) mx = sc[t];
                    }
#ifndef TL_KV16_OFF
                    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
                    for (int t2 = 0; t2 <= a->pos; t2 += 128) {
                        size_t vlx = __riscv_vsetvl_e32m4((size_t)(a->pos + 1 - t2));
                        vfloat32m4_t x = __riscv_vle32_v_f32m4(sc + t2, vlx);
                        vfloat32m4_t e = vexp32(__riscv_vfsub_vf_f32m4(x, mx, vlx), vlx);
                        __riscv_vse32_v_f32m4(sc + t2, e, vlx);
                        vsum = __riscv_vfredusum_vs_f32m4_f32m1(e, vsum, vlx);
                    }
                    float sum = __riscv_vfmv_f_s_f32m1_f32(vsum);
#else
                    float sum = 0.0f;
                    for (int t2 = 0; t2 <= a->pos; ++t2) { sc[t2] = expf(sc[t2] - mx); sum += sc[t2]; }
#endif
                    float inv = 1.0f / sum;
                    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vla);
                    int u = 0;
                    for (; u + 1 <= a->pos; u += 2) {
                        float w0 = sc[u] * inv, w1 = sc[u + 1] * inv;
                        acc = __riscv_vfmacc_vf_f32m4(acc, w0, LOADV(u), vla);
                        acc = __riscv_vfmacc_vf_f32m4(acc, w1, LOADV(u + 1), vla);
                    }
                    for (; u <= a->pos; ++u) {
                        float w = sc[u] * inv;
                        acc = __riscv_vfmacc_vf_f32m4(acc, w, LOADV(u), vla);
                    }
                    __riscv_vse32_v_f32m4(g_att + h * HD, acc, vla);
#undef LOADK
#undef LOADV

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
