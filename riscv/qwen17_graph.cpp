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
#include <atomic>
#include <riscv_vector.h>
#include "argmax_rvv.h"

extern "C" void * dense_prefill_stream2();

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

// wave 55: cross-stream sense-reversing barrier for dual-cluster decode
// (same structure as qwen_graph wave 54).  Each A100 cluster runs a Grid{4}
// closure on its own 4-core spert stream; the barrier rendezvous all 8
// workers between the stages that share g_q/g_k/g_v/g_att/g_g/a->x.
struct XSync {
    alignas(64) std::atomic<uint32_t> cnt{0};
    alignas(64) std::atomic<uint32_t> gen{0};
    std::atomic<int> abort{0};
    void reset() {
        cnt.store(0, std::memory_order_seq_cst);
        gen.store(0, std::memory_order_seq_cst);
        abort.store(0, std::memory_order_seq_cst);
    }
    inline bool wait(int nt) {
        uint32_t g = gen.load(std::memory_order_acquire);
        if (cnt.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)(nt - 1)) {
            cnt.store(0, std::memory_order_seq_cst);
            gen.store(g + 1, std::memory_order_release);
            return true;
        }
        while (gen.load(std::memory_order_acquire) == g) {
            if (abort.load(std::memory_order_relaxed)) return false;
        }
        return true;
    }
};
static XSync g_xsync;
static int g_decode_dual = 1;  // wave 55: dual-cluster decode default on
static int g_localhead = 1;  // wave 62: per-worker local head stage default on (bitwise via rmsnorm_w62_q/k); env TL_DECODE_LOCALHEAD=0 disables

static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

// wave 62: bit-exact explicit RVV rmsnorm/rope for the per-worker local head
// stage (HD = 128).  At the new loop shape GCC compiled the inlined rmsnorm and
// rope with different arithmetic than the wave-54/60 stream-0 call site; these
// reproduce the old-path bits exactly (matched against unperturbed KC cache
// values over 16 positions x 8 K heads, and full-model logits md5 vs the
// wave-61 library at N=128/512/1024).  rmsnorm sum = ((c1^2 + c0^2) + c2^2) +
// c3^2 (32-lane e32m8 vfmul + 3 vfmacc), vfredusum, r = 1/sqrt(fma(sum, 1/128,
// 1e-6)); q output chunks 0-2 use (x*r)*w, chunk 3 uses (r*w)*x; k output uses
// (x*r)*w for every chunk.

// wave 62 rope (HD = 128): t = rnd(b*s); out0 = fma(a, c, -t); t2 = rnd(a*s);
// out1 = fma(b, c, t2).  Matches the old-path codegen at pos = 1..15.
static inline void rope_w62(float * v, int pos, const float * cosT, const float * sinT) {
    const int half = 64;
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(half - d));
        vfloat32m2_t a = __riscv_vle32_v_f32m2(v + d, vl);
        vfloat32m2_t b = __riscv_vle32_v_f32m2(v + half + d, vl);
        vfloat32m2_t c = __riscv_vle32_v_f32m2(cs + d, vl);
        vfloat32m2_t s = __riscv_vle32_v_f32m2(sn + d, vl);
        vfloat32m2_t bs = __riscv_vfmul_vv_f32m2(b, s, vl);
        vfloat32m2_t r0 = __riscv_vfmacc_vv_f32m2(__riscv_vfneg_v_f32m2(bs, vl), a, c, vl);
        vfloat32m2_t as = __riscv_vfmul_vv_f32m2(a, s, vl);
        vfloat32m2_t r1 = __riscv_vfmacc_vv_f32m2(as, b, c, vl);
        __riscv_vse32_v_f32m2(v + d, r0, vl);
        __riscv_vse32_v_f32m2(v + half + d, r1, vl);
        d += (int)vl;
    }
}
static inline void rmsnorm_w62_q(const float * __restrict x, const float * __restrict w,
                                 float * __restrict y) {
    const size_t vl = 32;
    vfloat32m8_t c0 = __riscv_vle32_v_f32m8(x + 0, vl);
    vfloat32m8_t c1 = __riscv_vle32_v_f32m8(x + 32, vl);
    vfloat32m8_t c2 = __riscv_vle32_v_f32m8(x + 64, vl);
    vfloat32m8_t c3 = __riscv_vle32_v_f32m8(x + 96, vl);
    vfloat32m8_t s = __riscv_vfmul_vv_f32m8(c1, c1, vl);
    s = __riscv_vfmacc_vv_f32m8(s, c0, c0, vl);
    s = __riscv_vfmacc_vv_f32m8(s, c2, c2, vl);
    s = __riscv_vfmacc_vv_f32m8(s, c3, c3, vl);
    vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t r1 = __riscv_vfredusum_vs_f32m8_f32m1(s, z, vl);
    float ssum = __riscv_vfmv_f_s_f32m1_f32(r1);
    float r = 1.0f / sqrtf(fmaf(ssum, 1.0f / 128.0f, 1e-6f));
    vfloat32m8_t vr = __riscv_vfmv_v_f_f32m8(r, vl);
    vfloat32m8_t res;
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c0, vr, vl), __riscv_vle32_v_f32m8(w + 0, vl), vl);
    __riscv_vse32_v_f32m8(y + 0, res, vl);
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c1, vr, vl), __riscv_vle32_v_f32m8(w + 32, vl), vl);
    __riscv_vse32_v_f32m8(y + 32, res, vl);
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c2, vr, vl), __riscv_vle32_v_f32m8(w + 64, vl), vl);
    __riscv_vse32_v_f32m8(y + 64, res, vl);
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(vr, __riscv_vle32_v_f32m8(w + 96, vl), vl), c3, vl);
    __riscv_vse32_v_f32m8(y + 96, res, vl);
}
static inline void rmsnorm_w62_k(const float * __restrict x, const float * __restrict w,
                                 float * __restrict y) {
    const size_t vl = 32;
    vfloat32m8_t c0 = __riscv_vle32_v_f32m8(x + 0, vl);
    vfloat32m8_t c1 = __riscv_vle32_v_f32m8(x + 32, vl);
    vfloat32m8_t c2 = __riscv_vle32_v_f32m8(x + 64, vl);
    vfloat32m8_t c3 = __riscv_vle32_v_f32m8(x + 96, vl);
    vfloat32m8_t s = __riscv_vfmul_vv_f32m8(c1, c1, vl);
    s = __riscv_vfmacc_vv_f32m8(s, c0, c0, vl);
    s = __riscv_vfmacc_vv_f32m8(s, c2, c2, vl);
    s = __riscv_vfmacc_vv_f32m8(s, c3, c3, vl);
    vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t r1 = __riscv_vfredusum_vs_f32m8_f32m1(s, z, vl);
    float ssum = __riscv_vfmv_f_s_f32m1_f32(r1);
    float r = 1.0f / sqrtf(fmaf(ssum, 1.0f / 128.0f, 1e-6f));
    vfloat32m8_t vr = __riscv_vfmv_v_f_f32m8(r, vl);
    vfloat32m8_t res;
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c0, vr, vl), __riscv_vle32_v_f32m8(w + 0, vl), vl);
    __riscv_vse32_v_f32m8(y + 0, res, vl);
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c1, vr, vl), __riscv_vle32_v_f32m8(w + 32, vl), vl);
    __riscv_vse32_v_f32m8(y + 32, res, vl);
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c2, vr, vl), __riscv_vle32_v_f32m8(w + 64, vl), vl);
    __riscv_vse32_v_f32m8(y + 64, res, vl);
    res = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(c3, vr, vl), __riscv_vle32_v_f32m8(w + 96, vl), vl);
    __riscv_vse32_v_f32m8(y + 96, res, vl);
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
static float g_xn[8][HID];
static float g_q[NH * HD], g_k[NKV * HD], g_v[NKV * HD], g_att[NH * HD];
static float g_g[FF], g_u[FF], g_o[HID], g_d[HID];
static float g_sc[8][8192];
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

#ifndef TL_KV16_OFF
using TL_DECODE_KV_T = _Float16;
static inline vfloat32m4_t w45_ldkv(const _Float16 * p, size_t vl) {
    return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p, vl), vl);
}
#else
using TL_DECODE_KV_T = float;
static inline vfloat32m4_t w45_ldkv(const float * p, size_t vl) {
    return __riscv_vle32_v_f32m4(p, vl);
}
#endif

// wave 45: decode attention group.  Old loop h = ith, ith+4 read the same KV
// head from two workers and loaded K/V once per q head.  Contiguous head
// ranges keep one worker on each KV run, and the pair function feeds two q
// heads from one K/V load.  Every head keeps its exact per-key op order, so
// the output is bitwise equal to the per-head loop.
static inline float w45_softmax_inv(float * sc, float mx, int pos) {
#ifndef TL_KV16_OFF
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    for (int t2 = 0; t2 <= pos; t2 += 128) {
        size_t vlx = __riscv_vsetvl_e32m4((size_t)(pos + 1 - t2));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(sc + t2, vlx);
        vfloat32m4_t e = vexp32(__riscv_vfsub_vf_f32m4(x, mx, vlx), vlx);
        __riscv_vse32_v_f32m4(sc + t2, e, vlx);
        vsum = __riscv_vfredusum_vs_f32m4_f32m1(e, vsum, vlx);
    }
    float sum = __riscv_vfmv_f_s_f32m1_f32(vsum);
#else
    float sum = 0.0f;
    for (int t2 = 0; t2 <= pos; ++t2) { sc[t2] = expf(sc[t2] - mx); sum += sc[t2]; }
#endif
    return 1.0f / sum;
}

static inline void decode_attn_one(const float * qbase, int h,
                                   const TL_DECODE_KV_T * kbase, const TL_DECODE_KV_T * vbase,
                                   float * attbase, float * sc, int pos,
                                   size_t vla, size_t vlkv) {
    const float * qh = qbase + (size_t)h * HD;
    float mx = -1e30f;
    vfloat32m4_t qv = __riscv_vle32_v_f32m4(qh, vla);
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    int t = 0;
    for (; t + 1 <= pos; t += 2) {
        vfloat32m4_t k0 = w45_ldkv(kbase + (size_t)t * HD, vlkv);
        vfloat32m4_t k1 = w45_ldkv(kbase + (size_t)(t + 1) * HD, vlkv);
        vfloat32m4_t p0 = __riscv_vfmul_vv_f32m4(qv, k0, vla);
        vfloat32m4_t p1 = __riscv_vfmul_vv_f32m4(qv, k1, vla);
        float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p0, seed, vla));
        float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p1, seed, vla));
        sc[t] = s0 * 0.08838834764831845f;
        sc[t + 1] = s1 * 0.08838834764831845f;
        if (sc[t] > mx) mx = sc[t];
        if (sc[t + 1] > mx) mx = sc[t + 1];
    }
    for (; t <= pos; ++t) {
        vfloat32m4_t kv = w45_ldkv(kbase + (size_t)t * HD, vlkv);
        vfloat32m4_t pr = __riscv_vfmul_vv_f32m4(qv, kv, vla);
        float s = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(pr, seed, vla));
        sc[t] = s * 0.08838834764831845f;
        if (sc[t] > mx) mx = sc[t];
    }
    float inv = w45_softmax_inv(sc, mx, pos);
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vla);
    int u = 0;
    for (; u + 1 <= pos; u += 2) {
        float w0 = sc[u] * inv, w1 = sc[u + 1] * inv;
        acc = __riscv_vfmacc_vf_f32m4(acc, w0, w45_ldkv(vbase + (size_t)u * HD, vlkv), vla);
        acc = __riscv_vfmacc_vf_f32m4(acc, w1, w45_ldkv(vbase + (size_t)(u + 1) * HD, vlkv), vla);
    }
    for (; u <= pos; ++u) {
        float w = sc[u] * inv;
        acc = __riscv_vfmacc_vf_f32m4(acc, w, w45_ldkv(vbase + (size_t)u * HD, vlkv), vla);
    }
    __riscv_vse32_v_f32m4(attbase + (size_t)h * HD, acc, vla);
}

static inline void decode_attn_pair(const float * qbase, int h0, int h1,
                                    const TL_DECODE_KV_T * kbase, const TL_DECODE_KV_T * vbase,
                                    float * attbase, float * sc0, float * sc1, int pos,
                                    size_t vla, size_t vlkv) {
    vfloat32m4_t qv0 = __riscv_vle32_v_f32m4(qbase + (size_t)h0 * HD, vla);
    vfloat32m4_t qv1 = __riscv_vle32_v_f32m4(qbase + (size_t)h1 * HD, vla);
    float mx0 = -1e30f, mx1 = -1e30f;
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    int t = 0;
    for (; t + 1 <= pos; t += 2) {
        vfloat32m4_t k0 = w45_ldkv(kbase + (size_t)t * HD, vlkv);
        vfloat32m4_t k1 = w45_ldkv(kbase + (size_t)(t + 1) * HD, vlkv);
        vfloat32m4_t p0 = __riscv_vfmul_vv_f32m4(qv0, k0, vla);
        vfloat32m4_t p1 = __riscv_vfmul_vv_f32m4(qv0, k1, vla);
        float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p0, seed, vla));
        float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p1, seed, vla));
        sc0[t] = s0 * 0.08838834764831845f;
        sc0[t + 1] = s1 * 0.08838834764831845f;
        if (sc0[t] > mx0) mx0 = sc0[t];
        if (sc0[t + 1] > mx0) mx0 = sc0[t + 1];
        vfloat32m4_t p2 = __riscv_vfmul_vv_f32m4(qv1, k0, vla);
        vfloat32m4_t p3 = __riscv_vfmul_vv_f32m4(qv1, k1, vla);
        float s2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p2, seed, vla));
        float s3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p3, seed, vla));
        sc1[t] = s2 * 0.08838834764831845f;
        sc1[t + 1] = s3 * 0.08838834764831845f;
        if (sc1[t] > mx1) mx1 = sc1[t];
        if (sc1[t + 1] > mx1) mx1 = sc1[t + 1];
    }
    for (; t <= pos; ++t) {
        vfloat32m4_t kv = w45_ldkv(kbase + (size_t)t * HD, vlkv);
        vfloat32m4_t pr0 = __riscv_vfmul_vv_f32m4(qv0, kv, vla);
        float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(pr0, seed, vla));
        sc0[t] = s0 * 0.08838834764831845f;
        if (sc0[t] > mx0) mx0 = sc0[t];
        vfloat32m4_t pr1 = __riscv_vfmul_vv_f32m4(qv1, kv, vla);
        float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(pr1, seed, vla));
        sc1[t] = s1 * 0.08838834764831845f;
        if (sc1[t] > mx1) mx1 = sc1[t];
    }
    float inv0 = w45_softmax_inv(sc0, mx0, pos);
    float inv1 = w45_softmax_inv(sc1, mx1, pos);
    vfloat32m4_t acc0 = __riscv_vfmv_v_f_f32m4(0.0f, vla);
    vfloat32m4_t acc1 = __riscv_vfmv_v_f_f32m4(0.0f, vla);
    int u = 0;
    for (; u + 1 <= pos; u += 2) {
        vfloat32m4_t v0 = w45_ldkv(vbase + (size_t)u * HD, vlkv);
        vfloat32m4_t v1 = w45_ldkv(vbase + (size_t)(u + 1) * HD, vlkv);
        float w00 = sc0[u] * inv0, w01 = sc0[u + 1] * inv0;
        float w10 = sc1[u] * inv1, w11 = sc1[u + 1] * inv1;
        acc0 = __riscv_vfmacc_vf_f32m4(acc0, w00, v0, vla);
        acc0 = __riscv_vfmacc_vf_f32m4(acc0, w01, v1, vla);
        acc1 = __riscv_vfmacc_vf_f32m4(acc1, w10, v0, vla);
        acc1 = __riscv_vfmacc_vf_f32m4(acc1, w11, v1, vla);
    }
    for (; u <= pos; ++u) {
        vfloat32m4_t v = w45_ldkv(vbase + (size_t)u * HD, vlkv);
        float w0 = sc0[u] * inv0, w1 = sc1[u] * inv1;
        acc0 = __riscv_vfmacc_vf_f32m4(acc0, w0, v, vla);
        acc1 = __riscv_vfmacc_vf_f32m4(acc1, w1, v, vla);
    }
    __riscv_vse32_v_f32m4(attbase + (size_t)h0 * HD, acc0, vla);
    __riscv_vse32_v_f32m4(attbase + (size_t)h1 * HD, acc1, vla);
}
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
    if (a_row * 8 > g_qa_bytes) {
        free(g_qa);
        g_qa_bytes = a_row * 8;
        g_qa = (uint8_t *)aligned_alloc(64, g_qa_bytes);
    }

    if (const char * e = getenv("TL_DECODE_DUAL")) g_decode_dual = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_DECODE_LOCALHEAD")) g_localhead = atoi(e) ? 1 : 0;
    spert::Stream * st2 = (spert::Stream *)dense_prefill_stream2();
    if (g_decode_dual && st2) {
        g_xsync.reset();
        auto dual_kernel = [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
                              int side, XSync * xs) {
            const uint32_t pid = ctx->program_id(0);
            const int gw = side * 4 + (int)pid;
            uint8_t * qai = qa + (size_t)gw * a_row;
            auto tsplit = [&](int N, int & n0, int & n1) {
                const int nt = N / 32;
                const int t0 = (nt * 50 + 50) / 100;  // wave 56: 50/50 column split
                int tbeg, tcnt;
                if (side == 0) {
                    const int per = (t0 + 3) / 4;
                    tbeg = (int)pid * per;
                    tcnt = std::min(per, std::max(0, t0 - tbeg));
                } else {
                    const int t1 = nt - t0;
                    const int per = (t1 + 3) / 4;
                    tbeg = t0 + (int)pid * per;
                    tcnt = std::min(per, std::max(0, nt - tbeg));
                }
                if (tcnt < 0) tcnt = 0;
                n0 = tbeg * 32;
                n1 = (tbeg + tcnt) * 32;
            };
            auto gemv8 = [&](const void * w, const float * xin, float * y, int N, int K) {
                (void)xin;
                int n0, n1;
                tsplit(N, n0, n1);
                if (n1 <= n0) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, y + n0, 1,
                                                         (size_t)(n1 - n0), K / 32, N);
            };
            for (int l = 0; l < NL; ++l) {
                rmsnorm(a->x, a->an[l], g_xn[gw], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[gw], HID, qai);
                gemv8(a->wq[l], g_xn[gw], g_q, NH * HD, HID);
                gemv8(a->wk[l], g_xn[gw], g_k, NKV * HD, HID);
                gemv8(a->wv[l], g_xn[gw], g_v, NKV * HD, HID);
                if (!xs->wait(8)) return;
                // wave 55: head stage stays on stream 0 with the single-stream loop
                // shape (same GCC rmsnorm reduction order as the old path).
                if (side == 0) {
                    for (int h = (int)pid; h < NH; h += 4) {
                        rmsnorm(g_q + h * HD, a->qn[l], g_q + h * HD, HD, 1e-6f);
                        rope(g_q + h * HD, HD, a->pos, a->cosT, a->sinT);
                    }
                    for (int h = (int)pid; h < NKV; h += 4) {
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
                }
                if (!xs->wait(8)) return;
                const size_t vla = __riscv_vsetvl_e32m4((size_t)HD);
#ifndef TL_KV16_OFF
                const size_t vlkv = __riscv_vsetvl_e16m2((size_t)HD);
#else
                const size_t vlkv = vla;
#endif
                {
                    // wave 55: balanced contiguous q-head range per worker.
                    const int nkvg = NH / NKV;
                    const int hbeg = (NH * gw) / 8;
                    const int hend = (NH * (gw + 1)) / 8;
                    for (int h = hbeg; h < hend; ) {
                        const int kvh = h / nkvg;
                        const int lim = std::min(hend, (kvh + 1) * nkvg);
                        const TL_DECODE_KV_T * kbase;
                        const TL_DECODE_KV_T * vbase;
#ifndef TL_KV16_OFF
                        kbase = a->KC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                        vbase = a->VC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
#else
                        kbase = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                        vbase = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
#endif
                        if (h + 1 < lim) {
                            float * sc0 = g_sc[gw];
                            float * sc1 = g_sc[gw] + a->maxT;
                            decode_attn_pair(g_q, h, h + 1, kbase, vbase, g_att,
                                             sc0, sc1, a->pos, vla, vlkv);
                            h += 2;
                        } else {
                            decode_attn_one(g_q, h, kbase, vbase, g_att,
                                            g_sc[gw], a->pos, vla, vlkv);
                            h += 1;
                        }
                    }
                }
                if (!xs->wait(8)) return;
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_att, NH * HD, qai);
                {
                    int n0, n1;
                    tsplit(HID, n0, n1);
                    if (n1 > n0) {
                        gemv8(a->wo[l], g_att, g_o, HID, NH * HD);
                        for (int i = n0; i < n1; ++i) a->x[i] += g_o[i];
                    }
                }
                if (!xs->wait(8)) return;
                rmsnorm(a->x, a->fn[l], g_xn[gw], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[gw], HID, qai);
                gemv8(a->wg[l], g_xn[gw], g_g, FF, HID);
                gemv8(a->wu[l], g_xn[gw], g_u, FF, HID);
                {
                    int n0, n1;
                    tsplit(FF, n0, n1);
                    if (n1 > n0)
                        for (int i = n0; i < n1; ++i)
                            g_g[i] = (g_g[i] / (1.0f + expf(-g_g[i]))) * g_u[i];
                }
                if (!xs->wait(8)) return;
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_g, FF, qai);
                {
                    int n0, n1;
                    tsplit(HID, n0, n1);
                    if (n1 > n0) {
                        gemv8(a->wd[l], g_g, g_d, HID, FF);
                        for (int i = n0; i < n1; ++i) a->x[i] += g_d[i];
                    }
                }
                if (!xs->wait(8)) return;
            }
            rmsnorm(a->x, a->nf, g_xn[gw], HID, 1e-6f);
            spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[gw], HID, qai);
            gemv8(a->lm, g_xn[gw], a->logits, VOCAB, HID);
            if (!xs->wait(8)) return;
            if (gw == 0) {
                int best = tlrv::argmax_f32(a->logits, VOCAB);
                a->logits[VOCAB] = (float)best;
            }
        };
        auto dual_kernel_new = [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
                              int side, XSync * xs) {
            const uint32_t pid = ctx->program_id(0);
            const int gw = side * 4 + (int)pid;
            uint8_t * qai = qa + (size_t)gw * a_row;
            auto tsplit = [&](int N, int & n0, int & n1) {
                const int nt = N / 32;
                const int t0 = (nt * 50 + 50) / 100;  // wave 56: 50/50 column split
                int tbeg, tcnt;
                if (side == 0) {
                    const int per = (t0 + 3) / 4;
                    tbeg = (int)pid * per;
                    tcnt = std::min(per, std::max(0, t0 - tbeg));
                } else {
                    const int t1 = nt - t0;
                    const int per = (t1 + 3) / 4;
                    tbeg = t0 + (int)pid * per;
                    tcnt = std::min(per, std::max(0, nt - tbeg));
                }
                if (tcnt < 0) tcnt = 0;
                n0 = tbeg * 32;
                n1 = (tbeg + tcnt) * 32;
            };
            auto gemv8 = [&](const void * w, const float * xin, float * y, int N, int K) {
                (void)xin;
                int n0, n1;
                tsplit(N, n0, n1);
                if (n1 <= n0) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, y + n0, 1,
                                                         (size_t)(n1 - n0), K / 32, N);
            };
            for (int l = 0; l < NL; ++l) {
                rmsnorm(a->x, a->an[l], g_xn[gw], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[gw], HID, qai);
                gemv8(a->wq[l], g_xn[gw], g_q, NH * HD, HID);
                gemv8(a->wk[l], g_xn[gw], g_k, NKV * HD, HID);
                gemv8(a->wv[l], g_xn[gw], g_v, NKV * HD, HID);
                {
                    // wave 61: NKV=8 graphs: worker gw's qkv column slice is exactly
                    // its own q heads (NH/8) and its own KV head, so the head stage
                    // runs locally on all 8 workers and attention follows without a
                    // cross-stream wait (two head-stage barriers removed).
                    const int hb = (NH * gw) / 8;
                    const int he = (NH * (gw + 1)) / 8;
                    for (int h = hb; h < he; ++h) {
                        rmsnorm_w62_q(g_q + h * HD, a->qn[l], g_q + h * HD);
                        rope_w62(g_q + h * HD, a->pos, a->cosT, a->sinT);
                    }
                    const int kvh = gw;
                    rmsnorm_w62_k(g_k + kvh * HD, a->kn[l], g_k + kvh * HD);
                    rope_w62(g_k + kvh * HD, a->pos, a->cosT, a->sinT);
#ifndef TL_KV16_DROP32
                    memcpy(a->KC + (((size_t)l * NKV + kvh) * a->maxT + a->pos) * HD, g_k + kvh * HD, HD * sizeof(float));
                    memcpy(a->VC + (((size_t)l * NKV + kvh) * a->maxT + a->pos) * HD, g_v + kvh * HD, HD * sizeof(float));
#endif
#ifndef TL_KV16_OFF
                    f32_to_f16_v(a->KC16 + (((size_t)l * NKV + kvh) * a->maxT + a->pos) * HD, g_k + kvh * HD, HD);
                    f32_to_f16_v(a->VC16 + (((size_t)l * NKV + kvh) * a->maxT + a->pos) * HD, g_v + kvh * HD, HD);
#endif
                }
                const size_t vla = __riscv_vsetvl_e32m4((size_t)HD);
#ifndef TL_KV16_OFF
                const size_t vlkv = __riscv_vsetvl_e16m2((size_t)HD);
#else
                const size_t vlkv = vla;
#endif
                {
                    // wave 55: balanced contiguous q-head range per worker.
                    const int nkvg = NH / NKV;
                    const int hbeg = (NH * gw) / 8;
                    const int hend = (NH * (gw + 1)) / 8;
                    for (int h = hbeg; h < hend; ) {
                        const int kvh = h / nkvg;
                        const int lim = std::min(hend, (kvh + 1) * nkvg);
                        const TL_DECODE_KV_T * kbase;
                        const TL_DECODE_KV_T * vbase;
#ifndef TL_KV16_OFF
                        kbase = a->KC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                        vbase = a->VC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
#else
                        kbase = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                        vbase = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
#endif
                        if (h + 1 < lim) {
                            float * sc0 = g_sc[gw];
                            float * sc1 = g_sc[gw] + a->maxT;
                            decode_attn_pair(g_q, h, h + 1, kbase, vbase, g_att,
                                             sc0, sc1, a->pos, vla, vlkv);
                            h += 2;
                        } else {
                            decode_attn_one(g_q, h, kbase, vbase, g_att,
                                            g_sc[gw], a->pos, vla, vlkv);
                            h += 1;
                        }
                    }
                }
                if (!xs->wait(8)) return;
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_att, NH * HD, qai);
                {
                    int n0, n1;
                    tsplit(HID, n0, n1);
                    if (n1 > n0) {
                        gemv8(a->wo[l], g_att, g_o, HID, NH * HD);
                        for (int i = n0; i < n1; ++i) a->x[i] += g_o[i];
                    }
                }
                if (!xs->wait(8)) return;
                rmsnorm(a->x, a->fn[l], g_xn[gw], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[gw], HID, qai);
                gemv8(a->wg[l], g_xn[gw], g_g, FF, HID);
                gemv8(a->wu[l], g_xn[gw], g_u, FF, HID);
                {
                    int n0, n1;
                    tsplit(FF, n0, n1);
                    if (n1 > n0)
                        for (int i = n0; i < n1; ++i)
                            g_g[i] = (g_g[i] / (1.0f + expf(-g_g[i]))) * g_u[i];
                }
                if (!xs->wait(8)) return;
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_g, FF, qai);
                {
                    int n0, n1;
                    tsplit(HID, n0, n1);
                    if (n1 > n0) {
                        gemv8(a->wd[l], g_g, g_d, HID, FF);
                        for (int i = n0; i < n1; ++i) a->x[i] += g_d[i];
                    }
                }
                if (!xs->wait(8)) return;
            }
            rmsnorm(a->x, a->nf, g_xn[gw], HID, 1e-6f);
            spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[gw], HID, qai);
            gemv8(a->lm, g_xn[gw], a->logits, VOCAB, HID);
            if (!xs->wait(8)) return;
            if (gw == 0) {
                int best = tlrv::argmax_f32(a->logits, VOCAB);
                a->logits[VOCAB] = (float)best;
            }
        };
        // wave 61: two separately compiled kernels so the lh=0 arm keeps the
        // wave-54/55 codegen bit for bit; lh=1 runs the per-worker head stage.
        if (g_localhead) {
            auto f0 = st->launch(spert::Grid{4u}, dual_kernel_new, &a, g_qa, a_row, 0, &g_xsync);
            auto f1 = st2->launch(spert::Grid{4u}, dual_kernel_new, &a, g_qa, a_row, 1, &g_xsync);
            if (!f0.valid() || !f1.valid()) {
                g_xsync.abort.store(1, std::memory_order_relaxed);
                if (f0.valid()) f0.sync();
                if (f1.valid()) f1.sync();
            } else {
                f0.sync();
                f1.sync();
                return 0;
            }
        } else {
            auto f0 = st->launch(spert::Grid{4u}, dual_kernel, &a, g_qa, a_row, 0, &g_xsync);
            auto f1 = st2->launch(spert::Grid{4u}, dual_kernel, &a, g_qa, a_row, 1, &g_xsync);
            if (!f0.valid() || !f1.valid()) {
                // A stream failed to admit: stop the running tiles at their first
                // barrier (before any KV/x mutation) and fall through to the
                // single-stream path below.
                g_xsync.abort.store(1, std::memory_order_relaxed);
                if (f0.valid()) f0.sync();
                if (f1.valid()) f1.sync();
            } else {
                f0.sync();
                f1.sync();
                return 0;
            }
        }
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
                const int nkvg = NH / NKV;
                const int hper = NH / 4;
                const int hbeg = (int)ith * hper;
                const int hend = hbeg + hper;
#ifndef TL_KV16_OFF
                const size_t vlkv = __riscv_vsetvl_e16m2((size_t)HD);
#else
                const size_t vlkv = vla;
#endif
                for (int h = hbeg; h < hend; ) {
                    const int kvh = h / nkvg;
                    const int lim = std::min(hend, (kvh + 1) * nkvg);
                    const TL_DECODE_KV_T * kbase;
                    const TL_DECODE_KV_T * vbase;
#ifndef TL_KV16_OFF
                    kbase = a->KC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    vbase = a->VC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
#else
                    kbase = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    vbase = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
#endif
                    if (h + 1 < lim) {
                        float * sc0 = g_sc[ith];
                        float * sc1 = g_sc[ith] + a->maxT;
                        decode_attn_pair(g_q, h, h + 1, kbase, vbase, g_att,
                                         sc0, sc1, a->pos, vla, vlkv);
                        h += 2;
                    } else {
                        decode_attn_one(g_q, h, kbase, vbase, g_att,
                                        g_sc[ith], a->pos, vla, vlkv);
                        h += 1;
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
                int best = tlrv::argmax_f32(a->logits, VOCAB);
                a->logits[VOCAB] = (float)best;
            }
        },
        &a, g_qa, a_row);
    fut.sync();
    return 0;
}

extern "C" void qwen17_decode_set_dual(int m) { qg17::g_decode_dual = m ? 1 : 0; }
extern "C" int qwen17_decode_get_dual() { return qg17::g_decode_dual; }
extern "C" void qwen17_decode_set_localhead(int m) { qg17::g_localhead = m ? 1 : 0; }
extern "C" int qwen17_decode_get_localhead() { return qg17::g_localhead; }
