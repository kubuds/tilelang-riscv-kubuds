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
#include <cstdio>
#include <ctime>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <atomic>
#include <cblas.h>
#include <riscv_vector.h>
#include "argmax_rvv.h"
#include "x100_ffn.h"

namespace qg {
enum { NL = 28, HID = 1024, NH = 16, NKV = 8, HD = 128, FF = 3072, VOCAB = 151936 };
struct Args {
    const void * wq[NL], * wk[NL], * wv[NL], * wo[NL], * wg[NL], * wu[NL], * wd[NL];
    const float * an[NL], * fn[NL], * qn[NL], * kn[NL];
    const float * nf, * cosT, * sinT;
    const void * lm;
    float * x, * KC, * VC, * logits;
    _Float16 * KC16, * VC16;   // wave 35: fp16 mirror read by the decode attention
    int pos, maxT;
};

// wave 54: cross-stream sense-reversing barrier for dual-cluster decode.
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
static int g_decode_dual = 1;  // wave 54: dual-cluster decode default on (env TL_DECODE_DUAL / setter)
static int g_localhead = 1;  // wave 62: per-worker local head stage default on (bitwise via rmsnorm_w62_q/k); env TL_DECODE_LOCALHEAD=0 disables

// wave 35: vector exp for the decode softmax (same degree-5 2^f polynomial as
// the prefill attention kernel; expf's scalar loop cost ~1.5 ms/token at
// pos=1024 across 28 layers).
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

// silu(x) * u over n elements, RVV, m4 strips. exp(-x) uses range reduction
// (k = rne(-x*log2e), r = -x - k*ln2, 6th-order Taylor, 2^k by exponent bits);
// measured max rel error 7.7e-7 vs expf, 7.8x faster scalar (X100, 1M elems).
static void silu_mul_v(float * __restrict g, const float * __restrict u, int n) {
    const float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(g + i, vl);
        vfloat32m4_t uu = __riscv_vle32_v_f32m4(u + i, vl);
        vfloat32m4_t t = __riscv_vfneg_v_f32m4(x, vl);
        vfloat32m4_t kl = __riscv_vfmul_vf_f32m4(t, L2E, vl);
        kl = __riscv_vfmax_vf_f32m4(kl, -126.0f, vl);
        kl = __riscv_vfmin_vf_f32m4(kl, 126.0f, vl);
        vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4(kl, vl);
        vfloat32m4_t kf = __riscv_vfcvt_f_x_v_f32m4(ki, vl);
        vfloat32m4_t r = __riscv_vfsub_vv_f32m4(t, __riscv_vfmul_vf_f32m4(kf, LN2, vl), vl);
        vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 720.0f, vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 120.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 24.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 6.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(0.5f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
        ki = __riscv_vadd_vx_i32m4(ki, 127, vl);
        ki = __riscv_vsll_vx_i32m4(ki, 23, vl);
        vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(ki), vl);
        vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
        vfloat32m4_t sig = __riscv_vfrdiv_vf_f32m4(den, 1.0f, vl);
        __riscv_vse32_v_f32m4(g + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl), vl);
        i += (int)vl;
    }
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

// wave 12: RVV versions of the prefill q/k head stage. The scalar loop measured
// 1.64 us per (head, token) on an A100 core; the vector versions bring the whole
// 28-layer stage from 145 ms (4 workers, bench/w12_qhead_probe2 mode 0) to
// 61 ms with the fp32 Q copy and 26 ms without it (mode 1/2).
static inline void rmsnorm_v(const float * __restrict x, const float * __restrict w,
                             float * __restrict y, int n, float eps) {
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)n + eps);
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t wv = __riscv_vle32_v_f32m4(w + i, vl);
        __riscv_vse32_v_f32m4(y + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v, r, vl), wv, vl), vl);
        i += (int)vl;
    }
}
static inline void rope_v(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    const int half = hd / 2;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(half - d));
        vfloat32m2_t av = __riscv_vle32_v_f32m2(v + d, vl);
        vfloat32m2_t bv = __riscv_vle32_v_f32m2(v + half + d, vl);
        vfloat32m2_t c = __riscv_vle32_v_f32m2(cosT + (size_t)pos * half + d, vl);
        vfloat32m2_t s = __riscv_vle32_v_f32m2(sinT + (size_t)pos * half + d, vl);
        __riscv_vse32_v_f32m2(v + d,
            __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(av, c, vl), __riscv_vfmul_vv_f32m2(bv, s, vl), vl), vl);
        __riscv_vse32_v_f32m2(v + half + d,
            __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(av, s, vl), __riscv_vfmul_vv_f32m2(bv, c, vl), vl), vl);
        d += (int)vl;
    }
}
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
// wave 59: x[i] += (float)y[i] for an f16 o_proj/down GEMM staging row.
static inline void residual_add_f16_v(float * __restrict x, const _Float16 * __restrict y, int n) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t xv = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t yv = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(y + i, vl), vl);
        __riscv_vse32_v_f32m4(x + i, __riscv_vfadd_vv_f32m4(xv, yv, vl), vl);
        i += (int)vl;
    }
}

// wave 30: two-pass q/k head stage.  Pass 1 is the rmsnorm_v reduction loop
// verbatim (same chunk order and vfredusum chain, so the scale is bitwise
// equal); pass 2 fuses the weight scale, rope and the head-major fp16/fp32
// stores, so the fp32 staging round trip and the separate rope / f16 passes
// disappear.  out32 may be null.  Element ops are the same intrinsics in the
// same order as rmsnorm_v + rope_v + f32_to_f16_v, so the bytes are identical.
static inline void qk_head_2pass(const float * __restrict x, const float * __restrict w,
                                 const float * __restrict cosT, const float * __restrict sinT,
                                 int pos, _Float16 * __restrict out16, float * __restrict out32,
                                 _Float16 * __restrict out16b = nullptr) {
    const int half = HD / 2;
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    int i = 0;
    while (i < HD) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(HD - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)HD + 1e-6f);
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
        vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vl);
        vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vl);
        __riscv_vse16_v_f16m2(out16 + d, oa16, vl);
        __riscv_vse16_v_f16m2(out16 + half + d, ob16, vl);
        if (out16b) {
            __riscv_vse16_v_f16m2(out16b + d, oa16, vl);
            __riscv_vse16_v_f16m2(out16b + half + d, ob16, vl);
        }
        d += (int)vl;
    }
}

// wave 57: f16 Q/K/V GEMM outputs written straight into their final head-major
// f16 homes (pqh / KC16 / VC16) per head; the q/k head stages run in place.
// m16_gemm_x16 narrows its f32 accumulators with the same vfncvt that the old
// f32_to_f16_v applied to V, and qk_head_2pass16 widens the f16 row once before
// running the exact qk_head_2pass arithmetic (only Q/K input rounding changes).
static inline void qk_head_2pass16(const _Float16 * __restrict x, const float * __restrict w,
                                   const float * __restrict cosT, const float * __restrict sinT,
                                   int pos, _Float16 * __restrict out16, float * __restrict out32)
{
    const int half = HD / 2;
    // wave 57: one 128-lane widen per head.  The whole 128-element row is one
    // e32m4 register on A100; scale*weight are applied at full width and the
    // second half is shifted down for the rope pair (lane-wise ops are the same
    // intrinsics in the same order as qk_head_2pass, so the bytes are identical).
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    size_t vl = __riscv_vsetvl_e16m2((size_t)HD);
    vfloat32m4_t row = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x, vl), vl);
    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row, row, vl), red, vl);
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)HD + 1e-6f);
    vfloat32m4_t nw = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(row, r, vl),
                                             __riscv_vle32_v_f32m4(w, vl), vl);
    const size_t vlh = __riscv_vsetvl_e32m4((size_t)half);
    vfloat32m4_t a = nw;
    vfloat32m4_t b = __riscv_vslidedown_vx_f32m4(nw, (size_t)half, vlh);
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs, vlh);
    vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn, vlh);
    vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, cc, vlh),
                                             __riscv_vfmul_vv_f32m4(b, ss, vlh), vlh);
    vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(a, ss, vlh),
                                             __riscv_vfmul_vv_f32m4(b, cc, vlh), vlh);
    if (out32) {
        __riscv_vse32_v_f32m4(out32, oa, vlh);
        __riscv_vse32_v_f32m4(out32 + half, ob, vlh);
    }
    vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vlh);
    vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vlh);
    __riscv_vse16_v_f16m2(out16, oa16, vlh);
    __riscv_vse16_v_f16m2(out16 + half, ob16, vlh);
}

// wave 79: token-pair interleaved q/k head stage (HD 128), bitwise equal to
// qk_head_2pass16 called row by row.  Two rows' reduction and scalar rstd
// chains overlap, and the 128-element norm weight is loaded once per head
// block instead of once per token.  Probe (16 rows, A100 worker): 2.88 ->
// 2.27 us per head block (-21 pct), byte-identical after 120 in-place passes.
static inline void qk_head_2pass16_blk(_Float16 * __restrict base,
                                       const float * __restrict w,
                                       const float * __restrict cosT,
                                       const float * __restrict sinT,
                                       int pos0, int m) {
    const int half = HD / 2;
    size_t vl = __riscv_vsetvl_e16m2((size_t)HD);
    vfloat32m4_t wv = __riscv_vle32_v_f32m4(w, vl);
    for (int mi = 0; mi < m; mi += 2) {
        if (mi + 1 < m) {
            _Float16 * p0 = base + (size_t)mi * HD;
            _Float16 * p1 = base + (size_t)(mi + 1) * HD;
            vfloat32m1_t red0 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m1_t red1 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m4_t row0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p0, vl), vl);
            vfloat32m4_t row1 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p1, vl), vl);
            red0 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row0, row0, vl), red0, vl);
            red1 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row1, row1, vl), red1, vl);
            const float r0 = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red0) / (float)HD + 1e-6f);
            const float r1 = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red1) / (float)HD + 1e-6f);
            vfloat32m4_t nw0 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(row0, r0, vl), wv, vl);
            vfloat32m4_t nw1 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(row1, r1, vl), wv, vl);
            const size_t vlh = __riscv_vsetvl_e32m4((size_t)half);
            {
                const float * cs = cosT + (size_t)(pos0 + mi) * half;
                const float * sn = sinT + (size_t)(pos0 + mi) * half;
                vfloat32m4_t a = nw0;
                vfloat32m4_t b = __riscv_vslidedown_vx_f32m4(nw0, (size_t)half, vlh);
                vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs, vlh);
                vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn, vlh);
                vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, cc, vlh),
                                                         __riscv_vfmul_vv_f32m4(b, ss, vlh), vlh);
                vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(a, ss, vlh),
                                                         __riscv_vfmul_vv_f32m4(b, cc, vlh), vlh);
                vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vlh);
                vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vlh);
                __riscv_vse16_v_f16m2(p0, oa16, vlh);
                __riscv_vse16_v_f16m2(p0 + half, ob16, vlh);
            }
            {
                const float * cs = cosT + (size_t)(pos0 + mi + 1) * half;
                const float * sn = sinT + (size_t)(pos0 + mi + 1) * half;
                vfloat32m4_t a = nw1;
                vfloat32m4_t b = __riscv_vslidedown_vx_f32m4(nw1, (size_t)half, vlh);
                vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs, vlh);
                vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn, vlh);
                vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, cc, vlh),
                                                         __riscv_vfmul_vv_f32m4(b, ss, vlh), vlh);
                vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(a, ss, vlh),
                                                         __riscv_vfmul_vv_f32m4(b, cc, vlh), vlh);
                vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vlh);
                vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vlh);
                __riscv_vse16_v_f16m2(p1, oa16, vlh);
                __riscv_vse16_v_f16m2(p1 + half, ob16, vlh);
            }
            vl = __riscv_vsetvl_e16m2((size_t)HD);
        } else {
            _Float16 * p0 = base + (size_t)mi * HD;
            vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m4_t row = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p0, vl), vl);
            red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row, row, vl), red, vl);
            const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)HD + 1e-6f);
            vfloat32m4_t nw = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(row, r, vl), wv, vl);
            const size_t vlh = __riscv_vsetvl_e32m4((size_t)half);
            const float * cs = cosT + (size_t)(pos0 + mi) * half;
            const float * sn = sinT + (size_t)(pos0 + mi) * half;
            vfloat32m4_t a = nw;
            vfloat32m4_t b = __riscv_vslidedown_vx_f32m4(nw, (size_t)half, vlh);
            vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs, vlh);
            vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn, vlh);
            vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, cc, vlh),
                                                     __riscv_vfmul_vv_f32m4(b, ss, vlh), vlh);
            vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(a, ss, vlh),
                                                     __riscv_vfmul_vv_f32m4(b, cc, vlh), vlh);
            vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vlh);
            vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vlh);
            __riscv_vse16_v_f16m2(p0, oa16, vlh);
            __riscv_vse16_v_f16m2(p0 + half, ob16, vlh);
            vl = __riscv_vsetvl_e16m2((size_t)HD);
        }
    }
}

// per-worker scratch in global memory (up to 8 workers, wave 19)
static float g_xn[8][HID];
static float g_q[NH * HD], g_k[NKV * HD], g_v[NKV * HD], g_att[NH * HD];
static float g_g[FF], g_u[FF], g_o[HID], g_d[HID];
static float g_sc[8][8192];
// 16-token batch staging (prefill entry only; decode keeps the m1 path).
// wave 19: block round-robin indexes these per worker; the column-split path
// (short prompts) shares slot 0 exactly as the wave-18 code shared one buffer.
alignas(64) static float g_xs[8][16][HID];                 // per-worker 16 input rows (m16 prefill)
alignas(64) static float g_q4[8][16 * NH * HD], g_k4[8][16 * NKV * HD], g_v4[8][16 * NKV * HD];
alignas(64) static float g_o4[8][16 * HID], g_d4[8][16 * HID];
alignas(64) static float g_g4[8][16 * FF], g_u4[8][16 * FF];
alignas(64) static _Float16 g_g16[8][16 * FF], g_u16[8][16 * FF];   // wave 41: f16 gate/up staging
alignas(64) static _Float16 g_o16[8][16 * HID], g_d16[8][16 * HID]; // wave 59: f16 o_proj/down staging
alignas(64) static float g_at4[8][16 * NH * HD];          // tail staging for att rows
alignas(64) static uint8_t g_a16[8][(FF / 32) * 1024 + 4096];    // per-worker packed m16 A (96 KB max)
static uint8_t * g_qa = nullptr;
static size_t g_qa_bytes = 0;

// wave-7 probe: worker-0 wall clock split of the FFN block (ms, accumulated)
static double g_fb[8] = {0};
static double g_qb[8] = {0};
static inline double now_ms() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

// ---- m16 16-row IME2 GEMM (wave 9) ----------------------------------------
// smt.vmadot.hp is 8x8x32 and the vendor m4 kernel fills only 4 of its 8 A
// rows. Two full 8-row groups per B read halve the vmadot calls vs 4x m4 and
// quarter the B bytes. See BUILD_NOTES 40/41.
static _Float16 g_c16v = (_Float16)16.0f;
static _Float16 g_c1v[64];
static uint8_t g_c88[128];

// wave 46: nibble pack without vrgather.  The old form built even/odd byte
// gathers (4 vrgather.vv per 128-byte block, 36 ns each on A100); viewing the
// 128 bytes as 64 u16 lanes and doing shifts/masks plus one vnsrl narrowing
// per output half is 2.9x faster for the whole pack group and bitwise equal
// (bench/w46_packfast.cpp: 0/64 block mismatches, full qpack K=1024/2048 EQUAL).
// g_packold = 1 keeps the wave-45 gather path for same-process A/B.
static int g_packold = 0;
static inline void m16_pack128_old(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
    size_t vl = __riscv_vsetvl_e8m1(128);
    vuint8m1_t v  = __riscv_vle8_v_u8m1(src, vl);
    vuint8m1_t vh = __riscv_vsrl_vx_u8m1(v, 4, vl);
    vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
    vuint8m1_t ie = __riscv_vsll_vx_u8m1(vid, 1, vl);
    vuint8m1_t io = __riscv_vadd_vx_u8m1(ie, 1, vl);
    vl = __riscv_vsetvl_e8m1(64);
    vuint8m1_t e = __riscv_vrgather_vv_u8m1(v, ie, vl);
    vuint8m1_t o = __riscv_vrgather_vv_u8m1(v, io, vl);
    vuint8m1_t lo = __riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e, 15, vl), __riscv_vsll_vx_u8m1(o, 4, vl), vl);
    __riscv_vse8_v_u8m1(dlo, lo, vl);
    e = __riscv_vrgather_vv_u8m1(vh, ie, vl);
    o = __riscv_vrgather_vv_u8m1(vh, io, vl);
    vuint8m1_t hi = __riscv_vor_vv_u8m1(__riscv_vand_vx_u8m1(e, 15, vl), __riscv_vsll_vx_u8m1(o, 4, vl), vl);
    __riscv_vse8_v_u8m1(dhi, hi, vl);
}
static inline void m16_pack128(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
    if (g_packold) { m16_pack128_old(src, dlo, dhi); return; }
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

// q8[4]: four 4-row blocks, each k_blks*152 B.
// out per k-block (1024 B): lo g0 | lo g1 | hi g0 | hi g1 | va g0 lo | va g0 hi | va g1 lo | va g1 hi
// wave 11: one activation scale per 128 elements.  A16 layout per 128-element
// group (2304 B), g = the 8-row group (0 = rows 0-7):
//   [g0 lo 4x128][g0 hi 4x128][g0 va 64xf16][g1 lo 4x128][g1 hi 4x128][g1 va 64xf16]
// The scale is shared by the four k-blocks of the group, so each 8x8 f16 tile
// accumulates four k-blocks and one widening vfwmacc folds it into the f32 ACCs.
static inline float m16_absmax128(const float * src) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
    vfloat32m1_t m = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), seed, vl);
    return __riscv_vfmv_f_s_f32m1_f32(m);
}

static inline void m16_quant128(const float * src, float scale, int8_t * dst) {
    size_t vl = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t v = __riscv_vle32_v_f32m4(src, vl);
    vfloat32m4_t q = __riscv_vfmul_vf_f32m4(v, 1.0f / scale, vl);
    vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(q, vl);
    qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
    qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
    vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
    vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
    __riscv_vse8_v_i8m1(dst, q8, vl);
}

static void m16_qpack128(const float * a, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    uint8_t blk[128] __attribute__((aligned(64)));
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * row = a + (size_t)r * K + (size_t)gi * 128;
            float mx = m16_absmax128(row);
            _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
            if ((float)h <= 0.f) h = (_Float16)1.0f;
            float s = (float)h;
            sc[r] = s;
            m16_quant128(row, s, tmp + r * 128);
        }
        for (int g = 0; g < 2; ++g) {
            for (int kb = 0; kb < 4; ++kb) {
                for (int sub = 0; sub < 2; ++sub) {
                    for (int r = 0; r < 4; ++r) {
                        const int8_t * src = tmp + (g * 8 + sub * 4 + r) * 128 + kb * 32;
                        memcpy(blk + r * 32, src, 32);
                    }
                    m16_pack128(blk, gb + g * 1152 + kb * 128 + sub * 64,
                                gb + g * 1152 + 512 + kb * 128 + sub * 64);
                }
            }
            _Float16 * va = (_Float16 *)(gb + g * 1152 + 1024);
            for (int r = 0; r < 8; ++r) {
                _Float16 h = (_Float16)sc[g * 8 + r];
                for (int j = 0; j < 8; ++j) va[r * 8 + j] = h;
            }
        }
    }
}


// wave 28: silu(g) * u fed straight into the A16 pack. Same arithmetic and
// rounding as silu_mul_v followed by m16_qpack128 on the same f32 values (the
// engine A/B checks bitwise equality of the logits), but the f32 silu output
// never goes to memory: g and u are read once and only the 54 KB A16 is
// written, against a 192 KB silu write plus a 192 KB re-read today.
static inline void m16_qpack_group(const int8_t * tmp, const float * sc, uint8_t * gb) {
    uint8_t blk[128] __attribute__((aligned(64)));
    for (int g = 0; g < 2; ++g) {
        for (int kb = 0; kb < 4; ++kb) {
            for (int sub = 0; sub < 2; ++sub) {
                for (int r = 0; r < 4; ++r) {
                    const int8_t * src = tmp + (g * 8 + sub * 4 + r) * 128 + kb * 32;
                    memcpy(blk + r * 32, src, 32);
                }
                m16_pack128(blk, gb + g * 1152 + kb * 128 + sub * 64,
                            gb + g * 1152 + 512 + kb * 128 + sub * 64);
            }
        }
        _Float16 * va = (_Float16 *)(gb + g * 1152 + 1024);
        for (int r = 0; r < 8; ++r) {
            _Float16 h = (_Float16)sc[g * 8 + r];
            for (int j = 0; j < 8; ++j) va[r * 8 + j] = h;
        }
    }
}

#include "a16_vpack.h"

// wave 67: fused rmsnorm + A16 pack.  Replaces the per-block staging loop
// (rmsnorm_v over 16 rows into g_xs, then quantize_pack16 reading the 64 KB
// staging buffer back) with one pass: per-row rstd uses the exact rmsnorm_v
// vfredusum chain, then every 128-element k group is normalised straight from
// x (same two multiplies as rmsnorm_v pass 2) and quantised/packed into A16
// (same absmax, scale and rounding ops as m16_qpack128).  Rows >= m of a tail
// block are zero, exactly like the zeroed staging rows were.  Output bytes are
// identical to the two-step path.
// wave 67: fused rmsnorm + A16 pack.  Replaces the per-block staging loop
// (rmsnorm_v over 16 rows into g_xs, then quantize_pack16 reading the 64 KB
// staging buffer back) with one pass: per-row rstd uses the exact rmsnorm_v
// vfredusum chain, then every 128-element k group is normalised straight from
// x (same two multiplies as rmsnorm_v pass 2) and quantised/packed into A16
// (same absmax, scale and rounding ops as m16_qpack128).  Pairs of rows are
// interleaved so the vfredmax and scalar scale chains overlap; every per-row
// operation is unchanged, so the output bytes are identical.  Rows >= m of a
// tail block are zero, exactly like the zeroed staging rows were.
static void norm_qpack16(const float * __restrict x, const float * __restrict w, int m,
                         int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float rstd[16];
    // wave 79: two-row interleaved rstd chains.  Each row runs the exact
    // wave-67 reduction in the same order; only the two independent chains
    // overlap (probe: norm_qpack16 29.5 -> 26.1 us per 16x1024 call with the
    // vpack packer, bytes identical).  Rows >= m keep rstd 0.
    for (int r = 0; r < 16; r += 2) {
        if (r + 1 < m) {
            const float * x0 = x + (size_t)r * K;
            const float * x1 = x + (size_t)(r + 1) * K;
            vfloat32m1_t red0 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m1_t red1 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            int i = 0;
            while (i < K) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(K - i));
                vfloat32m4_t v0 = __riscv_vle32_v_f32m4(x0 + i, vl);
                vfloat32m4_t v1 = __riscv_vle32_v_f32m4(x1 + i, vl);
                red0 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v0, v0, vl), red0, vl);
                red1 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v1, v1, vl), red1, vl);
                i += (int)vl;
            }
            rstd[r] = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red0) / (float)K + 1e-6f);
            rstd[r + 1] = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red1) / (float)K + 1e-6f);
        } else {
            for (int k = 0; k < 2 && r + k < 16; ++k) {
                const int rr = r + k;
                if (rr >= m) { rstd[rr] = 0.0f; continue; }
                const float * xr = x + (size_t)rr * K;
                vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
                int i = 0;
                while (i < K) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(K - i));
                    vfloat32m4_t v = __riscv_vle32_v_f32m4(xr + i, vl);
                    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
                    i += (int)vl;
                }
                rstd[rr] = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)K + 1e-6f);
            }
        }
    }
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        const size_t vl = __riscv_vsetvl_e32m4(128);
        vfloat32m4_t wv = __riscv_vle32_v_f32m4(w + (size_t)gi * 128, vl);
        for (int r = 0; r < 16; r += 2) {
            if (r + 1 >= m) {
                for (int k = 0; k < 2 && r + k < 16; ++k) {
                    const int rr = r + k;
                    if (rr >= m) {
                        sc[rr] = 1.0f;
                        __riscv_vse8_v_i8m1(tmp + rr * 128, __riscv_vmv_v_x_i8m1((int8_t)0, vl), vl);
                        continue;
                    }
                    vfloat32m4_t v = __riscv_vle32_v_f32m4(x + (size_t)rr * K + (size_t)gi * 128, vl);
                    vfloat32m4_t y = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v, rstd[rr], vl), wv, vl);
                    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
                    vfloat32m1_t mm = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(y, vl), seed, vl);
                    float mx = __riscv_vfmv_f_s_f32m1_f32(mm);
                    _Float16 h = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
                    if ((float)h <= 0.f) h = (_Float16)1.0f;
                    sc[rr] = (float)h;
                    vfloat32m4_t q = __riscv_vfmul_vf_f32m4(y, 1.0f / (float)h, vl);
                    vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(q, vl);
                    qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
                    qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
                    vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
                    vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
                    __riscv_vse8_v_i8m1(tmp + rr * 128, q8, vl);
                }
                continue;
            }
            vfloat32m4_t v0 = __riscv_vle32_v_f32m4(x + (size_t)r * K + (size_t)gi * 128, vl);
            vfloat32m4_t v1 = __riscv_vle32_v_f32m4(x + (size_t)(r + 1) * K + (size_t)gi * 128, vl);
            vfloat32m4_t y0 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v0, rstd[r], vl), wv, vl);
            vfloat32m4_t y1 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v1, rstd[r + 1], vl), wv, vl);
            vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
            vfloat32m1_t m0 = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(y0, vl), seed, vl);
            vfloat32m1_t m1 = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(y1, vl), seed, vl);
            float mx0 = __riscv_vfmv_f_s_f32m1_f32(m0);
            float mx1 = __riscv_vfmv_f_s_f32m1_f32(m1);
            _Float16 h0 = (_Float16)(mx0 > 1e-12f ? mx0 / 127.0f : 1.0f);
            _Float16 h1 = (_Float16)(mx1 > 1e-12f ? mx1 / 127.0f : 1.0f);
            if ((float)h0 <= 0.f) h0 = (_Float16)1.0f;
            if ((float)h1 <= 0.f) h1 = (_Float16)1.0f;
            sc[r] = (float)h0;
            sc[r + 1] = (float)h1;
            vfloat32m4_t q0 = __riscv_vfmul_vf_f32m4(y0, 1.0f / (float)h0, vl);
            vfloat32m4_t q1 = __riscv_vfmul_vf_f32m4(y1, 1.0f / (float)h1, vl);
            vint32m4_t i0 = __riscv_vfcvt_x_f_v_i32m4(q0, vl);
            vint32m4_t i1 = __riscv_vfcvt_x_f_v_i32m4(q1, vl);
            i0 = __riscv_vmax_vx_i32m4(i0, -127, vl);
            i1 = __riscv_vmax_vx_i32m4(i1, -127, vl);
            i0 = __riscv_vmin_vx_i32m4(i0, 127, vl);
            i1 = __riscv_vmin_vx_i32m4(i1, 127, vl);
            vint16m2_t a0 = __riscv_vncvt_x_x_w_i16m2(i0, vl);
            vint16m2_t a1 = __riscv_vncvt_x_x_w_i16m2(i1, vl);
            vint8m1_t b0 = __riscv_vncvt_x_x_w_i8m1(a0, vl);
            vint8m1_t b1 = __riscv_vncvt_x_x_w_i8m1(a1, vl);
            __riscv_vse8_v_i8m1(tmp + r * 128, b0, vl);
            __riscv_vse8_v_i8m1(tmp + (r + 1) * 128, b1, vl);
        }
        m16_qpack_vpack(tmp, sc, gb);
    }
}

// wave 41: silu + A16 pack reading f16 gate/up staging.  The arithmetic is the
// f32 path verbatim (f16 -> f32 widening is exact), so the only numerical
// change vs wave 39 is the f16 rounding in the GEMM epilogue.
static void silu_qpack16_f16(const _Float16 * g, const _Float16 * u, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float row[128] __attribute__((aligned(64)));
    const float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const _Float16 * gr = g + (size_t)r * K + (size_t)gi * 128;
            const _Float16 * ur = u + (size_t)r * K + (size_t)gi * 128;
            int i = 0;
            while (i < 128) {
                size_t vl = __riscv_vsetvl_e16m2((size_t)(128 - i));
                vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(gr + i, vl), vl);
                vfloat32m4_t uu = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ur + i, vl), vl);
                vfloat32m4_t t = __riscv_vfneg_v_f32m4(x, vl);
                vfloat32m4_t kl = __riscv_vfmul_vf_f32m4(t, L2E, vl);
                kl = __riscv_vfmax_vf_f32m4(kl, -126.0f, vl);
                kl = __riscv_vfmin_vf_f32m4(kl, 126.0f, vl);
                vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4(kl, vl);
                vfloat32m4_t kf = __riscv_vfcvt_f_x_v_f32m4(ki, vl);
                vfloat32m4_t rr = __riscv_vfsub_vv_f32m4(t, __riscv_vfmul_vf_f32m4(kf, LN2, vl), vl);
                vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 720.0f, vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 120.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 24.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 6.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(0.5f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
                ki = __riscv_vadd_vx_i32m4(ki, 127, vl);
                ki = __riscv_vsll_vx_i32m4(ki, 23, vl);
                vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(ki), vl);
                vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
                vfloat32m4_t sig = __riscv_vfrdiv_vf_f32m4(den, 1.0f, vl);
                __riscv_vse32_v_f32m4(row + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl), vl);
                i += (int)vl;
            }
            float mx = m16_absmax128(row);
            _Float16 hh = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
            if ((float)hh <= 0.f) hh = (_Float16)1.0f;
            sc[r] = (float)hh;
            m16_quant128(row, (float)hh, tmp + r * 128);
        }
        m16_qpack_group(tmp, sc, gb);
    }
}

#include "silu_w42.h"
#include "silu_w68.h"
#include "silu_w78.h"
static void silu_qpack16_f32(const float * g, const float * u, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float row[128] __attribute__((aligned(64)));
    const float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const float * gr = g + (size_t)r * K + (size_t)gi * 128;
            const float * ur = u + (size_t)r * K + (size_t)gi * 128;
            int i = 0;
            while (i < 128) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(128 - i));
                vfloat32m4_t x = __riscv_vle32_v_f32m4(gr + i, vl);
                vfloat32m4_t uu = __riscv_vle32_v_f32m4(ur + i, vl);
                vfloat32m4_t t = __riscv_vfneg_v_f32m4(x, vl);
                vfloat32m4_t kl = __riscv_vfmul_vf_f32m4(t, L2E, vl);
                kl = __riscv_vfmax_vf_f32m4(kl, -126.0f, vl);
                kl = __riscv_vfmin_vf_f32m4(kl, 126.0f, vl);
                vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4(kl, vl);
                vfloat32m4_t kf = __riscv_vfcvt_f_x_v_f32m4(ki, vl);
                vfloat32m4_t rr = __riscv_vfsub_vv_f32m4(t, __riscv_vfmul_vf_f32m4(kf, LN2, vl), vl);
                vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 720.0f, vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 120.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 24.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f / 6.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(0.5f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
                p = __riscv_vfmadd_vv_f32m4(p, rr, __riscv_vfmv_v_f_f32m4(1.0f, vl), vl);
                ki = __riscv_vadd_vx_i32m4(ki, 127, vl);
                ki = __riscv_vsll_vx_i32m4(ki, 23, vl);
                vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(ki), vl);
                vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
                vfloat32m4_t sig = __riscv_vfrdiv_vf_f32m4(den, 1.0f, vl);
                __riscv_vse32_v_f32m4(row + i, __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl), vl);
                i += (int)vl;
            }
            float mx = m16_absmax128(row);
            _Float16 hh = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
            if ((float)hh <= 0.f) hh = (_Float16)1.0f;
            sc[r] = (float)hh;
            m16_quant128(row, (float)hh, tmp + r * 128);
        }
        m16_qpack_group(tmp, sc, gb);
    }
}
#define VZERO(R) "vxor.vv " R ", " R ", " R "\n\t"

#define VSTR(ACC) \
    "vse32.v " ACC ", (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 8\n\t" \
    "vse32.v v9, (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 16\n\t" \
    "vse32.v v9, (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "vslidedown.vi v9, " ACC ", 24\n\t" \
    "vse32.v v9, (t5)\n\t"

// wave 41: f16 store of one 8x8 accumulator tile (64 halfs in one e16 m1
// register, lane = row*8 + col).  Eight 16-byte row chunks, row stride LDC.
// The row window is shifted with vslidedown.vx from the source register: a
// chained slidedown is invalid because lanes >= vl of the destination are
// tail-agnostic (this core fills them with all-ones = f16 NaN).
#define VSTR16(A) \
    "vse16.v " A ", (t5)\n\t" \
    "add t5, t5, %[LDC]\n\t" \
    "li t3, 8\n\t"  "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t" \
    "li t3, 16\n\t" "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t" \
    "li t3, 24\n\t" "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t" \
    "li t3, 32\n\t" "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t" \
    "li t3, 40\n\t" "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t" \
    "li t3, 48\n\t" "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t" "add t5, t5, %[LDC]\n\t" \
    "li t3, 56\n\t" "vslidedown.vx v9, " A ", t3\n\t"  "vse16.v v9, (t5)\n\t"

#define VSTRP(X) \
    "vse16.v " X ", (t5)\n\t" \
    "vslidedown.vx v24, " X ", t2\n\t" \
    "vse16.v v24, (s4)\n\t" \
    "add t5, t5, t4\n\t" \
    "add s4, s4, t4\n\t"

#define VMAD(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"

// The Q4_0 nibble bias (+8) is removed by XOR 0x88 in the B path. Wave 13:
// pre-XOR the packed nibble bytes once at load time and skip these four
// instructions in the inner loop (bitwise equal results, see ensure_xor).
#define BXOR4 \
    "vxor.vv v4, v4, v14\n\t" "vxor.vv v5, v5, v14\n\t" \
    "vxor.vv v6, v6, v14\n\t" "vxor.vv v7, v7, v14\n\t"

// one 8-row group over one 128-element k group; X4 = BXOR4 or empty
#define VMADM(ACC, BREG, T) \
    "vmadotus.hp " ACC ", v2, " BREG ", v0, " #T ", i4\n\t" \
    "vmadot.hp   " ACC ", v3, " BREG ", v1, " #T ", i4\n\t"

// wave 17: one pass over B for both 8-row groups.  Each k-block iteration
// loads the B tile (64 B scales + 512 B nibbles), runs the g0 vmadot block
// into v8-v11, reloads the A pair for g1 (A16 group lo/hi at +1152/+1664)
// under e8 and runs v12-v15 against the same B.  Bias XOR uses vxor.vx with a
// scalar 0x88 (vxor.vi cannot encode it); va is loaded after the loop into
// v0/v1, when the B scales are dead.  The A16 group stride is 2304 B, so the
// group step is addi s2, s2, 1792 after the 512 B of the four k blocks.
// Output is bitwise identical to the wave-11 kernel (probe mode 6); measured
// 1.14-1.22x on the GEMM shapes.
#define VGM(X4) \
    "li t1, 32\n\t" \
    "addi s3, s2, 512\n\t" \
    "addi s4, s2, 1024\n\t" \
    "addi s5, s2, 1024\n\t" \
    "addi s5, s5, 1152\n\t" \
    "addi s6, s2, 1152\n\t" \
    "addi s7, s6, 512\n\t" \
    "vmv.v.i v8, 0\n\t"  "vmv.v.i v9, 0\n\t"  "vmv.v.i v10, 0\n\t" "vmv.v.i v11, 0\n\t" \
    "vmv.v.i v12, 0\n\t" "vmv.v.i v13, 0\n\t" "vmv.v.i v14, 0\n\t" "vmv.v.i v15, 0\n\t" \
    "li t2, 4\n\t" \
    "2:\n\t" \
    "vsetvli t0, t1, e16\n\t" \
    "vle16.v v0, (s1)\n\t" \
    "addi s1, s1, 64\n\t" \
    "vfmul.vf v1, v0, fa5\n\t" \
    "vsetvli t0, x0, e8\n\t" \
    "vl4r.v v4, (s1)\n\t" \
    "addi s1, s1, 512\n\t" \
    X4 \
    "vle8.v v2, (s2)\n\t" \
    "vle8.v v3, (s3)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADM("v8", "v4", 0) VMADM("v9", "v5", 1) VMADM("v10", "v6", 2) VMADM("v11", "v7", 3) \
    "vsetvli t0, x0, e8\n\t" \
    "vle8.v v2, (s6)\n\t" \
    "vle8.v v3, (s7)\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    VMADM("v12", "v4", 0) VMADM("v13", "v5", 1) VMADM("v14", "v6", 2) VMADM("v15", "v7", 3) \
    "addi s2, s2, 128\n\t" \
    "addi s3, s3, 128\n\t" \
    "addi s6, s6, 128\n\t" \
    "addi s7, s7, 128\n\t" \
    "addi t2, t2, -1\n\t" \
    "bnez t2, 2b\n\t" \
    "vsetvli t0, x0, e16, m1\n\t" \
    "vle16.v v0, (s4)\n\t" \
    "vle16.v v1, (s5)\n\t" \
    "vfwmacc.vv v16, v8, v0\n\t" \
    "vfwmacc.vv v18, v9, v0\n\t" \
    "vfwmacc.vv v20, v10, v0\n\t" \
    "vfwmacc.vv v22, v11, v0\n\t" \
    "vfwmacc.vv v24, v12, v1\n\t" \
    "vfwmacc.vv v26, v13, v1\n\t" \
    "vfwmacc.vv v28, v14, v1\n\t" \
    "vfwmacc.vv v30, v15, v1\n\t" \
    "addi s2, s2, 1792\n\t"

#define VX4 \
    "vxor.vx v4, v4, t3\n\t" "vxor.vx v5, v5, t3\n\t" \
    "vxor.vx v6, v6, t3\n\t" "vxor.vx v7, v7, t3\n\t"

#define M16M_BODY(X4, PRET3) \
            "vsetvli t0, x0, e8, m1\n\t" \
            "flh fa5, (%[S16])\n\t" \
            PRET3 \
            "vsetvli t0, x0, e32, m1\n\t" \
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21") \
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27") \
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31") \
            "mv s1, %[BP]\n\t" \
            "mv s2, %[AP]\n\t" \
            "mv t4, %[NG]\n\t" \
            "1:\n\t" \
            VGM(X4) \
            "addi t4, t4, -1\n\t" \
            "bnez t4, 1b\n\t" \
// wave 88: f32 C epilogue via the same smt.vpack.vv 128-bit-block transpose
// idea as wave 87.  Each of the 16 e32m1 accumulators v16..v31 is one 4x8
// block of the 16x32 tile (register index bits = r3,cg1,cg0,r2; 8 blocks of
// 16 B = (r1,r0,h)).  Four vpack stages (32 vpack.vv, alternating v16-31 /
// v0-15 scratch) transpose the block grid into 16 registers, each one full
// row of 32 floats (block order cg1,cg0,h), then 16 vse32.v vl=32 (128 B)
// store the rows at DST + r*LDC: ~70 instructions per 16x32 tile instead of
// the 16 VSTR chains (~200).  vpack is a pure permutation, so the stored
// bytes are bit-identical to the old epilogue (unit test w88/test_epi32.cpp).
#define M16M_EPI \
            "li t0, 64\n\t" \
            "vsetvli t0, t0, e16, m1\n\t" \
            "smt.vpack.vv v0, v16, v24, 1\n\t" \
            "smt.vpack.vv v2, v17, v25, 1\n\t" \
            "smt.vpack.vv v4, v18, v26, 1\n\t" \
            "smt.vpack.vv v6, v19, v27, 1\n\t" \
            "smt.vpack.vv v8, v20, v28, 1\n\t" \
            "smt.vpack.vv v10, v21, v29, 1\n\t" \
            "smt.vpack.vv v12, v22, v30, 1\n\t" \
            "smt.vpack.vv v14, v23, v31, 1\n\t" \
            "smt.vpack.vv v16, v0, v8, 1\n\t" \
            "smt.vpack.vv v18, v1, v9, 1\n\t" \
            "smt.vpack.vv v20, v2, v10, 1\n\t" \
            "smt.vpack.vv v22, v3, v11, 1\n\t" \
            "smt.vpack.vv v24, v4, v12, 1\n\t" \
            "smt.vpack.vv v26, v5, v13, 1\n\t" \
            "smt.vpack.vv v28, v6, v14, 1\n\t" \
            "smt.vpack.vv v30, v7, v15, 1\n\t" \
            "smt.vpack.vv v0, v16, v24, 1\n\t" \
            "smt.vpack.vv v2, v17, v25, 1\n\t" \
            "smt.vpack.vv v4, v18, v26, 1\n\t" \
            "smt.vpack.vv v6, v19, v27, 1\n\t" \
            "smt.vpack.vv v8, v20, v28, 1\n\t" \
            "smt.vpack.vv v10, v21, v29, 1\n\t" \
            "smt.vpack.vv v12, v22, v30, 1\n\t" \
            "smt.vpack.vv v14, v23, v31, 1\n\t" \
            "smt.vpack.vv v16, v0, v1, 1\n\t" \
            "smt.vpack.vv v18, v2, v3, 1\n\t" \
            "smt.vpack.vv v20, v4, v5, 1\n\t" \
            "smt.vpack.vv v22, v6, v7, 1\n\t" \
            "smt.vpack.vv v24, v8, v9, 1\n\t" \
            "smt.vpack.vv v26, v10, v11, 1\n\t" \
            "smt.vpack.vv v28, v12, v13, 1\n\t" \
            "smt.vpack.vv v30, v14, v15, 1\n\t" \
            "li t6, 8\n\t" \
            "mul s3, %[LDC], t6\n\t" \
            "add s3, %[DST], s3\n\t" \
            "li t0, 32\n\t" \
            "vsetvli t0, t0, e32, m1\n\t" \
            "mv t5, %[DST]\n\t" \
            "vse32.v v16, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v18, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v20, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v22, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v24, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v26, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v28, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v30, (t5)\n\t" \
            "mv t5, s3\n\t" \
            "vse32.v v17, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v19, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v21, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v23, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v25, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v27, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v29, (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vse32.v v31, (t5)\n\t"

#define M16M_ASM(X4, PRET3) \
            M16M_BODY(X4, PRET3) \
            M16M_EPI

// wave 41: f16 C epilogue.  Same main loop; each 8x8 f32 m2 accumulator is
// narrowed with one vfncvt.f.f.w (64 halfs) and stored as eight 16-byte row
// chunks.  Row stride = ldc elements (2 bytes each).
// wave 87: f16 epilogue via smt.vpack.vv 4x8 128-bit-block transpose.
#define M16M_ASM16(X4, PRET3) \
            M16M_BODY(X4, PRET3) \
            "li t0, 64\n\t" \
            "vsetvli t0, t0, e16, m1\n\t" \
            "vfncvt.f.f.w v0, v16\n\t" \
            "vfncvt.f.f.w v1, v18\n\t" \
            "vfncvt.f.f.w v2, v20\n\t" \
            "vfncvt.f.f.w v3, v22\n\t" \
            "vfncvt.f.f.w v4, v24\n\t" \
            "vfncvt.f.f.w v5, v26\n\t" \
            "vfncvt.f.f.w v6, v28\n\t" \
            "vfncvt.f.f.w v7, v30\n\t" \
            "smt.vpack.vv v8, v0, v2, 1\n\t" \
            "smt.vpack.vv v10, v1, v3, 1\n\t" \
            "smt.vpack.vv v12, v4, v6, 1\n\t" \
            "smt.vpack.vv v14, v5, v7, 1\n\t" \
            "smt.vpack.vv v16, v8, v10, 1\n\t" \
            "smt.vpack.vv v18, v9, v11, 1\n\t" \
            "smt.vpack.vv v20, v12, v14, 1\n\t" \
            "smt.vpack.vv v22, v13, v15, 1\n\t" \
            "mv t5, %[DST]\n\t" \
            "add s4, t5, %[LDC]\n\t" \
            "li t6, 2\n\t" \
            "mul t4, %[LDC], t6\n\t" \
            "li t2, 32\n\t" \
            "li t0, 32\n\t" \
            "vsetvli t0, t0, e16, m1\n\t" \
            VSTRP("v16") VSTRP("v17") VSTRP("v18") VSTRP("v19") \
            VSTRP("v20") VSTRP("v21") VSTRP("v22") VSTRP("v23")


#define M16M_CLOB \
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst) \
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&g_c16v), [C88] "r"(g_c88) \
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "fa5", \
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
              "v28", "v29", "v30", "v31", "memory"

static void m16_gemm_x(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                       size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        float * dst = c + ni;
        if (!nox) {
            asm volatile(M16M_ASM(VX4, "li t3, 0x88\n\t") M16M_CLOB);
        } else {
            asm volatile(M16M_ASM("", "") M16M_CLOB);
        }
    }
}

static inline void m16_gemm(const uint8_t * a16, const uint8_t * b, float * c,
                           size_t count_n, size_t k_blks, size_t ldc) {
    m16_gemm_x(a16, b, c, count_n, k_blks, ldc, false);
}
// wave 41: f16 destination variant (gate/up staging).  ldc is in elements.
static void m16_gemm_x16(const uint8_t * a16, const uint8_t * b, _Float16 * c, size_t count_n,
                         size_t k_blks, size_t ldc, bool nox) {
    const size_t ldc_b = ldc * 2;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * k_blks * 576;
        _Float16 * dst = c + ni;
        if (!nox) {
            asm volatile(M16M_ASM16(VX4, "li t3, 0x88\n\t") M16M_CLOB);
        } else {
            asm volatile(M16M_ASM16("", "") M16M_CLOB);
        }
    }
}

static inline void m16_gemm16(const uint8_t * a16, const uint8_t * b, _Float16 * c,
                              size_t count_n, size_t k_blks, size_t ldc) {
    m16_gemm_x16(a16, b, c, count_n, k_blks, ldc, false);
}

// wave 86: o_proj/down epilogue -> residual fusion.  The GEMM writes its f32
// C tile for one <= 512-column N chunk into TCM (m16_gemm_x, ldc = chunk
// width) and the chunk is added straight into xb row by row, so the f16
// staging (g_o16/g_d16) and f32 staging (g_o4/g_d4) are never written or read
// in block mode.  narrow_tcm_add_v rounds the accumulator to f16 and widens
// it back before the add -- the exact per-element ops of M16M_EPI16 +
// residual_add_f16_v; tcm_add_v is the plain f32 add of the f32 staging
// path.  Per-element GEMM accumulation and add order are unchanged, so the
// result is bitwise equal to the staging paths.
static inline void narrow_tcm_add_v(float * __restrict x, const float * __restrict c, int n) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t cv = __riscv_vle32_v_f32m4(c + i, vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(cv, vl);
        vfloat32m4_t yv = __riscv_vfwcvt_f_f_v_f32m4(h, vl);
        vfloat32m4_t xv = __riscv_vle32_v_f32m4(x + i, vl);
        __riscv_vse32_v_f32m4(x + i, __riscv_vfadd_vv_f32m4(xv, yv, vl), vl);
        i += (int)vl;
    }
}
static inline void tcm_add_v(float * __restrict x, const float * __restrict c, int n) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t cv = __riscv_vle32_v_f32m4(c + i, vl);
        vfloat32m4_t xv = __riscv_vle32_v_f32m4(x + i, vl);
        __riscv_vse32_v_f32m4(x + i, __riscv_vfadd_vv_f32m4(xv, cv, vl), vl);
        i += (int)vl;
    }
}
static void m16_gemm_x_res(const uint8_t * a16, const uint8_t * b, float * xb,
                           int m, int N, int K, float * tcm_c, int ncc,
                           bool nox, bool narrow16) {
    const size_t k_blks = (size_t)(K / 32);
    for (int n0 = 0; n0 < N; n0 += ncc) {
        const int nc = (N - n0 < ncc) ? (N - n0) : ncc;
        const uint8_t * bc = b + (size_t)(n0 / 32) * k_blks * 576;
        m16_gemm_x(a16, bc, tcm_c, (size_t)nc, k_blks, (size_t)nc, nox);
        for (int mi = 0; mi < m; ++mi) {
            float * xr = xb + (size_t)mi * N + n0;
            const float * cr = tcm_c + (size_t)mi * nc;
            if (narrow16) narrow_tcm_add_v(xr, cr, nc);
            else tcm_add_v(xr, cr, nc);
        }
    }
}



// wave 82: one 128-column group of the f16 gate/up epilogue for the 0.6B
// engine.  g and u are 16 rows x 128 f16 (row-major, m16_gemm_x16 with
// ldc=128 into TCM scratch); arithmetic is the wave-78 silu_qpack16_f16_exp2_w78
// sequence element for element (vfwcvt load, exp2 degree-3 + vfrec7 2NR,
// per-row absmax/f16 scale/quantise) with m16_qpack_vpack packing, so the A16
// bytes match the full-width path.
static void silu_qpack_group_f16_w82(const _Float16 * __restrict g, const _Float16 * __restrict u,
                                     uint8_t * __restrict out) {
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float sc[16];
    const float NL2E = -1.4426950408889634f;
    const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
    for (int r = 0; r < 16; ++r) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)128);
        vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(g + (size_t)r * 128, vl), vl);
        vfloat32m4_t uu = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(u + (size_t)r * 128, vl), vl);
        vfloat32m4_t z = __riscv_vfmul_vf_f32m4(x, NL2E, vl);
        z = __riscv_vfmax_vf_f32m4(z, -115.4156f, vl);
        z = __riscv_vfmin_vf_f32m4(z, 115.4156f, vl);
        vint32m4_t ni = __riscv_vfcvt_x_f_v_i32m4(z, vl);
        vfloat32m4_t f = __riscv_vfsub_vv_f32m4(z, __riscv_vfcvt_f_x_v_f32m4(ni, vl), vl);
        vfloat32m4_t p = __riscv_vfmul_vf_f32m4(f, EC0, vl);
        p = __riscv_vfadd_vf_f32m4(p, EC1, vl);
        p = __riscv_vfmul_vv_f32m4(p, f, vl);
        p = __riscv_vfadd_vf_f32m4(p, EC2, vl);
        p = __riscv_vfmul_vv_f32m4(p, f, vl);
        p = __riscv_vfadd_vf_f32m4(p, 1.0f, vl);
        vint32m4_t eb = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(ni, 127, vl), 23, vl);
        vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(eb), vl);
        vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
        vfloat32m4_t sig = __riscv_vfrec7_v_f32m4(den, vl);
        sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
        sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
        vfloat32m4_t o = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl);
        vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
        vfloat32m1_t mm = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(o, vl), seed, vl);
        float mx = __riscv_vfmv_f_s_f32m1_f32(mm);
        _Float16 hh = (_Float16)(mx > 1e-12f ? mx / 127.0f : 1.0f);
        if ((float)hh <= 0.f) hh = (_Float16)1.0f;
        sc[r] = (float)hh;
        vfloat32m4_t q = __riscv_vfmul_vf_f32m4(o, 1.0f / (float)hh, vl);
        vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(q, vl);
        qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
        qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
        vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
        vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);
        __riscv_vse8_v_i8m1(tmp + (size_t)r * 128, q8, vl);
    }
    m16_qpack_vpack(tmp, sc, out);
}

// wave 82: fused f16 gate+up GEMM -> silu -> A16 pack for one 16-token block.
// Per 128-column group both GEMMs write 16x128 f16 into TCM scratch (ldc=128,
// same asm as the full-width call, values bitwise identical) and the group is
// converted immediately; the f16 gate/up staging never reaches DRAM.
static void m16_ffn_silu_f16_w82(const uint8_t * a16in, const uint8_t * wg_w, const uint8_t * wu_w,
                                 uint8_t * a16out, uint8_t * scratch, int FFc, int k_blks, bool nox) {
    _Float16 * gb = (_Float16 *)scratch;
    _Float16 * ub = gb + 16 * 128;
    const size_t tile = (size_t)k_blks * 576;
    for (int gi = 0; gi < FFc / 128; ++gi) {
        const uint8_t * wg = wg_w + (size_t)(gi * 4) * tile;
        const uint8_t * wu = wu_w + (size_t)(gi * 4) * tile;
        m16_gemm_x16(a16in, wg, gb, 128, (size_t)k_blks, 128, nox);
        m16_gemm_x16(a16in, wu, ub, 128, (size_t)k_blks, 128, nox);
        silu_qpack_group_f16_w82(gb, ub, a16out + (size_t)gi * 2304);
    }
}

static void m16_init_consts() {
    static bool done = false;
    if (done) return;
    for (int i = 0; i < 64; ++i) g_c1v[i] = (_Float16)1.0f;
    memset(g_c88, 0x88, sizeof(g_c88));
    done = true;
}

// wave 10: A16 can live in the per-program TCM (shared_buffer) when it fits;
// the m16 GEMM re-reads it once per 32-column tile, so this keeps that traffic
// off the global path. Falls back to the static buffer when TCM is too small.
static inline uint8_t * pick_a16(spert::Context * ctx, uint32_t ith, size_t need) {
    auto sb = ctx->shared_buffer();
    if (sb.data && sb.size >= need) return (uint8_t *)sb.data;
    return g_a16[ith];
}
static inline void quantize_pack16(const float * a, int K, uint8_t * qa, uint8_t * a16) {
    (void)qa;   // wave 11: the vendor per-32 q8 blocks are no longer needed for prefill
    m16_qpack128(a, K, a16);
}

// wave 13: pre-XOR'd copy of the packed prefill weights. Layout per 576-byte
// k-block: 64 B scale header + 512 B nibbles. The inner loop removes the Q4_0
// +8 nibble bias with four vxor; XOR the nibble bytes once here instead and run
// the nox kernel variant (same arithmetic, bitwise equal results). Decode keeps
// reading the original blob, so both copies live side by side (~248 MB).
static uint8_t * g_xor_blob = nullptr;
static int g_xor_want = 1;      // wave 47: pre-XOR default on; bitwise equal, -4.2% TTFT at N=1024 (wave-13 negative was stale)
static int g_xor_built = 0;
static const uint8_t * g_xw[NL][7];
static const int g_wn[7] = {NH * HD, NKV * HD, NKV * HD, HID, FF, FF, HID};
static const int g_wk[7] = {HID, HID, HID, NH * HD, HID, HID, FF};

static inline bool g_xor_on() { return g_xor_want && g_xor_built; }
static inline const void * Bp(const void * orig, int l, int m) {
    return g_xor_on() ? (const void *)g_xw[l][m] : orig;
}

// wave 47: copy + nibble-bias XOR for the 576 B packed-weight blocks (64 B
// scale header unchanged, 512 B nibbles ^ 0x88). Vectorized; portable across
// X100 (VLEN 256) and A100 (VLEN 1024) via vsetvl.
static void xor_copy_blocks(uint8_t * dst, const uint8_t * src, size_t nblk) {
    const uint8_t xb = 0x88;
    for (size_t i = 0; i < nblk; ++i) {
        const uint8_t * s = src + i * 576;
        uint8_t * d = dst + i * 576;
        size_t j = 0;
        while (j < 64) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(64 - j));
            __riscv_vse8_v_u8m1(d + j, __riscv_vle8_v_u8m1(s + j, vl), vl);
            j += vl;
        }
        j = 0;
        while (j < 512) {
            size_t vl = __riscv_vsetvl_e8m4((size_t)(512 - j));
            vuint8m4_t v = __riscv_vle8_v_u8m4(s + 64 + j, vl);
            v = __riscv_vxor_vx_u8m4(v, xb, vl);
            __riscv_vse8_v_u8m4(d + 64 + j, v, vl);
            j += vl;
        }
    }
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


static spert::Stream * get_stream() {
    // Main stream: qkv, FFN and decode all run here. The backend grants at most
    // 4 A100 cores per stream; get_stream2() adds a second 4-core stream that
    // only the prefill attention phase uses (wave 18).
    static spert::Stream * st = nullptr;
    if (!st) {
        spert::StreamConfig c;
        c.n_cores = 4;
        st = new spert::Stream(c);
    }
    return st->valid() ? st : nullptr;
}

// wave 18: second 4-core stream for prefill attention. Disjoint spert streams
// run in true parallel (board probe: 2.00x on a CPU-bound tile), so the 8 KV
// heads of Qwen3-0.6B map one per worker across the two streams.
static spert::Stream * get_stream2() {
    static spert::Stream * st2 = nullptr;
    if (!st2) {
        spert::StreamConfig c;
        c.n_cores = 4;
        st2 = new spert::Stream(c);
    }
    return st2->valid() ? st2 : nullptr;
}

#ifndef TL_KV16_OFF
// wave 35: fp16 KV mirror. The decode attention is load-path bound (wave 31:
// ~19 of 38 ms at pos=1024 reading 235 MB of fp32 KV at 12 GB/s); an fp16 copy
// halves the bytes on the m4 loads and is written once per KV append. The fp32
// cache is kept for the BLAS prefill fallback only and the fp16 prefill
// staging path is unchanged.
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
#ifndef TL_KV16_OFF
    if (ensure_kv16(maxT) != 0) return -1;
    a.KC16 = g_kc16; a.VC16 = g_vc16;
#endif

    spert::Stream * st = get_stream();
    if (!st) return -1;
    const size_t a_row = (size_t)(FF / 32) * spacemit_kernels::q8_blk_size(32, true);
    if (a_row * 64 > g_qa_bytes) {
        free(g_qa);
        g_qa_bytes = a_row * 64;
        g_qa = (uint8_t *)aligned_alloc(64, g_qa_bytes);
    }

    if (const char * e = getenv("TL_DECODE_DUAL")) g_decode_dual = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_DECODE_LOCALHEAD")) g_localhead = atoi(e) ? 1 : 0;
    spert::Stream * st2 = get_stream2();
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
                // wave 54: keep the q/k norm+rope+kv-append stage on stream 0 with the
                // exact single-stream loop shape. GCC auto-vectorizes rmsnorm's sum with a
                // different reduction order at other loop shapes (1-ulp q/k change ->
                // logits maxdiff 0.34); this form is bitwise equal to the single path.
                if (side == 0) {
                    for (int h = (int)pid; h < NH; h += 4) {
                        rmsnorm(g_q + h * HD, a->qn[l], g_q + h * HD, HD, 1e-6f);
                        rope(g_q + h * HD, HD, a->pos, a->cosT, a->sinT);
                    }
                    for (int h = (int)pid; h < NKV; h += 4) {
                        rmsnorm(g_k + h * HD, a->kn[l], g_k + h * HD, HD, 1e-6f);
                        rope(g_k + h * HD, HD, a->pos, a->cosT, a->sinT);
                        memcpy(a->KC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_k + h * HD, HD * sizeof(float));
                        memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_v + h * HD, HD * sizeof(float));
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
                    const int kvh = gw;
                    const TL_DECODE_KV_T * kbase;
                    const TL_DECODE_KV_T * vbase;
#ifndef TL_KV16_OFF
                    kbase = a->KC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    vbase = a->VC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
#else
                    kbase = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    vbase = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
#endif
                    float * sc0 = g_sc[gw];
                    float * sc1 = g_sc[gw] + a->maxT;
                    decode_attn_pair(g_q, 2 * gw, 2 * gw + 1, kbase, vbase, g_att,
                                     sc0, sc1, a->pos, vla, vlkv);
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
                    if (n1 > n0) silu_mul_v(g_g + n0, g_u + n0, n1 - n0);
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
                    memcpy(a->KC + (((size_t)l * NKV + kvh) * a->maxT + a->pos) * HD, g_k + kvh * HD, HD * sizeof(float));
                    memcpy(a->VC + (((size_t)l * NKV + kvh) * a->maxT + a->pos) * HD, g_v + kvh * HD, HD * sizeof(float));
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
                    const int kvh = gw;
                    const TL_DECODE_KV_T * kbase;
                    const TL_DECODE_KV_T * vbase;
#ifndef TL_KV16_OFF
                    kbase = a->KC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    vbase = a->VC16 + ((size_t)l * NKV + kvh) * a->maxT * HD;
#else
                    kbase = a->KC + ((size_t)l * NKV + kvh) * a->maxT * HD;
                    vbase = a->VC + ((size_t)l * NKV + kvh) * a->maxT * HD;
#endif
                    float * sc0 = g_sc[gw];
                    float * sc1 = g_sc[gw] + a->maxT;
                    decode_attn_pair(g_q, 2 * gw, 2 * gw + 1, kbase, vbase, g_att,
                                     sc0, sc1, a->pos, vla, vlkv);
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
                    if (n1 > n0) silu_mul_v(g_g + n0, g_u + n0, n1 - n0);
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
                    memcpy(a->KC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_k + h * HD, HD * sizeof(float));
                    memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_v + h * HD, HD * sizeof(float));
#ifndef TL_KV16_OFF
                    f32_to_f16_v(a->KC16 + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_k + h * HD, HD);
                    f32_to_f16_v(a->VC16 + (((size_t)l * NKV + h) * a->maxT + a->pos) * HD, g_v + h * HD, HD);
#endif
                }
                ctx->sync();
                // 3. attention, 4 heads per worker (wave 31: RVV m4 over HD=128)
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
                    silu_mul_v(g_g + n0, g_u + n0, n1 - n0);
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

// ---------------------------------------------------------------------------
// Blocked prefill entry (wave 2, 2026-12-07).
// Layer-major over the prompt: A) q/k/v for all n tokens, KV appended to the
// decode cache; B) causal attention in host OpenBLAS SGEMM blocks (BM=64);
// C) o_proj + FFN for all n tokens and, on the last layer, final norm + lm_head
// for the last token only. Decode (qwen_graph_fwd) is unchanged and resumes at
// pos = n. Q is head-major [NH][n][HD] so each SGEMM row block is contiguous.
// ---------------------------------------------------------------------------
extern "C" int tl_prefill_attn_smt(void * stream, const void * Q, const void * K, const void * V,
                                   float * O, int N, int NH, int nkvg, long orow, long ohead);
extern "C" int tl_prefill_attn_smt2(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                    float * O, int N, int NH, int nkvg, long orow, long ohead);
extern "C" int tl_prefill_attn_smt_hs(void * stream, const void * Q, const void * K, const void * V,
                                      float * O, int N, int NH, int nkvg, long orow, long ohead,
                                      long khs, long vhs);
extern "C" int tl_prefill_attn_smt2_hs(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                       float * O, int N, int NH, int nkvg, long orow, long ohead,
                                       long khs, long vhs);
extern "C" unsigned long long tl_prefill_attn_tcm();
extern "C" void tl_prefill_attn_set_a16(void * a16, int nreal);
extern "C" void tl_prefill_attn_set_owrite(int tok0);
extern "C" void tl_prefill_attn_set_a8(void * a8, long stride, int nb, int bk, int blkb,
                                        int tok0, int nreal);
extern "C" int tl_prefill_attn_a8_written();
extern "C" int tl_prefill_attn_smt2_hs_async(void * sA, void * sB, const void * Q, const void * K, const void * V,
                                             float * O, int N, int NH, int nkvg, long orow, long ohead,
                                             long khs, long vhs);
extern "C" int tl_prefill_attn_smt2_hs_join();
extern "C" void tl_prefill_attn_prog_reset();
extern "C" void tl_prefill_attn_prog_off();
extern "C" int tl_prefill_attn_prog_count(int qb);

namespace qg {

static float * g_pq = nullptr;   // head-major Q      [NH][n][HD]   (OpenBLAS path)
static float * g_pa = nullptr;   // token-major attn  [npad][NH*HD]
static size_t  g_pq_cap = 0;     // elements per buffer
static size_t  g_pa_cap = 0;
static uint8_t * g_oa16_buf = nullptr;   // [npad/16][NH][2304] A16 groups from the attention epilogue
static size_t  g_oa16_cap = 0;
static _Float16 * g_qh = nullptr;  // fp16 Q  [NH][npad][HD]  (SMT attention)
static _Float16 * g_kh = nullptr;  // fp16 K  [NKV][npad][HD]
static _Float16 * g_vh = nullptr;  // fp16 V  [NKV][npad][HD]
static size_t  g_qh_cap = 0, g_kvh_cap = 0;
static int     g_attn_mode = 1;    // 1 = SMT block attention on A100, 0 = host OpenBLAS
static int     g_blk = -1;          // wave 19: -1 auto, 0 column split, 1 block round-robin
static int     g_nw = 0;            // wave 26: 0 auto, 4 or 8 = block-mode workers (one/two streams)
static int     g_siluf = 1;          // wave 28: 1 = fused silu + A16 pack in block mode (no f32 silu staging write)
static int     g_silur = 1;         // wave 42: 1 = sigmoid reciprocal via vfrec7 + 2 Newton (bitwise)
static int     g_gf16 = 1;           // wave 41: 1 = f16 gate/up staging (f16 GEMM epilogue + f16 silu read)
static int     g_of16 = 1;           // wave 59: 1 = f16 o_proj/down staging (block mode, f16 GEMM epilogue + RVV residual add)
static int     g_directkv = 1;       // wave 43: 1 = attention reads K/V from the decode fp16 mirror directly
static int     g_lm8 = 1;            // wave 43: 1 = lm_head split over 8 workers (two streams)
static int     g_col2 = 1;           // wave 52: two-stream column mode for 2..4 token blocks (bitwise)
static int     g_tail = 1;           // wave 90: column-split tail for nblk%8 in {1,2,4} (block mode)
static int     g_nq = 1;             // wave 67: fused rmsnorm + A16 pack for prefill norms (bitwise)
static int     g_silu2 = 1;          // wave 68: exp2 degree-3 + rec7 2NR silu (A16 bytes equal on probe)
static int     g_silu3 = 1;          // wave 78: silu exp2 v78 path (TL_PREFILL_SILU3=0 falls back to wave 68 exp2)
static int     g_ffnfuse = 1;       // wave 82: fused gate/up GEMM -> silu -> A16 in TCM (block mode, bitwise)
static int     g_ffnsync = 0;       // wave 149: per-block stream sync in the block-mode FFN kernel (phase lock; ported from dense w148). 0.6B FFN weights (~5 MB) fit cache and measure no collapse / slight barrier cost; TL_PREFILL_FFNSYNC=1 enables
static int     g_oa16 = 1;           // wave 53: attention epilogue writes A16 for o_proj (bitwise)
static int     g_x100 = -1;          // wave 95: X100 host FFN helper blocks per layer (0 off by env, <0 auto)
static int     g_x100_pick_f = 0;     // wave 107: last selected FFN/qkv block counts
static int     g_x100_pick_q = 0;
static int     g_x100_qkv = 1;       // wave 96: X100 qkv GEMM offload for the same last x blocks (0 disables)
static int     g_x100_a8 = 1;        // wave 114: attention epilogue writes the X100 o_proj A8 blocks (0 disables)
static int     g_overlap = 1;        // wave 127: start the X100 FFN job while attention still runs
static double  g_ovwait_ms = 0.0;
static double  g_attn_ms = 0.0;
static double  g_total_ms = 0.0;
static double  g_qkv_ms = 0.0;
static double  g_ffn_ms = 0.0;
static unsigned long long g_attn_tcm = 0;
static int g_cap_layer = -1;
static int g_cap_n = 0;
static _Float16 * g_cap_q = nullptr, * g_cap_k = nullptr, * g_cap_v = nullptr;
static float * g_cap_o = nullptr, * g_cap_qf = nullptr;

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
    x100ffn::MainCpuPin main_cpu_pin;   // wave 144: keep the prefill caller off the X100 worker cores
    if (n <= 0 || n > maxT) return -2;
    if (const char * e = getenv("TL_PREFILL_NW")) {
        const int v = atoi(e);
        g_nw = (v == 4 || v == 8) ? v : 0;
    }
    if (const char * e = getenv("TL_PREFILL_SILUF")) {
        const int v = atoi(e);
        g_siluf = v ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_GF16")) {
        g_gf16 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_OF16")) {
        g_of16 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_REC7")) {
        g_silur = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_DIRECTKV")) {
        g_directkv = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_LM8")) {
        g_lm8 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_COL2")) {
        g_col2 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_TAIL")) {
        g_tail = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_NQ")) {
        g_nq = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_SILU2")) {
        g_silu2 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_FFNFUSE")) {
        g_ffnfuse = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_SILU3")) {
        g_silu3 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_OA16")) {
        g_oa16 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_PACKOLD")) {
        g_packold = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_XOR")) {
        g_xor_want = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_X100")) {
        g_x100 = atoi(e);
    }
    if (const char * e = getenv("TL_PREFILL_X100_QKV")) {
        g_x100_qkv = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_X100_A8")) {
        g_x100_a8 = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_OVERLAP")) {
        g_overlap = atoi(e) ? 1 : 0;
    }
    if (const char * e = getenv("TL_PREFILL_FFNSYNC")) {
        g_ffnsync = atoi(e) ? 1 : 0;
    }
    // wave 105: expose the wave-102 X100 GEMM panel budget / row-group-outer
    // knobs to this engine too (dense already had them); default auto.
    // wave 107: qwen06 default panel budget 266240 B (caps the o_proj P=32 panel
    // at P=16: K=2048 tile 16640 B, 7 workers x 16 tiles fit the 4 MB L2).
    // TL_PREFILL_X100_PB=0 restores the per-shape auto budget (532480 B) and
    // qwen_prefill_set_x100_pb() overrides.
    static int pb_default_done = 0;
    if (!pb_default_done) {
        pb_default_done = 1;
        if (x100ffn::panel_budget() == 0) x100ffn::set_panel_budget(266240);
    }
    if (const char * e = getenv("TL_PREFILL_X100_PB")) {
        x100ffn::set_panel_budget((size_t)atoll(e));
    }
    if (const char * e = getenv("TL_PREFILL_X100_RGO")) {
        x100ffn::set_rgo(atoi(e));
    }
    m16_init_consts();
    struct timespec tt0;
    clock_gettime(CLOCK_MONOTONIC, &tt0);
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
#ifndef TL_KV16_OFF
    if (ensure_kv16(maxT) != 0) return -1;
    a.KC16 = g_kc16; a.VC16 = g_vc16;
#endif

    spert::Stream * st = get_stream();
    if (!st) return -1;
    if (g_xor_want && ensure_xor(a) != 0 && !g_xor_built) {
        fprintf(stderr, "prefill: pre-XOR weights unavailable, in-kernel XOR kept\n");
        g_xor_want = 0;
    }
    const int npad = (n + 63) & ~63;
    // wave 43: the SMT attention can read K/V straight from the decode fp16
    // mirror (layer slice, head stride maxT*HD), so the qkv pass writes each
    // K/V row once instead of twice.  Capture and the OpenBLAS path keep the
    // dense prefill K/V buffers; npad must stay inside the mirror allocation.
#ifndef TL_KV16_OFF
    const int direct_kv = (g_directkv && g_attn_mode == 1 && g_cap_layer < 0 && npad <= maxT) ? 1 : 0;
#else
    const int direct_kv = 0;
#endif
    const size_t need = (size_t)n * NH * HD;
    if (need > g_pq_cap) {
        free(g_pq);
        g_pq_cap = need;
        g_pq = (float *)aligned_alloc(64, need * sizeof(float));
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
    if (npad > n)
        for (int h = 0; h < NH; ++h)
            memset(g_qh + ((size_t)h * npad + n) * HD, 0,
                   (size_t)(npad - n) * HD * sizeof(_Float16));
    g_attn_ms = 0.0;
    g_qkv_ms = 0.0;
    g_ffn_ms = 0.0;
    // The fp32 head-major Q copy is only read by the OpenBLAS attention fallback
    // and by the debug capture; the SMT path consumes the fp16 copy alone.
    const int need_pq = (g_attn_mode == 0 || g_cap_layer >= 0) ? 1 : 0;
    for (int i = 0; i < 8; ++i) g_fb[i] = 0.0;
    for (int i = 0; i < 8; ++i) g_qb[i] = 0.0;
    const size_t a_row = (size_t)(FF / 32) * spacemit_kernels::q8_blk_size(32, true);
    if (a_row * 128 > g_qa_bytes) {
        free(g_qa);
        // wave 19: qai = qa + wid * a_row * 16, so eight per-worker 16-row slots
        g_qa_bytes = a_row * 128;
        g_qa = (uint8_t *)aligned_alloc(64, g_qa_bytes);
    }
    openblas_set_num_threads(1);

    for (int l = 0; l < NL; ++l) {
        // A. qkv, qk-norm/rope, KV append for all tokens
        struct timespec tq0, tq1;
        clock_gettime(CLOCK_MONOTONIC, &tq0);
        // wave 19: block round-robin. blk = 1 gives each worker whole 16-token
        // blocks, so every staging buffer is private and no barrier is needed —
        // that is what makes the pass splittable over two 4-core streams (8
        // workers). blk = 0 is the wave-18 column split on one stream, kept for
        // short prompts where there are fewer blocks than workers.
        auto qkv_kernel = [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
                             float * xb, float * pq, _Float16 * pqh, _Float16 * pkh, _Float16 * pvh,
                             int n, int npad, int l, int need_pq, int direct_kv,
                             int wbase, int nw, int blk, int sid, int col2,
                             int tail_mode, int tail_b0, int x100_lim) {
            const uint32_t pid = ctx->program_id(0);
            const uint32_t wid = (uint32_t)wbase + pid;
            const bool tail = tail_mode > 0;
            const int cw = blk ? 1 : (tail ? (tail_mode == 4 ? 2 : 4) : 4);
            const int grp = (int)pid / cw;
            const int sub = (int)pid % cw;
            // wave 52: in col2 each stream has its own shared staging slot (sid).
            const int si = blk ? (int)wid
                               : ((tail && tail_mode == 4) ? (int)sid * 2 + grp : (int)sid);   // staging slot: private or shared
            const size_t a_row16 = a_row * 16;
            uint8_t * qai = qa + (size_t)wid * a_row16;
            auto gemm16_slice = [&](const void * w, const uint8_t * a16, float * y, int N, int K) {
                int per = blk ? N : (N + cw - 1) / cw;
                int n0 = blk ? 0 : sub * per;
                int n1 = std::min(N, n0 + per);
                if (n0 >= n1) return;
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(n0 / 32) * g;
                m16_gemm_x(a16, b, y + n0, (size_t)(n1 - n0), K / 32, N, g_xor_on());
            };
            // wave 57: one 128-column head per call, f16 output, row stride HD so the
            // 16 token rows land contiguously in the head-major destination.
            auto gemm16_head = [&](const void * w, int h, const uint8_t * a16, _Float16 * dst, int K) {
                const size_t g = (size_t)(K / 32) * 576;
                const uint8_t * b = (const uint8_t *)w + (size_t)(h * (HD / 32)) * g;
                m16_gemm_x16(a16, b, dst, HD, K / 32, HD, g_xor_on());
            };
            const int qf16 = (blk && direct_kv) ? 1 : 0;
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
                    quantize_pack16(g_xs[si][0], HID, qai, pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                }
                double t1 = now_ms();
                if (wid == 0) g_qb[0] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    uint8_t * a16q = pick_a16(ctx, wid, (size_t)(FF / 128) * 2304);
                    for (int h = 0; h < NH; ++h)
                        gemm16_head(Bp(a->wq[l], l, 0), h, a16q,
                                    pqh + ((size_t)h * npad + i0) * HD, HID);
                    for (int h = 0; h < NKV; ++h)
                        gemm16_head(Bp(a->wk[l], l, 1), h, a16q,
                                    a->KC16 + (((size_t)l * NKV + h) * a->maxT + i0) * HD, HID);
                    for (int h = 0; h < NKV; ++h)
                        gemm16_head(Bp(a->wv[l], l, 2), h, a16q,
                                    a->VC16 + (((size_t)l * NKV + h) * a->maxT + i0) * HD, HID);
                } else {
                    gemm16_slice(Bp(a->wq[l], l, 0), pick_a16(ctx, wid, (size_t)(FF / 128) * 2304), g_q4[si], NH * HD, HID);
                    gemm16_slice(Bp(a->wk[l], l, 1), pick_a16(ctx, wid, (size_t)(FF / 128) * 2304), g_k4[si], NKV * HD, HID);
                    gemm16_slice(Bp(a->wv[l], l, 2), pick_a16(ctx, wid, (size_t)(FF / 128) * 2304), g_v4[si], NKV * HD, HID);
                }
                t1 = now_ms();
                if (wid == 0) g_qb[1] += t1 - t0;
                t0 = now_ms();
                if (!blk) ctx->sync();
                t1 = now_ms();
                if (wid == 0) g_qb[2] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    // wave 57: GEMM wrote each head straight into pqh; norm+rope in place.
                    // wave 79: token-pair interleaved head stage (norm weight hoisted per head).
                    for (int h = 0; h < NH; ++h)
                        qk_head_2pass16_blk(pqh + ((size_t)h * npad + i0) * HD,
                                            a->qn[l], a->cosT, a->sinT, i0, m);
                } else {
                    for (int h = blk ? 0 : sub; h < NH; h += blk ? 1 : cw) {
                        for (int mi = 0; mi < m; ++mi) {
                            const int i = i0 + mi;
                            const float * qv = g_q4[si] + (size_t)mi * (NH * HD) + h * HD;
                            // wave 30: two-pass head stage; qv stays read-only
                            // (nothing reads the staged q GEMM output afterwards).
                            qk_head_2pass(qv, a->qn[l], a->cosT, a->sinT, i,
                                          pqh + ((size_t)h * npad + i) * HD,
                                          need_pq ? pq + ((size_t)h * n + i) * HD : nullptr);
                        }
                    }
                }
                t1 = now_ms();
                if (wid == 0) g_qb[3] += t1 - t0;
                t0 = now_ms();
                if (qf16) {
                    // wave 57: K GEMM wrote the fp16 mirror already; norm+rope in place.
                    // V went straight from its GEMM into VC16, nothing left to do.
                    for (int h = 0; h < NKV; ++h)
                        qk_head_2pass16_blk(a->KC16 + (((size_t)l * NKV + h) * a->maxT + i0) * HD,
                                            a->kn[l], a->cosT, a->sinT, i0, m);
                } else {
                for (int h = blk ? 0 : sub; h < NKV; h += blk ? 1 : cw) {
                    for (int mi = 0; mi < m; ++mi) {
                        const int i = i0 + mi;
                        const float * kv = g_k4[si] + (size_t)mi * (NKV * HD) + h * HD;
                        const float * vv = g_v4[si] + (size_t)mi * (NKV * HD) + h * HD;
                        // wave 30: K runs the two-pass head stage straight into
                        // the fp32 cache and the fp16 copy; V keeps memcpy+f16
                        // (the fused V copy measured 0.72x).
#ifdef TL_KV16_OFF
                        qk_head_2pass(kv, a->kn[l], a->cosT, a->sinT, i,
                                      pkh + ((size_t)h * npad + i) * HD,
                                      a->KC + (((size_t)l * NKV + h) * a->maxT + i) * HD);
                        memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + i) * HD, vv, HD * sizeof(float));
                        f32_to_f16_v(pvh + ((size_t)h * npad + i) * HD, vv, HD);
#else
                        float * kc32 = (g_attn_mode == 0)
                            ? a->KC + (((size_t)l * NKV + h) * a->maxT + i) * HD : nullptr;
                        _Float16 * k16 = a->KC16 + (((size_t)l * NKV + h) * a->maxT + i) * HD;
                        _Float16 * v16 = a->VC16 + (((size_t)l * NKV + h) * a->maxT + i) * HD;
                        if (direct_kv) {
                            // wave 43: write the fp16 mirror only; attention reads it.
                            qk_head_2pass(kv, a->kn[l], a->cosT, a->sinT, i, k16, nullptr);
                            f32_to_f16_v(v16, vv, HD);
                        } else {
                            qk_head_2pass(kv, a->kn[l], a->cosT, a->sinT, i,
                                          pkh + ((size_t)h * npad + i) * HD, kc32, k16);
                            if (g_attn_mode == 0)
                                memcpy(a->VC + (((size_t)l * NKV + h) * a->maxT + i) * HD, vv, HD * sizeof(float));
                            f32_to_f16_v(pvh + ((size_t)h * npad + i) * HD, vv, HD, v16);
                        }
#endif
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
        spert::Stream * st2 = get_stream2();
        const int nblk = (n + 15) / 16;
        int blk = (g_blk >= 0) ? g_blk : (nblk >= 4 ? 1 : 0);
        // wave 52: for 2..4 token blocks the column split leaves workers idle
        // (col1 uses 4, block mode uses nblk of 8). Run two independent 4-worker
        // column streams, each taking alternate blocks: bitwise equal, blocks
        // of 16 tokens are independent until the attention phase.
        int col2 = 0;
        if (g_blk < 0 && g_col2 && st2) {
            if (nblk == 4) blk = 0;
            if (nblk >= 2 && nblk <= 4) col2 = 1;
        }
        // wave 95: X100 host FFN helper. Take the last x blocks per layer out of
        // the A100 block round-robin and run their complete FFN sublayer
        // (o_proj+residual, ffn rmsnorm, gate+up+silu, down+residual) on the
        // otherwise idle X100 host cores. Auto (g_x100<0) picks x minimising
        // the combined FFN+qkv wall time and needs >= 0.35 ms per layer gain.
        // wave 96: constants re-measured in a clean window (A100 1.40 ms/wave,
        // X100 BK=256 FFN job 0.15 + 0.84*x ms/layer; wave-95 values were taken
        // under FlagGems load and overestimated X100 by ~35 pct).  The updated
        // model now also enables x=8 at nblk=48/56 (N=768/896) where it removes
        // one A100 wave, not just at nblk>=64.
        // wave 97: the auto model now also covers non-multiple-of-8 block counts
        // (partial last wave).  Baseline includes the wave-90 tail path when it
        // applies (rem 1/2/4: extra FFN 0.60/0.78/1.085 ms and qkv 0.212/0.308/
        // 0.441 ms per layer), and the X100 jobs use the measured curve (FFN
        // 0.95 + 0.725*x ms, qkv 0.50 + 0.21*x ms for x=1..8; A100 FFN wave
        // 1.38 ms, qkv wave 0.545 ms).  x need not leave a multiple of 8: the
        // partial last block is always inside the X100 tail range, so every
        // A100 block is a full 16-token block.  Measured wins at rem 1..6:
        // N=130 -15%, 408 -8%, 425 -15%, 445 -10%, 461 -13%, 477 -7%,
        // 576 -9%, 640 -5% (N=1024 path unchanged: x=8).
        // wave 98: the A100 cost model now includes the wave-90 column-split
        // tail on the remaining blocks (nblk-x leaves rem 1/2/4 and >= 9), for
        // the baseline and every candidate x alike.  A non-multiple-of-8
        // remainder can now be split: X100 takes some blocks and A100 runs
        // full 8-worker waves plus a column-split tail (e.g. nblk 41 x=8 ->
        // 33 = 4 waves + tail1; nblk 64 x=12 -> 52 = 6 waves + tail4).
        int x100x = 0;
        int qkvx_auto = 0;
        if (st2 && blk && !col2 && g_x100 != 0 && g_cap_layer < 0 && g_nw != 4) {
            if (g_x100 > 0) {
                x100x = std::min((int)g_x100, (int)nblk - 1);
                qkvx_auto = x100x;
            } else {
                // wave 107: auto model re-calibrated on K3 clean-window data after the
                // wave-106 f16 gate/up staging, fitted to the two-phase overlap model
                // (A100 and X100 slow each other while both run; separate FFN/qkv
                // block counts because the phases run their X100 jobs separately).
                const double Wf = 1.3838, Wq = 0.5454;        // A100 ms per full 8-block wave
                const double XFf = 0.9290, XPf = 0.4566;      // X100 FFN job ms/layer
                const double EAF = 0.0000, EXF = 0.1040;      // overlap slowdown (A / X)
                const double OVF = 0.2300, AXF = 0.0273;      // launch overhead; attn owrite extra per x
                const double XFq = 0.3350, XPq = 0.1888;      // X100 qkv job ms/layer
                const double EAQ = 0.0870, EXQ = 0.1930, OVQ = 0.0590;
                const double tf[8] = {0, 0.665, 0.847, 0, 1.074, 0, 0, 0};  // tail FFN extra
                const double tq[8] = {0, 0.306, 0.345, 0, 0.473, 0, 0, 0};  // tail qkv extra
                const double THR = 0.15;                  // min ms/layer gain to enable
                const bool qkv_ok = direct_kv && g_attn_mode == 1 && g_cap_layer < 0 &&
                                    !need_pq && g_x100_qkv;
                auto acost = [&](int nb, double wave, const double * t) {
                    const int r = nb & 7;
                    if (g_blk < 0 && g_tail && st2 && nb >= 9 &&
                        (r == 1 || r == 2 || r == 4))
                        return (double)(nb / 8) * wave + t[r];
                    return (double)((nb + 7) / 8) * wave;
                };
                auto phase = [](double a, double j, double ea, double ex) {
                    const double p = (1.0 + ea) / (1.0 + ex);
                    if (j <= p * a) return a + j * ((1.0 + ex) - 1.0 / p);
                    return (1.0 + ea) * a + j - p * a;
                };
                const double base_f = acost((int)nblk, Wf, tf);
                const double base_q = acost((int)nblk, Wq, tq);
                const double base = base_f + (qkv_ok ? base_q : 0.0);
                double best_q = base_q;
                int bx_q = 0;
                if (qkv_ok) {
                    for (int x = 1; x < nblk && x <= 24; ++x) {
                        const double j = XFq + (double)x * XPq;
                        const double w = phase(acost((int)nblk - x, Wq, tq), j, EAQ, EXQ) + OVQ;
                        if (w < best_q - 1e-9) { best_q = w; bx_q = x; }
                    }
                }
                double best_f = base_f;
                int bx_f = 0;
                for (int x = 1; x < nblk && x <= 24; ++x) {
                    const double j = XFf + (double)x * XPf;
                    const double w = phase(acost((int)nblk - x, Wf, tf), j, EAF, EXF) + OVF + AXF * x;
                    if (w < best_f - 1e-9) { best_f = w; bx_f = x; }
                }
                // wave 115: FFN stage cost model after the wave-113/114 A8 direct
                // epilogue.  (a) When the X100 job is the bottleneck the measured
                // ffn phase tracks max(A100, job) + OVF: K3 clean window N=1024
                // x=16 ffn 9.04 vs job busy 8.71, x=17 9.38 vs 9.19, N=512 x=8
                // 4.94 vs 4.74-5.02.  The wave-107 phase() term added
                // a*EXF/(1+EXF) on top of the already measured busy time and
                // over-charged job-bound x by 0.6-1.1 ms/layer (kept x=15 at
                // nblk=64 and x=7 at nblk=32 where x=16 / x=8 measure 14 ms /
                // 8 ms faster).  (b) XPf 0.4566 -> 0.48 and tf1 0.665 -> 0.85:
                // clean-window busy/layer slope x=8..24 and tail1 points (N=1024
                // x=15 ffn 9.53 vs 6*Wf 8.303; N=1056 x=16 beats x=17).  Old-model
                // pick is kept unless the new cost beats it by >= 0.08 ms/layer
                // (>= 0.25 for x > 16, the extrapolated range: measured N=1088
                // x=18 and N=1280 x=20 are slower than x=16 by 0.1-0.4 ms/layer).
                const double tf_n[8] = {0, 0.850, 0.847, 0, 1.074, 0, 0, 0};
                const double XPf_n = 0.4800;
                auto ffnew = [&](int x) {
                    if (x == 0) return acost((int)nblk, Wf, tf_n);
                    const double a = acost((int)nblk - x, Wf, tf_n);
                    const double j = XFf + (double)x * XPf_n;
                    return (j > a ? j : a) + OVF + AXF * x;
                };
                {
                    const double b0 = ffnew(0);
                    double bn = b0;
                    int bxn = 0;
                    for (int x = 1; x < nblk && x <= 24; ++x) {
                        const double w = ffnew(x);
                        if (w < bn - 1e-9) { bn = w; bxn = x; }
                    }
                    const double margin = (bxn > 16) ? 0.25 : 0.08;
                    if (bxn > 0 && bn < b0 - THR && ffnew(bx_f) - bn >= margin) {
                        bx_f = bxn;
                        best_f = bn;
                    }
                }
                // wave 117: qkv selector max-form refit (K3 clean window after
                // wave 113/114; 24 xq=0 points N=144..1344 and 84 qkv scan
                // points): A100 wave Wq 0.5454 -> 0.543, tails 0.306/0.345/0.473
                // -> 0.24/0.31/0.40 (xq=0 fit MAE 0.023 ms/l); X100 qkv job
                // slope 0.1888 -> 0.230 ms/l/block; A100 slows by QCq while the
                // job runs (min(A,j)); OVQ 0.06.  Old-model pick is kept unless
                // the new cost beats it by 0.12 ms/l (above the 0.05-0.1 scan
                // noise): changes only nblk 32, 64, 85, 96 (qkvx = xf) and keeps
                // the measured anchors (nblk 58 xq=10, 37 xq=5, 48 xq=8,
                // 56 xq=12, 69 xq=13, 80 xq=16, 88 xq=20, 90 xq=18, 91 xq=19).
                const double Wq_n = 0.543;
                const double tq_n[8] = {0, 0.240, 0.310, 0, 0.400, 0, 0, 0};
                const double XFq_n = 0.106, XPq_n = 0.230;
                const double QCq = 0.13, OVQ_n = 0.06;
                auto qkvnew = [&](int x) {
                    const double a = acost((int)nblk - x, Wq_n, tq_n);
                    const double j = XFq_n + (double)x * XPq_n;
                    const double m = a + QCq * (a < j ? a : j);
                    return (m > j ? m : j) + OVQ_n;
                };
                {
                    const double bo = (bx_q > 0) ? qkvnew(bx_q) : 1e30;
                    double bn = bo;
                    int bxn = bx_q;
                    for (int x = 1; x < nblk && x <= 24; ++x) {
                        const double w = qkvnew(x);
                        if (w < bn - 1e-9) { bn = w; bxn = x; }
                    }
                    if (bxn > 0 && bo - bn >= 0.12) bx_q = bxn;
                }
                if (bx_f > 0 && best_f + best_q < base - THR) {
                    x100x = bx_f;
                    qkvx_auto = (qkv_ok && bx_q > 0 && best_q < base_q - 1e-9) ? bx_q : 0;
                }
            }
            if (x100x < 0) x100x = 0;
            if (x100x > 24) x100x = 24;   // x100ffn::XMAX scratch block slots
            if (qkvx_auto > 24) qkvx_auto = 24;
            if (qkvx_auto > (int)nblk - 1) qkvx_auto = (int)nblk - 1;
        }
        // wave 96: build the X100 int8 weights (7 matrices) once; when the
        // default direct-KV attn path is active the same last x100x blocks also
        // run their q/k/v GEMMs on X100 during the qkv phase (head stage stays
        // on A100: qkv_head_x100 kernel below reads the fp32 staging buffers).
        int qkvx = 0;
        if (x100x > 0) {
            if (!x100ffn::ready() &&
                x100ffn::build_weights(a.wq, a.wk, a.wv, a.wo, a.wg, a.wu, a.wd, HID, NH, NKV, FF, NL) != 0) {
                fprintf(stderr, "wave96: x100 weight build failed, A100 only\n");
                x100x = 0;
                qkvx_auto = 0;
            } else if (blk && !col2 && direct_kv && g_attn_mode == 1 &&
                       g_cap_layer < 0 && !need_pq && g_x100_qkv) {
                // wave 117: TL_PREFILL_X100_QKVX forces the X100 qkv block
                // count independently of the FFN x (same knob as dense/ds1b);
                // used for the selector scan and A/B with a fixed FFN pick.
                const char * qkx = getenv("TL_PREFILL_X100_QKVX");
                const int qkforce = (qkx && atoi(qkx) > 0) ? atoi(qkx) : 0;
                qkvx = qkforce > 0 ? std::min(qkforce, (int)nblk - 1) : qkvx_auto;
            }
        }
        g_x100_pick_f = x100x;
        g_x100_pick_q = qkvx;
        const int qlim = qkvx > 0 ? nblk - qkvx : 0;
        if (qkvx > 0) x100ffn::start_qkv(l, xb, a.an[l], nblk - qkvx, nblk, n,
                                         a.qn[l], a.kn[l], a.cosT, a.sinT,
                                         g_qh, a.KC16, a.VC16, 16 * (nblk - qkvx), npad, a.maxT);
        // wave 90: blocks left after the full 8-worker waves run with a column
        // split so the idle workers help (rem 1: cw4 one stream, rem 2: cw4 both
        // streams, rem 4: cw2 two blocks per stream).  Full waves stay in block
        // mode with the qf16 / fused FFN fast paths.
        // wave 98: the tail covers the A100 block range, not nblk: qkv runs on
        // nblk when X100 does not offload qkv (qlim==0), ffn excludes the last
        // x100x blocks.  Both kernels stop their block round-robin at tail_b0.
        auto tail_of = [&](int nb, int * tm, int * tb) {
            *tm = 0; *tb = 0;
            if (!(g_blk < 0 && g_tail && st2 && !col2 && blk && nb >= 9)) return;
            const int rem = nb & 7;
            if (rem == 1) { *tm = 1; *tb = nb - 1; }
            else if (rem == 2) { *tm = 2; *tb = nb - 2; }
            else if (rem == 4) { *tm = 4; *tb = nb - 4; }
        };
        int tail_mode = 0, tail_b0 = 0;        // qkv
        int tail_mode_f = 0, tail_b0_f = 0;    // ffn
        tail_of((int)(qkvx > 0 ? nblk - qkvx : nblk), &tail_mode, &tail_b0);
        tail_of((int)(x100x > 0 ? nblk - x100x : nblk), &tail_mode_f, &tail_b0_f);
        const int nw = (blk && st2 && g_nw != 4) ? 8 : 4;
        auto fa = st->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_pq, g_qh, g_kh, g_vh,
                             n, npad, l, need_pq, direct_kv, 0, nw, blk, 0, col2,
                             tail_mode, tail_b0, qlim);
        if (blk && st2 && nw == 8) {
            auto fa2 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_pq, g_qh,
                                   g_kh, g_vh, n, npad, l, need_pq, direct_kv, 4, 8, 1, 0, 0,
                                   tail_mode, tail_b0, qlim);
            if (!fa2.valid()) fprintf(stderr, "wave19: qkv stream2 launch not admitted\n");
            fa.sync();
            fa2.sync();
        } else if (col2) {
            auto fa2 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_pq, g_qh,
                                   g_kh, g_vh, n, npad, l, need_pq, direct_kv, 4, 4, 0, 1, 1,
                                   0, 0, qlim);
            if (!fa2.valid()) fprintf(stderr, "wave52: qkv col2 stream2 launch not admitted\n");
            fa.sync();
            fa2.sync();
        } else {
            fa.sync();
        }
        if (tail_mode) {
            auto ft0 = st->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_pq, g_qh,
                                  g_kh, g_vh, n, npad, l, need_pq, direct_kv, 0, 4, 0, 0, 0,
                                  tail_mode, tail_b0, qlim);
            if (!ft0.valid()) fprintf(stderr, "wave90: qkv tail stream0 launch not admitted\n");
            if (tail_mode == 2 || tail_mode == 4) {
                auto ft1 = st2->launch(spert::Grid{4u}, qkv_kernel, &a, g_qa, a_row, xb, g_pq,
                                       g_qh, g_kh, g_vh, n, npad, l, need_pq, direct_kv, 4, 4,
                                       0, 1, 0, tail_mode, tail_b0, qlim);
                if (!ft1.valid()) fprintf(stderr, "wave90: qkv tail stream1 launch not admitted\n");
                ft0.sync();
                ft1.sync();
            } else {
                ft0.sync();
            }
        }
        if (qkvx > 0) x100ffn::wait();   // X100 wrote pqh / KC16 / VC16 for its blocks
        clock_gettime(CLOCK_MONOTONIC, &tq1);
        g_qkv_ms += (tq1.tv_sec - tq0.tv_sec) * 1e3 + (tq1.tv_nsec - tq0.tv_nsec) * 1e-6;

        // B. blocked causal attention. Default: SMT block matmul on the A100 cluster
        //    (fp16 Q/K/V, same kv cache written above); host OpenBLAS is the reference
        //    and fallback path, selected with qwen_prefill_set_attn(0).
        struct timespec ta0, ta1;
        clock_gettime(CLOCK_MONOTONIC, &ta0);
        int arc = -1;
        int pre_a8 = 0;   // wave 114: attention wrote the X100 A8 blocks itself
        int x100_prestarted = 0;   // wave 127: X100 FFN job started during attention
        const int use_oa16 = (g_oa16 && g_attn_mode == 1 && g_cap_layer < 0) ? 1 : 0;
        if (g_attn_mode == 1) {
            const int a8_ok = (g_x100_a8 && x100x > 0 && x100ffn::ready() &&
                               NH == 2 * NKV && HD == 128 && x100ffn::BK == 2 * HD) ? 1 : 0;
            if (use_oa16) tl_prefill_attn_set_a16(g_oa16_buf, n);
            if (x100x > 0) tl_prefill_attn_set_owrite(16 * (nblk - x100x));
            if (a8_ok)
                tl_prefill_attn_set_a8(x100ffn::a8_base(), (long)x100ffn::a8_stride(),
                                       (NH * HD) / x100ffn::BK, x100ffn::BK, x100ffn::BLK_BYTES,
                                       16 * (nblk - x100x), n);
            spert::Stream * st2 = qg::get_stream2();
            const void * ak = g_kh;
            const void * av = g_vh;
            long khs = (long)npad * HD, vhs = khs;
#ifndef TL_KV16_OFF
            if (direct_kv) {
                ak = a.KC16 + (size_t)l * NKV * maxT * HD;
                av = a.VC16 + (size_t)l * NKV * maxT * HD;
                khs = vhs = (long)maxT * HD;
            }
#endif
            int handled = 0;
            if (g_overlap && x100x > 0 && x100ffn::ready() && blk && !col2 && st2) {
                // wave 127: the X100 FFN job only needs the last x100x token blocks
                // (qblocks qb_first..nqb-1).  Launch attention without blocking,
                // poll the kernel's per-slot qblock completion bits and start the
                // X100 job as soon as those qblocks are done, so it overlaps the
                // rest of the attention launch.
                const int qb_first = (16 * (nblk - x100x)) / 64;
                const int nqb_att = npad / 64;
                const int ntask = NH / (NH / NKV);
                if (qb_first < nqb_att) {
                    tl_prefill_attn_prog_reset();
                    const int lrc = tl_prefill_attn_smt2_hs_async(st, st2, g_qh, ak, av, g_pa, npad,
                                                                  NH, NH / NKV, (long)NH * HD, (long)HD,
                                                                  khs, vhs);
                    if (lrc == 0) {
                        const double t_ov0 = now_ms();
                        int all_done = 0;
                        for (;;) {
                            all_done = 1;
                            for (int qb = qb_first; qb < nqb_att; qb++) {
                                if (tl_prefill_attn_prog_count(qb) < ntask) { all_done = 0; break; }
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
                if (st2)
                    arc = tl_prefill_attn_smt2_hs(st, st2, g_qh, ak, av, g_pa, npad, NH, NH / NKV,
                                                  (long)NH * HD, (long)HD, khs, vhs);
                if (arc != 0)
                    arc = tl_prefill_attn_smt_hs(st, g_qh, ak, av, g_pa, npad, NH, NH / NKV,
                                                 (long)NH * HD, (long)HD, khs, vhs);
            }
            if (a8_ok) {
                pre_a8 = (arc == 0 && tl_prefill_attn_a8_written() > 0) ? 1 : 0;
                tl_prefill_attn_set_a8(nullptr, 0, 0, 0, 0, -1, 0);
            }
            tl_prefill_attn_set_a16(nullptr, 0);
            if (x100x > 0) tl_prefill_attn_set_owrite(-1);
        }
        if (arc != 0) {
            if (g_attn_mode == 1)
                fprintf(stderr, "prefill_attn: smt rc=%d, falling back to OpenBLAS\n", arc);
            if (!need_pq)
                for (size_t t = 0; t < (size_t)n * NH * HD; ++t) g_pq[t] = (float)g_qh[t];
            prefill_attn(g_pq, a.KC + (size_t)l * NKV * maxT * HD,
                         a.VC + (size_t)l * NKV * maxT * HD, g_pa, n, maxT, 64);
        }
        uint8_t * oa16p = (use_oa16 && arc == 0) ? g_oa16_buf : nullptr;
        clock_gettime(CLOCK_MONOTONIC, &ta1);
        g_attn_ms += (ta1.tv_sec - ta0.tv_sec) * 1e3 + (ta1.tv_nsec - ta0.tv_nsec) * 1e-6;
        if (l == g_cap_layer) {
            const size_t qn = (size_t)NH * npad * HD, kn = (size_t)NKV * npad * HD;
            const size_t on = (size_t)npad * NH * HD;
            if (g_cap_n != npad) {
                free(g_cap_q); free(g_cap_k); free(g_cap_v); free(g_cap_o); free(g_cap_qf);
                g_cap_q = (_Float16 *)malloc(qn * 2);
                g_cap_k = (_Float16 *)malloc(kn * 2);
                g_cap_v = (_Float16 *)malloc(kn * 2);
                g_cap_o = (float *)malloc(on * 4);
                g_cap_qf = (float *)malloc(on * 4);
                g_cap_n = npad;
            }
            memcpy(g_cap_q, g_qh, qn * 2);
            memcpy(g_cap_k, g_kh, kn * 2);
            memcpy(g_cap_v, g_vh, kn * 2);
            memcpy(g_cap_o, g_pa, on * 4);
            memcpy(g_cap_qf, g_pq, (size_t)n * NH * HD * 4);
        }

        // C. o_proj + residual + FFN for all tokens; lm_head once on the last layer
        struct timespec tf0, tf1;
        clock_gettime(CLOCK_MONOTONIC, &tf0);
        // wave 19: same block round-robin as the qkv pass. In block mode the
        // last token's final norm + lm_head run on the worker that owns the last
        // block (a single-core GEMV, measured in the phase probe); column mode
        // keeps the four-way VOCAB split.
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
            const bool fuse_ffn = blk && g_ffnfuse && g_siluf && g_silu3 && g_gf16 &&
                                  (FF % 128 == 0) && (HID % 128 == 0) &&
                                  sb82.data && sb82.size >= ff_in_a16 + ff_out_a16 + 8192 + 128;
            // wave 86: f32 C chunk in TCM for the o_proj/down GEMM epilogue fusion.
            // The chunk (16 x 512 f32 = 32768 B) sits at the tail of the shared
            // buffer, above every live FFN layout (input + output A16 + scratch).
            const size_t res_tcm_bytes = (size_t)16 * 512 * sizeof(float);
            const size_t res_tcm_off = sb82.data && sb82.size > res_tcm_bytes
                ? ((sb82.size - res_tcm_bytes) & ~(size_t)63) : 0;
            const size_t ffn_tcm_need = ff_in_a16 + ff_out_a16 + 8192 + 128;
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
                    quantize_pack16(pa + (size_t)i0 * (NH * HD), NH * HD, qai, pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                } else {
                    for (int mi = 0; mi < 16; ++mi) {
                        if (mi < m) memcpy(g_at4[si] + (size_t)mi * (NH * HD),
                                           pa + (size_t)(i0 + mi) * (NH * HD), NH * HD * sizeof(float));
                        else memset(g_at4[si] + (size_t)mi * (NH * HD), 0, NH * HD * sizeof(float));
                    }
                    quantize_pack16(g_at4[si], NH * HD, qai, pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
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
                            for (int j = o0; j < o1; ++j) xb[(size_t)(i0 + mi) * HID + j] += g_o4[si][(size_t)mi * HID + j];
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
                    quantize_pack16(g_xs[si][0], HID, qai, pick_a16(ctx, wid, (size_t)(FF / 128) * 2304));
                }
                t1 = now_ms();
                if (wid == 0) g_fb[2] += t1 - t0;
                t0 = now_ms();
                uint8_t * a16p;
                const bool siluf = blk && g_siluf;
                const bool gf16 = siluf && g_gf16;
                if (fuse_ffn) {
                    uint8_t * a16in = (uint8_t *)sb82.data;
                    uint8_t * ao = (uint8_t *)(((uintptr_t)(a16in + ff_in_a16) + 63) & ~(uintptr_t)63);
                    uint8_t * scr = (uint8_t *)(((uintptr_t)(ao + ff_out_a16) + 63) & ~(uintptr_t)63);
                    m16_ffn_silu_f16_w82(a16in, (const uint8_t *)Bp(a->wg[l], l, 4),
                                         (const uint8_t *)Bp(a->wu[l], l, 5), ao, scr,
                                         FF, HID / 32, g_xor_on());
                    t1 = now_ms();
                    if (wid == 0) g_fb[3] += t1 - t0;
                    a16p = ao;
                } else {
                    a16p = pick_a16(ctx, wid, (size_t)(FF / 128) * 2304);
                    if (gf16) {
                        gemm16_slice16(Bp(a->wg[l], l, 4), a16p, g_g16[si], FF, HID);
                        gemm16_slice16(Bp(a->wu[l], l, 5), a16p, g_u16[si], FF, HID);
                    } else {
                        gemm16_slice(Bp(a->wg[l], l, 4), a16p, g_g4[si], FF, HID);
                        gemm16_slice(Bp(a->wu[l], l, 5), a16p, g_u4[si], FF, HID);
                    }
                    t1 = now_ms();
                    if (wid == 0) g_fb[3] += t1 - t0;
                    t0 = now_ms();
                    if (!blk) ctx->sync();
                    t1 = now_ms();
                    if (wid == 0) g_fb[6] += t1 - t0;
                    t0 = now_ms();
                    if (siluf) {
                        if (gf16) {
                            if (g_silu2) {
                                if (g_silu3) silu_qpack16_f16_exp2_w78(g_g16[si], g_u16[si], FF, a16p);
                                else silu_qpack16_f16_exp2(g_g16[si], g_u16[si], FF, a16p);
                            }
                            else if (g_silur) silu_qpack16_f16_rec7(g_g16[si], g_u16[si], FF, a16p);
                            else silu_qpack16_f16(g_g16[si], g_u16[si], FF, a16p);
                        }
                        else silu_qpack16_f32(g_g4[si], g_u4[si], FF, a16p);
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
                    if (!siluf) quantize_pack16(g_g4[si], FF, qai, a16p);
                }
                t1 = now_ms();
                if (wid == 0) g_fb[7] += t1 - t0;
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
                            for (int j = o0; j < o1; ++j) xb[(size_t)(i0 + mi) * HID + j] += g_d4[si][(size_t)mi * HID + j];
                }
                t1 = now_ms();
                if (wid == 0) g_fb[1] += t1 - t0;
                if (!blk) ctx->sync();
            }
            // wave 19: block mode runs the last token norm + lm_head in a
            // separate four-way split launch after both streams finish (below);
            // the column path keeps the inline version.
            if (l == NL - 1 && !blk && !tail && (!col2 || (((n - 1) / 16) & 1) == sid)) {
                const float * xl = xb + (size_t)(n - 1) * HID;
                rmsnorm(xl, a->nf, g_xn[wid], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[wid], HID, qai);
                gemv_slice1(a->lm, g_xn[wid], a->logits, VOCAB, HID);
                ctx->sync();
                if (pid == 0) {
                    int best = tlrv::argmax_f32(a->logits, VOCAB);
                    a->logits[VOCAB] = (float)best;
                }
            }
        };
        int x100_lim = 0;
        if (x100x > 0 && x100ffn::ready()) {
            x100_lim = nblk - x100x;
            if (!x100_prestarted)
                x100ffn::start(l, g_pa, a.fn[l], xb, nblk - x100x, nblk, n, pre_a8);
        } else if (x100x > 0) {
            x100x = 0;
            tail_mode_f = 0; tail_b0_f = 0;
        }
        auto fc = st->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 0, nw, blk, 0, col2,
                             tail_mode_f, tail_b0_f, oa16p, x100_lim);
        if (blk && st2 && nw == 8) {
            auto fc2 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 8, 1, 0, 0,
                                   tail_mode_f, tail_b0_f, oa16p, x100_lim);
            if (!fc2.valid()) fprintf(stderr, "wave19: ffn stream2 launch not admitted\n");
            fc.sync();
            fc2.sync();
        } else if (col2) {
            auto fc2 = st2->launch(spert::Grid{4u}, ffn_kernel, &a, g_qa, a_row, xb, g_pa, n, l, 4, 4, 0, 1, 1,
                                   0, 0, oa16p, x100_lim);
            if (!fc2.valid()) fprintf(stderr, "wave52: ffn col2 stream2 launch not admitted\n");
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
        // wave 19: block-mode lm_head. Both streams have finished the last
        // layer, so the last xb row is final; splitting VOCAB four ways on
        // stream 1 is ~4x faster than the single-worker GEMV (~40 ms at N=1024).
        if ((blk || tail_mode || tail_mode_f) && l == NL - 1) {
            // wave 43: split the VOCAB tiles over eight workers on two streams
            // when block mode already runs eight (tile boundaries stay 32-aligned).
            const int nw_lm = (g_lm8 && st2 && nw == 8 && (VOCAB % 32) == 0 && (VOCAB / 32) >= 8) ? 8 : 4;
            auto lm_kernel = [](spert::Context * ctx, Args * a, uint8_t * qa, size_t a_row,
                                float * xb, int n, int wbase, int nw_lm) {
                const uint32_t wid = (uint32_t)wbase + ctx->program_id(0);
                uint8_t * qai = qa + (size_t)wid * a_row * 16;
                const float * xl = xb + (size_t)(n - 1) * HID;
                rmsnorm(xl, a->nf, g_xn[wid], HID, 1e-6f);
                spacemit_kernels::rvv::quantize_a_row_i8(32, g_xn[wid], HID, qai);
                const int nt = VOCAB / 32, base = nt / nw_lm, rem = nt % nw_lm;
                const int t0 = (int)wid * base + std::min((int)wid, rem);
                const int tc = base + ((int)wid < rem ? 1 : 0);
                const int n0 = t0 * 32, n1 = std::min((int)VOCAB, (t0 + tc) * 32);
                if (n0 < n1) {
                    const size_t g = (size_t)(HID / 32) * 576;
                    const uint8_t * b = (const uint8_t *)a->lm + (size_t)(n0 / 32) * g;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, b, nullptr, a->logits + n0, 1,
                                                             (size_t)(n1 - n0), HID / 32, VOCAB);
                }
                if (nw_lm == 4) {
                    ctx->sync();
                    if (wid == 0) {
                        int best = tlrv::argmax_f32(a->logits, VOCAB);
                        a->logits[VOCAB] = (float)best;
                    }
                }
            };
            if (nw_lm == 8) {
                auto f1 = st->launch(spert::Grid{4u}, lm_kernel, &a, g_qa, a_row, xb, n, 0, 8);
                auto f2 = st2->launch(spert::Grid{4u}, lm_kernel, &a, g_qa, a_row, xb, n, 4, 8);
                if (!f1.valid()) fprintf(stderr, "wave43: lm_head launch1 not admitted\n");
                if (!f2.valid()) fprintf(stderr, "wave43: lm_head launch2 not admitted\n");
                f1.sync();
                f2.sync();
                int best = tlrv::argmax_f32(a.logits, VOCAB);
                a.logits[VOCAB] = (float)best;
            } else {
                auto fh = st->launch(spert::Grid{4u}, lm_kernel, &a, g_qa, a_row, xb, n, 0, 4);
                if (!fh.valid()) fprintf(stderr, "wave19: lm_head launch not admitted\n");
                fh.sync();
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &tf1);
        g_ffn_ms += (tf1.tv_sec - tf0.tv_sec) * 1e3 + (tf1.tv_nsec - tf0.tv_nsec) * 1e-6;
    }
    struct timespec tt1;
    clock_gettime(CLOCK_MONOTONIC, &tt1);
    g_total_ms = (tt1.tv_sec - tt0.tv_sec) * 1e3 + (tt1.tv_nsec - tt0.tv_nsec) * 1e-6;
    g_attn_tcm = tl_prefill_attn_tcm();
    return 0;
}

extern "C" double qwen_prefill_get_ovwait() { return qg::g_ovwait_ms; }
extern "C" void qwen_decode_set_dual(int m) { qg::g_decode_dual = m ? 1 : 0; }
extern "C" int qwen_decode_get_dual() { return qg::g_decode_dual; }
extern "C" void qwen_decode_set_localhead(int m) { qg::g_localhead = m ? 1 : 0; }
extern "C" int qwen_decode_get_localhead() { return qg::g_localhead; }
extern "C" void qwen_prefill_set_attn(int mode) { qg::g_attn_mode = mode ? 1 : 0; }
extern "C" void qwen_prefill_set_blk(int mode) { qg::g_blk = mode < 0 ? -1 : (mode ? 1 : 0); }
extern "C" int qwen_prefill_get_blk() { return qg::g_blk; }
extern "C" void qwen_prefill_set_nw(int n) { qg::g_nw = (n == 4 || n == 8) ? n : 0; }
extern "C" void qwen_prefill_set_siluf(int m) { qg::g_siluf = m ? 1 : 0; }
extern "C" void qwen_prefill_set_gf16(int m) { qg::g_gf16 = m ? 1 : 0; }
extern "C" void qwen_prefill_set_of16(int m) { qg::g_of16 = m ? 1 : 0; }
extern "C" void qwen_prefill_set_rec7(int m) { qg::g_silur = m ? 1 : 0; }
extern "C" void qwen_prefill_set_directkv(int m) { qg::g_directkv = m ? 1 : 0; }
extern "C" int qwen_prefill_get_directkv() { return qg::g_directkv; }
extern "C" void qwen_prefill_set_lm8(int m) { qg::g_lm8 = m ? 1 : 0; }
extern "C" int qwen_prefill_get_lm8() { return qg::g_lm8; }
extern "C" void qwen_prefill_set_col2(int m) { qg::g_col2 = m ? 1 : 0; }
extern "C" int qwen_prefill_get_col2() { return qg::g_col2; }
extern "C" void qwen_prefill_set_tail(int m) { qg::g_tail = m ? 1 : 0; }
extern "C" int qwen_prefill_get_tail() { return qg::g_tail; }
extern "C" void qwen_prefill_set_oa16(int m) { qg::g_oa16 = m ? 1 : 0; }
extern "C" int qwen_prefill_get_oa16() { return qg::g_oa16; }
extern "C" void qwen_prefill_set_packold(int m) { qg::g_packold = m ? 1 : 0; }
extern "C" int qwen_prefill_get_packold() { return qg::g_packold; }
extern "C" int qwen_prefill_get_rec7() { return qg::g_silur; }
extern "C" int qwen_prefill_get_gf16() { return qg::g_gf16; }
extern "C" int qwen_prefill_get_of16() { return qg::g_of16; }
extern "C" int qwen_prefill_get_siluf() { return qg::g_siluf; }
extern "C" void qwen_prefill_set_silu2(int m) { qg::g_silu2 = m ? 1 : 0; }
extern "C" int qwen_prefill_get_silu2() { return qg::g_silu2; }
extern "C" void qwen_prefill_set_silu3(int m) { qg::g_silu3 = m ? 1 : 0; }
extern "C" void qwen_prefill_set_ffnfuse(int m) { qg::g_ffnfuse = m ? 1 : 0; }
extern "C" int qwen_prefill_get_ffnfuse() { return qg::g_ffnfuse; }
extern "C" int qwen_prefill_get_silu3() { return qg::g_silu3; }
extern "C" int qwen_prefill_get_nw() { return qg::g_nw; }

extern "C" void qwen_prefill_get_times(double * attn_ms, double * total_ms,
                                       unsigned long long * tcm) {
    if (attn_ms) *attn_ms = qg::g_attn_ms;
    if (total_ms) *total_ms = qg::g_total_ms;
    if (tcm) *tcm = qg::g_attn_tcm;
}

// wave 13: 0 = original blob + in-kernel XOR, 1 = pre-XOR'd blob + nox kernel
extern "C" void qwen_prefill_set_xor(int mode) { qg::g_xor_want = mode ? 1 : 0; }
extern "C" int qwen_prefill_get_xor() { return qg::g_xor_on() ? 1 : 0; }
extern "C" void qwen_prefill_set_x100(int v) { qg::g_x100 = v; }
// wave 107: last selected X100 block counts (FFN and qkv, auto or forced)
extern "C" void qwen_prefill_get_x100_pick(int * xf, int * xq) {
    if (xf) *xf = qg::g_x100_pick_f;
    if (xq) *xq = qg::g_x100_pick_q;
}
extern "C" void qwen_prefill_set_x100_pb(long long v) { x100ffn::set_panel_budget((size_t)v); }
extern "C" long long qwen_prefill_get_x100_pb() { return (long long)x100ffn::panel_budget(); }
extern "C" void qwen_prefill_set_x100_rgo(int v) { x100ffn::set_rgo(v); }
extern "C" int qwen_prefill_get_x100_cfg() { return qg::g_x100; }
extern "C" void * qwen_prefill_x100_a8() { return x100ffn::a8_base(); }
extern "C" long qwen_prefill_x100_a8_cfg(int * nb_a8, int * blkbytes, int * bk) {
    if (nb_a8) *nb_a8 = (qg::NH * qg::HD) / x100ffn::BK;
    if (blkbytes) *blkbytes = x100ffn::BLK_BYTES;
    if (bk) *bk = x100ffn::BK;
    return (long)x100ffn::a8_stride();
}
// wave 95: X100 FFN helper stats: out[0]=busy ms summed over layers (start->all
// workers done), out[1]=int8 weight build ms (first use), out[2]=blocks done.
extern "C" void qwen_prefill_get_x100(double * out) {
    if (!out) return;
    out[0] = x100ffn::busy_ms();
    out[1] = x100ffn::build_ms();
    out[2] = (double)x100ffn::blocks();
}
extern "C" void qwen_prefill_get_x100_stages(double * out) { x100ffn::stage_ms(out); }
// wave 96: X100 qkv offload knob + stats: out[0]=busy ms, out[1]=blocks,
// out[2..5]=stages norm+quant / Q gemm / K gemm / V gemm (ms, summed).
extern "C" void qwen_prefill_set_x100_qkv(int v) { qg::g_x100_qkv = v ? 1 : 0; }
extern "C" int qwen_prefill_get_x100_qkv_cfg() { return qg::g_x100_qkv; }
extern "C" void qwen_prefill_get_x100_qkv(double * out) {
    if (out) x100ffn::qkv_stats(out);
}

extern "C" void qwen_prefill_get_phases(double * qkv_ms, double * ffn_ms) {
    if (qkv_ms) *qkv_ms = qg::g_qkv_ms;
    if (ffn_ms) *ffn_ms = qg::g_ffn_ms;
}

// wave-7 probe: ffn block split, worker 0, ms summed over all layers/blocks:
// 0 o_proj gemm, 1 residual add, 2 rmsnorm+quantize, 3 gate+up gemm, 4 silu,
// 5 down (quantize+gemm), 6 barrier wait, 7 unused
extern "C" void qwen_prefill_get_ffn_split(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = qg::g_fb[i];
}

// wave-7 probe: qkv block split, worker 0, ms: 0 norm+quant, 1 qkv gemm,
// 2 barrier, 3 q head loop (qk-norm/rope/store), 4 kv head loop
extern "C" void qwen_prefill_get_qkv_split(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = qg::g_qb[i];
}

extern "C" void * qwen_prefill_stream() { return (void *)qg::get_stream(); }
extern "C" void * qwen_prefill_stream2() { return (void *)qg::get_stream2(); }

extern "C" void qwen_prefill_capture(int layer) { qg::g_cap_layer = layer; }

extern "C" void qwen_prefill_capture_ptrs(void ** q, void ** k, void ** v, void ** o,
                                          void ** qf, int * npad) {
    if (q) *q = qg::g_cap_q;
    if (k) *k = qg::g_cap_k;
    if (v) *v = qg::g_cap_v;
    if (o) *o = qg::g_cap_o;
    if (qf) *qf = qg::g_cap_qf;
    if (npad) *npad = qg::g_cap_n;
}
