// prefill_m16.h - 16-row (m16) IME2 prefill GEMM and RVV helpers.
//
// Verbatim extraction of the helper block in qwen_graph.cpp (waves 10-19) so a
// Qwen2-arch prefill clone can reuse the same kernels. Include INSIDE a
// namespace, after the model's enum { HID, NH, NKV, HD, FF, ... } is in scope
// and after these headers: <riscv_vector.h> <cstdint> <cstring> <ctime>
// <cmath>, ggml.h, ime_kernels.h, spert.hpp. The header defines static
// functions only, so every including translation unit gets a private copy.
//
// The A16 packed-activation buffer is declared here with the model's FF in the
// fallback size (FF/32 k-blocks worth of 32-column tiles plus slack).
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

// wave 60: x[i] += (float)y[i] for an f16 o_proj/down GEMM staging row.  Same
// helper as wave 59 in qwen_graph.cpp; shared by the DS/dense prefill clones.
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


// wave 51: single-pass per-head Qwen2 bias + rope + fp16/fp32 store.  The
// element ops and the rope vsetvl e32m2 chunking are identical to
// add_bias1 + rope_v + f32_to_f16_v (the bias add is elementwise, so doing it
// in two 64-lane halves instead of one 128-lane chunk is bitwise equal).
// out16b is the fp16 KV mirror, out32 the fp32 cache (either may be null).
static inline void bias_rope_head(const float * __restrict x, const float * __restrict bias,
                                  const float * __restrict cosT, const float * __restrict sinT,
                                  int pos, int hd, _Float16 * __restrict out16,
                                  _Float16 * __restrict out16b = nullptr,
                                  float * __restrict out32 = nullptr) {
    const int half = hd / 2;
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(half - d));
        vfloat32m2_t a = __riscv_vfadd_vv_f32m2(__riscv_vle32_v_f32m2(x + d, vl),
                                                __riscv_vle32_v_f32m2(bias + d, vl), vl);
        vfloat32m2_t b = __riscv_vfadd_vv_f32m2(__riscv_vle32_v_f32m2(x + half + d, vl),
                                                __riscv_vle32_v_f32m2(bias + half + d, vl), vl);
        vfloat32m2_t c = __riscv_vle32_v_f32m2(cs + d, vl);
        vfloat32m2_t s = __riscv_vle32_v_f32m2(sn + d, vl);
        vfloat32m2_t oa = __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(a, c, vl),
                                                 __riscv_vfmul_vv_f32m2(b, s, vl), vl);
        vfloat32m2_t ob = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(a, s, vl),
                                                 __riscv_vfmul_vv_f32m2(b, c, vl), vl);
        if (out32) {
            __riscv_vse32_v_f32m2(out32 + d, oa, vl);
            __riscv_vse32_v_f32m2(out32 + half + d, ob, vl);
        }
        vfloat16m1_t ha = __riscv_vfncvt_f_f_w_f16m1(oa, vl);
        vfloat16m1_t hb = __riscv_vfncvt_f_f_w_f16m1(ob, vl);
        __riscv_vse16_v_f16m1(out16 + d, ha, vl);
        __riscv_vse16_v_f16m1(out16 + half + d, hb, vl);
        if (out16b) {
            __riscv_vse16_v_f16m1(out16b + d, ha, vl);
            __riscv_vse16_v_f16m1(out16b + half + d, hb, vl);
        }
        d += (int)vl;
    }
}
// Bias add + fp16 (and optional fp32 / second fp16) store for V, one pass.
static inline void bias_head_f16(const float * __restrict x, const float * __restrict bias,
                                 int hd, _Float16 * __restrict out16,
                                 _Float16 * __restrict out16b = nullptr,
                                 float * __restrict out32 = nullptr) {
    int i = 0;
    while (i < hd) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(hd - i));
        vfloat32m4_t v = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(x + i, vl),
                                                __riscv_vle32_v_f32m4(bias + i, vl), vl);
        if (out32) __riscv_vse32_v_f32m4(out32 + i, v, vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(v, vl);
        __riscv_vse16_v_f16m2(out16 + i, h, vl);
        if (out16b) __riscv_vse16_v_f16m2(out16b + i, h, vl);
        i += (int)vl;
    }
}

// wave 58: same bias+rope / bias head stages for a GEMM output that was
// narrowed to fp16 straight into its head-major home (the 0.6B engine's wave-57
// per-head direct write ported to the DS/dense prefill engines).  The f16 row
// is widened back to f32 (exact) and then runs the exact bias_rope_head /
// bias_head_f16 arithmetic; only the GEMM output is rounded to fp16 one step
// earlier.  out16 may alias x (in-place head stage).
static inline void bias_rope_head16(const _Float16 * __restrict x, const float * __restrict bias,
                                    const float * __restrict cosT, const float * __restrict sinT,
                                    int pos, int hd, _Float16 * __restrict out16,
                                    _Float16 * __restrict out16b = nullptr,
                                    float * __restrict out32 = nullptr) {
    const int half = hd / 2;
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(half - d));
        vfloat32m2_t a = __riscv_vfadd_vv_f32m2(
            __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x + d, vl), vl),
            __riscv_vle32_v_f32m2(bias + d, vl), vl);
        vfloat32m2_t b = __riscv_vfadd_vv_f32m2(
            __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x + half + d, vl), vl),
            __riscv_vle32_v_f32m2(bias + half + d, vl), vl);
        vfloat32m2_t c = __riscv_vle32_v_f32m2(cs + d, vl);
        vfloat32m2_t s = __riscv_vle32_v_f32m2(sn + d, vl);
        vfloat32m2_t oa = __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(a, c, vl),
                                                 __riscv_vfmul_vv_f32m2(b, s, vl), vl);
        vfloat32m2_t ob = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(a, s, vl),
                                                 __riscv_vfmul_vv_f32m2(b, c, vl), vl);
        if (out32) {
            __riscv_vse32_v_f32m2(out32 + d, oa, vl);
            __riscv_vse32_v_f32m2(out32 + half + d, ob, vl);
        }
        vfloat16m1_t ha = __riscv_vfncvt_f_f_w_f16m1(oa, vl);
        vfloat16m1_t hb = __riscv_vfncvt_f_f_w_f16m1(ob, vl);
        __riscv_vse16_v_f16m1(out16 + d, ha, vl);
        __riscv_vse16_v_f16m1(out16 + half + d, hb, vl);
        if (out16b) {
            __riscv_vse16_v_f16m1(out16b + d, ha, vl);
            __riscv_vse16_v_f16m1(out16b + half + d, hb, vl);
        }
        d += (int)vl;
    }
}
static inline void bias_head_f16_16(const _Float16 * __restrict x, const float * __restrict bias,
                                    int hd, _Float16 * __restrict out16,
                                    _Float16 * __restrict out16b = nullptr,
                                    float * __restrict out32 = nullptr) {
    int i = 0;
    while (i < hd) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(hd - i));
        vfloat32m4_t v = __riscv_vfadd_vv_f32m4(
            __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x + i, vl), vl),
            __riscv_vle32_v_f32m4(bias + i, vl), vl);
        if (out32) __riscv_vse32_v_f32m4(out32 + i, v, vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(v, vl);
        __riscv_vse16_v_f16m2(out16 + i, h, vl);
        if (out16b) __riscv_vse16_v_f16m2(out16b + i, h, vl);
        i += (int)vl;
    }
}
// wave 58: runtime-hd (hd=128) clone of qwen_graph's qk_head_2pass16 for the
// dense qk-norm prefill.  Same arithmetic: full-row widen, rmsnorm, weight
// scale, second half slid down for the rope pair.
static inline void qk_head_2pass16h(const _Float16 * __restrict x, const float * __restrict w,
                                    const float * __restrict cosT, const float * __restrict sinT,
                                    int pos, int hd, _Float16 * __restrict out16,
                                    float * __restrict out32 = nullptr) {
    const int half = hd / 2;
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    size_t vl = __riscv_vsetvl_e16m2((size_t)hd);
    vfloat32m4_t row = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x, vl), vl);
    red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row, row, vl), red, vl);
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)hd + 1e-6f);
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

// wave 81: token-pair interleaved block head stages for the DS/dense prefill
// engines' qf16 block path (rows of one head are contiguous at stride hd; two
// rows' reduction / scalar rstd chains overlap and the norm weight or bias
// vector is loaded once per head block).  Bitwise equal to the per-row
// functions above called row by row (same per-row arithmetic and order; bytes
// verified in the wave-81 probe and engine logits).  Only hd == 128 takes the
// block body (the qf16 gate requires hd == 128); other hd falls back to the
// per-row functions.
static inline void bias_rope_head16_blk(const _Float16 * __restrict xbase,
                                        const float * __restrict bias,
                                        const float * __restrict cosT,
                                        const float * __restrict sinT,
                                        int pos0, int m, int hd,
                                        _Float16 * __restrict out16,
                                        _Float16 * __restrict out16b = nullptr) {
    if (hd != 128) {
        for (int mi = 0; mi < m; ++mi)
            bias_rope_head16(xbase + (size_t)mi * hd, bias, cosT, sinT, pos0 + mi, hd,
                             out16 + (size_t)mi * hd,
                             out16b ? out16b + (size_t)mi * hd : nullptr);
        return;
    }
    const int half = hd / 2;
    const size_t vl = __riscv_vsetvl_e32m2((size_t)half);
    vfloat32m2_t ba = __riscv_vle32_v_f32m2(bias, vl);
    vfloat32m2_t bb = __riscv_vle32_v_f32m2(bias + half, vl);
    for (int mi = 0; mi < m; mi += 2) {
        if (mi + 1 < m) {
            const _Float16 * x0 = xbase + (size_t)mi * hd;
            const _Float16 * x1 = xbase + (size_t)(mi + 1) * hd;
            _Float16 * o0 = out16 + (size_t)mi * hd;
            _Float16 * o1 = out16 + (size_t)(mi + 1) * hd;
            _Float16 * q0 = out16b ? out16b + (size_t)mi * hd : nullptr;
            _Float16 * q1 = out16b ? out16b + (size_t)(mi + 1) * hd : nullptr;
            vfloat32m2_t a0 = __riscv_vfadd_vv_f32m2(
                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x0, vl), vl), ba, vl);
            vfloat32m2_t b0 = __riscv_vfadd_vv_f32m2(
                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x0 + half, vl), vl), bb, vl);
            vfloat32m2_t a1 = __riscv_vfadd_vv_f32m2(
                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x1, vl), vl), ba, vl);
            vfloat32m2_t b1 = __riscv_vfadd_vv_f32m2(
                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x1 + half, vl), vl), bb, vl);
            const float * cs0 = cosT + (size_t)(pos0 + mi) * half;
            const float * sn0 = sinT + (size_t)(pos0 + mi) * half;
            const float * cs1 = cosT + (size_t)(pos0 + mi + 1) * half;
            const float * sn1 = sinT + (size_t)(pos0 + mi + 1) * half;
            vfloat32m2_t c0 = __riscv_vle32_v_f32m2(cs0, vl);
            vfloat32m2_t s0 = __riscv_vle32_v_f32m2(sn0, vl);
            vfloat32m2_t c1 = __riscv_vle32_v_f32m2(cs1, vl);
            vfloat32m2_t s1 = __riscv_vle32_v_f32m2(sn1, vl);
            vfloat32m2_t oa0 = __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(a0, c0, vl),
                                                      __riscv_vfmul_vv_f32m2(b0, s0, vl), vl);
            vfloat32m2_t ob0 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(a0, s0, vl),
                                                      __riscv_vfmul_vv_f32m2(b0, c0, vl), vl);
            vfloat32m2_t oa1 = __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(a1, c1, vl),
                                                      __riscv_vfmul_vv_f32m2(b1, s1, vl), vl);
            vfloat32m2_t ob1 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(a1, s1, vl),
                                                      __riscv_vfmul_vv_f32m2(b1, c1, vl), vl);
            vfloat16m1_t ha0 = __riscv_vfncvt_f_f_w_f16m1(oa0, vl);
            vfloat16m1_t hb0 = __riscv_vfncvt_f_f_w_f16m1(ob0, vl);
            vfloat16m1_t ha1 = __riscv_vfncvt_f_f_w_f16m1(oa1, vl);
            vfloat16m1_t hb1 = __riscv_vfncvt_f_f_w_f16m1(ob1, vl);
            __riscv_vse16_v_f16m1(o0, ha0, vl);
            __riscv_vse16_v_f16m1(o0 + half, hb0, vl);
            __riscv_vse16_v_f16m1(o1, ha1, vl);
            __riscv_vse16_v_f16m1(o1 + half, hb1, vl);
            if (out16b) {
                __riscv_vse16_v_f16m1(q0, ha0, vl);
                __riscv_vse16_v_f16m1(q0 + half, hb0, vl);
                __riscv_vse16_v_f16m1(q1, ha1, vl);
                __riscv_vse16_v_f16m1(q1 + half, hb1, vl);
            }
        } else {
            const _Float16 * x0 = xbase + (size_t)mi * hd;
            _Float16 * o0 = out16 + (size_t)mi * hd;
            _Float16 * q0 = out16b ? out16b + (size_t)mi * hd : nullptr;
            vfloat32m2_t a0 = __riscv_vfadd_vv_f32m2(
                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x0, vl), vl), ba, vl);
            vfloat32m2_t b0 = __riscv_vfadd_vv_f32m2(
                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(x0 + half, vl), vl), bb, vl);
            const float * cs0 = cosT + (size_t)(pos0 + mi) * half;
            const float * sn0 = sinT + (size_t)(pos0 + mi) * half;
            vfloat32m2_t c0 = __riscv_vle32_v_f32m2(cs0, vl);
            vfloat32m2_t s0 = __riscv_vle32_v_f32m2(sn0, vl);
            vfloat32m2_t oa0 = __riscv_vfsub_vv_f32m2(__riscv_vfmul_vv_f32m2(a0, c0, vl),
                                                      __riscv_vfmul_vv_f32m2(b0, s0, vl), vl);
            vfloat32m2_t ob0 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(a0, s0, vl),
                                                      __riscv_vfmul_vv_f32m2(b0, c0, vl), vl);
            vfloat16m1_t ha0 = __riscv_vfncvt_f_f_w_f16m1(oa0, vl);
            vfloat16m1_t hb0 = __riscv_vfncvt_f_f_w_f16m1(ob0, vl);
            __riscv_vse16_v_f16m1(o0, ha0, vl);
            __riscv_vse16_v_f16m1(o0 + half, hb0, vl);
            if (out16b) {
                __riscv_vse16_v_f16m1(q0, ha0, vl);
                __riscv_vse16_v_f16m1(q0 + half, hb0, vl);
            }
        }
    }
}
static inline void bias_head_f16_16_blk(const _Float16 * __restrict xbase,
                                        const float * __restrict bias,
                                        int m, int hd,
                                        _Float16 * __restrict out16,
                                        _Float16 * __restrict out16b = nullptr) {
    if (hd != 128) {
        for (int mi = 0; mi < m; ++mi)
            bias_head_f16_16(xbase + (size_t)mi * hd, bias, hd, out16 + (size_t)mi * hd,
                             out16b ? out16b + (size_t)mi * hd : nullptr);
        return;
    }
    const size_t vl = __riscv_vsetvl_e32m4((size_t)hd);
    vfloat32m4_t bv = __riscv_vle32_v_f32m4(bias, vl);
    for (int mi = 0; mi < m; mi += 2) {
        const _Float16 * x0 = xbase + (size_t)mi * hd;
        if (mi + 1 < m) {
            const _Float16 * x1 = xbase + (size_t)(mi + 1) * hd;
            vfloat32m4_t v0 = __riscv_vfadd_vv_f32m4(
                __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x0, vl), vl), bv, vl);
            vfloat32m4_t v1 = __riscv_vfadd_vv_f32m4(
                __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x1, vl), vl), bv, vl);
            vfloat16m2_t h0 = __riscv_vfncvt_f_f_w_f16m2(v0, vl);
            vfloat16m2_t h1 = __riscv_vfncvt_f_f_w_f16m2(v1, vl);
            __riscv_vse16_v_f16m2(out16 + (size_t)mi * hd, h0, vl);
            __riscv_vse16_v_f16m2(out16 + (size_t)(mi + 1) * hd, h1, vl);
            if (out16b) {
                __riscv_vse16_v_f16m2(out16b + (size_t)mi * hd, h0, vl);
                __riscv_vse16_v_f16m2(out16b + (size_t)(mi + 1) * hd, h1, vl);
            }
        } else {
            vfloat32m4_t v0 = __riscv_vfadd_vv_f32m4(
                __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x0, vl), vl), bv, vl);
            vfloat16m2_t h0 = __riscv_vfncvt_f_f_w_f16m2(v0, vl);
            __riscv_vse16_v_f16m2(out16 + (size_t)mi * hd, h0, vl);
            if (out16b) __riscv_vse16_v_f16m2(out16b + (size_t)mi * hd, h0, vl);
        }
    }
}
static inline void qk_head_2pass16h_blk(const _Float16 * __restrict xbase,
                                        const float * __restrict w,
                                        const float * __restrict cosT,
                                        const float * __restrict sinT,
                                        int pos0, int m, int hd,
                                        _Float16 * __restrict out16,
                                        _Float16 * __restrict out16b = nullptr) {
    if (hd != 128) {
        for (int mi = 0; mi < m; ++mi) {
            _Float16 * oo = out16 + (size_t)mi * hd;
            qk_head_2pass16h(xbase + (size_t)mi * hd, w, cosT, sinT, pos0 + mi, hd, oo, nullptr);
            if (out16b) memcpy(out16b + (size_t)mi * hd, oo, (size_t)hd * sizeof(_Float16));
        }
        return;
    }
    const int half = hd / 2;
    size_t vl = __riscv_vsetvl_e16m2((size_t)hd);
    vfloat32m4_t wv = __riscv_vle32_v_f32m4(w, vl);
    for (int mi = 0; mi < m; mi += 2) {
        if (mi + 1 < m) {
            const _Float16 * x0 = xbase + (size_t)mi * hd;
            const _Float16 * x1 = xbase + (size_t)(mi + 1) * hd;
            _Float16 * o0 = out16 + (size_t)mi * hd;
            _Float16 * o1 = out16 + (size_t)(mi + 1) * hd;
            vfloat32m1_t red0 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m1_t red1 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m4_t row0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x0, vl), vl);
            vfloat32m4_t row1 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x1, vl), vl);
            red0 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row0, row0, vl), red0, vl);
            red1 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row1, row1, vl), red1, vl);
            const float r0 = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red0) / (float)hd + 1e-6f);
            const float r1 = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red1) / (float)hd + 1e-6f);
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
                __riscv_vse16_v_f16m2(o0, oa16, vlh);
                __riscv_vse16_v_f16m2(o0 + half, ob16, vlh);
                if (out16b) {
                    __riscv_vse16_v_f16m2(out16b + (size_t)mi * hd, oa16, vlh);
                    __riscv_vse16_v_f16m2(out16b + (size_t)mi * hd + half, ob16, vlh);
                }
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
                __riscv_vse16_v_f16m2(o1, oa16, vlh);
                __riscv_vse16_v_f16m2(o1 + half, ob16, vlh);
                if (out16b) {
                    __riscv_vse16_v_f16m2(out16b + (size_t)(mi + 1) * hd, oa16, vlh);
                    __riscv_vse16_v_f16m2(out16b + (size_t)(mi + 1) * hd + half, ob16, vlh);
                }
            }
            vl = __riscv_vsetvl_e16m2((size_t)hd);
        } else {
            const _Float16 * x0 = xbase + (size_t)mi * hd;
            _Float16 * o0 = out16 + (size_t)mi * hd;
            vfloat32m1_t red0 = __riscv_vfmv_v_f_f32m1(0.0f, 32);
            vfloat32m4_t row0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x0, vl), vl);
            red0 = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(row0, row0, vl), red0, vl);
            const float r0 = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red0) / (float)hd + 1e-6f);
            vfloat32m4_t nw0 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(row0, r0, vl), wv, vl);
            const size_t vlh = __riscv_vsetvl_e32m4((size_t)half);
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
            __riscv_vse16_v_f16m2(o0, oa16, vlh);
            __riscv_vse16_v_f16m2(o0 + half, ob16, vlh);
            if (out16b) {
                __riscv_vse16_v_f16m2(out16b + (size_t)mi * hd, oa16, vlh);
                __riscv_vse16_v_f16m2(out16b + (size_t)mi * hd + half, ob16, vlh);
            }
            vl = __riscv_vsetvl_e16m2((size_t)hd);
        }
    }
}


static inline double now_ms() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

// ---- m16 16-row IME2 GEMM (wave 9) ----------------------------------------
alignas(64) static uint8_t g_a16[8][(FF / 32) * 1024 + 4096];
static _Float16 g_c16v = (_Float16)16.0f;
static _Float16 g_c1v[64];
static uint8_t g_c88[128];

// wave 46: nibble pack without vrgather.  The old form built even/odd byte
// gathers (4 vrgather.vv per 128-byte block, 36 ns each on A100); viewing the
// 128 bytes as 64 u16 lanes and doing shifts/masks plus one vnsrl narrowing
// per output half is 2.9x faster for the whole pack group and bitwise equal
// (bench/w46_packfast.cpp: 0/64 block mismatches, full qpack K=1024/2048 EQUAL).
// wave 80: shared A16 pack network (a16_vpack.h) is used by m16_qpack128 now.
#include "a16_vpack.h"

static inline void m16_pack128(const uint8_t * src, uint8_t * dlo, uint8_t * dhi) {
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
        // wave 80: vpack network (bitwise equal to the old memcpy/m16_pack128 group)
        m16_qpack_vpack(tmp, sc, gb);
    }
}


// wave 29: silu(g) * u fused into the A16 pack (ported from qwen_graph.cpp
// wave 28). Same arithmetic and rounding as silu_mul_v followed by
// m16_qpack128 on the same f32 values, but the f32 silu output never goes to
// memory: g and u are read once and only the A16 bytes are written. Used in
// block mode, where one worker owns whole rows of g/u.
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


// wave 67: fused rmsnorm + A16 pack (same arithmetic as rmsnorm_v followed by
// m16_qpack128; the 64 KB staging buffer round trip disappears).  K must be a
// multiple of 128 and rows >= m of a tail block are zero.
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

// wave 80: per-worker row-scale scratch for silu_qpack16_f32_w80.
static float g_silu_sc[8][16 * (FF / 128)];

// wave 80: fused row-major silu + int8 quant + A16 pack for the DS/dense
// prefill engines (block mode, K multiple of 128).  Arithmetic is the 0.6B
// wave-68 silu path (exp2 degree-3 minimax polynomial + vfrec7 two-Newton),
// the A16 pack is the smt.vpack.vv network (a16_vpack.h).  The f32 gate/up
// staging rows are read sequentially; the int8 row output is written in place
// into the first 16*K bytes of g (row r's q8 slice falls inside f32 row
// floor(r/4) <= r and rows are consumed in ascending order; row 0's own chunk
// is loaded before it is overwritten), then each 128-element group is packed
// with a K-byte row stride.  A16 bytes differ from the old vfrdiv/Taylor path
// only in a handful of int8 LSBs from the reciprocal (probe: 9/161280 bytes at
// FF=8960; same numerics class as the 0.6B wave 42/68 silu change).
static void silu_qpack16_f32_w80(float * g, const float * __restrict u, int K,
                                 uint8_t * __restrict out, float * __restrict scs) {
    const int ng = K / 128;
    int8_t * q8 = (int8_t *)g;
    const float NL2E = -1.4426950408889634f;
    const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
    const size_t vl = __riscv_vsetvl_e32m4((size_t)128);
    for (int r = 0; r < 16; ++r) {
        const float * gr = g + (size_t)r * K;
        const float * ur = u + (size_t)r * K;
        int8_t * qr = q8 + (size_t)r * K;
        float * sr = scs + (size_t)r * ng;
        for (int gi = 0; gi < ng; ++gi) {
            const int i = gi * 128;
            vfloat32m4_t x = __riscv_vle32_v_f32m4(gr + i, vl);
            vfloat32m4_t uu = __riscv_vle32_v_f32m4(ur + i, vl);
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
            sr[gi] = (float)hh;
            vfloat32m4_t q = __riscv_vfmul_vf_f32m4(o, 1.0f / (float)hh, vl);
            vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(q, vl);
            qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
            qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
            vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
            vint8m1_t q8v = __riscv_vncvt_x_x_w_i8m1(q16, vl);
            __riscv_vse8_v_i8m1(qr + i, q8v, vl);
        }
    }
    for (int gi = 0; gi < ng; ++gi) {
        float sc16[16];
        for (int r = 0; r < 16; ++r) sc16[r] = scs[(size_t)r * ng + gi];
        m16_qpack_vpack_s(q8 + (size_t)gi * 128, (size_t)K, sc16, out + (size_t)gi * 2304);
    }
}


// wave 82: one 128-column group of the FFN gate/up epilogue.  g and u are
// 16 rows x 128 f32 (row-major, produced by m16_gemm_x with ldc=128 into TCM
// scratch); the silu arithmetic is the wave-80 exp2/rec7 sequence element for
// element, quantised per row with the same absmax/scale/rounding and packed
// with m16_qpack_vpack, so the A16 bytes match silu_qpack16_f32_w80.
static void silu_qpack_group_w82(const float * __restrict g, const float * __restrict u,
                                 uint8_t * __restrict out) {
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    float sc[16];
    const float NL2E = -1.4426950408889634f;
    const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
    const size_t vl = __riscv_vsetvl_e32m4((size_t)128);
    for (int r = 0; r < 16; ++r) {
        vfloat32m4_t x = __riscv_vle32_v_f32m4(g + (size_t)r * 128, vl);
        vfloat32m4_t uu = __riscv_vle32_v_f32m4(u + (size_t)r * 128, vl);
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
        vint8m1_t q8v = __riscv_vncvt_x_x_w_i8m1(q16, vl);
        __riscv_vse8_v_i8m1(tmp + (size_t)r * 128, q8v, vl);
    }
    m16_qpack_vpack(tmp, sc, out);
}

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
#define VSTRP(X) \
    "vse16.v " X ", (t5)\n\t" \
    "vslidedown.vx v24, " X ", t2\n\t" \
    "vse16.v v24, (s4)\n\t" \
    "add t5, t5, t4\n\t" \
    "add s4, s4, t4\n\t"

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

#define VZERO16 \
            VZERO("v16") VZERO("v17") VZERO("v18") VZERO("v19") VZERO("v20") VZERO("v21") \
            VZERO("v22") VZERO("v23") VZERO("v24") VZERO("v25") VZERO("v26") VZERO("v27") \
            VZERO("v28") VZERO("v29") VZERO("v30") VZERO("v31")

// wave 83: f32 C accumulator load for m16_gemm_x_acc.  Mirrors VSTR (the store
// epilogue): one 32-float vector register holds 4 rows x 8 columns of the 16x32
// tile; row r (8 floats) sits at t5 + r*[LDC].  Lane blocks are merged with
// vslideup under increasing vl (8 -> 16 -> 24 -> 32) because the row stride is
// arbitrary.  Loading instead of zeroing lets a second m16_gemm_x_acc call
// continue the exact per-128-group vfwmacc sequence of one full-K call.
#define VLD(ACC) \
            "vsetivli t0, 8, e32, m1\n\t" \
            "vle32.v " ACC ", (t5)\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vle32.v v9, (t5)\n\t" \
            "vsetivli t0, 16, e32, m1\n\t" \
            "vslideup.vi " ACC ", v9, 8\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vsetivli t0, 8, e32, m1\n\t" \
            "vle32.v v9, (t5)\n\t" \
            "vsetivli t0, 24, e32, m1\n\t" \
            "vslideup.vi " ACC ", v9, 16\n\t" \
            "add t5, t5, %[LDC]\n\t" \
            "vsetivli t0, 8, e32, m1\n\t" \
            "vle32.v v9, (t5)\n\t" \
            "vsetvli t0, x0, e32, m1\n\t" \
            "vslideup.vi " ACC ", v9, 24\n\t"

#define VLD16 \
            "li t6, 8\n\t" \
            "mul s3, %[LDC], t6\n\t" \
            "add s3, %[DST], s3\n\t" \
            "li t6, 4\n\t" \
            "mul t4, %[LDC], t6\n\t" \
            "addi t5, %[DST], 0\n\t" VLD("v16") \
            "add t5, %[DST], t4\n\t" VLD("v17") \
            "addi t5, %[DST], 32\n\t" VLD("v18") \
            "addi t5, %[DST], 32\n\t" "add t5, t5, t4\n\t" VLD("v19") \
            "addi t5, %[DST], 64\n\t" VLD("v20") \
            "addi t5, %[DST], 64\n\t" "add t5, t5, t4\n\t" VLD("v21") \
            "addi t5, %[DST], 96\n\t" VLD("v22") \
            "addi t5, %[DST], 96\n\t" "add t5, t5, t4\n\t" VLD("v23") \
            "addi t5, s3, 0\n\t" VLD("v24") \
            "addi t5, s3, 0\n\t" "add t5, t5, t4\n\t" VLD("v25") \
            "addi t5, s3, 32\n\t" VLD("v26") \
            "addi t5, s3, 32\n\t" "add t5, t5, t4\n\t" VLD("v27") \
            "addi t5, s3, 64\n\t" VLD("v28") \
            "addi t5, s3, 64\n\t" "add t5, t5, t4\n\t" VLD("v29") \
            "addi t5, s3, 96\n\t" VLD("v30") \
            "addi t5, s3, 96\n\t" "add t5, t5, t4\n\t" VLD("v31")

#define M16M_BODY_INIT(X4, PRET3, INIT16) \
            "vsetvli t0, x0, e8, m1\n\t" \
            "flh fa5, (%[S16])\n\t" \
            PRET3 \
            "vsetvli t0, x0, e32, m1\n\t" \
            INIT16 \
            "mv s1, %[BP]\n\t" \
            "mv s2, %[AP]\n\t" \
            "mv t4, %[NG]\n\t" \
            "1:\n\t" \
            VGM(X4) \
            "addi t4, t4, -1\n\t" \
            "bnez t4, 1b\n\t"
#define M16M_BODY(X4, PRET3) M16M_BODY_INIT(X4, PRET3, VZERO16)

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

#define M16M_ASM_ACC(X4, PRET3) \
            M16M_BODY_INIT(X4, PRET3, VLD16) \
            M16M_EPI

// wave 41: f16 C epilogue.  Same main loop; each 8x8 f32 m2 accumulator is
// narrowed with one vfncvt.f.f.w (64 halfs) and stored as eight 16-byte row
// chunks.  Row stride = ldc elements (2 bytes each).
// wave 84: the narrowing tail is shared with M16M_ASM_ACC16 (split-K tail that
// reads the f32 C tile and stores f16 directly).
// wave 87: f16 epilogue via smt.vpack.vv 4x8 128-bit-block transpose.
// v0..v7 (8 rows x 8 cols each) -> 8 row-pair registers (2 rows x 32
// halves) -> 8 x (2 stores of 64 B + 1 vslidedown): 66 instructions per
// 16x32 tile instead of 8 VSTR16 chains (~250).
#define M16M_EPI16 \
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

#define M16M_ASM16(X4, PRET3) \
            M16M_BODY(X4, PRET3) \
            M16M_EPI16



// wave 84: VLD with a separate f32 source base/stride.  m16_gemm_x_acc16 reads
// the first-pass f32 C tile from src (row stride ldc*4 bytes) and writes the
// narrowed f16 result to dst (row stride ldc*2 bytes), so the two strides
// cannot share the %[LDC] operand the wave-83 VLD uses.  Lane order and merge
// steps are identical to VLD.
#define VLD4(ACC) \
            "vsetivli t0, 8, e32, m1\n\t" \
            "vle32.v " ACC ", (t5)\n\t" \
            "add t5, t5, %[LDC4]\n\t" \
            "vle32.v v9, (t5)\n\t" \
            "vsetivli t0, 16, e32, m1\n\t" \
            "vslideup.vi " ACC ", v9, 8\n\t" \
            "add t5, t5, %[LDC4]\n\t" \
            "vle32.v v9, (t5)\n\t" \
            "vsetivli t0, 24, e32, m1\n\t" \
            "vslideup.vi " ACC ", v9, 16\n\t" \
            "add t5, t5, %[LDC4]\n\t" \
            "vle32.v v9, (t5)\n\t" \
            "vsetvli t0, x0, e32, m1\n\t" \
            "vslideup.vi " ACC ", v9, 24\n\t"

#define VLD16S \
            "li t6, 8\n\t" \
            "mul s3, %[LDC4], t6\n\t" \
            "add s3, %[SRC], s3\n\t" \
            "li t6, 4\n\t" \
            "mul t4, %[LDC4], t6\n\t" \
            "addi t5, %[SRC], 0\n\t" VLD4("v16") \
            "add t5, %[SRC], t4\n\t" VLD4("v17") \
            "addi t5, %[SRC], 32\n\t" VLD4("v18") \
            "addi t5, %[SRC], 32\n\t" "add t5, t5, t4\n\t" VLD4("v19") \
            "addi t5, %[SRC], 64\n\t" VLD4("v20") \
            "addi t5, %[SRC], 64\n\t" "add t5, t5, t4\n\t" VLD4("v21") \
            "addi t5, %[SRC], 96\n\t" VLD4("v22") \
            "addi t5, %[SRC], 96\n\t" "add t5, t5, t4\n\t" VLD4("v23") \
            "addi t5, s3, 0\n\t" VLD4("v24") \
            "addi t5, s3, 0\n\t" "add t5, t5, t4\n\t" VLD4("v25") \
            "addi t5, s3, 32\n\t" VLD4("v26") \
            "addi t5, s3, 32\n\t" "add t5, t5, t4\n\t" VLD4("v27") \
            "addi t5, s3, 64\n\t" VLD4("v28") \
            "addi t5, s3, 64\n\t" "add t5, t5, t4\n\t" VLD4("v29") \
            "addi t5, s3, 96\n\t" VLD4("v30") \
            "addi t5, s3, 96\n\t" "add t5, t5, t4\n\t" VLD4("v31")

#define M16M_ASM_ACC16(X4, PRET3) \
            M16M_BODY_INIT(X4, PRET3, VLD16S) \
            M16M_EPI16

#define M16M_CLOB \
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst) \
            : [LDC] "r"(ldc_b), [NG] "r"(ng), [S16] "r"(&g_c16v), [C88] "r"(g_c88) \
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "fa5", \
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
              "v28", "v29", "v30", "v31", "memory"

#define M16M_CLOB16 \
            : [AP] "+r"(a16), [BP] "+r"(bp), [DST] "+r"(dst) \
            : [SRC] "r"(src), [LDC] "r"(ldc_b16), [LDC4] "r"(ldc_b32), [NG] "r"(ng), [S16] "r"(&g_c16v), [C88] "r"(g_c88) \
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "fa5", \
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
              "v28", "v29", "v30", "v31", "memory"

static void m16_gemm_x(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                       size_t k_blks, size_t ldc, bool nox, size_t bkstride = 0) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    const size_t bs = bkstride ? bkstride : k_blks;
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * bs * 576;
        float * dst = c + ni;
        if (!nox) {
            asm volatile(M16M_ASM(VX4, "li t3, 0x88\n\t") M16M_CLOB);
        } else {
            asm volatile(M16M_ASM("", "") M16M_CLOB);
        }
    }
}

// wave 83: C += A * B over one 32-column N tile loop, continuing an existing
// f32 C tile.  The asm loads v16..v31 from C (VLD16) instead of zeroing them,
// so the per-128-group vfwmacc sequence is identical to one full-K call:
// splitting K at a 128-group boundary and calling this for the tail is bitwise
// equal to a single m16_gemm_x over the full K (bench/w83_acc_probe.cpp).
// bkstride is the full-weight N-tile stride in k blocks when b points at the
// start of a K slice of the packed weight layout [N/32][K/32] * 576 B.
static void m16_gemm_x_acc(const uint8_t * a16, const uint8_t * b, float * c, size_t count_n,
                           size_t k_blks, size_t ldc, bool nox, size_t bkstride) {
    const size_t ldc_b = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * bkstride * 576;
        float * dst = c + ni;
        if (!nox) {
            asm volatile(M16M_ASM_ACC(VX4, "li t3, 0x88\n\t") M16M_CLOB);
        } else {
            asm volatile(M16M_ASM_ACC("", "") M16M_CLOB);
        }
    }
}

// wave 84: split-K tail with a direct f16 epilogue.  Reads the f32 C tile left
// by the first m16_gemm_x pass (VLD16S from c_in), runs the same k loop over
// the remaining k blocks, then narrows and stores f16 into c_out with the
// M16M_ASM16 tail.  The per-element vfwmacc sequence matches a full-K call and
// vfncvt.f.f.w rounds identically to the separate f32_to_f16_v pass it
// replaces (bitwise equal g_d16).  ldc is in elements for both buffers.
static void m16_gemm_x_acc16(const uint8_t * a16, const uint8_t * b, const float * c_in,
                             _Float16 * c_out, size_t count_n, size_t k_blks, size_t ldc,
                             bool nox, size_t bkstride) {
    const size_t ldc_b16 = ldc * 2;
    const size_t ldc_b32 = ldc * 4;
    const int ng = (int)(k_blks / 4);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * bp = b + (ni / 32) * bkstride * 576;
        const float * src = c_in + ni;
        _Float16 * dst = c_out + ni;
        if (!nox) {
            asm volatile(M16M_ASM_ACC16(VX4, "li t3, 0x88\n\t") M16M_CLOB16);
        } else {
            asm volatile(M16M_ASM_ACC16("", "") M16M_CLOB16);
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



// wave 82: fused gate+up GEMM -> silu -> int8 quant -> A16 pack for one
// 16-token block in block mode.  Per 128-column group both GEMMs write their
// 16x128 f32 result into TCM scratch (ldc=128, same m16_gemm_x asm, so every
// element is bitwise identical to the full-width call) and the group is
// converted to its 2304 B A16 block immediately.  The 1.15 MB of f32 gate/up
// staging per block-layer (write + read) never reaches DRAM.
static void m16_ffn_silu_w82_range(const uint8_t * a16in, const uint8_t * wg_w, const uint8_t * wu_w,
                                   uint8_t * a16out, uint8_t * scratch, int ngi, int k_blks, bool nox) {
    float * gb = (float *)scratch;
    float * ub = gb + 16 * 128;
    const size_t tile = (size_t)k_blks * 576;
    for (int gi = 0; gi < ngi; ++gi) {
        const uint8_t * wg = wg_w + (size_t)(gi * 4) * tile;
        const uint8_t * wu = wu_w + (size_t)(gi * 4) * tile;
        m16_gemm_x(a16in, wg, gb, 128, (size_t)k_blks, 128, nox);
        m16_gemm_x(a16in, wu, ub, 128, (size_t)k_blks, 128, nox);
        silu_qpack_group_w82(gb, ub, a16out + (size_t)gi * 2304);
    }
}
static void m16_ffn_silu_w82(const uint8_t * a16in, const uint8_t * wg_w, const uint8_t * wu_w,
                             uint8_t * a16out, uint8_t * scratch, int FFc, int k_blks, bool nox) {
    m16_ffn_silu_w82_range(a16in, wg_w, wu_w, a16out, scratch, FFc / 128, k_blks, nox);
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
