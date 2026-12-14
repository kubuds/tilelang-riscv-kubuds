// wave 42: silu + A16 pack on f16 gate/up staging, f32 arithmetic, sigmoid
// reciprocal via vfrec7 + two Newton steps.  This is wave-40 candidate (d),
// whose NaN tail (0 * (2 - INF*0) for x < -88) is fixed by clamping t to +-80
// before the exponent (e <= e^80 = 5.5e34, still normal in f32).  All other
// arithmetic and the A16 quantization are the wave-41 path verbatim.  The A16
// output is byte-identical to silu_qpack16_f16 on the w42 probe data
// (bench/w42_silu.cpp); in the engine a 2.5e-7 reciprocal wobble flips a few
// int8 rounding boundaries, so logits move maxdiff 0.43-0.92 with argmax and
// greedy ids equal (BUILD_NOTES entry 72).
static void silu_qpack16_f16_rec7(const _Float16 * g, const _Float16 * u, int K, uint8_t * out) {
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
                t = __riscv_vfmax_vf_f32m4(t, -80.0f, vl);
                t = __riscv_vfmin_vf_f32m4(t, 80.0f, vl);
                vfloat32m4_t kl = __riscv_vfmul_vf_f32m4(t, L2E, vl);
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
                vfloat32m4_t sig = __riscv_vfrec7_v_f32m4(den, vl);
                sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
                sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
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
