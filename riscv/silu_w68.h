// wave 68: silu + A16 pack on f16 gate/up staging with an exp2 formulation.
// Same structure as silu_qpack16_f16_rec7, exp replaced by: z = -x*log2(e)
// clamped to +-80*log2(e) (same saturation point as the wave-42 clamp of -x to
// +-80), 2^f with the degree-3 minimax polynomial of the attention softmax
// (max rel error 1.76e-4), evaluated with scalar-broadcast mul/add so no vector
// constant stays live across the row loop (with vector constants GCC spilled
// three vfloat32m4_t to the stack: three 512 B reloads per row, slower than the
// old code).  Sigmoid reciprocal is vfrec7 + two Newton steps as in wave 42.
// absmax and quantize read the result register directly (same intrinsics and
// order as m16_absmax128 / m16_quant128, no row buffer round trip).
static void silu_qpack16_f16_exp2(const _Float16 * g, const _Float16 * u, int K, uint8_t * out) {
    const int ng = K / 128;
    int8_t tmp[16 * 128] __attribute__((aligned(64)));
    const float NL2E = -1.4426950408889634f;
    const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
    for (int gi = 0; gi < ng; ++gi) {
        uint8_t * gb = out + (size_t)gi * 2304;
        float sc[16];
        for (int r = 0; r < 16; ++r) {
            const _Float16 * gr = g + (size_t)r * K + (size_t)gi * 128;
            const _Float16 * ur = u + (size_t)r * K + (size_t)gi * 128;
            size_t vl = __riscv_vsetvl_e16m2((size_t)128);
            vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(gr, vl), vl);
            vfloat32m4_t uu = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ur, vl), vl);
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
            __riscv_vse8_v_i8m1(tmp + r * 128, q8, vl);
        }
        m16_qpack_group(tmp, sc, gb);
    }
}
