// wave 78: silu + A16 pack on f16 gate/up staging, exp2 degree-3 polynomial
// (wave 68 arithmetic, bitwise) with the A16 pack done by the smt.vpack.vv
// 8x8 128-bit block network (m16_qpack_vpack).  The pack network is a pure
// permutation and is bitwise equal to m16_qpack_group; probe silu block
// 139 -> 134 us (-3.7 pct).  A single-Newton reciprocal variant was tested
// (silu phase 35 vs 42 ms) but its accuracy loss flips one N=256 near-tie
// greedy id (margin 0.059), so it is not enabled.
static inline void m16_qpack_vpack(const int8_t * tmp, const float * sc, uint8_t * gb) {
    uint8_t rows[8 * 128] __attribute__((aligned(64)));
    for (int g = 0; g < 2; ++g) {
        for (int r = 0; r < 8; ++r) {
            const uint8_t * src = (const uint8_t *)tmp + (g * 8 + r) * 128;
            size_t vl8 = __riscv_vsetvl_e8m1(128);
            vuint8m1_t q = __riscv_vle8_v_u8m1(src, vl8);
            size_t vl16 = __riscv_vsetvl_e16m1(64);
            vuint16m1_t u = __riscv_vreinterpret_v_u8m1_u16m1(q);
            vuint16m1_t lo16 = __riscv_vor_vv_u16m1(
                __riscv_vand_vx_u16m1(u, 0x000F, vl16),
                __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x00F0, vl16), vl16);
            vuint16m1_t hi16 = __riscv_vor_vv_u16m1(
                __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 4, vl16), 0x000F, vl16),
                __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(u, 8, vl16), 0x00F0, vl16), vl16);
            vuint8mf2_t lo8 = __riscv_vnsrl_wx_u8mf2(lo16, 0, vl16);
            vuint8mf2_t hi8 = __riscv_vnsrl_wx_u8mf2(hi16, 0, vl16);
            __riscv_vse8_v_u8mf2(rows + r * 128, lo8, vl16);
            __riscv_vse8_v_u8mf2(rows + r * 128 + 64, hi8, vl16);
        }
        uint8_t * d = gb + g * 1152;
        __asm__ volatile(
            "vsetvli t0, zero, e16, m1\n\t"
            "vle16.v v8, (%[p])\n\t"
            "addi t1, %[p], 128\n\t vle16.v v9, (t1)\n\t"
            "addi t1, %[p], 256\n\t vle16.v v10, (t1)\n\t"
            "addi t1, %[p], 384\n\t vle16.v v11, (t1)\n\t"
            "addi t1, %[p], 512\n\t vle16.v v12, (t1)\n\t"
            "addi t1, %[p], 640\n\t vle16.v v13, (t1)\n\t"
            "addi t1, %[p], 768\n\t vle16.v v14, (t1)\n\t"
            "addi t1, %[p], 896\n\t vle16.v v15, (t1)\n\t"
            "smt.vpack.vv v16, v8, v12, 1\n\t"
            "smt.vpack.vv v18, v9, v13, 1\n\t"
            "smt.vpack.vv v20, v10, v14, 1\n\t"
            "smt.vpack.vv v22, v11, v15, 1\n\t"
            "smt.vpack.vv v24, v16, v20, 1\n\t"
            "smt.vpack.vv v26, v17, v21, 1\n\t"
            "smt.vpack.vv v28, v18, v22, 1\n\t"
            "smt.vpack.vv v30, v19, v23, 1\n\t"
            "smt.vpack.vv v8, v24, v28, 1\n\t"
            "smt.vpack.vv v10, v25, v29, 1\n\t"
            "smt.vpack.vv v12, v26, v30, 1\n\t"
            "smt.vpack.vv v14, v27, v31, 1\n\t"
            "mv t1, %[d]\n\t vse16.v v8, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v9, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v10, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v11, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v12, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v13, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v14, (t1)\n\t"
            "addi t1, t1, 128\n\t vse16.v v15, (t1)\n\t"
            : : [p]"r"(rows), [d]"r"(d)
            : "memory", "t0", "t1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        _Float16 * va = (_Float16 *)(gb + g * 1152 + 1024);
        for (int r = 0; r < 8; ++r) {
            _Float16 h = (_Float16)sc[g * 8 + r];
            for (int j = 0; j < 8; ++j) va[r * 8 + j] = h;
        }
    }
}

static void silu_qpack16_f16_exp2_w78(const _Float16 * g, const _Float16 * u, int K, uint8_t * out) {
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
        m16_qpack_vpack(tmp, sc, gb);
    }
}
