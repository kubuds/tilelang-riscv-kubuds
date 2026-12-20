// wave 79: shared A16 pack group via the smt.vpack.vv 8x8 128-bit block
// transpose network (wave 78, extracted from silu_w78.h so norm_qpack16 in
// qwen_graph.cpp and prefill_m16.h can use the same packer).  Pure
// permutation: output bytes are identical to m16_qpack_group.
#ifndef TL_A16_VPACK_H
#define TL_A16_VPACK_H
static inline void m16_qpack_vpack_s(const int8_t * tmp, size_t stride, const float * sc, uint8_t * gb) {
    uint8_t rows[8 * 128] __attribute__((aligned(64)));
    for (int g = 0; g < 2; ++g) {
        for (int r = 0; r < 8; ++r) {
            const uint8_t * src = (const uint8_t *)tmp + ((size_t)g * 8 + r) * stride;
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
// wave 80: contiguous-row wrapper (stride 128 bytes) used by the qwen_graph
// packers; the strided form serves the DS/dense fused silu path.
static inline void m16_qpack_vpack(const int8_t * tmp, const float * sc, uint8_t * gb) {
    m16_qpack_vpack_s(tmp, 128, sc, gb);
}
#endif
