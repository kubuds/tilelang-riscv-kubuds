// argmax_rvv.h - exact-first-maximum argmax over float arrays with RVV.
// Semantics equal to the scalar loop
//   int best = 0; float bv = v[0];
//   for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
// i.e. the first index holding the maximum value.  Two passes: vector max
// over the array, then first equal element via vmfeq + vfirst.
#ifndef TL_ARGMAX_RVV_H
#define TL_ARGMAX_RVV_H
#include <riscv_vector.h>

namespace tlrv {

static inline int argmax_f32(const float * v, int n) {
    if (n <= 0) return 0;
    size_t vlmax = __riscv_vsetvl_e32m4(128);
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(-__builtin_inff(), vlmax);
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(v + i, vl);
        acc = __riscv_vfmax_vv_f32m4(acc, x, vl);
        i += (int)vl;
    }
    vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), __riscv_vsetvl_e32m1(32));
    vfloat32m1_t mv = __riscv_vfredmax_vs_f32m4_f32m1(acc, seed, vlmax);
    float mx = __riscv_vfmv_f_s_f32m1_f32(mv);
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(v + i, vl);
        vbool8_t m = __riscv_vmfeq_vf_f32m4_b8(x, mx, vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) return i + (int)pos;
        i += (int)vl;
    }
    return 0;
}

}  // namespace tlrv

#endif
