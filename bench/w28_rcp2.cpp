#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <riscv_vector.h>
#include "spert.hpp"
int main() {
    float * in = (float *)aligned_alloc(64, 4096);
    float * out = (float *)aligned_alloc(64, 4096);
    for (int i = 0; i < 32; ++i) in[i] = ldexpf(1.0f, i);
    for (int i = 32; i < 64; ++i) in[i] = 1.0f + (i - 31) * 31.7f;
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, float * x, float * y) {
        size_t vl = __riscv_vsetvl_e32m4(64);
        vfloat32m4_t d = __riscv_vle32_v_f32m4(x, vl);
        vfloat32m4_t r0 = __riscv_vfrec7_v_f32m4(d, vl);
        vfloat32m4_t t = __riscv_vfsub_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.0f, vl), __riscv_vfmul_vv_f32m4(d, r0, vl), vl);
        vfloat32m4_t r1 = __riscv_vfmul_vv_f32m4(r0, t, vl);
        vfloat32m4_t t2 = __riscv_vfsub_vv_f32m4(__riscv_vfmv_v_f_f32m4(2.0f, vl), __riscv_vfmul_vv_f32m4(d, r1, vl), vl);
        vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r1, t2, vl);
        __riscv_vse32_v_f32m4(y, r0, vl);
        __riscv_vse32_v_f32m4(y + 64, r1, vl);
        __riscv_vse32_v_f32m4(y + 128, r2, vl);
        ctx->sync();
    }, in, out);
    fut.sync();
    double e0 = 0, e1 = 0, e2 = 0;
    for (int i = 0; i < 64; ++i) {
        double r = 1.0 / in[i];
        e0 = fmax(e0, fabs(out[i] - r) / r);
        e1 = fmax(e1, fabs(out[64 + i] - r) / r);
        e2 = fmax(e2, fabs(out[128 + i] - r) / r);
    }
    printf("pow2+wide: rel err rec7 %.3e  +1NR %.3e  +2NR %.3e\n", e0, e1, e2);
    for (int i = 0; i < 6; ++i) printf("d %g r0 %g r1 %g true %g\n", in[i], out[i], out[64+i], 1.0/in[i]);
    return 0;
}
