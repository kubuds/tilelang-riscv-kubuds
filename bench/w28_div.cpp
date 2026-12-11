#include <cstdio>
#include <cstdlib>
#include <riscv_vector.h>
#include "spert.hpp"
int main() {
    float * out = (float *)aligned_alloc(64, 1024);
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, float * y) {
        float d[32]; for (int i = 0; i < 32; ++i) d[i] = 1.0f + i;
        size_t vl = __riscv_vsetvl_e32m4(32);
        vfloat32m4_t den = __riscv_vle32_v_f32m4(d, vl);
        vfloat32m4_t a = __riscv_vfrdiv_vf_f32m4(den, 1.0f, vl);
        __riscv_vse32_v_f32m4(y, a, vl);
        ctx->sync();
    }, out);
    fut.sync();
    printf("den=1 -> %.6f  den=2 -> %.6f  den=3 -> %.6f\n", out[0], out[1], out[2]);
    return 0;
}
