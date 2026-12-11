// w28_map.cpp - vfncvt lane mapping probe
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <riscv_vector.h>
#include "spert.hpp"

int main(int argc, char ** argv) {
    int mode = argc > 1 ? atoi(argv[1]) : 0;
    float * src = (float *)aligned_alloc(64, 4096);
    _Float16 * dst = (_Float16 *)aligned_alloc(64, 4096);
    for (int i = 0; i < 256; ++i) src[i] = i + 0.5f;
    memset(dst, 0xFF, 4096);
    spert::StreamConfig c; c.n_cores = 4;
    spert::Stream st(c);
    auto fut = st.launch(spert::Grid{1u}, [](spert::Context * ctx, float * s, _Float16 * d, int m) {
        if (m == 7) {
            asm volatile("li t0, 32\n\t" "vsetvli t0, t0, e32, m1\n\t"
                         "vle32.v v16, (%[S])\n\t" "vfncvt.f.f.w v8, v16\n\t"
                         "vsetvli t0, x0, e16, m1\n\t" "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v16", "memory");
        } else if (m == 9) {
            asm volatile("li t0, 32\n\t" "vsetvli t0, t0, e32, m2\n\t"
                         "vle32.v v16, (%[S])\n\t" "vfncvt.f.f.w v8, v16\n\t"
                         "vsetvli t0, x0, e16, m1\n\t" "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v16", "v17", "memory");
        } else if (m == 14) {
            asm volatile("li t0, 64\n\t" "vsetvli t0, t0, e32, m2\n\t" "vle32.v v16, (%[S])\n\t"
                         "vmv1r.v v0, v17\n\t"
                         "li t0, 32\n\t" "vsetvli t0, t0, e16, m1\n\t" "vfncvt.f.f.w v8, v0\n\t"
                         "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v0", "v8", "v16", "v17", "memory");
        } else if (m == 15) {
            asm volatile("li t0, 64\n\t" "vsetvli t0, t0, e32, m2\n\t" "vle32.v v16, (%[S])\n\t"
                         "li t0, 32\n\t" "vsetvli t0, t0, e16, m2\n\t" "vfncvt.f.f.w v8, v16\n\t"
                         "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v9", "v16", "v17", "memory");
        } else if (m == 13) {
            asm volatile("li t0, 64\n\t" "vsetvli t0, t0, e32, m2\n\t" "vle32.v v16, (%[S])\n\t"
                         "li t0, 32\n\t" "vsetvli t0, t0, e16, m1\n\t" "vfncvt.f.f.w v8, v16\n\t"
                         "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v16", "v17", "memory");
        } else if (m == 12) {
            asm volatile("li t0, 32\n\t" "vsetvli t0, t0, e16, m1\n\t"
                         "vfncvt.f.f.w v8, v16\n\t"
                         "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v16", "v17", "memory");
        } else if (m == 11) {
            asm volatile("li t0, 128\n\t" "vsetvli t0, t0, e32, m4\n\t"
                         "vle32.v v16, (%[S])\n\t" "vfncvt.f.f.w v8, v16\n\t"
                         "vsetvli t0, x0, e16, m2\n\t" "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v9", "v16", "v17", "v18", "v19", "memory");
        } else if (m == 10) {
            asm volatile("li t0, 32\n\t" "vsetvli t0, t0, e32, m2\n\t"
                         "vle32.v v16, (%[S])\n\t" "vmv1r.v v0, v17\n\t" "vfncvt.f.f.w v8, v0\n\t"
                         "vsetvli t0, x0, e16, m1\n\t" "vse16.v v8, (%[D])\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v0", "v8", "v16", "v17", "memory");
        } else {
            asm volatile("li t0, 32\n\t" "vsetvli t0, t0, e32, m1\n\t"
                         "vle32.v v16, (%[S])\n\t" "vfncvt.f.f.w v8, v16\n\t"
                         "vsetivli t0, 8, e16, m1\n\t"
                         "vse16.v v8, (%[D])\n\t"
                         "vslidedown.vi v10, v8, 8\n\t"
                         "addi t5, %[D], 16\n\t" "vse16.v v10, (t5)\n\t"
                         "vslidedown.vi v10, v8, 16\n\t"
                         "addi t5, %[D], 32\n\t" "vse16.v v10, (t5)\n\t"
                         "vslidedown.vi v10, v8, 24\n\t"
                         "addi t5, %[D], 48\n\t" "vse16.v v10, (t5)\n\t"
                         : : [S] "r"(s), [D] "r"(d) : "t0", "v8", "v10", "v16", "memory");
        }
        ctx->sync();
    }, src, dst, mode);
    fut.sync();
    { unsigned short * h = (unsigned short *)dst; for (int i = 0; i < 48; ++i) printf("%04x ", h[i]); }
    printf("\n");
    return 0;
}
