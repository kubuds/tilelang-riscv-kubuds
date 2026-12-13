// w40 ALU probe: element throughput of the A100 vector unit (f32 m4/m8,
// f16 m8, u8 m8, vfredmax, vfcvt) plus staging ablations.
#include <riscv_vector.h>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <cmath>
#include "spert.hpp"

static inline double now_ms() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
alignas(64) static float g_f[1024];
alignas(64) static _Float16 g_h[1024];
alignas(64) static uint8_t g_b[1024];
static double g_ph[16];
extern "C" void w40a_get_ph(double * o) { memcpy(o, g_ph, sizeof(g_ph)); }

// each kernel returns lanes/ns for a fixed instruction count
static void alu_prog(spert::Context * ctx, int iters) {
    if (ctx->program_id(0) != 0) return;
    for (int i = 0; i < 1024; ++i) { g_f[i] = (float)(i % 17) * 0.01f + 0.5f; g_h[i] = (_Float16)g_f[i]; g_b[i] = (uint8_t)i; }
    double t;
    volatile float sink;
    {   // f32 m4: 3 ops per iter
        size_t vl = __riscv_vsetvl_e32m4(128);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(g_f, vl);
        t = now_ms();
        for (int i = 0; i < iters; ++i) {
            v = __riscv_vfmadd_vv_f32m4(v, v, v, vl);
            v = __riscv_vfmul_vv_f32m4(v, v, vl);
            v = __riscv_vfadd_vv_f32m4(v, v, vl);
        }
        g_ph[0] = (now_ms() - t) / (3.0 * iters * 128.0);   // ms per lane -> ns/lane*something
        __riscv_vse32_v_f32m4(g_f, v, vl);
    }
    {   // f32 m8: 3 ops per iter, 256 lanes
        size_t vl = __riscv_vsetvl_e32m8(256);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(g_f, vl);
        t = now_ms();
        for (int i = 0; i < iters; ++i) {
            v = __riscv_vfmadd_vv_f32m8(v, v, v, vl);
            v = __riscv_vfmul_vv_f32m8(v, v, vl);
            v = __riscv_vfadd_vv_f32m8(v, v, vl);
        }
        g_ph[1] = (now_ms() - t) / (3.0 * iters * 256.0);
        __riscv_vse32_v_f32m8(g_f, v, vl);
    }
    {   // f16 m8: 3 ops per iter, 512 lanes
        size_t vl = __riscv_vsetvl_e16m8(512);
        vfloat16m8_t v = __riscv_vle16_v_f16m8(g_h, vl);
        t = now_ms();
        for (int i = 0; i < iters; ++i) {
            v = __riscv_vfmadd_vv_f16m8(v, v, v, vl);
            v = __riscv_vfmul_vv_f16m8(v, v, vl);
            v = __riscv_vfadd_vv_f16m8(v, v, vl);
        }
        g_ph[2] = (now_ms() - t) / (3.0 * iters * 512.0);
        __riscv_vse16_v_f16m8(g_h, v, vl);
    }
    {   // u8 m8: 3 ops per iter, 1024 lanes
        size_t vl = __riscv_vsetvl_e8m8(1024);
        vuint8m8_t v = __riscv_vle8_v_u8m8(g_b, vl);
        t = now_ms();
        for (int i = 0; i < iters; ++i) {
            v = __riscv_vadd_vv_u8m8(v, v, vl);
            v = __riscv_vand_vv_u8m8(v, v, vl);
            v = __riscv_vor_vv_u8m8(v, v, vl);
        }
        g_ph[3] = (now_ms() - t) / (3.0 * iters * 1024.0);
        __riscv_vse8_v_u8m8(g_b, v, vl);
    }
    {   // vfredmax m4: 1 reduction per iter (128 lanes)
        size_t vl = __riscv_vsetvl_e32m4(128);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(g_f, vl);
        vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1(32));
        t = now_ms();
        vfloat32m1_t m = seed;
        for (int i = 0; i < iters; ++i) m = __riscv_vfredmax_vs_f32m4_f32m1(v, m, vl);
        g_ph[4] = (now_ms() - t) / (double)iters;   // ms per reduction
        sink = __riscv_vfmv_f_s_f32m1_f32(m);
    }
    {   // vfcvt.x.f m4 + back: 1 pair per iter (128 lanes)
        size_t vl = __riscv_vsetvl_e32m4(128);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(g_f, vl);
        t = now_ms();
        vint32m4_t q;
        for (int i = 0; i < iters; ++i) { q = __riscv_vfcvt_x_f_v_i32m4(v, vl); v = __riscv_vfcvt_f_x_v_f32m4(q, vl); }
        g_ph[5] = (now_ms() - t) / (2.0 * iters * 128.0);
        __riscv_vse32_v_f32m4(g_f, v, vl);
    }
    {   // vfrdiv.vf m4 (128 lanes) per iter
        size_t vl = __riscv_vsetvl_e32m4(128);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(g_f, vl);
        t = now_ms();
        vfloat32m4_t r;
        for (int i = 0; i < iters; ++i) r = __riscv_vfrdiv_vf_f32m4(v, 1.0f, vl);
        g_ph[6] = (now_ms() - t) / (double)iters;   // ms per op
        __riscv_vse32_v_f32m4(g_f, r, vl);
    }
    {   // vrgather.vv u8 m1 (128 lanes) per iter
        size_t vl = __riscv_vsetvl_e8m1(128);
        vuint8m1_t v = __riscv_vle8_v_u8m1(g_b, vl);
        vuint8m1_t ix = __riscv_vid_v_u8m1(vl);
        t = now_ms();
        vuint8m1_t r;
        for (int i = 0; i < iters; ++i) r = __riscv_vrgather_vv_u8m1(v, ix, vl);
        g_ph[7] = (now_ms() - t) / (double)iters;
        __riscv_vse8_v_u8m1(g_b, r, vl);
    }
}
extern "C" int w40a_run(void * stream, int iters) {
    spert::Stream * st = (spert::Stream *)stream;
    auto f = st->launch(spert::Grid{4u}, alu_prog, iters);
    f.sync();
    return 0;
}
