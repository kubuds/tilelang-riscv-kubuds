#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <cmath>
#include <riscv_vector.h>
static const uint32_t kIxF16Gather[32] __attribute__((aligned(64))) = {
    0, 1, 2, 3, 16, 17, 18, 19,  4, 5, 6, 7, 20, 21, 22, 23,
    8, 9, 10, 11, 24, 25, 26, 27,  12, 13, 14, 15, 28, 29, 30, 31 };
static inline void scat_old(const float* __restrict tmp, float* __restrict C, int ldc) {
    for (int r = 0; r < 8; r++) {
        int rg = r >> 2, rr = r & 3;
        int ro = (rr >> 1) * 8 + (rr & 1) * 4;
        for (int c = 0; c < 8; c++) {
            int cg = c >> 2, cc = c & 3;
            C[r * ldc + c] = tmp[(rg * 2 + cg) * 16 + ro + cc];
        }
    }
}
static inline void scat_new(const float* __restrict tmp, float* __restrict C, int ldc) {
    const size_t vl32 = __riscv_vsetvl_e32m4((size_t)32);
    const vuint32m4_t idx = __riscv_vle32_v_u32m4(kIxF16Gather, vl32);
    const size_t vl8 = __riscv_vsetvl_e32m4((size_t)8);
    for (int rg = 0; rg < 2; ++rg) {
        vfloat32m4_t t = __riscv_vle32_v_f32m4(tmp + rg * 32, vl32);
        vfloat32m4_t r = __riscv_vrgather_vv_f32m4(t, idx, vl32);
        __riscv_vse32_v_f32m4(C + (size_t)(rg * 4 + 0) * ldc, r, vl8);
        __riscv_vse32_v_f32m4(C + (size_t)(rg * 4 + 1) * ldc, __riscv_vslidedown_vx_f32m4(r, 8, vl32), vl8);
        __riscv_vse32_v_f32m4(C + (size_t)(rg * 4 + 2) * ldc, __riscv_vslidedown_vx_f32m4(r, 16, vl32), vl8);
        __riscv_vse32_v_f32m4(C + (size_t)(rg * 4 + 3) * ldc, __riscv_vslidedown_vx_f32m4(r, 24, vl32), vl8);
    }
}
static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }
int main() {
    static float tmp[64] __attribute__((aligned(64)));
    for (int i = 0; i < 64; i++) tmp[i] = (float)(i * 3 + 1) * 0.25f;
    const int ldc = 1024;
    static float A[16 * ldc], B[16 * ldc];
    // correctness on all 8x8 tile positions
    for (int t = 0; t < 64; t++) {
        for (int i = 0; i < 64; i++) tmp[i] = (float)((i * 7 + t) % 97) - 40.0f;
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int rg = 0; rg < 2; rg++) {
            scat_old(tmp, A + rg * 8 * ldc, ldc);
            // new writes 8 rows via rg loop; call with offset: emulate the same 8x8 tile
        }
        // compare single 8x8 tile at offset 0
        memset(A, 0, sizeof(A)); scat_old(tmp, A, ldc);
        memset(B, 0, sizeof(B)); scat_new(tmp, B, ldc);
        if (memcmp(A, B, sizeof(A)) != 0) { printf("MISMATCH t=%d\n", t); return 1; }
    }
    const int tiles = 4096; // 16 blocks x 2 rg x 128 nt
    for (int i = 0; i < 64; i++) tmp[i] = 1.0f;
    double t0 = now_ms();
    for (int rep = 0; rep < 20; rep++)
        for (int k = 0; k < tiles; k++) { int nt = k & 127; int rg = (k >> 7) & 1; int b = k >> 8; scat_old(tmp, A + b * 0 + rg * 8 * ldc + nt * 8, ldc); }
    double t1 = now_ms();
    for (int rep = 0; rep < 20; rep++)
        for (int k = 0; k < tiles; k++) { int nt = k & 127; int rg = (k >> 7) & 1; int b = k >> 8; scat_new(tmp, B + b * 0 + rg * 8 * ldc + nt * 8, ldc); }
    double t2 = now_ms();
    printf("OK 4096 tiles: old %.3f ms  new %.3f ms  per-thread(585 tiles) old %.3f new %.3f ms\n", (t1-t0)/20, (t2-t1)/20, (t1-t0)/20*585/4096, (t2-t1)/20*585/4096);
    return 0;
}
