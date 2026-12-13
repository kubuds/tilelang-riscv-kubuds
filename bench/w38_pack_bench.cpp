// w38_pack_bench.cpp - per-core cost of the prefill attention pack/epilogue
// loops, current (narrow vector, vl=8) vs scalar, on an A100 worker.
// Arms: 0 pack_q vec, 1 pack_q scalar, 2 pack_k vec, 3 pack_k scalar,
//       4 epilogue vec, 5 epilogue scalar, 6 epilogue m2mul+scalar store.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <riscv_vector.h>
#include "spert.hpp"

typedef _Float16 f16;
static constexpr int HD = 128;
static void copy_ptr(const void *src, void *dst);

static inline double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }

static void pack_q_vec(const f16 *Q, int N, int h, int q0, f16 *qp) {
    const size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kk = 0; kk < 16; kk++)
        for (int r = 0; r < 64; r++) {
            const f16 *src = Q + ((size_t)h * N + q0 + r) * HD + kk * 8;
            vfloat16m1_t v = __riscv_vle16_v_f16m1(src, vl8);
            __riscv_vse16_v_f16m1(qp + kk * 512 + r * 8, v, vl8);
        }
}
static void pack_q_scalar(const f16 *Q, int N, int h, int q0, f16 *qp) {
    for (int kk = 0; kk < 16; kk++) {
        const f16 *src = Q + ((size_t)h * N + q0) * HD + kk * 8;
        f16 *dst = qp + kk * 512;
        for (int r = 0; r < 64; r++) {
            uint64_t *dp = (uint64_t *)(dst + r * 8);
            const uint64_t *sp = (const uint64_t *)(src + (size_t)r * HD);
            dp[0] = sp[0]; dp[1] = sp[1];
        }
    }
}
static void pack_k_vec(const f16 *K, int N, int kh, f16 *kp) {
    const int nkt = N / 8;
    size_t vl8 = __riscv_vsetvl_e16m1(8);
    for (int kt = 0; kt < nkt; kt++)
        for (int kk = 0; kk < 16; kk++)
            for (int r = 0; r < 8; r++) {
                const f16 *src = K + ((size_t)kh * N + kt * 8 + r) * HD + kk * 8;
                __riscv_vse16_v_f16m1(kp + ((size_t)kk * nkt + kt) * 64 + r * 8,
                                      __riscv_vle16_v_f16m1(src, vl8), vl8);
            }
}
static void pack_k_scalar(const f16 *K, int N, int kh, f16 *kp) {
    const int nkt = N / 8;
    for (int kt = 0; kt < nkt; kt++)
        for (int kk = 0; kk < 16; kk++) {
            const f16 *src = K + ((size_t)kh * N + kt * 8) * HD + kk * 8;
            f16 *dst = kp + ((size_t)kk * nkt + kt) * 64;
            for (int r = 0; r < 8; r++) {
                uint64_t *dp = (uint64_t *)(dst + r * 8);
                const uint64_t *sp = (const uint64_t *)(src + (size_t)r * HD);
                dp[0] = sp[0]; dp[1] = sp[1];
            }
        }
}
// O accumulator layout per 8-row group: [ds][q][8], 1024 floats; dst token-major.
static void epi_vec(const float *acc0, float *O, long orow, long ohead, int h, int q0, const float *inv) {
    size_t vl8 = __riscv_vsetvl_e32m1(8);
    for (int g = 0; g < 8; g++) {
        const float *acc = acc0 + g * 1024;
        for (int q = 0; q < 8; q++) {
            float *dst = O + (size_t)h * ohead + (size_t)(q0 + g * 8 + q) * orow;
            float iv = inv[g * 8 + q];
            for (int ds = 0; ds < 16; ds++) {
                vfloat32m1_t x = __riscv_vle32_v_f32m1(acc + ds * 64 + q * 8, vl8);
                x = __riscv_vfmul_vf_f32m1(x, iv, vl8);
                __riscv_vse32_v_f32m1(dst + ds * 8, x, vl8);
            }
        }
    }
}
static void epi_scalar(const float *acc0, float *O, long orow, long ohead, int h, int q0, const float *inv) {
    for (int g = 0; g < 8; g++) {
        const float *acc = acc0 + g * 1024;
        for (int q = 0; q < 8; q++) {
            float *dst = O + (size_t)h * ohead + (size_t)(q0 + g * 8 + q) * orow;
            float iv = inv[g * 8 + q];
            for (int ds = 0; ds < 16; ds++) {
                const float *s = acc + ds * 64 + q * 8;
                float *d = dst + ds * 8;
                d[0] = s[0] * iv; d[1] = s[1] * iv; d[2] = s[2] * iv; d[3] = s[3] * iv;
                d[4] = s[4] * iv; d[5] = s[5] * iv; d[6] = s[6] * iv; d[7] = s[7] * iv;
            }
        }
    }
}
static void epi_m2(const float *acc0, float *O, long orow, long ohead, int h, int q0, const float *inv) {
    const size_t vl = 64;
    float invv[64] __attribute__((aligned(64)));
    for (int q = 0; q < 8; q++)
        for (int l = 0; l < 8; l++) invv[q * 8 + l] = inv[q];
    for (int g = 0; g < 8; g++) {
        const float *acc = acc0 + g * 1024;
        vfloat32m2_t iv = __riscv_vle32_v_f32m2(invv, vl);
        for (int ds = 0; ds < 16; ds++) {
            vfloat32m2_t x = __riscv_vle32_v_f32m2(acc + ds * 64, vl);
            x = __riscv_vfmul_vv_f32m2(x, iv, vl);
            float tmp[64];
            __riscv_vse32_v_f32m2(tmp, x, vl);
            for (int q = 0; q < 8; q++) {
                float *dst = O + (size_t)h * ohead + (size_t)(q0 + g * 8 + q) * orow + ds * 8;
                dst[0] = tmp[q * 8]; dst[1] = tmp[q * 8 + 1]; dst[2] = tmp[q * 8 + 2]; dst[3] = tmp[q * 8 + 3];
                dst[4] = tmp[q * 8 + 4]; dst[5] = tmp[q * 8 + 5]; dst[6] = tmp[q * 8 + 6]; dst[7] = tmp[q * 8 + 7];
            }
        }
    }
}


static void epi_rows(const float *acc0, float *O, long orow, long ohead, int h, int q0, const float *inv, int contiguous) {
    // per 8-row group: gather each row's 128 dims through an L1 staging row, then
    // 1 x 512 B store per row (contiguous) or 16 x 32 B (strided, the current path).
    float st[8][128] __attribute__((aligned(64)));
    for (int g = 0; g < 8; g++) {
        const float *acc = acc0 + g * 1024;
        for (int ds = 0; ds < 16; ds++) {
            float *a = (float *)(acc + ds * 64);
            for (int q = 0; q < 8; q++) {
                float iv = inv[g * 8 + q];
                st[q][ds * 8 + 0] = a[q * 8 + 0] * iv; st[q][ds * 8 + 1] = a[q * 8 + 1] * iv;
                st[q][ds * 8 + 2] = a[q * 8 + 2] * iv; st[q][ds * 8 + 3] = a[q * 8 + 3] * iv;
                st[q][ds * 8 + 4] = a[q * 8 + 4] * iv; st[q][ds * 8 + 5] = a[q * 8 + 5] * iv;
                st[q][ds * 8 + 6] = a[q * 8 + 6] * iv; st[q][ds * 8 + 7] = a[q * 8 + 7] * iv;
            }
        }
        for (int q = 0; q < 8; q++) {
            float *dst = contiguous ? (O + (size_t)((q0 + g * 8 + q) % 2048) * 128)
                                    : (O + (size_t)h * ohead + (size_t)(q0 + g * 8 + q) * orow);
            size_t vl = __riscv_vsetvl_e32m4(128);
            __riscv_vse32_v_f32m4(dst, __riscv_vle32_v_f32m4(st[q], vl), vl);
        }
    }
}

struct PB {
    const f16 *Q; const f16 *K; f16 *kp; f16 *qp; float *acc; float *O; float inv[64];
    double t[12]; int reps;
};
static inline void copy512(const void *src, void *dst) {
    const uint8_t *s = (const uint8_t *)src; uint8_t *d = (uint8_t *)dst;
    size_t vl = __riscv_vsetvl_e8m8(512);
    __riscv_vse8_v_u8m8(d, __riscv_vle8_v_u8m8(s, vl), vl);
}
static void copy128k(const void *src, void *dst) {
    const uint8_t *s = (const uint8_t *)src; uint8_t *d = (uint8_t *)dst;
    for (int i = 0; i < 16384; i += 512) copy512(s + i, d + i);
}
static inline double bench(int arm, PB &p, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        double a = now_ms();
        switch (arm) {
        case 0: for (int h = 0; h < 2; h++) for (int qb = 0; qb < 16; qb++) pack_q_vec(p.Q, 1024, h, qb * 64, p.qp); break;
        case 1: for (int h = 0; h < 2; h++) for (int qb = 0; qb < 16; qb++) pack_q_scalar(p.Q, 1024, h, qb * 64, p.qp); break;
        case 2: for (int h = 0; h < 1; h++) pack_k_vec(p.K, 1024, h, p.kp); break;
        case 3: for (int h = 0; h < 1; h++) pack_k_scalar(p.K, 1024, h, p.kp); break;
        case 4: for (int qb = 0; qb < 32; qb++) epi_vec(p.acc, p.O, 2048, 128, 0, qb * 64, p.inv); break;
        case 5: for (int qb = 0; qb < 32; qb++) epi_scalar(p.acc, p.O, 2048, 128, 0, qb * 64, p.inv); break;
        case 6: for (int qb = 0; qb < 32; qb++) epi_m2(p.acc, p.O, 2048, 128, 0, qb * 64, p.inv); break;
        case 7: for (int qb = 0; qb < 272; qb++) memcpy((char *)p.O + (qb & 15) * 16384, (const char *)p.acc + ((qb & 7) * 2048), 16384); break;
        case 8: for (int qb = 0; qb < 272; qb++) copy128k((const char *)p.acc + ((qb & 7) * 2048), (char *)p.O + (qb & 15) * 16384); break;
        case 9: for (int qb = 0; qb < 32; qb++) epi_rows(p.acc, p.O, 2048, 128, 0, qb * 64, p.inv, 1); break;
        case 10: for (int qb = 0; qb < 32; qb++) epi_rows(p.acc, p.O, 2048, 128, 0, qb * 64, p.inv, 0); break;
        case 11: for (int qb = 0; qb < 272; qb++) { const char *s_=(const char*)p.acc+((qb&7)*2048); char *d_=(char*)p.O+(qb&15)*16384; for(int i=0;i<16384;i+=1024){ size_t vl=__riscv_vsetvl_e8m8(1024); __riscv_vse8_v_u8m8((unsigned char*)d_+i,__riscv_vle8_v_u8m8((const unsigned char*)s_+i,vl),vl);} } break;
        }
        double d = now_ms() - a;
        if (d < best) best = d;
    }
    return best;
}
int main(int argc, char **argv) {
    const int N = 1024, reps = argc > 1 ? atoi(argv[1]) : 6;
    PB p{};
    p.Q = (const f16 *)aligned_alloc(64, (size_t)2 * N * HD * 2);
    p.K = (const f16 *)aligned_alloc(64, (size_t)N * HD * 2);
    f16 *Qw = (f16 *)p.Q; f16 *Kw = (f16 *)p.K;
    for (size_t i = 0; i < (size_t)2 * N * HD; i++) Qw[i] = (f16)(0.01f * (i % 97));
    for (size_t i = 0; i < (size_t)N * HD; i++) Kw[i] = (f16)(0.01f * (i % 89));
    p.kp = (f16 *)aligned_alloc(64, (size_t)(N / 8) * 16 * 64 * 2);
    p.qp = (f16 *)aligned_alloc(64, 64 * 128 * 2);
    p.acc = (float *)aligned_alloc(64, 8 * 1024 * 4);
    p.O = (float *)aligned_alloc(64, (size_t)2048 * 2048 * 4);
    for (int i = 0; i < 8 * 1024; i++) p.acc[i] = 0.001f * (i % 31);
    for (int i = 0; i < 64; i++) p.inv[i] = 0.5f + 0.01f * i;
    memset(p.O, 0, (size_t)2048 * 2048 * 4);
    p.reps = reps;
    spert::StreamConfig c; c.n_cores = 1; spert::Stream st(c);
    if (!st.valid()) { printf("stream invalid\n"); return 1; }
    auto body = [](spert::Context *ctx, PB *p) {
        for (int arm = 0; arm < 12; arm++) p->t[arm] = bench(arm, *p, p->reps);
    };
    auto fut = st.launch(spert::Grid{1u}, body, &p);
    fut.sync();
    const char *nm[12] = {"pack_q vec", "pack_q scalar", "pack_k vec", "pack_k scalar",
                         "epilogue vec", "epilogue scalar", "epilogue m2+sc", "kv memcpy", "kv vec512",
                         "epi rows contig", "epi rows strided", "kv vec1k"};
    printf("N=1024, 1 A100 worker, best of %d:  per layer (32 packs / 1 packk / 32 qblocks)\n", reps);
    for (int a = 0; a < 12; a++) printf("  %-18s %7.3f ms\n", nm[a], p.t[a]);
    for (int a = 0; a < 6; a += 2) printf("  speedup %-14s %.2fx\n", nm[a], p.t[a] / p.t[a + 1]);
    printf("  speedup %-14s %.2fx\n", nm[7], p.t[7] / p.t[8]);
    printf("  speedup %-14s %.2fx\n", nm[9], p.t[9] / p.t[10]);
    return 0;
}
