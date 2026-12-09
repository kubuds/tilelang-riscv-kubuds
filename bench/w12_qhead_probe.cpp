// w12_qhead_probe: cost of the prefill q/k "head loops" (qk-norm + rope +
// head-major copies) on the X100 host (OpenMP) vs inside one/four A100 workers.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <omp.h>
#include <riscv_vector.h>
#include "spert.hpp"

enum { NL = 28, HID = 1024, NH = 16, NKV = 8, HD = 128, FF = 3072 };
static int N = 1024, NPAD;

static inline void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}
static inline void rope(float * v, int hd, int pos, const float * cosT, const float * sinT) {
    int half = hd / 2;
    for (int d = 0; d < half; ++d) {
        float a = v[d], b = v[d + half];
        float c = cosT[(size_t)pos * half + d], s = sinT[(size_t)pos * half + d];
        v[d] = a * c - b * s;
        v[d + half] = a * s + b * c;
    }
}
static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec*1e-6; }

static float *Q4;         // [16][NH*HD] per block, shared by the workers (like g_q4)
static float *PQ;         // head-major [NH][N][HD]
static _Float16 *PQH;     // head-major fp16 [NH][NPAD][HD]
static float *qn, *cosT, *sinT;

struct WA { float *q4; float *pq; _Float16 *pqh; const float *qn, *cosT, *sinT; int n, npad; };
static double g_wall[4];

int main(int argc, char **argv) {
    if (argc > 1) N = atoi(argv[1]);
    NPAD = (N + 63) & ~63;
    Q4 = (float *)aligned_alloc(64, (size_t)16 * NH * HD * 4);
    PQ = (float *)aligned_alloc(64, (size_t)NH * N * HD * 4);
    PQH = (_Float16 *)aligned_alloc(64, (size_t)NH * NPAD * HD * 2);
    qn = (float *)aligned_alloc(64, HID * 4);
    cosT = (float *)aligned_alloc(64, (size_t)NPAD * HD * 4);
    sinT = (float *)aligned_alloc(64, (size_t)NPAD * HD * 4);
    for (int i = 0; i < 16 * NH * HD; ++i) Q4[i] = (float)((i * 37 % 100) - 50) * 0.01f;
    for (int i = 0; i < HID; ++i) qn[i] = 1.0f + (i % 7) * 0.01f;
    for (int i = 0; i < NPAD * HD; ++i) { cosT[i] = cosf(i * 1e-3f); sinT[i] = sinf(i * 1e-3f); }

    // ---- host side: all 28 layers, OpenMP over heads ----
    for (int nt : {1, 8}) {
        omp_set_num_threads(nt);
        double t0 = now_ms();
        for (int l = 0; l < NL; ++l) {
            #pragma omp parallel for schedule(static)
            for (int h = 0; h < NH; ++h) {
                for (int i0 = 0; i0 < N; i0 += 16) {
                    const int m = std::min(16, N - i0);
                    for (int mi = 0; mi < m; ++mi) {
                        const int i = i0 + mi;
                        float *qv = Q4 + (size_t)mi * (NH * HD) + h * HD;
                        rmsnorm(qv, qn, qv, HD, 1e-6f);
                        rope(qv, HD, i, cosT, sinT);
                        memcpy(PQ + ((size_t)h * N + i) * HD, qv, HD * sizeof(float));
                        _Float16 *qd = PQH + ((size_t)h * NPAD + i) * HD;
                        for (int d = 0; d < HD; ++d) qd[d] = (_Float16)qv[d];
                    }
                }
            }
        }
        double t1 = now_ms();
        printf("host omp=%d  %.2f ms  (%.3f us/head-token)\n", nt, t1 - t0,
               (t1 - t0) * 1e3 / ((double)NL * N * NH));
    }

    // ---- A100 worker side: exact engine loop, 4 workers ----
    {
        spert::Stream st(spert::StreamConfig{4u});
        if (!st.valid()) { printf("stream invalid\n"); return 2; }
        WA a{Q4, PQ, PQH, qn, cosT, sinT, N, NPAD};
        double t0 = now_ms();
        auto fut = st.launch(spert::Grid{4u}, [](spert::Context *ctx, WA a) {
            const uint32_t ith = ctx->program_id(0);
            double w0 = now_ms();
            for (int l = 0; l < NL; ++l) {
                for (int i0 = 0; i0 < a.n; i0 += 16) {
                    const int m = std::min(16, a.n - i0);
                    for (int h = (int)ith; h < NH; h += 4) {
                        for (int mi = 0; mi < m; ++mi) {
                            const int i = i0 + mi;
                            float *qv = a.q4 + (size_t)mi * (NH * HD) + h * HD;
                            rmsnorm(qv, a.qn, qv, HD, 1e-6f);
                            rope(qv, HD, i, a.cosT, a.sinT);
                            memcpy(a.pq + ((size_t)h * a.n + i) * HD, qv, HD * sizeof(float));
                            _Float16 *qd = a.pqh + ((size_t)h * a.npad + i) * HD;
                            for (int d = 0; d < HD; ++d) qd[d] = (_Float16)qv[d];
                        }
                    }
                }
            }
            g_wall[ith] = now_ms() - w0;
        }, a);
        fut.sync();
        double t1 = now_ms();
        printf("a100 4 workers wall %.2f ms (worker0 %.2f)\n", t1 - t0, g_wall[0]);
    }
    return 0;
}
