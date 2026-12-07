// attn_prefill_block.cpp - token-by-token vs blocked causal prefill attention (K3 X100)
// Q layout: [token][head][hd] (token-major), K/V: [kv][maxT][hd].
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Current engine behaviour: one decode call per token, per layer.
static void prefill_ref(const float *Q, const float *KC, const float *VC, float *O,
                        int N, int NH, int NKV, int HD, int maxT) {
    const float scale = 1.0f / sqrtf((float)HD);
    std::vector<float> sc(N);
    for (int pos = 0; pos < N; ++pos) {
        const float *qrow = Q + (size_t)pos * NH * HD;
        float *orow = O + (size_t)pos * NH * HD;
        for (int h = 0; h < NH; ++h) {
            const float *qh = qrow + (size_t)h * HD;
            const float *kh = KC + (size_t)(h * NKV / NH) * maxT * HD;
            const float *vh = VC + (size_t)(h * NKV / NH) * maxT * HD;
            float mx = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float *kt = kh + (size_t)t * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; ++d) s += qh[d] * kt[d];
                s *= scale; sc[t] = s; if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int t = 0; t <= pos; ++t) { float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
            const float inv = 1.0f / sum;
            float *oh = orow + (size_t)h * HD;
            for (int d = 0; d < HD; ++d) oh[d] = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                const float w = sc[t] * inv;
                const float *vt = vh + (size_t)t * HD;
                for (int d = 0; d < HD; ++d) oh[d] += w * vt[d];
            }
        }
    }
}

// Blocked causal prefill: BM query rows share one K/V scan; parallel over (head, block).
static void prefill_blocked(const float *Q, const float *KC, const float *VC, float *O,
                            int N, int NH, int NKV, int HD, int maxT, int BM) {
    const float scale = 1.0f / sqrtf((float)HD);
    const int nb = (N + BM - 1) / BM;
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int h = 0; h < NH; ++h) {
        for (int b = 0; b < nb; ++b) {
            const int b0 = b * BM;
            const int rows = std::min(BM, N - b0);
            const int end = b0 + rows;
            const float *kh = KC + (size_t)(h * NKV / NH) * maxT * HD;
            const float *vh = VC + (size_t)(h * NKV / NH) * maxT * HD;
            std::vector<float> sc((size_t)rows * end);
            for (int i = 0; i < rows; ++i) {
                const float *qh = Q + ((size_t)(b0 + i) * NH + h) * HD;
                float *srow = sc.data() + (size_t)i * end;
                for (int t = 0; t < end; ++t) {
                    const float *kt = kh + (size_t)t * HD;
                    float s = 0.0f;
                    #pragma omp simd reduction(+:s)
                    for (int d = 0; d < HD; ++d) s += qh[d] * kt[d];
                    srow[t] = s * scale;
                }
            }
            for (int i = 0; i < rows; ++i) {
                float *srow = sc.data() + (size_t)i * end;
                const int len = b0 + i + 1;             // causal
                float mx = -1e30f;
                for (int t = 0; t < len; ++t) mx = std::max(mx, srow[t]);
                float sum = 0.0f;
                for (int t = 0; t < len; ++t) { float e = expf(srow[t] - mx); srow[t] = e; sum += e; }
                const float inv = 1.0f / sum;
                float *oh = O + ((size_t)(b0 + i) * NH + h) * HD;
                #pragma omp simd
                for (int d = 0; d < HD; ++d) oh[d] = 0.0f;
                for (int t = 0; t < len; ++t) {
                    const float w = srow[t] * inv;
                    const float *vt = vh + (size_t)t * HD;
                    #pragma omp simd
                    for (int d = 0; d < HD; ++d) oh[d] += w * vt[d];
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    int threads = (argc > 1) ? atoi(argv[1]) : 8;
    int BM = (argc > 2) ? atoi(argv[2]) : 32;
    omp_set_num_threads(threads);
    const int NH = 16, NKV = 8, HD = 128, maxT = 4096;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int N : {128, 256, 512, 1024}) {
        std::vector<float> Q((size_t)N * NH * HD), KC((size_t)NKV * maxT * HD), VC((size_t)NKV * maxT * HD);
        for (auto &x : Q) x = nd(rng);
        for (auto &x : KC) x = nd(rng);
        for (auto &x : VC) x = nd(rng);
        std::vector<float> O1((size_t)N * NH * HD), O2((size_t)N * NH * HD);

        double t0 = now_ms();
        prefill_ref(Q.data(), KC.data(), VC.data(), O1.data(), N, NH, NKV, HD, maxT);
        double t_ref = now_ms() - t0;

        prefill_blocked(Q.data(), KC.data(), VC.data(), O2.data(), N, NH, NKV, HD, maxT, BM); // warm
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            t0 = now_ms();
            prefill_blocked(Q.data(), KC.data(), VC.data(), O2.data(), N, NH, NKV, HD, maxT, BM);
            best = std::min(best, now_ms() - t0);
        }
        float maxd = 0.f, maxv = 1e-30f;
        for (size_t i = 0; i < O1.size(); ++i) {
            maxd = std::max(maxd, fabsf(O1[i] - O2[i]));
            maxv = std::max(maxv, fabsf(O1[i]));
        }
        printf("N=%4d ref=%9.1f ms blocked=%8.1f ms speedup=%5.1fx rel=%.2e  (28层: %.2fs -> %.2fs)\n",
               N, t_ref, best, t_ref / best, maxd / maxv, t_ref * 28 / 1e3, best * 28 / 1e3);
    }
    return 0;
}
