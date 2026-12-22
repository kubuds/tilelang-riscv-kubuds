// wave 92 (2026-12-22): X100 (IME1 4x4x8) Q4_0 GEMM feasibility probe for the
// prefill campaign.  Calls the vendor spacemit_kernels::ime1::gemm_kernel_i8i4
// (4-row M4 kernel) from libggml-spacemit.so on normal X100 host threads; no
// spert, no TCM.  Build (on K3):
//   g++ -O2 -march=rv64gcv_zfh -pthread w92_x100_ime_probe.cpp \
//     -L/work/mahiru/src/llama.cpp/build/bin -lggml-spacemit -lggml-cpu \
//     -lggml-base -lggml -Wl,-rpath,/work/mahiru/src/llama.cpp/build/bin -o w92_x100_ime_probe
// Measurements (K3, 2026-12-22):
//   vmadot peak on X100: 874.6 Minstr/s/core = 112 GMAC/s = 224 GFLOPS int8
//   vendor M4 Q4 kernel: 64 GFLOPS/core single thread (29 pct of MAC peak)
//   8 threads: 440-503 GFLOPS total (sustained) on 1.8-3.5 MB B; 431-448 at
//   7 threads; 407 GFLOPS (7 thr) on 7 MB B (0.6B per-layer weight scale);
//   350 GFLOPS (7 thr) on 18.9 MB B (DDR-streaming)
//   correctness: rel 6.5e-3 vs f32 reference (A int8/32-K row scale, B Q4_0)
//   coexistence with the A100 spert engine (7 threads pinned 0-6): attention
//   kernel 3.16 -> 3.27-3.41 ms/layer (+3-8 pct), qwen06 N=1024 prefill
//   525 -> 546 ms (+4.0 pct); all 8 X100 cores at nice 0 starves the spert
//   host thread (attention mean 20.7 ms/layer, min 3.25); nice 15 + 8 threads
//   gives mean 3.97.
// X100 (IME1 4x4x8) Q4_0 GEMM probe for the TileLang K3 prefill campaign (wave 92).
// Calls spacemit_kernels::ime1::gemm_kernel_i8i4 (vendor 4-row M4 kernel) from
// libggml-spacemit.so on X100 host threads; no spert / TCM.
// Modes: verify [N K] | bench [N K] | sustain <secs> <N> <K> [nthreads]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <vector>
#include <atomic>

namespace spacemit_kernels { namespace ime1 {
size_t gemm_kernel_i8i4(size_t blk_len, const uint8_t* qa, const uint8_t* qb,
                        const uint8_t* qb_zp, float* c, size_t count_m,
                        size_t count_n, size_t k_blks, size_t ldc);
void quantize_a_4row_i8(size_t blk_len, const float* a, size_t count_k, uint8_t* qa);
}}

static double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static uint32_t rng = 12345;

// block_q4_0x16 layout (repack.cpp make_block_q4_0x16): per 16 columns per 32-K block:
// f16 d[16] then 256 B nibbles ([col][8] pairs for k 0..15, then [col][8] for k 16..31).
static void build_B(uint8_t* B, float* W, int N, int K) {
    const int kb_n = K / 32, nb = N / 16;
    for (int n0 = 0; n0 < nb; n0++)
        for (int kb = 0; kb < kb_n; kb++) {
            uint8_t* blk = B + ((size_t)n0 * kb_n + kb) * 288;
            uint16_t* d16 = (uint16_t*)blk;
            uint8_t* qs = blk + 32;
            for (int i = 0; i < 16; i++) {
                float d = 0.02f + 0.01f * (i % 7);
                _Float16 hf = (_Float16)d; uint16_t h; memcpy(&h, &hf, 2);
                d16[i] = h;
                int col = n0 * 16 + i;
                uint8_t nib[32];
                for (int k = 0; k < 32; k++) nib[k] = (uint8_t)(rng % 16);
                for (int j = 0; j < 8; j++)
                    qs[i*8 + j] = (nib[j] & 0xF) | (uint8_t)((nib[j+8] & 0xF) << 4);
                for (int j = 0; j < 8; j++)
                    qs[128 + i*8 + j] = (nib[16+j] & 0xF) | (uint8_t)((nib[24+j] & 0xF) << 4);
                if (W) for (int k = 0; k < 32; k++)
                    W[(size_t)col * K + kb*32 + k] = (float)((int)nib[k] - 8) * d;
            }
        }
}

struct Job { const uint8_t* B; const uint8_t* qa; float* C; int N, K, iters; size_t qa_grp;
             std::atomic<double>* stop_ms; double done_ms; int cpu; int tid; };
static void run_rows(const Job& j, int iters) {
    const int kblks = j.K / 32;
    for (int it = 0; it < iters; it++)
        for (int g = 0; g < 4; g++)
            spacemit_kernels::ime1::gemm_kernel_i8i4(32, j.qa + (size_t)g * j.qa_grp,
                                                    j.B, nullptr, j.C + (size_t)g * 4 * j.N,
                                                    4, j.N, kblks, j.N);
}
static void* thread_fn(void* p) {
    Job* j = (Job*)p;
    j->cpu = sched_getcpu();
    run_rows(*j, j->iters);
    return nullptr;
}
static void* thread_sustain(void* p) {
    Job* j = (Job*)p;
    { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(j->tid & 7, &cs); sched_setaffinity(0, sizeof(cs), &cs); }
    j->cpu = sched_getcpu();
    double t0 = now_ms();
    int rounds = 0;
    while (now_ms() < j->stop_ms->load()) { run_rows(*j, 1); rounds++; }
    j->done_ms = now_ms() - t0;
    j->iters = rounds;
    return nullptr;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "verify";
    int N = 1024, K = 3072;
    if (!strcmp(mode, "verify") && argc > 3) { N = atoi(argv[2]); K = atoi(argv[3]); }
    if (!strcmp(mode, "bench") && argc > 3) { N = atoi(argv[2]); K = atoi(argv[3]); }
    if (!strcmp(mode, "sustain") && argc > 4) { N = atoi(argv[3]); K = atoi(argv[4]); }
    const int kblks = K / 32;
    const size_t bbytes = (size_t)N * K / 2 + (size_t)N * kblks * 2;
    uint8_t* B = nullptr; if (posix_memalign((void**)&B, 64, bbytes)) return 1;
    std::vector<float> W;
    if (!strcmp(mode, "verify")) W.resize((size_t)N * K);
    build_B(B, W.empty() ? nullptr : W.data(), N, K);
    std::vector<float> A((size_t)16 * K);
    for (auto& x : A) x = ((rng = rng*1664525u + 1013904223u) >> 8) * (1.0f/16777216.0f) - 0.5f;
    const size_t qa_grp = (size_t)kblks * 144 + 256;
    uint8_t* qa = nullptr; if (posix_memalign((void**)&qa, 64, qa_grp * 4)) return 1;
    for (int g = 0; g < 4; g++)
        spacemit_kernels::ime1::quantize_a_4row_i8(32, A.data() + (size_t)g*4*K, K, qa + g*qa_grp);
    if (!strcmp(mode, "verify")) {
        std::vector<float> C((size_t)16 * N, 0.f);
        Job jb{B, qa, C.data(), N, K, 1, qa_grp, nullptr, 0, 0, 0};
        run_rows(jb, 1);
        double num = 0, den = 0;
        for (int r = 0; r < 4; r++) for (int n = 0; n < N; n++) {
            double ref = 0;
            for (int k = 0; k < K; k++) ref += (double)A[(size_t)r*K+k] * W[(size_t)n*K+k];
            double d = C[(size_t)r*N+n] - ref;
            num += d*d; den += ref*ref;
        }
        printf("verify N=%d K=%d rel=%.3e  (A int8 per-32-K row scale, B Q4_0)\n", N, K, sqrt(num/(den+1e-12)));
        return 0;
    }
    if (!strcmp(mode, "bench")) {
        for (int nth : {1, 8}) {
            for (int iters : {10, 50}) {
                pthread_t th[8]; Job jobs[8];
                for (int t = 0; t < nth; t++) {
                    jobs[t] = {B, qa, nullptr, N, K, iters, qa_grp, nullptr, 0, 0, t};
                    jobs[t].C = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float));
                }
                double t0 = now_ms();
                for (int t = 0; t < nth; t++) pthread_create(&th[t], nullptr, thread_fn, &jobs[t]);
                for (int t = 0; t < nth; t++) pthread_join(th[t], nullptr);
                double dt = now_ms() - t0;
                double flops = 2.0 * 16 * N * K * iters * nth;
                printf("N=%5d K=%5d B=%.2fMB thr=%d iters=%2d %.2f ms  %.1f GFLOPS total  %.1f GFLOPS/core  cpu0=%d\n",
                       N, K, bbytes/1e6, nth, iters, dt, flops/(dt*1e6), flops/(dt*1e6)/nth, jobs[0].cpu);
                for (int t = 0; t < nth; t++) free(jobs[t].C);
            }
        }
        return 0;
    }
    if (!strcmp(mode, "sustain")) {
        double secs = argc > 2 ? atof(argv[2]) : 3.0;
        int nth = argc > 5 ? atoi(argv[5]) : 8;
        if (nth < 1) nth = 1; if (nth > 8) nth = 8;
        std::atomic<double> stop_ms(now_ms() + secs * 1000.0);
        pthread_t th[8]; Job jobs[8];
        for (int t = 0; t < nth; t++) {
            jobs[t] = {B, qa, nullptr, N, K, 0, qa_grp, &stop_ms, 0, 0, t};
            jobs[t].C = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float));
        }
        double t0 = now_ms();
        for (int t = 0; t < nth; t++) pthread_create(&th[t], nullptr, thread_sustain, &jobs[t]);
        for (int t = 0; t < nth; t++) pthread_join(th[t], nullptr);
        double wall = now_ms() - t0;
        double rounds = 0; for (int t = 0; t < nth; t++) rounds += jobs[t].iters;
        double flops = 2.0 * 16 * N * K * rounds;
        printf("sustain %.1fs N=%d K=%d thr=%d rounds=%.0f  %.1f GFLOPS total  %.1f/core  cpus=%d,%d..%d\n",
               wall/1e3, N, K, nth, rounds, flops/(wall*1e6), flops/(wall*1e6)/nth,
               jobs[0].cpu, jobs[1].cpu, jobs[nth-1].cpu);
        for (int t = 0; t < nth; t++) free(jobs[t].C);
        return 0;
    }
    return 0;
}
