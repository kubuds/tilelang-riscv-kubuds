// wave 54 probe: two A100 streams (cluster 0 + cluster 1) on disjoint GEMV
// column slices, and a cross-stream atomic spin barrier.
#define GGML_COMMON_DECL_CPP
#include "ggml.h"
#include "ggml-common.h"
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "ggml-spacemit/repack.h"
#include "spert.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <random>
#include <atomic>
#include <thread>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct W { int N=0, K=0; void* data=nullptr; ggml_context* ctx=nullptr; };

static W make_q4(int N, int K, unsigned seed=7) {
    size_t wbytes = (size_t)N * (K/32) * 18;
    void* src = aligned_alloc(64, wbytes);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < wbytes; i += 18) {
        *(_Float16*)((uint8_t*)src + i) = (_Float16)0.01f;
        for (int j = 0; j < 16; j++) ((uint8_t*)src)[i + 2 + j] = (uint8_t)(rng() & 0xFF);
    }
    ggml_init_params ip = { (size_t)wbytes + 16*1024*1024, nullptr, false };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
    memcpy(t->data, src, wbytes);
    int rc = ggml::cpu::riscv64_spacemit::repack<block_q4_0, 32, 32>(t, src, wbytes);
    free(src);
    if (rc) { fprintf(stderr, "repack rc=%d\n", rc); exit(1); }
    W w; w.N=N; w.K=K; w.data=t->data; w.ctx=ctx; return w;
}

static void gemv_slice(spert::Stream* s, uint8_t* qa, size_t a_row, const float* x,
                       const void* w, float* y, int N, int K, int n0, int n1, int nw) {
    auto f = s->launch(spert::Grid{(uint32_t)nw},
        [](spert::Context* c, uint8_t* qa, size_t a_row, const float* x,
           const void* w, float* y, int N, int K, int n0, int n1, int nw) {
            uint32_t ith = c->program_id(0);
            int per = (n1 - n0 + nw - 1) / nw;
            per = ((per + 31) / 32) * 32;  // keep 32-column tiles whole
            int a = n0 + ith * per, b = std::min(n1, a + per);
            if (a >= b) return;
            uint8_t* qai = qa + (size_t)ith * a_row;
            spacemit_kernels::rvv::quantize_a_row_i8(32, x, K, qai);
            const size_t group = (size_t)(K/32) * 576;
            const uint8_t* bp = (const uint8_t*)w + (size_t)(a/32) * group;
            spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, bp, nullptr, y + a, 1,
                                                     (size_t)(b - a), K/32, N);
        }, qa, a_row, x, w, y, N, K, n0, n1, nw);
    f.sync();
}

struct Spin {
    std::atomic<uint32_t> cnt{0};
    std::atomic<uint32_t> gen{0};
    std::atomic<uint32_t> data[8];
    std::atomic<uint32_t> errors{0};
};

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto info = spert::backend_info();
    printf("backend cores=%zu vlen=%zu shm=%zu pool=%u\n", info.num_cores, info.vlen,
           (size_t)info.shared_mem_size, spert::detail::pool_worker_count());

    // Part A: single 8-core stream in a fresh process?
    {
        spert::StreamConfig c8; c8.n_cores = 8;
        spert::Stream s8(c8);
        printf("A: Stream(8) valid=%d granted=%u\n", (int)s8.valid(), s8.core_count());
        if (s8.valid()) {
            int ok = 0;
            auto f = s8.launch(spert::Grid{8u}, [](spert::Context* c, int* ok) {
                if (c->program_id(0) == 7) *ok = 7;
            }, &ok);
            printf("A: Grid{8} valid=%d\n", (int)f.valid());
            if (f.valid()) f.sync();
            printf("A: sync ok=%d\n", ok);
        }
    }

    // Part B: two 4-core streams pinned to the two clusters
    spert::StreamConfig c0; c0.n_cores = 4; c0.core_ids = {0,1,2,3};
    spert::StreamConfig c1; c1.n_cores = 4; c1.core_ids = {4,5,6,7};
    spert::Stream s0(c0), s1(c1);
    printf("B: s0 valid=%d cores=%u | s1 valid=%d cores=%u\n",
           (int)s0.valid(), s0.core_count(), (int)s1.valid(), s1.core_count());
    if (!s0.valid() || !s1.valid()) return 1;

    // Part D: concurrent split GEMV on synthetic Q4_0 weights (N x K)
    for (int N : {8192, 151936}) {
        const int K = 1024;
        W w = make_q4(N, K);
        float* x = (float*)aligned_alloc(64, K * sizeof(float));
        for (int i = 0; i < K; i++) x[i] = (float)((i % 7) - 3) * 0.1f;
        float* y0 = (float*)aligned_alloc(64, N * sizeof(float));
        float* y1 = (float*)aligned_alloc(64, N * sizeof(float));
        size_t a_stride = spacemit_kernels::q8_blk_size(32, true);
        size_t a_row = (K/32) * a_stride;
        uint8_t* qa = (uint8_t*)aligned_alloc(64, a_row * 16);
        double bytes = (double)N * (K/32) * 18;
        int reps = 10;

        // warmup
        gemv_slice(&s0, qa, a_row, x, w.data, y0, N, K, 0, N, 4);
        memcpy(y1, y0, N * sizeof(float));
        // cluster0 full
        double best0 = 1e9, best1 = 1e9, bestd = 1e9;
        int split_tiles = ((N/32) * 60 + 50) / 100;  // ~60% to cluster0
        int nsplit = split_tiles * 32;
        for (int r = 0; r < reps; r++) {
            double t = now_ms();
            gemv_slice(&s0, qa, a_row, x, w.data, y0, N, K, 0, N, 4);
            double dt = now_ms() - t; if (r > 1 && dt < best0) best0 = dt;
        }
        // cluster1 full
        for (int r = 0; r < reps; r++) {
            double t = now_ms();
            gemv_slice(&s1, qa + a_row * 4, a_row, x, w.data, y1, N, K, 0, N, 4);
            double dt = now_ms() - t; if (r > 1 && dt < best1) best1 = dt;
        }
        // dual concurrent split
        int mism = 0;
        for (int r = 0; r < reps; r++) {
            double t = now_ms();
            auto f0 = s0.launch(spert::Grid{4u},
                [](spert::Context* c, uint8_t* qa, size_t a_row, const float* x,
                   const void* w, float* y, int N, int K, int n0, int n1, int nw) {
                    uint32_t ith = c->program_id(0);
                    int per = (n1 - n0 + nw - 1) / nw;
                    per = ((per + 31) / 32) * 32;
                    int a = n0 + ith * per, b = std::min(n1, a + per);
                    if (a >= b) return;
                    uint8_t* qai = qa + (size_t)ith * a_row;
                    spacemit_kernels::rvv::quantize_a_row_i8(32, x, K, qai);
                    const size_t group = (size_t)(K/32) * 576;
                    const uint8_t* bp = (const uint8_t*)w + (size_t)(a/32) * group;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, bp, nullptr, y + a, 1,
                                                             (size_t)(b - a), K/32, N);
                }, qa, a_row, x, w.data, y0, N, K, 0, nsplit, 4);
            auto f1 = s1.launch(spert::Grid{4u},
                [](spert::Context* c, uint8_t* qa, size_t a_row, const float* x,
                   const void* w, float* y, int N, int K, int n0, int n1, int nw) {
                    uint32_t ith = c->program_id(0);
                    int per = (n1 - n0 + nw - 1) / nw;
                    per = ((per + 31) / 32) * 32;
                    int a = n0 + ith * per, b = std::min(n1, a + per);
                    if (a >= b) return;
                    uint8_t* qai = qa + (size_t)ith * a_row;
                    spacemit_kernels::rvv::quantize_a_row_i8(32, x, K, qai);
                    const size_t group = (size_t)(K/32) * 576;
                    const uint8_t* bp = (const uint8_t*)w + (size_t)(a/32) * group;
                    spacemit_kernels::ime2::gemm_kernel_i8i4(32, qai, bp, nullptr, y + a, 1,
                                                             (size_t)(b - a), K/32, N);
                }, qa + a_row * 4, a_row, x, w.data, y0, N, K, nsplit, N, 4);
            f0.sync(); f1.sync();
            double dt = now_ms() - t; if (r > 1 && dt < bestd) bestd = dt;
        }
        // compare dual output against cluster0 reference from first warm call
        // (recompute ref into y1)
        gemv_slice(&s0, qa, a_row, x, w.data, y1, N, K, 0, N, 4);
        for (int i = 0; i < N; i++) if (y0[i] != y1[i]) mism++;
        printf("D: N=%d K=%d  c0 %.3f ms (%.1f GB/s)  c1 %.3f ms (%.1f GB/s)  dual60/40 %.3f ms (%.1f GB/s)  mism=%d\n",
               N, K, best0, bytes/best0/1e6, best1, bytes/best1/1e6, bestd, bytes/bestd/1e6, mism);
        free(x); free(y0); free(y1); free(qa); ggml_free(w.ctx);
    }

    // Part C: cross-stream atomic spin barrier
    {
        Spin sp;
        const int ITERS = 2000, NT = 8;
        auto body = [](spert::Context* c, Spin* p, int nt, int iters, int side) {
            uint32_t tid = side * 4 + c->program_id(0);
            for (int it = 0; it < iters; ++it) {
                if (tid == 0) p->data[it & 7].store((uint32_t)it, std::memory_order_release);
                uint32_t g = p->gen.load(std::memory_order_acquire);
                if (p->cnt.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)(nt - 1)) {
                    p->cnt.store(0, std::memory_order_relaxed);
                    p->gen.store(g + 1, std::memory_order_release);
                } else {
                    while (p->gen.load(std::memory_order_acquire) == g) { }
                }
                if (tid == 4) {
                    uint32_t v = p->data[it & 7].load(std::memory_order_acquire);
                    if (v != (uint32_t)it) p->errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        double t = now_ms();
        auto f0 = s0.launch(spert::Grid{4u}, [](spert::Context* c, Spin* p, int nt, int iters) {
            uint32_t tid = c->program_id(0);
            for (int it = 0; it < iters; ++it) {
                if (tid == 0) p->data[it & 7].store((uint32_t)it, std::memory_order_release);
                uint32_t g = p->gen.load(std::memory_order_acquire);
                if (p->cnt.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)(nt - 1)) {
                    p->cnt.store(0, std::memory_order_relaxed);
                    p->gen.store(g + 1, std::memory_order_release);
                } else {
                    while (p->gen.load(std::memory_order_acquire) == g) { }
                }
                if (tid == 0) {
                    uint32_t v = p->data[it & 7].load(std::memory_order_acquire);
                    if (v != (uint32_t)it) p->errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }, &sp, NT, ITERS);
        auto f1 = s1.launch(spert::Grid{4u}, [](spert::Context* c, Spin* p, int nt, int iters) {
            uint32_t tid = 4 + c->program_id(0);
            for (int it = 0; it < iters; ++it) {
                if (tid == 0) p->data[it & 7].store((uint32_t)it, std::memory_order_release);
                uint32_t g = p->gen.load(std::memory_order_acquire);
                if (p->cnt.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)(nt - 1)) {
                    p->cnt.store(0, std::memory_order_relaxed);
                    p->gen.store(g + 1, std::memory_order_release);
                } else {
                    while (p->gen.load(std::memory_order_acquire) == g) { }
                }
                if (tid == 4) {
                    uint32_t v = p->data[it & 7].load(std::memory_order_acquire);
                    if (v != (uint32_t)it) p->errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }, &sp, NT, ITERS);
        f0.sync(); f1.sync();
        double dt = now_ms() - t;
        printf("C: spin barrier %d iters x %d tiles: %.2f ms total, %.1f us/barrier, errors=%u\n",
               ITERS, NT, dt, dt * 1000.0 / ITERS, sp.errors.load());
    }
    printf("done\n");
    return 0;
}
