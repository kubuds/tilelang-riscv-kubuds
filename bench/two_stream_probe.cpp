// two_stream_probe.cpp - wave 18: can one process hold two 4-core spert streams?
// Result on K3 (spert 0.6.2 and 0.6.3): both valid, 2.00x on a CPU-bound tile.
// Usage: g++ -O2 -std=c++17 two_stream_probe.cpp -o two_stream_probe -lspert && ./two_stream_probe
// Probe: can one process hold two 4-core spert streams and run them in parallel?
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include "spert.hpp"

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static double bench_tile(spert::Stream &s, int reps) {
    double t0 = now_ms();
    auto f = s.launch(spert::Grid{4u}, [](spert::Context *ctx, int reps) {
        uint32_t pid = ctx->program_id(0);
        volatile float acc = 1.0f + pid;
        for (int i = 0; i < reps; i++) acc = acc * 1.0000001f + 1.0f;
        (void)acc;
    }, reps);
    f.sync();
    return now_ms() - t0;
}

int main() {
    auto info = spert::backend_info();
    printf("backend cores=%zu vlen=%zu shm=%zu\n", info.num_cores, info.vlen, (size_t)info.shared_mem_size);
    spert::StreamConfig c1; c1.n_cores = 4;
    spert::Stream s1(c1);
    printf("s1 n_cores=4: valid=%d cores=%u\n", (int)s1.valid(), s1.core_count());
    spert::StreamConfig c2; c2.n_cores = 4;
    spert::Stream s2(c2);
    printf("s2 n_cores=4: valid=%d cores=%u\n", (int)s2.valid(), s2.core_count());
    if (!(s1.valid() && s2.valid())) {
        spert::StreamConfig c3; c3.n_cores = 4; c3.core_ids = {4, 5, 6, 7};
        spert::Stream s3(c3);
        printf("s3 core_ids=4..7: valid=%d cores=%u\n", (int)s3.valid(), s3.core_count());
        return 0;
    }
    int reps = 30000000;
    double a = bench_tile(s1, reps);
    double b = bench_tile(s2, reps);
    printf("seq: s1 %.1f ms, s2 %.1f ms\n", a, b);
    double tp0 = now_ms();
    auto f1 = s1.launch(spert::Grid{4u}, [](spert::Context *ctx, int reps) {
        uint32_t pid = ctx->program_id(0); volatile float acc = 1.0f + pid;
        for (int i = 0; i < reps; i++) acc = acc * 1.0000001f + 1.0f; (void)acc;
    }, reps);
    auto f2 = s2.launch(spert::Grid{4u}, [](spert::Context *ctx, int reps) {
        uint32_t pid = ctx->program_id(0); volatile float acc = 2.0f + pid;
        for (int i = 0; i < reps; i++) acc = acc * 1.0000001f + 1.0f; (void)acc;
    }, reps);
    f1.sync(); f2.sync();
    double tp = now_ms() - tp0;
    printf("parallel: both %.1f ms (serial sum %.1f) speedup=%.2fx\n", tp, a + b, (a + b) / tp);
    return 0;
}
