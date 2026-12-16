#include <cstdio>
#include <vector>
#include <random>
#include <chrono>
#include "../riscv/argmax_rvv.h"
static int argmax_scalar(const float * v, int n) {
    int best = 0; float bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}
static double now_ms() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
int main() {
    const int VOCAB = 151936;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    int bad = 0;
    for (int t = 0; t < 8; t++) {
        std::vector<float> v(VOCAB);
        for (int i = 0; i < VOCAB; i++) v[i] = dist(rng);
        if (t == 7) v[12345] = 1e9f;          // unique max
        if (t == 6) { v[777] = 1e9f; v[70000] = 1e9f; }  // tie -> first
        if (t == 5) { for (auto & x : v) x = -1.0f; }    // all equal
        int a = argmax_scalar(v.data(), VOCAB), b = tlrv::argmax_f32(v.data(), VOCAB);
        if (a != b) { bad++; printf("MISMATCH trial %d scalar %d rvv %d\n", t, a, b); }
    }
    std::vector<float> v(VOCAB);
    for (int i = 0; i < VOCAB; i++) v[i] = dist(rng);
    v[424242 % VOCAB] = 1e9f;
    int a = argmax_scalar(v.data(), VOCAB), b = tlrv::argmax_f32(v.data(), VOCAB);
    if (a != b) bad++;
    double best_s = 1e9, best_v = 1e9;
    for (int r = 0; r < 20; r++) {
        double t = now_ms(); int x = argmax_scalar(v.data(), VOCAB); double ds = now_ms() - t;
        t = now_ms(); int y = tlrv::argmax_f32(v.data(), VOCAB); double dv = now_ms() - t;
        if (x != b || y != b) bad++;
        if (r > 2 && ds < best_s) best_s = ds;
        if (r > 2 && dv < best_v) best_v = dv;
    }
    printf("VOCAB %d bad=%d scalar %.3f ms rvv %.3f ms speedup %.1fx\n",
           VOCAB, bad, best_s, best_v, best_s / best_v);
    return bad ? 1 : 0;
}
