// wave 110: build_B8_q4 (compiled-from-scalar) vs explicit RVV build_B8_q4_v.
// Byte-compare the int8 weight blob on synthetic Q4_0 blobs (several shapes
// and edge modes), then time both single-threaded.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <vector>
#include "riscv/x100_ffn.h"
using namespace x100ffn;

static uint32_t rs = 0x12345678u;
static uint32_t xr() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static void gen_q4(uint8_t * buf, int N, int K, int mode) {
    const int kb32 = K / 32;
    const size_t src_tile = (size_t)kb32 * 576;
    memset(buf, 0, (size_t)(N / 32) * src_tile);
    for (int t = 0; t < N / 32; ++t) {
        uint8_t * tb = buf + (size_t)t * src_tile;
        for (int kb = 0; kb < kb32; ++kb) {
            uint8_t * bp = tb + (size_t)kb * 576;
            _Float16 * d = (_Float16 *)bp;
            for (int r = 0; r < 32; ++r) {
                float v;
                if (mode == 0) v = 0.001f + 0.05f * (float)(xr() % 1000) * 1e-3f;
                else if (mode == 1) v = (xr() & 1) ? 0.0005f * (1 + xr() % 7) : 0.2f * (1 + xr() % 5);
                else if (mode == 2) v = 0.0f;
                else if (mode == 3) v = 0.0001f * (1 + xr() % 5);
                else v = (r == 7 || r == 19) ? 0.0f : 0.002f * (1 + xr() % 50);
                d[r] = (_Float16)v;
            }
            uint8_t * qs = bp + 64;
            for (int i = 0; i < 512; ++i) {
                uint8_t b;
                if (mode == 2) b = 0x88;
                else if (mode == 3) { int x = xr() % 4; b = (x == 0) ? 0x00 : ((x == 1) ? 0xFF : ((x == 2) ? 0x0F : 0xF0)); }
                else b = (uint8_t)(xr() & 0xFF);
                qs[i] = b;
            }
        }
    }
}

static int check_shape(int N, int K, int mode) {
    const size_t inb = (size_t)(N / 32) * (K / 32) * 576;
    const size_t outb = (size_t)(N / 8) * (K / BK) * BLK_BYTES;
    std::vector<uint8_t> q4(inb), o1(outb), o2(outb);
    gen_q4(q4.data(), N, K, mode);
    build_B8_q4(q4.data(), N, K, (int8_t *)o1.data());
    build_B8_q4_v(q4.data(), N, K, (int8_t *)o2.data());
    int bad = 0; size_t first = 0; int f1 = 0, f2 = 0;
    for (size_t i = 0; i < outb; ++i)
        if (o1[i] != o2[i]) { if (!bad) { first = i; f1 = o1[i]; f2 = o2[i]; } bad++; }
    printf("shape %5dx%-5d mode %d: bytes=%zu mismatches=%d", N, K, mode, outb, bad);
    if (bad) printf(" first@%zu old=%d new=%d", first, f1, f2);
    printf("\n");
    return bad;
}

static void bench_shape(int N, int K) {
    const size_t inb = (size_t)(N / 32) * (K / 32) * 576;
    const size_t outb = (size_t)(N / 8) * (K / BK) * BLK_BYTES;
    std::vector<uint8_t> q4(inb), o(outb);
    gen_q4(q4.data(), N, K, 0);
    build_B8_q4(q4.data(), N, K, (int8_t *)o.data());
    build_B8_q4_v(q4.data(), N, K, (int8_t *)o.data());
    double t0[2], m0 = 1e30, m1 = 1e30;
    for (int r = 0; r < 3; ++r) {
        double ta = now_ms(); build_B8_q4(q4.data(), N, K, (int8_t *)o.data()); double dt = now_ms() - ta;
        if (dt < m0) m0 = dt;
        ta = now_ms(); build_B8_q4_v(q4.data(), N, K, (int8_t *)o.data()); dt = now_ms() - ta;
        if (dt < m1) m1 = dt;
    }
    (void)t0;
    printf("bench %5dx%-5d old %7.1f ms (%5.1f MB/s)  new %7.1f ms (%5.1f MB/s)  ratio %.2fx\n",
           N, K, m0, outb / m0 / 1e3, m1, outb / m1 / 1e3, m0 / m1);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        bench_shape(1024, 2048);
        bench_shape(3072, 1024);
        bench_shape(6144, 2048);
        bench_shape(12288, 4096);
        bench_shape(18944, 3584);
        return 0;
    }
    int fails = 0;
    int shapes[][2] = {{64, 256}, {256, 1024}, {512, 512}, {1024, 2048}, {3072, 1024}, {12288, 4096}};
    for (auto & s : shapes)
        for (int mode = 0; mode <= 4; ++mode) fails += check_shape(s[0], s[1], mode) ? 1 : 0;
    printf("PROBE %s (fails=%d)\n", fails ? "FAIL" : "OK", fails);
    return fails ? 1 : 0;
}
