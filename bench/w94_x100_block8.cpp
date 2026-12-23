// wave 94 (2026-12-23): X100 IME1 vmadot 4x4x8 int8 GEMM kernel with
// per-block (BK) scales for both A and B.
//
// Follows wave 93 (bench/w93_x100_int8.cpp): Q4_0-dequant weights re-quantized
// to int8; global per-column scale gave 149.6 GFLOPS single core (2.30x the
// vendor ime1 M4 kernel) but 0.8-0.9 pct weight rel error and a global row
// scale for activations.  This probe keeps the same M=8,N=8 int8 tile but
// stores one f32 scale per (row, BK-block) and per (col, BK-block); the int32
// vmadot loop runs over BK/16 k16 chunks, then the block result is converted
// and added into f32 accumulators with sa[r,blk]*sb[c,blk].
//
// Layout per 8x8 tile: for each block blk:
//   (BK/16) x 128 B int8 chunks (same [g0 k0-7][g0 k8-15][g1 k0-7][g1 k8-15])
//   then 32 B = 8 f32 scales (rows or cols of the tile).
// Block size = BK*8 + 32 B.
//
// Build (on K3):
//   g++ -O2 -fno-tree-vectorize -march=rv64gcv_zfh_xsmtvdotii \
//       w94_x100_block8.cpp -pthread -o w94_x100_block8
// Modes: verify [N K] | bench <N> <K> <BK[,BK..]> | sustain <secs> <N> <K> <BK> [nthr]
//
// Measurements (K3, 2026-12-23, M=16, iters=50, independent process per arm,
// warm, load 2.0-2.2): verify kernel-vs-scalar block-dequant rel 3.6e-8..1.8e-7
// at N=16 K=1024/3072, BK=32..K.
// Single-core GFLOPS:
//   1024x3072  BK64/128/256/1024 = 95.7 / 109.7 / 121.5 / 128.2  (w93 global 148.3)
//   2048x1024  BK64/128/256/1024 = 103.5 / 127.9 / 146.1 / 167.8 (w93 global 176.1)
//   3072x1024  BK64/128/256/1024 = 103.7 / 124.2 / 141.4 / 149.4 (w93 global 154.5)
//   4096x1024  BK64/128/256/1024 = 101.0 / 119.0 / 132.9 / 133.7 (w93 global 133.0)
//   6144x1024  BK64/128/256/1024 =  95.2 / 108.5 / 118.9 / 120.1 (w93 global 116.4)
// 8-thread aggregate GFLOPS:
//   1024x3072  BK64/128/256/1024 = 376.0 / 400.7 / 429.8 / 444.2 (w93 global 406.5)
//   2048x1024  637.3 / 691.8 / 749.8 / 803.6 (w93 global 740.3)
//   3072x1024  656.6 / 722.4 / 771.6 / 781.7 (w93 global 760.9)
//   4096x1024  644.8 / 717.8 / 746.9 / 806.4 (w93 global 766.7)
//   6144x1024  627.1 / 682.5 / 717.5 / 721.7 (w93 global 747.7)
// sustain 7 threads (pinned 0-6), 6144x1024: BK128 636.7 GFLOPS (91.0/core),
//   BK256 671.8 (96.0/core); w93 global 688.7 (98.4/core).
// Note BK=K (one block) beats w93's global kernel because the f32 accumulator
// stays in registers (no 64-float tmp store/reload per tile).
// Accuracy on real Qwen3-0.6B Q4_0-dequant weights + real activations (see
// /work/mahiru/tl-campaign/work/w94/w94_acc.py, w94_multi.py): layer-0
// per-GEMM rel vs exact W4 f32: engine A_i8_32k+W4 3.1-8.8e-3, BK64 4.8-12.5e-3,
// BK128 5.8-15.1e-3, BK256 7.3-17.8e-3, global 1.16-3.0e-2; layer-0 MLP
// end-to-end rel 1.12e-2 (engine) / 1.71e-2 (BK64) / 1.93e-2 (BK128) /
// 2.26e-2 (BK256) / 3.51e-2 (global).  Full 28-layer numpy forward, 3 prompts
// x 128-token prefill + 16 greedy ids: logits rel mean 2.5e-2 (engine A_i8_32k),
// 4.3e-2 (BK64), 6.0e-2 (BK128), 5.9e-2 (BK256), 1.40e-1 (global); 48/48 greedy
// ids identical for every scheme (numpy ref argmax matches the engine's 6551
// on the benchmark prompt; numpy ref vs engine logits rel 4.9e-2).
//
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
#include <string>

static inline double now_ms(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec*1e-6; }
static uint32_t rng = 12345;
static float frand(){ rng = rng*1664525u + 1013904223u; return ((int)(rng>>8) - 8388608) / 8388608.0f; }
static inline uint16_t f32_to_f16(float f){ _Float16 h=(_Float16)f; uint16_t u; memcpy(&u,&h,2); return u; }
static inline float f16_to_f32(uint16_t u){ _Float16 h; memcpy(&h,&u,2); return (float)h; }

static const int32_t kIxS01[8] __attribute__((aligned(64))) = {0,0,0,0,1,1,1,1};
static const int32_t kIxS23[8] __attribute__((aligned(64))) = {2,2,2,2,3,3,3,3};
static const int32_t kIxS45[8] __attribute__((aligned(64))) = {4,4,4,4,5,5,5,5};
static const int32_t kIxS67[8] __attribute__((aligned(64))) = {6,6,6,6,7,7,7,7};
static const int32_t kIxB0[8] __attribute__((aligned(64))) = {0,1,2,3,0,1,2,3};
static const int32_t kIxB1[8] __attribute__((aligned(64))) = {4,5,6,7,4,5,6,7};

// a, b point at the first int8 chunk of block 0 of one 8x8 tile.
// k16b = BK/16, nb = K/BK.  C is 8x8 row-major f32 with stride ldc.
extern "C" __attribute__((noinline)) void x100_gemm_m8n8_i8_blk(const int8_t* a, const int8_t* b,
        float* C, int ldc, int k16b, int nb) {
    float tmp[64] __attribute__((aligned(64)));
    __asm__ volatile(
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v10, (%[ix0])\n\t"
        "vle32.v v11, (%[ix1])\n\t"
        "vle32.v v12, (%[ix2])\n\t"
        "vle32.v v13, (%[ix3])\n\t"
        "vle32.v v14, (%[ix4])\n\t"
        "vle32.v v15, (%[ix5])\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v24, v24, v24\n\t"
        "addi t3, %[nb], 0\n\t"
        "BLOOP%=:\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "addi t1, %[k16b], 0\n\t"
        "KLOOP%=:\n\t"
        "vsetvli t0, zero, e8, m2\n\t"
        "vle8.v v2, (%[bp])\n\t"
        "addi t2, %[bp], 64\n\t"
        "vle8.v v4, (t2)\n\t"
        "addi %[bp], %[bp], 128\n\t"
        "vle8.v v6, (%[ap])\n\t"
        "addi t2, %[ap], 64\n\t"
        "vle8.v v8, (t2)\n\t"
        "addi %[ap], %[ap], 128\n\t"
        "vsetvli t0, zero, e8, m1\n\t"
        "vmadot v16, v6, v2\n\t"
        "vmadot v18, v6, v4\n\t"
        "vmadot v20, v8, v2\n\t"
        "vmadot v22, v8, v4\n\t"
        "vmadot v16, v7, v3\n\t"
        "vmadot v18, v7, v5\n\t"
        "vmadot v20, v9, v3\n\t"
        "vmadot v22, v9, v5\n\t"
        "addi t1, t1, -1\n\t"
        "bnez t1, KLOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v0, (%[ap])\n\t"
        "vrgather.vv v2, v0, v10\n\t"
        "vrgather.vv v3, v0, v11\n\t"
        "vrgather.vv v4, v0, v12\n\t"
        "vrgather.vv v5, v0, v13\n\t"
        "vle32.v v0, (%[bp])\n\t"
        "vrgather.vv v6, v0, v14\n\t"
        "vrgather.vv v7, v0, v15\n\t"
        "addi %[ap], %[ap], 32\n\t"
        "addi %[bp], %[bp], 32\n\t"
        "vfcvt.f.x.v v16, v16\n\t"
        "vfcvt.f.x.v v17, v17\n\t"
        "vfcvt.f.x.v v18, v18\n\t"
        "vfcvt.f.x.v v19, v19\n\t"
        "vfcvt.f.x.v v20, v20\n\t"
        "vfcvt.f.x.v v21, v21\n\t"
        "vfcvt.f.x.v v22, v22\n\t"
        "vfcvt.f.x.v v23, v23\n\t"
        "vfmul.vv v16, v16, v2\n\t"
        "vfmul.vv v17, v17, v3\n\t"
        "vfmul.vv v18, v18, v2\n\t"
        "vfmul.vv v19, v19, v3\n\t"
        "vfmul.vv v20, v20, v4\n\t"
        "vfmul.vv v21, v21, v5\n\t"
        "vfmul.vv v22, v22, v4\n\t"
        "vfmul.vv v23, v23, v5\n\t"
        "vfmul.vv v16, v16, v6\n\t"
        "vfmul.vv v17, v17, v6\n\t"
        "vfmul.vv v18, v18, v7\n\t"
        "vfmul.vv v19, v19, v7\n\t"
        "vfmul.vv v20, v20, v6\n\t"
        "vfmul.vv v21, v21, v6\n\t"
        "vfmul.vv v22, v22, v7\n\t"
        "vfmul.vv v23, v23, v7\n\t"
        "vfadd.vv v24, v24, v16\n\t"
        "vfadd.vv v25, v25, v17\n\t"
        "vfadd.vv v26, v26, v18\n\t"
        "vfadd.vv v27, v27, v19\n\t"
        "vfadd.vv v28, v28, v20\n\t"
        "vfadd.vv v29, v29, v21\n\t"
        "vfadd.vv v30, v30, v22\n\t"
        "vfadd.vv v31, v31, v23\n\t"
        "addi t3, t3, -1\n\t"
        "bnez t3, BLOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vse32.v v24, (%[tmp])\n\t"
        "addi t2, %[tmp], 32\n\t"
        "vse32.v v25, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v26, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v27, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v28, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v29, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v30, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v31, (t2)\n\t"
        : [ap] "+r"(a), [bp] "+r"(b)
        : [k16b] "r"(k16b), [nb] "r"(nb), [tmp] "r"(tmp),
          [ix0] "r"(kIxS01), [ix1] "r"(kIxS23), [ix2] "r"(kIxS45), [ix3] "r"(kIxS67),
          [ix4] "r"(kIxB0), [ix5] "r"(kIxB1)
        : "t0", "t1", "t2", "t3", "cc", "memory");
    for (int r = 0; r < 8; r++) {
        int rg = r >> 2, rr = r & 3;
        int ro = (rr >> 1) * 8 + (rr & 1) * 4;
        for (int c = 0; c < 8; c++) {
            int cg = c >> 2, cc = c & 3;
            C[r * ldc + c] = tmp[(rg * 2 + cg) * 16 + ro + cc];
        }
    }
}

// ---- reference helpers -------------------------------------------------
static void quantize_W_q4(const float* W, int N, int K, std::vector<int8_t>& Q, std::vector<uint16_t>& D) {
    int kb_n = K / 32;
    Q.assign((size_t)N * kb_n * 32, 0); D.assign((size_t)N * kb_n, 0);
    for (int n = 0; n < N; n++) for (int kb = 0; kb < kb_n; kb++) {
        const float* w = W + (size_t)n * K + kb * 32;
        float mx = 0; for (int k = 0; k < 32; k++) if (fabsf(w[k]) > mx) mx = fabsf(w[k]);
        float d = mx > 1e-8f ? mx / 8.0f : 1e-4f;
        uint16_t h = f32_to_f16(d); float du = f16_to_f32(h);
        D[(size_t)n * kb_n + kb] = h;
        int8_t* q = Q.data() + ((size_t)n * kb_n + kb) * 32;
        for (int k = 0; k < 32; k++) { int v = (int)lrintf(w[k] / du); if (v > 7) v = 7; if (v < -8) v = -8; q[k] = (int8_t)v; }
    }
}
static void dequant_W4(const int8_t* Q, const uint16_t* D, int N, int K, std::vector<float>& W4) {
    int kb_n = K / 32; W4.resize((size_t)N * K);
    for (int n = 0; n < N; n++) for (int kb = 0; kb < kb_n; kb++) {
        float d = f16_to_f32(D[(size_t)n * kb_n + kb]);
        const int8_t* q = Q + ((size_t)n * kb_n + kb) * 32;
        for (int k = 0; k < 32; k++) W4[(size_t)n * K + kb * 32 + k] = (float)q[k] * d;
    }
}

// A8 block layout: tiles of 8 rows; per (tile, block): k16b*128 B data then 32 B f32 scales.
static void build_A8_blk(const float* A, int rows, int K, int BK, std::vector<int8_t>& A8, std::vector<float>& sa) {
    int nt = rows / 8, k16b = BK / 16, nb = K / BK;
    size_t blk_bytes = (size_t)k16b * 128 + 32;
    A8.assign((size_t)nt * nb * blk_bytes, 0);
    sa.assign((size_t)rows * nb, 0.f);
    for (int t = 0; t < nt; t++) {
        for (int blk = 0; blk < nb; blk++) {
            uint8_t* base = (uint8_t*)A8.data() + ((size_t)t * nb + blk) * blk_bytes;
            float* sc = (float*)(base + (size_t)k16b * 128);
            for (int r = 0; r < 8; r++) {
                const float* x = A + (size_t)(t * 8 + r) * K + (size_t)blk * BK;
                float mx = 0; for (int k = 0; k < BK; k++) if (fabsf(x[k]) > mx) mx = fabsf(x[k]);
                float d = mx > 1e-8f ? mx / 127.0f : 1e-8f;
                sa[(size_t)(t * 8 + r) * nb + blk] = d;
                sc[r] = d;
            }
            for (int c = 0; c < k16b; c++)
                for (int rg = 0; rg < 2; rg++) for (int kh = 0; kh < 2; kh++) for (int rl = 0; rl < 4; rl++) for (int j = 0; j < 8; j++) {
                    int row = t * 8 + rg * 4 + rl;
                    int k = (blk * k16b + c) * 16 + kh * 8 + j;
                    float v = A[(size_t)row * K + k] / sa[(size_t)row * nb + blk];
                    int qi = (int)lrintf(v); if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                    base[(size_t)c * 128 + (rg * 2 + kh) * 32 + rl * 8 + j] = (uint8_t)(int8_t)qi;
                }
        }
    }
}
static void build_B8_blk(const float* W, int N, int K, int BK, std::vector<int8_t>& B8, std::vector<float>& sb) {
    int ntl = N / 8, k16b = BK / 16, nb = K / BK;
    size_t blk_bytes = (size_t)k16b * 128 + 32;
    B8.assign((size_t)ntl * nb * blk_bytes, 0);
    sb.assign((size_t)N * nb, 0.f);
    for (int t = 0; t < ntl; t++) {
        for (int blk = 0; blk < nb; blk++) {
            uint8_t* base = (uint8_t*)B8.data() + ((size_t)t * nb + blk) * blk_bytes;
            float* sc = (float*)(base + (size_t)k16b * 128);
            for (int n = 0; n < 8; n++) {
                const float* w = W + (size_t)(t * 8 + n) * K + (size_t)blk * BK;
                float mx = 0; for (int k = 0; k < BK; k++) if (fabsf(w[k]) > mx) mx = fabsf(w[k]);
                float d = mx > 1e-8f ? mx / 127.0f : 1e-8f;
                sb[(size_t)(t * 8 + n) * nb + blk] = d;
                sc[n] = d;
            }
            for (int c = 0; c < k16b; c++)
                for (int cg = 0; cg < 2; cg++) for (int kh = 0; kh < 2; kh++) for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) {
                    int col = t * 8 + cg * 4 + i;
                    int k = (blk * k16b + c) * 16 + kh * 8 + j;
                    float v = W[(size_t)col * K + k] / sb[(size_t)col * nb + blk];
                    int qi = (int)lrintf(v); if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                    base[(size_t)c * 128 + (cg * 2 + kh) * 32 + i * 8 + j] = (uint8_t)(int8_t)qi;
                }
        }
    }
}
static inline float get_scale(const float* s, int idx, int nb) { return s[(size_t)idx * nb + 0]; } // placeholder
static inline int get_Aq_blk(const std::vector<int8_t>& A8, int K, int BK, int r, int k) {
    int k16b = BK / 16, nb = K / BK, t = r / 8, rr = r % 8, rg = rr / 4, rl = rr % 4;
    int blk = k / BK, c = (k % BK) / 16, kh = (k % 16) / 8, j = k % 8;
    size_t blk_bytes = (size_t)k16b * 128 + 32;
    size_t base = ((size_t)t * nb + blk) * blk_bytes;
    return (int)A8[base + (size_t)c * 128 + (rg * 2 + kh) * 32 + rl * 8 + j];
}
static inline int get_Bq_blk(const std::vector<int8_t>& B8, int K, int BK, int n, int k) {
    int k16b = BK / 16, nb = K / BK, t = n / 8, nn = n % 8, cg = nn / 4, i = nn % 4;
    int blk = k / BK, c = (k % BK) / 16, kh = (k % 16) / 8, j = k % 8;
    size_t blk_bytes = (size_t)k16b * 128 + 32;
    size_t base = ((size_t)t * nb + blk) * blk_bytes;
    return (int)B8[base + (size_t)c * 128 + (cg * 2 + kh) * 32 + i * 8 + j];
}

struct CtxB {
    const int8_t* A8; const int8_t* B8; int N, K, BK, k16b, nb;
};
static void run_work_blk(const CtxB& c, float* C, int iters) {
    int ntl = c.N / 8;
    size_t blk_bytes = (size_t)c.k16b * 128 + 32;
    for (int it = 0; it < iters; it++)
        for (int nt = 0; nt < ntl; nt++)
            for (int rg = 0; rg < 2; rg++) {
                const int8_t* a = c.A8 + (size_t)rg * c.nb * blk_bytes;
                const int8_t* b = c.B8 + (size_t)nt * c.nb * blk_bytes;
                x100_gemm_m8n8_i8_blk(a, b, C + (size_t)(rg * 8) * c.N + nt * 8, c.N, c.k16b, c.nb);
            }
}
struct TArg { const CtxB* c; int iters; float* C; double ms; };
static void* bthread(void* p) {
    TArg* a = (TArg*)p; double t0 = now_ms();
    run_work_blk(*a->c, a->C, a->iters); a->ms = now_ms() - t0; return nullptr;
}
struct SArg { const CtxB* c; int tid; float* C; std::atomic<int>* stop; double done_ms; int rounds; };
static void* sthread(void* p) {
    SArg* a = (SArg*)p;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid & 7, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    double t0 = now_ms(); int rounds = 0;
    while (!a->stop->load(std::memory_order_relaxed)) { run_work_blk(*a->c, a->C, 1); rounds++; }
    a->done_ms = now_ms() - t0; a->rounds = rounds; return nullptr;
}

static std::vector<int> parse_bks(const char* s, int K) {
    std::vector<int> v; const char* p = s;
    while (*p) {
        char* e; long b = strtol(p, &e, 10);
        if (e == p) break;
        if (b > 0 && K % b == 0 && b % 16 == 0) v.push_back((int)b);
        p = (*e == ',') ? e + 1 : e;
    }
    return v;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "verify";
    if (!strcmp(mode, "verify")) {
        int N = argc > 2 ? atoi(argv[2]) : 16;
        int K = argc > 3 ? atoi(argv[3]) : 1024;
        if (N % 16 || K % 32) { printf("bad N/K\n"); return 1; }
        // synthetic W with per-32k magnitude variation, like real Q4_0 scales
        std::vector<float> W((size_t)N * K);
        for (size_t i = 0; i < W.size(); i++) W[i] = frand();
        for (int n = 0; n < N; n++) for (int kb = 0; kb < K / 32; kb++) {
            float fac = 0.6f + 1.4f * (float)(((n * 5 + kb * 3) % 11) / 10.0f);
            for (int k = 0; k < 32; k++) W[(size_t)n * K + kb * 32 + k] *= fac; }
        std::vector<int8_t> Q; std::vector<uint16_t> D;
        quantize_W_q4(W.data(), N, K, Q, D);
        std::vector<float> W4; dequant_W4(Q.data(), D.data(), N, K, W4);
        std::vector<float> A((size_t)8 * K); for (size_t i = 0; i < A.size(); i++) A[i] = frand();
        // double exact GEMM A(f32) x W4
        std::vector<double> E((size_t)8 * N, 0.0), En((size_t)8 * N, 0.0);
        for (int r = 0; r < 8; r++) for (int n = 0; n < N; n++) {
            double s = 0; for (int k = 0; k < K; k++) s += (double)A[(size_t)r * K + k] * (double)W4[(size_t)n * K + k];
            E[(size_t)r * N + n] = s;
        }
        std::vector<int> bks = argc > 4 ? parse_bks(argv[4], K) : std::vector<int>{32, 64, 128, 256, K};
        for (int BK : bks) {
            if (BK % 16 || K % BK) continue;
            int k16b = BK / 16, nb = K / BK;
            std::vector<int8_t> A8, B8; std::vector<float> sa, sb;
            build_A8_blk(A.data(), 8, K, BK, A8, sa);
            build_B8_blk(W4.data(), N, K, BK, B8, sb);
            std::vector<float> C((size_t)8 * N, 0.f);
            size_t blk_bytes = (size_t)k16b * 128 + 32;
            for (int nt = 0; nt < N / 8; nt++)
                x100_gemm_m8n8_i8_blk(A8.data(), B8.data() + (size_t)nt * nb * blk_bytes,
                                      C.data() + nt * 8, N, k16b, nb);
            // dequantized-quantized reference (scalar, double) and error vs E
            double numd = 0, dend = 0, numerr = 0, denE = 0, maxd = 0;
            for (int r = 0; r < 8; r++) for (int n = 0; n < N; n++) {
                double s = 0;
                for (int blk = 0; blk < nb; blk++) {
                    long acc = 0;
                    for (int k = blk * BK; k < (blk + 1) * BK; k++)
                        acc += (long)get_Aq_blk(A8, K, BK, r, k) * (long)get_Bq_blk(B8, K, BK, n, k);
                    s += (double)acc * (double)sa[(size_t)r * nb + blk] * (double)sb[(size_t)n * nb + blk];
                }
                double d = (double)C[(size_t)r * N + n] - s;
                if (fabs(d) > maxd) maxd = fabs(d);
                numd += d * d; dend += s * s;
                double e = (double)C[(size_t)r * N + n] - E[(size_t)r * N + n];
                numerr += e * e; denE += E[(size_t)r * N + n] * E[(size_t)r * N + n];
            }
            printf("verify N=%d K=%d BK=%4d  kernel-vs-deq maxabs=%.3g rel=%.3e | vs exact(A f32 x W4) rel=%.4e\n",
                   N, K, BK, maxd, sqrt(numd / (dend + 1e-30)), sqrt(numerr / denE));
        }
        return 0;
    }
    // bench / sustain on synthetic int8 data with per-block scales
    if (!strcmp(mode, "bench")) {
        int N = argc > 2 ? atoi(argv[2]) : 1024;
        int K = argc > 3 ? atoi(argv[3]) : 3072;
        std::vector<int> bks = argc > 4 ? parse_bks(argv[4], K) : std::vector<int>{64, 128, 256};
        for (int BK : bks) {
            int k16b = BK / 16, nb = K / BK;
            size_t blk_bytes = (size_t)k16b * 128 + 32;
            int rows = 16;
            std::vector<int8_t> A8((size_t)(rows / 8) * nb * blk_bytes);
            std::vector<int8_t> B8((size_t)(N / 8) * nb * blk_bytes);
            for (size_t i = 0; i < A8.size(); i++) { rng = rng * 1664525u + 1013904223u; A8[i] = (int8_t)((int)((rng >> 8) % 255) - 127); }
            for (size_t i = 0; i < B8.size(); i++) { rng = rng * 1664525u + 1013904223u; B8[i] = (int8_t)((int)((rng >> 8) % 255) - 127); }
            for (int t = 0; t < rows / 8; t++) for (int blk = 0; blk < nb; blk++) {
                float* s = (float*)(A8.data() + ((size_t)t * nb + blk) * blk_bytes + (size_t)k16b * 128);
                for (int r = 0; r < 8; r++) s[r] = 0.002f + 0.001f * ((r + blk) % 5);
            }
            for (int t = 0; t < N / 8; t++) for (int blk = 0; blk < nb; blk++) {
                float* s = (float*)(B8.data() + ((size_t)t * nb + blk) * blk_bytes + (size_t)k16b * 128);
                for (int r = 0; r < 8; r++) s[r] = 0.004f + 0.0002f * ((r + blk) % 7);
            }
            CtxB ctx{A8.data(), B8.data(), N, K, BK, k16b, nb};
            for (int nth : {1, 8}) {
                pthread_t th[8]; TArg args[8]; std::vector<float*> Cs(8, nullptr);
                int iters = 50;
                for (int t = 0; t < nth; t++) { Cs[t] = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float)); args[t] = {&ctx, iters, Cs[t], 0}; pthread_create(&th[t], nullptr, bthread, &args[t]); }
                double mx = 0; for (int t = 0; t < nth; t++) { pthread_join(th[t], nullptr); if (args[t].ms > mx) mx = args[t].ms; }
                double gf = (double)nth * 16.0 * N * K * 2.0 * iters / (mx * 1e6);
                printf("bench blk N=%d K=%d BK=%d M=16 thr=%d iters=%d %.2f ms  %.1f GFLOPS total  %.1f GFLOPS/core\n",
                       N, K, BK, nth, iters, mx, gf, gf / nth);
                for (int t = 0; t < nth; t++) free(Cs[t]);
            }
        }
        return 0;
    }
    if (!strcmp(mode, "sustain")) {
        double secs = argc > 2 ? atof(argv[2]) : 4.0;
        int N = argc > 3 ? atoi(argv[3]) : 6144;
        int K = argc > 4 ? atoi(argv[4]) : 1024;
        int BK = argc > 5 ? atoi(argv[5]) : 128;
        int nth = argc > 6 ? atoi(argv[6]) : 7;
        int k16b = BK / 16, nb = K / BK;
        size_t blk_bytes = (size_t)k16b * 128 + 32;
        int rows = 16;
        std::vector<int8_t> A8((size_t)(rows / 8) * nb * blk_bytes);
        std::vector<int8_t> B8((size_t)(N / 8) * nb * blk_bytes);
        for (size_t i = 0; i < A8.size(); i++) { rng = rng * 1664525u + 1013904223u; A8[i] = (int8_t)((int)((rng >> 8) % 255) - 127); }
        for (size_t i = 0; i < B8.size(); i++) { rng = rng * 1664525u + 1013904223u; B8[i] = (int8_t)((int)((rng >> 8) % 255) - 127); }
        for (int t = 0; t < rows / 8; t++) for (int blk = 0; blk < nb; blk++) {
            float* s = (float*)(A8.data() + ((size_t)t * nb + blk) * blk_bytes + (size_t)k16b * 128);
            for (int r = 0; r < 8; r++) s[r] = 0.002f + 0.001f * ((r + blk) % 5);
        }
        for (int t = 0; t < N / 8; t++) for (int blk = 0; blk < nb; blk++) {
            float* s = (float*)(B8.data() + ((size_t)t * nb + blk) * blk_bytes + (size_t)k16b * 128);
            for (int r = 0; r < 8; r++) s[r] = 0.004f + 0.0002f * ((r + blk) % 7);
        }
        CtxB ctx{A8.data(), B8.data(), N, K, BK, k16b, nb};
        pthread_t th[8]; SArg args[8]; std::vector<float*> Cs(8, nullptr); std::atomic<int> stop(0);
        double t0 = now_ms();
        for (int t = 0; t < nth; t++) { Cs[t] = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float)); args[t] = {&ctx, t, Cs[t], &stop, 0, 0}; pthread_create(&th[t], nullptr, sthread, &args[t]); }
        while (now_ms() - t0 < secs * 1000.0) { timespec ts{0, 50000000}; nanosleep(&ts, nullptr); }
        stop.store(1, std::memory_order_relaxed);
        double tms = 0, mac = 0;
        for (int t = 0; t < nth; t++) { pthread_join(th[t], nullptr); mac += (double)args[t].rounds * 16.0 * N * K; if (args[t].done_ms > tms) tms = args[t].done_ms; }
        double gf = mac * 2.0 / (tms * 1e6);
        printf("sustain blk N=%d K=%d BK=%d thr=%d %.1f ms  %.1f GFLOPS total  %.1f GFLOPS/core\n",
               N, K, BK, nth, tms, gf, gf / nth);
        for (int t = 0; t < nth; t++) free(Cs[t]);
        return 0;
    }
    printf("unknown mode\n"); return 1;
}
