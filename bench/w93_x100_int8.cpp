// wave 93 (2026-12-23): X100 IME1 vmadot 4x4x8 int8-weight Q4-repr prefill
// GEMM kernel probe.  Weights: Q4_0 dequant values re-quantized to int8 with
// one global scale per output column (requant of Q4 deq: 0.8-0.9 pct rel on real
// 0.6B weights); activations: int8 with one global scale per row.  No per-32k scale phase
// in the inner loop; int32 accumulates over all K and the epilogue applies
// sa[r]*sb[c] once per 8x8 tile.  B is 1.0 B/weight (vs 0.5625 packed Q4).
// Build (on K3):
//   g++ -O2 -fno-tree-vectorize -march=rv64gcv_zfh_xsmtvdotii w93_x100_int8.cpp \
//     -L/work/mahiru/src/llama.cpp/build/bin -lggml-spacemit -lggml-cpu \
//     -lggml-base -lggml -pthread -Wl,-rpath,/work/mahiru/src/llama.cpp/build/bin \
//     -o w93_x100_int8
// Modes: verify [N K] | bench [N K] | sustain <secs> <N> <K> [nthr]
// Measurements (K3, 2026-12-23, M=16, warm, independent processes):
//   verify N=16/64 K=1024/3072: ours-vs-exact rel 3.6e-8; vs f32 original
//   vendor 8.01e-2 / 6.67e-2, ours 7.93e-2 / 6.70e-2; ours-vs-vendor 8.3e-3 / 7.6e-3.
//   Single core GFLOPS (iters=50): 1024x3072 149.6 (vendor 65.1, 2.30x),
//   6144x1024 116.9 (64.4, 1.82x), 4096x1024 134.8 (64.8, 2.08x),
//   8192x4096 101.5 (63.9, 1.59x).
//   8-thread aggregate: 1024x3072 417.9 (vendor 429.1), 6144x1024 749.0 (447.2),
//   4096x1024 756.4 (453.8), 8192x4096 319.1 (355.6); sustain 4096x1024 778.9
//   (97.4/core), 7 threads 6144x1024 688.7 (98.4/core).
//   Coexistence: A100 attention probe tm_v91 1024 3.148/3.184 -> 3.136/3.177
//   ms/layer with 7 X100 threads at 688.7 GFLOPS; qwen06 N=1024 prefill 525.0 ms
//   solo vs 525.0 ms with 7 threads at 686.3 GFLOPS (no interference measured).
//   Accuracy caveat: real Q4-deq -> int8-global rel 7.7-9.0e-3 (Qwen3-0.6B blk.0);
//   A global-row vs per-32k-block synthetic outlier 1.6-3.1 pct, real token-embedding
//   proxy 0.8 pct (max/rms 3.07).  Needs real-activation + greedy-id validation
//   before any engine integration; per-128k block scales are the suggested middle path.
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

namespace spacemit_kernels { namespace ime1 {
size_t gemm_kernel_i8i4(size_t blk_len, const uint8_t* qa, const uint8_t* qb,
                        const uint8_t* qb_zp, float* c, size_t count_m,
                        size_t count_n, size_t k_blks, size_t ldc);
void quantize_a_4row_i8(size_t blk_len, const float* a, size_t count_k, uint8_t* qa);
} }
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

// A: 8 rows x K int8, layout per k16: [RG0 k0-7][RG0 k8-15][RG1 k0-7][RG1 k8-15]
// B: 8 cols x K int8, layout per k16: [CG0 k0-7][CG0 k8-15][CG1 k0-7][CG1 k8-15]
// sa[8], sb[8]: global per-row / per-column scales.  C: 8x8 row-major, stride ldc.
extern "C" __attribute__((noinline)) void x100_gemm_m8n8_i8(const int8_t* a, const int8_t* b,
        const float* sa, const float* sb, float* C, int ldc, int k16) {
    float tmp[64] __attribute__((aligned(64)));
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "addi t1, %[k16], 0\n\t"
        "LOOP%=:\n\t"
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
        "bnez t1, LOOP%=\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v0, (%[sa])\n\t"
        "vle32.v v1, (%[sb])\n\t"
        "vle32.v v10, (%[ix0])\n\t"
        "vle32.v v11, (%[ix1])\n\t"
        "vle32.v v12, (%[ix2])\n\t"
        "vle32.v v13, (%[ix3])\n\t"
        "vle32.v v14, (%[ix4])\n\t"
        "vle32.v v15, (%[ix5])\n\t"
        "vrgather.vv v24, v0, v10\n\t"
        "vrgather.vv v25, v0, v11\n\t"
        "vrgather.vv v26, v0, v12\n\t"
        "vrgather.vv v27, v0, v13\n\t"
        "vrgather.vv v28, v1, v14\n\t"
        "vrgather.vv v29, v1, v15\n\t"
        "vfcvt.f.x.v v16, v16\n\t"
        "vfcvt.f.x.v v17, v17\n\t"
        "vfcvt.f.x.v v18, v18\n\t"
        "vfcvt.f.x.v v19, v19\n\t"
        "vfcvt.f.x.v v20, v20\n\t"
        "vfcvt.f.x.v v21, v21\n\t"
        "vfcvt.f.x.v v22, v22\n\t"
        "vfcvt.f.x.v v23, v23\n\t"
        "vfmul.vv v16, v16, v24\n\t"
        "vfmul.vv v17, v17, v25\n\t"
        "vfmul.vv v18, v18, v24\n\t"
        "vfmul.vv v19, v19, v25\n\t"
        "vfmul.vv v20, v20, v26\n\t"
        "vfmul.vv v21, v21, v27\n\t"
        "vfmul.vv v22, v22, v26\n\t"
        "vfmul.vv v23, v23, v27\n\t"
        "vfmul.vv v16, v16, v28\n\t"
        "vfmul.vv v17, v17, v28\n\t"
        "vfmul.vv v18, v18, v29\n\t"
        "vfmul.vv v19, v19, v29\n\t"
        "vfmul.vv v20, v20, v28\n\t"
        "vfmul.vv v21, v21, v28\n\t"
        "vfmul.vv v22, v22, v29\n\t"
        "vfmul.vv v23, v23, v29\n\t"
        "vse32.v v16, (%[tmp])\n\t"
        "addi t2, %[tmp], 32\n\t"
        "vse32.v v17, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v18, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v19, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v20, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v21, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v22, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vse32.v v23, (t2)\n\t"
        : [ap] "+r"(a), [bp] "+r"(b)
        : [sa] "r"(sa), [sb] "r"(sb), [tmp] "r"(tmp), [k16] "r"(k16),
          [ix0] "r"(kIxS01), [ix1] "r"(kIxS23), [ix2] "r"(kIxS45), [ix3] "r"(kIxS67),
          [ix4] "r"(kIxB0), [ix5] "r"(kIxB1)
        : "t0", "t1", "t2", "cc", "memory");
    for (int r = 0; r < 8; r++) {
        int rg = r >> 2, rr = r & 3;
        int ro = (rr >> 1) * 8 + (rr & 1) * 4;
        for (int c = 0; c < 8; c++) {
            int cg = c >> 2, cc = c & 3;
            C[r * ldc + c] = tmp[(rg * 2 + cg) * 16 + ro + cc];
        }
    }
}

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
static void build_Bv(const int8_t* Q, const uint16_t* D, int N, int K, std::vector<uint8_t>& B) {
    int kb_n = K / 32;
    B.assign((size_t)(N / 16) * kb_n * 288, 0);
    for (int n0 = 0; n0 < N / 16; n0++) for (int kb = 0; kb < kb_n; kb++) {
        uint8_t* blk = B.data() + ((size_t)n0 * kb_n + kb) * 288;
        uint16_t* d16 = (uint16_t*)blk; uint8_t* qs = blk + 32;
        for (int i = 0; i < 16; i++) {
            int n = n0 * 16 + i; d16[i] = D[(size_t)n * kb_n + kb];
            const int8_t* q = Q + ((size_t)n * kb_n + kb) * 32;
            uint8_t nib[32]; for (int k = 0; k < 32; k++) nib[k] = (uint8_t)(q[k] + 8);
            for (int j = 0; j < 8; j++) {
                qs[i * 8 + j] = (uint8_t)((nib[j] & 0xF) | ((nib[j + 8] & 0xF) << 4));
                qs[128 + i * 8 + j] = (uint8_t)((nib[16 + j] & 0xF) | ((nib[24 + j] & 0xF) << 4));
            }
        }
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
// A8 layout per 8-row tile: (K/16) chunks of 128 B: [RG0 k0-7][RG0 k8-15][RG1 k0-7][RG1 k8-15]
static void build_A8(const float* A, int rows, int K, std::vector<int8_t>& A8, std::vector<float>& sa) {
    int nt = rows / 8, k16 = K / 16;
    A8.assign((size_t)nt * k16 * 128, 0); sa.assign((size_t)rows, 0.f);
    for (int t = 0; t < nt; t++) {
        for (int r = 0; r < 8; r++) {
            const float* x = A + (size_t)(t * 8 + r) * K;
            float mx = 0; for (int k = 0; k < K; k++) if (fabsf(x[k]) > mx) mx = fabsf(x[k]);
            float d = mx > 1e-8f ? mx / 127.0f : 1e-8f; sa[t * 8 + r] = d;
        }
        for (int c = 0; c < k16; c++)
            for (int rg = 0; rg < 2; rg++) for (int kh = 0; kh < 2; kh++) for (int rl = 0; rl < 4; rl++) for (int j = 0; j < 8; j++) {
                int row = t * 8 + rg * 4 + rl, k = c * 16 + kh * 8 + j;
                float v = A[(size_t)row * K + k] / sa[row];
                int qi = (int)lrintf(v); if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                A8[((size_t)t * k16 + c) * 128 + (rg * 2 + kh) * 32 + rl * 8 + j] = (int8_t)qi;
            }
    }
}
// B8 layout per 8-col tile: (K/16) chunks of 128 B: [CG0 k0-7][CG0 k8-15][CG1 k0-7][CG1 k8-15]
static void build_B8(const float* W, int N, int K, std::vector<int8_t>& B8, std::vector<float>& sb) {
    int ntl = N / 8, k16 = K / 16;
    B8.assign((size_t)ntl * k16 * 128, 0); sb.assign((size_t)N, 0.f);
    for (int t = 0; t < ntl; t++) {
        for (int n = 0; n < 8; n++) {
            const float* w = W + (size_t)(t * 8 + n) * K;
            float mx = 0; for (int k = 0; k < K; k++) if (fabsf(w[k]) > mx) mx = fabsf(w[k]);
            float d = mx > 1e-8f ? mx / 127.0f : 1e-8f; sb[t * 8 + n] = d;
        }
        for (int c = 0; c < k16; c++)
            for (int cg = 0; cg < 2; cg++) for (int kh = 0; kh < 2; kh++) for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) {
                int col = t * 8 + cg * 4 + i, k = c * 16 + kh * 8 + j;
                float v = W[(size_t)col * K + k] / sb[col];
                int qi = (int)lrintf(v); if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                B8[((size_t)t * k16 + c) * 128 + (cg * 2 + kh) * 32 + i * 8 + j] = (int8_t)qi;
            }
    }
}
static float get_A8(const int8_t* A8, int K, int r, int k) {
    int k16 = K / 16, t = r / 8, rr = r % 8, rg = rr / 4, rl = rr % 4;
    int c = k / 16, kh = (k % 16) / 8, j = k % 8;
    return (float)A8[((size_t)t * k16 + c) * 128 + (rg * 2 + kh) * 32 + rl * 8 + j];
}
static float get_B8(const int8_t* B8, int K, int n, int k) {
    int k16 = K / 16, t = n / 8, nn = n % 8, cg = nn / 4, i = nn % 4;
    int c = k / 16, kh = (k % 16) / 8, j = k % 8;
    return (float)B8[((size_t)t * k16 + c) * 128 + (cg * 2 + kh) * 32 + i * 8 + j];
}

struct Ctx8 { const int8_t* A8; const int8_t* B8; const float* sa; const float* sb; int N, K, k16; };
static void run_work8(const Ctx8& c, float* C, int iters) {
    for (int it = 0; it < iters; it++)
        for (int nt = 0; nt < c.N / 8; nt++)
            for (int rg = 0; rg < 2; rg++)
                x100_gemm_m8n8_i8(c.A8 + (size_t)rg * c.k16 * 128,
                                  c.B8 + (size_t)nt * c.k16 * 128,
                                  c.sa + rg * 8, c.sb + nt * 8,
                                  C + (size_t)(rg * 8) * c.N + nt * 8, c.N, c.k16);
}
struct TArg { const Ctx8* c; int iters; float* C; double ms; };
static void* bthread(void* p) {
    TArg* a = (TArg*)p; double t0 = now_ms();
    run_work8(*a->c, a->C, a->iters); a->ms = now_ms() - t0; return nullptr;
}
struct SArg { const Ctx8* c; int tid; float* C; std::atomic<int>* stop; double done_ms; int rounds; };
static void* sthread(void* p) {
    SArg* a = (SArg*)p;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid & 7, &cs); sched_setaffinity(0, sizeof(cs), &cs);
    double t0 = now_ms(); int rounds = 0;
    while (!a->stop->load(std::memory_order_relaxed)) { run_work8(*a->c, a->C, 1); rounds++; }
    a->done_ms = now_ms() - t0; a->rounds = rounds; return nullptr;
}
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "verify";
    int N = 16, K = 1024;
    if (!strcmp(mode, "sustain")) { if (argc > 4) { N = atoi(argv[3]); K = atoi(argv[4]); } }
    else { if (argc > 3) { N = atoi(argv[2]); K = atoi(argv[3]); } }
    if (N % 16 || K % 32) { printf("bad N/K\n"); return 1; }
    int k16 = K / 16;
    if (!strcmp(mode, "verify")) {
        std::vector<float> W((size_t)N * K);
        for (size_t i = 0; i < W.size(); i++) W[i] = frand();
        for (int n = 0; n < N; n++) for (int kb = 0; kb < K / 32; kb++) {
            float fac = 0.6f + 1.4f * (float)(((n * 5 + kb * 3) % 11) / 10.0f);
            for (int k = 0; k < 32; k++) W[(size_t)n * K + kb * 32 + k] *= fac; }
        std::vector<int8_t> Q; std::vector<uint16_t> D;
        quantize_W_q4(W.data(), N, K, Q, D);
        std::vector<float> W4; dequant_W4(Q.data(), D.data(), N, K, W4);
        std::vector<uint8_t> Bv; build_Bv(Q.data(), D.data(), N, K, Bv);
        std::vector<int8_t> B8; std::vector<float> sb; build_B8(W4.data(), N, K, B8, sb);
        std::vector<float> A((size_t)8 * K); for (size_t i = 0; i < A.size(); i++) A[i] = frand();
        std::vector<int8_t> A8; std::vector<float> sa; build_A8(A.data(), 8, K, A8, sa);
        size_t qa_grp = (size_t)(K / 32) * 144 + 256;
        std::vector<uint8_t> qa(2 * qa_grp + 64, 0);
        for (int g = 0; g < 2; g++)
            spacemit_kernels::ime1::quantize_a_4row_i8(32, A.data() + (size_t)g * 4 * K, K, qa.data() + g * qa_grp);
        std::vector<float> Cv((size_t)8 * N, 0.f), Co((size_t)8 * N, 0.f);
        for (int g = 0; g < 2; g++)
            spacemit_kernels::ime1::gemm_kernel_i8i4(32, qa.data() + g * qa_grp, Bv.data(), nullptr,
                                                    Cv.data() + (size_t)g * 4 * N, 4, N, K / 32, N);
        for (int nt = 0; nt < N / 8; nt++)
            x100_gemm_m8n8_i8(A8.data(), B8.data() + (size_t)nt * k16 * 128, sa.data(), sb.data() + nt * 8,
                              Co.data() + nt * 8, N, k16);
        double exmax = 0, exnum = 0, exden = 0;
        for (int r = 0; r < 8; r++) for (int n = 0; n < N; n++) {
            double ex = 0;
            for (int k = 0; k < K; k++) ex += (double)get_A8(A8.data(), K, r, k) * (double)get_B8(B8.data(), K, n, k);
            ex *= (double)sa[r] * (double)sb[n];
            double d = (double)Co[(size_t)r * N + n] - ex;
            if (fabs(d) > exmax) exmax = fabs(d);
            exnum += d * d; exden += ex * ex;
        }
        double numv = 0, numo = 0, den = 0;
        for (int r = 0; r < 8; r++) for (int n = 0; n < N; n++) {
            double ref = 0;
            for (int k = 0; k < K; k++) ref += (double)A[(size_t)r * K + k] * (double)W[(size_t)n * K + k];
            double dv = (double)Cv[(size_t)r * N + n] - ref, d8 = (double)Co[(size_t)r * N + n] - ref;
            numv += dv * dv; numo += d8 * d8; den += ref * ref;
        }
        double numd = 0;
        for (size_t i = 0; i < Cv.size(); i++) { double d = (double)Cv[i] - (double)Co[i]; numd += d * d; }
        printf("verify N=%d K=%d  ours-vs-exact maxabs=%.3g rel=%.3e | vs orig f32: vendor=%.4e ours=%.4e | ours-vs-vendor rel=%.4e\n",
               N, K, exmax, sqrt(exnum / (exden + 1e-12)), sqrt(numv / den), sqrt(numo / den), sqrt(numd / (den + 1e-12)));
        return 0;
    }
    // synthetic int8 data for bench/sustain
    int rows = 16;
    std::vector<int8_t> A8((size_t)(rows / 8) * k16 * 128);
    std::vector<int8_t> B8((size_t)(N / 8) * k16 * 128);
    std::vector<float> sa(rows), sb(N);
    for (size_t i = 0; i < A8.size(); i++) { rng = rng * 1664525u + 1013904223u; A8[i] = (int8_t)((int)((rng >> 8) % 255) - 127); }
    for (size_t i = 0; i < B8.size(); i++) { rng = rng * 1664525u + 1013904223u; B8[i] = (int8_t)((int)((rng >> 8) % 255) - 127); }
    for (int r = 0; r < rows; r++) sa[r] = 0.002f + 0.001f * (r % 5);
    for (int n = 0; n < N; n++) sb[n] = 0.004f + 0.0002f * (n % 7);
    Ctx8 ctx{A8.data(), B8.data(), sa.data(), sb.data(), N, K, k16};
    if (!strcmp(mode, "bench")) {
        for (int nth : {1, 8}) for (int iters : {10, 50}) {
            pthread_t th[8]; TArg args[8]; std::vector<float*> Cs(8, nullptr);
            for (int t = 0; t < nth; t++) { Cs[t] = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float)); args[t] = {&ctx, iters, Cs[t], 0}; pthread_create(&th[t], nullptr, bthread, &args[t]); }
            double mx = 0; for (int t = 0; t < nth; t++) { pthread_join(th[t], nullptr); if (args[t].ms > mx) mx = args[t].ms; }
            double gf = (double)nth * 16.0 * N * K * 2.0 * iters / (mx * 1e6);
            printf("bench i8 N=%d K=%d M=16 thr=%d iters=%d %.2f ms  %.1f GFLOPS total  %.1f GFLOPS/core\n", N, K, nth, iters, mx, gf, gf / nth);
            for (int t = 0; t < nth; t++) free(Cs[t]);
        }
        return 0;
    }
    if (!strcmp(mode, "sustain")) {
        double secs = argc > 2 ? atof(argv[2]) : 4.0;
        int nth = argc > 5 ? atoi(argv[5]) : 8;
        pthread_t th[8]; SArg args[8]; std::vector<float*> Cs(8, nullptr);
        std::atomic<int> stop(0); double t0 = now_ms();
        for (int t = 0; t < nth; t++) { Cs[t] = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float)); args[t] = {&ctx, t, Cs[t], &stop, 0, 0}; pthread_create(&th[t], nullptr, sthread, &args[t]); }
        while (now_ms() - t0 < secs * 1000.0) { timespec ts{0, 50000000}; nanosleep(&ts, nullptr); }
        stop.store(1, std::memory_order_relaxed);
        double tms = 0, mac = 0;
        for (int t = 0; t < nth; t++) { pthread_join(th[t], nullptr); mac += (double)args[t].rounds * 16.0 * N * K; if (args[t].done_ms > tms) tms = args[t].done_ms; }
        double gf = mac * 2.0 / (tms * 1e6);
        printf("sustain i8 N=%d K=%d thr=%d %.1f ms  %.1f GFLOPS total  %.1f GFLOPS/core\n", N, K, nth, tms, gf, gf / nth);
        for (int t = 0; t < nth; t++) free(Cs[t]);
        return 0;
    }
    printf("unknown mode\n"); return 1;
}
