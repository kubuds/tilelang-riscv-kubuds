// wave 93 (2026-12-23): custom X100 (IME1 vmadot 4x4x8) Q4_0 prefill GEMM
// kernel probe for the TileLang K3 prefill campaign.
// M=8 (two 4-row groups), N=8 (two 4-col groups), int32 vmadot per 32-k block
// with the same per-32-k row/col scales as the vendor ime1 M4 kernel,
// then vfcvt + vfmacc into f32 accumulators.  B is stored pre-unpacked as
// signed int8 (q-8) with per-4-col duplicated f16 scales (1.25 B/weight).
// Build (on K3):
//   g++ -O2 -fno-tree-vectorize -march=rv64gcv_zfh_xsmtvdotii w93_x100_q4_kernel.cpp \
//     -L/work/mahiru/src/llama.cpp/build/bin -lggml-spacemit -lggml-cpu \
//     -lggml-base -lggml -pthread -Wl,-rpath,/work/mahiru/src/llama.cpp/build/bin \
//     -o w93_x100_q4_kernel
// Modes: verify [N K] | bench [N K] | sustain <secs> <N> <K> [nthr]  (env K93=vendor selects the vendor kernel)
// Measurements (K3, 2026-12-23, M=16, warm, independent processes): verify is
// bitwise equal to the vendor ime1 M4 kernel (maxdiff 0, nondiff 0/128..512) at
// N=16/64, K=1024/3072.  Single-core: 67.1 GFLOPS (1024x3072) vs vendor 65.1,
// 8-thread aggregate 302-314 vs vendor 429 (wave-92 vendor spread 440-467).
// Conclusion: exact per-32k scale handling costs ~half the cycles; the int8
// global-scale kernel in w93_x100_int8.cpp is the fast path (see its header).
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

static const int32_t kIdxSA01[8] __attribute__((aligned(64))) = {0,0,0,0,1,1,1,1};
static const int32_t kIdxSA23[8] __attribute__((aligned(64))) = {2,2,2,2,3,3,3,3};

// A: two vendor-layout quantize_a_4row_i8 groups (qa0 rows 0-3, qa1 rows 4-7).
// B: x100 8-col tile layout; per 32-k block 320 B:
//    CG0: 16 f16 dup scales (lanes sb0..3 x4) + 4 x 32B int8 chunks g=0..3
//    CG1: same at +160.  chunk g = [col0 k8g..+7][col1][col2][col3] int8 q-8.
// C: 8 rows x 8 cols row-major f32, stride ldc.
extern "C" __attribute__((noinline)) void x100_gemm_m8n8(const uint8_t* qa0, const uint8_t* qa1,
                               const uint8_t* b, float* C, int ldc, int kblks) {
    float tmp[64] __attribute__((aligned(64)));
    __asm__ volatile(
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v14, (%[ix0])\n\t"
        "vle32.v v15, (%[ix1])\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v24, v24, v24\n\t"
        "addi t1, %[kb], 0\n\t"
        "LOOP%=:\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "vsetvli t0, zero, e8, m1\n\t"
        "addi t2, %[bp], 32\n\t"
        "vle8.v v2, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle8.v v3, (t2)\n\t"
        "addi t2, t2, 128\n\t"
        "vle8.v v4, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle8.v v5, (t2)\n\t"
        "addi t3, %[a0], 16\n\t"
        "addi t4, %[a1], 16\n\t"
        "vle8.v v6, (t3)\n\t"
        "vle8.v v8, (t4)\n\t"
        "addi t3, t3, 32\n\t"
        "addi t4, t4, 32\n\t"
        "vle8.v v7, (t3)\n\t"
        "vle8.v v9, (t4)\n\t"
        "vmadot v16, v6, v2\n\t"
        "vmadot v18, v6, v4\n\t"
        "vmadot v20, v8, v2\n\t"
        "vmadot v22, v8, v4\n\t"
        "vmadot v16, v7, v3\n\t"
        "vmadot v18, v7, v5\n\t"
        "vmadot v20, v9, v3\n\t"
        "vmadot v22, v9, v5\n\t"
        "addi t2, t2, -128\n\t"
        "vle8.v v2, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle8.v v3, (t2)\n\t"
        "addi t2, t2, 128\n\t"
        "vle8.v v4, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle8.v v5, (t2)\n\t"
        "addi t3, t3, 32\n\t"
        "addi t4, t4, 32\n\t"
        "vle8.v v6, (t3)\n\t"
        "vle8.v v8, (t4)\n\t"
        "addi t3, t3, 32\n\t"
        "addi t4, t4, 32\n\t"
        "vle8.v v7, (t3)\n\t"
        "vle8.v v9, (t4)\n\t"
        "vmadot v16, v6, v2\n\t"
        "vmadot v18, v6, v4\n\t"
        "vmadot v20, v8, v2\n\t"
        "vmadot v22, v8, v4\n\t"
        "vmadot v16, v7, v3\n\t"
        "vmadot v18, v7, v5\n\t"
        "vmadot v20, v9, v3\n\t"
        "vmadot v22, v9, v5\n\t"
        "vsetvli t0, zero, e16, m1\n\t"
        "vle16.v v0, (%[bp])\n\t"
        "addi t2, %[bp], 160\n\t"
        "vle16.v v1, (t2)\n\t"
        "vfwcvt.f.f.v v10, v0\n\t"
        "vfwcvt.f.f.v v12, v1\n\t"
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v0, (%[a0])\n\t"
        "vrgather.vv v2, v0, v14\n\t"
        "vrgather.vv v3, v0, v15\n\t"
        "vle32.v v0, (%[a1])\n\t"
        "vrgather.vv v4, v0, v14\n\t"
        "vrgather.vv v5, v0, v15\n\t"
        "vfmul.vv v6, v2, v10\n\t"
        "vfmul.vv v7, v3, v11\n\t"
        "vfcvt.f.x.v v8, v16\n\t"
        "vfcvt.f.x.v v9, v17\n\t"
        "vfmacc.vv v24, v8, v6\n\t"
        "vfmacc.vv v25, v9, v7\n\t"
        "vfmul.vv v6, v2, v12\n\t"
        "vfmul.vv v7, v3, v13\n\t"
        "vfcvt.f.x.v v8, v18\n\t"
        "vfcvt.f.x.v v9, v19\n\t"
        "vfmacc.vv v26, v8, v6\n\t"
        "vfmacc.vv v27, v9, v7\n\t"
        "vfmul.vv v6, v4, v10\n\t"
        "vfmul.vv v7, v5, v11\n\t"
        "vfcvt.f.x.v v8, v20\n\t"
        "vfcvt.f.x.v v9, v21\n\t"
        "vfmacc.vv v28, v8, v6\n\t"
        "vfmacc.vv v29, v9, v7\n\t"
        "vfmul.vv v6, v4, v12\n\t"
        "vfmul.vv v7, v5, v13\n\t"
        "vfcvt.f.x.v v8, v22\n\t"
        "vfcvt.f.x.v v9, v23\n\t"
        "vfmacc.vv v30, v8, v6\n\t"
        "vfmacc.vv v31, v9, v7\n\t"
        "addi %[a0], %[a0], 144\n\t"
        "addi %[a1], %[a1], 144\n\t"
        "addi %[bp], %[bp], 320\n\t"
        "addi t1, t1, -1\n\t"
        "bnez t1, LOOP%=\n\t"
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
        : [a0] "+r"(qa0), [a1] "+r"(qa1), [bp] "+r"(b)
        : [ix0] "r"(kIdxSA01), [ix1] "r"(kIdxSA23), [tmp] "r"(tmp), [kb] "r"(kblks)
        : "t0", "t1", "t2", "t3", "t4", "cc", "memory");
    for (int r = 0; r < 8; r++) {
        int rg = r >> 2, rr = r & 3;
        int ro = (rr >> 1) * 8 + (rr & 1) * 4;
        for (int c = 0; c < 8; c++) {
            int cg = c >> 2, cc = c & 3;
            C[r * ldc + c] = tmp[(rg * 2 + cg) * 16 + ro + cc];
        }
    }
}

static inline uint16_t f32_to_f16(float f){ _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float f16_to_f32(uint16_t u){ _Float16 h; memcpy(&h, &u, 2); return (float)h; }

static void build_Bv(const int8_t* Q, const uint16_t* D, int N, int K, std::vector<uint8_t>& B) {
    int kb_n = K / 32;
    B.assign((size_t)(N / 16) * kb_n * 288, 0);
    for (int n0 = 0; n0 < N / 16; n0++)
        for (int kb = 0; kb < kb_n; kb++) {
            uint8_t* blk = B.data() + ((size_t)n0 * kb_n + kb) * 288;
            uint16_t* d16 = (uint16_t*)blk;
            uint8_t* qs = blk + 32;
            for (int i = 0; i < 16; i++) {
                int n = n0 * 16 + i;
                d16[i] = D[(size_t)n * kb_n + kb];
                const int8_t* q = Q + ((size_t)n * kb_n + kb) * 32;
                uint8_t nib[32];
                for (int k = 0; k < 32; k++) nib[k] = (uint8_t)(q[k] + 8);
                for (int j = 0; j < 8; j++) {
                    qs[i * 8 + j] = (uint8_t)((nib[j] & 0xF) | ((nib[j + 8] & 0xF) << 4));
                    qs[128 + i * 8 + j] = (uint8_t)((nib[16 + j] & 0xF) | ((nib[24 + j] & 0xF) << 4));
                }
            }
        }
}

// x100 8-col tile layout: per 32-k block 320 B = CG0 (16 f16 dup scales + 4x32B int8) + CG1
static void build_Bx(const int8_t* Q, const uint16_t* D, int N, int K, std::vector<uint8_t>& B) {
    int kb_n = K / 32;
    B.assign((size_t)(N / 8) * kb_n * 320, 0);
    for (int nt = 0; nt < N / 8; nt++)
        for (int kb = 0; kb < kb_n; kb++) {
            uint8_t* blk = B.data() + ((size_t)nt * kb_n + kb) * 320;
            for (int cg = 0; cg < 2; cg++) {
                uint8_t* base = blk + cg * 160;
                uint16_t* d16 = (uint16_t*)base;
                for (int r = 0; r < 4; r++)
                    for (int j = 0; j < 4; j++)
                        d16[r * 4 + j] = D[(size_t)(nt * 8 + cg * 4 + j) * kb_n + kb];
                for (int g = 0; g < 4; g++)
                    for (int i = 0; i < 4; i++) {
                        int n = nt * 8 + cg * 4 + i;
                        const int8_t* q = Q + ((size_t)n * kb_n + kb) * 32 + g * 8;
                        int8_t* dst = (int8_t*)(base + 32 + g * 32 + i * 8);
                        for (int j = 0; j < 8; j++) dst[j] = q[j];
                    }
            }
        }
}

static void quantize_W(const float* W, int N, int K, std::vector<int8_t>& Q, std::vector<uint16_t>& D) {
    int kb_n = K / 32;
    Q.assign((size_t)N * kb_n * 32, 0);
    D.assign((size_t)N * kb_n, 0);
    for (int n = 0; n < N; n++)
        for (int kb = 0; kb < kb_n; kb++) {
            const float* w = W + (size_t)n * K + kb * 32;
            float mx = 0; for (int k = 0; k < 32; k++) if (fabsf(w[k]) > mx) mx = fabsf(w[k]);
            float d = mx > 1e-8f ? mx / 8.0f : 1e-4f;
            uint16_t h = f32_to_f16(d); float du = f16_to_f32(h);
            D[(size_t)n * kb_n + kb] = h;
            int8_t* q = Q.data() + ((size_t)n * kb_n + kb) * 32;
            for (int k = 0; k < 32; k++) {
                int v = (int)lrintf(w[k] / du);
                if (v > 7) v = 7; if (v < -8) v = -8;
                q[k] = (int8_t)v;
            }
        }
}

static void gen_quant(int N, int K, std::vector<int8_t>& Q, std::vector<uint16_t>& D) {
    int kb_n = K / 32;
    Q.assign((size_t)N * kb_n * 32, 0);
    D.assign((size_t)N * kb_n, 0);
    for (int n = 0; n < N; n++)
        for (int kb = 0; kb < kb_n; kb++) {
            float d = 0.004f + 0.04f * (float)((n * 7 + kb * 13) % 17) / 16.0f;
            D[(size_t)n * kb_n + kb] = f32_to_f16(d);
            int8_t* q = Q.data() + ((size_t)n * kb_n + kb) * 32;
            for (int k = 0; k < 32; k++) {
                rng = rng * 1664525u + 1013904223u;
                q[k] = (int8_t)((int)((rng >> 8) % 16) - 8);
            }
        }
}

struct Ctx {
    const uint8_t* Bv; const uint8_t* Bx; const uint8_t* qa; size_t qa_grp;
    int N, K, kblks; int use_vendor;
};
static void run_work(const Ctx& c, float* C, int iters) {
    if (c.use_vendor) {
        for (int it = 0; it < iters; it++)
            for (int g = 0; g < 4; g++)
                spacemit_kernels::ime1::gemm_kernel_i8i4(32, c.qa + (size_t)g * c.qa_grp, c.Bv, nullptr,
                                                        C + (size_t)g * 4 * c.N, 4, c.N, c.kblks, c.N);
    } else {
        for (int it = 0; it < iters; it++)
            for (int nt = 0; nt < c.N / 8; nt++)
                for (int rg = 0; rg < 2; rg++)
                    x100_gemm_m8n8(c.qa + (size_t)(2 * rg) * c.qa_grp,
                                   c.qa + (size_t)(2 * rg + 1) * c.qa_grp,
                                   c.Bx + (size_t)nt * c.kblks * 320,
                                   C + (size_t)(rg * 8) * c.N + nt * 8, c.N, c.kblks);
    }
}

struct ThreadArg { const Ctx* c; int iters; int tid; float* C; double ms; };
static void* bench_thread(void* p) {
    ThreadArg* a = (ThreadArg*)p;
    double t0 = now_ms();
    run_work(*a->c, a->C, a->iters);
    a->ms = now_ms() - t0;
    return nullptr;
}
struct SusArg { const Ctx* c; int tid; float* C; std::atomic<int>* stop; double done_ms; int rounds; };
static void* sustain_thread(void* p) {
    SusArg* a = (SusArg*)p;
    { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid & 7, &cs);
      if (sched_setaffinity(0, sizeof(cs), &cs) != 0) { } }
    double t0 = now_ms(); int rounds = 0;
    while (!a->stop->load(std::memory_order_relaxed)) { run_work(*a->c, a->C, 1); rounds++; }
    a->done_ms = now_ms() - t0; a->rounds = rounds;
    return nullptr;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "verify";
    int use_vendor = getenv("K93") && !strcmp(getenv("K93"), "vendor");
    int N = 16, K = 1024;
    if (!strcmp(mode, "sustain")) { if (argc > 4) { N = atoi(argv[3]); K = atoi(argv[4]); } }
    else { if (argc > 3) { N = atoi(argv[2]); K = atoi(argv[3]); } }
    if (N % 16) { printf("N must be multiple of 16\n"); return 1; }
    if (K % 32) { printf("K must be multiple of 32\n"); return 1; }
    int kb_n = K / 32;
    std::vector<int8_t> Q; std::vector<uint16_t> D;
    std::vector<float> W;
    if (!strcmp(mode, "verify")) {
        W.resize((size_t)N * K);
        for (size_t i = 0; i < W.size(); i++) W[i] = frand();
        // add per-32k block magnitude variation (like real Q4_0 scales)
        for (int n = 0; n < N; n++)
            for (int kb = 0; kb < kb_n; kb++) {
                float fac = 0.6f + 1.4f * (float)(((n * 5 + kb * 3) % 11) / 10.0f);
                for (int k = 0; k < 32; k++) W[(size_t)n * K + kb * 32 + k] *= fac;
            }
        quantize_W(W.data(), N, K, Q, D);
    } else {
        gen_quant(N, K, Q, D);
    }
    std::vector<uint8_t> Bv, Bx;
    build_Bv(Q.data(), D.data(), N, K, Bv);
    build_Bx(Q.data(), D.data(), N, K, Bx);
    const int MROWS = 16;
    size_t qa_grp = (size_t)kb_n * 144 + 256;
    std::vector<uint8_t> qa((size_t)4 * qa_grp + 64, 0);
    std::vector<float> A((size_t)MROWS * K);
    for (size_t i = 0; i < A.size(); i++) A[i] = 0.5f * frand();
    if (!strcmp(mode, "verify")) {
        // A: 8 rows only (2 groups)
        for (int g = 0; g < 2; g++)
            spacemit_kernels::ime1::quantize_a_4row_i8(32, A.data() + (size_t)g * 4 * K, K, qa.data() + g * qa_grp);
        // vendor on 8 rows x N cols
        std::vector<float> Cv((size_t)8 * N, 0.f), Co((size_t)8 * N, 0.f);
        for (int g = 0; g < 2; g++)
            spacemit_kernels::ime1::gemm_kernel_i8i4(32, qa.data() + g * qa_grp, Bv.data(), nullptr,
                                                    Cv.data() + (size_t)g * 4 * N, 4, N, kb_n, N);
        for (int nt = 0; nt < N / 8; nt++)
            x100_gemm_m8n8(qa.data(), qa.data() + qa_grp, Bx.data() + (size_t)nt * kb_n * 320,
                           Co.data() + nt * 8, N, kb_n);
        double maxd = 0; int nbit = 0;
        for (size_t i = 0; i < Cv.size(); i++) {
            double d = fabs((double)Cv[i] - (double)Co[i]);
            if (d > maxd) maxd = d;
            if (memcmp(&Cv[i], &Co[i], 4) != 0) nbit++;
        }
        // f32 reference vs original W and A (8 rows)
        double num = 0, den = 0, numv = 0;
        for (int r = 0; r < 8; r++)
            for (int n = 0; n < N; n++) {
                double ref = 0;
                for (int k = 0; k < K; k++) ref += (double)A[(size_t)r * K + k] * (double)W[(size_t)n * K + k];
                double d = (double)Co[(size_t)r * N + n] - ref;
                double dv = (double)Cv[(size_t)r * N + n] - ref;
                num += d * d; numv += dv * dv; den += ref * ref;
            }
        printf("verify N=%d K=%d  ours-vs-vendor maxdiff=%.3g nondiff=%d / %zu  rel_vs_f32 ours=%.4e vendor=%.4e\n",
               N, K, maxd, nbit, Cv.size(), sqrt(num / den), sqrt(numv / den));
        return nbit == 0 ? 0 : (maxd < 1e-3 ? 0 : 2);
    }
    // bench / sustain: need 16 A rows = 4 groups
    for (int g = 0; g < 4; g++)
        spacemit_kernels::ime1::quantize_a_4row_i8(32, A.data() + (size_t)g * 4 * K, K, qa.data() + g * qa_grp);
    Ctx ctx{Bv.data(), Bx.data(), qa.data(), qa_grp, N, K, kb_n, use_vendor};
    if (!strcmp(mode, "bench")) {
        int iters_list[2] = {10, 50};
        for (int nth : {1, 8}) {
            for (int li = 0; li < 2; li++) {
                int iters = iters_list[li];
                pthread_t th[8]; ThreadArg args[8]; std::vector<float*> Cs(8, nullptr);
                double t0 = now_ms();
                for (int t = 0; t < nth; t++) {
                    Cs[t] = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float));
                    args[t] = {&ctx, iters, t, Cs[t], 0};
                    pthread_create(&th[t], nullptr, bench_thread, &args[t]);
                }
                double maxms = 0;
                for (int t = 0; t < nth; t++) { pthread_join(th[t], nullptr); if (args[t].ms > maxms) maxms = args[t].ms; }
                (void)t0;
                double gf = (double)nth * 16.0 * N * K * 2.0 * iters / (maxms * 1e6);
                printf("bench %s N=%d K=%d M=16 thr=%d iters=%d %.2f ms  %.1f GFLOPS total  %.1f GFLOPS/core\n",
                       use_vendor ? "vendor" : "x93", N, K, nth, iters, maxms, gf, gf / nth);
                for (int t = 0; t < nth; t++) free(Cs[t]);
            }
        }
        return 0;
    }
    if (!strcmp(mode, "sustain")) {
        double secs = argc > 2 ? atof(argv[2]) : 4.0;
        int nth = argc > 5 ? atoi(argv[5]) : 8;
        pthread_t th[8]; SusArg args[8]; std::vector<float*> Cs(8, nullptr);
        std::atomic<int> stop(0);
        double t0 = now_ms();
        for (int t = 0; t < nth; t++) {
            Cs[t] = (float*)aligned_alloc(64, (size_t)16 * N * sizeof(float));
            args[t] = {&ctx, t, Cs[t], &stop, 0, 0};
            pthread_create(&th[t], nullptr, sustain_thread, &args[t]);
        }
        while (now_ms() - t0 < secs * 1000.0) { timespec ts{0, 50000000}; nanosleep(&ts, nullptr); }
        stop.store(1, std::memory_order_relaxed);
        double total_ms = 0, total_mac = 0;
        for (int t = 0; t < nth; t++) {
            pthread_join(th[t], nullptr);
            total_mac += (double)args[t].rounds * 16.0 * N * K;
            if (args[t].done_ms > total_ms) total_ms = args[t].done_ms;
        }
        double gf = total_mac * 2.0 / (total_ms * 1e6);
        printf("sustain %s N=%d K=%d thr=%d %.1f ms  %.1f GFLOPS total  %.1f GFLOPS/core\n",
               use_vendor ? "vendor" : "x93", N, K, nth, total_ms, gf, gf / nth);
        for (int t = 0; t < nth; t++) free(Cs[t]);
        return 0;
    }
    printf("unknown mode %s\n", mode);
    return 1;
}
