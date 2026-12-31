// wave 95 (2026-12-23): X100 host IME1 4x4x8 int8 GEMM helper for the
// Qwen3-0.6B prefill FFN (riscv/qwen_graph.cpp).
//
// The 8 A100 spert workers process whole 16-token blocks in block mode; this
// header lets the otherwise idle X100 host cores take the last x blocks per
// layer and run their complete FFN sublayer (o_proj GEMM + residual, ffn
// rmsnorm + quantize, gate/up GEMM + silu + quantize, down GEMM + residual).
// Weights are the engine's repacked Q4_0 prefill blobs requantized to int8 with
// one f32 scale per (row, BK k-block; wave 96 BK=256, wave 95 BK=128) and one per (col, BK-block); inputs
// are quantized the same way per (row, BK-block).  The int8 GEMM itself is the
// wave-94 X100 micro-kernel (bench/w94_x100_block8.cpp), 8x8 tiles, 4x4x8
// vmadot, int32 over BK then f32 scale accumulate.
//
// All x blocks of a layer run as one team job, stage by stage (8 barriers per
// layer): each worker owns output-column tiles and replays them over all x
// blocks so the B tile stays in L1/L2 instead of re-reading 12 MB of weights
// from DDR per block (wave-94 note: big-M reuse is mandatory).
//
// wave 96 adds a qkv job (kind 1): attn_norm+quant rows then int8 Q/K/V GEMMs
// into g_Y0/g_Y1 fp32 staging; the A100 head-only kernel finishes qk-norm/rope.
//
// All functions here run on X100 host threads; the A100 spert kernels never
// call this code.  The block's FFN is numerically NOT bitwise with the A100
// m16 path (int8 requantized weights + BK activation scales; wave-94
// numpy simulation: full-model logits rel ~4-6e-2 for BK=128, 48/48 greedy ids
// equal; this integration only moves FFN sublayer blocks).  Off by default,
// enabled with TL_PREFILL_X100=<blocks per layer> (0 = off, <0 = auto).
#ifndef X100_FFN_H
#define X100_FFN_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <riscv_vector.h>

namespace x100ffn {

// wave 99: dims are runtime (defaults = Qwen3-0.6B; dense_prefill passes each
// model's dims to build_weights).  All symbols in this header are internal
// linkage (static) so libime2bridge.so and libdense.so each keep their own
// copy when both are loaded in one process.
#ifndef X100_BK
#define X100_BK 256   // wave 96: BK=256 halves the per-block scale phase (wave 94 probe 1.11-1.14x)
#endif
enum { NW = 7, BK = X100_BK, K16B = BK / 16, KB32 = BK / 32, BLK_BYTES = K16B * 128 + 32 };
enum { XMAX = 24, XNLMAX = 64, XHIDMAX = 4096 };
static int D_NL = 28, D_HID = 1024, D_NH = 16, D_NKV = 8, D_FF = 3072;
static const int D_HD = 128;
static int D_QW = 2048, D_KW = 1024, D_VOFF = 16 * 1024;
static size_t D_A8STRIDE = 2 * (size_t)(3072 / BK) * BLK_BYTES;
static size_t D_YSTRIDE = 16 * 3072;
static void x100_set_dims(int hid, int nh, int nkv, int ff, int nl) {
    D_HID = hid; D_NH = nh; D_NKV = nkv; D_FF = ff; D_NL = nl;
    D_QW = nh * D_HD; D_KW = nkv * D_HD;
    D_VOFF = 16 * D_KW;
    D_A8STRIDE = 2 * (size_t)(ff / BK) * BLK_BYTES;
    D_YSTRIDE = 16 * (size_t)ff;
}

static inline double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

// wave 144: keep the calling thread (spert's hot-polling Future::sync, ~93 pct
// of a core during prefill in wave 143) off the seven X100 worker cores.
// worker_main pins the team workers to CPUs 0-6; when the caller lands on one
// of those cores that worker runs at ~half speed and every team barrier waits
// for it (the 0.13 contention term and the qwen8 state-gate flapping between
// ratio 1.17 and 1.52 seen at N=1280).  Pin the caller to the highest
// Linux-visible CPU (7 on K3) for the prefill call and restore its mask on
// exit.  Env TL_PREFILL_MAIN_CPU: n -> pin CPU n; 0 -> leave the caller alone
// (in-process A/B); unset -> highest CPU when >= 8 CPUs are allowed.
struct MainCpuPin {
    int changed;
    cpu_set_t prev;
    MainCpuPin() : changed(0) {
        CPU_ZERO(&prev);
        if (sched_getaffinity(0, sizeof(prev), &prev) != 0) return;
        const char * e = getenv("TL_PREFILL_MAIN_CPU");
        int want = -1;
        if (e && *e) {
            want = atoi(e);
        } else {
            int hi = -1, cnt = 0;
            for (int i = 0; i < CPU_SETSIZE; ++i)
                if (CPU_ISSET(i, &prev)) { hi = i; ++cnt; }
            if (cnt >= 8) want = hi;
        }
        if (want <= 0 || want >= CPU_SETSIZE || !CPU_ISSET(want, &prev)) return;
        // libgomp worker threads inherit the creating thread CPU mask; touch
        // the pool once before pinning so the one-time OpenMP weight builds
        // keep all CPUs (wave 144: build_ms 972 -> 3667 ms if pinned first).
        static bool omp_warm = false;
        if (!omp_warm) {
            omp_warm = true;
            static volatile int omp_probe;
#pragma omp parallel
            {
#pragma omp atomic
                omp_probe++;
            }
        }
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(want, &cs);
        if (sched_setaffinity(0, sizeof(cs), &cs) == 0) changed = 1;
    }
    ~MainCpuPin() {
        if (changed) sched_setaffinity(0, sizeof(prev), &prev);
    }
};

// ---- wave-94 micro-kernel (copied from bench/w94_x100_block8.cpp) ----------
static const int32_t kIxS01[8] __attribute__((aligned(64))) = {0,0,0,0,1,1,1,1};
static const int32_t kIxS23[8] __attribute__((aligned(64))) = {2,2,2,2,3,3,3,3};
static const int32_t kIxS45[8] __attribute__((aligned(64))) = {4,4,4,4,5,5,5,5};
static const int32_t kIxS67[8] __attribute__((aligned(64))) = {6,6,6,6,7,7,7,7};
static const int32_t kIxB0[8] __attribute__((aligned(64))) = {0,1,2,3,0,1,2,3};
static const int32_t kIxB1[8] __attribute__((aligned(64))) = {4,5,6,7,4,5,6,7};

// a, b point at the first int8 chunk of block 0 of one 8x8 tile.
// k16b = BK/16, nb = K/BK.  wave 106: the asm core leaves the 64 f32
// accumulators in `tmp` (internal 8x8 tile layout); the callers scatter them
// to fp32 or fp16 row-major output.  (Before wave 106 the asm and the fp32
// scatter lived in one function; the f32 result is bitwise unchanged.)
static __attribute__((noinline)) void x100_gemm_m8n8_i8_tmp(const int8_t* a, const int8_t* b,
        float* tmp, int k16b, int nb) {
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
}

// Scatter one internal-layout 8x8 f32 tile to fp32 C with row stride ldc.
static inline void m8n8_scatter(const float* __restrict tmp, float* __restrict C, int ldc) {
    for (int r = 0; r < 8; r++) {
        int rg = r >> 2, rr = r & 3;
        int ro = (rr >> 1) * 8 + (rr & 1) * 4;
        for (int c = 0; c < 8; c++) {
            int cg = c >> 2, cc = c & 3;
            C[r * ldc + c] = tmp[(rg * 2 + cg) * 16 + ro + cc];
        }
    }
}

static __attribute__((noinline)) void x100_gemm_m8n8_i8_blk(const int8_t* a, const int8_t* b,
        float* C, int ldc, int k16b, int nb) {
    float tmp[64] __attribute__((aligned(64)));
    x100_gemm_m8n8_i8_tmp(a, b, tmp, k16b, nb);
    m8n8_scatter(tmp, C, ldc);
}

// wave 121: residual-adding tile store.  Same internal-layout mapping as
// m8n8_scatter, but each element does C += tmp instead of C = tmp so the o_proj
// and down outputs land straight in the residual stream.  Per element this is
// the same single f32 add the separate residual pass performed, on the same
// value in the same order -> bitwise equal.  rows < 8 for a partial last token
// block (rows >= m skipped, xb rows untouched, as before).
// Full 8-row tiles (the normal case) use 8-lane RVV per row (VLEN=256 e32m1 =
// 8 lanes): the internal-layout row is two 4-float chunks 16 floats apart, two
// vl4 loads + vslideup rebuild it, then one load/add/store per C row.  The
// scalar version was +0.20 ms/layer on o_proj (64 dependent loads per tile).
static inline void m8n8_scatter_add(const float* __restrict tmp, float* __restrict C,
                                    int ldc, int rows) {
    if (rows >= 8) {
        const size_t vl8 = __riscv_vsetvl_e32m1(8);
        const size_t vl4 = __riscv_vsetvl_e32m1(4);
        for (int r = 0; r < 8; r++) {
            const int rg = r >> 2, rr = r & 3;
            const int ro = (rr >> 1) * 8 + (rr & 1) * 4;
            const float *t0 = tmp + (rg * 2) * 16 + ro;
            float *cr = C + r * ldc;
            vfloat32m1_t c = __riscv_vle32_v_f32m1(cr, vl8);
            vfloat32m1_t a = __riscv_vle32_v_f32m1(t0, vl4);
            vfloat32m1_t b = __riscv_vle32_v_f32m1(t0 + 16, vl4);
            vfloat32m1_t t = __riscv_vslideup_vx_f32m1(a, b, 4, vl8);
            c = __riscv_vfadd_vv_f32m1(c, t, vl8);
            __riscv_vse32_v_f32m1(cr, c, vl8);
        }
        return;
    }
    for (int r = 0; r < rows; r++) {
        int rg = r >> 2, rr = r & 3;
        int ro = (rr >> 1) * 8 + (rr & 1) * 4;
        for (int c = 0; c < 8; c++) {
            int cg = c >> 2, cc = c & 3;
            C[r * ldc + c] += tmp[(rg * 2 + cg) * 16 + ro + cc];
        }
    }
}

static __attribute__((noinline)) void x100_gemm_m8n8_i8_blk_add(const int8_t* a, const int8_t* b,
        float* C, int ldc, int rows, int k16b, int nb) {
    float tmp[64] __attribute__((aligned(64)));
    x100_gemm_m8n8_i8_tmp(a, b, tmp, k16b, nb);
    m8n8_scatter_add(tmp, C, ldc, rows);
}

// wave 106: fp16 scatter for the gate/up staging path.  One m4 gather per
// 4-row group rebuilds the 4x8 row-major tile from the internal layout, then
// vfncvt f32->f16 and four 8-half row stores.  Same tile mapping as
// m8n8_scatter, only the element type and the store path differ.
static const uint32_t kIxF16Gather[32] __attribute__((aligned(64))) = {
    0, 1, 2, 3, 16, 17, 18, 19,  4, 5, 6, 7, 20, 21, 22, 23,
    8, 9, 10, 11, 24, 25, 26, 27,  12, 13, 14, 15, 28, 29, 30, 31 };
static inline void m8n8_scatter_f16(const float* __restrict tmp, _Float16* __restrict C, int ldc) {
    const size_t vl32 = __riscv_vsetvl_e32m4((size_t)32);
    const vuint32m4_t idx = __riscv_vle32_v_u32m4(kIxF16Gather, vl32);
    const size_t vl8 = __riscv_vsetvl_e16m2((size_t)8);
    for (int rg = 0; rg < 2; ++rg) {
        vfloat32m4_t t = __riscv_vle32_v_f32m4(tmp + rg * 32, vl32);
        vfloat32m4_t r = __riscv_vrgather_vv_f32m4(t, idx, vl32);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(r, vl32);
        __riscv_vse16_v_f16m2(C + (size_t)(rg * 4 + 0) * ldc, h, vl8);
        __riscv_vse16_v_f16m2(C + (size_t)(rg * 4 + 1) * ldc,
                              __riscv_vslidedown_vx_f16m2(h, 8, vl32), vl8);
        __riscv_vse16_v_f16m2(C + (size_t)(rg * 4 + 2) * ldc,
                              __riscv_vslidedown_vx_f16m2(h, 16, vl32), vl8);
        __riscv_vse16_v_f16m2(C + (size_t)(rg * 4 + 3) * ldc,
                              __riscv_vslidedown_vx_f16m2(h, 24, vl32), vl8);
    }
}

static __attribute__((noinline)) void x100_gemm_m8n8_i8_blk_f16(const int8_t* a, const int8_t* b,
        _Float16* C, int ldc, int k16b, int nb) {
    float tmp[64] __attribute__((aligned(64)));
    x100_gemm_m8n8_i8_tmp(a, b, tmp, k16b, nb);
    m8n8_scatter_f16(tmp, C, ldc);
}


// wave 103: chunked-accumulate 8x8 kernel.  ctmp holds the 64 f32
// accumulators in the internal register layout (the same 8 x 8-float order the
// full-K kernel stores to its tmp[64]).  The caller zeroes ctmp, then calls
// this once per K chunk in increasing block order; each BK block adds its f32
// term to the same accumulator in the same order, so the result is bitwise
// identical to a single full-K x100_gemm_m8n8_i8_blk call.
static __attribute__((noinline)) void x100_gemm_m8n8_i8_blk_acc(const int8_t* a, const int8_t* b,
        float* ctmp, int k16b, int nb) {
    __asm__ volatile(
        "vsetvli t0, zero, e32, m1\n\t"
        "vle32.v v10, (%[ix0])\n\t"
        "vle32.v v11, (%[ix1])\n\t"
        "vle32.v v12, (%[ix2])\n\t"
        "vle32.v v13, (%[ix3])\n\t"
        "vle32.v v14, (%[ix4])\n\t"
        "vle32.v v15, (%[ix5])\n\t"
        "vle32.v v24, (%[ct])\n\t"
        "addi t2, %[ct], 32\n\t"
        "vle32.v v25, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle32.v v26, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle32.v v27, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle32.v v28, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle32.v v29, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle32.v v30, (t2)\n\t"
        "addi t2, t2, 32\n\t"
        "vle32.v v31, (t2)\n\t"
        "vsetvli t0, zero, e32, m8\n\t"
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
        "vse32.v v24, (%[ct])\n\t"
        "addi t2, %[ct], 32\n\t"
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
        : [k16b] "r"(k16b), [nb] "r"(nb), [ct] "r"(ctmp),
          [ix0] "r"(kIxS01), [ix1] "r"(kIxS23), [ix2] "r"(kIxS45), [ix3] "r"(kIxS67),
          [ix4] "r"(kIxB0), [ix5] "r"(kIxB1)
        : "t0", "t1", "t2", "t3", "cc", "memory");
}

// wave 103: m8n8_scatter moved above x100_gemm_m8n8_i8_blk in wave 106.

// ---- int8 weight layout from the engine's repacked Q4_0 blobs --------------
// Engine prefill layout (ime2_repack_q4): [N/32][K/32] blocks of 576 B; each
// block has f16 d[32] (one per output row) followed by qs[32][16] nibble bytes;
// byte b of a row holds k=2b in the low nibble and k=2b+1 in the high nibble,
// value = ((nib & 15) - 8) * d.
static void build_B8_q4(const void * q4, int N, int K, int8_t * out) {
    const int kb32 = K / 32, nb = K / BK;
    const size_t src_tile = (size_t)kb32 * 576;
    for (int t = 0; t < N / 8; ++t) {
        for (int blk = 0; blk < nb; ++blk) {
            uint8_t * base = (uint8_t *)out + ((size_t)t * nb + blk) * BLK_BYTES;
            float * sc = (float *)(base + (size_t)K16B * 128);
            for (int j = 0; j < 8; ++j) {
                const int n = t * 8 + j;
                const uint8_t * tbase = (const uint8_t *)q4 + (size_t)(n / 32) * src_tile;
                const int row = n % 32, cg = j / 4, ii = j % 4;
                float vals[BK];
                for (int kk = 0; kk < KB32; ++kk) {
                    const int kb = blk * KB32 + kk;
                    const uint8_t * bp = tbase + (size_t)kb * 576;
                    _Float16 dh;
                    memcpy(&dh, bp + 2 * row, 2);
                    const float d = (float)dh;
                    const uint8_t * qs = bp + 64 + 16 * row;
                    float * v = vals + kk * 32;
                    for (int b = 0; b < 16; ++b) {
                        v[2 * b]     = (float)((int)(qs[b] & 0x0F) - 8) * d;
                        v[2 * b + 1] = (float)((int)(qs[b] >> 4) - 8) * d;
                    }
                }
                float mx = 0.0f;
                for (int k = 0; k < BK; ++k) {
                    const float a = fabsf(vals[k]);
                    if (a > mx) mx = a;
                }
                float d = mx / 127.0f;
                if (d < 1e-30f) d = 1e-30f;
                sc[j] = d;
                for (int k = 0; k < BK; ++k) {
                    int qi = (int)lrintf(vals[k] / d);
                    if (qi > 127) qi = 127;
                    else if (qi < -127) qi = -127;
                    const int c = k / 16, kh = (k % 16) / 8, jj = k % 8;
                    base[(size_t)c * 128 + (cg * 2 + kh) * 32 + ii * 8 + jj] =
                        (uint8_t)(int8_t)qi;
                }
            }
        }
    }
}


// wave 110: explicit RVV build of the same int8 weight blob as build_B8_q4.
// GCC 15.2 -O3 already auto-vectorizes the scalar source, but with m2 (16
// lanes) quantize, a per-element vsuxei64 indexed byte scatter and constant
// vtype toggling; this version does the decode+interleave with vsext.vf4 +
// one m4 vrgather, the absmax with m4 vfmax, and the quantize with m4 (32
// lanes) + the same four 8-byte slot stores as a8_set_row.  Arithmetic is
// bitwise equal to the scalar source (the probe compares bytes):
//   d = mx / 127 (--ffast-math contracts to mx * (1/127)), invd = 127/mx,
//   q = round_even(x * invd) clamped +-127; d < 1e-30 -> d = 1e-30 and
//   invd = 127/1e-30 = 1.27e32 (the value the compiled scalar branch uses).
static const uint8_t kB8IxDup[32] __attribute__((aligned(64))) = {
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15 };
static const uint8_t kB8IxSh[32] __attribute__((aligned(64))) = {
    0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4,
    0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4 };

static void build_B8_q4_v(const void * q4, int N, int K, int8_t * out) {
    const int kb32 = K / 32, nb = K / BK;
    const size_t src_tile = (size_t)kb32 * 576;
    const size_t vl32 = __riscv_vsetvl_e32m4((size_t)32);
    const size_t vl16 = __riscv_vsetvl_e8m1((size_t)16);
    const size_t vl8all = __riscv_vsetvl_e8m1((size_t)32);
    const vuint8m1_t ixdup = __riscv_vle8_v_u8m1(kB8IxDup, vl8all);
    const vuint8m1_t ixsh = __riscv_vle8_v_u8m1(kB8IxSh, vl8all);
    for (int t = 0; t < N / 8; ++t) {
        for (int blk = 0; blk < nb; ++blk) {
            uint8_t * base = (uint8_t *)out + ((size_t)t * nb + blk) * BLK_BYTES;
            float * sc = (float *)(base + (size_t)K16B * 128);
            for (int j = 0; j < 8; ++j) {
                const int n = t * 8 + j;
                const uint8_t * tbase = (const uint8_t *)q4 + (size_t)(n / 32) * src_tile;
                const int row = n % 32, cg = j / 4, ii = j % 4;
                float vals[BK] __attribute__((aligned(64)));
                vfloat32m4_t vmx = __riscv_vfmv_v_f_f32m4(0.0f, vl32);
                for (int kk = 0; kk < KB32; ++kk) {
                    const int kb = blk * KB32 + kk;
                    const uint8_t * bp = tbase + (size_t)kb * 576;
                    _Float16 dh;
                    memcpy(&dh, bp + 2 * row, 2);
                    const float d = (float)dh;
                    const uint8_t * qs = bp + 64 + 16 * row;
                    vuint8m1_t b = __riscv_vle8_v_u8m1(qs, vl16);
                    vuint8m1_t g8 = __riscv_vrgather_vv_u8m1(b, ixdup, vl8all);
                    vuint8m1_t sh = __riscv_vsrl_vv_u8m1(g8, ixsh, vl8all);
                    sh = __riscv_vsub_vx_u8m1(__riscv_vand_vx_u8m1(sh, 15, vl8all), 8, vl8all);
                    vint32m4_t g = __riscv_vsext_vf4_i32m4(__riscv_vreinterpret_v_u8m1_i8m1(sh), vl8all);
                    vfloat32m4_t v = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(g, vl32), d, vl32);
                    vmx = __riscv_vfmax_vv_f32m4(vmx, __riscv_vfabs_v_f32m4(v, vl32), vl32);
                    __riscv_vse32_v_f32m4(vals + kk * 32, v, vl32);
                }
                const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
                vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
                vfloat32m1_t vred = __riscv_vfredmax_vs_f32m4_f32m1(vmx, vz, vl32);
                const float mx = __riscv_vfmv_f_s_f32m1_f32(vred);
                float d = mx / 127.0f;
                float invd = 127.0f / mx;
                if (d < 1e-30f) { d = 1e-30f; invd = 127.0f / 1e-30f; }
                sc[j] = d;
                const size_t vl8 = __riscv_vsetvl_e8m1((size_t)32);
                uint8_t * pbase = base + (size_t)cg * 64 + (size_t)ii * 8;
                for (int k = 0; k < BK; k += 32) {
                    vfloat32m4_t xv = __riscv_vle32_v_f32m4(vals + k, vl32);
                    vfloat32m4_t qv = __riscv_vfmul_vf_f32m4(xv, invd, vl32);
                    vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(qv, vl32);
                    qi = __riscv_vmax_vx_i32m4(qi, -127, vl32);
                    qi = __riscv_vmin_vx_i32m4(qi, 127, vl32);
                    vint16m2_t hi16 = __riscv_vncvt_x_x_w_i16m2(qi, vl32);
                    vint8m1_t bi = __riscv_vncvt_x_x_w_i8m1(hi16, vl32);
                    uint8_t * pc = pbase + (size_t)(k / 16) * 128;
                    __riscv_vse8_v_i8m1((int8_t *)pc, bi, 8);
                    __riscv_vse8_v_i8m1((int8_t *)(pc + 32), __riscv_vslidedown_vx_i8m1(bi, 8, vl8), 8);
                    __riscv_vse8_v_i8m1((int8_t *)(pc + 128), __riscv_vslidedown_vx_i8m1(bi, 16, vl8), 8);
                    __riscv_vse8_v_i8m1((int8_t *)(pc + 160), __riscv_vslidedown_vx_i8m1(bi, 24, vl8), 8);
                }
            }
        }
    }
}

static int bldv_on() {
    static int v = -1;
    if (v < 0) {
        v = 1;
        if (const char * e = getenv("TL_PREFILL_X100_BLDV")) v = atoi(e) ? 1 : 0;
    }
    return v;
}

// Quantize one row of a 16-row activation tile into the A8 layout
// (two 8-row tiles, per BK block: (BK/16)*128 B int8 chunks then 32 B scales).
// wave 105: vectorized (absmax m4, quantize m4 -> vfcvt RNE -> clamp -> i16m2
// -> i8m1, four 8-byte slot stores per 32 k elements).  Same arithmetic as the
// scalar path: d = mx * (1/127), q = round_even(x * (127/mx)) clamped +-127
// (the scalar source x/d is contracted to x * (127/mx) by -ffast-math; the
// vector path reproduces the same mul+round per element, bitwise equal --
// verified in w105_probe.cpp and engine logits maxdiff 0.0).
static void a8_set_row(uint8_t * A8, int K, int row, const float * x, int valid) {
    const int nb = K / BK;
    const int r8 = row % 8, rg = r8 / 4, rl = r8 % 4;
    const float INV127 = 1.0f / 127.0f;
    for (int blk = 0; blk < nb; ++blk) {
        uint8_t * base = A8 + (((size_t)(row / 8) * nb) + blk) * BLK_BYTES;
        float * sc = (float *)(base + (size_t)K16B * 128);
        if (!valid) {
            sc[r8] = 1e-30f;
            uint64_t z = 0;
            for (int c = 0; c < K16B; ++c) {
                memcpy(base + (size_t)c * 128 + (size_t)(rg * 2) * 32 + rl * 8, &z, 8);
                memcpy(base + (size_t)c * 128 + (size_t)(rg * 2 + 1) * 32 + rl * 8, &z, 8);
            }
            continue;
        }
        const float * xb = x + (size_t)blk * BK;
        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)BK);
        vfloat32m4_t vmx = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        int k = 0;
        while (k < BK) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(BK - k));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(xb + k, vl);
            vmx = __riscv_vfmax_vv_f32m4(vmx, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int)vl;
        }
        const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m4_f32m1(vmx, vz, vlmax);
        const float mx = __riscv_vfmv_f_s_f32m1_f32(vred);
        float d = mx * INV127;
        const float invd = (d < 1e-30f) ? 1e30f : (127.0f / mx);
        if (d < 1e-30f) d = 1e-30f;
        sc[r8] = d;
        k = 0;
        while (k < BK) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(BK - k < 32 ? BK - k : 32));
            vfloat32m4_t xv = __riscv_vle32_v_f32m4(xb + k, vl);
            vfloat32m4_t qv = __riscv_vfmul_vf_f32m4(xv, invd, vl);
            vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4(qv, vl);
            qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
            qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
            vint16m2_t hi = __riscv_vncvt_x_x_w_i16m2(qi, vl);
            vint8m1_t bi = __riscv_vncvt_x_x_w_i8m1(hi, vl);
            const int c = k / 16;
            int8_t * p0 = (int8_t *)(base + (size_t)c * 128 + (size_t)(rg * 2) * 32 + rl * 8);
            int8_t * p1 = (int8_t *)(base + (size_t)c * 128 + (size_t)(rg * 2 + 1) * 32 + rl * 8);
            int8_t * p2 = (int8_t *)(base + (size_t)(c + 1) * 128 + (size_t)(rg * 2) * 32 + rl * 8);
            int8_t * p3 = (int8_t *)(base + (size_t)(c + 1) * 128 + (size_t)(rg * 2 + 1) * 32 + rl * 8);
            const size_t vl32 = __riscv_vsetvl_e8m1((size_t)32);
            __riscv_vse8_v_i8m1(p0, bi, 8);
            vint8m1_t b1 = __riscv_vslidedown_vx_i8m1(bi, 8, vl32);
            __riscv_vse8_v_i8m1(p1, b1, 8);
            vint8m1_t b2 = __riscv_vslidedown_vx_i8m1(bi, 16, vl32);
            __riscv_vse8_v_i8m1(p2, b2, 8);
            vint8m1_t b3 = __riscv_vslidedown_vx_i8m1(bi, 24, vl32);
            __riscv_vse8_v_i8m1(p3, b3, 8);
            k += 32;
        }
    }
}

// wave 102: panel cap.  The wave-95 heuristic used a fixed 32 output tiles for
// K>=2048; at K>=2560 that makes the 4 sibling workers B panels exceed the
// 4 MB cluster L2 (qwen4/llama/qwen8 shapes) and B is re-read from DDR every
// block (x>1 thrash).  Cap P so 4 workers x P x tile_bytes stays under the
// budget (default 532480 B per worker = 32 x the 16640 B qwen06/qwen17 tile
// that measured fine).  dense_prefill_set_x100_pb() / TL_PREFILL_X100_PB
// override the budget in bytes (0 = default).
static size_t g_pbudget = 0;   // 0 = auto per shape (166400 rgo, 532480 else)
static void set_panel_budget(size_t v) { g_pbudget = v; }
static size_t panel_budget() { return g_pbudget; }
// wave 102: row-group-outer order inside a panel (for K >= ~2560): with
// rg outer, one 8-row A tile (8.125*K bytes) stays in the 64 KB L1 across
// the whole P-tile panel while B streams from L2, instead of A0+A1+B
// (24.4*K) exceeding L1 and re-reading A per tile (llama K=3072, qwen4
// K=2560).  -1 auto (3*tile_bytes > 57344), 0 off, 1 on.
static int g_rgo = -1;
// wave 120: K < 2048 team GEMMs use P=32 tiles (single panel for small N;
// TL_PREFILL_X100_P16=1 restores the old P=16 for A/B).
static int g_pq16 = 0;
static void set_rgo(int v) { g_rgo = v; }

// wave 103: K-chunked accumulation for the down GEMM (K == D_FF).  The wave-102
// P=1 down path re-reads every A and B tile per output tile per token block
// (16 K bytes per 8x8 tile call), leaving it aggregate L2 bandwidth bound
// (~29 GB/s; qwen4 27.9 ms/layer at 229 GFLOPS, ~44 pct of the X100 FFN job).
// Chunking K into KC BK-blocks with a f32 C panel kept across chunks lets one
// A chunk pair (both row groups) serve all P output tiles of the panel (A
// loads /P) and one B chunk serve both row groups (B loads /2).  At P=16,
// KC=4 the per-chunk B panel is P*KC*2080 = 133 KB per worker (0.93 MB across
// 7 workers) and stays in the 4 MB L2 across the xb block loop, so B is read
// from DDR once per layer; the total L2->L1 load traffic drops ~3.5x.
// f32 accumulator order is unchanged, so the output is bitwise-equal to the
// full-K path (verified in bench/w103_x100_down_probe.cpp).
static int g_dchunk = 1;      // 1 on, 0 old P=1 path
static int g_dkc = 4;         // BK blocks per chunk (0 = whole K)
static int g_dpanel = 16;    // output tiles per panel (16 = probe optimum all shapes)
static void set_dchunk(int v) { g_dchunk = v ? 1 : 0; }
static void set_dkc(int v) { g_dkc = v; }
static void set_dpanel(int v) { g_dpanel = v; }

static void team_gemm_down_chunked(const uint8_t * A8, const uint8_t * B8, int N, int K,
                                   float * Y, int tid, int xb) {
    const int nb = K / BK;
    const int ntl = N / 8;
    const size_t tile_bytes = (size_t)nb * BLK_BYTES;
    const int nt0 = (ntl * tid) / NW, nt1 = (ntl * (tid + 1)) / NW;
    int P = g_dpanel;
    if (P <= 0) P = 16;
    if (P > 16) P = 16;
    int KC = g_dkc;
    if (KC <= 0 || KC > nb) KC = nb;
    static __thread float ct[XMAX * 2 * 16 * 64];
    for (int p = nt0; p < nt1; p += P) {
        const int pe = (p + P < nt1) ? p + P : nt1;
        const int np = pe - p;
        memset(ct, 0, (size_t)xb * 2 * np * 64 * sizeof(float));
        for (int c0 = 0; c0 < nb; c0 += KC) {
            const int nbc = (c0 + KC < nb) ? KC : nb - c0;
            for (int b = 0; b < xb; ++b) {
                const uint8_t * ab = A8 + (size_t)b * D_A8STRIDE + (size_t)c0 * BLK_BYTES;
                for (int nt = p; nt < pe; ++nt) {
                    const uint8_t * bn = B8 + (size_t)nt * tile_bytes + (size_t)c0 * BLK_BYTES;
                    for (int rg = 0; rg < 2; ++rg)
                        x100_gemm_m8n8_i8_blk_acc((const int8_t *)(ab + (size_t)rg * tile_bytes),
                                                  (const int8_t *)bn,
                                                  ct + (((size_t)b * 2 + rg) * np + (nt - p)) * 64,
                                                  K16B, nbc);
                }
            }
        }
        for (int b = 0; b < xb; ++b) {
            float * yb = Y + (size_t)b * D_YSTRIDE;
            for (int nt = p; nt < pe; ++nt)
                for (int rg = 0; rg < 2; ++rg)
                    m8n8_scatter(ct + (((size_t)b * 2 + rg) * np + (nt - p)) * 64,
                                 yb + (size_t)(rg * 8) * N + nt * 8, N);
        }
    }
}

// wave 121: residual-adding down GEMM (chunked path, K == D_FF).  Same loop
// and accumulator order as team_gemm_down_chunked; only the store adds into
// the residual rows R (block stride rblk = 16*N) instead of g_Y1.
static void team_gemm_down_chunked_res(const uint8_t * A8, const uint8_t * B8, int N, int K,
                                       float * R, size_t rblk, int nvalid, int tid, int xb) {
    const int nb = K / BK;
    const int ntl = N / 8;
    const size_t tile_bytes = (size_t)nb * BLK_BYTES;
    const int nt0 = (ntl * tid) / NW, nt1 = (ntl * (tid + 1)) / NW;
    int P = g_dpanel;
    if (P <= 0) P = 16;
    if (P > 16) P = 16;
    int KC = g_dkc;
    if (KC <= 0 || KC > nb) KC = nb;
    static __thread float ct[XMAX * 2 * 16 * 64];
    for (int p = nt0; p < nt1; p += P) {
        const int pe = (p + P < nt1) ? p + P : nt1;
        const int np = pe - p;
        memset(ct, 0, (size_t)xb * 2 * np * 64 * sizeof(float));
        for (int c0 = 0; c0 < nb; c0 += KC) {
            const int nbc = (c0 + KC < nb) ? KC : nb - c0;
            for (int b = 0; b < xb; ++b) {
                const uint8_t * ab = A8 + (size_t)b * D_A8STRIDE + (size_t)c0 * BLK_BYTES;
                for (int nt = p; nt < pe; ++nt) {
                    const uint8_t * bn = B8 + (size_t)nt * tile_bytes + (size_t)c0 * BLK_BYTES;
                    for (int rg = 0; rg < 2; ++rg)
                        x100_gemm_m8n8_i8_blk_acc((const int8_t *)(ab + (size_t)rg * tile_bytes),
                                                  (const int8_t *)bn,
                                                  ct + (((size_t)b * 2 + rg) * np + (nt - p)) * 64,
                                                  K16B, nbc);
                }
            }
        }
        for (int b = 0; b < xb; ++b) {
            const int m = nvalid - b * 16;
            float * rb = R + (size_t)b * rblk;
            for (int nt = p; nt < pe; ++nt)
                for (int rg = 0; rg < 2; ++rg) {
                    int rows = m - rg * 8;
                    if (rows > 8) rows = 8;
                    if (rows <= 0) continue;
                    m8n8_scatter_add(ct + (((size_t)b * 2 + rg) * np + (nt - p)) * 64,
                                     rb + (size_t)(rg * 8) * N + nt * 8, N, rows);
                }
        }
    }
}

// wave 121: residual-adding team GEMM (same panel / rgo policy as
// team_gemm_multi; K == D_FF dispatches to the chunked residual path).
static void team_gemm_multi_res(const uint8_t * A8, const uint8_t * B8, int N, int K,
                                float * R, size_t rblk, int nvalid, int tid, int xb) {
    if (K == D_FF && g_dchunk) {
        team_gemm_down_chunked_res(A8, B8, N, K, R, rblk, nvalid, tid, xb);
        return;
    }
    const int nb = K / BK;
    const int ntl = N / 8;
    const size_t tile_bytes = (size_t)nb * BLK_BYTES;
    int P = (K >= D_FF) ? 1 : ((K >= 2048) ? 32 : ((!g_pq16 && (size_t)(K / BK) * BLK_BYTES <= 16640) ? 32 : 16));
    const int nt0 = (ntl * tid) / NW, nt1 = (ntl * (tid + 1)) / NW;
    const bool rgo_auto = (3 * tile_bytes > 57344);
    const bool rgo = (g_rgo >= 0) ? (g_rgo != 0) : rgo_auto;
    if (K < D_FF) {
        const size_t budget = g_pbudget ? g_pbudget : (rgo_auto ? 166400 : 532480);
        const int pmax = (int)(budget / tile_bytes);
        if (pmax >= 1 && P > pmax) P = pmax;
    }
    for (int p = nt0; p < nt1; p += P) {
        const int pe = (p + P < nt1) ? p + P : nt1;
        for (int b = 0; b < xb; ++b) {
            const uint8_t * ab = A8 + (size_t)b * D_A8STRIDE;
            const int m = nvalid - b * 16;
            float * rb = R + (size_t)b * rblk;
            if (rgo) {
                for (int rg = 0; rg < 2; ++rg) {
                    int rows = m - rg * 8;
                    if (rows > 8) rows = 8;
                    if (rows <= 0) continue;
                    const int8_t * ar = (const int8_t *)(ab + (size_t)rg * tile_bytes);
                    for (int nt = p; nt < pe; ++nt)
                        x100_gemm_m8n8_i8_blk_add(ar, (const int8_t *)(B8 + (size_t)nt * tile_bytes),
                                                  rb + (size_t)(rg * 8) * N + nt * 8, N, rows, K16B, nb);
                }
            } else {
                for (int nt = p; nt < pe; ++nt) {
                    const uint8_t * bn = B8 + (size_t)nt * tile_bytes;
                    for (int rg = 0; rg < 2; ++rg) {
                        int rows = m - rg * 8;
                        if (rows > 8) rows = 8;
                        if (rows <= 0) continue;
                        x100_gemm_m8n8_i8_blk_add((const int8_t *)(ab + (size_t)rg * tile_bytes),
                                                  (const int8_t *)bn,
                                                  rb + (size_t)(rg * 8) * N + nt * 8, N, rows, K16B, nb);
                    }
                }
            }
        }
    }
}

// One team job runs a GEMM over all xb block tiles; the outer loop is the output
// tile so the B tile (8-25 KB for one 8-col strip) is reused across blocks.
static void team_gemm_multi(const uint8_t * A8, const uint8_t * B8, int N, int K,
                            float * Y, int tid, int xb) {
    if (K == D_FF && g_dchunk) {
        team_gemm_down_chunked(A8, B8, N, K, Y, tid, xb);
        return;
    }
    const int nb = K / BK;
    const int ntl = N / 8;
    const size_t tile_bytes = (size_t)nb * BLK_BYTES;
    // Contiguous nt range per worker (adjacent tiles share 64 B output cache
    // lines; striding by NW caused false sharing, measured 441 -> 490 GFLOPS).
    // Panel over P output tiles with b inside so the A tiles stay in L1 while
    // the B tile is reused across blocks (probe: gate 3072x1024 xb=8 441 -> 865
    // GFLOPS at P=16; down K=3072 prefers P=1, 469 GFLOPS).
    int P = (K >= D_FF) ? 1 : ((K >= 2048) ? 32 : ((!g_pq16 && (size_t)(K / BK) * BLK_BYTES <= 16640) ? 32 : 16));
    const int nt0 = (ntl * tid) / NW, nt1 = (ntl * (tid + 1)) / NW;
    const bool rgo_auto = (3 * tile_bytes > 57344);
    const bool rgo = (g_rgo >= 0) ? (g_rgo != 0) : rgo_auto;
    if (K < D_FF) {
        const size_t budget = g_pbudget ? g_pbudget : (rgo_auto ? 166400 : 532480);
        const int pmax = (int)(budget / tile_bytes);
        if (pmax >= 1 && P > pmax) P = pmax;
    }
    for (int p = nt0; p < nt1; p += P) {
        const int pe = (p + P < nt1) ? p + P : nt1;
        for (int b = 0; b < xb; ++b) {
            const uint8_t * ab = A8 + (size_t)b * D_A8STRIDE;
            float * yb = Y + (size_t)b * D_YSTRIDE;
            if (rgo) {
                for (int rg = 0; rg < 2; ++rg) {
                    const int8_t * ar = (const int8_t *)(ab + (size_t)rg * tile_bytes);
                    float * yr = yb + (size_t)(rg * 8) * N;
                    for (int nt = p; nt < pe; ++nt)
                        x100_gemm_m8n8_i8_blk(ar, (const int8_t *)(B8 + (size_t)nt * tile_bytes),
                                              yr + nt * 8, N, K16B, nb);
                }
            } else {
                for (int nt = p; nt < pe; ++nt) {
                    const uint8_t * bn = B8 + (size_t)nt * tile_bytes;
                    for (int rg = 0; rg < 2; ++rg)
                        x100_gemm_m8n8_i8_blk((const int8_t *)(ab + (size_t)rg * tile_bytes),
                                              (const int8_t *)bn,
                                              yb + (size_t)(rg * 8) * N + nt * 8,
                                              N, K16B, nb);
                }
            }
        }
    }
}

// wave 106: fp16-output variant of team_gemm_multi for the gate/up staging.
// Same panel / row-group-outer policy as the fp32 path (K < D_FF shapes only).
static void team_gemm_multi_f16(const uint8_t * A8, const uint8_t * B8, int N, int K,
                                _Float16 * Y, int tid, int xb) {
    const int nb = K / BK;
    const int ntl = N / 8;
    const size_t tile_bytes = (size_t)nb * BLK_BYTES;
    int P = (K >= D_FF) ? 1 : ((K >= 2048) ? 32 : ((!g_pq16 && (size_t)(K / BK) * BLK_BYTES <= 16640) ? 32 : 16));
    const int nt0 = (ntl * tid) / NW, nt1 = (ntl * (tid + 1)) / NW;
    const bool rgo_auto = (3 * tile_bytes > 57344);
    const bool rgo = (g_rgo >= 0) ? (g_rgo != 0) : rgo_auto;
    if (K < D_FF) {
        const size_t budget = g_pbudget ? g_pbudget : (rgo_auto ? 166400 : 532480);
        const int pmax = (int)(budget / tile_bytes);
        if (pmax >= 1 && P > pmax) P = pmax;
    }
    for (int p = nt0; p < nt1; p += P) {
        const int pe = (p + P < nt1) ? p + P : nt1;
        for (int b = 0; b < xb; ++b) {
            const uint8_t * ab = A8 + (size_t)b * D_A8STRIDE;
            _Float16 * yb = Y + (size_t)b * D_YSTRIDE;
            if (rgo) {
                for (int rg = 0; rg < 2; ++rg) {
                    const int8_t * ar = (const int8_t *)(ab + (size_t)rg * tile_bytes);
                    _Float16 * yr = yb + (size_t)(rg * 8) * N;
                    for (int nt = p; nt < pe; ++nt)
                        x100_gemm_m8n8_i8_blk_f16(ar, (const int8_t *)(B8 + (size_t)nt * tile_bytes),
                                                  yr + nt * 8, N, K16B, nb);
                }
            } else {
                for (int nt = p; nt < pe; ++nt) {
                    const uint8_t * bn = B8 + (size_t)nt * tile_bytes;
                    for (int rg = 0; rg < 2; ++rg)
                        x100_gemm_m8n8_i8_blk_f16((const int8_t *)(ab + (size_t)rg * tile_bytes),
                                                  (const int8_t *)bn,
                                                  yb + (size_t)(rg * 8) * N + nt * 8,
                                                  N, K16B, nb);
                }
            }
        }
    }
}

// Vector silu(g) * u over one row (same exp2 poly + rec7 arithmetic as the
// engine's wave-78 f16 silu; o may alias g).  wave 105: LMUL m1 -> m4 (X100
// VLEN=256: 8 -> 32 lanes per vector op, bitwise equal per element).
static void silu_mul_row(const float * g, const float * u, float * o, int n) {
    const float NL2E = -1.4426950408889634f;
    const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(g + j, vl);
        vfloat32m4_t uu = __riscv_vle32_v_f32m4(u + j, vl);
        vfloat32m4_t z = __riscv_vfmul_vf_f32m4(x, NL2E, vl);
        z = __riscv_vfmax_vf_f32m4(z, -115.4156f, vl);
        z = __riscv_vfmin_vf_f32m4(z, 115.4156f, vl);
        vint32m4_t ni = __riscv_vfcvt_x_f_v_i32m4(z, vl);
        vfloat32m4_t f = __riscv_vfsub_vv_f32m4(z, __riscv_vfcvt_f_x_v_f32m4(ni, vl), vl);
        vfloat32m4_t p = __riscv_vfmul_vf_f32m4(f, EC0, vl);
        p = __riscv_vfadd_vf_f32m4(p, EC1, vl);
        p = __riscv_vfmul_vv_f32m4(p, f, vl);
        p = __riscv_vfadd_vf_f32m4(p, EC2, vl);
        p = __riscv_vfmul_vv_f32m4(p, f, vl);
        p = __riscv_vfadd_vf_f32m4(p, 1.0f, vl);
        vint32m4_t eb = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(ni, 127, vl), 23, vl);
        vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(eb), vl);
        vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
        vfloat32m4_t sig = __riscv_vfrec7_v_f32m4(den, vl);
        sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
        sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
        vfloat32m4_t r = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl);
        __riscv_vse32_v_f32m4(o + j, r, vl);
        j += (int)vl;
    }
}

// wave 106: same silu(g)*u arithmetic reading fp16 gate/up staging (the f16
// values are widened before the polynomial; identical per-element math).
static void silu_mul_row_f16(const _Float16 * g, const _Float16 * u, float * o, int n) {
    const float NL2E = -1.4426950408889634f;
    const float EC0 = 0.054602537f, EC1 = 0.241924296f, EC2 = 0.693316513f;
    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));
        vfloat16m2_t gh = __riscv_vle16_v_f16m2(g + j, vl);
        vfloat16m2_t uh = __riscv_vle16_v_f16m2(u + j, vl);
        vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(gh, vl);
        vfloat32m4_t uu = __riscv_vfwcvt_f_f_v_f32m4(uh, vl);
        vfloat32m4_t z = __riscv_vfmul_vf_f32m4(x, NL2E, vl);
        z = __riscv_vfmax_vf_f32m4(z, -115.4156f, vl);
        z = __riscv_vfmin_vf_f32m4(z, 115.4156f, vl);
        vint32m4_t ni = __riscv_vfcvt_x_f_v_i32m4(z, vl);
        vfloat32m4_t f = __riscv_vfsub_vv_f32m4(z, __riscv_vfcvt_f_x_v_f32m4(ni, vl), vl);
        vfloat32m4_t p = __riscv_vfmul_vf_f32m4(f, EC0, vl);
        p = __riscv_vfadd_vf_f32m4(p, EC1, vl);
        p = __riscv_vfmul_vv_f32m4(p, f, vl);
        p = __riscv_vfadd_vf_f32m4(p, EC2, vl);
        p = __riscv_vfmul_vv_f32m4(p, f, vl);
        p = __riscv_vfadd_vf_f32m4(p, 1.0f, vl);
        vint32m4_t eb = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(ni, 127, vl), 23, vl);
        vfloat32m4_t e = __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(eb), vl);
        vfloat32m4_t den = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
        vfloat32m4_t sig = __riscv_vfrec7_v_f32m4(den, vl);
        sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
        sig = __riscv_vfmul_vv_f32m4(sig, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(den, sig, vl), 2.0f, vl), vl);
        vfloat32m4_t r = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, sig, vl), uu, vl);
        __riscv_vse32_v_f32m4(o + j, r, vl);
        j += (int)vl;
    }
}

// ---- weight preparation ----------------------------------------------------
// wave 96: q/k/v GEMM matrices first (qkv phase offload), then the FFN four.
static const int8_t * g_W[XNLMAX][7] = {{nullptr}};
static int8_t * g_wb = nullptr;
static uint8_t * g_A8 = nullptr;
static float * g_Y0 = nullptr, * g_Y1 = nullptr;
static _Float16 * g_YH0 = nullptr, * g_YH1 = nullptr;   // wave 106: f16 gate/up staging
static int g_yf16 = 1;                                  // TL_PREFILL_X100_YF16=0 -> fp32 staging
static float * g_S = nullptr;   // wave 105: per-thread row scratch for the fused silu+quant stage
static double g_build_ms = 0.0, g_busy_ms = 0.0;
static long g_blocks = 0;
static int g_ready = 0;
static int g_qready = 0;   // wave 123: q/k/v-only blob (ready() still means all 7)
static int g_sig[5] = {0};
static const void * g_wq0 = nullptr;

static void ensure_pool();
static void * worker_main(void * arg);

// Estimated int8 weight blob size (bytes) for a dims set; the dense engine
// checks its memory cap before calling build_weights.
static size_t int8_bytes(int hid, int nh, int nkv, int ff, int nl) {
    const size_t qw = (size_t)nh * D_HD, kw = (size_t)nkv * D_HD;
    const size_t per = qw * hid + 2 * kw * hid + (size_t)hid * qw + 2 * (size_t)ff * hid + (size_t)hid * ff;
    return ((per * (size_t)nl) / 2048) * 2080 + 4096;   // BK=256 tile: 2080 B per 2048 weights
}

// wave 123: q/k/v-only blob size (bytes) for the FFN-off qkv-only path.
static size_t int8_bytes_qkv(int hid, int nh, int nkv, int nl) {
    const size_t qw = (size_t)nh * D_HD, kw = (size_t)nkv * D_HD;
    const size_t per = qw * hid + 2 * kw * hid;
    return ((per * (size_t)nl) / 2048) * 2080 + 4096;
}

static int build_weights(const void * const * wq, const void * const * wk, const void * const * wv,
                         const void * const * wo, const void * const * wg,
                         const void * const * wu, const void * const * wd,
                         int hid, int nh, int nkv, int ff, int nl, int qkv_only = 0) {
    const int sig[5] = {hid, nh, nkv, ff, nl};
    if (g_ready || g_qready) {
        bool same = (wq[0] == g_wq0);
        for (int i = 0; i < 5; ++i) if (sig[i] != g_sig[i]) same = false;
        if (same && (g_ready || (qkv_only && g_qready))) return 0;
        free(g_wb); free(g_A8); free(g_Y0); free(g_Y1); free(g_S); free(g_YH0); free(g_YH1);
        g_wb = nullptr; g_A8 = nullptr; g_Y0 = nullptr; g_Y1 = nullptr; g_S = nullptr;
        g_YH0 = nullptr; g_YH1 = nullptr;
        g_ready = 0;
        g_qready = 0;
    }
    if (hid <= 0 || nl <= 0 || nl > XNLMAX || hid > XHIDMAX) return -1;
    x100_set_dims(hid, nh, nkv, ff, nl);
    const int mn[7] = {D_QW, D_KW, D_KW, D_HID, D_FF, D_FF, D_HID};
    const int mk[7] = {D_HID, D_HID, D_HID, D_QW, D_HID, D_HID, D_FF};
    for (int m = 0; m < 7; ++m)
        if ((mn[m] & 7) || (mk[m] % BK) || (mn[m] % 32) || (mk[m] % 32)) return -1;
    const double t0 = now_ms();
    const int nm = qkv_only ? 3 : 7;
    size_t moff[7], per_layer = 0;
    for (int m = 0; m < 7; ++m) {
        moff[m] = per_layer;
        if (m < nm) per_layer += (size_t)(mn[m] / 8) * (mk[m] / BK) * BLK_BYTES;
    }
    g_wb = (int8_t *)aligned_alloc(64, per_layer * nl);
    if (!g_wb) return -1;
#pragma omp parallel for schedule(static)
    for (int l = 0; l < nl; ++l) {
        const void * p[7] = {wq[l], wk[l], wv[l], nullptr, nullptr, nullptr, nullptr};
        if (!qkv_only) { p[3] = wo[l]; p[4] = wg[l]; p[5] = wu[l]; p[6] = wd[l]; }
        int8_t * base = g_wb + (size_t)l * per_layer;
        for (int m = 0; m < 7; ++m) {
            if (m >= nm) { g_W[l][m] = nullptr; continue; }
            g_W[l][m] = base + moff[m];
            if (bldv_on()) build_B8_q4_v(p[m], mn[m], mk[m], base + moff[m]);
            else build_B8_q4(p[m], mn[m], mk[m], base + moff[m]);
        }
    }
    g_A8 = (uint8_t *)aligned_alloc(64, (size_t)XMAX * D_A8STRIDE);
    g_Y0 = (float *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    g_Y1 = (float *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(float));
    g_S = (float *)aligned_alloc(64, (size_t)NW * D_FF * sizeof(float));
    g_YH0 = (_Float16 *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(_Float16));
    g_YH1 = (_Float16 *)aligned_alloc(64, (size_t)XMAX * D_YSTRIDE * sizeof(_Float16));
    if (!g_A8 || !g_Y0 || !g_Y1 || !g_S || !g_YH0 || !g_YH1) return -1;
    ensure_pool();
    for (int i = 0; i < 5; ++i) g_sig[i] = sig[i];
    g_wq0 = wq[0];
    g_build_ms = now_ms() - t0;
    g_qready = 1;
    if (!qkv_only) g_ready = 1;
    return 0;
}

// wave 123: q/k/v-only blob for the small-N qkv offload when the FFN stays on
// the A100 (o_proj + gate/up/down are not built).
static int build_weights_qkv(const void * const * wq, const void * const * wk, const void * const * wv,
                             int hid, int nh, int nkv, int ff, int nl) {
    return build_weights(wq, wk, wv, nullptr, nullptr, nullptr, nullptr, hid, nh, nkv, ff, nl, 1);
}

static inline int ready() { return g_ready; }
static inline int qkv_ready() { return g_qready; }
static inline double build_ms() { return g_build_ms; }
static inline double busy_ms() { return g_busy_ms; }
static inline long blocks() { return g_blocks; }
// wave 114: the attention epilogue writes X100 o_proj A8 blocks straight into g_A8.
static inline uint8_t * a8_base() { return g_A8; }
static inline size_t a8_stride() { return D_A8STRIDE; }

// wave 96: qkv offload helper -- rmsnorm one row (attn_norm) before a8 quant.
static void rmsnorm_row_x(const float * __restrict x, const float * __restrict w,
                          float * __restrict y, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float r = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

// wave 96: X100 port of the qg::qk_head_2pass / f32_to_f16_v arithmetic
// (VLEN-agnostic while loops; on X100 e32m4 is 32 lanes so 128 elements take 4
// chunks).  Same reduction order / weight+rope ops; output f16 head-major.
static inline void qk_head_x(const float * __restrict x, const float * __restrict w,
                             const float * __restrict cosT, const float * __restrict sinT,
                             int pos, _Float16 * __restrict out16) {
    const int half = D_HD / 2;
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1((size_t)D_HD));
    int i = 0;
    while (i < D_HD) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(D_HD - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)D_HD + 1e-6f);
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(half - d));
        vfloat32m4_t a = __riscv_vle32_v_f32m4(x + d, vl);
        vfloat32m4_t b = __riscv_vle32_v_f32m4(x + half + d, vl);
        vfloat32m4_t ya = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(a, r, vl),
                                                 __riscv_vle32_v_f32m4(w + d, vl), vl);
        vfloat32m4_t yb = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(b, r, vl),
                                                 __riscv_vle32_v_f32m4(w + half + d, vl), vl);
        vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs + d, vl);
        vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn + d, vl);
        vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, cc, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, ss, vl), vl);
        vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, ss, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, cc, vl), vl);
        vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vl);
        vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vl);
        __riscv_vse16_v_f16m2(out16 + d, oa16, vl);
        __riscv_vse16_v_f16m2(out16 + half + d, ob16, vl);
        d += (int)vl;
    }
}

static inline void f32_to_f16_x(_Float16 * __restrict d, const float * __restrict s, int n) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(s + i, vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(v, vl);
        __riscv_vse16_v_f16m2(d + i, h, vl);
        i += (int)vl;
    }
}



// wave 119: f16-staging head stage.  The qkv GEMMs write f16 into the
// g_YH0/g_YH1 staging pair (same buffers as the FFN gate/up staging), so the
// head pass widens the rounded values before the same rmsnorm/rope arithmetic.
// For the qk-norm path this matches the A100 qf16 path (Q/K rounded to f16
// before qk-norm/rope); for the Qwen2 bias path it is bitwise equal to the
// old fp32 staging (bias_rope_row_x rounded to f16 with vfncvt first).
static inline void qk_head_x16(const _Float16 * __restrict x16, const float * __restrict w,
                               const float * __restrict cosT, const float * __restrict sinT,
                               int pos, _Float16 * __restrict out16) {
    const int half = D_HD / 2;
    vfloat32m1_t red = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvl_e32m1((size_t)D_HD));
    int i = 0;
    while (i < D_HD) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(D_HD - i));
        vfloat16m2_t h = __riscv_vle16_v_f16m2(x16 + i, vl);
        vfloat32m4_t v = __riscv_vfwcvt_f_f_v_f32m4(h, vl);
        red = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, vl), red, vl);
        i += (int)vl;
    }
    const float r = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(red) / (float)D_HD + 1e-6f);
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(half - d));
        vfloat32m4_t a = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x16 + d, vl), vl);
        vfloat32m4_t b = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x16 + half + d, vl), vl);
        vfloat32m4_t ya = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(a, r, vl),
                                                 __riscv_vle32_v_f32m4(w + d, vl), vl);
        vfloat32m4_t yb = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(b, r, vl),
                                                 __riscv_vle32_v_f32m4(w + half + d, vl), vl);
        vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs + d, vl);
        vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn + d, vl);
        vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, cc, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, ss, vl), vl);
        vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(ya, ss, vl),
                                                 __riscv_vfmul_vv_f32m4(yb, cc, vl), vl);
        vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vl);
        vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vl);
        __riscv_vse16_v_f16m2(out16 + d, oa16, vl);
        __riscv_vse16_v_f16m2(out16 + half + d, ob16, vl);
        d += (int)vl;
    }
}

static inline void bias_rope_row_x16(const _Float16 * __restrict x16, const float * __restrict bias,
                                     const float * __restrict cosT, const float * __restrict sinT,
                                     int pos, _Float16 * __restrict out16,
                                     _Float16 * __restrict out16b) {
    const int half = D_HD / 2;
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(half - d));
        vfloat32m4_t a = __riscv_vfadd_vv_f32m4(
            __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x16 + d, vl), vl),
            __riscv_vle32_v_f32m4(bias + d, vl), vl);
        vfloat32m4_t b = __riscv_vfadd_vv_f32m4(
            __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x16 + half + d, vl), vl),
            __riscv_vle32_v_f32m4(bias + half + d, vl), vl);
        vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs + d, vl);
        vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn + d, vl);
        vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, cc, vl),
                                                 __riscv_vfmul_vv_f32m4(b, ss, vl), vl);
        vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(a, ss, vl),
                                                 __riscv_vfmul_vv_f32m4(b, cc, vl), vl);
        vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vl);
        vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vl);
        __riscv_vse16_v_f16m2(out16 + d, oa16, vl);
        __riscv_vse16_v_f16m2(out16 + half + d, ob16, vl);
        if (out16b) {
            __riscv_vse16_v_f16m2(out16b + d, oa16, vl);
            __riscv_vse16_v_f16m2(out16b + half + d, ob16, vl);
        }
        d += (int)vl;
    }
}

static inline void bias_row_x16(const _Float16 * __restrict x16, const float * __restrict bias,
                              _Float16 * __restrict out16, _Float16 * __restrict out16b) {
    int d = 0;
    while (d < D_HD) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(D_HD - d));
        vfloat32m4_t v = __riscv_vfadd_vv_f32m4(
            __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x16 + d, vl), vl),
            __riscv_vle32_v_f32m4(bias + d, vl), vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(v, vl);
        __riscv_vse16_v_f16m2(out16 + d, h, vl);
        if (out16b) __riscv_vse16_v_f16m2(out16b + d, h, vl);
        d += (int)vl;
    }
}

// wave 111: Qwen2 bias+rope head stage for the X100 qkv job.  The A100 qf16
// path rounds the per-head GEMM output to fp16, then widens it back to f32,
// adds the per-head bias, applies rope (half-split cos/sin) and rounds to
// fp16 once more (bias_rope_head16 / bias_head_f16_16 in prefill_m16.h).
// These ports run the same arithmetic on the X100 VLEN=256 vectors
// (e32m4 = 32 lanes) so the X100 qkv job can serve the Qwen2 layouts too.
static inline void bias_rope_row_x(const float * __restrict y, const float * __restrict bias,
                                   const float * __restrict cosT, const float * __restrict sinT,
                                   int pos, _Float16 * __restrict out16,
                                   _Float16 * __restrict out16b) {
    const int half = D_HD / 2;
    const float * cs = cosT + (size_t)pos * half;
    const float * sn = sinT + (size_t)pos * half;
    int d = 0;
    while (d < half) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(half - d));
        vfloat32m4_t ya = __riscv_vle32_v_f32m4(y + d, vl);
        vfloat32m4_t yb = __riscv_vle32_v_f32m4(y + half + d, vl);
        vfloat16m2_t ha0 = __riscv_vfncvt_f_f_w_f16m2(ya, vl);
        vfloat16m2_t hb0 = __riscv_vfncvt_f_f_w_f16m2(yb, vl);
        vfloat32m4_t a = __riscv_vfadd_vv_f32m4(__riscv_vfwcvt_f_f_v_f32m4(ha0, vl),
                                                __riscv_vle32_v_f32m4(bias + d, vl), vl);
        vfloat32m4_t b = __riscv_vfadd_vv_f32m4(__riscv_vfwcvt_f_f_v_f32m4(hb0, vl),
                                                __riscv_vle32_v_f32m4(bias + half + d, vl), vl);
        vfloat32m4_t cc = __riscv_vle32_v_f32m4(cs + d, vl);
        vfloat32m4_t ss = __riscv_vle32_v_f32m4(sn + d, vl);
        vfloat32m4_t oa = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, cc, vl),
                                                 __riscv_vfmul_vv_f32m4(b, ss, vl), vl);
        vfloat32m4_t ob = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(a, ss, vl),
                                                 __riscv_vfmul_vv_f32m4(b, cc, vl), vl);
        vfloat16m2_t oa16 = __riscv_vfncvt_f_f_w_f16m2(oa, vl);
        vfloat16m2_t ob16 = __riscv_vfncvt_f_f_w_f16m2(ob, vl);
        __riscv_vse16_v_f16m2(out16 + d, oa16, vl);
        __riscv_vse16_v_f16m2(out16 + half + d, ob16, vl);
        if (out16b) {
            __riscv_vse16_v_f16m2(out16b + d, oa16, vl);
            __riscv_vse16_v_f16m2(out16b + half + d, ob16, vl);
        }
        d += (int)vl;
    }
}
static inline void bias_row_x(const float * __restrict y, const float * __restrict bias,
                              _Float16 * __restrict out16, _Float16 * __restrict out16b) {
    int d = 0;
    while (d < D_HD) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(D_HD - d));
        vfloat32m4_t yy = __riscv_vle32_v_f32m4(y + d, vl);
        vfloat16m2_t h0 = __riscv_vfncvt_f_f_w_f16m2(yy, vl);
        vfloat32m4_t v = __riscv_vfadd_vv_f32m4(__riscv_vfwcvt_f_f_v_f32m4(h0, vl),
                                                __riscv_vle32_v_f32m4(bias + d, vl), vl);
        vfloat16m2_t h = __riscv_vfncvt_f_f_w_f16m2(v, vl);
        __riscv_vse16_v_f16m2(out16 + d, h, vl);
        if (out16b) __riscv_vse16_v_f16m2(out16b + d, h, vl);
        d += (int)vl;
    }
}

// ---- job dispatch / team worker -------------------------------------------
struct Job {
    int kind;             // 0 = FFN sublayer, 1 = qkv + head stage (wave 96)
    int layer;
    const float * pa;     // FFN: attention output; QKV: xb (post-attn-norm input)
    const float * fn;     // FFN: ffn_norm; QKV: attn_norm
    float * xb;
    int b0, nblk, n;
    // qkv job extras (wave 96): head stage outputs and rope tables
    const float * qn, * kn, * cosT, * sinT;
    _Float16 * pqh, * kc16, * vc16, * pkh, * pvh;
    int i0b, npad, maxT;
    // wave 111: Qwen2 bias+rope head stage (bias != 0) and per-head biases
    int bias;
    const float * bq, * bk, * bv;
    int pre_a8;           // wave 114: attention already wrote g_A8 for these blocks
};
static Job g_job;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_done_cv = PTHREAD_COND_INITIALIZER;
static pthread_barrier_t g_bar;
static unsigned g_gen = 0;
static int g_done = 0;
static bool g_quit = false;
static double g_job_t0 = 0.0, g_job_last = 0.0;
static double g_stage_ms[8] = {0.0};

static void run_team(int tid, const Job & J) {
    const int l = J.layer;
    const int OK = D_QW;
    const int b0 = J.b0;
    const int xb = J.nblk - J.b0;
    const int nvalid = J.n - 16 * b0;
    double st_t = now_ms();
#define XSTAGE(k) do { if (tid == 0) { const double tn = now_ms(); g_stage_ms[k] += tn - st_t; st_t = tn; } } while (0)
    // A. quantize pa rows (zero-pad partial block).  wave 114: skipped when
    // the attention epilogue already wrote the X100 A8 blocks (J.pre_a8).
    if (!J.pre_a8) {
        for (int rbi = tid; rbi < xb * 16; rbi += NW) {
            const int b = rbi >> 4, r = rbi & 15;
            const int i0 = 16 * (b0 + b);
            int m = J.n - i0;
            if (m > 16) m = 16;
            a8_set_row(g_A8 + (size_t)b * D_A8STRIDE, OK, r,
                       J.pa + (size_t)(i0 + r) * OK, r < m);
        }
        pthread_barrier_wait(&g_bar);
        XSTAGE(0);
    }
    // B. o_proj GEMM (N=HID, K=NH*HD); wave 96 matrix indices 3..6
    team_gemm_multi_res(g_A8, (const uint8_t *)g_W[l][3], D_HID, OK,
                        J.xb + (size_t)(16 * b0) * D_HID, (size_t)16 * D_HID, nvalid, tid, xb);
    pthread_barrier_wait(&g_bar);
    XSTAGE(1);
    // C. residual add into xb + ffn rmsnorm + quantize (K=HID)
    for (int rbi = tid; rbi < xb * 16; rbi += NW) {
        const int b = rbi >> 4, r = rbi & 15;
        const int i0 = 16 * (b0 + b);
        int m = J.n - i0;
        if (m > 16) m = 16;
        uint8_t * a8b = g_A8 + (size_t)b * D_A8STRIDE;
        if (r < m) {
            float * xr = J.xb + (size_t)(i0 + r) * D_HID;
            float ss = 0.0f;
            for (int j = 0; j < D_HID; ++j) {
                const float v = xr[j];
                ss += v * v;
            }
            const float rstd = 1.0f / sqrtf(ss / (float)D_HID + 1e-6f);
            float hr[XHIDMAX];
            for (int j = 0; j < D_HID; ++j) hr[j] = xr[j] * rstd * J.fn[j];
            a8_set_row(a8b, D_HID, r, hr, 1);
        } else {
            a8_set_row(a8b, D_HID, r, nullptr, 0);
        }
    }
    pthread_barrier_wait(&g_bar);
    XSTAGE(2);
    // D. gate and up GEMMs (N=FF, K=HID); wave 106 default writes the f16
    // staging pair g_YH0/g_YH1 (half the write + silu read traffic).
    if (g_yf16) {
        team_gemm_multi_f16(g_A8, (const uint8_t *)g_W[l][4], D_FF, D_HID, g_YH0, tid, xb);
        team_gemm_multi_f16(g_A8, (const uint8_t *)g_W[l][5], D_FF, D_HID, g_YH1, tid, xb);
    } else {
        team_gemm_multi(g_A8, (const uint8_t *)g_W[l][4], D_FF, D_HID, g_Y0, tid, xb);
        team_gemm_multi(g_A8, (const uint8_t *)g_W[l][5], D_FF, D_HID, g_Y1, tid, xb);
    }
    pthread_barrier_wait(&g_bar);
    XSTAGE(3);
    // E+F (wave 105): fused silu(gate) * up + mid quantize.  The silu row goes
    // into a per-thread L1-resident scratch (g_S) and is quantized straight to
    // A8, dropping the Y0 write + re-read (2 x 16 x FF x 4 bytes per block) and
    // one barrier.  Same per-element arithmetic as the separate stages
    // (bitwise equal).
    for (int rbi = tid; rbi < xb * 16; rbi += NW) {
        const int b = rbi >> 4, r = rbi & 15;
        const int i0 = 16 * (b0 + b);
        int m = J.n - i0;
        if (m > 16) m = 16;
        uint8_t * a8b = g_A8 + (size_t)b * D_A8STRIDE;
        if (r < m) {
            const size_t off = (size_t)b * D_YSTRIDE + (size_t)r * D_FF;
            float * sr = g_S + (size_t)tid * D_FF;
            if (g_yf16) silu_mul_row_f16(g_YH0 + off, g_YH1 + off, sr, D_FF);
            else silu_mul_row(g_Y0 + off, g_Y1 + off, sr, D_FF);
            a8_set_row(a8b, D_FF, r, sr, 1);
        } else {
            a8_set_row(a8b, D_FF, r, nullptr, 0);
        }
    }
    pthread_barrier_wait(&g_bar);
    XSTAGE(4);
    XSTAGE(5);   // stage 5 retired into 4
    // G. down GEMM (N=HID, K=FF)
    team_gemm_multi_res(g_A8, (const uint8_t *)g_W[l][6], D_HID, D_FF,
                        J.xb + (size_t)(16 * b0) * D_HID, (size_t)16 * D_HID, nvalid, tid, xb);
    pthread_barrier_wait(&g_bar);
    XSTAGE(6);
    // wave 121: stage H (residual add) retired into the down GEMM store
    // (m8n8_scatter_add), like the o_proj store above.
#undef XSTAGE
}

static double g_qbusy_ms = 0.0;
static long g_qblocks = 0;
static double g_qstage_ms[4] = {0.0};   // 0 norm+quant, 1 Q gemm, 2 K gemm, 3 V gemm

// wave 96: X100 qkv job: attn_norm+quant rows, then Q/K/V int8 GEMMs into the
// host fp32 staging buffers g_Y0 (q, N=QW), g_Y1 (k, N=KW) and g_Y1 + VOFF
// (v, N=KW, block stride YSTRIDE).  The A100 head-only kernel then applies
// qk-norm+rope and writes the f16 head-major homes.
static void run_qkv(int tid, const Job & J) {
    const int l = J.layer;
    const int b0 = J.b0;
    const int xb = J.nblk - J.b0;
    const int n = J.n;
    double st_t = now_ms();
#define QSTAGE(k) do { if (tid == 0) { const double tn = now_ms(); g_qstage_ms[k] += tn - st_t; st_t = tn; } } while (0)
    static __thread float hrow[XHIDMAX];
    for (int rbi = tid; rbi < xb * 16; rbi += NW) {
        const int b = rbi >> 4, r = rbi & 15;
        const int i0 = 16 * (b0 + b);
        int m = n - i0;
        if (m > 16) m = 16;
        if (r < m) {
            rmsnorm_row_x(J.pa + (size_t)(i0 + r) * D_HID, J.fn, hrow, D_HID);
            a8_set_row(g_A8 + (size_t)b * D_A8STRIDE, D_HID, r, hrow, 1);
        } else {
            a8_set_row(g_A8 + (size_t)b * D_A8STRIDE, D_HID, r, nullptr, 0);
        }
    }
    pthread_barrier_wait(&g_bar);
    QSTAGE(0);
    // wave 119: f16 staging (g_YH0/g_YH1) for the Q/K/V GEMM outputs; the head
    // stage widens the rounded values before the same arithmetic.
    const int use16 = ((size_t)D_YSTRIDE >= (size_t)16 * (size_t)D_QW) &&
                      ((size_t)D_YSTRIDE >= (size_t)16 * (size_t)(2 * D_KW));
    if (use16) {
        team_gemm_multi_f16(g_A8, (const uint8_t *)g_W[l][0], D_QW, D_HID, g_YH0, tid, xb);
        QSTAGE(1);
        team_gemm_multi_f16(g_A8, (const uint8_t *)g_W[l][1], D_KW, D_HID, g_YH1, tid, xb);
        team_gemm_multi_f16(g_A8, (const uint8_t *)g_W[l][2], D_KW, D_HID, g_YH1 + D_VOFF, tid, xb);
    } else {
        team_gemm_multi(g_A8, (const uint8_t *)g_W[l][0], D_QW, D_HID, g_Y0, tid, xb);
        QSTAGE(1);
        team_gemm_multi(g_A8, (const uint8_t *)g_W[l][1], D_KW, D_HID, g_Y1, tid, xb);
        team_gemm_multi(g_A8, (const uint8_t *)g_W[l][2], D_KW, D_HID, g_Y1 + D_VOFF, tid, xb);
    }
    pthread_barrier_wait(&g_bar);
    QSTAGE(2);
    const int nqt = xb * 16 * D_NH;
    if (J.bias == 0) {
        for (int t = tid; t < nqt; t += NW) {
            const int h = t % D_NH, rr = t / D_NH, r = rr & 15, b = rr >> 4;
            const int i0 = 16 * (b0 + b);
            int m = n - i0;
            if (m > 16) m = 16;
            _Float16 * dst = J.pqh + ((size_t)h * J.npad + i0 + r) * D_HD;
            if (r < m) {
                if (use16)
                    qk_head_x16(g_YH0 + (size_t)b * D_YSTRIDE + (size_t)r * D_QW + h * D_HD,
                                J.qn, J.cosT, J.sinT, i0 + r, dst);
                else
                    qk_head_x(g_Y0 + (size_t)b * D_YSTRIDE + (size_t)r * D_QW + h * D_HD,
                              J.qn, J.cosT, J.sinT, i0 + r, dst);
            }
            else
                memset(dst, 0, D_HD * sizeof(_Float16));
        }
        const int nkt = xb * 16 * D_NKV;
        for (int t = tid; t < nkt; t += NW) {
            const int h = t % D_NKV, rr = t / D_NKV, r = rr & 15, b = rr >> 4;
            const int i0 = 16 * (b0 + b);
            int m = n - i0;
            if (m > 16) m = 16;
            _Float16 * dk = J.kc16 + (((size_t)l * D_NKV + h) * J.maxT + i0 + r) * D_HD;
            _Float16 * dv = J.vc16 + (((size_t)l * D_NKV + h) * J.maxT + i0 + r) * D_HD;
            if (r < m) {
                if (use16) {
                    qk_head_x16(g_YH1 + (size_t)b * D_YSTRIDE + (size_t)r * D_KW + h * D_HD,
                                J.kn, J.cosT, J.sinT, i0 + r, dk);
                    memcpy(dv, g_YH1 + (size_t)b * D_YSTRIDE + D_VOFF + (size_t)r * D_KW + h * D_HD,
                           D_HD * sizeof(_Float16));
                } else {
                    qk_head_x(g_Y1 + (size_t)b * D_YSTRIDE + (size_t)r * D_KW + h * D_HD,
                              J.kn, J.cosT, J.sinT, i0 + r, dk);
                    f32_to_f16_x(dv, g_Y1 + (size_t)b * D_YSTRIDE + D_VOFF + (size_t)r * D_KW + h * D_HD, D_HD);
                }
                if (J.pkh) memcpy(J.pkh + ((size_t)h * J.npad + i0 + r) * D_HD, dk, D_HD * sizeof(_Float16));
                if (J.pvh) memcpy(J.pvh + ((size_t)h * J.npad + i0 + r) * D_HD, dv, D_HD * sizeof(_Float16));
            } else {
                memset(dk, 0, D_HD * sizeof(_Float16));
                memset(dv, 0, D_HD * sizeof(_Float16));
                if (J.pkh) memset(J.pkh + ((size_t)h * J.npad + i0 + r) * D_HD, 0, D_HD * sizeof(_Float16));
                if (J.pvh) memset(J.pvh + ((size_t)h * J.npad + i0 + r) * D_HD, 0, D_HD * sizeof(_Float16));
            }
        }
    } else {
        // wave 111: Qwen2 bias+rope head stage (same arithmetic as the A100
        // qf16 bias_rope_head16_blk / bias_head_f16_16_blk paths).
        for (int t = tid; t < nqt; t += NW) {
            const int h = t % D_NH, rr = t / D_NH, r = rr & 15, b = rr >> 4;
            const int i0 = 16 * (b0 + b);
            int m = n - i0;
            if (m > 16) m = 16;
            _Float16 * dst = J.pqh + ((size_t)h * J.npad + i0 + r) * D_HD;
            if (r < m) {
                if (use16)
                    bias_rope_row_x16(g_YH0 + (size_t)b * D_YSTRIDE + (size_t)r * D_QW + h * D_HD,
                                      J.bq + (size_t)h * D_HD, J.cosT, J.sinT, i0 + r, dst, nullptr);
                else
                    bias_rope_row_x(g_Y0 + (size_t)b * D_YSTRIDE + (size_t)r * D_QW + h * D_HD,
                                    J.bq + (size_t)h * D_HD, J.cosT, J.sinT, i0 + r, dst, nullptr);
            }
            else
                memset(dst, 0, D_HD * sizeof(_Float16));
        }
        const int nkt = xb * 16 * D_NKV;
        for (int t = tid; t < nkt; t += NW) {
            const int h = t % D_NKV, rr = t / D_NKV, r = rr & 15, b = rr >> 4;
            const int i0 = 16 * (b0 + b);
            int m = n - i0;
            if (m > 16) m = 16;
            _Float16 * dk = J.kc16 + (((size_t)l * D_NKV + h) * J.maxT + i0 + r) * D_HD;
            _Float16 * dv = J.vc16 + (((size_t)l * D_NKV + h) * J.maxT + i0 + r) * D_HD;
            _Float16 * ko = J.pkh ? J.pkh + ((size_t)h * J.npad + i0 + r) * D_HD : nullptr;
            _Float16 * vo = J.pvh ? J.pvh + ((size_t)h * J.npad + i0 + r) * D_HD : nullptr;
            if (r < m) {
                if (use16) {
                    bias_rope_row_x16(g_YH1 + (size_t)b * D_YSTRIDE + (size_t)r * D_KW + h * D_HD,
                                      J.bk + (size_t)h * D_HD, J.cosT, J.sinT, i0 + r,
                                      ko ? ko : dk, dk);
                    bias_row_x16(g_YH1 + (size_t)b * D_YSTRIDE + D_VOFF + (size_t)r * D_KW + h * D_HD,
                                 J.bv + (size_t)h * D_HD, vo ? vo : dv, dv);
                } else {
                    bias_rope_row_x(g_Y1 + (size_t)b * D_YSTRIDE + (size_t)r * D_KW + h * D_HD,
                                    J.bk + (size_t)h * D_HD, J.cosT, J.sinT, i0 + r,
                                    ko ? ko : dk, dk);
                    bias_row_x(g_Y1 + (size_t)b * D_YSTRIDE + D_VOFF + (size_t)r * D_KW + h * D_HD,
                               J.bv + (size_t)h * D_HD, vo ? vo : dv, dv);
                }
            } else {
                memset(dk, 0, D_HD * sizeof(_Float16));
                memset(dv, 0, D_HD * sizeof(_Float16));
                if (ko) memset(ko, 0, D_HD * sizeof(_Float16));
                if (vo) memset(vo, 0, D_HD * sizeof(_Float16));
            }
        }
    }
    QSTAGE(3);
#undef QSTAGE
}

static void * worker_main(void * arg) {
    const int tid = (int)(intptr_t)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(tid, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);
    unsigned seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mu);
        while (g_gen == seen && !g_quit) pthread_cond_wait(&g_cv, &g_mu);
        if (g_quit) {
            pthread_mutex_unlock(&g_mu);
            break;
        }
        seen = g_gen;
        const Job J = g_job;
        pthread_mutex_unlock(&g_mu);
        if (J.kind == 1) run_qkv(tid, J); else run_team(tid, J);
        pthread_mutex_lock(&g_mu);
        g_done++;
        if (g_done == NW) {
            g_job_last = now_ms() - g_job_t0;
            pthread_cond_signal(&g_done_cv);
        }
        pthread_mutex_unlock(&g_mu);
    }
    return nullptr;
}

static void ensure_pool() {
    if (const char * e = getenv("TL_PREFILL_X100_DCHUNK")) g_dchunk = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100_DKC")) g_dkc = atoi(e);
    if (const char * e = getenv("TL_PREFILL_X100_DP")) g_dpanel = atoi(e);
    if (const char * e = getenv("TL_PREFILL_X100_YF16")) g_yf16 = atoi(e) ? 1 : 0;
    if (const char * e = getenv("TL_PREFILL_X100_P16")) g_pq16 = atoi(e) ? 1 : 0;
    static bool started = false;
    if (started) return;
    pthread_barrier_init(&g_bar, nullptr, NW);
    pthread_t th[NW];
    for (int t = 0; t < NW; ++t) {
        pthread_create(&th[t], nullptr, worker_main, (void *)(intptr_t)t);
        pthread_detach(th[t]);
    }
    started = true;
}

static void start(int layer, const float * pa, const float * fn, float * xb,
           int b0, int nblk, int n, int pre_a8 = 0) {
    if (!g_ready) return;
    if (nblk - b0 > XMAX) return;
    if (const char * e = getenv("TL_PREFILL_X100_DRY")) {
        if (atoi(e)) b0 = nblk;   // debug: A100 skips the blocks, X100 does nothing
    }
    pthread_mutex_lock(&g_mu);
    g_job = Job{0, layer, pa, fn, xb, b0, nblk, n, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, pre_a8};
    g_done = 0;
    g_job_t0 = now_ms();
    g_gen++;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
}

static void start_qkv(int layer, const float * xb, const float * an, int b0, int nblk, int n,
                      const float * qn, const float * kn, const float * cosT, const float * sinT,
                      _Float16 * pqh, _Float16 * kc16, _Float16 * vc16, int i0b, int npad, int maxT,
                      _Float16 * pkh = nullptr, _Float16 * pvh = nullptr,
                      int bias = 0, const float * bq = nullptr, const float * bk = nullptr,
                      const float * bv = nullptr) {
    if (!g_qready) return;
    if (nblk - b0 > XMAX) return;
    pthread_mutex_lock(&g_mu);
    g_job = Job{1, layer, xb, an, nullptr, b0, nblk, n,
                qn, kn, cosT, sinT, pqh, kc16, vc16, pkh, pvh, i0b, npad, maxT,
                bias, bq, bk, bv, 0};
    g_done = 0;
    g_job_t0 = now_ms();
    g_gen++;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
}

static void wait() {
    if (!g_qready) return;
    pthread_mutex_lock(&g_mu);
    while (g_done < NW) pthread_cond_wait(&g_done_cv, &g_mu);
    const int done_blocks = g_job.nblk - g_job.b0;
    if (g_job.kind == 1) {
        g_qbusy_ms += g_job_last;
        g_qblocks += done_blocks;
    } else {
        g_busy_ms += g_job_last;
        g_blocks += done_blocks;
    }
    pthread_mutex_unlock(&g_mu);
}

static inline float * y0() { return g_Y0; }
static inline float * y1() { return g_Y1; }
static inline void qkv_stats(double * out) {
    out[0] = g_qbusy_ms;
    out[1] = (double)g_qblocks;
    for (int i = 0; i < 4; ++i) out[2 + i] = g_qstage_ms[i];
}

static void stage_ms(double * out) {
    for (int i = 0; i < 8; ++i) out[i] = g_stage_ms[i];
}

}  // namespace x100ffn

#endif  // X100_FFN_H
