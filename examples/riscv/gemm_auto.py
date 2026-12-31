"""Run a fp32 GEMM on the RISC-V board you are sitting at.

This is the smallest program that exercises the RISC-V backend end to end:
resolve the board's target preset, compile one T.gemm kernel for it, run it
against a numpy reference and report throughput.

    python3 examples/riscv/gemm_auto.py            # 512^3, threads from env
    OMP_NUM_THREADS=8 python3 examples/riscv/gemm_auto.py 1024

On a board without torch the kernel returns numpy arrays, so nothing here
imports torch.  Add ``blas="openblas"`` to the target dict to route the GEMM
through cblas instead of the in-tree RVV template.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.riscv import target_config, validate_target


def gemm_kernel(M: int, N: int, K: int, BM: int = 128, BN: int = 128, BK: int = 128):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), "float32"),
        B: T.Tensor((K, N), "float32"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM)) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float32")
            B_s = T.alloc_shared((BK, BN), "float32")
            C_l = T.alloc_fragment((BM, BN), "float32")
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=1):
                T.copy(A[by * BM, ko * BK], A_s)
                T.copy(B[ko * BK, bx * BN], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * BM, bx * BN])

    return gemm


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512

    cfg = target_config("auto")
    for note in validate_target(cfg):
        print(f"note: {note}")
    print(f"target: {cfg}  (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')})")

    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    ref = a @ b

    t0 = time.time()
    # A bare "riscv" resolves to this board's preset through the target
    # normalizer (tilelang/riscv/target.py); the dict above only prints the
    # values that get used.
    with tvm.target.Target(cfg):
        kernel = tilelang.compile(gemm_kernel(n, n, n), -1, target="riscv", execution_backend="tvm_ffi")
    print(f"compiled in {time.time() - t0:.1f}s")

    kernel(a, b)  # warm up (loads the shared object)
    best = min(_timed(kernel, a, b) for _ in range(3))
    c = kernel(a, b)
    rel = float(np.abs(c - ref).max() / max(float(np.abs(ref).max()), 1e-6))
    gflops = 2 * n**3 / best / 1e9
    print(f"{n}^3 fp32: {best * 1e3:.1f} ms, {gflops:.2f} GFLOP/s, max rel error {rel:.2e}")
    ok = rel < 1e-3
    print("== RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _timed(kernel, a, b) -> float:
    t0 = time.time()
    kernel(a, b)
    return time.time() - t0


if __name__ == "__main__":
    raise SystemExit(main())
