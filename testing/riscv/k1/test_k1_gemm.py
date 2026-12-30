#!/usr/bin/env python3
"""T.gemm benchmark for K1: scalar nest vs in-tree RVV vs OpenBLAS.

All three lowerings come from the same kernel; only the target attributes
change (``rvv=True`` / ``blas="openblas"``), so the numbers isolate the GEMM
lowering.  Nothing here imports torch: the reference is numpy (OpenBLAS), and
the K1 board has no torch anyway.

Thread counts come from the environment (OMP_NUM_THREADS for the RVV/scalar
paths, OPENBLAS_NUM_THREADS for cblas) and are read once per process, so the
caller sweeps by launching this script once per thread count:

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 testing/riscv/k1/test_k1_gemm.py 512
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.riscv.targets import target_config


def kernel(M, N, K, BM, BN, BK):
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


def run(label: str, cfg: dict, M: int, N: int, K: int, a, b, ref) -> float:
    BM = BN = BK = 128
    t0 = time.time()
    with tvm.target.Target(cfg):
        f = tilelang.compile(kernel(M, N, K, BM, BN, BK), -1, execution_backend="tvm_ffi")
    build = time.time() - t0

    c = f(a, b)  # warm up
    best = 1e9
    for _ in range(3):
        t = time.time()
        c = f(a, b)
        best = min(best, time.time() - t)
    diff = float(np.abs(c - ref).max())
    scale = float(np.abs(ref).max())
    rel = diff / max(scale, 1e-6)
    print(
        f"{label:16s} build {build:5.1f}s  {best * 1e3:8.1f} ms  "
        f"{2 * M * N * K / best / 1e9:6.2f} GFLOP/s  max rel {rel:.2e}  "
        f"threads omp={os.environ.get('OMP_NUM_THREADS', '-')} "
        f"openblas={os.environ.get('OPENBLAS_NUM_THREADS', '-')}",
        flush=True,
    )
    return rel


def main() -> int:
    M = N = K = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K), dtype=np.float32)
    b = rng.standard_normal((K, N), dtype=np.float32)
    ref = a @ b

    base = target_config("k1")
    print(f"{M}^3 fp32, tiles 128^3, target {json.dumps(base)}")
    ok = True
    ok &= run("scalar", {**base, "rvv": False}, M, N, K, a, b, ref) < 1e-3
    ok &= run("rvv", base, M, N, K, a, b, ref) < 1e-3
    lib = os.environ.get("TL_RISCV_OPENBLAS") or "/usr/lib/riscv64-linux-gnu/libopenblas.so.0"
    if os.path.exists(lib):
        ok &= run("openblas", {**base, "blas": "openblas"}, M, N, K, a, b, ref) < 1e-3
    else:
        print(f"openblas         skipped (no {lib}; set TL_RISCV_OPENBLAS)")
    print("== RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
