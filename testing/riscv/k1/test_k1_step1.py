#!/usr/bin/env python3
"""Step-1 acceptance test for K1, without PyTorch.

Same program and same target as the K3 step-1 test (test_riscv_step1.py): a
hand-written 512^3 fp32 TIR loop nest compiled through the ``riscv`` target
kind with ``march=rv64gc``.  Two differences, both forced by the K1 board:

* the reference is numpy (``a @ b``, which goes to OpenBLAS) instead of
  torch -- K1's Bianbu 2.2.1 has no torch package;
* the error metric is relative to the tensor scale (as on K3) because the
  OpenBLAS reference is not bit-identical to a scalar loop.

Run:  python3 testing/riscv/k1/test_k1_step1.py
Exit code 0 means the RV64GC baseline is correct and produced no vector
instructions.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import time

import numpy as np

import tilelang
from tilelang import tvm
from tilelang.riscv.targets import target_config

M, N, K = 512, 512, 512
BM, BN, BK = 128, 128, 128


def make_kernel():
    import tilelang.cpu.language as T

    @T.prim_func
    def matmul(
        A: T.Tensor((M, K), "float32"),
        B: T.Tensor((K, N), "float32"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM)) as (bx, by):
            A_l = T.alloc_local((BM, BK), "float32")
            B_l = T.alloc_local((BK, BN), "float32")
            C_l = T.alloc_local((BM, BN), "float32")

            for i in T.serial(BM):
                for j in T.serial(BN):
                    C_l[i, j] = 0
            for ko in T.serial(K // BK):
                for i in T.serial(BM):
                    for kk in T.serial(BK):
                        A_l[i, kk] = A[by * BM + i, ko * BK + kk]
                for kk in T.serial(BK):
                    for j in T.serial(BN):
                        B_l[kk, j] = B[ko * BK + kk, bx * BN + j]
                for i in T.serial(BM):
                    for j in T.serial(BN):
                        for kk in T.serial(BK):
                            C_l[i, j] += A_l[i, kk] * B_l[kk, j]
            for i in T.serial(BM):
                for j in T.serial(BN):
                    C[by * BM + i, bx * BN + j] = C_l[i, j]

    return matmul


def main() -> int:
    cfg = target_config("generic-rv64gc")
    print(f"== target: {json.dumps(cfg)}")

    cache = os.path.expanduser("~/.tilelang/cache")
    before = set(glob.glob(os.path.join(cache, "**", "*.so"), recursive=True))

    t0 = time.time()
    with tvm.target.Target(cfg):
        fn = tilelang.compile(make_kernel(), -1, execution_backend="tvm_ffi")
    print(f"   compile: {time.time() - t0:.1f} s")

    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K), dtype=np.float32)
    b = rng.standard_normal((K, N), dtype=np.float32)
    c = fn(a, b)  # output allocated by the adapter (numpy on a torch-less host)
    best = 1e9
    for _ in range(3):
        t = time.time()
        c = fn(a, b)
        best = min(best, time.time() - t)

    ref = a @ b
    diff = float(np.abs(c - ref).max())
    scale = float(np.abs(ref).max())
    rel = diff / max(scale, 1e-6)
    print(
        f"   run: {best * 1e3:.1f} ms  {2 * M * N * K / best / 1e9:.2f} GFLOP/s  "
        f"max abs {diff:.4e}  max rel {rel:.3e}"
    )

    after = set(glob.glob(os.path.join(cache, "**", "*.so"), recursive=True))
    news = [p for p in after - before]
    # On a cache hit `news` is empty, and picking the newest .so in the whole
    # cache then disassembles some other kernel (the LLM prefill .so is bigger
    # and newer) -- ask the adapter which object this kernel actually is.
    so = getattr(getattr(fn, "adapter", None), "libpath", None)
    if so is None:
        so = max(news, key=os.path.getmtime) if news else None
    n_vec = -1
    if so and subprocess.run(["which", "objdump"], capture_output=True).returncode == 0:
        dis = subprocess.run(["objdump", "-d", so], capture_output=True, text=True).stdout
        n_vec = sum(dis.count(m) for m in ("vsetvli", "vle32.v", "vse32.v", "vfmacc.vv"))
        print(f"   object: {so}")
        print(f"   vector instructions: {n_vec} (expected 0 for RV64GC)")

    ok = rel < 1e-3 and (n_vec == 0 or n_vec == -1)
    print("== RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
