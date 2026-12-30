#!/usr/bin/env python3
"""T10: cold-vs-hot cache re-test for the K1 RVV GEMM path.

The same 512^3 fp32 kernel as T5 is timed twice at a fixed thread count:

  cold : immediately after a 64 MB eviction buffer has been touched, so A/B/C
         are pushed out of the 32 KB L1D / 512 KB L2.
  hot  : back-to-back repeats, best-of-N (this is the number T5 reports).

The whole cold/hot pair is repeated for several rounds and the load average is
printed with each round, so the run can be shown to have been on an idle board
(no other job sharing the 8 cores).

    OMP_NUM_THREADS=8 python3 testing/riscv/k1/test_k1_coldhot.py 512 3
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

import tilelang
from tilelang import tvm
from tilelang.riscv.targets import target_config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_k1_gemm import kernel  # noqa: E402  (same kernel as T3/T4/T5)


def temp_c() -> str:
    out = []
    for z in ("thermal_zone2", "thermal_zone3", "thermal_zone0"):
        p = f"/sys/class/thermal/{z}/temp"
        try:
            with open(p) as fh:
                out.append(f"{z.replace('thermal_zone', 'z')}={int(fh.read()) / 1000:.0f}C")
        except OSError:
            pass
    return " ".join(out)


def main() -> int:
    M = N = K = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    reps = int(os.environ.get("T10_REPS", "5"))

    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K), dtype=np.float32)
    b = rng.standard_normal((K, N), dtype=np.float32)
    ref = a @ b

    print(f"{M}^3 fp32, target {target_config('k1')} "
          f"omp={os.environ.get('OMP_NUM_THREADS', '-')} rounds={rounds} reps={reps}", flush=True)
    t0 = time.time()
    with tvm.target.Target(target_config("k1")):
        f = tilelang.compile(kernel(M, N, K, 128, 128, 128), -1, execution_backend="tvm_ffi")
    print(f"build {time.time() - t0:.1f}s", flush=True)

    evict = np.ones(64 * 1024 * 1024 // 4, dtype=np.float32)
    flop = 2 * M * N * K / 1e9

    c = f(a, b)  # warm-up call (not timed)
    for r in range(rounds):
        evict += 1.0  # push A/B/C out of L1D/L2
        t = time.time()
        c = f(a, b)
        cold = time.time() - t

        hot = 1e9
        for _ in range(reps):
            t = time.time()
            c = f(a, b)
            hot = min(hot, time.time() - t)

        rel = float(np.abs(c - ref).max() / max(float(np.abs(ref).max()), 1e-6))
        ld = os.getloadavg()
        print(f"round {r + 1}: cold {cold * 1e3:7.1f} ms ({flop / cold:5.2f} GFLOP/s)  "
              f"hot {hot * 1e3:7.1f} ms ({flop / hot:5.2f} GFLOP/s)  "
              f"hot/cold {hot / cold:.2f}  maxrel {rel:.2e}  "
              f"loadavg {ld[0]:.2f}  {temp_c()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
