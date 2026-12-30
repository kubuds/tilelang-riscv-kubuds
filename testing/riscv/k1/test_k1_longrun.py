#!/usr/bin/env python3
"""T11: long-run stability on K1.

Two modes, selected with ``--mode``:

  gemm : loop the 512^3 RVV GEMM kernel for --minutes, printing one line per
         round (throughput, max rel error, cluster temperatures, load).
  llm  : loop the Qwen3-0.6B decode path for --minutes and print decode tok/s
         per run.

At the end it prints a summary with first-quarter vs last-quarter mean, so a
thermal/clock drift shows up as a negative delta.  The script never aborts on
a single slow round; it aborts (non-zero exit) on a correctness failure.

    OMP_NUM_THREADS=8 python3 testing/riscv/k1/test_k1_longrun.py --mode gemm --minutes 30
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

import tilelang
from tilelang import tvm
from tilelang.riscv.targets import target_config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def temps() -> list[float]:
    out = []
    for z in ("thermal_zone2", "thermal_zone3", "thermal_zone0"):
        try:
            with open(f"/sys/class/thermal/{z}/temp") as fh:
                out.append(int(fh.read()) / 1000.0)
        except OSError:
            out.append(float("nan"))
    return out


def fmt_temps(t: list[float]) -> str:
    return " ".join(f"{v:.0f}C" for v in t)


def run_gemm(args) -> int:
    from test_k1_gemm import kernel

    M = N = K = args.size
    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K), dtype=np.float32)
    b = rng.standard_normal((K, N), dtype=np.float32)
    ref = a @ b
    with tvm.target.Target(target_config("k1")):
        f = tilelang.compile(kernel(M, N, K, 128, 128, 128), -1, execution_backend="tvm_ffi")
    f(a, b)  # warm-up
    flop = 2 * M * N * K / 1e9
    reps = args.reps

    rates: list[float] = []
    t_start = time.time()
    t_end = t_start + args.minutes * 60
    r = 0
    bad = 0
    while time.time() < t_end:
        r += 1
        w_end = min(t_end, time.time() + args.window)
        w_best = 1e9
        w_n = 0
        w_rates: list[float] = []
        while time.time() < w_end or w_n < reps:
            t = time.time()
            c = f(a, b)
            dt = time.time() - t
            w_best = min(w_best, dt)
            w_rates.append(flop / dt)
            w_n += 1
        rel = float(np.abs(c - ref).max() / max(float(np.abs(ref).max()), 1e-6))
        if rel > 1e-3:
            bad += 1
        gflops = flop / w_best
        rates.append(gflops)
        tt = temps()
        print(f"t+{(time.time() - t_start) / 60:5.1f}min  n={w_n:4d}  {w_best * 1e3:7.1f} ms  "
              f"{gflops:5.2f} GFLOP/s (mean {float(np.mean(w_rates)):5.2f})  "
              f"maxrel {rel:.2e}  load {os.getloadavg()[0]:.2f}  {fmt_temps(tt)}", flush=True)

    q = max(1, len(rates) // 4)
    first = float(np.mean(rates[:q]))
    last = float(np.mean(rates[-q:]))
    print(f"== SUMMARY gemm windows={len(rates)} minutes={args.minutes} "
          f"first-quarter {first:.2f} GFLOP/s  last-quarter {last:.2f} GFLOP/s  "
          f"delta {(last - first) / first * 100:+.1f}%  "
          f"min {min(rates):.2f}  max {max(rates):.2f}  errors={bad}")
    return 0 if bad == 0 else 1


def run_llm(args) -> int:
    from tilelang.riscv.llm.engine import Engine, load_tokenizer

    tok = load_tokenizer(args.tokenizer)
    eng = Engine(args.blob, maxseq=512)
    ids = tok.encode(args.prompt).ids
    rates: list[float] = []
    t_end = time.time() + args.minutes * 60
    r = 0
    while time.time() < t_end:
        r += 1
        out, dt = eng.generate(ids, args.n, eos=(151645, 151643))
        rate = max(1, len(out)) / max(1e-9, eng.last_decode_s)
        rates.append(rate)
        print(f"run {r:3d}  {len(out)} tok  prefill {eng.last_prefill_s * 1e3:.0f} ms  "
              f"decode {rate:.2f} tok/s  load {os.getloadavg()[0]:.2f}  {fmt_temps(temps())}",
              flush=True)
        del out
    q = max(1, len(rates) // 4)
    first = float(np.mean(rates[:q]))
    last = float(np.mean(rates[-q:]))
    print(f"== SUMMARY llm runs={len(rates)} minutes={args.minutes} "
          f"first-quarter {first:.2f} tok/s  last-quarter {last:.2f} tok/s  "
          f"delta {(last - first) / first * 100:+.1f}%  "
          f"min {min(rates):.2f}  max {max(rates):.2f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gemm", "llm"), default="gemm")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--window", type=float, default=60.0,
                    help="seconds per reporting window (gemm mode)")
    ap.add_argument("--blob", default=os.path.expanduser("~/models/qwen3-0.6b-q8.bin"))
    ap.add_argument("--tokenizer", default=os.path.expanduser("~/models/tokenizer.json"))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()

    print(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} mode={args.mode} "
          f"omp={os.environ.get('OMP_NUM_THREADS', '-')}", flush=True)
    rc = run_gemm(args) if args.mode == "gemm" else run_llm(args)
    print(f"end   {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
