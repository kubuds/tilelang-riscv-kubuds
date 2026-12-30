#!/usr/bin/env python3
"""w138: X100 host-helper throughput state check.

Reference numbers are the wave-125 w125_probe values (K3, 2026-12-28):
  qwen17 gate 6144x2048 P=32 790-808 GFLOPS, qwen25 gate 727, qwen4 gate
  rgo+P=8 648, llama gate rgo+P=6 597.  The engine X100 FFN job cost scales
  with this throughput.  On 2026-12-30 evening the board entered a state
  where these shapes measure ~0.72x while single-thread vmadot and the A100
  phases stay unchanged (the wave-128 transient signature).  Run this
  before trusting any X100 A/B in a wave; a DEGRADED result means the
  X100-assisted timings are not comparable to the recorded baselines.
"""
import argparse, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARCH = "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb_xsmtvdotii"
SHAPES = [
    ("qwen17 gate 6144x2048", "2048 16 8 6144 28 0 6144 2048 8 10 0 4 16 0 0", 795.0),
    ("qwen25 gate 11008x2048", "2048 16 2 11008 36 0 11008 2048 8 10 0 4 16 0 0", 727.0),
    ("qwen4 gate 9728x2560 rgo", "2560 32 8 9728 36 0 9728 2560 8 10 1 4 16 0 0", 648.0),
    ("llama gate 8192x3072 rgo", "3072 24 8 8192 28 0 8192 3072 8 10 1 4 16 0 0", 597.0),
]

def build(binp):
    src = os.path.join(REPO, "bench", "w125_probe.cpp")
    cmd = ["g++", "-O3", "-ffast-math", "-pthread", "-march=" + MARCH, "-I" + REPO, src, "-o", binp]
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/tmp/w138_x100_probe")
    ap.add_argument("--threshold", type=float, default=0.85)
    a = ap.parse_args()
    src = os.path.join(REPO, "bench", "w125_probe.cpp")
    if (not os.path.exists(a.bin)) or os.path.getmtime(a.bin) < os.path.getmtime(src):
        build(a.bin)
    worst = 9.0
    for name, args, ref in SHAPES:
        out = subprocess.run([a.bin] + args.split(), capture_output=True, text=True).stdout
        lines = [l for l in out.splitlines() if "GFLOPS" in l]
        if not lines:
            print("FAIL", name, out[-200:])
            return 2
        gf = float(lines[-1].split("GFLOPS")[0].split()[-1])
        ratio = gf / ref
        worst = min(worst, ratio)
        print("STATE %-26s %6.1f GFLOPS  ref %5.0f  ratio %.2f" % (name, gf, ref, ratio))
    ok = worst >= a.threshold
    print("STATE_CHECK %s (worst ratio %.2f, threshold %.2f)" % ("NORMAL" if ok else "DEGRADED", worst, a.threshold))
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
