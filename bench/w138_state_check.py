#!/usr/bin/env python3
"""w138: X100 host-helper throughput state check.

Reference numbers are the wave-125 w125_probe values (K3, 2026-12-28):
  qwen17 gate 6144x2048 P=32 790-808 GFLOPS, qwen25 gate 727, qwen4 gate
  rgo+P=8 648, llama gate rgo+P=6 597.  The engine X100 FFN job cost scales
  with this throughput.  Run this before trusting any X100 A/B in a wave; a
  DEGRADED result means the X100-assisted timings are not comparable to the
  recorded baselines.

Wave 140 root cause (2026-12-31): the wave-128 / wave-138 DEGRADED state was
a single-CPU IRQ storm.  rtw89_pci (WiFi) fired ~10.6k interrupts/s on CPU 2
after an association on 2026-12-30 17:47 (irq/114-rtw89_pci is SCHED_FIFO
prio 50, effective affinity CPU 2); the 7-worker X100 team is pinned to CPUs
0-6, so one worker shared its core with the storm and every team barrier
waited for it.  Probes: the same w125_probe binary pinned to {0,1,3,4,5,6,7}
(skip CPU 2) read 833 GFLOPS vs 545 on {0..6}; moving the IRQ to CPU 7 moved
the slow CPU with it (base 825, skip2 540); ip link down/up on wlP4p1s0
re-associated to another BSSID and the storm stopped (IRQ rate ~40/s), after
which this check reads 1.02-1.05x and qwen06 N=1024 went 585 -> 438 ms.
The IRQ scan below flags any single-CPU IRQ above --irq-rate; on a storm,
move or clear the IRQ instead of re-fitting the selectors.
"""
import argparse, os, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARCH = "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zihintpause_zawrs_zicond_zvbb_xsmtvdotii"
SHAPES = [
    ("qwen17 gate 6144x2048", "2048 16 8 6144 28 0 6144 2048 8 10 0 4 16 0 0", 795.0),
    ("qwen25 gate 11008x2048", "2048 16 2 11008 36 0 11008 2048 8 10 0 4 16 0 0", 727.0),
    ("qwen4 gate 9728x2560 rgo", "2560 32 8 9728 36 0 9728 2560 8 10 1 4 16 0 0", 648.0),
    ("llama gate 8192x3072 rgo", "3072 24 8 8192 28 0 8192 3072 8 10 1 4 16 0 0", 597.0),
]

def irq_scan(interval=2.0, threshold=2000.0):
    def snap():
        with open("/proc/interrupts", "r") as f:
            rows = f.read().splitlines()
        ncpu = len(rows[0].split())
        d = {}
        for ln in rows[1:]:
            p = ln.split()
            if len(p) < ncpu + 2:
                continue
            try:
                v = [int(x) for x in p[1:1 + ncpu]]
            except ValueError:
                continue
            d[p[0].rstrip(":")] = (p[-1], v)
        return d
    try:
        a = snap()
        t0 = time.time()
        time.sleep(interval)
        b = snap()
        dt = max(1e-3, time.time() - t0)
    except Exception as e:
        print("IRQ scan failed:", e)
        return
    best = []
    for k, (name, v0) in a.items():
        if k not in b:
            continue
        v1 = b[k][1]
        if len(v1) != len(v0):
            continue
        d = [v1[i] - v0[i] for i in range(len(v0))]
        tot = sum(d)
        if tot <= 0:
            continue
        i = max(range(len(d)), key=lambda j: d[j])
        best.append((d[i] / dt, i, name, tot / dt))
    best.sort(reverse=True)
    for rate, i, name, tot in best[:3]:
        if rate >= 500.0 or tot >= 500.0:
            print("IRQ %8.0f/s cpu%-2d total %8.0f/s  %s" % (rate, i, tot, name))
    for rate, i, name, tot in best:
        if rate >= threshold:
            print("IRQ_STORM cpu%d %s %.0f/s: a pinned X100 worker shares this core; "
                  "move or clear the IRQ before any X100 A/B" % (i, name, rate))

def build(binp):
    src = os.path.join(REPO, "bench", "w125_probe.cpp")
    cmd = ["g++", "-O3", "-ffast-math", "-pthread", "-march=" + MARCH, "-I" + REPO, src, "-o", binp]
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/tmp/w138_x100_probe")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--irq-rate", type=float, default=2000.0)
    ap.add_argument("--no-irq", action="store_true")
    a = ap.parse_args()
    if not a.no_irq:
        irq_scan(threshold=a.irq_rate)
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
