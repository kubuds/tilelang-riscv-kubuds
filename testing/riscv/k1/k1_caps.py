#!/usr/bin/env python3
"""Hardware capability card for a SpacemiT K1 board.

Prints the facts a porting report needs, all measured on the machine it runs
on: nothing here is copied from a datasheet.  Run it first on any new board;
the section markers (ISA / VLEN / caches / bandwidth) are what the porting
report cites.

    python3 testing/riscv/k1/k1_caps.py

No third-party imports (numpy optional) so it works on a bare board.
"""

from __future__ import annotations

import ctypes.util
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def read(path: str, default: str = "") -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def first_match(pattern: str, text: str, default: str = "") -> str:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else default


def run(cmd: list[str], timeout: int = 120, env: dict | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout + p.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)


def cpu_facts() -> dict[str, str]:
    cpuinfo = read("/proc/cpuinfo")
    return {
        "model": first_match(r"^model name\s*:\s*(.+)$", cpuinfo),
        "isa": first_match(r"^isa\s*:\s*(.+)$", cpuinfo),
        "hart_count": str(len(re.findall(r"^processor\s*:", cpuinfo, re.MULTILINE))),
        "kernel": platform.release(),
        "kernel_build": first_match(r"Linux version (\S+ \S+ \S+ \S+ \S+)", read("/proc/version")),
        "os": read("/etc/os-release").replace("\n", " "),
    }


def vlmax_probe() -> str:
    """Compile and run probe_vlmax.c; returns its stdout line."""
    csrc = HERE / "probe_vlmax.c"
    if not csrc.exists():
        return "probe_vlmax.c missing"
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "probe_vlmax")
        rc, out = run(["gcc", "-march=rv64gcv", "-O2", str(csrc), "-o", exe])
        if rc != 0:
            return f"compile failed: {out.strip().splitlines()[-1] if out.strip() else rc}"
        rc, out = run([exe], timeout=10)
        return out.strip() if rc == 0 else f"run failed: {out.strip()}"


def cache_facts() -> list[str]:
    lines = []
    base = Path("/sys/devices/system/cpu/cpu0/cache")
    if base.is_dir():
        for idx in sorted(base.glob("index*")):
            level = read(str(idx / "level"))
            ctype = read(str(idx / "type"))
            size = read(str(idx / "size"))
            lines.append(f"L{level}{ctype} {size}")
    return lines


def bandwidth_probe() -> str:
    """Streaming read bandwidth using the in-tree microbenchmark."""
    csrc = REPO / "testing" / "riscv" / "ime" / "bench_stream_bandwidth.c"
    if not csrc.exists():
        return "bench_stream_bandwidth.c missing"
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "bw")
        rc, out = run(["gcc", "-O3", "-fopenmp", "-march=rv64gcv", str(csrc), "-o", exe])
        if rc != 0:
            return f"compile failed: {out.strip().splitlines()[-1] if out.strip() else rc}"
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "7")
        rc, out = run([exe], timeout=180, env=env)
        return out.strip() if rc == 0 else f"run failed: {out.strip()}"


def openblas_status() -> str:
    cands = []
    env_lib = os.environ.get("TL_RISCV_OPENBLAS")
    if env_lib:
        cands.append(env_lib)
    cands += [
        "/usr/lib/riscv64-linux-gnu/libopenblas.so.0",
        str(Path.home() / "local/lib/libopenblas.so.0"),
    ]
    found = next((c for c in cands if os.path.exists(c)), None)
    if not found:
        return "not found (blas=\"openblas\" unavailable)"
    out = f"found at {found}"
    # Query the pool size the way the backend does: a single-threaded build
    # silently caps the cblas path, so report it rather than just the path.
    try:
        lib = ctypes.CDLL(found)
        lib.openblas_get_num_procs.restype = ctypes.c_int
        lib.openblas_get_config.restype = ctypes.c_char_p
        cfg = lib.openblas_get_config().decode(errors="replace")
        out += f", procs={lib.openblas_get_num_procs()}, config={cfg}"
    except Exception as exc:  # noqa: BLE001 - report, never fail the card
        out += f", probe failed: {exc}"
    return out


def main() -> int:
    f = cpu_facts()
    print("== K1 capability card ==")
    print(f"model        : {f['model']}")
    print(f"harts        : {f['hart_count']}")
    print(f"isa          : {f['isa']}")
    print(f"kernel       : {f['kernel']} ({f['kernel_build']})")
    print(f"os           : {f['os']}")
    rc, out = run(["gcc", "--version"])
    print(f"gcc          : {out.splitlines()[0] if out else 'missing'}")
    print(f"python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"vlmax probe  : {vlmax_probe()}")
    caches = cache_facts()
    print(f"caches       : {', '.join(caches) if caches else 'n/a'}")
    mem = read("/proc/meminfo")
    total_kb = first_match(r"^MemTotal:\s+(\d+)", mem)
    print(f"memory       : {int(total_kb) / 1024 / 1024:.1f} GiB" if total_kb else "memory       : n/a")
    print(f"openblas     : {openblas_status()}")
    print("== stream bandwidth (OMP_NUM_THREADS=7) ==")
    print(bandwidth_probe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
