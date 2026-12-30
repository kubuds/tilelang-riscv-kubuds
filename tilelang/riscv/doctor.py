"""Pre-flight check for running TileLang on a RISC-V board.

Run it before the first compile on a fresh board::

    python -m tilelang.riscv.doctor

It answers the three questions that otherwise cost an afternoon each: which
target preset describes this board, will the local gcc accept the flags that
preset produces, and is the Python side importable at all (a board without
torch, or with a numpy whose libblas is not on the loader path, fails in ways
that look like TileLang bugs).

Exit status is 0 when nothing blocks a compile, 1 otherwise.  The checks are
read-only: nothing is installed, no source is written outside a temp dir.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .capabilities import board_info, detect_soc, detect_vlen, resolve_target, validate_target
from .targets import preset_names

OK = "ok"
WARN = "warn"
FAIL = "fail"

_REPO = Path(__file__).resolve().parents[2]

# One entry per printed line, so the verdict is a summary of what was shown
# rather than a second, separate accounting that can drift from it.
_results: list[tuple[str, str]] = []


def _header(text: str) -> None:
    print(f"\n== {text}")


def _line(status: str, name: str, detail: str = "") -> None:
    _results.append((status, name))
    print(f"  [{status:4s}] {name}" + (f": {detail}" if detail else ""))


def check_board() -> str | None:
    """Print the board facts; return the detected preset name (or None)."""
    info = board_info()
    _header("board")
    _line(OK, "machine", str(info["machine"]))
    _line(OK, "model", str(info["model"]) or "unknown")
    _line(OK, "uarch", str(info["uarch"]) or "unknown")
    _line(OK, "compatible", str(info["compatible"]) or "unknown")
    _line(OK, "harts", str(info["harts"]))
    isa = str(info["isa"])
    _line(OK, "isa", isa or "unknown")

    soc = detect_soc(info)
    if soc:
        _line(OK, "detected preset", soc)
    else:
        _line(WARN, "detected preset", f"unrecognised board, falling back to {resolve_target().get('march')}")
    return soc


def check_isa() -> None:
    _header("instruction set facts")
    isa = str(board_info()["isa"]).lower()
    base = isa.split("_")[0].replace("rv64", "").replace("rv32", "")
    _line(OK if "v" in base else WARN, "RVV 1.0 vector unit", "present" if "v" in base else "absent (scalar-only board)")
    vlen = detect_vlen()
    _line(OK if vlen else WARN, "VLEN", f"{vlen} bits" if vlen else "not measurable here (set TL_RISCV_VLEN on a cross host)")


def check_toolchain(target: dict[str, object]) -> None:
    """Compile three probes with the flags the resolved preset asks for."""
    _header("toolchain")
    cc = os.environ.get("CC", "gcc")
    compiler = shutil.which(cc.split()[0])
    if compiler is None:
        _line(FAIL, "compiler", f"{cc!r} not found in PATH")
        return
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True)
    _line(OK, "compiler", (version.stdout.splitlines() or ["unknown"])[0])

    march = str(target.get("march", "rv64gc"))
    mabi = str(target.get("mabi", "lp64d"))
    probes: list[tuple[str, list[str]]] = [
        ("-march/-mabi", [f"-march={march}", f"-mabi={mabi}"]),
    ]
    vlen = target.get("vlen", 0)
    vlen = vlen if isinstance(vlen, int) else 0
    if vlen:
        probes.append(("-mrvv-vector-bits=zvl", [f"-march={march}_zvl{vlen}b", "-mabi=lp64d", "-mrvv-vector-bits=zvl"]))
    mtune = target.get("mtune")
    if isinstance(mtune, str) and mtune:
        probes.append((f"-mtune={mtune}", [f"-march={march}", "-mabi=lp64d", f"-mtune={mtune}"]))

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.c"
        src.write_text("int main(void) { return 0; }\n")
        for name, flags in probes:
            proc = subprocess.run([compiler, *flags, "-O2", str(src), "-o", str(Path(tmp) / "probe")], capture_output=True, text=True)
            if proc.returncode == 0:
                _line(OK, name, "accepted")
            else:
                last = (proc.stderr.strip().splitlines() or ["rejected"])[-1]
                # The VLEN pin is optional: toolchain.py probes it and drops it.
                status = WARN if name.startswith("-mrvv") else FAIL
                _line(status, name, last)


def check_python() -> None:
    _header("python")
    _line(OK, "python", f"{sys.version.split()[0]} ({sys.executable})")

    for name, required in (("numpy", True), ("tvm_ffi", True), ("torch", False), ("ml_dtypes", False)):
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - a broken extension is the thing we diagnose
            detail = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            if name == "numpy" and "libblas" in str(exc):
                detail += " (put the directory holding libblas.so.3 on LD_LIBRARY_PATH)"
            _line(FAIL if required else WARN, name, detail)
            continue
        version = getattr(mod, "__version__", "")
        note = ""
        if name == "ml_dtypes":
            note = " (only needed for bfloat16 kernels)"
        elif name == "torch":
            note = " (optional: numpy path is used when absent)"
        _line(OK, name, f"{version}{note}".strip())


def check_tilelang() -> None:
    _header("tilelang build")
    try:
        import tilelang  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _line(FAIL, "import tilelang", f"{type(exc).__name__}: {exc}")
        return
    _line(OK, "import tilelang", getattr(importlib.import_module("tilelang"), "__file__", ""))
    lib_dir = _REPO / "build" / "lib"
    for rel in ("libtilelang.so", "libtl_riscv_ime2.so"):
        path = lib_dir / rel
        if path.exists():
            _line(OK, rel, f"{path.stat().st_size / 1e6:.1f} MB")
        else:
            status = WARN if "ime2" in rel else FAIL
            _line(status, rel, "missing" + (" (only needed for ime2=True targets)" if "ime2" in rel else ""))


def check_openblas() -> None:
    _header('openblas (optional, blas="openblas")')
    candidates = [os.environ.get("TL_RISCV_OPENBLAS", ""), "/usr/lib/riscv64-linux-gnu/libopenblas.so.0"]
    candidates.append(str(Path.home() / "local" / "lib" / "libopenblas.so.0"))
    lib = next((c for c in candidates if c and os.path.exists(c)), None)
    if lib is None:
        _line(WARN, "libopenblas.so.0", "not found; set TL_RISCV_OPENBLAS to enable the cblas path")
        return
    _line(OK, "libopenblas.so.0", lib)
    if not os.environ.get("TL_RISCV_OPENBLAS"):
        _line(WARN, "TL_RISCV_OPENBLAS", 'unset, so blas="openblas" will look in the system path only')


def check_target(soc: str | None) -> None:
    _header("resolved target")
    target = resolve_target(soc)
    for key in sorted(target):
        _line(OK, key, str(target[key]))
    try:
        notes = validate_target(target)
    except ValueError as exc:
        _line(FAIL, "validate_target", str(exc))
        return
    _line(OK, "validate_target", "passed")
    for note in notes:
        _line(WARN, "note", note)


def main() -> int:
    print("== TileLang RISC-V doctor ==")
    print(f"  presets: {', '.join(preset_names())} (plus 'auto')")
    soc = check_board()
    check_isa()
    target = resolve_target(soc)
    check_toolchain(target)
    check_python()
    check_tilelang()
    check_openblas()
    check_target(soc)
    failed = [name for status, name in _results if status == FAIL]
    warned = [name for status, name in _results if status == WARN]
    print("\n== verdict ==")
    print(f"  {'FAIL' if failed else 'PASS'}  ({len(failed)} failed, {len(warned)} warnings)")
    for name in failed:
        print(f"  failed: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
