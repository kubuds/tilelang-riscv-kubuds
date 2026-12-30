"""Board capability detection for the RISC-V backend.

Why this module exists
----------------------
``tilelang/riscv/targets.py`` holds the per-SoC target attributes, but a user
on a board should not have to know which row of that table describes the
machine they are sitting at: getting it wrong is silent.  ``target="riscv"``
without ``vlen``/``rvv`` compiles a scalar kernel on a board that has a vector
unit (4x slower on K1 GEMM, measured), and ``ime2=True`` on a board without
the SpacemiT matrix unit fails at load time with a linker error about
``libtl_riscv_ime2.so``.

Detection is therefore deliberately conservative:

* it reads facts the kernel exports (``/proc/cpuinfo``, the device tree) and
  never a hard-coded board list that could go stale;
* an unknown board maps to ``generic-rv64gc`` (scalar, always correct) rather
  than to the fastest-looking preset;
* ``TL_RISCV_SOC`` overrides detection, which is what CI and cross-compile
  jobs use when the build host is not the target board.

Everything here is optional for correctness: the presets in ``targets.py``
remain usable on their own.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .targets import RISCV_TARGET_PRESETS, target_config

__all__ = [
    "SOC_ENV",
    "board_info",
    "detect_soc",
    "detect_vlen",
    "resolve_target",
    "validate_target",
]

#: Environment variable that pins the SoC name (e.g. ``TL_RISCV_SOC=k1``).
SOC_ENV = "TL_RISCV_SOC"

#: Preset used when nothing else can be established.
FALLBACK_PRESET = "generic-rv64gc"

# Substrings found in /proc/device-tree/compatible, /proc/cpuinfo (uarch) or
# the model name, mapped to a preset.  Checked in order, most specific first:
# a K3 board reports both its SoC name and a core name, and the core decides
# between the X100 preset and the A100 (IME2) one.
_SOC_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("spacemit,a100", "xsmtvdotii"), "k3-a100"),
    (("spacemit,k3", "spacemit,x100", "x100"), "k3-x100"),
    (("spacemit,k1", "spacemit,x60", "x60"), "k1"),
)


def _read(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return ""


def _int_attr(cfg: dict[str, object], key: str) -> int:
    """Read a numeric target attribute, tolerating strings and absence."""
    value = cfg.get(key, 0)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    return 0


def board_info() -> dict[str, object]:
    """Collect the facts the detection rules look at.

    Returns a plain dict (no exceptions on exotic hosts: missing files come
    back as empty strings) so callers can print it in a bug report.
    """
    cpuinfo = _read("/proc/cpuinfo")
    compatible_path = Path("/proc/device-tree/compatible")
    compatible = ""
    if compatible_path.exists():
        try:
            compatible = compatible_path.read_bytes().decode(errors="replace").replace("\x00", " ").strip()
        except OSError:
            compatible = ""
    isa = ""
    match = re.search(r"^isa\s*:\s*(\S+)", cpuinfo, re.MULTILINE)
    if match:
        isa = match.group(1)
    uarch = ""
    match = re.search(r"^uarch\s*:\s*(\S+)", cpuinfo, re.MULTILINE)
    if match:
        uarch = match.group(1)
    model = ""
    match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
    if match:
        model = match.group(1).strip()
    harts = len(re.findall(r"^processor\s*:", cpuinfo, re.MULTILINE))
    return {
        "machine": os.uname().machine,
        "model": model,
        "uarch": uarch,
        "isa": isa,
        "compatible": compatible,
        "harts": harts,
    }


def detect_soc(info: dict[str, object] | None = None) -> str | None:
    """Return the preset name for this board, or ``None`` when unknown.

    ``TL_RISCV_SOC`` short-circuits detection when it names a known preset.
    """
    override = os.environ.get(SOC_ENV, "").strip()
    if override:
        if override not in RISCV_TARGET_PRESETS:
            known = ", ".join(sorted(RISCV_TARGET_PRESETS))
            raise ValueError(f"{SOC_ENV}={override!r} is not a known preset; known: {known}")
        return override

    info = info or board_info()
    if str(info.get("machine", "")) not in ("riscv64", "riscv32"):
        return None
    haystack = " ".join(str(info.get(key, "")) for key in ("compatible", "uarch", "model")).lower()
    for needles, preset in _SOC_RULES:
        if any(needle in haystack for needle in needles):
            return preset
    return None


@functools.cache
def detect_vlen() -> int | None:
    """Measure the hardware VLEN in bits (``csrr vlenb``), or ``None``.

    The probe is a two-line C file compiled once with the board's own gcc: the
    kernel does not export the vector length through ``riscv_hwprobe``, so
    there is no file to read.  ``TL_RISCV_VLEN`` overrides the probe for
    cross-compile hosts, and a cached result in ``$XDG_CACHE_HOME`` keeps
    repeated processes from paying for the compile.
    """
    override = os.environ.get("TL_RISCV_VLEN", "").strip()
    if override.isdigit():
        return int(override)

    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "tilelang"
    cache_file = cache_dir / "riscv_vlen"
    try:
        cached = cache_file.read_text().strip()
        if cached.isdigit():
            return int(cached)
    except OSError:
        pass

    # Print the width: an exit status would be truncated to 8 bits (256 -> 0).
    probe = (
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "  unsigned long b;\n"
        '  __asm__ volatile("csrr %0, vlenb" : "=r"(b));\n'
        '  printf("%lu\\n", b * 8UL);\n'
        "  return 0;\n"
        "}\n"
    )
    compiler = os.environ.get("CC", "gcc").split()

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "vlen.c"
        exe = Path(tmp) / "vlen"
        src.write_text(probe)
        try:
            build = subprocess.run(
                [*compiler, "-march=rv64gcv", "-O2", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if build.returncode != 0:
                return None
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        if run.returncode != 0 or not run.stdout.strip().isdigit():
            return None
        vlen = int(run.stdout.strip())
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(f"{vlen}\n")
    except OSError:
        pass
    return vlen


def resolve_target(soc: str | None = None, *, default: str = FALLBACK_PRESET) -> dict[str, object]:
    """Target dict for ``soc`` (or for the detected board), never ``None``.

    ``default`` is what an unknown board gets; library callers keep the safe
    scalar preset, while the LLM engine (which only ever ran on K3) passes the
    preset it used to hard-code so its behaviour does not change.
    """
    name = soc or detect_soc() or default
    return target_config(name)


def validate_target(cfg: dict[str, object], *, info: dict[str, object] | None = None, check_vlen: bool = True) -> list[str]:
    """Check a RISC-V target dict against the local board.

    Raises ``ValueError`` when the requested target cannot run here (no vector
    unit, wrong VLEN, IME2 without the matrix unit) and returns a list of
    non-fatal notes otherwise (e.g. mtune unset on a K1).  The checks only
    fire when the facts are known: on a cross-compile host ``check_vlen``
    should be left at its default and the ISA string decides.
    """
    info = info or board_info()
    notes: list[str] = []
    if str(info.get("machine", "")) not in ("riscv64", "riscv32"):
        return notes

    isa = str(info.get("isa", "")).lower()
    has_v = "v" in isa.split("_")[0].replace("rv64", "").replace("rv32", "")

    wants_rvv = bool(cfg.get("rvv", False)) or _int_attr(cfg, "vlen") > 0
    if wants_rvv and isa and not has_v:
        raise ValueError(f"target asks for RVV but this board's ISA has no V extension (isa={isa!r}); drop rvv/vlen or use a scalar preset")

    vlen = _int_attr(cfg, "vlen")
    if wants_rvv and vlen and check_vlen:
        actual = detect_vlen()
        if actual is not None and actual != vlen:
            raise ValueError(
                f"target vlen={vlen} does not match the hardware VLEN={actual}; an RVV kernel built for another VLEN traps at runtime"
            )
        if actual is None:
            notes.append("VLEN could not be measured on this host; target vlen left unchecked")

    if bool(cfg.get("ime2", False)):
        soc = detect_soc(info)
        if soc != "k3-a100":
            raise ValueError(
                "target asks for ime2=True, but this board is "
                f"{soc or 'unrecognised'} and has no SpacemiT IME2 matrix unit; "
                "drop ime2 or use a board-specific preset"
            )
        lib = Path(__file__).resolve().parents[2] / "build" / "lib" / "libtl_riscv_ime2.so"
        if not lib.exists():
            raise ValueError(
                f"ime2=True needs {lib}, which this build did not produce "
                "(gcc probe TL_HAVE_XSMTVDOTII was false); rebuild with the IME2 toolchain"
            )

    return notes
