"""Toolchain flags for the RISC-V backend.

The target kind carries ISA facts as attributes (see src/riscv/target.cc);
this module is the single place that turns them into compiler flags.  Keeping
it separate from the pass pipeline means a flag change never re-triggers
layout inference or codegen, only the final host compile.

Flag provenance
---------------
* ``-march=`` / ``-mabi=`` come from the target attributes ``march``/``mabi``.
  Defaults are ``rv64gc``/``lp64d``: the RV64GC baseline that any
  riscv64-linux-gnu gcc accepts, matching SG2042 userland.
* ``-mrvv-vector-bits=`` is emitted only when ``vlen`` is known.  This is
  what makes RVV kernels VLEN-specific on purpose rather than by accident:
  K3 has X100 (VLEN=256) and A100 (VLEN=1024) in one machine, so a kernel
  compiled for one must not be silently reused on the other.
* OpenBLAS is linked, never vendored.  License: BSD-3-Clause, compatible with
  Apache-2.0; we take the system soname so no source is copied into this
  repository.

Everything here is deliberately additive: with ``target="riscv"`` and no
extra attributes, the resulting flags are exactly what the C backend would
produce for a generic riscv64 build.
"""

from __future__ import annotations

import functools
import os
import shlex
import subprocess
from pathlib import Path

from tvm.target import Target

# System soname shipped by libopenblas0 on Bianbu/Debian riscv64.  There is no
# `libopenblas.so` development symlink in the runtime-only package, so the
# linker needs either -l:libopenblas.so.0 or an absolute path.
_DEFAULT_OPENBLAS = "/usr/lib/riscv64-linux-gnu/libopenblas.so.0"

# Compiler feature probes.  The RISC-V userlands this backend meets do not all
# ship the same gcc: K3's Bianbu carries a gcc that accepts
# ``-mrvv-vector-bits=zvl`` and ``-mtune=spacemit-x100``, while K1's Bianbu
# 2.2.1 carries gcc 13.2, which rejects ``-mrvv-vector-bits`` outright
# ("unrecognized command-line option").  Hard-coding the flag therefore breaks
# every compile on K1, so each optional flag is probed once per process and
# dropped when the compiler does not know it.
_COMPILER = shlex.split(os.environ.get("CC", "gcc"))
_PROBE_SRC = "int main(void) { return 0; }"


@functools.cache
def _gcc_accepts(flag: str) -> bool:
    """True when the host gcc accepts ``flag`` (compiled probe, cached)."""
    try:
        proc = subprocess.run(
            [*_COMPILER, "-x", "c", "-", "-o", os.devnull, flag],
            input=_PROBE_SRC,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _attr_str(target: Target, name: str, default: str) -> str:
    value = target.attrs.get(name, default)
    return str(value)


def pack_imports_to_c(module, is_system_lib: bool, pack_lib_prefix: str, workspace_dir: str) -> str:
    """``fpack_imports`` callback that writes ``devc.c`` instead of ``devc.o``.

    ``Module.export_library`` packs module imports through TVM's LLVM whenever
    the runtime has LLVM enabled; the resulting ``devc.o`` is a generic rv64i
    soft-float object that cannot link with the ``-mabi=lp64d`` kernel objects
    ("can't link soft-float modules with double-float modules").  Emitting C
    source instead routes the pack through the same gcc invocation as every
    other translation unit, so the whole link shares one ABI.
    """
    from tilelang import tvm

    path_cc = os.path.join(workspace_dir, f"{pack_lib_prefix}devc.c")
    src = tvm.ffi.get_global_func("runtime.ModulePackImportsToC")(module, is_system_lib, pack_lib_prefix)
    with open(path_cc, "w") as f:
        f.write(src)
    return path_cc


def get_export_kwargs(target: Target) -> dict:
    """Extra ``export_library``/``jit`` kwargs required by a ``riscv`` target."""
    if target.kind.name != "riscv":
        return {}
    return {"fpack_imports": pack_imports_to_c}


def _openblas_flags(target: Target) -> list[str]:
    """Link flags for the optional cblas fast path (``blas="openblas"``)."""
    lib = os.environ.get("TL_RISCV_OPENBLAS", _DEFAULT_OPENBLAS)
    if not os.path.exists(lib):
        raise FileNotFoundError(
            f"OpenBLAS not found at {lib!r}.  Install libopenblas0, or point "
            "TL_RISCV_OPENBLAS at a libopenblas.so.0 you built (e.g. "
            "thirdparty/OpenBLAS)."
        )
    # The generated C only includes tl_templates/cpp/common.h, so cblas.h
    # must be force-included; -include is order-independent and works for
    # both .c and .cc compilation units.
    # TVM compiles the generated C with g++, so the CBLAS enums in
    # cblas.h are typed and int literals from call_extern are rejected;
    # -fpermissive keeps the (correct) integer values usable.
    # TVM puts options before the object files, so --as-needed would
    # discard the library before it sees the reference.
    # The link records the library soname (libopenblas.so.0), not its path,
    # so the runtime loader needs an rpath to find it again at dlopen time;
    # without it the kernel fails with "libopenblas.so.0: cannot open shared
    # object file" unless LD_LIBRARY_PATH is exported.
    lib_dir = os.path.dirname(os.path.abspath(lib))
    flags = ["-fpermissive", "-Wl,--no-as-needed", lib, f"-Wl,-rpath,{lib_dir}", "-lm"]
    return flags


def get_compile_flags(target: Target) -> list[str]:
    """Return extra gcc flags for a ``riscv`` target (empty for others)."""
    if target.kind.name != "riscv":
        return []

    march = _attr_str(target, "march", "rv64gc")
    mabi = _attr_str(target, "mabi", "lp64d")
    mtune = _attr_str(target, "mtune", "")

    # GCC has no numeric form for -mrvv-vector-bits: it accepts only
    # "scalable" or "zvl", and the concrete width comes from the Zvl*b
    # extension in -march.  (Clang would take =zvl256, GCC does not.)  Pinning
    # the width is what keeps an X100 kernel (VLEN=256) from being silently
    # reused on an A100 (VLEN=1024).
    vlen = int(target.attrs.get("vlen", 0))
    if vlen and f"zvl{vlen}b" not in march:
        march = f"{march}_zvl{vlen}b"
    # tl_templates/ lives under <repo>/src; the generated C includes it by
    # relative path, so the host compile must see it.  The CPU backend gets
    # this from its own include list; the riscv kind is a new kind, so it has
    # to spell it out.
    src_inc = Path(__file__).resolve().parents[2] / "src"
    flags = [f"-I{src_inc}", f"-march={march}", f"-mabi={mabi}"]
    # The default -O2 leaves the TIR loop nest scalar (measured: zero vector
    # instructions at rv64gcv).  -O3 enables the loop vectoriser; -ffast-math
    # is deliberately NOT used because it would change numerics.
    flags += ["-O3", "-ftree-vectorize"]
    # The device translation unit (lib0.c) does not include the templates
    # header -- only the host unit does -- so vector types such as float4 are
    # undeclared there.  -include forces the header into every TU.  The
    # riscv.h entry header pulls in the generic cpp/common.h and adds the
    # RVV primitives, so kernels can call tl_riscv_* from any lowering.
    flags += ["-include", "tl_templates/riscv/riscv.h"]

    # Kernels in tl_templates/riscv use `#pragma omp parallel for`; without
    # -fopenmp those pragmas are silently ignored and every GEMV/GEMM runs on
    # one thread (measured 6-8x slower on the LLM decode path).
    flags.append("-fopenmp")

    # Only pin the vector width when the caller actually knows it.  An unknown
    # VLEN must stay unspecified so the compiler can emit VLEN-agnostic code.
    # The flag itself is GCC>=14: gcc 13 (K1's Bianbu 2.2.1) rejects it, and
    # there -march=rv64gcv_zvl256b already carries the same information, so it
    # is probed and dropped instead of failing every compile.
    if vlen and _gcc_accepts("-mrvv-vector-bits=zvl"):
        flags.append("-mrvv-vector-bits=zvl")

    # -mtune is optional per-SoC tuning (K1: "spacemit-x60").  Unlike the VLEN
    # pin above it never changes semantics, only scheduling, so an unsupported
    # name is a configuration error worth reporting rather than silently
    # ignoring.
    if mtune:
        tune_flag = f"-mtune={mtune}"
        if not _gcc_accepts(tune_flag):
            raise ValueError(
                f"target attribute mtune={mtune!r} is not supported by "
                f"{' '.join(_COMPILER)!r}; drop mtune or use a gcc that knows it."
            )
        flags.append(tune_flag)

    if bool(target.attrs.get("ime2", False)):
        # Step 3: the IME2 kernel is a separate shared library because it must
        # be compiled with -march=..._xsmtvdotii, an extension that every other
        # TileLang kernel must not inherit (it changes the assembler's view of
        # the ISA and has no business in the RVV fallback).
        lib_dir = Path(__file__).resolve().parents[2] / "build" / "lib"
        lib = lib_dir / "libtl_riscv_ime2.so"
        if not lib.exists():
            # Fail here rather than at the link step: "cannot find -ltl_riscv_ime2"
            # gives no hint that the cause is either a board without the matrix
            # unit or a build whose vmadot probe was false.
            raise FileNotFoundError(
                f"ime2=True needs {lib}, but this build did not produce it "
                "(the CMake probe TL_HAVE_XSMTVDOTII was false, or the board has no IME2 unit); "
                "drop ime2 or use a preset for a board that has one"
            )
        flags.append("-DTL_RISCV_IME2=1")
        flags += [
            "-Wl,--no-as-needed",
            f"-L{lib_dir}",
            "-ltl_riscv_ime2",
            f"-Wl,-rpath,{lib_dir}",
        ]

    blas = _attr_str(target, "blas", "")
    if blas:
        flags.extend(_openblas_flags(target))

    return flags
