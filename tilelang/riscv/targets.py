"""Named target presets for the RISC-V backend.

Why a preset table
------------------
The ``riscv`` target kind carries its ISA facts as target attributes
(``march``/``mabi``/``vlen``/``rvv``/``blas``/``ime2``/``mtune``; see
``src/riscv/target.cc``).  Spelling those out at every call site is how
mistakes happen: a K1 kernel compiled without ``vlen=256`` is VLEN-agnostic
and slower, and one compiled with ``ime2=True`` on a board without the matrix
unit fails at load time.  The presets below are the one place where the
per-SoC values live, with the provenance of each value next to it.

Using a preset
--------------
The values are plain TVM target-attribute dicts, so they can go straight into
``tvm.target.Target`` (the JSON-dict form TVM 0.25 requires) or into
``tilelang.compile(..., target=...)``::

    from tilelang.riscv.targets import target_config
    from tilelang import tvm

    cfg = target_config("k1")          # {"kind": "riscv", "march": "rv64gcv", ...}
    cfg = target_config("auto")        # the preset for the board we are running on
    with tvm.target.Target(cfg):
        ...

``"auto"`` resolves through ``tilelang.riscv.capabilities``: it reads
``/proc/cpuinfo`` and the device tree, honouring ``TL_RISCV_SOC`` when set, and
falls back to ``generic-rv64gc`` on a board it does not recognise.
"""

from __future__ import annotations

import os
from typing import Any

__all__ = [
    "RISCV_PREFILL_POLICY",
    "RISCV_TARGET_PRESETS",
    "prefill_policy",
    "preset_names",
    "target_config",
]

#: Per-SoC target attributes.  Each entry is a full target dict (``kind``
#: included) so callers need no defaults of their own.
RISCV_TARGET_PRESETS: dict[str, dict[str, Any]] = {
    "generic-rv64gc": {
        "kind": "riscv",
        "march": "rv64gc",
        "mabi": "lp64d",
    },
    # SpacemiT K1: 8x X60, RV64GCV + Zba/Zbb/Zbc/Zbs + ZVFH, RVV 1.0 with
    # VLEN=256 (Bianbu 2.2.1, kernel 6.6, gcc 13.2).  No IME: the X60's
    # "ime" H-extension bit appears in /proc/cpuinfo, but its matrix
    # intrinsics are not the A100 IME2 ABI, so K1 is an RVV-tier target.
    # mtune=spacemit-x60 is accepted by Bianbu's gcc 13.2 (probed at compile
    # time, see tilelang/riscv/toolchain.py).
    "k1": {
        "kind": "riscv",
        "march": "rv64gcv",
        "mabi": "lp64d",
        "vlen": 256,
        "rvv": True,
        "mtune": "spacemit-x60",
    },
    # SpacemiT K3, X100 cluster: RVV 1.0, VLEN=256 (same core ISA class as K1,
    # different SoC).  Numbers measured on K3 are in docs/RISCV_BACKEND.md.
    "k3-x100": {
        "kind": "riscv",
        "march": "rv64gcv",
        "mabi": "lp64d",
        "vlen": 256,
        "rvv": True,
    },
    # SpacemiT K3, A100 cluster: RVV 1.0 at VLEN=1024 plus the SpacemiT IME2
    # int8 matrix unit (separate .so).
    "k3-a100": {
        "kind": "riscv",
        "march": "rv64gcv",
        "mabi": "lp64d",
        "vlen": 1024,
        "rvv": True,
        "ime2": True,
    },
}


def preset_names() -> list[str]:
    return sorted(RISCV_TARGET_PRESETS)


#: Prefill strategy per SoC preset: ``"batch"`` runs the batched (MR=8) layer
#: program, ``"nobatch"`` sends every prompt token through the M=1 decode step.
#: The sign of the win flips between chips, which is why this is a table and
#: not a constant:
#:
#:  * K3 X100, H=1024: batched prefill is 1.4x faster (0.37 relative cost per
#:    prompt token vs 1.0 for a one-token step; measured through
#:    testing/riscv/k1/test_k1_prefill.py's K3 twin).
#:  * K1, H=1024: batched prefill is 1.54-1.61x SLOWER -- 196 ms per prompt
#:    token against 127 ms for the decode step (Qwen3-0.6B, OMP=8, 16/32/69/128
#:    token prompts, two runs each).  The RVV Q8 M=8 GEMV streams weights at
#:    0.55 GB/s where the M=1 GEMV reaches 4 GB/s, so sharing one weight read
#:    across eight rows buys nothing and the kernel overhead is paid eight
#:    times.  Measured on K1: M=8 GEMV 1239.7 ms vs 8x M=1 647.4 ms (1 thread).
#:
#: K3 A100 (ime2q4) does not read this table: its MR=4/8/16 plans are chosen
#: per prompt by the planner in engine.py and stay as they were.
RISCV_PREFILL_POLICY: dict[str, str] = {
    "generic-rv64gc": "nobatch",
    "k1": "nobatch",
    "k3-x100": "batch",
    "k3-a100": "batch",
}


def prefill_policy(soc: str | None = None) -> str:
    """Prefill strategy for ``soc`` (or for the detected board).

    ``TL_PREFILL=batch|nobatch`` overrides the table, which is what CI and a
    user who wants to re-measure on a new board should use.  An unknown SoC
    takes the conservative answer (``nobatch``): the batched program is the
    more complex of the two paths.
    """
    override = os.environ.get("TL_PREFILL", "").strip().lower()
    if override in ("batch", "nobatch"):
        return override
    if override:
        raise ValueError(f"TL_PREFILL={override!r} must be 'batch' or 'nobatch'")
    if soc is None:
        from .capabilities import detect_soc

        soc = detect_soc()
    return RISCV_PREFILL_POLICY.get(soc or "", "nobatch")


def target_config(name: str = "auto", **overrides: Any) -> dict[str, Any]:
    """Return a copy of the named preset, optionally with attributes replaced.

    ``overrides`` lets a caller add ``blas="openblas"`` or change ``vlen``
    without mutating the shared table.

    ``name="auto"`` (the default) picks the preset for the board this process
    runs on; see ``tilelang.riscv.capabilities.detect_soc``.
    """
    if name == "auto":
        # Imported here rather than at module scope: capabilities imports this
        # module, so a top-level import would be circular.
        from .capabilities import resolve_target

        cfg = dict(resolve_target())
        cfg.update(overrides)
        return cfg
    try:
        cfg = dict(RISCV_TARGET_PRESETS[name])
    except KeyError:
        raise KeyError(f"unknown RISC-V preset {name!r}; known: {preset_names()}") from None
    cfg.update(overrides)
    return cfg
