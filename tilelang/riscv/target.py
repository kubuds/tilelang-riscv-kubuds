"""Target normalization for the RISC-V backend.

Why this module exists
----------------------
``target="riscv"`` on its own carries no ISA facts: the backend then compiles
scalar code even on a board with a vector unit (measured 4x slower GEMM on K1,
see docs/K1_PORTING.md).  Spelling out the attributes by hand is the other
failure mode -- a K1 kernel built with ``ime2=True`` fails at load time.

The registry hook below makes the bare spelling mean "the board I am running
on": a plain ``"riscv"`` (or a dict with only ``kind`` and unrelated options)
is replaced by the preset that ``tilelang.riscv.capabilities`` resolves for
this machine.  Anything that already pins an ISA fact is left alone, so an
explicit ``target_config("generic-rv64gc")`` still compiles scalar and every
existing call site that passes a preset is untouched.

Set ``TL_RISCV_SOC=generic-rv64gc`` to opt out on a board that is recognised.
"""

from __future__ import annotations

from tilelang.backend.target import TargetLike, register_target_normalizer

from .capabilities import resolve_target, validate_target

#: Attributes that already say what the ISA is.  Their presence means the
#: caller made a choice; the normalizer must not second-guess it.
_ISA_ATTRS: tuple[str, ...] = ("march", "mabi", "vlen", "rvv", "ime2", "mtune", "blas")


def normalize_riscv_target(target: TargetLike) -> dict[str, object] | None:
    """Resolve a bare ``riscv`` target to this board's preset, or ``None``."""
    if isinstance(target, str):
        if target.strip() != "riscv":
            return None
        cfg = dict(resolve_target())
    elif isinstance(target, dict) and target.get("kind") == "riscv":
        if any(attr in target for attr in _ISA_ATTRS):
            return None
        cfg = dict(resolve_target())
        cfg.update({key: value for key, value in target.items() if key != "kind"})
    else:
        return None

    # Refuse a preset this board cannot run instead of failing at link or
    # load time; validate_target is a no-op on a non-RISC-V build host.
    validate_target(cfg)
    return cfg


register_target_normalizer("riscv", normalize_riscv_target, override=True)
