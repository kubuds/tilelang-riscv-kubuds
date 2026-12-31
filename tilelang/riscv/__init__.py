"""RISC-V backend package.

Importing this module registers the ``riscv`` target kind backend with the
TileLang backend registry.  The heavy lifting (TIR -> C) is delegated to the
existing C host codegen; this package only owns the *ISA-specific* parts:
toolchain flags derived from target attributes, and (in later steps) RVV and
IME2 lowering.
"""

from __future__ import annotations

from .backend import BACKEND

__all__ = ["BACKEND"]

from . import gemm_riscv as gemm_riscv  # noqa: E402,F401  registers the GEMM impl
from .targets import RISCV_TARGET_PRESETS, preset_names, target_config  # noqa: E402,F401
from .capabilities import detect_soc, detect_vlen, resolve_target, validate_target  # noqa: E402,F401
from . import target as target  # noqa: E402,F401  registers the target normalizer
