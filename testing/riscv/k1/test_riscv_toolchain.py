#!/usr/bin/env python3
"""Unit tests for flag generation and the guards around it.

Covers the two failure modes that used to surface as cryptic gcc/linker errors:
an unsupported ``mtune``, and ``ime2=True`` on a build that has no IME2 library.

::

    ~/venv/bin/python testing/riscv/k1/test_riscv_toolchain.py
"""

from __future__ import annotations

import unittest
from pathlib import Path

from tilelang.riscv import toolchain
from tilelang.riscv.targets import target_config

from tilelang import tvm

IME2_LIB = Path(__file__).resolve().parents[3] / "build" / "lib" / "libtl_riscv_ime2.so"


def flags_for(name: str, **overrides) -> list[str]:
    return toolchain.get_compile_flags(tvm.target.Target(target_config(name, **overrides)))


class FlagTests(unittest.TestCase):
    def test_k1_flags(self):
        flags = flags_for("k1")
        joined = " ".join(flags)
        self.assertIn("-march=rv64gcv_zvl256b", joined)
        self.assertIn("-mabi=lp64d", joined)
        self.assertIn("-O3", flags)
        self.assertIn("-fopenmp", flags)
        self.assertIn("-mtune=spacemit-x60", joined)
        self.assertIn("-include tl_templates/riscv/riscv.h", joined)

    def test_vlen_pin_follows_the_compiler_probe(self):
        flags = flags_for("k1")
        accepts = toolchain._gcc_accepts("-mrvv-vector-bits=zvl")
        self.assertEqual("-mrvv-vector-bits=zvl" in flags, accepts)

    def test_scalar_preset_has_no_vector_flags(self):
        flags = flags_for("generic-rv64gc")
        self.assertNotIn("-mrvv-vector-bits=zvl", flags)
        self.assertFalse(any("mtune" in f for f in flags))
        self.assertIn("-march=rv64gc", flags)

    def test_unknown_mtune_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            flags_for("k1", mtune="definitely-not-a-core")
        self.assertIn("mtune", str(ctx.exception))

    def test_ime2_without_library_is_rejected_early(self):
        if IME2_LIB.exists():
            self.skipTest("build has libtl_riscv_ime2.so")
        with self.assertRaises(FileNotFoundError) as ctx:
            flags_for("k3-a100")
        self.assertIn("libtl_riscv_ime2.so", str(ctx.exception))

    def test_target_string_separates_cache_entries(self):
        # kernel_cache keys on str(target): two presets must never collide.
        keys = {}
        for name in ("k1", "k3-x100", "k3-a100", "generic-rv64gc"):
            keys[name] = str(tvm.target.Target(target_config(name)))
        self.assertEqual(len(set(keys.values())), len(keys))


if __name__ == "__main__":
    unittest.main(verbosity=2)
