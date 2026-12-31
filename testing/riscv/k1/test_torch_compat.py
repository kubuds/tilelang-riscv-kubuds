#!/usr/bin/env python3
"""Unit tests for the torch-optional import shim.

Two modes, both exercised here:

* host without torch (the K1 board): the stub must satisfy every import-time
  use TileLang makes of torch, and anything that allocates must fail loudly;
* host with torch: the shim must be the real module, unchanged.

::

    ~/venv/bin/python testing/riscv/k1/test_torch_compat.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from tilelang._torch_compat import TORCH_AVAILABLE, numpy_dtype_of, torch

REPO = Path(__file__).resolve().parents[3]
SHIM_DIR = REPO / "testing" / "riscv" / "k1" / "torch_shim"


class TorchCompatTests(unittest.TestCase):
    def test_flag_matches_module(self):
        if TORCH_AVAILABLE:
            import torch as real

            self.assertIs(torch, real)
        else:
            self.assertEqual(type(torch).__name__, "_TorchStub")

    def test_dtype_objects_are_stable_and_hashable(self):
        # dtypes.py builds dicts keyed by these; identity must be stable.
        self.assertIs(torch.float32, torch.float32)
        self.assertEqual({torch.float32: "f32"}[torch.float32], "f32")

    def test_unknown_dtype_lookup_returns_none(self):
        # dtypes.py probes optional dtypes with getattr(torch, name, None).
        self.assertIsNone(getattr(torch, "float8_e4m3fn", None))

    def test_device_queries_are_false_without_cuda(self):
        if not TORCH_AVAILABLE:
            self.assertFalse(torch.cuda.is_available())
            self.assertFalse(torch.backends.mps.is_available())
            self.assertIsNone(torch.version.hip)

    def test_allocation_fails_with_actionable_message(self):
        if TORCH_AVAILABLE:
            self.skipTest("real torch installed")
        for name in ("empty", "zeros", "ones", "tensor"):
            with self.subTest(op=name):
                with self.assertRaises(RuntimeError) as ctx:
                    getattr(torch, name)((2, 2))
                self.assertIn("numpy", str(ctx.exception))

    def test_numpy_output_dtypes(self):
        self.assertEqual(numpy_dtype_of("float32"), np.dtype("float32"))
        self.assertEqual(numpy_dtype_of("int8"), np.dtype("int8"))
        self.assertEqual(numpy_dtype_of("int32"), np.dtype("int32"))

    def test_bfloat16_without_ml_dtypes_is_an_error(self):
        try:
            import ml_dtypes  # noqa: F401

            self.skipTest("ml_dtypes installed")
        except ImportError:
            pass
        with self.assertRaises(ImportError) as ctx:
            numpy_dtype_of("bfloat16")
        self.assertIn("ml_dtypes", str(ctx.exception))

    def test_numpy_test_shim_is_not_mistaken_for_torch(self):
        """The pytest shim declares itself; kernels must not take the torch path."""
        env = {**os.environ, "PYTHONPATH": f"{SHIM_DIR}{os.pathsep}{REPO}"}
        probe = "import tilelang._torch_compat as c; print(c.TORCH_AVAILABLE, type(c.torch).__name__)"
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        self.assertEqual(proc.stdout.split(), ["False", "_TorchStub"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
