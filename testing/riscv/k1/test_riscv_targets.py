#!/usr/bin/env python3
"""Unit tests for target presets and board detection (no board required).

Runs on the K1 board (needs ``import tilelang``), but every rule is exercised
with synthetic board descriptions so the K1/K3 mapping is checked even when the
process is running on K1::

    ~/venv/bin/python testing/riscv/k1/test_riscv_targets.py

Plain unittest so it needs neither pytest nor torch; pytest collects it too.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from tilelang.riscv import capabilities
from tilelang.riscv.targets import (
    RISCV_PREFILL_POLICY,
    RISCV_TARGET_PRESETS,
    prefill_policy,
    preset_names,
    target_config,
)

K1_INFO = {
    "machine": "riscv64",
    "model": "Spacemit(R) X60",
    "uarch": "spacemit,x60",
    "isa": "rv64imafdcv_zicbom_zihintpause_ime",
    "compatible": "spacemit,k1-x",
    "harts": 8,
}
K3_X100_INFO = {
    "machine": "riscv64",
    "model": "Spacemit(R) X100",
    "uarch": "spacemit,x100",
    "isa": "rv64imafdcv_zicbom_ime",
    "compatible": "spacemit,k3",
    "harts": 8,
}
K3_A100_INFO = {
    "machine": "riscv64",
    "model": "Spacemit(R) A100",
    "uarch": "spacemit,a100",
    "isa": "rv64imafdcv_xsmtvdotii",
    "compatible": "spacemit,k3",
    "harts": 4,
}
SCALAR_INFO = {
    "machine": "riscv64",
    "model": "Sophgo SG2042",
    "uarch": "",
    "isa": "rv64imafdc_zicbom",
    "compatible": "sophgo,sg2042",
    "harts": 64,
}
X86_INFO = {"machine": "x86_64", "model": "AMD EPYC", "uarch": "", "isa": "", "compatible": "", "harts": 64}


class TargetPresetTests(unittest.TestCase):
    def test_k1_preset_values(self):
        cfg = target_config("k1")
        self.assertEqual(cfg["kind"], "riscv")
        self.assertEqual(cfg["vlen"], 256)
        self.assertTrue(cfg["rvv"])
        self.assertEqual(cfg["mabi"], "lp64d")
        self.assertNotIn("ime2", cfg)

    def test_preset_table_is_not_shared(self):
        cfg = target_config("k1")
        cfg["vlen"] = 512
        self.assertEqual(RISCV_TARGET_PRESETS["k1"]["vlen"], 256)

    def test_unknown_preset_lists_names(self):
        with self.assertRaises(KeyError) as ctx:
            target_config("k1-todo")
        for name in preset_names():
            self.assertIn(name, str(ctx.exception))

    def test_auto_on_unknown_machine_is_scalar(self):
        with mock.patch.object(capabilities, "board_info", return_value=X86_INFO):
            cfg = target_config("auto")
        self.assertEqual(cfg["march"], "rv64gc")
        self.assertNotIn("rvv", cfg)

    def test_auto_picks_k1_preset(self):
        with mock.patch.object(capabilities, "board_info", return_value=K1_INFO), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TL_RISCV_SOC", None)
            cfg = target_config("auto")
        self.assertEqual(cfg["vlen"], 256)
        self.assertEqual(cfg["mtune"], "spacemit-x60")


class SocDetectionTests(unittest.TestCase):
    def test_rules(self):
        cases = [(K1_INFO, "k1"), (K3_X100_INFO, "k3-x100"), (K3_A100_INFO, "k3-a100"), (SCALAR_INFO, None), (X86_INFO, None)]
        for info, expected in cases:
            with self.subTest(compatible=info["compatible"], expected=expected), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TL_RISCV_SOC", None)
                self.assertEqual(capabilities.detect_soc(info), expected)

    def test_env_override_wins(self):
        with mock.patch.dict(os.environ, {"TL_RISCV_SOC": "k3-a100"}):
            self.assertEqual(capabilities.detect_soc(K1_INFO), "k3-a100")

    def test_env_override_is_validated(self):
        with mock.patch.dict(os.environ, {"TL_RISCV_SOC": "k9"}), self.assertRaises(ValueError):
            capabilities.detect_soc(K1_INFO)

    def test_resolve_target_default(self):
        with mock.patch.object(capabilities, "detect_soc", return_value=None):
            self.assertEqual(capabilities.resolve_target()["march"], "rv64gc")
            self.assertEqual(capabilities.resolve_target(default="k3-x100")["vlen"], 256)


class ValidateTargetTests(unittest.TestCase):
    def test_k1_target_accepted_on_k1(self):
        with mock.patch.object(capabilities, "detect_vlen", return_value=256):
            notes = capabilities.validate_target(target_config("k1"), info=K1_INFO)
        self.assertEqual(notes, [])

    def test_unmeasurable_vlen_is_only_a_note(self):
        with mock.patch.object(capabilities, "detect_vlen", return_value=None):
            notes = capabilities.validate_target(target_config("k1"), info=K1_INFO)
        self.assertEqual(len(notes), 1)
        self.assertIn("VLEN", notes[0])

    def test_rvv_target_rejected_on_scalar_board(self):
        with self.assertRaises(ValueError) as ctx:
            capabilities.validate_target(target_config("k1"), info=SCALAR_INFO, check_vlen=False)
        self.assertIn("no V extension", str(ctx.exception))

    def test_vlen_mismatch_rejected(self):
        with mock.patch.object(capabilities, "detect_vlen", return_value=128), self.assertRaises(ValueError) as ctx:
            capabilities.validate_target(target_config("k1"), info=K1_INFO)
        self.assertIn("VLEN", str(ctx.exception))

    def test_ime2_rejected_off_a100(self):
        with mock.patch.object(capabilities, "detect_soc", return_value="k1"), self.assertRaises(ValueError) as ctx:
            capabilities.validate_target(target_config("k3-a100"), info=K1_INFO, check_vlen=False)
        self.assertIn("ime2", str(ctx.exception))

    def test_non_riscv_host_is_not_checked(self):
        self.assertEqual(capabilities.validate_target(target_config("k3-a100"), info=X86_INFO), [])


class TargetNormalizerTests(unittest.TestCase):
    """``target="riscv"`` must mean "this board", an explicit preset must win."""

    def _normalize(self, target):
        from tilelang.riscv.target import normalize_riscv_target

        return normalize_riscv_target(target)

    def test_bare_string_resolves_to_the_board_preset(self):
        with (
            mock.patch.object(capabilities, "detect_soc", return_value="k1"),
            mock.patch.object(capabilities, "validate_target", return_value=[]),
        ):
            cfg = self._normalize("riscv")
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["march"], "rv64gcv")
        self.assertEqual(cfg["vlen"], 256)
        self.assertTrue(cfg["rvv"])
        self.assertEqual(cfg["mtune"], "spacemit-x60")

    def test_bare_dict_is_filled_in(self):
        with (
            mock.patch.object(capabilities, "detect_soc", return_value="k1"),
            mock.patch.object(capabilities, "validate_target", return_value=[]),
        ):
            cfg = self._normalize({"kind": "riscv"})
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["kind"], "riscv")
        self.assertEqual(cfg["vlen"], 256)

    def test_dict_with_an_isa_attr_is_left_alone(self):
        for key, value in (("blas", "openblas"), ("vlen", 256), ("march", "rv64gc")):
            with self.subTest(key=key):
                self.assertIsNone(self._normalize({"kind": "riscv", key: value}))

    def test_explicit_preset_is_not_touched(self):
        for name in preset_names():
            with self.subTest(preset=name):
                self.assertIsNone(self._normalize(target_config(name)))

    def test_unknown_board_falls_back_to_scalar(self):
        with (
            mock.patch.object(capabilities, "detect_soc", return_value=None),
            mock.patch.object(capabilities, "validate_target", return_value=[]),
        ):
            cfg = self._normalize("riscv")
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["march"], "rv64gc")
        self.assertNotIn("rvv", cfg)

    def test_other_targets_are_ignored(self):
        self.assertIsNone(self._normalize("cuda"))
        self.assertIsNone(self._normalize({"kind": "c"}))
        self.assertIsNone(self._normalize("riscv64"))


class PrefillPolicyTests(unittest.TestCase):
    """Batched prefill is a per-SoC decision: 1.4x on K3, 0.62x on K1."""

    def test_table_covers_every_preset(self):
        self.assertEqual(set(RISCV_PREFILL_POLICY), set(RISCV_TARGET_PRESETS))

    def test_k1_is_nobatch_and_k3_is_batch(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TL_PREFILL", None)
            self.assertEqual(prefill_policy("k1"), "nobatch")
            self.assertEqual(prefill_policy("k3-x100"), "batch")
            self.assertEqual(prefill_policy("k3-a100"), "batch")

    def test_unknown_soc_is_conservative(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TL_PREFILL", None)
            self.assertEqual(prefill_policy("sg2042"), "nobatch")

    def test_env_override_and_validation(self):
        with mock.patch.dict(os.environ, {"TL_PREFILL": "batch"}):
            self.assertEqual(prefill_policy("k1"), "batch")
        with mock.patch.dict(os.environ, {"TL_PREFILL": "nobatch"}):
            self.assertEqual(prefill_policy("k3-x100"), "nobatch")
        with mock.patch.dict(os.environ, {"TL_PREFILL": "maybe"}), self.assertRaises(ValueError):
            prefill_policy("k1")

    def test_none_uses_detected_board(self):
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(capabilities, "detect_soc", return_value="k1"),
        ):
            os.environ.pop("TL_PREFILL", None)
            self.assertEqual(prefill_policy(), "nobatch")
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(capabilities, "detect_soc", return_value="k3-x100"),
        ):
            os.environ.pop("TL_PREFILL", None)
            self.assertEqual(prefill_policy(), "batch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
