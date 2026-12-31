# SPDX-License-Identifier: MIT
"""Unit tests for the gamma-fold & sponge adversarial review of `trit256`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bitnet_mlx.evaluation.trit256_adversarial import run_adversarial_review


class TestTrit256Adversarial(unittest.TestCase):
    def test_adversarial_review_structure_empirical_and_determinism(self) -> None:
        r1 = run_adversarial_review()
        r2 = run_adversarial_review()

        self.assertEqual(r1["selftest"], "PASS")
        self.assertTrue(r1["non_cryptographic"])
        self.assertFalse(r1["candidate_default"])
        self.assertFalse(r1["watts_measured"])

        a1 = r1["attack1_structured_low_entropy"]
        self.assertGreaterEqual(a1["samples"], 1024)
        self.assertEqual(a1["collisions"], 0)
        self.assertTrue(a1["bias_within_p001"])

        a2 = r1["attack2_sponge_and_length_extension"]
        self.assertEqual(a2["sponge_capacity_trits"], 0)
        self.assertTrue(a2["k5_plus1_unreachable"])
        self.assertTrue(a2["length_suffix_mod729_wrap"])
        self.assertFalse(a2["zero_trit_byte_present"])

        # Gamma-fold without feedforward must show strictly worse diffusion than full trit256
        no_ff = r1["attack4_gamma_fold_no_feedforward"]
        full_bit = r1["attack3_full_differentials"]["single_bit"]
        self.assertTrue(no_ff["distinguishable_4sigma_or_collision"])
        self.assertFalse(full_bit["distinguishable_4sigma_or_collision"])

        # Deterministic close matches byte-for-byte on rerun
        self.assertEqual(r1["close_256"], r2["close_256"])
        self.assertEqual(r1["trit256_alias16"], r2["trit256_alias16"])


if __name__ == "__main__":
    unittest.main()
