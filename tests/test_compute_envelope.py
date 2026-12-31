# SPDX-License-Identifier: MIT
"""Unit tests for M4 per-surface compute envelope accounting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bitnet_mlx.evaluation.compute_envelope import measure_compute_envelope


class TestComputeEnvelope(unittest.TestCase):
    def test_all_five_surfaces_pass_and_rerun_deterministic(self) -> None:
        r1 = measure_compute_envelope()
        r2 = measure_compute_envelope()

        self.assertEqual(r1["selftest"], "PASS")
        self.assertTrue(r1["all_budgets_pass"])
        self.assertFalse(r1["watts_measured"])
        self.assertTrue(r1["fixture"])
        self.assertFalse(r1["trained_checkpoint_present"])

        for name in ("tag_cost", "gate_scan_cost", "prequant_projection_cost", "kv_cache_cost", "mcp_tool_latency"):
            sec = r1["surfaces"][name]
            self.assertEqual(sec["evidence"], "measured-here", msg=name)
            self.assertTrue(sec["budget_pass"], msg=name)

        self.assertEqual(r1["surfaces"]["prequant_projection_cost"]["theoretical_4b_decode_1tok_s"]["evidence"], "theoretical")
        self.assertEqual(r1["close_256"], r2["close_256"])
        self.assertEqual(r1["trit256_alias16"], r2["trit256_alias16"])


if __name__ == "__main__":
    unittest.main()
