# SPDX-License-Identifier: MIT
"""Unit tests for zero-SVD ManifoldQuantizer, TriStateRouter, TernaryPipeline, and Signed Ternary Tanimoto."""
from __future__ import annotations

import os
import unittest

import junior_bitnet as jb


class TestConnectivityAndTanimoto(unittest.TestCase):
    def test_tanimoto_dual_parity_and_disjoint_zero(self) -> None:
        q = [1, -1, 1, 0] * 4
        neg_q = [-t for t in q]
        disjoint = [0, 0, 0, 1] * 4
        s_pos = jb.tanimoto_bitplane_score(q, q, dual_parity=True)
        s_neg = jb.tanimoto_bitplane_score(q, neg_q, dual_parity=True)
        s_dis = jb.tanimoto_bitplane_score([1, 1, 0, 0] * 4, [0, 0, 1, 1] * 4, dual_parity=True)
        self.assertEqual(s_pos["J"], 1.0)
        self.assertEqual(s_neg["J"], -1.0)
        self.assertTrue(s_neg["passes_tanimoto_gate"])
        self.assertEqual(s_dis["J"], 0.0)
        self.assertFalse(s_dis["passes_tanimoto_gate"])
        self.assertEqual(jb.tanimoto_bitplane_score(q, disjoint)["d_sym"], jb.tanimoto_bitplane_score(disjoint, q)["d_sym"])

    def test_zero_svd_manifold_quantizer_and_pipeline(self) -> None:
        prev_svd = os.environ.pop("JUNIOR_SVD", None)
        try:
            pipe = jb.TernaryPipeline()
            layers = {
                "l0": [((i % 5) - 2) * 0.4 for i in range(16)],
                "l1": [(((i * 3) % 5) - 2) * 0.4 for i in range(16)],
            }
            out = pipe.execute(layers, query=layers["l0"])
            self.assertFalse(out["manifold"]["svd_used"])
            self.assertEqual(out["routing"]["top_expert"], "land_touring")
            self.assertEqual(out["routing"]["top_trit_gate"], 1)
            self.assertEqual(len(out["close"]), 16)
        finally:
            if prev_svd is not None:
                os.environ["JUNIOR_SVD"] = prev_svd


if __name__ == "__main__":
    unittest.main()
