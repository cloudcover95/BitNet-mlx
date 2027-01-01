# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from bitnet_mlx.core import mem_ledger as ml

class MemLedger(unittest.TestCase):
    def test_registry32_sealed(self):
        self.assertEqual(len(ml.MEM_REGISTRY32), 32)
        self.assertIs(ml.resolve_mem_vars()["train"], False)
        with self.assertRaises(ml.VariableViolation):
            ml.resolve_mem_vars({"train": True})
    def test_flagstaff_chain_tamper(self):
        self.assertEqual(ml.flagstaff_route([True] * 6), "routed")
        r1 = ml.emit_record(0, "0" * 16, "core", {"acc_milli": 600})
        r2 = ml.emit_record(1, r1["close"], "core", {"acc_milli": 579})
        self.assertTrue(ml.verify_chain([r1, r2])["ok"])
        r2["metrics_milli"]["acc_milli"] = 999
        self.assertFalse(ml.verify_chain([r1, r2])["ok"])

if __name__ == "__main__":
    unittest.main()
