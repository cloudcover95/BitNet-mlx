# SPDX-License-Identifier: MIT
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import modern  # noqa: E402


class TestModern(unittest.TestCase):
    def test_clean_etches(self):
        s = modern.scan("import hashlib\n# JUNIOR_SVD=0\n")
        self.assertEqual(s["class"], "etched")
        self.assertEqual(s["modern_milli"], 1000)

    def test_negation_not_finding(self):
        s = modern.scan("apache culled, never docker, svd refused\n")
        self.assertEqual(s["findings"], 0)

    def test_hard_holds(self):
        s = modern.scan("x = np.linalg.svd(a)\napp.run('0.0.0.0')\n")
        self.assertEqual(s["class"], "held")
        self.assertEqual(s["hard"], 2)

    def test_minor_passes(self):
        s = modern.scan("import numpy as np\n")
        self.assertEqual(s["class"], "passed")
        self.assertEqual(s["minor"], 1)

    def test_plan_archive_never_delete(self):
        p = modern.plan(modern.scan("import docker\nx='parquet'\n"))
        self.assertTrue(p["archive_never_delete"])
        self.assertTrue(all(not s["delete"] for s in p["steps"]))
        self.assertEqual(p["done"], 0)

    def test_record_verify_align(self):
        prev = "00" * 32
        a = modern.record("bitnet_mlx", "m.py", "import numpy\n", prev)
        b = modern.record("junioragi_sdk", "m.py", "import hashlib\n",
                          a["close_256"])
        v = modern.verify([a, b])
        self.assertEqual(v["denominator"], 2)
        self.assertTrue(modern.align([a, b])["aligned"])
        self.assertFalse(any(a["flags"].values()))

    def test_tamper_refused(self):
        a = modern.record("bitnet_mlx", "m.py", "x=1\n", "00" * 32)
        a["hard"] = 9
        with self.assertRaises(ValueError):
            modern.verify([a])

    def test_gate_tie_photon(self):
        self.assertEqual(modern.classify(-320), "photon")
        self.assertEqual(modern.classify(-319), "etched")
        self.assertEqual(modern.classify(-321), "passed")

    def test_telemetry_status(self):
        a = modern.record("junioragi_sdk", "m.py", "x=1\n", "00" * 32)
        t = modern.telemetry(a, "pin:live")
        self.assertEqual(t["float_bytes"], 0)
        self.assertTrue(t["weights_absent"])
        self.assertEqual(modern.status("bitnet_mlx")["slot"], 2)

    def test_bench_exact(self):
        b = modern.bench(400)
        self.assertEqual((b["etched"], b["passed"], b["held"]),
                         (100, 200, 100))
        self.assertEqual(b["findings"], 700)
        self.assertEqual(b, modern.bench(400))


if __name__ == "__main__":
    unittest.main()
