# SPDX-License-Identifier: MIT
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import now  # noqa: E402

V = tuple(1 if j % 3 == 0 else -1 if j % 3 == 1 else 0
          for j in range(64))


class TestNow(unittest.TestCase):
    def test_gaia(self):
        v = (0, 1, -1, 0) + (0,) * 60
        self.assertEqual(now.pack_gaia(v)[0], 0x24)
        self.assertEqual(now.pack_gaia(v, ms=True)[0], 0x49)

    def test_score_gate(self):
        p, n = now.masks(V)
        self.assertGreater(now.score_masks(p, n, p, n), now.GATE)
        self.assertEqual(now.classify(now.GATE), "photon")
        self.assertEqual(now.classify(now.GATE - 1), "passed")

    def test_plane_array_absent(self):
        a = now.plane_array({"notes": (V, 500)}, "s1")
        self.assertEqual(a["present"], 1)
        self.assertEqual(a["present_mask"], 1 << 2)
        self.assertFalse(a["rows"][0]["present"])
        with self.assertRaises(ValueError):
            now.plane_array({"bogus": (V, 1)}, "s1")
        with self.assertRaises(ValueError):
            now.plane_array({"notes": (V, 1.5)}, "s1")
        with self.assertRaises(ValueError):
            now.plane_array({"notes": (V, 1)}, "")

    def test_folds_denominator(self):
        a = now.plane_array({p: (V, 100) for p in now.PLANES}, "s1")
        f = now.glass_folds(a)
        self.assertEqual(f["denominator"], 27)
        self.assertEqual(f["etched"] + f["photon"] + f["passed"]
                         + f["absent"], 27)
        empty = now.glass_folds(now.plane_array({}, "s1"))
        self.assertEqual(empty["absent"], 27)

    def test_reflect_involution(self):
        p, _ = now.masks(V)
        for axis in ("x", "y", "z"):
            self.assertEqual(now._reflect(now._reflect(p, axis), axis), p)

    def test_telemetry(self):
        t = now.telemetry(V, 250)
        self.assertEqual(t["pos"] + t["neg"] + t["zero"], 64)
        self.assertEqual(t["float_bytes"], 0)
        self.assertTrue(t["weights_absent"])

    def test_probe(self):
        self.assertEqual(now.probe("bitnet_mlx", "mlx", False)["state"],
                         "skip_absent")
        self.assertEqual(now.probe("bitnet_mlx", "mlx", True)["state"],
                         "parity_required")
        with self.assertRaises(ValueError):
            now.probe("junioragi_sdk", "mlx", False)

    def test_record(self):
        r = now.run_record("junioragi_sdk", "stock", V, 100, "s1",
                           "0" * 16)
        self.assertEqual(r["plane"], "stock")
        self.assertEqual(r["slot"], 16)
        self.assertFalse(r["train"])

    def test_status_flags(self):
        for repo in now.REPOS:
            s = now.status(repo)
            self.assertFalse(any(s["flags"].values()))
            self.assertEqual(s["junior_svd"], 0)
            self.assertEqual(s["roadmap_done"], 0)

    def test_bench_deterministic(self):
        a, b = now.bench(400), now.bench(400)
        self.assertEqual(a, b)
        self.assertEqual(a["fold_etched"] + a["fold_photon"]
                         + a["fold_passed"] + a["fold_absent"],
                         a["fold_denominator"])


if __name__ == "__main__":
    unittest.main()
