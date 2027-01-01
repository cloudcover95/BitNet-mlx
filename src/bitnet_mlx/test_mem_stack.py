# SPDX-License-Identifier: MIT
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from mem_stack import (FLAGS, MemStack, bench, classify, pack_gaia,
                   probe, quantize_milli, route, score, unpack_gaia)


class T(unittest.TestCase):
    def test_gaia(self):
        v = (0, 1, -1, 0) + (0,) * 60
        self.assertEqual(pack_gaia(v)[0], 0x24)
        self.assertEqual(pack_gaia(v, ms=True)[0], 0x49)
        self.assertEqual(unpack_gaia(pack_gaia(v)), v)
        with self.assertRaises(ValueError):
            unpack_gaia(bytes([0xFF]) + bytes(15))

    def test_score_gate(self):
        a = (1,) * 64
        self.assertEqual(score(a, a), 704)
        self.assertEqual(classify(-320), "photon")
        self.assertEqual(classify(-319), "etched")
        self.assertEqual(classify(-321), "passed")

    def test_float_refused(self):
        m = MemStack()
        with self.assertRaises(ValueError):
            m.remember((0,) * 64, mag_milli=1.5)
        with self.assertRaises(ValueError):
            quantize_milli([1.0] * 64)

    def test_quantize(self):
        vec, mag = quantize_milli([1000] * 32 + [-1000] * 32)
        self.assertEqual(vec[:32], (1,) * 32)
        self.assertEqual(vec[32:], (-1,) * 32)
        self.assertGreater(mag, 0)
        vec, mag = quantize_milli([0] * 64)
        self.assertEqual((vec, mag), ((0,) * 64, 0))

    def test_recall_abstain(self):
        m = MemStack()
        m.remember((1,) * 64, plane="os")
        r = m.recall((-1,) * 64)
        self.assertTrue(r["abstain"])
        self.assertEqual(r["scored"], 1)
        r = m.recall((1,) * 64, plane="os")
        self.assertEqual(len(r["hits"]), 1)
        self.assertFalse(r["abstain"])

    def test_plane_filter(self):
        m = MemStack()
        m.remember((1,) * 64, plane="cad")
        self.assertEqual(m.recall((1,) * 64, plane="media")["scored"], 0)

    def test_close_linked(self):
        m = MemStack()
        a = m.remember((0,) * 64)
        b = m.remember((1,) * 64)
        self.assertEqual(b["prev"], a["close"])
        self.assertEqual(len(b["close_256"]), 64)

    def test_consolidate_held(self):
        m = MemStack(max_short=1)
        m.remember((1,) * 64, tier="long")
        m.remember((-1,) * 64)   # short 1
        m.remember((0,) * 64)    # overflow: oldest vs long not etched
        self.assertEqual(len(m.held), 1)
        self.assertEqual(m.status()["tiers"]["long"], 1)

    def test_probe_route(self):
        p = probe({"mlx": False, "c11": True})
        self.assertEqual(p["mlx"], "skip_absent")
        self.assertEqual(p["c11"], "present_parity_gate")
        votes = {f"v{i}_ok": True for i in range(1, 7)}
        pkt = {"plane": "notes", "vec": (0,) * 64}
        self.assertEqual(route(pkt, votes)["decision"], "etched")
        votes["v3_ok"] = False
        self.assertEqual(route(pkt, votes)["decision"], "held")

    def test_flags_bench(self):
        self.assertTrue(all(v is False for v in FLAGS.values()))
        b1, b2 = bench(), bench()
        self.assertEqual(b1["close"], b2["close"])
        self.assertEqual(b1["n"], 400)
        self.assertFalse(b1["status"]["weights_present"])


if __name__ == "__main__":
    unittest.main()
