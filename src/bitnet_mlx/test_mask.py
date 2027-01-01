# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import mask as m

def rows(q, split="s1"):
    return [m.row(p, q, 500, split, i)
            for i, p in enumerate(m.PLANES)]

class T(unittest.TestCase):
    def test_pack(self):
        pos, neg = m.masks([0, 1, -1, 0] + [0] * 60)
        self.assertEqual(m.pack_masks(pos, neg)[0], 0x24)
        self.assertEqual(m.pack_masks(pos, neg, "ms")[0], 0x49)
        self.assertEqual(m.unpack_masks(
            m.pack_masks(pos, neg)), (pos, neg))
        self.assertEqual(m.unpack_masks(
            m.pack_masks(pos, neg, "ms"), "ms"), (pos, neg))
        with self.assertRaises(m.MaskViolation):
            m.unpack_masks(bytes([0xff]) + bytes(15))
    def test_quantize(self):
        pos, neg, gamma, zero = m.quantize_milli(
            [1000] * 32 + [-1000] * 32)
        self.assertEqual((pos.bit_count(), neg.bit_count()),
                         (32, 32))
        self.assertEqual(gamma, 1000)
        # strict deadband: below gamma/2 -> zero
        pos, neg, _, zero = m.quantize_milli(
            [1000] * 32 + [250] * 32)
        self.assertEqual((pos.bit_count(), neg, zero),
                         (32, 0, 500))
        with self.assertRaises(m.MaskViolation):
            m.quantize_milli([1.5] * 64)
        with self.assertRaises(m.MaskViolation):
            m.quantize_milli([True] * 64)
    def test_score(self):
        for q, r in m._gen(50, 7):
            qp, qn = m.masks(q)
            for plane, pos, neg, *_ in r:
                a, b = m.vec_of(qp, qn), m.vec_of(pos, neg)
                dot = sum(x * y for x, y in zip(a, b))
                ham = sum(abs(x - y) for x, y in zip(a, b))
                self.assertEqual(
                    m.score_masks(qp, qn, pos, neg),
                    11 * dot - 9 * ham)
    def test_fold(self):
        q = [1, -1, 0, 1] * 16
        prep = m.prepare(rows(q), "s1")
        fp, fn = m.fold_masks(prep)
        self.assertEqual((fp, fn), m.masks(q))
        prep2 = m.prepare(rows(q)[:3], "s1")
        self.assertEqual(prep2[1], 0b000111)
    def test_reflect(self):
        pos, _ = m.masks([1] + [0] * 63)
        for axis in range(3):
            self.assertEqual(
                m.reflect(m.reflect(pos, axis), axis), pos)
        self.assertNotEqual(m.reflect(pos, 0), pos)
    def test_infer(self):
        q = [1, -1, 1, 0] * 16
        # identical rows tie margin 0 -> photon, never etch
        rec = m.infer(q, rows(q), "s1")
        self.assertEqual(rec["decision"], "photon")
        self.assertTrue(m.verify(rec))
        self.assertEqual(rec["flag_mask"], 0)
        self.assertFalse(rec["flags"]["train"])
        self.assertEqual(rec["quant"]["float_bytes"], 0)
        # one clear winner etches when votes pass
        q2 = list(q); q2[0] = 0; q2[1] = 0
        rs = [m.row("os", q, 500, "s1"),
              m.row("vault", q2, 500, "s1"),
              m.row("notes", [-1] * 64, 500, "s1")]
        rec2 = m.infer(q, rs, "s1")
        self.assertEqual(rec2["decision"], "etched")
        self.assertEqual(rec2["vote_mask"], m.VOTE_ALL)
        self.assertEqual(rec2["plane"], "os")
    def test_absent(self):
        q = [1] * 64
        rec = m.infer(q, [], "s1")
        self.assertIsNone(rec["plane"])
        self.assertEqual(rec["decision"], "passed")
        self.assertTrue(m.verify(rec))
        with self.assertRaises(m.MaskViolation):
            m.prepare(rows(q, "other"), "s1")
    def test_summary_batch(self):
        q = [1, -1, 0, 1] * 16
        prep = m.prepare(rows(q), "s1")
        qp, qn = m.masks(q)
        s = m.summary_masks(qp, qn, prep)
        r = m.infer_masks(qp, qn, prep)
        self.assertEqual(s["decision"], r["decision"])
        self.assertIsNone(s["close"])
        self.assertEqual(len(m.infer_batch(
            [(qp, qn)] * 3, prep, summary=True)), 3)
    def test_box_clone(self):
        q = [1, -1, 1, 0] * 16
        prep = m.prepare(rows(q), "s1")
        qp, qn = m.masks(q)
        box = m.MaskBox(prep); twin = box.clone()
        self.assertEqual(box(qp, qn), twin(qp, qn))
        box(qp, qn)
        self.assertNotEqual(box.state, twin.state)
    def test_probe_sealed_bench(self):
        for p in m.PROBES:
            self.assertEqual(m.probe(p)["state"],
                             "skip_absent")
        with self.assertRaises(m.MaskViolation):
            m.resolve_vars({"train": 1})
        with self.assertRaises(m.MaskViolation):
            m.resolve_vars({"nope": 1})
        b1, b2 = m.bench(400), m.bench(400)
        self.assertEqual(b1, b2)
        self.assertEqual(sum(b1["counts"].values()), 400)
        rec = m.infer([1] * 64, rows([1] * 64), "s1")
        rec["score"] += 1
        self.assertFalse(m.verify(rec))
        self.assertEqual(m.audit()["junior_svd"], 0)

if __name__ == "__main__":
    unittest.main()
