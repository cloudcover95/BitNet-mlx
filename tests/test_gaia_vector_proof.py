# SPDX-License-Identifier: MIT
"""Standing Gaia I2_S vector proofs and cross-parity tests against goldend & tritpack."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bitnet_mlx.core.trit_pack_front import (
    cap_of,
    gamma_of,
    junior_absmean,
    pack_i2s_bytes,
    pack_i2s_hex,
    pack_i2s_ms_hex,
    unpack_i2s_strict,
)

# Frozen canonical reference vectors verified directly against goldend.core & tritpack.engine
CANONICAL_GAIA_VS_MS = (
    ([0, 1, -1, 0], "24", "49"),
    ([1, 0, -1, 1], "61", "86"),
    ([0, 0, 0, 0], "00", "55"),
    ([1, 1, 1, 1], "55", "aa"),
    ([-1, -1, -1, -1], "aa", "00"),
    ([1, -1, 0, 1, 0, 1, -1, 0], "4924", "9249"),
)

# Frozen canonical goldend.core junior_absmean reference vectors (weights, expected_trits, expected_i2s_hex, expected_gamma)
FROZEN_GOLDEND_FLOAT_PROBES = (
    ([0.4, -0.8, 0.0, 0.9, -0.1, 1.5, -2.0, 0.5], [1, -1, 0, 1, 0, 1, -1, 1], "4964", 0.7125),
    ([0.0, 100.0, -0.5, 0.25, -50.0, 0.1, 0.3, -0.2], [0, 1, 0, 0, -1, 0, 0, 0], "0402", 12.66875),
    ([0.2, -0.4, 0.6, -0.8, 1.0, -1.2], [0, -1, 1, -1, 1, -1], "9809", 0.6666666666666666),
    ([0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0], "00", 0.0),
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestGaiaVectorProof(unittest.TestCase):
    def test_pinned_gaia_and_labelled_ms_vectors(self) -> None:
        for trits, expected_gaia, expected_ms in CANONICAL_GAIA_VS_MS:
            got_gaia = pack_i2s_hex(trits)
            got_ms = pack_i2s_ms_hex(trits)
            self.assertEqual(got_gaia, expected_gaia)
            self.assertEqual(got_ms, expected_ms)
            self.assertEqual(unpack_i2s_strict(got_gaia, len(trits), rail="gaia"), trits)
            self.assertEqual(unpack_i2s_strict(got_ms, len(trits), rail="ms"), trits)
            # Never conflate Gaia internal I2_S with MS export except single edge coincidence
            if trits == [0, 1, -1, 0]:
                self.assertEqual(got_gaia, "24")
                self.assertEqual(got_ms, "49")

    def test_non_multiple_of_4_lengths_roundtrip(self) -> None:
        for n in (1, 2, 3, 5, 7, 63, 64, 65, 162):
            trits = [((i * 5 + 1) % 3) - 1 for i in range(n)]
            g_hex = pack_i2s_hex(trits)
            m_hex = pack_i2s_ms_hex(trits)
            self.assertEqual(len(bytes.fromhex(g_hex)), (n + 3) // 4)
            self.assertEqual(len(bytes.fromhex(m_hex)), (n + 3) // 4)
            self.assertEqual(unpack_i2s_strict(g_hex, n, rail="gaia"), trits)
            self.assertEqual(unpack_i2s_strict(m_hex, n, rail="ms"), trits)

    def test_strict_fail_closed_rejections(self) -> None:
        # 0b11 illegal crumb rejected in every position (crumbs 0, 1, 2, 3)
        for bad_hex in ("03", "0c", "30", "c0"):
            with self.assertRaises(ValueError):
                unpack_i2s_strict(bad_hex, 4, rail="gaia")
            with self.assertRaises(ValueError):
                unpack_i2s_strict(bad_hex, 4, rail="ms")

        # Nonzero tail padding trit rejected fail-closed (gaia and ms)
        for bad_hex, n in (("10", 1), ("40", 2), ("80", 3)):
            with self.assertRaises(ValueError):
                unpack_i2s_strict(bad_hex, n, rail="gaia")
        with self.assertRaises(ValueError):
            unpack_i2s_strict("05", 1, rail="ms")  # tail nibble = 00 -> -1 != 0

        # Non-trit inputs rejected without silent coercion
        for bad_seq in ([True, 0, -1, 0], [False, 1, 0, -1], [2, 0, -1, 0], [-2, 0, 0, 0]):
            with self.assertRaises(ValueError):
                pack_i2s_bytes(bad_seq)

        # Non-finite floats rejected fail-closed
        for bad_float in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                cap_of([0.1, bad_float, -0.2])
            with self.assertRaises(ValueError):
                junior_absmean([0.1, bad_float, -0.2])

    def test_frozen_goldend_float_and_packing_parity(self) -> None:
        for weights, exp_trits, exp_hex, exp_gamma in FROZEN_GOLDEND_FLOAT_PROBES:
            res = junior_absmean(weights, winsor_p95=True)
            g_res = gamma_of(weights)
            self.assertEqual(res["trits"], exp_trits)
            self.assertEqual(res["i2s_hex"], exp_hex)
            self.assertAlmostEqual(res["scale"], exp_gamma, places=12)
            self.assertAlmostEqual(g_res["gamma"], exp_gamma, places=12)
            self.assertEqual(g_res["i2s_hex"], exp_hex)

    def test_live_cross_parity_against_sibling_goldend_and_tritpack(self) -> None:
        parent = REPO_ROOT.parent
        goldend_core_path = parent / "goldend" / "src" / "goldend" / "core.py"
        tritpack_engine_path = (
            parent / "docs" / "testbench_muse-dev" / "121-milestone-hold" / "tritpack-compiler-engine" / "tritpack" / "engine.py"
        )
        gc = _load_module("goldend_core_parity", goldend_core_path) if goldend_core_path.is_file() else None
        tp = _load_module("tritpack_engine_parity", tritpack_engine_path) if tritpack_engine_path.is_file() else None

        probes_float = [
            [(((i * 19 + idx * 7) % 41) - 20) / 5.0 for i in range((idx % 12) + 1)]
            for idx in range(24)
        ] + [[0.0, 100.0, -0.5, 0.25, -50.0, 0.1, 0.3, -0.2]]

        if gc is not None:
            for trits, _, _ in CANONICAL_GAIA_VS_MS:
                self.assertEqual(pack_i2s_hex(trits), gc.pack_i2s_hex(trits, "gaia"))
                self.assertEqual(pack_i2s_ms_hex(trits), gc.pack_i2s_hex(trits, "ms"))
                self.assertEqual(gc.unpack_trits(bytes.fromhex(pack_i2s_hex(trits)), len(trits), "gaia"), trits)
            for idx, ws in enumerate(probes_float):
                b = junior_absmean(ws, winsor_p95=True)
                g = gc.junior_absmean(ws, winsor_p95=True)
                self.assertEqual(b["trits"], g["trits"], msg=f"trits mismatch at probe {idx}")
                self.assertEqual(b["i2s_hex"], g["i2s_hex"], msg=f"i2s_hex mismatch at probe {idx}")
                self.assertAlmostEqual(b["scale"], g["scale"], places=12, msg=f"gamma mismatch at probe {idx}")

        if tp is not None:
            for trits, _, _ in CANONICAL_GAIA_VS_MS:
                self.assertEqual(pack_i2s_hex(trits), tp.pack_i2s(trits, "gaia").hex())
                self.assertEqual(pack_i2s_ms_hex(trits), tp.pack_i2s(trits, "ms").hex())
                self.assertEqual(tp.unpack_i2s(bytes.fromhex(pack_i2s_hex(trits)), len(trits), "gaia"), trits)
            for idx, ws in enumerate(probes_float):
                b = junior_absmean(ws, winsor_p95=True)
                self.assertEqual(b["i2s_hex"], tp.pack_i2s(b["trits"], "gaia").hex(), msg=f"tp mismatch {idx}")


if __name__ == "__main__":
    unittest.main()
