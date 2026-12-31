# SPDX-License-Identifier: MIT
"""Parity, byte-pack scoring, and determinism tests for compiled C11/NEON trit256."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bitnet_mlx.core.sha_trit_tags import (
    GENESIS_256,
    GENESIS_TRIT256,
    alias16,
    trit256_close,
    trit256_digest,
    trit256_hex,
)
from bitnet_mlx.core.trit256_c11 import (
    load_trit256_c11_lib,
    score_pack_bytes,
    selftest as c11_selftest,
    trit256_close_c11,
    trit256_digest_c11,
    trit256_hex_c11,
    verify_pack_bytes,
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestTrit256C11(unittest.TestCase):
    def test_c11_compiled_and_boundary_lengths_exact_parity(self) -> None:
        lib, tier = load_trit256_c11_lib()
        self.assertIsNotNone(lib)
        self.assertIn("T2_c11", tier)

        # Boundary lengths covering every byte%27 / length-trit / multi-block transition (up to 729+)
        lengths = (0, 1, 2, 25, 26, 27, 28, 53, 54, 55, 128, 200, 728, 729, 730, 4096, 16384)
        for length in lengths:
            payload = bytes(((i * 73 + 19) & 0xFF) for i in range(length))
            c_trits = trit256_digest_c11(payload)
            p_trits = trit256_digest(payload)
            self.assertEqual(c_trits, p_trits, msg=f"trit mismatch at length={length}")
            self.assertEqual(trit256_hex_c11(payload), trit256_hex(payload), msg=f"hex mismatch at length={length}")

    def test_custom_rounds_and_no_feedforward_parity(self) -> None:
        probe = b"custom rounds & round >= 256 overflow test " * 2
        for pb, fin, ff in ((4, 16, False), (4, 16, True), (16, 260, True), (1, 1, True)):
            self.assertEqual(
                trit256_digest_c11(probe, rounds_per_block=pb, final_rounds=fin, feedforward=ff),
                trit256_digest(probe, rounds_per_block=pb, final_rounds=fin, feedforward=ff),
            )
            self.assertEqual(
                trit256_hex_c11(probe, rounds_per_block=pb, final_rounds=fin, feedforward=ff),
                trit256_hex(probe, rounds_per_block=pb, final_rounds=fin, feedforward=ff),
            )

    def test_close_parity_and_fail_closed_rejections(self) -> None:
        body = {"module": "trit256_c11", "seq": 7, "ok": True}
        self.assertEqual(trit256_close_c11(GENESIS_TRIT256, body)["digest"], trit256_close(GENESIS_TRIT256, body)["digest"])
        self.assertEqual(trit256_close_c11(GENESIS_256, body)["digest"], trit256_close(GENESIS_256, body)["digest"])

        with self.assertRaises(ValueError):
            trit256_close_c11(alias16(GENESIS_256), body)
        with self.assertRaises(ValueError):
            trit256_close_c11(GENESIS_TRIT256, {"timestamp": "2026-12-30"})

    def test_goldend_and_compiler_vendored_cross_parity(self) -> None:
        muse_121 = REPO_ROOT.parent / "docs" / "testbench_muse-dev" / "121-milestone-hold"
        g_core_p = REPO_ROOT.parent / "goldend" / "src" / "goldend" / "core.py"
        g_t256_p = muse_121 / "goldend" / "goldend" / "trit256.py"
        if g_core_p.is_file() and g_t256_p.is_file():
            import types

            goldend_pkg = types.ModuleType("goldend_pkg")
            goldend_pkg.__path__ = [str(g_t256_p.parent)]
            sys.modules["goldend_pkg"] = goldend_pkg
            g_core = _load_mod("goldend_pkg.core", REPO_ROOT.parent / "goldend" / "src" / "goldend" / "core.py")
            g_sha = _load_mod("goldend_pkg.sha_tag126", muse_121 / "goldend" / "goldend" / "sha_tag126.py")
            if g_core is not None and g_sha is not None:
                sys.modules["goldend_pkg.core"] = g_core
                sys.modules["goldend_pkg.sha_tag126"] = g_sha
                g_trit = _load_mod("goldend_pkg.trit256", g_t256_p)
                if g_trit is not None:
                    for sample in (b"probe", b"", b"goldend-osai-omega/1" * 4):
                        self.assertEqual(trit256_hex_c11(sample), g_trit.trit256_hex(sample))

        tp_engine_p = muse_121 / "tritpack-compiler-engine" / "tritpack" / "engine.py"
        tp_score_p = muse_121 / "tritpack-compiler-engine" / "tritpack" / "trit256_score.py"
        if tp_engine_p.is_file() and tp_score_p.is_file():
            import types

            tp_pkg = types.ModuleType("tp_pkg")
            tp_pkg.__path__ = [str(tp_engine_p.parent)]
            sys.modules["tp_pkg"] = tp_pkg
            tp_eng = _load_mod("tp_pkg.engine", tp_engine_p)
            if tp_eng is not None:
                sys.modules["tp_pkg.engine"] = tp_eng
                tp_sc = _load_mod("tp_pkg.trit256_score", tp_score_p)
                if tp_sc is not None:
                    for sample in (b"probe", b"compiler vendored parity", b"A" * 54):
                        self.assertEqual(trit256_hex_c11(sample), tp_sc.trit256_hex(sample))

    def test_byte_level_pack_scoring_and_tamper_detection(self) -> None:
        files = [
            ("a.py", b"print('a')\n" * 10),
            ("b.bin", bytes(range(256))),
            ("dir/c.json", b'{"protocol":"goldend-osai-omega/1"}'),
        ]
        scored = score_pack_bytes(files, pack_close_256=GENESIS_256)
        self.assertEqual(scored["trit256_files"], 3)
        self.assertEqual(len(scored["trit256_manifest_close"]), 82)
        self.assertFalse(scored["candidate_default"])
        self.assertTrue(scored["non_cryptographic"])
        self.assertTrue(verify_pack_bytes(files, GENESIS_256, scored["trit256_manifest_close"]))

        # Bit flip in raw file bytes must be detected even if path & size stay identical
        tampered = [
            ("a.py", b"print('a')\n" * 10),
            ("b.bin", bytes([b ^ 1 if i == 128 else b for i, b in enumerate(range(256))])),
            ("dir/c.json", b'{"protocol":"goldend-osai-omega/1"}'),
        ]
        self.assertFalse(verify_pack_bytes(tampered, GENESIS_256, scored["trit256_manifest_close"]))

    def test_rerun_deterministic_selftest_close(self) -> None:
        r1 = c11_selftest()
        r2 = c11_selftest()
        self.assertEqual(r1["selftest"], "PASS")
        self.assertEqual(r1["close_256"], r2["close_256"])
        self.assertEqual(r1["trit256_alias16"], r2["trit256_alias16"])
        self.assertLess(r1["bench"]["payload_128b"]["c11_neon_trit256_us"], r1["bench"]["payload_128b"]["baseline_python_trit256_us"])


if __name__ == "__main__":
    unittest.main()
