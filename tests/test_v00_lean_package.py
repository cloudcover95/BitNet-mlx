# SPDX-License-Identifier: MIT
"""Verification tests for JuniorGOOS v00 headless lean packaging in BitNet-mlx."""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bitnet_mlx.cli.main import main as cli_main
from bitnet_mlx.package_status import main as pkg_main, package_status


class TestV00LeanPackage(unittest.TestCase):
    def test_v00_lean_status_zero_deps_and_zero_ui(self) -> None:
        r1 = package_status()
        r2 = package_status()

        self.assertEqual(r1["status"], "ready")
        self.assertEqual(r1["selftest"], "PASS")
        self.assertTrue(r1["zero_base_deps"])
        self.assertEqual(r1["dependencies"], [])
        self.assertEqual(r1["license"], "MIT")
        self.assertEqual(r1["entry_points"], {"bitnet-mlx": "bitnet_mlx.package_status:main"})
        self.assertTrue(r1["pure_research_headless"])
        self.assertEqual(r1["ui_files_count"], 0)
        self.assertEqual(r1["ui_files"], [])
        self.assertTrue(r1["invariants_ok"])
        self.assertTrue(r1["read_only"])
        self.assertFalse(r1["watts_measured"])
        self.assertEqual(r1["lean6_profile"]["module_count"], 6)
        self.assertGreater(r1["lean6_profile"]["total_bytes"], 10_000)

        # All safety flags locked false
        for flag_name, flag_val in r1["flags"].items():
            self.assertFalse(flag_val, msg=flag_name)

        # Content-only deterministic close
        self.assertEqual(r1["close_256"], r2["close_256"])
        self.assertEqual(r1["trit256_alias16"], r2["trit256_alias16"])

    def test_ui_request_explicitly_declined_and_headless_cli_works(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = pkg_main(["--ui"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "DECLINED_PURE_RESEARCH_TOOL")
        self.assertEqual(payload["ui_surfaces"], 0)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["status"])
        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(buf2.getvalue())["status"], "ready")


if __name__ == "__main__":
    unittest.main()
