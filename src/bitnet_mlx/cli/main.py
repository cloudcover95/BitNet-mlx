# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Headless pure-research CLI for BitNet-mlx (zero third-party CLI dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.trit_pack_front import BIND_HOST, PROTOCOL
from bitnet_mlx.mcp_stdio import run_stdio
from bitnet_mlx.package_status import package_status, selftest as pkg_selftest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bitnet-mlx-cli",
        description="Headless pure-research CLI for BitNet-mlx (goldend-osai-omega/1)",
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("status", help="Emit read-only JuniorGOOS v00 lean status JSON")
    sub.add_parser("info", help="Alias for status")
    sub.add_parser("selftest", help="Verify v00 headless invariants")
    sub.add_parser("mcp", help="Launch read-only JSON-RPC 2.0 MCP stdio server")
    serve_p = sub.add_parser("serve", help="Declined for pure research headless profile")
    serve_p.add_argument("--host", default=BIND_HOST)
    sub.add_parser("ui", help="Declined for pure research headless profile")

    args = parser.parse_args(argv)
    cmd = args.cmd or "status"

    if cmd in ("status", "info"):
        print(json.dumps(package_status(), indent=2))
        return 0
    if cmd == "selftest":
        print(json.dumps(pkg_selftest(), indent=2))
        return 0
    if cmd == "mcp":
        return run_stdio()
    if cmd == "serve":
        if args.host != BIND_HOST:
            print(json.dumps({"status": "REJECTED_NON_LOOPBACK", "protocol": PROTOCOL, "allowed_bind": BIND_HOST}, indent=2))
            return 2
        print(
            json.dumps(
                {
                    "status": "DECLINED_PURE_RESEARCH_TOOL",
                    "protocol": PROTOCOL,
                    "reason": "HTTP/web presentation server omitted; use `bitnet-mlx --mcp` over stdio.",
                },
                indent=2,
            )
        )
        return 0
    if cmd == "ui":
        print(
            json.dumps(
                {
                    "status": "DECLINED_PURE_RESEARCH_TOOL",
                    "protocol": PROTOCOL,
                    "ui_surfaces": 0,
                    "reason": "No UI or dashboard surfaces permitted in BitNet-mlx.",
                },
                indent=2,
            )
        )
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
