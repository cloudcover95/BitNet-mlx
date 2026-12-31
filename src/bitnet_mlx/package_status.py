# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorGOOS v00 lean headless status and self-verification surface for BitNet-mlx.

Pure research tool: zero required base dependencies (`dependencies = []`), MIT license,
single entry surface (`bitnet-mlx`), read-only status JSON, loopback `127.0.0.1` only,
and zero UI/dashboard presentation files (`ui_surfaces = 0`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bitnet_mlx.core.sha_trit_tags import (  # noqa: E402
    GENESIS_256,
    GENESIS_TRIT256,
    seal_transition_record,
)
from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, PROTOCOL, RATE  # noqa: E402

try:
    import tomllib as _tomllib  # type: ignore[import-not-found]
except ImportError:
    _tomllib = None

UI_EXTENSIONS = frozenset({".html", ".htm", ".css", ".jsx", ".tsx", ".vue", ".svelte"})


def _strip_toml_comment(line: str) -> str:
    in_quote = False
    quote_char = ""
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote and quote_char == '"':
            escaped = True
            continue
        if ch in ('"', "'"):
            if not in_quote:
                in_quote = True
                quote_char = ch
            elif quote_char == ch:
                in_quote = False
        elif ch == "#" and not in_quote:
            return line[:idx]
    return line


def _parse_toml_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("{") and s.endswith("}"):
        out: Dict[str, Any] = {}
        inner = s[1:-1].strip()
        if not inner:
            return out
        for part in inner.split(","):
            k, v = part.split("=", 1)
            out[k.strip()] = _parse_toml_scalar(v)
        return out
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return ast.literal_eval(s)


def _fallback_parse_toml(text: str) -> Dict[str, Any]:
    """Minimal stdlib TOML reader for Python 3.9–3.10 when tomllib is absent."""
    root: Dict[str, Any] = {}
    cur = root
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = _strip_toml_comment(lines[i]).strip()
        i += 1
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sect = line[1:-1].strip()
            target = root
            for part in sect.split("."):
                target = target.setdefault(part.strip(), {})
            cur = target
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if val.startswith("[") and "]" not in val:
            buf = [val]
            while i < len(lines):
                nxt = _strip_toml_comment(lines[i]).strip()
                i += 1
                if nxt:
                    buf.append(nxt)
                if "]" in nxt:
                    break
            val = " ".join(buf)
        if val.startswith("["):
            try:
                cur[key] = ast.literal_eval(val)
            except (SyntaxError, ValueError):
                inner = val[1:-1].strip()
                if inner.startswith("{") and inner.endswith("}"):
                    cur[key] = [_parse_toml_scalar(inner)]
                else:
                    cur[key] = inner
        else:
            cur[key] = _parse_toml_scalar(val)
    return root


def _load_pyproject(repo_root: Path) -> Dict[str, Any]:
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    if _tomllib is not None:
        return _tomllib.loads(text)
    return _fallback_parse_toml(text)


def package_status(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Compute read-only JuniorGOOS v00 headless lean package status and content close."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    data = _load_pyproject(root) if (root / "pyproject.toml").is_file() else {}
    proj = data.get("project", {})
    tool = data.get("tool", {}).get("bitnet_mlx", {})

    deps = proj.get("dependencies", None)
    scripts = proj.get("scripts", {})
    lic = proj.get("license", {}).get("text") if isinstance(proj.get("license"), dict) else proj.get("license")

    # Scan tree for UI presentation files and standalone Python/test sizes
    ui_files: List[str] = []
    src_py_files: List[Path] = []
    test_py_files: List[Path] = []
    for base_name in ("src", "tests", "docs"):
        sub = root / base_name
        if not sub.exists():
            continue
        for p in sorted(sub.rglob("*")):
            if "__pycache__" in p.parts or ".git" in p.parts or not p.is_file():
                continue
            if p.suffix.lower() in UI_EXTENSIONS:
                ui_files.append(str(p.relative_to(root)))
            elif p.suffix == ".py":
                if base_name == "src":
                    src_py_files.append(p)
                elif base_name == "tests":
                    test_py_files.append(p)

    for top_p in sorted(root.iterdir()):
        if top_p.is_file() and top_p.suffix.lower() in UI_EXTENSIONS:
            ui_files.append(str(top_p.relative_to(root)))

    lean_rel_paths = list(tool.get("lean_modules", []))
    lean_entries: List[Dict[str, Any]] = []
    lean_total_bytes = 0
    for rel in lean_rel_paths:
        p = root / rel
        if p.is_file():
            raw = p.read_bytes()
            lean_total_bytes += len(raw)
            lean_entries.append(
                {
                    "path": rel,
                    "present": True,
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        else:
            lean_entries.append({"path": rel, "present": False, "bytes": 0, "sha256": ""})

    total_src_bytes = sum(p.stat().st_size for p in src_py_files)
    total_test_bytes = sum(p.stat().st_size for p in test_py_files)

    invariants_ok = (
        lic == "MIT"
        and deps == []
        and scripts == {"bitnet-mlx": "bitnet_mlx.package_status:main"}
        and tool.get("protocol") == PROTOCOL
        and abs(float(tool.get("rate", 0.0)) - RATE) < 1e-9
        and tool.get("bind") == BIND_HOST
        and tool.get("junior_svd") == 0
        and tool.get("train") is False
        and tool.get("parquet") is False
        and tool.get("mint") is False
        and tool.get("socket") is False
        and tool.get("fetch") is False
        and tool.get("model_pull") is False
        and tool.get("ue5_launch") is False
        and tool.get("ml_kem") is False
        and tool.get("docker_default") is False
        and tool.get("watts_measured") is False
        and tool.get("pure_research_headless") is True
        and tool.get("ui_surfaces") == 0
        and len(lean_entries) == 6
        and all(e["present"] for e in lean_entries)
        and len(ui_files) == 0
    )

    seal_body = {
        "module": "package_status",
        "name": str(proj.get("name", "")),
        "version": str(proj.get("version", "")),
        "license": str(lic or ""),
        "profile": str(tool.get("profile", "")),
        "protocol": str(tool.get("protocol", "")),
        "rate_bps": 500,
        "bind": str(tool.get("bind", "")),
        "zero_base_deps": deps == [],
        "single_entry": list(scripts.keys()),
        "ui_files_count": len(ui_files),
        "lean6_module_count": len(lean_entries),
        "lean6_total_bytes": lean_total_bytes,
        "lean6_hashes": [[e["path"], e["bytes"], e["sha256"]] for e in lean_entries],
        "invariants_ok": invariants_ok,
    }
    seal = seal_transition_record(GENESIS_256, seal_body, prev_trit256=GENESIS_TRIT256)

    return {
        "status": "ready" if invariants_ok else "incomplete",
        "selftest": "PASS" if invariants_ok else "FAIL",
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "name": proj.get("name"),
        "version": proj.get("version"),
        "license": lic,
        "profile": tool.get("profile"),
        "zero_base_deps": deps == [],
        "dependencies": deps if deps is not None else [],
        "entry_points": scripts,
        "single_entry_surface": "bitnet-mlx",
        "pure_research_headless": True,
        "ui_files_count": len(ui_files),
        "ui_files": ui_files,
        "flags": dict(FLAGS),
        "watts_measured": False,
        "trained_checkpoint_present": False,
        "registry": {
            "slot": tool.get("registry_slot"),
            "slots": tool.get("registry_slots"),
            "pin_live": tool.get("pin_live"),
            "land_slot": tool.get("land_slot"),
            "sea_slot": tool.get("sea_slot"),
            "goldend_slot": tool.get("goldend_slot"),
        },
        "lean6_profile": {
            "module_count": len(lean_entries),
            "total_bytes": lean_total_bytes,
            "modules": lean_entries,
        },
        "standalone_tree": {
            "src_python_files": len(src_py_files),
            "src_python_bytes": total_src_bytes,
            "test_python_files": len(test_py_files),
            "test_python_bytes": total_test_bytes,
        },
        "invariants_ok": invariants_ok,
        "read_only": True,
        "daemon_started": False,
        "close": seal["alias16"],
        "close_256": seal["close_256"],
        "trit256_alias16": seal["trit256_candidate"]["alias16"],
    }


def selftest() -> Dict[str, Any]:
    out = package_status()
    assert out["status"] == "ready" and out["invariants_ok"] is True
    assert out["ui_files_count"] == 0 and out["zero_base_deps"] is True
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bitnet-mlx",
        description="JuniorGOOS v00 headless pure-research status & read-only MCP entry",
    )
    parser.add_argument("--status", action="store_true", help="Emit read-only package & profile status JSON (default)")
    parser.add_argument("--selftest", action="store_true", help="Verify v00 lean invariants and print receipt JSON")
    parser.add_argument("--mcp", action="store_true", help="Launch read-only JSON-RPC 2.0 stdio MCP server")
    parser.add_argument("--ui", "--dashboard", dest="decline_ui", action="store_true", help="Declined (pure research tool)")
    args = parser.parse_args(argv)

    if args.decline_ui:
        print(
            json.dumps(
                {
                    "status": "DECLINED_PURE_RESEARCH_TOOL",
                    "protocol": PROTOCOL,
                    "pure_research_headless": True,
                    "ui_surfaces": 0,
                    "reason": "BitNet-mlx is a pure research headless tool; UI and dashboard surfaces are out of scope.",
                },
                indent=2,
            )
        )
        return 0
    if args.mcp:
        from bitnet_mlx.mcp_stdio import run_stdio

        return run_stdio()
    out = selftest() if args.selftest else package_status()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
