# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Prometheus x Oceanus Recipe Engine: parse & validate JuniorCoach swarm-recipe.md files.

Zero external YAML dependencies; enforces goldend-osai-omega/1 core tags and loopback invariants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
REQUIRED_CORE_TAGS = {
    "proto:goldend-osai-omega-1",
    "math:winsor-p95-trit-i2s",
    "net:loopback-127-0-0-1",
    "pq:hashlib-now-mlkem-false",
}


def _parse_scalar(val: str) -> Any:
    s = val.strip().strip('"').strip("'")
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_parse_scalar(x) for x in inner.split(",") if x.strip()]
    if s.startswith("{") and s.endswith("}"):
        out: Dict[str, Any] = {}
        for pair in s[1:-1].split(","):
            if ":" in pair:
                k, v = pair.split(":", 1)
                out[k.strip()] = _parse_scalar(v)
        return out
    return s


def parse_swarm_recipe(path_or_text: Union[Path, str]) -> Dict[str, Any]:
    """Parse YAML frontmatter + body sections from a swarm-recipe markdown file or string."""
    if isinstance(path_or_text, Path):
        source = str(path_or_text)
        text = path_or_text.read_text(encoding="utf-8")
    elif "\n" not in path_or_text and Path(path_or_text).is_file():
        p = Path(path_or_text)
        source = str(p)
        text = p.read_text(encoding="utf-8")
    else:
        source = "inline"
        text = path_or_text

    lines = text.splitlines()
    meta: Dict[str, Any] = {}
    body_start = 0

    if lines and lines[0].strip() == "---":
        current_list_key: Optional[str] = None
        for idx in range(1, len(lines)):
            ln = lines[idx]
            if ln.strip() == "---":
                body_start = idx + 1
                break
            if re.match(r"^\s*-\s+", ln) and current_list_key:
                meta.setdefault(current_list_key, []).append(_parse_scalar(re.sub(r"^\s*-\s+", "", ln)))
                continue
            if ":" in ln:
                k, v = ln.split(":", 1)
                key = k.strip()
                if not v.strip():
                    meta[key] = []
                    current_list_key = key
                else:
                    meta[key] = _parse_scalar(v)
                    current_list_key = None

    body = "\n".join(lines[body_start:]).strip()
    return {"source": source, "meta": meta, "body": body}


def validate_recipe_policy(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce goldend-osai-omega/1 hard policy invariants on parsed recipe metadata."""
    meta = recipe.get("meta", {})
    flags = meta.get("flags", {}) if isinstance(meta.get("flags"), dict) else {}
    tags = set(meta.get("tags", [])) if isinstance(meta.get("tags"), list) else set()

    checks = {
        "protocol_match": meta.get("protocol") == PROTOCOL,
        "loopback_bind": meta.get("bind_host", "127.0.0.1") == "127.0.0.1",
        "ue5_launch_false": flags.get("ue5_launch", False) is False,
        "ml_kem_false": flags.get("ml_kem", False) is False,
        "fetch_false": flags.get("fetch", False) is False,
        "core_tags_present": REQUIRED_CORE_TAGS.issubset(tags),
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "missing_tags": sorted(REQUIRED_CORE_TAGS - tags),
    }


def build_default_recipe_spec(title: str = "Olympus-TriPack-4B-Cycle") -> Dict[str, Any]:
    """Emit a policy-compliant in-memory swarm recipe when no vault file is passed."""
    return {
        "title": title,
        "meta": {
            "type": "swarm-recipe",
            "protocol": PROTOCOL,
            "module": "juniorcoach",
            "runtime": "vault",
            "agents": ["prometheus", "hephaestus", "poseidon", "athena", "themis"],
            "llm": "bitnet-mlx-ternary",
            "math": "winsor-p95-trit-i2s",
            "bind_host": "127.0.0.1",
            "flags": {"mint": False, "socket": False, "fetch": False, "ue5_launch": False, "ml_kem": False},
            "tags": sorted(REQUIRED_CORE_TAGS | {"tier:t0-t1-t2", "mesh:gaia-jsonl", "iface:linux618-cli-mcp"}),
        },
        "body": "# Olympus Tri-Pack 4B Automated Cycle",
    }


def selftest(prev_tip: str = "adad821") -> Dict[str, Any]:
    default_spec = build_default_recipe_spec()
    default_pol = validate_recipe_policy(default_spec)
    assert default_pol["valid"] is True

    repo_root = Path(__file__).resolve().parents[3]
    tmpl_path = repo_root / "JuniorCoach-Vault" / "Templates" / "swarm-recipe.md"
    disk_pol: Optional[Dict[str, Any]] = None
    if tmpl_path.is_file():
        parsed = parse_swarm_recipe(tmpl_path)
        disk_pol = validate_recipe_policy(parsed)
        assert disk_pol["valid"] is True, disk_pol

    bad_recipe = {"meta": {"protocol": "bad/0", "bind_host": "example.invalid", "flags": {"fetch": True}, "tags": []}}
    bad_pol = validate_recipe_policy(bad_recipe)
    assert bad_pol["valid"] is False

    note = (
        f"receipt: recipe_engine selftest | default_valid={default_pol['valid']} "
        f"| disk_template_valid={disk_pol['valid'] if disk_pol else 'absent'} | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(b"recipe")
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "default_policy": default_pol,
        "disk_template_policy": disk_pol,
        "bad_recipe_rejected": True,
        "note": note,
        "close": h.hexdigest()[:16],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorCoach swarm recipe parser & policy verifier")
    ap.add_argument("--recipe", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    spec = parse_swarm_recipe(args.recipe) if args.recipe else build_default_recipe_spec()
    print(json.dumps({"recipe": spec.get("title") or spec.get("source"), "policy": validate_recipe_policy(spec)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
