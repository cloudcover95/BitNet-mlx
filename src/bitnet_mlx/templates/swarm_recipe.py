# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Parser, validator, and renderer for JuniorCoach goldend-osai-omega/1 swarm recipes.

Replaces legacy ZK-witness placeholders with Flagstaff 6-vote AND receipts,
trit_pack_front tier pinning, Core-Value Tags, and hashlib PQ-ready digests (ml_kem=false).
"""
from __future__ import annotations

import hashlib
import json
import sys
from typing import Any, Dict, List

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"

CORE_VALUE_TAGS = (
    "proto:goldend-osai-omega-1",
    "math:winsor-p95-trit-i2s",
    "tier:t0-t1-t2",
    "net:loopback-127-0-0-1",
    "mesh:gaia-jsonl",
    "pq:hashlib-now-mlkem-false",
    "iface:linux618-cli-mcp",
    "git:additive-no-actions",
)

REQUIRED_AGENTS = ("planner", "executor", "critic")


def render_swarm_recipe(
    title: str,
    objective: str = "Define the local-first sovereign swarm intent (no network pulls, loopback-only MCP).",
    module: str = "juniorcoach",
    runtime: str = "vault",
    receipt_hash: str = "{{receipt_hash}}",
    ms_per_note: str = "{{ms_per_note}}",
) -> str:
    """Render a canonical goldend-osai-omega/1 JuniorCoach swarm recipe markdown note."""
    tags_yaml = "\n".join(f"  - {t}" for t in CORE_VALUE_TAGS + (f"module:{module}",))
    return (
        "---\n"
        "type: swarm-recipe\n"
        f"protocol: {PROTOCOL}\n"
        f"module: {module}\n"
        f"runtime: {runtime}\n"
        "agents: [planner, executor, critic]\n"
        "llm: bitnet-mlx-ternary\n"
        "math: winsor-p95-trit-i2s\n"
        "pack_tiers: [T0, T1, T2]\n"
        "fieldcore: { n: 32, cap: 64, backend: trit-energy, storage: jsonl }\n"
        f'bind_host: "{BIND_HOST}"\n'
        "rate: 0.05\n"
        "flags: { mint: false, socket: false, fetch: false, ue5_launch: false, ml_kem: false }\n"
        'gate: "python3 scripts/osai_gate_prod.py"\n'
        "tags:\n"
        f"{tags_yaml}\n"
        "---\n"
        f"# {title}\n\n"
        "## Objective\n"
        f"{objective}\n\n"
        "## Deterministic Flagstaff 6-Vote Gate & Receipt\n"
        f"- Protocol: `{PROTOCOL}`\n"
        "- Pack Stage: `trit_pack_front.pack_before_layer` (`T0`/`T1`/`T2`)\n"
        "- Receipt Mesh: `~/.juniorhome/gaia_mesh/juniorcoach_receipts.jsonl`\n"
        f"- Digest (`sha256` / `sha3_256` / `blake2b`, `ml_kem: false`): `{receipt_hash}`\n"
        f"- Metric (`bench_pipe` ms/note): `{ms_per_note}`\n\n"
        "## Architecture Canvas\n"
        f"[[Canvas/{title}-Architecture]]\n"
    )


def parse_frontmatter(markdown_text: str) -> Dict[str, Any]:
    """Minimal stdlib YAML-frontmatter parser for swarm-recipe markdown notes."""
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Missing starting YAML frontmatter delimiter '---'")
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        raise ValueError("Missing closing YAML frontmatter delimiter '---'")

    meta: Dict[str, Any] = {}
    in_tags = False
    tags: List[str] = []
    for raw in lines[1:end_idx]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if in_tags and stripped.startswith("- "):
            tags.append(stripped[2:].strip().strip('"\''))
            continue
        in_tags = False
        if ":" not in stripped:
            continue
        k, v = stripped.split(":", 1)
        key = k.strip()
        val = v.strip()
        if key == "tags" and not val:
            in_tags = True
            continue
        if val.startswith("[") and val.endswith("]"):
            meta[key] = [item.strip().strip('"\'') for item in val[1:-1].split(",") if item.strip()]
        elif val.startswith("{") and val.endswith("}"):
            parsed: Dict[str, Any] = {}
            for pair in val[1:-1].split(","):
                if ":" not in pair:
                    continue
                pk, pv = pair.split(":", 1)
                pvs = pv.strip().strip('"\'')
                if pvs.lower() == "false":
                    parsed[pk.strip()] = False
                elif pvs.lower() == "true":
                    parsed[pk.strip()] = True
                elif pvs.isdigit():
                    parsed[pk.strip()] = int(pvs)
                else:
                    parsed[pk.strip()] = pvs
            meta[key] = parsed
        else:
            meta[key] = val.strip('"\'')
    if tags:
        meta["tags"] = tags
    return meta


def validate_recipe(markdown_text: str) -> Dict[str, Any]:
    """Validate a swarm-recipe note against goldend-osai-omega/1 core-value invariants."""
    meta = parse_frontmatter(markdown_text)
    flags = meta.get("flags") or {}
    tags = set(meta.get("tags") or [])
    agents = list(meta.get("agents") or [])
    missing_tags = [t for t in CORE_VALUE_TAGS if t not in tags]
    errors: List[str] = []

    if meta.get("protocol") != PROTOCOL:
        errors.append("protocol_mismatch")
    if meta.get("bind_host") != BIND_HOST:
        errors.append("bind_host_not_loopback")
    for req_flag in ("mint", "socket", "fetch", "ue5_launch", "ml_kem"):
        if flags.get(req_flag) is not False:
            errors.append(f"flag_{req_flag}_must_be_false")
    if not all(a in agents for a in REQUIRED_AGENTS):
        errors.append("missing_required_agents")
    if missing_tags:
        errors.append(f"missing_core_tags:{','.join(missing_tags)}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "meta": meta,
        "core_tags_matched": len(CORE_VALUE_TAGS) - len(missing_tags),
        "core_tags_total": len(CORE_VALUE_TAGS),
    }


def selftest() -> Dict[str, Any]:
    sample = render_swarm_recipe("SelftestSwarm", receipt_hash="deadbeef01234567", ms_per_note="0.042")
    res = validate_recipe(sample)
    assert res["ok"], f"Recipe validation failed: {res['errors']}"
    digest = hashlib.sha256(sample.encode("utf-8")).hexdigest()[:16]
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "core_tags_matched": res["core_tags_matched"],
        "template_sha16": digest,
        "close": digest,
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(render_swarm_recipe("{{title}}"))
