# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Offline JuniorCoach sovereign swarm runner ([planner, executor, critic]).

Validates swarm-recipe markdown frontmatter, packs synthetic/provided layer weights
via trit_pack_front.pack_before_layer + Winsor-P95 junior_absmean -> I2_S hex, evaluates
a dynamic 6-vote Flagstaff AND gate, measures real bench_pipe ms/note, and seals
hashlib digests (sha256 / sha3_256 / blake2b, ml_kem=false).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bitnet_mlx.core.trit_pack_front import (
        BIND_HOST,
        FLAGS,
        PROTOCOL,
        RATE,
        junior_absmean,
        pack_before_layer,
    )
    from bitnet_mlx.templates.swarm_recipe import render_swarm_recipe, validate_recipe
else:
    from ..core.trit_pack_front import (
        BIND_HOST,
        FLAGS,
        PROTOCOL,
        RATE,
        junior_absmean,
        pack_before_layer,
    )
    from ..templates.swarm_recipe import render_swarm_recipe, validate_recipe

DEFAULT_RECEIPT_FILE = Path.home() / ".juniorhome" / "gaia_mesh" / "juniorcoach_receipts.jsonl"


def _seal_digest(payload: bytes) -> Dict[str, Any]:
    return {
        "ml_kem": False,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sha3_256": hashlib.sha3_256(payload).hexdigest(),
        "blake2b": hashlib.blake2b(payload, digest_size=32).hexdigest(),
    }


def run_recipe(
    recipe_markdown: str,
    layers: Optional[Dict[str, List[float]]] = None,
    prev_tip: str = "c1ec11c",
    write_receipt: bool = False,
    receipt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one offline planner -> executor -> critic swarm recipe pass."""
    t0 = time.perf_counter()

    # 1. Planner: validate recipe invariants & core-value tags
    validation = validate_recipe(recipe_markdown)

    # 2. Executor: pack weights to ternary BEFORE layer selection
    layer_map = layers or {
        "planner": [0.8, -0.1, -0.9, 0.4, 0.0, 0.7, -0.6, 0.2],
        "executor": [-0.7, 0.6, 0.0, 0.9, -0.8, 0.1, -0.2, 0.5],
        "critic": [0.5, -0.5, 0.9, -0.9, 0.0, 0.3, -0.3, 0.05],
    }
    packed = pack_before_layer(layer_map)
    flat_weights = [float(v) for vals in layer_map.values() for v in vals]
    wire_pack = junior_absmean(flat_weights, winsor_p95=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_note = round(elapsed_ms / max(1, len(layer_map)), 4)

    # 3. Critic: dynamic 6-vote Flagstaff AND gate
    votes = {
        "v1_protocol_goldend": validation["meta"].get("protocol") == PROTOCOL,
        "v2_recipe_schema_and_tags": bool(validation["ok"]),
        "v3_loopback_bind_only": validation["meta"].get("bind_host") == BIND_HOST,
        "v4_flags_locked_false": all(FLAGS.get(k) is False for k in ("mint", "socket", "fetch", "ue5_launch", "ml_kem")),
        "v5_trit_pack_before_layer": len(packed) == len(layer_map) and bool(wire_pack["i2s_hex"]),
        "v6_rate_and_prev_present": RATE == 0.05 and bool(prev_tip.strip()),
    }
    gate_approved = len(votes) == 6 and all(votes.values())

    note = (
        f"receipt: juniorcoach swarm_runner | layers={len(layer_map)} "
        f"| ms_per_note={ms_per_note} | i2s={wire_pack['i2s_hex']} "
        f"| votes={sum(votes.values())}/6 | rate={RATE} | ml_kem=false"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(wire_pack["i2s_hex"]))
    h.update(note.encode("utf-8"))
    close_16 = h.hexdigest()[:16] if gate_approved else ""

    seal = _seal_digest(json.dumps({"votes": votes, "i2s": wire_pack["i2s_hex"], "note": note}, sort_keys=True).encode("utf-8"))

    record: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "module": "juniorcoach",
        "agents": ["planner", "executor", "critic"],
        "gate_approved": gate_approved,
        "votes_passed": sum(1 for v in votes.values() if v),
        "votes": votes,
        "validation_errors": validation["errors"],
        "ms_per_note": ms_per_note,
        "i2s_hex": wire_pack["i2s_hex"],
        "active_trits": wire_pack["active"],
        "total_trits": wire_pack["n"],
        "seal": seal,
        "note": note,
        "close": close_16,
    }

    if write_receipt and gate_approved:
        target = receipt_path or DEFAULT_RECEIPT_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        record["receipt_path"] = str(target)

    return record


def selftest() -> Dict[str, Any]:
    recipe = render_swarm_recipe("CoachSelftest", receipt_hash="pending", ms_per_note="pending")
    res = run_recipe(recipe, prev_tip="c1ec11c", write_receipt=False)
    assert res["gate_approved"], f"Coach runner gate failed: {res}"
    assert res["votes_passed"] == 6
    assert len(res["close"]) == 16
    assert res["seal"]["ml_kem"] is False
    res["selftest"] = "PASS"
    return res


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    elif "--write-receipt" in sys.argv:
        rec = render_swarm_recipe("CLI-SwarmRun")
        print(json.dumps(run_recipe(rec, write_receipt=True), indent=2))
    else:
        print(json.dumps(selftest(), indent=2))
