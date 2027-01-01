# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Offline bench_pipe evaluator measuring real ms/note across T0/T1/T2 trit packing.

Measures actual wall-clock latency via time.perf_counter() over synthetic deterministic
layer vectors; zero network, zero model pulls, zero fabricated scaling constants.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bitnet_mlx.core.trit_pack_front import (
        BIND_HOST,
        FLAGS,
        PROTOCOL,
        RATE,
        junior_absmean,
        pack_before_layer,
        unpack,
    )
else:
    from ..core.trit_pack_front import (
        BIND_HOST,
        FLAGS,
        PROTOCOL,
        RATE,
        junior_absmean,
        pack_before_layer,
        unpack,
    )


def _make_notes(n_notes: int = 32, dim: int = 64) -> List[List[float]]:
    notes: List[List[float]] = []
    for i in range(n_notes):
        row = [(((i * 37 + j * 13) % 29) - 14) / 14.0 for j in range(dim)]
        notes.append(row)
    return notes


def run_bench_pipe(n_notes: int = 32, dim: int = 64, prev_tip: str = "c1ec11c") -> Dict[str, Any]:
    """Measure real ms/note across Winsor-P95 junior_absmean + T0/T1/T2 pack_before_layer."""
    notes = _make_notes(n_notes=n_notes, dim=dim)
    tiers = ["T0"]
    try:
        import numpy  # noqa: F401
        tiers.extend(["T1", "T2"])
    except Exception:
        pass

    results: Dict[str, Dict[str, Any]] = {}
    t0_ref = [pack_before_layer({"n0": row}, tier="T0")["n0"]["trits"] for row in notes]

    for tier in tiers:
        start = time.perf_counter()
        last_hex = ""
        for idx, row in enumerate(notes):
            packed = pack_before_layer({"n0": row}, tier=tier)["n0"]
            last_hex = packed["i2s_hex"]
            assert unpack(packed) == t0_ref[idx], f"parity mismatch at tier={tier} idx={idx}"
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        results[tier] = {
            "total_ms": round(elapsed_ms, 4),
            "ms_per_note": round(elapsed_ms / max(1, n_notes), 4),
            "last_i2s_hex": last_hex,
        }

    # Measure Winsor-P95 -> junior_absmean -> I2_S hex path
    w_start = time.perf_counter()
    sample_hex = ""
    for row in notes:
        w = junior_absmean(row, winsor_p95=True)
        sample_hex = w["i2s_hex"]
    w_ms = (time.perf_counter() - w_start) * 1000.0
    results["winsor_p95_i2s"] = {
        "total_ms": round(w_ms, 4),
        "ms_per_note": round(w_ms / max(1, n_notes), 4),
        "last_i2s_hex": sample_hex,
    }

    primary_ms = results["winsor_p95_i2s"]["ms_per_note"]
    note = (
        f"receipt: BitNet-mlx bench_pipe | n={n_notes} dim={dim} "
        f"| winsor_ms_per_note={primary_ms} | tiers={','.join(tiers)} "
        f"| rate={RATE} | bind={BIND_HOST} | ml_kem=false"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(sample_hex))
    h.update(note.encode("utf-8"))
    close = h.hexdigest()[:16]

    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "metric": "bench_pipe_ms_per_note",
        "n_notes": n_notes,
        "dim": dim,
        "ms_per_note": primary_ms,
        "tiers": results,
        "flags": FLAGS,
        "bind_host": BIND_HOST,
        "note": note,
        "close": close,
    }


def selftest() -> Dict[str, Any]:
    report = run_bench_pipe(n_notes=32, dim=64)
    assert report["ms_per_note"] >= 0.0
    assert len(report["close"]) == 16
    assert report["bind_host"] == "127.0.0.1"
    return report


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(run_bench_pipe(), indent=2))
