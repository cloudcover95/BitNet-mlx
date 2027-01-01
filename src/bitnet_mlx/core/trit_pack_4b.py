# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""4B Local Model Front-Stage Trit Packer (T0/T1/T2 + optional T3 local GGUF header probe).

Packs 4B-scale attention/MLP block slices through trit_pack_front.pack_before_layer
before layer selection. Zero network pulls, zero sockets, svd_removed=True, ml_kem=False.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.trit_pack_front import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    pack_before_layer,
    pack_i2s_hex,
    pick_tier,
    unpack,
)
from bitnet_mlx.evaluation.engine_metrics import probe_gguf_header  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
DEFAULT_4B_BLOCK_DIMS = (256, 256, 256, 256)


def synthetic_4b_slices(seed: int = 4, slice_len: int = 256) -> Dict[str, List[float]]:
    """Deterministic local block slices representing 4B attention/MLP projections."""
    out: Dict[str, List[float]] = {}
    for idx, name in enumerate(("q_proj", "k_proj", "v_proj", "ffn_gate")):
        out[name] = [
            (((i * (idx + 3) + seed * 17) % 19) - 9) * 0.125
            for i in range(slice_len)
        ]
    return out


def pack_4b_manifest(
    layers: Optional[Dict[str, List[float]]] = None,
    tier: Optional[str] = None,
    seed: int = 4,
    gguf_path: Optional[Path] = None,
    prev_tip: str = "adad821",
) -> Dict[str, Any]:
    """Pack all 4B tensor slices before layer selection and emit a hashlib manifest."""
    t0 = time.perf_counter()
    blocks = layers if layers is not None else synthetic_4b_slices(seed=seed)
    chosen_tier = tier or pick_tier()
    packed = pack_before_layer(blocks, tier=chosen_tier)

    total_trits = 0
    nonzero_trits = 0
    layer_summaries: Dict[str, Any] = {}
    for name, item in packed.items():
        trits = unpack(item)
        total_trits += len(trits)
        nz = sum(1 for t in trits if t != 0)
        nonzero_trits += nz
        hx = item.get("i2s_hex") or pack_i2s_hex(trits)
        layer_summaries[name] = {
            "tier": item["tier"],
            "n": item["n"],
            "scale": round(float(item["scale"]), 6),
            "i2s_hex": hx,
            "sparsity_zero_ratio": round(1.0 - (nz / max(1, len(trits))), 4),
        }

    gguf_info = probe_gguf_header(gguf_path) if gguf_path is not None else probe_gguf_header(None)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    body: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "bind_host": BIND_HOST,
        "rate": RATE,
        "flags": dict(FLAGS),
        "svd_removed": True,
        "model_target": "junior-inhouse-4b",
        "tier_requested": chosen_tier,
        "layers_packed": len(layer_summaries),
        "total_trits": total_trits,
        "nonzero_trits": nonzero_trits,
        "layers": layer_summaries,
        "t3_gguf_probe": gguf_info,
        "bench_pipe_ms_per_note": round(elapsed_ms / max(1, len(layer_summaries)), 4),
        "ml_kem": False,
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    body["sha256"] = digest
    note = (
        f"receipt: trit_pack_4b | tier={chosen_tier} | layers={len(layer_summaries)} "
        f"| trits={total_trits} | nz={nonzero_trits} | svd_removed=true | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(digest[:16]))
    h.update(note.encode("utf-8"))
    body["note"] = note
    body["close"] = h.hexdigest()[:16]
    return body


def selftest() -> Dict[str, Any]:
    m1 = pack_4b_manifest(tier="T0", seed=4)
    m2 = pack_4b_manifest(tier="T0", seed=4)
    assert m1["total_trits"] == 1024 and m1["layers_packed"] == 4
    assert m1["layers"] == m2["layers"]
    assert m1["t3_gguf_probe"]["valid"] is True and m1["t3_gguf_probe"]["version"] == 3
    assert m1["svd_removed"] is True and m1["ml_kem"] is False

    # Verify T1/T2 parity when NumPy is installed in the active interpreter
    parity_tiers = ["T0"]
    has_np = importlib.util.find_spec("numpy") is not None
    if has_np:
        for t in ("T1", "T2"):
            mt = pack_4b_manifest(tier=t, seed=4)
            for lname in m1["layers"]:
                assert mt["layers"][lname]["i2s_hex"] == m1["layers"][lname]["i2s_hex"], (t, lname)
            parity_tiers.append(t)

    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "model_target": m1["model_target"],
        "total_trits": m1["total_trits"],
        "nonzero_trits": m1["nonzero_trits"],
        "parity_tiers_verified": parity_tiers,
        "gguf_probe_valid": m1["t3_gguf_probe"]["valid"],
        "sha256": m1["sha256"],
        "note": m1["note"],
        "close": m1["close"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BitNet-mlx 4B front-stage trit packer")
    ap.add_argument("--tier", choices=("T0", "T1", "T2"), default=None)
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    print(json.dumps(pack_4b_manifest(tier=args.tier, gguf_path=args.gguf), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
