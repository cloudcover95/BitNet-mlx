# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Pontus x Mnemosyne Evaluation Engine: T3 GGUF Header Probe, Ternary TDA, JEPA & bench_pipe.

Math:     Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> canonical I2_S hex
          (LSB-first 4 trits/byte: 0->0b00, +1->0b01, -1->0b10)
Field:    n=32, cap=64, backend=trit-energy, jsonl
T3 Rule:  local GGUF v2/v3 header read only (<=64 bytes); zero network pulls; svd_removed=True
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GGUF_MAGIC = b"GGUF"
HEADER_READ_LIMIT = 64
N_DIM = 32
CAP_DIM = 64

_I2S_ENC = {0: 0, 1: 1, -1: 2}
_I2S_DEC = {0: 0, 1: 1, 2: -1, 3: 0}


def popcount(x: int) -> int:
    """Python 3.9+ compatible population count."""
    v = int(x)
    return v.bit_count() if hasattr(int, "bit_count") else bin(v).count("1")


def _pack_i2s_hex(trits: Sequence[int]) -> str:
    vals = [max(-1, min(1, int(t))) for t in trits]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0] * pad)
    out = bytearray(len(vals) // 4)
    for b_idx in range(len(out)):
        acc = 0
        base = b_idx << 2
        for k in range(4):
            acc |= _I2S_ENC[vals[base + k]] << (k << 1)
        out[b_idx] = acc
    return bytes(out).hex()


def junior_absmean(values: Iterable[float], winsor_p95: bool = True) -> Dict[str, Any]:
    """Canonical Winsor-P95 -> junior_absmean -> trit {-1,0,+1} -> I2_S hex packer."""
    ws = [float(v) for v in values]
    n = len(ws)
    if n == 0:
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "tier": "T0",
            "winsor_p95": winsor_p95,
            "cap": 0.0,
            "scale": 0.0,
            "trits": [],
            "i2s_hex": "",
            "i2_s_hex": "",
            "pos_mask": 0,
            "neg_mask": 0,
            "energy": 0,
            "active": 0,
            "n": 0,
        }
    if winsor_p95:
        abs_sorted = sorted(abs(w) for w in ws)
        cap = abs_sorted[int((n - 1) * 0.95)]
        clipped = [max(-cap, min(cap, w)) for w in ws]
    else:
        cap = max(abs(w) for w in ws)
        clipped = ws
    scale = (sum(abs(w) for w in clipped) / n) if n else 0.0
    pos_mask = 0
    neg_mask = 0
    if scale < 1e-12:
        trits = [0] * n
        active = 0
    else:
        thresh = 0.5 * scale
        trits = []
        active = 0
        for i, w in enumerate(clipped):
            if w > thresh:
                t = 1
                pos_mask |= 1 << i
                active += 1
            elif w < -thresh:
                t = -1
                neg_mask |= 1 << i
                active += 1
            else:
                t = 0
            trits.append(t)
    hx = _pack_i2s_hex(trits)
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "tier": "T0",
        "winsor_p95": winsor_p95,
        "cap": cap,
        "scale": scale,
        "trits": trits,
        "i2s_hex": hx,
        "i2_s_hex": hx,
        "pos_mask": pos_mask,
        "neg_mask": neg_mask,
        "energy": active,
        "active": active,
        "n": n,
    }


def ham_pq(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    """Exact bit-plane Hamming distance over packed pos/neg masks."""
    return popcount(int(a["pos_mask"]) ^ int(b["pos_mask"])) + popcount(int(a["neg_mask"]) ^ int(b["neg_mask"]))


def jepa_trit_loss(predicted: Dict[str, Any], observed: Dict[str, Any], cap: int = CAP_DIM) -> float:
    """JEPA trit-pack predictive drift loss L_JEPA = ham_pq(z_hat, z) / cap in [0, 1]."""
    return round(ham_pq(predicted, observed) / float(max(1, cap)), 4)


def ternary_tda_betti(states: Sequence[Dict[str, Any]], eps_ham: int = 16) -> Dict[str, Any]:
    """Combinatorial Ternary TDA over active fieldcore states (cap <= 64).

    Builds the Vietoris-Rips 1-skeleton at Hamming radius <= eps_ham and returns
    connected components (beta_0), first cycle rank (beta_1), and Euler characteristic.
    """
    nodes = list(states[:CAP_DIM])
    v_count = len(nodes)
    if v_count == 0:
        return {"vertices": 0, "edges": 0, "beta_0": 0, "beta_1": 0, "euler_chi": 0, "eps_ham": eps_ham}

    parent = list(range(v_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    edges = 0
    for i in range(v_count):
        for j in range(i + 1, v_count):
            if ham_pq(nodes[i], nodes[j]) <= eps_ham:
                edges += 1
                union(i, j)

    beta_0 = len({find(i) for i in range(v_count)})
    beta_1 = max(0, edges - v_count + beta_0)
    return {
        "vertices": v_count,
        "edges": edges,
        "beta_0": beta_0,
        "beta_1": beta_1,
        "euler_chi": v_count - edges,
        "eps_ham": eps_ham,
    }


def ternary_tda_filtration(
    states: Sequence[Dict[str, Any]],
    radii: Tuple[int, ...] = (8, 16, 24),
) -> List[Dict[str, Any]]:
    """Evaluate Vietoris-Rips Betti invariants across multiple Hamming radii."""
    return [ternary_tda_betti(states, eps_ham=r) for r in radii]


def probe_gguf_header(path: Optional[Path] = None) -> Dict[str, Any]:
    """T3 local GGUF v2/v3 header probe: reads <=64 header bytes; zero network pulls."""
    if path is None or not Path(path).is_file():
        raw = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 0)
        source = "synthetic_local_header"
    else:
        with Path(path).open("rb") as fh:
            raw = fh.read(HEADER_READ_LIMIT)
        source = str(path)

    if len(raw) < 24 or raw[:4] != GGUF_MAGIC:
        return {
            "protocol": PROTOCOL,
            "tier": "T3",
            "source": source,
            "valid": False,
            "reason": "invalid_magic_or_truncated",
            "network_pull": False,
            "svd_removed": True,
            "ml_kem": False,
        }

    version, tensor_count, kv_count = struct.unpack("<IQQ", raw[4:24])
    digest = hashlib.sha256(raw[:24]).hexdigest()
    return {
        "protocol": PROTOCOL,
        "tier": "T3",
        "source": source,
        "valid": int(version) in (2, 3),
        "magic": raw[:4].decode("ascii"),
        "version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "header_sha256": digest,
        "ml_kem": False,
        "network_pull": False,
        "svd_removed": True,
    }


def bench_pipe(notes: Sequence[Sequence[float]], eps_ham: int = 18) -> Dict[str, Any]:
    """Measure real wall-clock bench_pipe (ms/note) for pack + TDA + JEPA."""
    t0 = time.perf_counter()
    packed = [junior_absmean(n) for n in notes]
    tda = ternary_tda_betti(packed, eps_ham=eps_ham)
    jepa_drifts = [jepa_trit_loss(packed[i - 1], packed[i]) for i in range(1, len(packed))]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    count = max(1, len(packed))
    return {
        "protocol": PROTOCOL,
        "notes_processed": len(packed),
        "total_ms": round(elapsed_ms, 4),
        "bench_pipe_ms_per_note": round(elapsed_ms / count, 4),
        "tda": tda,
        "mean_jepa_drift": round(sum(jepa_drifts) / max(1, len(jepa_drifts)), 4),
        "svd_removed": True,
        "ml_kem": False,
    }


def selftest(prev_tip: str = "adad821") -> Dict[str, Any]:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    sample = [[math.sin((i + k) * phi) for i in range(N_DIM)] for k in range(16)]
    p0 = junior_absmean([0.0, 1.4, -1.6, 0.02, 12.0, -0.9, 0.0, 0.8])
    assert p0["i2s_hex"] == p0["i2_s_hex"]
    assert p0["n"] == 8 and p0["active"] == p0["energy"] and p0["active"] >= 4
    # Verify canonical 0->0, +1->1, -1->2 byte mapping
    pc = junior_absmean([0.0, 1.0, -1.0, 0.0])
    assert pc["trits"] == [0, 1, -1, 0] and pc["i2s_hex"] == "24"

    b = bench_pipe(sample)
    filt = ternary_tda_filtration([junior_absmean(n) for n in sample], radii=(8, 16, 24))
    assert len(filt) == 3 and filt[0]["beta_0"] >= filt[-1]["beta_0"]

    with tempfile.TemporaryDirectory() as td:
        good_gguf = Path(td) / "micro.gguf"
        good_gguf.write_bytes(GGUF_MAGIC + struct.pack("<IQQ", 3, 12, 5))
        bad_gguf = Path(td) / "bad.gguf"
        bad_gguf.write_bytes(b"NOPE01234567890123456789")
        pr_ok = probe_gguf_header(good_gguf)
        pr_bad = probe_gguf_header(bad_gguf)
    assert pr_ok["valid"] is True and pr_ok["version"] == 3 and pr_ok["tensor_count"] == 12
    assert pr_ok["network_pull"] is False and pr_ok["svd_removed"] is True
    assert pr_bad["valid"] is False

    note = (
        f"receipt: engine_metrics selftest | notes={b['notes_processed']} "
        f"| ms_per_note={b['bench_pipe_ms_per_note']} | gguf_v3=ok | svd_removed=true | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(p0["i2s_hex"]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "canonical_i2s_map_ok": True,
        "t3_gguf_probe": pr_ok,
        "bench": b,
        "tda_filtration": filt,
        "note": note,
        "close": h.hexdigest()[:16],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BitNet-mlx T3 GGUF probe, Ternary TDA & bench_pipe")
    ap.add_argument("--gguf", type=Path, default=None, help="Local .gguf path (read-only header probe)")
    ap.add_argument("--notes", type=int, default=64, help="Number of 32-dim fieldcore notes to benchmark")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    sample = [[math.sin((i + k) * phi) for i in range(N_DIM)] for k in range(args.notes)]
    print(json.dumps({"t3_gguf_probe": probe_gguf_header(args.gguf), "bench": bench_pipe(sample)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
