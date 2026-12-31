# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Trit-pack front stage (`junior_absmean` / `gamma`): pack weights before layer pick.

Canonical wire math (`wire_math = "winsor_p95_junior_absmean_i2s"`):
  - `cap = sorted(|v|)[int((n - 1) * 0.95)]` (Winsor-P95 outlier cap)
  - `gamma = scale = mean(min(|v_i|, cap))` (`scale < 1e-12` zero-guard)
  - `thresh = 0.5 * gamma`
  - `trit_i = +1 if clip(v_i) > thresh else (-1 if clip(v_i) < -thresh else 0)`
  - Gaia internal `I2_S` (LSB-first, 4 trits/byte): `0 -> 0b00, +1 -> 0b01, -1 -> 0b10`
    (`[0, 1, -1, 0] -> "24"`).
  - MS export (explicitly labelled, never conflated): `-1 -> 0b00, 0 -> 0b01, +1 -> 0b10`
    (`[0, 1, -1, 0] -> "49"`).
  - Strict unpack rejects `0b11` and non-zero tail padding (`ValueError`, reject-not-repair).
  - Exact L4 shard merge: `capped_sum_pair` + `merge_gamma_pairs` under common full-set `cap`.

Tiers:
  T0 - pure Python stdlib
  T1 - NumPy bit-plane (`pos`, `neg` uint8 planes) matching T0 `junior_absmean`
  T2 - optional local C11/NEON accelerator (falls back cleanly if absent)
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
WIRE_MATH = "winsor_p95_junior_absmean_i2s"
ZERO_GUARD_CANONICAL = 1e-12
DRIVE_EDGE_BAND = (1e-12, 1e-9)
FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "model_pull": False,
    "ue5_launch": False,
    "ml_kem": False,
    "train": False,
}
BIND_HOST = "127.0.0.1"

_I2S_ENC = {0: 0, 1: 1, -1: 2}
_I2S_DEC = {0: 0, 1: 1, 2: -1}
_MS_ENC = {-1: 0, 0: 1, 1: 2}
_MS_DEC = {0: -1, 1: 0, 2: 1}


def _absmean(ws):
    ws = [float(x) for x in ws]
    return (sum(abs(w) for w in ws) / len(ws)) if ws else 0.0


def _validate_trits(trits: Sequence[int]) -> List[int]:
    out: List[int] = []
    for t in trits:
        if isinstance(t, bool) or t not in (-1, 0, 1):
            raise ValueError(f"non-trit rejected, not repaired: {t!r}")
        out.append(int(t))
    return out


def pack_i2s_bytes(trits: Sequence[int], mode: str = "gaia") -> bytes:
    """Pack trits {-1, 0, +1} into canonical 2-bit I2_S bytes (`gaia` internal or labelled `ms`)."""
    vals = _validate_trits(trits)
    enc = _I2S_ENC if mode == "gaia" else (_MS_ENC if mode == "ms" else None)
    if enc is None:
        raise ValueError(f"unknown i2s rail mode {mode!r}")
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0] * pad)
    out = bytearray(len(vals) // 4)
    for b_idx in range(len(out)):
        acc = 0
        base = b_idx << 2
        for k in range(4):
            acc |= enc[vals[base + k]] << (k << 1)
        out[b_idx] = acc
    return bytes(out)


def pack_i2s_hex(trits: Sequence[int]) -> str:
    """Pack trits {-1, 0, +1} into internal canonical Gaia 2-bit I2_S hex."""
    return pack_i2s_bytes(trits, mode="gaia").hex()


def pack_i2s_ms_hex(trits: Sequence[int]) -> str:
    """Explicitly labelled MS-rail 2-bit I2_S export (`-1->00, 0->01, +1->10`, never Gaia)."""
    return pack_i2s_bytes(trits, mode="ms").hex()


def unpack_i2s_strict(i2s_hex: str, n: int, rail: str = "gaia") -> List[int]:
    """Strict 2-bit I2_S unpack: rejects reserved `0b11` and nonzero tail padding."""
    dec = _I2S_DEC if rail == "gaia" else (_MS_DEC if rail == "ms" else None)
    if dec is None:
        raise ValueError(f"unknown i2s rail mode {rail!r}")
    if n < 0:
        raise ValueError("n must be >= 0")
    raw = bytes.fromhex(i2s_hex.strip())
    expected_bytes = (n + 3) // 4
    if len(raw) != expected_bytes:
        raise ValueError(f"i2s byte length {len(raw)} != expected {expected_bytes}")
    out: List[int] = []
    for byte in raw:
        for k in range(4):
            code = (byte >> (k << 1)) & 0x3
            if code == 3:
                raise ValueError("i2s code 0b11 reserved/corrupt rejected, not repaired")
            out.append(dec[code])
    if any(t != 0 for t in out[n:]):
        raise ValueError("i2s nonzero tail padding trit rejected, not repaired")
    return out[:n]


def unpack_i2s_hex(i2s_hex: str, n: int, rail: str = "gaia") -> List[int]:
    """Unpack canonical 2-bit I2_S hex back to n trits (strict validation)."""
    return unpack_i2s_strict(i2s_hex, n, rail=rail)


def cap_of(values: Iterable[float]) -> float:
    """Exact Winsor-P95 order-statistic cap `sorted(|v|)[int((n - 1) * 0.95)]`."""
    ws = [float(v) for v in values]
    if not ws:
        return 0.0
    if any(not math.isfinite(v) for v in ws):
        raise ValueError("non-finite weight rejected, not repaired")
    return sorted(abs(v) for v in ws)[int((len(ws) - 1) * 0.95)]


def junior_absmean(weights: Iterable[float], winsor_p95: bool = True) -> Dict[str, Any]:
    """Canonical Winsor-P95 -> junior_absmean (`gamma`) -> trit {-1,0,+1} -> Gaia I2_S hex."""
    ws = [float(w) for w in weights]
    n = len(ws)
    if any(not math.isfinite(w) for w in ws):
        raise ValueError("non-finite weight rejected, not repaired")
    if n == 0:
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "wire_math": WIRE_MATH,
            "winsor_p95": winsor_p95,
            "cap": 0.0,
            "scale": 0.0,
            "gamma": 0.0,
            "thresh": 0.0,
            "trits": [],
            "active": 0,
            "n": 0,
            "i2s_hex": "",
            "i2s_ms_hex": "",
        }
    if winsor_p95:
        abs_sorted = sorted(abs(w) for w in ws)
        cap = abs_sorted[int((n - 1) * 0.95)]
        clipped = [max(-cap, min(cap, w)) for w in ws]
    else:
        cap = max(abs(w) for w in ws)
        clipped = ws
    scale = statistics.fmean(abs(w) for w in clipped)
    if scale < ZERO_GUARD_CANONICAL:
        trits = [0] * n
        active = 0
        thresh = 0.0
    else:
        thresh = 0.5 * scale
        trits = [1 if w > thresh else (-1 if w < -thresh else 0) for w in clipped]
        active = sum(1 for t in trits if t != 0)
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "wire_math": WIRE_MATH,
        "winsor_p95": winsor_p95,
        "cap": cap,
        "scale": scale,
        "gamma": scale,
        "thresh": thresh,
        "zero_guard_edge_band": list(DRIVE_EDGE_BAND),
        "in_drive_edge_band": ZERO_GUARD_CANONICAL <= scale < DRIVE_EDGE_BAND[1],
        "trits": trits,
        "active": active,
        "n": n,
        "i2s_hex": pack_i2s_hex(trits),
        "i2s_ms_hex": pack_i2s_ms_hex(trits),
    }


def gamma_of(values: Iterable[float]) -> Dict[str, Any]:
    """Canonical `gamma` view over `junior_absmean` (`gamma == scale`, `thresh == 0.5 * gamma`)."""
    r = junior_absmean(values, winsor_p95=True)
    return {
        "gamma": r["scale"],
        "thresh": r["thresh"],
        "cap": r["cap"],
        "trits": r["trits"],
        "i2s_hex": r["i2s_hex"],
        "i2s_ms_hex": r["i2s_ms_hex"],
        "active": r["active"],
        "n": r["n"],
        "wire_math": WIRE_MATH,
    }


def capped_sum_pair(values: Iterable[float], cap: float) -> Tuple[float, int]:
    """Exact shard-merge unit `(sum(min(|v|, cap)), n)` under a common full-set cap."""
    if not math.isfinite(float(cap)) or float(cap) < 0.0:
        raise ValueError("cap must be finite and >= 0")
    vals = [float(v) for v in values]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("non-finite weight rejected")
    return (sum(min(abs(v), float(cap)) for v in vals), len(vals))


def merge_gamma_pairs(pairs: Iterable[Tuple[float, int]]) -> float:
    """Exact L4 gamma merge from `(capped_sum, n)` pairs computed under a common full-set cap."""
    total_sum = 0.0
    total_n = 0
    for csum, cnt in pairs:
        total_sum += float(csum)
        total_n += int(cnt)
    return (total_sum / float(total_n)) if total_n > 0 else 0.0


def pack_t0_legacy_round(weights: Iterable[float]) -> Dict[str, Any]:
    """Legacy unclipped AbsMean round() packer (retained solely for historical audit replay)."""
    ws = [float(w) for w in weights]
    s = _absmean(ws) or 1.0
    trits = [max(-1, min(1, int(round(w / s)))) for w in ws]
    return {"tier": "T0_legacy_round", "trits": trits, "scale": s, "n": len(trits), "i2s_hex": pack_i2s_hex(trits)}


def pack_t0(weights: Iterable[float]) -> Dict[str, Any]:
    """T0: Canonical Python stdlib Winsor-P95 -> `junior_absmean` (`gamma`) -> Gaia I2_S."""
    r = junior_absmean(weights, winsor_p95=True)
    return {
        "tier": "T0",
        "trits": r["trits"],
        "scale": r["scale"],
        "gamma": r["scale"],
        "cap": r["cap"],
        "n": r["n"],
        "active": r["active"],
        "i2s_hex": r["i2s_hex"],
        "i2s_ms_hex": r["i2s_ms_hex"],
    }


def pack_t1(weights: Iterable[float]) -> Dict[str, Any]:
    """T1: NumPy bit-plane (`pos`, `neg` uint8) matching T0 `junior_absmean` (`gamma`)."""
    import numpy as np

    w = np.asarray(list(weights), dtype=np.float64).ravel()
    if w.size == 0:
        return {
            "tier": "T1",
            "pos": np.zeros(0, dtype=np.uint8),
            "neg": np.zeros(0, dtype=np.uint8),
            "scale": 0.0,
            "gamma": 0.0,
            "cap": 0.0,
            "n": 0,
            "active": 0,
            "i2s_hex": "",
        }
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite weight rejected in pack_t1")
    cap = float(np.partition(np.abs(w), int((w.size - 1) * 0.95))[int((w.size - 1) * 0.95)])
    clipped = np.clip(w, -cap, cap)
    scale = float(np.mean(np.abs(clipped)))
    if scale < ZERO_GUARD_CANONICAL:
        t = np.zeros(w.size, dtype=np.int8)
    else:
        thresh = 0.5 * scale
        t = np.where(clipped > thresh, 1, np.where(clipped < -thresh, -1, 0)).astype(np.int8)
    return {
        "tier": "T1",
        "pos": np.packbits(t > 0),
        "neg": np.packbits(t < 0),
        "scale": scale,
        "gamma": scale,
        "cap": cap,
        "n": int(w.size),
        "active": int(np.count_nonzero(t)),
        "i2s_hex": pack_i2s_hex(t.tolist()),
    }


def pack_t2(weights: Iterable[float]) -> Dict[str, Any]:
    """T2: Pre-quantized C11/NEON bank when present, else T1 -> T0 fallback."""
    try:
        from .prequant_inference import PreQuantizedWeightBank

        vals = [float(v) for v in weights]
        bank = PreQuantizedWeightBank.from_rows([vals], prefer_c11=True, fixture=True)
        row0 = bank.rows[0]
        return {
            "tier": "T2" if bank.c11_loaded else "T2->T0",
            "trits": row0["trits"],
            "scale": row0["gamma"],
            "gamma": row0["gamma"],
            "n": len(vals),
            "active": row0["active"],
            "i2s_hex": row0["i2s_hex"],
        }
    except Exception:
        try:
            out = pack_t1(weights)
            out["tier"] = "T2->T1"
            return out
        except Exception:
            out = pack_t0(weights)
            out["tier"] = "T2->T0"
            return out


def unpack(packed: Dict[str, Any]) -> List[int]:
    """Return list of trits from any tier."""
    if "trits" in packed:
        return list(packed["trits"])
    import numpy as np

    n = packed["n"]
    p = np.unpackbits(packed["pos"])[:n].astype(np.int8)
    q = np.unpackbits(packed["neg"])[:n].astype(np.int8)
    return (p - q).tolist()


PACKERS = {"T0": pack_t0, "T1": pack_t1, "T2": pack_t2}


def pick_tier() -> str:
    try:
        import numpy  # noqa: F401

        return "T1"
    except Exception:
        return "T0"


def pack_before_layer(layers: Dict[str, Iterable[float]], tier: Optional[str] = None, layer_picker: Optional[Callable] = None):
    """Pack every layer's weights via canonical `junior_absmean` before layer pick."""
    tier = tier or pick_tier()
    packer = PACKERS[tier]
    packed = {name: packer(w) for name, w in layers.items()}
    if layer_picker is None:
        return packed
    return layer_picker(packed, tier)


def tanimoto_bitplane_score(
    q_trits: Sequence[int],
    r_trits: Sequence[int],
    *,
    dual_parity: bool = True,
    p_num: int = 1,
    q_den: int = 4,
) -> Dict[str, Any]:
    """Dual-Lane Signed Ternary Tanimoto `J = (a - d) / U` + Legacy `-320` + Symmetric Metric."""
    q = _validate_trits(q_trits)
    r = _validate_trits(r_trits)
    if len(q) != len(r):
        raise ValueError(f"dimension mismatch: {len(q)} != {len(r)}")
    a = d = eq = er = 0
    for x, y in zip(q, r):
        if x != 0:
            eq += 1
        if y != 0:
            er += 1
        if x != 0 and y != 0:
            if x == y:
                a += 1
            else:
                d += 1
    dot = a - d
    u = eq + er - a - d
    eff_dot = abs(dot) if dual_parity else dot
    passes_tanimoto = u > 0 and eff_dot > 0 and (eff_dot * q_den >= p_num * u)
    j_val = (dot / float(u)) if u > 0 else 0.0
    legacy_key = 29 * a - 11 * d - 9 * (eq + er)
    d_sym = 29 * (eq + er) - 58 * a + 22 * d
    return {
        "a": a,
        "d": d,
        "Eq": eq,
        "Er": er,
        "U": u,
        "dot": dot,
        "abs_dot": abs(dot),
        "J": round(j_val, 6),
        "polarity": (1 if dot > 0 else (-1 if dot < 0 else 0)),
        "passes_tanimoto_gate": passes_tanimoto,
        "legacy_key_m320": legacy_key,
        "passes_legacy_m320": legacy_key >= -320,
        "d_sym": d_sym,
    }


def _compute_close(prev: str, pack_bytes: bytes, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack_bytes)
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def selftest(prev_tip: str = "e964978") -> Dict[str, Any]:
    """Deterministic offline selftest for T0/T1/T2 parity, Gaia/MS vectors, and L4 gamma merge."""
    assert pack_i2s_hex([0, 1, -1, 0]) == "24"
    assert pack_i2s_ms_hex([0, 1, -1, 0]) == "49"
    assert unpack_i2s_strict("24", 4, rail="gaia") == [0, 1, -1, 0]
    assert unpack_i2s_strict("49", 4, rail="ms") == [0, 1, -1, 0]

    demo = {"l0": [0.9, -0.05, -1.2, 0.3], "l1": [0.0, 2.0, -2.0, 0.1]}
    ref = {k: pack_t0(v)["trits"] for k, v in demo.items()}
    tiers_checked = ["T0"]
    try:
        import numpy  # noqa: F401

        tiers_checked.extend(["T1", "T2"])
    except Exception:
        tiers_checked.append("T2")
    for t in tiers_checked:
        out = pack_before_layer(demo, tier=t)
        for k in demo:
            assert unpack(out[k]) == ref[k], (t, k)
            assert unpack_i2s_hex(out[k]["i2s_hex"], len(demo[k])) == ref[k], (t, "i2s", k)

    # Exact L4 shard gamma merge check under full-set cap
    full_vec = [0.2, -0.4, 0.0, 0.3, -0.25, 0.35, -0.01, 50.0, 1.2, -0.8, 0.6, -0.7]
    g_full = gamma_of(full_vec)
    c_full = cap_of(full_vec)
    merged = merge_gamma_pairs([capped_sum_pair(full_vec[:5], c_full), capped_sum_pair(full_vec[5:], c_full)])
    assert abs(merged - g_full["gamma"]) < 1e-12

    outlier_vec = [0.2, -0.4, 0.0, 0.3, -0.25, 0.35, -0.01, 50.0]
    wres = junior_absmean(outlier_vec, winsor_p95=True)
    assert unpack_i2s_hex(wres["i2s_hex"], len(outlier_vec)) == wres["trits"]
    assert wres["trits"][-1] == 1 and wres["active"] >= 4
    tan_id = tanimoto_bitplane_score(wres["trits"], wres["trits"])
    tan_flip = tanimoto_bitplane_score(wres["trits"], [-t for t in wres["trits"]], dual_parity=True)
    tan_disjoint = tanimoto_bitplane_score([1, 1, 0, 0], [0, 0, 1, 1], dual_parity=True)
    assert tan_id["J"] == 1.0 and tan_flip["J"] == -1.0 and tan_flip["passes_tanimoto_gate"] is True
    assert tan_disjoint["J"] == 0.0 and tan_disjoint["passes_tanimoto_gate"] is False
    assert BIND_HOST == "127.0.0.1"
    assert all(v is False for v in FLAGS.values())

    note = (
        f"receipt: BitNet-mlx trit_pack_front verified | wire={WIRE_MATH} | tiers={','.join(tiers_checked)} "
        f"| i2s={wres['i2s_hex']} | rate={RATE} | bind={BIND_HOST} | ml_kem=false"
    )
    close = _compute_close(prev_tip, bytes.fromhex(wres["i2s_hex"]), note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "wire_math": WIRE_MATH,
        "tiers_checked": tiers_checked,
        "ref_trits": ref,
        "junior_absmean_sample": {
            "gamma": round(wres["gamma"], 6),
            "scale": round(wres["scale"], 6),
            "active": wres["active"],
            "n": wres["n"],
            "i2s_hex": wres["i2s_hex"],
            "i2s_ms_hex": wres["i2s_ms_hex"],
        },
        "l4_merged_gamma_exact": round(merged, 6),
        "flags": FLAGS,
        "bind_host": BIND_HOST,
        "note": note,
        "close": close,
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(selftest(), indent=2))
