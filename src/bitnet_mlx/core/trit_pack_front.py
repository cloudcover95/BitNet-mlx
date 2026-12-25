# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Trit-pack front stage: pack weights to ternary BEFORE the layer pick.

Runs in front of the live layer stack so every weight handed to the layer
picker is already ternary {-1, 0, +1} with a per-tensor scale. Tiers:
  T0 - pure Python trit list
  T1 - numpy bit-plane (pos/neg uint8 planes)
  T2 - native C fallback (optional; falls back to T1 if unavailable)

Canonical wire math (goldend-osai-omega/1):
  Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> I2_S hex
  I2_S 2-bit encoding (LSB-first, 4 trits/byte, matching junior_trit.h):
    0b00 (0) ->  0
    0b01 (1) -> +1
    0b10 (2) -> -1

No network, no model pulls, no sockets. Flags kept off.
"""
from __future__ import annotations

import hashlib
import json
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
FLAGS = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "ue5_launch": False,
    "ml_kem": False,
    "model_pull": False,
}
BIND_HOST = "127.0.0.1"

_I2S_ENC = {0: 0, 1: 1, -1: 2}
_I2S_DEC = {0: 0, 1: 1, 2: -1, 3: 0}


def _absmean(ws):
    ws = list(ws)
    return (sum(abs(float(w)) for w in ws) / len(ws)) if ws else 0.0


def pack_i2s_hex(trits: Sequence[int]) -> str:
    """Pack trits {-1, 0, +1} into canonical 2-bit I2_S hex (4 trits/byte, LSB-first)."""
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


def unpack_i2s_hex(i2s_hex: str, n: int) -> List[int]:
    """Unpack canonical 2-bit I2_S hex back to n trits in {-1, 0, +1}."""
    raw = bytes.fromhex(i2s_hex)
    out: List[int] = []
    for byte in raw:
        for k in range(4):
            if len(out) >= n:
                return out
            out.append(_I2S_DEC[(byte >> (k << 1)) & 0x3])
    return out


def junior_absmean(weights: Iterable[float], winsor_p95: bool = True) -> Dict[str, Any]:
    """Canonical Winsor-P95 -> junior_absmean -> trit {-1,0,+1} -> I2_S hex packer."""
    ws = [float(w) for w in weights]
    n = len(ws)
    if n == 0:
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "winsor_p95": winsor_p95,
            "cap": 0.0,
            "scale": 0.0,
            "trits": [],
            "active": 0,
            "n": 0,
            "i2s_hex": "",
        }
    if winsor_p95:
        abs_sorted = sorted(abs(w) for w in ws)
        cap = abs_sorted[int((n - 1) * 0.95)]
        clipped = [max(-cap, min(cap, w)) for w in ws]
    else:
        cap = max(abs(w) for w in ws)
        clipped = ws
    scale = (sum(abs(w) for w in clipped) / n) if n else 0.0
    if scale < 1e-12:
        trits = [0] * n
        active = 0
    else:
        thresh = 0.5 * scale
        trits = [1 if w > thresh else (-1 if w < -thresh else 0) for w in clipped]
        active = sum(1 for t in trits if t != 0)
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "winsor_p95": winsor_p95,
        "cap": cap,
        "scale": scale,
        "trits": trits,
        "active": active,
        "n": n,
        "i2s_hex": pack_i2s_hex(trits),
    }


def pack_t0(weights):
    """T0: Python trits via absmean (BitNet b1.58 style)."""
    ws = [float(w) for w in weights]
    s = _absmean(ws) or 1.0
    trits = [max(-1, min(1, int(round(w / s)))) for w in ws]
    return {"tier": "T0", "trits": trits, "scale": s, "n": len(trits), "i2s_hex": pack_i2s_hex(trits)}


def pack_t1(weights):
    """T1: numpy bit-planes (pos, neg) packed with np.packbits."""
    import numpy as np
    w = np.asarray(weights, dtype=np.float32).ravel()
    s = float(np.mean(np.abs(w))) if w.size else 0.0
    s = s or 1.0
    t = np.clip(np.rint(w / s), -1, 1).astype(np.int8)
    return {
        "tier": "T1",
        "pos": np.packbits(t > 0),
        "neg": np.packbits(t < 0),
        "scale": s,
        "n": int(w.size),
        "i2s_hex": pack_i2s_hex(t.tolist()),
    }


def pack_t2(weights):
    """T2: native C packer if a local extension exists, else T1."""
    try:
        import _trit_pack_native as nat  # optional local build, never fetched
        out = nat.pack(weights)
        out["tier"] = "T2"
        return out
    except Exception:
        out = pack_t1(weights)
        out["tier"] = "T2->T1"
        return out


def unpack(packed):
    """Return list of trits from any tier."""
    if "trits" in packed:
        return list(packed["trits"])
    import numpy as np
    n = packed["n"]
    p = np.unpackbits(packed["pos"])[:n].astype(np.int8)
    q = np.unpackbits(packed["neg"])[:n].astype(np.int8)
    return (p - q).tolist()


PACKERS = {"T0": pack_t0, "T1": pack_t1, "T2": pack_t2}


def pick_tier():
    try:
        import numpy  # noqa: F401
        return "T1"
    except Exception:
        return "T0"


def pack_before_layer(layers, tier=None, layer_picker=None):
    """Pack every layer's weights to ternary, then hand to the layer picker.

    layers: dict name -> iterable of floats. layer_picker(packed_dict, tier)
    is called with already-ternary weights; default returns packed dict.
    """
    tier = tier or pick_tier()
    packer = PACKERS[tier]
    packed = {name: packer(w) for name, w in layers.items()}
    if layer_picker is None:
        return packed
    return layer_picker(packed, tier)


def _compute_close(prev: str, pack_bytes: bytes, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack_bytes)
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def selftest(prev_tip: str = "c1ec11c") -> Dict[str, Any]:
    """Deterministic offline selftest for T0/T1/T2 parity and Winsor-P95 I2_S roundtrip."""
    demo = {"l0": [0.9, -0.05, -1.2, 0.3], "l1": [0.0, 2.0, -2.0, 0.1]}
    ref = {k: pack_t0(v)["trits"] for k, v in demo.items()}
    tiers_checked = ["T0"]
    try:
        import numpy  # noqa: F401
        tiers_checked.extend(["T1", "T2"])
    except Exception:
        pass
    for t in tiers_checked:
        out = pack_before_layer(demo, tier=t)
        for k in demo:
            assert unpack(out[k]) == ref[k], (t, k)
            assert unpack_i2s_hex(out[k]["i2s_hex"], len(demo[k])) == ref[k], (t, "i2s", k)

    # Winsor-P95 outlier clipping check via junior_absmean
    outlier_vec = [0.2, -0.4, 0.0, 0.3, -0.25, 0.35, -0.01, 50.0]
    wres = junior_absmean(outlier_vec, winsor_p95=True)
    assert unpack_i2s_hex(wres["i2s_hex"], len(outlier_vec)) == wres["trits"]
    assert wres["trits"][-1] == 1
    assert wres["active"] >= 4
    assert BIND_HOST == "127.0.0.1"
    assert all(v is False for v in FLAGS.values())

    note = (
        f"receipt: BitNet-mlx trit_pack_front verified | tiers={','.join(tiers_checked)} "
        f"| i2s={wres['i2s_hex']} | rate={RATE} | bind={BIND_HOST} | ml_kem=false"
    )
    close = _compute_close(prev_tip, bytes.fromhex(wres["i2s_hex"]), note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "tiers_checked": tiers_checked,
        "ref_trits": ref,
        "junior_absmean_sample": {
            "scale": round(wres["scale"], 6),
            "active": wres["active"],
            "n": wres["n"],
            "i2s_hex": wres["i2s_hex"],
        },
        "flags": FLAGS,
        "bind_host": BIND_HOST,
        "note": note,
        "close": close,
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        demo = {"l0": [0.9, -0.05, -1.2, 0.3], "l1": [0.0, 2.0, -2.0, 0.1]}
        ref = {k: pack_t0(v)["trits"] for k, v in demo.items()}
        tiers = ["T0"]
        try:
            import numpy  # noqa: F401
            tiers.extend(["T1", "T2"])
        except Exception:
            pass
        for t in tiers:
            out = pack_before_layer(demo, tier=t)
            for k in demo:
                assert unpack(out[k]) == ref[k], (t, k)
        print("ok", ref)
