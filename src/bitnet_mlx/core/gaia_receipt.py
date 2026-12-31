"""Goldend gaia receipt bridge for BitNet-mlx (additive, connectivity audit).

Protocol goldend-osai-omega/1, rate 0.05, loopback 127.0.0.1 only.
Hash-seal only: mint/socket/fetch/model_pull/ue5_launch/ml_kem all False.
No network, no ledger write, no sibling-repo import required.
Close = sha256(prev || pack_bytes || note)[:16], matching JuniorHome
brain.gaia_bus.canonical_close; pack is a local Winsor-P95 absmean
I2_S hex (LSB-first, 0->0b00 +1->0b01 -1->0b10) over a byte-trigram
fieldcore projection of the signal, mirroring brain.gaia_bus math.
"""
from __future__ import annotations

import hashlib
import json

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
PIN_STATUS = "pin:live"
MODULE = "bitnet_mlx.core.gaia_receipt"
FLAGS = {"mint": False, "socket": False, "fetch": False,
         "model_pull": False, "ue5_launch": False, "ml_kem": False}


def _fieldcore(text, dim=32):
    buckets = [0.0] * dim
    data = (text or "").encode("utf-8", errors="ignore")
    if not data:
        return buckets
    padded = b"  " + data + b"  "
    for i in range(len(padded) - 2):
        h = hashlib.blake2b(padded[i:i + 3], digest_size=4).digest()
        buckets[h[0] & (dim - 1)] += 1.0 if (h[1] & 1) else -1.0
    return buckets


def _pack(values):
    ws = [float(v) for v in values]
    n = len(ws)
    if not n:
        return {"i2s_hex": "", "scale": 0.0, "energy": 0, "active": 0, "n": 0, "tier": "T0"}
    srt = sorted(abs(w) for w in ws)
    cap = srt[int((n - 1) * 0.95)]
    clipped = [max(-cap, min(cap, w)) for w in ws]
    scale = sum(abs(w) for w in clipped) / n
    trits = []
    for w in clipped:
        trits.append(1 if scale >= 1e-12 and w > 0.5 * scale
                     else -1 if scale >= 1e-12 and w < -0.5 * scale else 0)
    enc = {0: 0b00, 1: 0b01, -1: 0b10}
    out = bytearray((n + 3) // 4)
    for i, t in enumerate(trits):
        out[i // 4] |= enc[t] << ((i % 4) * 2)
    active = sum(1 for t in trits if t)
    return {"i2s_hex": bytes(out).hex(), "scale": scale, "energy": active,
            "active": active, "n": n, "tier": "T0"}


def gaia_receipt(note=None, prev="0" * 16):
    signal = MODULE + " gaia_receipt protocol=goldend-osai-omega/1 rate=0.05 pin_status=pin:live"
    pack = _pack(_fieldcore(signal))
    text = MODULE + " gaia_receipt i2s=" + pack["i2s_hex"]
    if note:
        text = text + " " + str(note)
    assert len(text) >= 12 and RATE == 0.05 and BIND_HOST == "127.0.0.1"
    assert all(v is False for v in FLAGS.values())
    h = hashlib.sha256()
    h.update((prev or "").encode("utf-8"))
    h.update(bytes.fromhex(pack["i2s_hex"]))
    h.update(text.encode("utf-8"))
    return {"protocol": PROTOCOL, "module": MODULE, "rate": RATE,
            "bind_host": BIND_HOST, "pin_status": PIN_STATUS,
            "flags": dict(FLAGS), "prev": prev, "note": text,
            "pack": pack, "pack_hex": pack["i2s_hex"],
            "close": h.hexdigest()[:16]}


def selftest():
    r1, r2 = gaia_receipt(), gaia_receipt()
    assert r1 == r2 and len(r1["close"]) == 16
    assert gaia_receipt(prev=r1["close"])["close"] != r1["close"]
    return {"ok": True, "selftest": "PASS", **r1}


def gaia_receipt_v126(body, prev_256="0" * 64, prev_trit256="0" * 82):
    """Unified sha_tag126 + trit256 transition receipt (no wall-clock keys allowed)."""
    from bitnet_mlx.core.sha_trit_tags import seal_transition_record

    return {
        "protocol": PROTOCOL,
        "module": MODULE,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": dict(FLAGS),
        **seal_transition_record(prev_256, body, prev_trit256=prev_trit256),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
