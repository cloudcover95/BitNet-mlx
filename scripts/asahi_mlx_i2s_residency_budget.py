"""Asahi MLX unified-memory residency budget key: which JTR1 layers stay resident. Stdlib only.

Roadmap item: JuniorHome docs/ROADMAP.md step 4, "Asahi MLX - probe only from
automations." No Quant Chief chief_assignment.txt was available for the
2026-12-12 14:20 MT slot, so this takes the standing fallback: #4 as an
offline probe. Earlier #4 work here covered the 16 KiB page-aligned tile plan
(scripts/asahi_mlx_i2s_page_probe.py); this file adds a new capability only:
a residency budget over declared JTR1 layer frames (magic + gamma + n + 2-bit
I2_S payload; not GGUF) against a declared unified-memory budget. It does not
import, wrap, test, or re-derive any other file.

Offline probe: every fact is a caller-supplied number (--ram-bytes,
--wired-frac, --layers). No hardware calls, no /proc or /sys reads, no
subprocess, no network, no model load or pull, no download.

Method: frame bytes = 4 (magic) + 4 (gamma f32) + 4 (n u32) + ceil(n/4)
payload. Budget = ram_bytes * wired_frac. Rate 0.05 is the headroom reserve:
resident bytes may use at most budget * (1 - 0.05). Layers are taken in order;
one trit per layer: +1 resident, 0 streamed (fits alone, not now), -1 never
fits (frame larger than the usable budget). Trits are packed I2_S
(0->0, 1->1, -1->2), MSB first, zero-padded.

Close rule: sha256(prev || pack || text)[:16], text = canonical plan JSON.
Rate 0.05 held. Ports touched: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Compatible engines: BitNet-mlx, JuniorLLM, MLX (CPU on Asahi, Metal on macOS).
Bind 127.0.0.1 only (named, never opened). mint/socket/layer_one/fetch/ue5_launch false.

Usage:
  python3 asahi_mlx_i2s_residency_budget.py --selftest
  python3 asahi_mlx_i2s_residency_budget.py --ram-bytes 8589934592 --wired-frac 0.5 --layers 4096,4096,65536
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
BIND = "127.0.0.1"
MINT = SOCKET = LAYER_ONE = FETCH = UE5_LAUNCH = False
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
GENESIS = "0" * 16
_ENC = {0: 0, 1: 1, -1: 2}


def frame_bytes(n: int) -> int:
    if n < 0:
        raise ValueError("n must be >= 0")
    return 12 + (n + 3) // 4


def pack_i2s(trits) -> bytes:
    acc = bits = 0
    out = bytearray()
    for t in trits:
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


def close(prev: str, pack: bytes, text: bytes) -> str:
    return hashlib.sha256(prev.encode() + pack + text).hexdigest()[:16]


def plan(ram_bytes: int, wired_frac: float, layers, prev: str = GENESIS) -> dict:
    if ram_bytes <= 0 or not 0 < wired_frac <= 1:
        raise ValueError("ram_bytes > 0 and 0 < wired_frac <= 1 required")
    usable = int(ram_bytes * wired_frac * (1 - RATE))
    used, trits, sizes = 0, [], []
    for n in layers:
        fb = frame_bytes(int(n))
        sizes.append(fb)
        if fb > usable:
            trits.append(-1)
        elif used + fb <= usable:
            trits.append(1)
            used += fb
        else:
            trits.append(0)
    pack = pack_i2s(trits)
    body = {"rate": RATE, "usable": usable, "used": used, "frames": sizes,
            "trits": trits, "ports": list(PORTS), "bind": BIND}
    text = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return {**body, "pack": pack.hex(), "prev": prev, "close": close(prev, pack, text)}


def selftest() -> None:
    assert RATE == 0.05 and BIND == "127.0.0.1"
    assert not (MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH)
    assert frame_bytes(0) == 12 and frame_bytes(4) == 13 and frame_bytes(5) == 14
    assert pack_i2s([1, -1, 0, 1]).hex() == "61"
    assert pack_i2s([1]).hex() == "40"
    # usable = 1000*1.0*0.95 = 950; frames: 12+100=112 x ... n=400 -> 112
    p = plan(1000, 1.0, [400] * 9 + [4000])
    assert p["usable"] == 950 and p["trits"] == [1] * 8 + [0, -1], p["trits"]
    assert p["used"] == 896 and p["used"] <= p["usable"]
    assert p == plan(1000, 1.0, [400] * 9 + [4000])
    body = {k: p[k] for k in ("rate", "usable", "used", "frames", "trits", "ports", "bind")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    assert p["close"] == close(GENESIS, bytes.fromhex(p["pack"]), text)
    assert plan(1000, 1.0, [400], prev=p["close"])["close"] != plan(1000, 1.0, [400])["close"]
    try:
        plan(0, 0.5, [1])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("selftest ok rate=0.05 close=sha256(prev||pack||text)[:16]")


def main(argv) -> int:
    if "--selftest" in argv:
        selftest()
        return 0
    a = dict(zip(argv[::2], argv[1::2]))
    if "--ram-bytes" not in a or "--layers" not in a:
        print(__doc__)
        return 2
    layers = [int(x) for x in a["--layers"].split(",") if x]
    print(json.dumps(plan(int(a["--ram-bytes"]), float(a.get("--wired-frac", "0.5")), layers), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
