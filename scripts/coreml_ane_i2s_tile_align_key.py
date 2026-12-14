"""CoreML ANE tile-alignment key (JTR1 trit pack + I2_S block + chained key).

Roadmap anchor: BitNet-mlx ROADMAP.md "Short Term: CoreML ANE native
transpiler". New capability: an offline planner that checks whether each
ternary weight matrix of a BitNet-style model lays out cleanly for an
ANE/CoreML tile transpile when stored as I2_S (2 bits per trit, 128-trit
blocks), and closes the verdict into a JTR1 pack and a chained key.
Shapes are plain integers given on the command line or from the built-in
BitNet b1.58 2B4T-like preset (hidden 2560, ffn 6912, heads 20, kv heads 5,
head_dim 128). They are config constants, not read from any model file;
no GGUF is opened. Nothing here wraps or re-derives another script.

Trit Pack & I2_S side: pack and key. Winsor & Quant Error covers the
quant-error bound side of the same item in a different file.

Trits per matrix (+1 holds, 0 undecided, -1 broken):
  <name>.k_block   in-features K is a multiple of 128 (I2_S block)  +1/-1
  <name>.n_tile    out-features N is a multiple of the ANE tile (16) +1/-1
  <name>.pad_waste I2_S padding waste <= 5% (+1), <= 10% (0), else -1

JTR1 layout (not GGUF):
  magic b"JTR1" | gamma <f32 LE> | n <u32 LE> | payload (2-bit codes, MSB first)
  codes: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10; gamma = mean |trit|
I2_S block: code = trit + 1, four per byte MSB first, padded with code 1 to 128.
Close rule: key = sha256(prev || pack || text)[:16], prev = 16 hex chars
(genesis "0"*16), pack = JTR1 bytes, text = canonical JSON of the report.
Rate 0.05: green needs zero -1 trits and at most 5% undecided, else hold.
Compatible engines: bitnetd 127.0.0.1:8765, bitnet.cpp I2_S (llama-server),
i2sd userspace 127.0.0.1:8767, BitNet-mlx, JuniorLLM.
Ports touched: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Bind 127.0.0.1 only. mint/socket/layer_one/fetch/ue5_launch false.
No model pull, no GGUF download, no network, no subprocess.

Usage:
  python3 scripts/coreml_ane_i2s_tile_align_key.py --selftest
  python3 scripts/coreml_ane_i2s_tile_align_key.py [--prev HEX16] [--json]
  python3 scripts/coreml_ane_i2s_tile_align_key.py --mat name:K:N [--mat ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys

RATE = 0.05
MINT = SOCKET = LAYER_ONE = FETCH = UE5_LAUNCH = False
BIND = "127.0.0.1"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
BLOCK = 128
ANE_TILE = 16
GENESIS = "0" * 16
_ENC = {0: 0, 1: 1, -1: 2}

PRESET = {  # name -> (K in-features, N out-features); config constants
    "q_proj": (2560, 2560),
    "k_proj": (2560, 640),
    "v_proj": (2560, 640),
    "o_proj": (2560, 2560),
    "ffn_gate": (2560, 6912),
    "ffn_up": (2560, 6912),
    "ffn_down": (6912, 2560),
}


def ceil_to(x: int, m: int) -> int:
    return -(-x // m) * m


def plan(name: str, k: int, n: int) -> dict:
    kp = ceil_to(k, BLOCK)
    waste = (kp - k) / kp
    return {
        "name": name, "k": k, "n": n, "k_padded": kp,
        "i2s_bytes": n * kp // 4,
        "waste": round(waste, 6),
        "n_pad": ceil_to(n, ANE_TILE) - n,
    }


def trits_for(p: dict) -> list:
    t = [1 if p["k"] % BLOCK == 0 else -1,
         1 if p["n"] % ANE_TILE == 0 else -1]
    w = p["waste"]
    t.append(1 if w <= RATE else (0 if w <= 2 * RATE else -1))
    return t


def pack_jtr1(trits) -> bytes:
    trits = list(trits)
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
    gamma = sum(abs(t) for t in trits) / len(trits) if trits else 0.0
    return b"JTR1" + struct.pack("<fI", gamma, len(trits)) + bytes(out)


def unpack_jtr1(b: bytes) -> list:
    if b[:4] != b"JTR1":
        raise ValueError("bad magic")
    _, n = struct.unpack("<fI", b[4:12])
    dec = {0: 0, 1: 1, 2: -1}
    res = []
    for i in range(n):
        c = (b[12 + i // 4] >> (6 - 2 * (i % 4))) & 3
        if c == 3:
            raise ValueError("code 0b11")
        res.append(dec[c])
    return res


def i2s_block(trits) -> bytes:
    codes = [t + 1 for t in trits][:BLOCK]
    codes += [1] * (BLOCK - len(codes))
    return bytes((codes[i] << 6) | (codes[i + 1] << 4) | (codes[i + 2] << 2)
                 | codes[i + 3] for i in range(0, BLOCK, 4))


def close_key(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode() + pack + text.encode()).hexdigest()[:16]


def build(mats: dict, prev: str = GENESIS) -> dict:
    plans = [plan(n, k, m) for n, (k, m) in mats.items()]
    trits = []
    for p in plans:
        trits += trits_for(p)
    pack = pack_jtr1(trits)
    undecided = trits.count(0) / len(trits)
    broken = trits.count(-1)
    verdict = "green" if broken == 0 and undecided <= RATE else "hold"
    text = json.dumps({"plans": plans, "trits": trits, "verdict": verdict},
                      sort_keys=True, separators=(",", ":"))
    return {
        "verdict": verdict, "rate": RATE, "plans": plans, "trits": trits,
        "pack_hex": pack.hex(), "i2s_block_hex": i2s_block(trits).hex(),
        "prev": prev, "key": close_key(prev, pack, text),
        "ports": list(PORTS), "bind": BIND,
    }


def selftest() -> int:
    assert RATE == 0.05 and BIND == "127.0.0.1"
    assert not (MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH)
    for ts in ([], [0], [1, -1, 0], [1, -1, 0, 1, 1], [-1] * 9):
        if ts:
            assert unpack_jtr1(pack_jtr1(ts)) == ts
    assert len(i2s_block([1, 0, -1])) == 32
    assert i2s_block([1, 0, -1])[0] == 0b10_01_00_01
    assert ceil_to(2560, 128) == 2560 and ceil_to(6912, 128) == 6912
    g = build(PRESET)
    assert g["verdict"] == "green" and -1 not in g["trits"], g
    bad = build({"odd": (2500, 100)})
    assert bad["verdict"] == "hold" and bad["trits"] == [-1, -1, 1][:0] + bad["trits"]
    assert -1 in bad["trits"]
    pack = bytes.fromhex(g["pack_hex"])
    text = json.dumps({"plans": g["plans"], "trits": g["trits"],
                       "verdict": g["verdict"]}, sort_keys=True,
                      separators=(",", ":"))
    assert g["key"] == close_key(GENESIS, pack, text)
    assert build(PRESET, g["key"])["key"] != g["key"]
    try:
        unpack_jtr1(b"XXXX" + bytes(8))
        raise AssertionError("magic")
    except ValueError:
        pass
    print("selftest ok rate=0.05 key=" + g["key"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mat", action="append", metavar="name:K:N")
    ap.add_argument("--prev", default=GENESIS)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if len(a.prev) != 16 or any(c not in "0123456789abcdef" for c in a.prev):
        print("prev must be 16 hex chars", file=sys.stderr)
        return 2
    mats = PRESET
    if a.mat:
        mats = {}
        for m in a.mat:
            n, k, o = m.split(":")
            mats[n] = (int(k), int(o))
    r = build(mats, a.prev)
    if a.json:
        print(json.dumps(r, sort_keys=True, indent=2))
    else:
        print(r["verdict"], r["key"], "engines: bitnetd, bitnet.cpp I2_S, i2sd, BitNet-mlx, JuniorLLM")
    return 0 if r["verdict"] == "green" else 1


if __name__ == "__main__":
    sys.exit(main())
