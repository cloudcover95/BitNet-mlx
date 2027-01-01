# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified `sha_tag126` Seal Architecture + `trit256` RoPE-Rotary Digest Candidate.

Codifies exact parity with `goldend.sha_tag126` and `goldend.trit256`:
  1. `sha_tag126`:
     - `close_256 = sha256(prev_256 + "|" + canonical_json(body)).hexdigest()` (full 64-hex stored).
     - `alias16 = close_256[:16]` (display-only; NEVER accepted as `prev_256` / chain identity).
     - `arc_key_16 = sha256(canonical_json(body)).hexdigest()[:16]` (content address).
     - Zero wall-clock fields inside sealed `body` (fail-closed rejection at any depth).
     - Legacy close verifiers (`a_bytes`, `a_str`, `b`, `c`, `d`) retained verbatim for replay only.
  2. `trit256` (RoPE-rotary ternary digest candidate, scored alongside `sha256` during transition,
     NEVER wired as a silent default):
     - 162 trits (`162 * log2(3) = 256.8` bits capacity) stored Gaia `I2_S` packed = 41 bytes / 82 hex.
     - Fixed-point Q16 angle steps (`base=10000`, `pos=9973`) and Q8 integer cos table from `rope_rotary`.
     - Zero float anywhere in the digest path (`2 * 162 * |v| > sa` integer gamma fold + feedforward).
     - Explicitly labelled non-cryptographic integrity-tag candidate; preimage/collision resistance NOT claimed.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, PROTOCOL, RATE, pack_i2s_hex, unpack_i2s_strict  # noqa: E402

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")

GENESIS_256 = "0" * 64
WALL_CLOCK_KEYS = frozenset({
    "ts", "timestamp", "wall_s", "wall_time", "time", "date",
    "created_at", "updated_at", "landed_at", "deployed_at",
    "confirmed_at", "sealed_at", "generated_at",
})


def canonical_json(obj: Any) -> str:
    """Canonical sorted compact JSON matching `goldend.sha_tag126.canonical_json`."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _reject_wall_clock(obj: Any, path: str = "body") -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in WALL_CLOCK_KEYS:
                raise ValueError(f"wall-clock field {path}.{key} may not enter a seal")
            _reject_wall_clock(val, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            _reject_wall_clock(val, f"{path}[{i}]")


def _require_close_256(value: Any, what: str = "prev_256") -> None:
    if not isinstance(value, str) or not _HEX64.match(value):
        if isinstance(value, str) and _HEX16.match(value):
            raise ValueError(f"{what} is a 16-hex alias; alias16 is display-only and never chain identity")
        raise ValueError(f"{what} must be full 64-hex close_256")


def close_256(prev_256: str, body: Any) -> str:
    """Unified SHA-256 chain close `sha256((prev_256 + '|' + canonical_json(body)))`."""
    _require_close_256(prev_256, "prev_256")
    _reject_wall_clock(body)
    material = (prev_256 + "|" + canonical_json(body)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def alias16(close: str) -> str:
    """Display-only 16-hex prefix of a full 64-hex `close_256`."""
    _require_close_256(close, what="close")
    return close[:16]


def arc_key_16(body: Any) -> str:
    """Content address of `body`, independent of chain position."""
    _reject_wall_clock(body)
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()[:16]


def seal_entry(prev_256: str, body: Any) -> Dict[str, Any]:
    """Seal one entry storing full `close_256`, display `alias16`, and `arc_key_16`."""
    c256 = close_256(prev_256, body)
    return {
        "prev_256": prev_256,
        "close_256": c256,
        "alias16": c256[:16],
        "arc_key_16": arc_key_16(body),
        "body": body,
    }


def verify_chain(entries: Sequence[Dict[str, Any]], genesis_256: str = GENESIS_256) -> Tuple[bool, Optional[int] | str]:
    """Verify a chain of `seal_entry` dicts from `genesis_256`. Rejects alias16 shortcuts."""
    _require_close_256(genesis_256, what="genesis_256")
    prev = genesis_256
    for i, entry in enumerate(entries):
        if entry.get("prev_256") != prev:
            return False, i
        try:
            expect = close_256(prev, entry["body"])
        except (ValueError, KeyError, TypeError):
            return False, i
        if entry.get("close_256") != expect:
            return False, i
        if "alias16" in entry and entry["alias16"] != expect[:16]:
            return False, i
        if "arc_key_16" in entry and entry["arc_key_16"] != arc_key_16(entry["body"]):
            return False, i
        prev = expect
    return True, prev


# Legacy verifiers (verbatim reproduction for historical chains only; never for new seals)
def legacy_close_a_bytes(prev: str, pack: bytes, text: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def legacy_close_a_str(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256(f"{prev}{pack}{text}".encode("utf-8")).hexdigest()[:16]


def legacy_close_b(prev: str, pack: str, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(b"||")
    h.update(pack.encode("utf-8"))
    h.update(b"||")
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def legacy_close_c(prev: str, pack: str, note: str) -> str:
    return hashlib.sha256(f"{prev}|{pack}|{note}".encode("utf-8")).hexdigest()[:16]


def legacy_close_d(prev: str, pack_hex: str, note: str) -> str:
    h = hashlib.sha256()
    h.update((prev or "").encode("utf-8"))
    if pack_hex:
        try:
            h.update(bytes.fromhex(pack_hex))
        except ValueError:
            h.update(pack_hex.encode("utf-8"))
    h.update((note or "").encode("utf-8"))
    return h.hexdigest()[:16]


LEGACY_VARIANTS = {
    "a_bytes": legacy_close_a_bytes,
    "a_str": legacy_close_a_str,
    "b": legacy_close_b,
    "c": legacy_close_c,
    "d": legacy_close_d,
}


# ---------------------------------------------------------------------------
# trit256 — 162-trit RoPE-rotary ternary integrity-tag candidate (zero float)
# ---------------------------------------------------------------------------

WIDTH = 162
PAIRS = 81
ROUNDS_PER_BLOCK = 8
FINAL_ROUNDS = 32
STRIDES = (65, 37, 101, 53)
GENESIS_TRIT256 = "0" * 82

ANGLE_STEP_Q16 = (
    16531, 42741, 25457, 32128, 13011, 61830, 21218, 5826, 8039,
    28107, 7759, 26060, 36593, 63464, 4163, 22296, 22872, 45140,
    99, 63417, 19795, 49160, 5550, 6751, 40901, 31879, 35774,
    44153, 49491, 45070, 24896, 49153, 47531, 15766, 15591, 43611,
    31258, 41365, 5982, 54025, 52500, 65227, 25137, 61937, 43333,
    33772, 32283, 37998, 50143, 2490, 25495, 53071, 19192, 54489,
    27501, 3413, 47451, 28263, 11137, 61389, 47747, 35571, 24704,
    15005, 6348, 64158, 57262, 51107, 45614, 40712, 36336, 32430,
    28945, 25834, 23057, 20579, 18367, 16393, 14631, 13058, 11655,
)

COS_Q8 = (
    256, 256, 256, 255, 255, 254, 253, 252, 251, 250, 248, 247,
    245, 243, 241, 239, 237, 234, 231, 229, 226, 223, 220, 216,
    213, 209, 206, 202, 198, 194, 190, 185, 181, 177, 172, 167,
    162, 157, 152, 147, 142, 137, 132, 126, 121, 115, 109, 104,
    98, 92, 86, 80, 74, 68, 62, 56, 50, 44, 38, 31,
    25, 19, 13, 6, 0, -6, -13, -19, -25, -31, -38, -44,
    -50, -56, -62, -68, -74, -80, -86, -92, -98, -104, -109, -115,
    -121, -126, -132, -137, -142, -147, -152, -157, -162, -167, -172, -177,
    -181, -185, -190, -194, -198, -202, -206, -209, -213, -216, -220, -223,
    -226, -229, -231, -234, -237, -239, -241, -243, -245, -247, -248, -250,
    -251, -252, -253, -254, -255, -255, -256, -256, -256, -256, -256, -255,
    -255, -254, -253, -252, -251, -250, -248, -247, -245, -243, -241, -239,
    -237, -234, -231, -229, -226, -223, -220, -216, -213, -209, -206, -202,
    -198, -194, -190, -185, -181, -177, -172, -167, -162, -157, -152, -147,
    -142, -137, -132, -126, -121, -115, -109, -104, -98, -92, -86, -80,
    -74, -68, -62, -56, -50, -44, -38, -31, -25, -19, -13, -6,
    0, 6, 13, 19, 25, 31, 38, 44, 50, 56, 62, 68,
    74, 80, 86, 92, 98, 104, 109, 115, 121, 126, 132, 137,
    142, 147, 152, 157, 162, 167, 172, 177, 181, 185, 190, 194,
    198, 202, 206, 209, 213, 216, 220, 223, 226, 229, 231, 234,
    237, 239, 241, 243, 245, 247, 248, 250, 251, 252, 253, 254,
    255, 255, 256, 256,
)

_BYTE_TRITS = tuple(tuple(((b // (3 ** k)) % 3) - 1 for k in range(6)) for b in range(256))
_ROUND_CACHE: Dict[int, Tuple[List[int], List[int], List[int], List[int], List[int]]] = {}


def _round_tables(r: int) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
    t = _ROUND_CACHE.get(r)
    if t is None:
        cos, sin, ce, co = [], [], [], []
        for j in range(PAIRS):
            idx = ((ANGLE_STEP_Q16[j] * (r + 1)) & 0xFFFF) >> 8
            cos.append(COS_Q8[idx])
            sin.append(COS_Q8[(idx - 64) % 256])
            step = ((ANGLE_STEP_Q16[j] * (r + 1)) & 0xFFFF) >> 13
            ce.append((step % 3) - 1)
            co.append(((step // 3) % 3) - 1)
        stride = STRIDES[r % 4]
        perm = [(i * stride + r * 17) % WIDTH for i in range(WIDTH)]
        t = (cos, sin, ce, co, perm)
        _ROUND_CACHE[r] = t
    return t


def _add3_vec(a: Sequence[int], b: Sequence[int]) -> List[int]:
    return [t - 3 if (t := x + y) > 1 else (t + 3 if t < -1 else t) for x, y in zip(a, b)]


def _rounds(state: Sequence[int], count: int, r0: int = 0, feedforward: bool = True) -> List[int]:
    s = list(state)
    for r in range(r0, r0 + count):
        old = s
        if r % 2 == 1:
            s = s[1:] + s[:1]
        cos, sin, ce, co, perm = _round_tables(r)
        ev, od = s[0::2], s[1::2]
        ue = [x * c - y * sn for x, y, c, sn in zip(ev, od, cos, sin)]
        uo = [x * sn + y * c for x, y, c, sn in zip(ev, od, cos, sin)]
        sa = sum(map(abs, ue)) + sum(map(abs, uo))
        # Integer junior_absmean gamma fold: |v| > 0.5*mean|v| <=> 2*W*|v| > sum|v|
        qe = [(1 if v > 0 else -1) if 2 * WIDTH * abs(v) > sa else 0 for v in ue]
        qo = [(1 if v > 0 else -1) if 2 * WIDTH * abs(v) > sa else 0 for v in uo]
        qe = _add3_vec(qe, ce)
        qo = _add3_vec(qo, co)
        s = [0] * WIDTH
        s[0::2] = qe
        s[1::2] = qo
        s = [s[i] for i in perm]
        if feedforward:
            s = _add3_vec(s, old)
    return s


def _absorb_trits(data: bytes) -> List[int]:
    trits: List[int] = []
    for b in data:
        trits.extend(_BYTE_TRITS[b])
    length = len(data)
    for _ in range(6):
        trits.append((length % 3) - 1)
        length //= 3
    while len(trits) % WIDTH:
        trits.append(0)
    return trits


def trit256_digest(
    data: bytes,
    rounds_per_block: int = ROUNDS_PER_BLOCK,
    final_rounds: int = FINAL_ROUNDS,
    feedforward: bool = True,
) -> List[int]:
    """162-trit RoPE-rotary digest over bytes. Zero floats anywhere in path."""
    trits = _absorb_trits(data)
    s = [0] * WIDTH
    r0 = 0
    for off in range(0, len(trits), WIDTH):
        s = _add3_vec(s, trits[off : off + WIDTH])
        s = _rounds(s, rounds_per_block, r0, feedforward)
        r0 += rounds_per_block
    return _rounds(s, final_rounds, r0, feedforward)


def trit256_hex(data: bytes, **kw: Any) -> str:
    """82-hex (41 bytes, 162 trits) Gaia I2_S digest."""
    return pack_i2s_hex(trit256_digest(data, **kw))


def trit256_close(prev: str, body: Any) -> Dict[str, Any]:
    """Candidate ternary close over `prev | canonical_json(body)`. Rejects alias16 & wall-clock."""
    if not isinstance(prev, str) or len(prev) not in (64, 82):
        raise ValueError("prev must be full 82-hex trit256 or 64-hex legacy sha256; alias16 rejected")
    int(prev, 16)
    _reject_wall_clock(body)
    material = (prev + "|" + canonical_json(body)).encode("utf-8")
    digest = trit256_hex(material)
    return {
        "digest": digest,
        "alias16": digest[:16],
        "form": "trit256/162trit gaia-i2s",
        "candidate_only": True,
        "non_cryptographic": True,
    }


def verify_trit256_chain(rows: Sequence[Tuple[str, Any, str]], genesis: str = GENESIS_TRIT256) -> Tuple[bool, Optional[int]]:
    prev = genesis
    for i, (p, body, digest) in enumerate(rows):
        if p != prev:
            return False, i
        if trit256_close(p, body)["digest"] != digest:
            return False, i
        prev = digest
    return True, None


def seal_transition_record(
    prev_256: str,
    body: Any,
    prev_trit256: str = GENESIS_TRIT256,
) -> Dict[str, Any]:
    """Emit authoritative `sha_tag126` entry alongside scored `trit256` transition tag."""
    sha_rec = seal_entry(prev_256, body)
    t_rec = trit256_close(prev_trit256, body)
    return {
        **sha_rec,
        "trit256_candidate": {
            "prev_trit256": prev_trit256,
            "digest": t_rec["digest"],
            "alias16": t_rec["alias16"],
            "form": t_rec["form"],
            "candidate_default": False,
            "non_cryptographic_label": "integrity-tag candidate; preimage/collision resistance NOT claimed",
        },
    }


def measure_trit256_avalanche_and_bias(flips: int = 80) -> Dict[str, Any]:
    """Measure trit-change avalanche fraction and trit-value chi-square on local M4 host."""
    base_bytes = b"BitNet-mlx web3node goldend-osai-omega/1 transition tag corpus"
    base_trits = trit256_digest(base_bytes)
    rng = random.Random(126)
    change_rates: List[float] = []
    counts = {-1: 0, 0: 0, 1: 0}
    t0 = time.perf_counter()
    for i in range(flips):
        mut = bytearray(base_bytes)
        pos = i % len(mut)
        mut[pos] ^= 1 << (rng.randrange(8))
        out = trit256_digest(bytes(mut))
        diffs = sum(1 for a, b in zip(base_trits, out) if a != b)
        change_rates.append(diffs / float(WIDTH))
        for t in out:
            counts[t] += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_trits = sum(counts.values())
    expected = total_trits / 3.0
    chi2 = sum(((counts[v] - expected) ** 2) / expected for v in (-1, 0, 1))
    mean_av = sum(change_rates) / float(len(change_rates))
    return {
        "flips": flips,
        "avalanche_mean": round(mean_av, 4),
        "trit_ideal": 0.6667,
        "bias_chi2": round(chi2, 3),
        "chi2_crit_df2_p001": 13.816,
        "ms_per_digest_python": round(elapsed_ms / max(1, flips), 4),
        "counts": counts,
    }


def selftest(prev_256: str = GENESIS_256) -> Dict[str, Any]:
    body = {"module": "bitnet_mlx.sha_trit_tags", "rate": RATE, "bind": BIND_HOST, "fixture": True}
    rec = seal_transition_record(prev_256, body)
    ok_chain, tip = verify_chain([rec], prev_256)
    assert ok_chain and tip == rec["close_256"]
    assert unpack_i2s_strict(rec["trit256_candidate"]["digest"], WIDTH, rail="gaia")

    # Fail-closed wall-clock and alias16 checks
    wall_rejected = False
    try:
        close_256(GENESIS_256, {"nested": {"created_at": "now"}})
    except ValueError:
        wall_rejected = True
    alias_rejected = False
    try:
        close_256(rec["alias16"], body)
    except ValueError:
        alias_rejected = True
    assert wall_rejected and alias_rejected

    av = measure_trit256_avalanche_and_bias(flips=48)
    assert 0.58 <= av["avalanche_mean"] <= 0.75
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "close_256": rec["close_256"],
        "alias16": rec["alias16"],
        "arc_key_16": rec["arc_key_16"],
        "trit256_digest": rec["trit256_candidate"]["digest"],
        "wall_clock_rejected": wall_rejected,
        "alias16_rejected_as_prev": alias_rejected,
        "trit256_measured": av,
        "candidate_default": False,
        "flags": FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
