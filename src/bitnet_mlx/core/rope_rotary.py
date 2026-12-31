# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Canonical RoPE (Rotary Position Embedding) home for BitNet-mlx.

Aligned bit-for-bit with `goldend.rope_rotary121`:
  - Float surface (`math.cos`/`math.sin` in this single module only).
  - Precomputed integer fixed-point Q15 angle table (`angle_table_q15` / `rope_rotate_q15`)
    so downstream ternary / digest paths run purely in integer arithmetic.
  - Strictly separate from `rope_harness120` (the 7-strand MCE governance harness).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from typing import Any, Dict, List, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
BASE_DEFAULT = 10000.0
Q15_SCALE = 32768


def rope_rotate(vec: Sequence[float], pos: int, base: float = BASE_DEFAULT) -> List[float]:
    """Apply RoPE rotations to consecutive coordinate pairs (trailing odd dim passes unchanged)."""
    out = [float(v) for v in vec]
    d = len(out)
    for i in range(0, d - 1, 2):
        theta = float(pos) * (float(base) ** (-i / float(d)))
        c, s = math.cos(theta), math.sin(theta)
        x, y = out[i], out[i + 1]
        out[i] = x * c - y * s
        out[i + 1] = x * s + y * c
    return out


def rope_dot(q: Sequence[float], k: Sequence[float], m: int, n: int, base: float = BASE_DEFAULT) -> float:
    """Relative-position inner product `<R_m q, R_n k>` depending only on `(m - n)`."""
    rq, rk = rope_rotate(q, m, base), rope_rotate(k, n, base)
    return sum(a * b for a, b in zip(rq, rk))


def angle_table(dim: int, max_pos: int, base: float = BASE_DEFAULT) -> List[List[Tuple[float, float]]]:
    """Precomputed float `(cos, sin)` pairs indexed by `[pos][pair_idx]`."""
    table: List[List[Tuple[float, float]]] = []
    for pos in range(max_pos):
        row: List[Tuple[float, float]] = []
        for i in range(0, dim - 1, 2):
            theta = float(pos) * (float(base) ** (-i / float(dim)))
            row.append((math.cos(theta), math.sin(theta)))
        table.append(row)
    return table


def rope_rotate_tabled(vec: Sequence[float], pos: int, table: Sequence[Sequence[Tuple[float, float]]]) -> List[float]:
    """Exact bit-for-bit parity with `rope_rotate` using precomputed `angle_table`."""
    out = [float(v) for v in vec]
    for j, (c, s) in enumerate(table[pos]):
        i = 2 * j
        x, y = out[i], out[i + 1]
        out[i] = x * c - y * s
        out[i + 1] = x * s + y * c
    return out


def angle_table_q15(dim: int, max_pos: int, base: float = BASE_DEFAULT) -> List[List[Tuple[int, int]]]:
    """Precomputed fixed-point Q15 integer `(cos_q15, sin_q15)` angle schedule (zero float at runtime)."""
    table: List[List[Tuple[int, int]]] = []
    for pos in range(max_pos):
        row: List[Tuple[int, int]] = []
        for i in range(0, dim - 1, 2):
            theta = float(pos) * (float(base) ** (-i / float(dim)))
            cq = int(round(math.cos(theta) * Q15_SCALE))
            sq = int(round(math.sin(theta) * Q15_SCALE))
            row.append((cq, sq))
        table.append(row)
    return table


def rope_rotate_q15(vec_q15: Sequence[int], pos: int, table_q15: Sequence[Sequence[Tuple[int, int]]]) -> List[int]:
    """Zero-float fixed-point RoPE rotation over integer vectors using Q15 angle table."""
    out = [int(v) for v in vec_q15]
    half = Q15_SCALE >> 1
    for j, (cq, sq) in enumerate(table_q15[pos]):
        i = 2 * j
        x, y = out[i], out[i + 1]
        rx = x * cq - y * sq
        ry = x * sq + y * cq
        out[i] = (rx + half) >> 15
        out[i + 1] = (ry + half) >> 15
    return out


def selftest(prev_tip: str = "e964978") -> Dict[str, Any]:
    dim = 32
    q = [((i * 5) % 11 - 5) * 0.25 for i in range(dim)]
    k = [((i * 7) % 13 - 6) * 0.20 for i in range(dim)]

    q_norm2 = sum(v * v for v in q)
    rq = rope_rotate(q, pos=9)
    norm_err = abs(sum(v * v for v in rq) - q_norm2)
    rel_err = abs(rope_dot(q, k, 12, 5) - rope_dot(q, k, 19, 12))

    tbl = angle_table(dim, 16)
    rq_tbl = rope_rotate_tabled(q, 9, tbl)
    tbl_diff = max(abs(a - b) for a, b in zip(rq, rq_tbl))
    assert norm_err < 1e-11 and rel_err < 1e-11 and tbl_diff == 0.0

    # Q15 fixed-point parity check against float reference
    qtbl = angle_table_q15(dim, 16)
    q_int = [int(round(v * Q15_SCALE)) for v in q]
    rq_int = rope_rotate_q15(q_int, pos=9, table_q15=qtbl)
    q15_max_err = max(abs((ri / float(Q15_SCALE)) - rf) for ri, rf in zip(rq_int, rq))
    assert q15_max_err < 5e-4

    note = (
        f"receipt: rope_rotary selftest | dim={dim} | norm_err={norm_err:.2e} "
        f"| rel_err={rel_err:.2e} | q15_max_err={q15_max_err:.6f} | rate={RATE}"
    )
    close = hashlib.sha256(f"{prev_tip}|rope_rotary|{note}".encode("utf-8")).hexdigest()[:16]
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "base": BASE_DEFAULT,
        "norm_err": norm_err,
        "relative_invariance_err": rel_err,
        "q15_max_err": round(q15_max_err, 6),
        "note": note,
        "close": close,
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
