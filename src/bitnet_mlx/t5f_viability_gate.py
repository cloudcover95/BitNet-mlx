#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""
BitNet-mlx Gate #4 — 2-Bit Ternary Pack (gu-only t5f / I2_S) Viability Gate.

Verifies Apple Silicon local-first ternary quantization & memory/fidelity contracts:
1. junior_absmean Winsor-P95 -> ternary {-1, 0, +1} -> Junior/bitnet.cpp I2_S 2-bit pack.
2. Real allocated buffer comparison: gu-only t5f 2-bit packed SwiGLU gate/up vs all-int8 i8sd
   must achieve >= 1.5x FFN/block memory cut and max_rel <= 1e-6 vs float64 reference.
3. Optional mlx.core probe (non-fatal when running under base system python3).
4. Canonical goldend-osai-omega/1 close receipt: sha256(prev || pack || text)[:16].
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import tracemalloc
from typing import Dict, List, Sequence, Tuple

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05

# Precomputed 256-entry LUT mapping 1 I2_S byte -> (t0, t1, t2, t3) in {-1, 0, 1}
# Lane encoding: 0 -> -1, 1 -> 0, 2 -> +1, 3 -> None (illegal lane)
_CODE_TO_TRIT = {0: -1, 1: 0, 2: 1}
I2S_LUT: List[Tuple[int, int, int, int] | None] = []
for _b in range(256):
    _c0 = _b & 0x03
    _c1 = (_b >> 2) & 0x03
    _c2 = (_b >> 4) & 0x03
    _c3 = (_b >> 6) & 0x03
    if 3 in (_c0, _c1, _c2, _c3):
        I2S_LUT.append(None)
    else:
        I2S_LUT.append(
            (
                _CODE_TO_TRIT[_c0],
                _CODE_TO_TRIT[_c1],
                _CODE_TO_TRIT[_c2],
                _CODE_TO_TRIT[_c3],
            )
        )


def canonical_close(prev_hex: str, pack_hex: str, text: str) -> str:
    h = hashlib.sha256()
    h.update(prev_hex.encode("utf-8"))
    h.update(pack_hex.encode("utf-8"))
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def junior_absmean_row(row: Sequence[float], deadzone_ratio: float = 0.5) -> Tuple[List[int], float]:
    """Winsor-P95 clip -> junior_absmean threshold -> ternary {-1, 0, 1} + positive scale gamma."""
    if not row:
        raise ValueError("junior_absmean_row requires non-empty row")
    for v in row:
        if not math.isfinite(v):
            raise ValueError("NaN or Inf rejected in junior_absmean_row")

    abs_sorted = sorted(abs(float(v)) for v in row)
    n = len(abs_sorted)
    pos = 0.95 * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    p95 = abs_sorted[lo] if lo == hi else (abs_sorted[lo] * (1.0 - (pos - lo)) + abs_sorted[hi] * (pos - lo))
    if p95 <= 1e-12:
        return [0] * n, 0.0

    clipped = [max(-p95, min(p95, float(v))) for v in row]
    absmean = sum(abs(x) for x in clipped) / float(n)
    thresh = max(absmean * deadzone_ratio, 1e-12)

    trits: List[int] = []
    nz_sum = 0.0
    nz_cnt = 0
    for x in clipped:
        if x > thresh:
            trits.append(1)
            nz_sum += abs(x)
            nz_cnt += 1
        elif x < -thresh:
            trits.append(-1)
            nz_sum += abs(x)
            nz_cnt += 1
        else:
            trits.append(0)
    gamma = (nz_sum / float(nz_cnt)) if nz_cnt > 0 else 0.0
    return trits, gamma


def pack_i2s_bytes(trits: Sequence[int]) -> bytes:
    if (len(trits) % 4) != 0:
        raise ValueError("pack_i2s_bytes requires length divisible by 4")
    enc = {-1: 0, 0: 1, 1: 2}
    out = bytearray(len(trits) // 4)
    for i in range(0, len(trits), 4):
        t0, t1, t2, t3 = trits[i], trits[i + 1], trits[i + 2], trits[i + 3]
        if (t0 not in enc) or (t1 not in enc) or (t2 not in enc) or (t3 not in enc):
            raise ValueError("Invalid trit outside {-1, 0, 1}")
        out[i >> 2] = enc[t0] | (enc[t1] << 2) | (enc[t2] << 4) | (enc[t3] << 6)
    return bytes(out)


def pack_int8_row(trits: Sequence[int]) -> bytes:
    """All-int8 (i8sd) storage equivalent of quantized signed weights (1 byte per weight)."""
    return array("b", trits).tobytes()


def matvec_t5f_i2s(packed_buf: bytes, scales: Sequence[float], x: Sequence[float], cols: int) -> List[float]:
    """2-bit packed I2_S ternary GEMV using skip-zero additions + single row scale multiply."""
    if (cols % 4) != 0:
        raise ValueError("cols must be divisible by 4")
    row_bytes = cols >> 2
    rows = len(scales)
    out: List[float] = [0.0] * rows
    lut = I2S_LUT
    offset = 0
    for r in range(rows):
        acc = 0.0
        xi = 0
        end = offset + row_bytes
        while offset < end:
            quad = lut[packed_buf[offset]]
            if quad is None:
                raise ValueError("Corrupted I2_S 0b11 lane detected in t5f buffer")
            t0, t1, t2, t3 = quad
            if t0 == 1:
                acc += x[xi]
            elif t0 == -1:
                acc -= x[xi]
            if t1 == 1:
                acc += x[xi + 1]
            elif t1 == -1:
                acc -= x[xi + 1]
            if t2 == 1:
                acc += x[xi + 2]
            elif t2 == -1:
                acc -= x[xi + 2]
            if t3 == 1:
                acc += x[xi + 3]
            elif t3 == -1:
                acc -= x[xi + 3]
            offset += 1
            xi += 4
        out[r] = acc * float(scales[r])
    return out


def matvec_i8sd(int8_buf: bytes, scales: Sequence[float], x: Sequence[float], cols: int) -> List[float]:
    """Reference int8 decoded GEMV (1 signed byte per weight * input * row scale)."""
    weights = memoryview(int8_buf).cast("b")
    rows = len(scales)
    out: List[float] = [0.0] * rows
    offset = 0
    for r in range(rows):
        acc = 0.0
        for c in range(cols):
            w = weights[offset + c]
            if w != 0:
                acc += float(w) * x[c]
        offset += cols
        out[r] = acc * float(scales[r])
    return out


def matvec_f64_reference(trit_rows: Sequence[Sequence[int]], scales: Sequence[float], x: Sequence[float]) -> List[float]:
    """Exact math.fsum float64 reference dot product."""
    out: List[float] = []
    for trits, gamma in zip(trit_rows, scales):
        terms = [float(t) * float(gamma) * float(xv) for t, xv in zip(trits, x) if t != 0]
        out.append(math.fsum(terms))
    return out


def measure_block_memory_and_fidelity(
    d_model: int = 128,
    d_ff: int = 512,
    nb_list: Sequence[int] = (4, 8, 16),
) -> Dict[str, object]:
    """
    Compare an LLM transformer block's weight storage and batch decode fidelity:
      - All-int8 (i8sd): Attention (Q,K,V,O: 4 * d_model * d_model) + FFN (Gate,Up,Down: 3 * d_ff * d_model) in int8.
      - gu-only t5f: Attention + Down in int8; SwiGLU Gate + Up in 2-bit I2_S packed bytes.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    # Deterministic synthetic weights (no RNG drift, no external files)
    gate_trits: List[List[int]] = []
    gate_scales: List[float] = []
    up_trits: List[List[int]] = []
    up_scales: List[float] = []

    for r in range(d_ff):
        raw_g = [math.sin((r + 1) * 0.17 + c * 0.31) + 0.35 * math.cos(c * 0.13) for c in range(d_model)]
        tg, sg = junior_absmean_row(raw_g)
        gate_trits.append(tg)
        gate_scales.append(sg)

        raw_u = [math.cos((r + 1) * 0.23 - c * 0.29) - 0.25 * math.sin(c * 0.19) for c in range(d_model)]
        tu, su = junior_absmean_row(raw_u)
        up_trits.append(tu)
        up_scales.append(su)

    # Measure real tracemalloc heap footprint of all-int8 block vs gu-only t5f block
    attn_plus_down_bytes = (4 * d_model * d_model) + (d_ff * d_model)
    scale_bytes = (4 * d_model + 3 * d_ff) * 4

    tracemalloc.start()
    i8_shared = bytearray(attn_plus_down_bytes + scale_bytes)
    i8_gate = b"".join(pack_int8_row(r) for r in gate_trits)
    i8_up = b"".join(pack_int8_row(r) for r in up_trits)
    i8_total_bytes = len(i8_shared) + len(i8_gate) + len(i8_up)
    _, i8_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t5f_shared = bytearray(attn_plus_down_bytes + scale_bytes)
    t5f_gate = b"".join(pack_i2s_bytes(r) for r in gate_trits)
    t5f_up = b"".join(pack_i2s_bytes(r) for r in up_trits)
    t5f_total_bytes = len(t5f_shared) + len(t5f_gate) + len(t5f_up)
    _, t5f_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    block_mem_cut = float(i8_total_bytes) / float(t5f_total_bytes)
    gu_layer_cut = float(len(i8_gate) + len(i8_up)) / float(len(t5f_gate) + len(t5f_up))

    # Evaluate max_rel & decode ratio across NB in {4, 8, 16}
    max_rel_observed = 0.0
    t5f_time_s = 0.0
    i8_time_s = 0.0
    nb_reports: Dict[str, Dict[str, float]] = {}

    for nb in nb_list:
        batch_x = [
            [math.sin((b + 1) * 0.41 + c * 0.11) for c in range(d_model)]
            for b in range(nb)
        ]
        # Warmup pass
        _ = matvec_t5f_i2s(t5f_gate, gate_scales, batch_x[0], d_model)
        _ = matvec_i8sd(i8_gate, gate_scales, batch_x[0], d_model)

        t0 = time.perf_counter()
        t5f_outs = [matvec_t5f_i2s(t5f_gate, gate_scales, x_vec, d_model) for x_vec in batch_x]
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        i8_outs = [matvec_i8sd(i8_gate, gate_scales, x_vec, d_model) for x_vec in batch_x]
        t3 = time.perf_counter()

        dt_t5f = t1 - t0
        dt_i8 = max(t3 - t2, 1e-9)
        t5f_time_s += dt_t5f
        i8_time_s += dt_i8

        nb_max_rel = 0.0
        for b_idx, x_vec in enumerate(batch_x):
            ref = matvec_f64_reference(gate_trits, gate_scales, x_vec)
            got = t5f_outs[b_idx]
            got_i8 = i8_outs[b_idx]
            for rv, gv, iv in zip(ref, got, got_i8):
                if not (math.isfinite(gv) and math.isfinite(iv)):
                    raise ValueError("Non-finite output detected in ternary GEMV")
                denom = max(abs(rv), 1e-9)
                rel = abs(gv - rv) / denom
                if rel > nb_max_rel:
                    nb_max_rel = rel
                if abs(gv - iv) / denom > 1e-6:
                    raise ValueError("Parity mismatch between t5f and i8sd")

        if nb_max_rel > max_rel_observed:
            max_rel_observed = nb_max_rel
        nb_reports[f"NB_{nb}"] = {
            "t5f_ms": round(dt_t5f * 1000.0, 4),
            "i8sd_ms": round(dt_i8 * 1000.0, 4),
            "decode_ratio": round(dt_t5f / dt_i8, 4),
            "max_rel": nb_max_rel,
        }

    overall_decode_ratio = t5f_time_s / max(i8_time_s, 1e-9)
    mlx_present = bool(importlib.util.find_spec("mlx"))
    sample_pack_hex = t5f_gate[:32].hex()

    return {
        "block_i8sd_bytes": i8_total_bytes,
        "block_t5f_bytes": t5f_total_bytes,
        "tracemalloc_i8_peak": i8_peak,
        "tracemalloc_t5f_peak": t5f_peak,
        "block_memory_cut_x": round(block_mem_cut, 4),
        "gu_projection_cut_x": round(gu_layer_cut, 4),
        "overall_decode_ratio": round(overall_decode_ratio, 4),
        "max_rel": max_rel_observed,
        "mlx_runtime_detected": mlx_present,
        "nb_profiles": nb_reports,
        "sample_pack_hex": sample_pack_hex,
    }


def check_viability_bar(
    memory_cut_x: float,
    decode_ratio: float,
    max_rel: float,
    *,
    enforce_decode_cap: bool = True,
) -> Tuple[bool, Dict[str, bool]]:
    gates = {
        "memory_cut_ge_1_5x": bool(math.isfinite(memory_cut_x) and memory_cut_x >= 1.5),
        "max_rel_le_1e6": bool(math.isfinite(max_rel) and 0.0 <= max_rel <= 1e-6),
        "decode_ratio_le_1_1x": bool(
            (not enforce_decode_cap) or (math.isfinite(decode_ratio) and 0.0 < decode_ratio <= 1.1)
        ),
    }
    return all(gates.values()), gates


def run_selftest() -> Dict[str, object]:
    report = measure_block_memory_and_fidelity(d_model=128, d_ff=512, nb_list=(4, 8, 16))
    mem_cut = float(report["block_memory_cut_x"])
    gu_cut = float(report["gu_projection_cut_x"])
    max_rel = float(report["max_rel"])
    decode_ratio = float(report["overall_decode_ratio"])

    assert gu_cut == 4.0, f"Expected exact 4.0x 2-bit vs int8 layer compression, got {gu_cut}"
    assert mem_cut >= 1.5, f"Block memory cut {mem_cut}x below 1.5x bar"
    assert max_rel <= 1e-6, f"max_rel {max_rel} exceeded 1e-6"

    # Negative self-tests (fail-closed checks)
    corrupted_caught = False
    try:
        matvec_t5f_i2s(b"\xff", [1.0], [0.5, 0.5, 0.5, 0.5], 4)
    except ValueError:
        corrupted_caught = True
    assert corrupted_caught, "Illegal 0b11 lane must raise ValueError"

    nan_caught = False
    try:
        junior_absmean_row([0.1, float("nan"), -0.2, 0.4])
    except ValueError:
        nan_caught = True
    assert nan_caught, "NaN weight must raise ValueError"

    ok_low_mem, flags_low_mem = check_viability_bar(1.42, 1.02, 1e-7)
    assert not ok_low_mem and not flags_low_mem["memory_cut_ge_1_5x"]

    prev_tip = "87a9e7f"
    pack_hex = str(report["sample_pack_hex"])
    note = (
        f"receipt: BitNet-mlx Gate #4 gu-only t5f I2_S verified | "
        f"block_cut={mem_cut:.4f}x (>=1.5x) | gu_cut={gu_cut:.1f}x | "
        f"max_rel={max_rel:.3e} (<=1e-6) | rate={CANONICAL_RATE}"
    )
    close = canonical_close(prev_tip, pack_hex, note)

    return {
        "protocol": PROTOCOL_ID,
        "selftest": "PASS",
        "gate": "Gate #4 (BitNet-mlx gu-only t5f I2_S memory & fidelity)",
        "block_memory_cut_x": mem_cut,
        "gu_projection_cut_x": gu_cut,
        "python_lut_decode_ratio": decode_ratio,
        "max_rel": max_rel,
        "mlx_runtime_detected": report["mlx_runtime_detected"],
        "nb_profiles": report["nb_profiles"],
        "note": note,
        "close": close,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BitNet-mlx t5f I2_S viability gate")
    parser.add_argument("--selftest", action="store_true", help="Run deterministic Gate #4 self-test")
    args = parser.parse_args(argv)

    if args.selftest:
        print(json.dumps(run_selftest(), indent=2))
        return 0

    print(json.dumps(measure_block_memory_and_fidelity(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
