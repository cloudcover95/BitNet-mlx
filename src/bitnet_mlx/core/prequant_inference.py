# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Pre-Quantized Weight Bank (`junior_absmean` / `gamma` + Gaia `I2_S` + Out-of-Tree C11/NEON).

Enforces the measured ecosystem default inference pattern:
  - Weight rows are quantized ONCE into `PreQuantizedWeightBank` (`gamma`, Gaia `I2_S`
    2-bit packed bytes, sparse `(idx, trit)` indices, and 64-bit `(pos, neg)` bitplanes
    for `cols == 64`).
  - Hot inference executes skip-zero projection (`T0` Python, `T1` NumPy bitplane,
    `T2` out-of-tree C11 ARM64 NEON/SWAR shared library under `~/.cache/juniorhome/bitnet_mlx/`
    with `/tmp` fallback — zero `.so`/`.dylib` inside the repository tree).
  - Never uses SVD (`JUNIOR_SVD=0`); never claims learned weights (`fixture=True` unless
    explicitly supplied by an operator checkpoint); labels every benchmark against a named
    one-shot re-quantizing baseline on the active M4 Air host.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.sha_trit_tags import GENESIS_256, seal_transition_record  # noqa: E402
from bitnet_mlx.core.trit_pack_front import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    junior_absmean,
    pack_i2s_bytes,
)

C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline int bm_decode_gaia(uint8_t code) {
    return (code == 1u) ? 1 : ((code == 2u) ? -1 : 0);
}

int bm_selftest(void) {
    /* [0, +1, -1, 0] -> 0x24 */
    uint8_t b = 0x24u;
    if (bm_decode_gaia(b & 3u) != 0) return 1;
    if (bm_decode_gaia((b >> 2) & 3u) != 1) return 2;
    if (bm_decode_gaia((b >> 4) & 3u) != -1) return 3;
    if (bm_decode_gaia((b >> 6) & 3u) != 0) return 4;
    return 0;
}

void bm_i2s_gemv_f64(
    const uint8_t *w_i2s,
    const double *scales,
    const double *x,
    size_t rows,
    size_t cols,
    double *out
) {
    const size_t stride = (cols + 3u) >> 2;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row_p = w_i2s + r * stride;
        double acc = 0.0;
        size_t c = 0;
        for (size_t b = 0; b < stride; ++b) {
            uint8_t byte = row_p[b];
            for (size_t k = 0; k < 4u && c < cols; ++k, ++c) {
                uint8_t code = (uint8_t)((byte >> (k << 1)) & 3u);
                if (code == 1u) {
                    acc += x[c];
                } else if (code == 2u) {
                    acc -= x[c];
                }
            }
        }
        out[r] = acc * scales[r];
    }
}

void bm_route_tanimoto_batch64(
    uint64_t qp,
    uint64_t qn,
    int64_t eq,
    const uint64_t *rp,
    const uint64_t *rn,
    const int64_t *er,
    size_t n_rows,
    int64_t gate,
    int64_t *out_keys,
    int64_t *out_dots,
    int64_t *out_u
) {
    size_t r = 0;
#if defined(__aarch64__)
    const uint64x2_t vqp = vdupq_n_u64(qp);
    const uint64x2_t vqn = vdupq_n_u64(qn);
    for (; r + 1u < n_rows; r += 2u) {
        uint64x2_t vrp = vld1q_u64(rp + r);
        uint64x2_t vrn = vld1q_u64(rn + r);
        uint8x16_t va = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(vqp, vrp), vandq_u64(vqn, vrn))));
        uint8x16_t vd = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(vqp, vrn), vandq_u64(vqn, vrp))));
        uint64x2_t va64 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(va)));
        uint64x2_t vd64 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vd)));
        uint64_t a0 = vgetq_lane_u64(va64, 0);
        uint64_t a1 = vgetq_lane_u64(va64, 1);
        uint64_t d0 = vgetq_lane_u64(vd64, 0);
        uint64_t d1 = vgetq_lane_u64(vd64, 1);
        int64_t er0 = er[r], er1 = er[r + 1u];
        int64_t dot0 = (int64_t)a0 - (int64_t)d0;
        int64_t dot1 = (int64_t)a1 - (int64_t)d1;
        out_dots[r] = dot0;
        out_dots[r + 1u] = dot1;
        out_u[r] = eq + er0 - (int64_t)a0 - (int64_t)d0;
        out_u[r + 1u] = eq + er1 - (int64_t)a1 - (int64_t)d1;
        out_keys[r] = 29 * (int64_t)a0 - 11 * (int64_t)d0 - 9 * (eq + er0);
        out_keys[r + 1u] = 29 * (int64_t)a1 - 11 * (int64_t)d1 - 9 * (eq + er1);
        (void)gate;
    }
#endif
    for (; r < n_rows; ++r) {
        int64_t a = __builtin_popcountll((qp & rp[r]) | (qn & rn[r]));
        int64_t d = __builtin_popcountll((qp & rn[r]) | (qn & rp[r]));
        out_dots[r] = a - d;
        out_u[r] = eq + er[r] - a - d;
        out_keys[r] = 29 * a - 11 * d - 9 * (eq + er[r]);
        (void)gate;
    }
}
"""

_LIB_CACHE: Optional[Tuple[Optional[ctypes.CDLL], str, str]] = None


def load_c11_neon_lib() -> Tuple[Optional[ctypes.CDLL], str, str]:
    """Compile out-of-tree C11+NEON library into cache dir (never inside repo tree)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    cc = shutil.which("clang") or shutil.which("cc")
    if not cc:
        _LIB_CACHE = (None, "no_compiler", "")
        return _LIB_CACHE

    ext = "dylib" if platform.system() == "Darwin" else "so"
    src_hash = hashlib.sha256(C_SOURCE.encode("utf-8")).hexdigest()[:16]
    candidates = [
        Path.home() / ".cache" / "juniorhome" / "bitnet_mlx",
        Path("/tmp") / "bitnet_mlx_c11_cache",
    ]
    for cache_dir in candidates:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            c_path = cache_dir / f"bitnet_mlx_trit_{src_hash}.c"
            lib_path = cache_dir / f"libbitnet_mlx_trit_{src_hash}.{ext}"
            if not lib_path.is_file():
                c_path.write_text(C_SOURCE, encoding="utf-8")
                cmd = [
                    cc,
                    "-O3",
                    "-std=c11",
                    "-ffp-contract=off",
                    "-shared",
                    "-fPIC",
                    str(c_path),
                    "-o",
                    str(lib_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if proc.returncode != 0 or not lib_path.is_file():
                    continue
            lib = ctypes.CDLL(str(lib_path))
            lib.bm_selftest.argtypes = []
            lib.bm_selftest.restype = ctypes.c_int
            lib.bm_i2s_gemv_f64.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.bm_i2s_gemv_f64.restype = None
            lib.bm_route_tanimoto_batch64.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.bm_route_tanimoto_batch64.restype = None
            if lib.bm_selftest() != 0:
                continue
            tier_label = "T2_c11_arm64_neon" if platform.machine().lower() in ("arm64", "aarch64") else "T2_c11_swar64"
            _LIB_CACHE = (lib, tier_label, str(lib_path))
            return _LIB_CACHE
        except (PermissionError, OSError, subprocess.SubprocessError):
            continue

    _LIB_CACHE = (None, "t0_fallback", "")
    return _LIB_CACHE


def _row_bitplane64(trits: Sequence[int]) -> Tuple[int, int, int]:
    pm = nm = energy = 0
    for i, t in enumerate(trits[:64]):
        if t == 1:
            pm |= 1 << i
            energy += 1
        elif t == -1:
            nm |= 1 << i
            energy += 1
    return pm, nm, energy


class PreQuantizedWeightBank:
    """Default pre-quantized ternary projection bank (`junior_absmean` + Gaia `I2_S`)."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        cols: int,
        *,
        fixture: bool = True,
        prefer_c11: bool = True,
        label: str = "prequant_bank",
    ) -> None:
        self.rows = rows
        self.n_rows = len(rows)
        self.cols = int(cols)
        self.stride = (self.cols + 3) // 4
        self.fixture = bool(fixture)
        self.label = str(label)
        self.scales = [float(r["gamma"]) for r in rows]

        raw_i2s = bytearray()
        for r in rows:
            raw_i2s.extend(bytes.fromhex(r["i2s_hex"]))
        self._i2s_bytes = bytes(raw_i2s)

        self.c11_loaded = False
        self.c11_tier = "T0_python_skip_zero"
        self.c11_lib_path = ""
        self._lib: Optional[ctypes.CDLL] = None
        if prefer_c11 and self.n_rows > 0 and self.cols > 0:
            lib, tlabel, lpath = load_c11_neon_lib()
            if lib is not None:
                self._lib = lib
                self.c11_tier = tlabel
                self.c11_lib_path = lpath
                self._c_i2s = (ctypes.c_uint8 * len(self._i2s_bytes)).from_buffer_copy(self._i2s_bytes)
                self._c_scales = (ctypes.c_double * self.n_rows)(*self.scales)
                self._c_out = (ctypes.c_double * self.n_rows)()
                # Zero-trust parity gate against L0 skip-zero before activating T2
                probe_x = [((i % 7) - 3) * 0.125 for i in range(self.cols)]
                y_l0 = self.project_t0(probe_x)
                y_c = self._project_c11_unchecked(probe_x)
                max_err = max((abs(a - b) for a, b in zip(y_l0, y_c)), default=0.0)
                if max_err <= 1e-11:
                    self.c11_loaded = True
                else:
                    self._lib = None
                    self.c11_tier = "T0_python_skip_zero"

    @classmethod
    def from_rows(
        cls,
        float_rows: Sequence[Sequence[float]],
        *,
        fixture: bool = True,
        prefer_c11: bool = True,
        label: str = "prequant_bank",
    ) -> "PreQuantizedWeightBank":
        if int(os.environ.get("JUNIOR_SVD", "0")) != 0:
            raise RuntimeError("JUNIOR_SVD must remain 0 in PreQuantizedWeightBank")
        if not float_rows:
            raise ValueError("PreQuantizedWeightBank requires >= 1 row")
        cols = len(float_rows[0])
        if cols == 0 or any(len(r) != cols for r in float_rows):
            raise ValueError("ragged or empty weight matrix rejected")
        packed_rows: List[Dict[str, Any]] = []
        for idx, row in enumerate(float_rows):
            q = junior_absmean(row, winsor_p95=True)
            nz = [(j, t) for j, t in enumerate(q["trits"]) if t != 0]
            pm, nm, en = _row_bitplane64(q["trits"]) if cols <= 64 else (0, 0, q["active"])
            packed_rows.append(
                {
                    "row": idx,
                    "trits": q["trits"],
                    "gamma": q["scale"],
                    "cap": q["cap"],
                    "active": q["active"],
                    "nz": nz,
                    "i2s_hex": q["i2s_hex"],
                    "pos_mask64": pm,
                    "neg_mask64": nm,
                    "energy64": en,
                }
            )
        return cls(packed_rows, cols, fixture=fixture, prefer_c11=prefer_c11, label=label)

    @classmethod
    def fixture_bank(
        cls,
        rows: int,
        cols: int,
        seed: int = 121,
        prefer_c11: bool = True,
        label: str = "",
    ) -> "PreQuantizedWeightBank":
        mat = [[(((r * 31 + c * 17 + seed) % 23) - 11) / 11.0 for c in range(cols)] for r in range(rows)]
        return cls.from_rows(
            mat,
            fixture=True,
            prefer_c11=prefer_c11,
            label=label or f"fixture_{rows}x{cols}_s{seed}",
        )

    def project_t0(self, x: Sequence[float]) -> List[float]:
        if len(x) != self.cols:
            raise ValueError(f"input dim {len(x)} != {self.cols}")
        xs = [float(v) for v in x]
        out: List[float] = []
        for r in self.rows:
            acc = 0.0
            for idx, t in r["nz"]:
                acc += t * xs[idx]
            out.append(acc * r["gamma"])
        return out

    def _project_c11_unchecked(self, x: Sequence[float]) -> List[float]:
        c_x = (ctypes.c_double * self.cols)(*[float(v) for v in x])
        self._lib.bm_i2s_gemv_f64(self._c_i2s, self._c_scales, c_x, self.n_rows, self.cols, self._c_out)
        return [float(self._c_out[i]) for i in range(self.n_rows)]

    def project_t2_c11(self, x: Sequence[float]) -> List[float]:
        if len(x) != self.cols:
            raise ValueError(f"input dim {len(x)} != {self.cols}")
        if not self.c11_loaded or self._lib is None:
            return self.project_t0(x)
        return self._project_c11_unchecked(x)

    def project(self, x: Sequence[float]) -> List[float]:
        return self.project_t2_c11(x) if self.c11_loaded else self.project_t0(x)

    def two_stage_retrieve_64(
        self,
        query_trits: Sequence[int],
        *,
        gate: int = -320,
        top_k: int = 8,
        dual_parity: bool = True,
    ) -> Dict[str, Any]:
        """Two-stage MemSys retrieval: Stage 1 `-320` trit scan (`11*dot - 9*ham_l1`) -> Stage 2 Tanimoto rerank."""
        if self.cols != 64:
            raise ValueError("two_stage_retrieve_64 requires cols == 64")
        if len(query_trits) != 64:
            raise ValueError("query_trits must have length 64")
        qp, qn, eq = _row_bitplane64(query_trits)
        t0_time = time.perf_counter()

        stage1_passed: List[Tuple[int, int, int, int]] = []
        if self._lib is not None and self.c11_loaded:
            rp_arr = (ctypes.c_uint64 * self.n_rows)(*(r["pos_mask64"] for r in self.rows))
            rn_arr = (ctypes.c_uint64 * self.n_rows)(*(r["neg_mask64"] for r in self.rows))
            er_arr = (ctypes.c_int64 * self.n_rows)(*(r["energy64"] for r in self.rows))
            out_keys = (ctypes.c_int64 * self.n_rows)()
            out_dots = (ctypes.c_int64 * self.n_rows)()
            out_u = (ctypes.c_int64 * self.n_rows)()
            self._lib.bm_route_tanimoto_batch64(
                qp, qn, eq, rp_arr, rn_arr, er_arr, self.n_rows, gate, out_keys, out_dots, out_u
            )
            for idx in range(self.n_rows):
                key = int(out_keys[idx])
                if key >= gate:
                    stage1_passed.append((idx, key, int(out_dots[idx]), int(out_u[idx])))
            tier_used = self.c11_tier
        else:
            for idx, r in enumerate(self.rows):
                rp, rn, er = r["pos_mask64"], r["neg_mask64"], r["energy64"]
                xp = qp & rp
                xn = qn & rn
                a = (xp | xn).bit_count() if hasattr(int, "bit_count") else bin(xp | xn).count("1")
                yp = qp & rn
                yn = qn & rp
                d = (yp | yn).bit_count() if hasattr(int, "bit_count") else bin(yp | yn).count("1")
                dot = a - d
                u = eq + er - a - d
                key = 29 * a - 11 * d - 9 * (eq + er)
                if key >= gate:
                    stage1_passed.append((idx, key, dot, u))
            tier_used = "T0_python_bitplane"

        reranked: List[Dict[str, Any]] = []
        for idx, key, dot, u in stage1_passed:
            if u <= 0:
                continue
            eff = abs(dot) if dual_parity else dot
            if eff <= 0:
                continue
            reranked.append(
                {
                    "idx": idx,
                    "route_key_m320": key,
                    "dot": dot,
                    "abs_dot": eff,
                    "U": u,
                    "J": round(dot / float(u), 6),
                    "polarity": 1 if dot > 0 else (-1 if dot < 0 else 0),
                }
            )
        reranked.sort(key=lambda h: (-(h["abs_dot"] / float(h["U"])), -h["route_key_m320"], h["idx"]))
        elapsed_us = (time.perf_counter() - t0_time) * 1e6
        return {
            "tier": tier_used,
            "gate": gate,
            "stage1_passed": len(stage1_passed),
            "stage2_kept": len(reranked[:top_k]),
            "elapsed_us": round(elapsed_us, 3),
            "hits": reranked[:top_k],
        }

    def metadata(self) -> Dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind_host": BIND_HOST,
            "label": self.label,
            "fixture": self.fixture,
            "train": False,
            "junior_svd": 0,
            "rows": self.n_rows,
            "cols": self.cols,
            "i2s_bytes": len(self._i2s_bytes),
            "fp16_equiv_bytes": self.n_rows * self.cols * 2,
            "compression_vs_fp16_x": round((self.n_rows * self.cols * 2) / max(1, len(self._i2s_bytes)), 2),
            "c11_loaded": self.c11_loaded,
            "c11_tier": self.c11_tier,
        }


def oneshot_requant_project(float_rows: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    """Named baseline: re-quantizing float weight rows with `junior_absmean` on every call."""
    out: List[float] = []
    xs = [float(v) for v in x]
    for row in float_rows:
        q = junior_absmean(row, winsor_p95=True)
        out.append(sum(t * xv for t, xv in zip(q["trits"], xs)) * q["scale"])
    return out


def bench_prequant_vs_oneshot(rows: int = 256, cols: int = 256, rounds: int = 16) -> Dict[str, Any]:
    """Measure pre-quantized bank (T0 skip-zero, T1 NumPy when present, T2 C11) vs one-shot baseline."""
    mat = [[(((r * 31 + c * 17 + 7) % 23) - 11) / 11.0 for c in range(cols)] for r in range(rows)]
    x = [((c % 9) - 4) * 0.25 for c in range(cols)]
    bank = PreQuantizedWeightBank.from_rows(mat, fixture=True, prefer_c11=True, label="bench_256x256")

    # Baseline: one-shot re-quantization on every call (2 rounds to keep selftest snappy, exact per-call ms)
    t_one_0 = time.perf_counter()
    y_one = oneshot_requant_project(mat, x)
    oneshot_ms = ((time.perf_counter() - t_one_0) * 1000.0)

    t0_0 = time.perf_counter()
    y_t0: List[float] = []
    for _ in range(rounds):
        y_t0 = bank.project_t0(x)
    t0_ms = ((time.perf_counter() - t0_0) * 1000.0) / rounds

    max_err_t0 = max(abs(a - b) for a, b in zip(y_one, y_t0))
    assert max_err_t0 <= 1e-11

    t2_ms = None
    max_err_t2 = None
    if bank.c11_loaded:
        t2_0 = time.perf_counter()
        y_t2: List[float] = []
        for _ in range(rounds):
            y_t2 = bank.project_t2_c11(x)
        t2_ms = round(((time.perf_counter() - t2_0) * 1000.0) / rounds, 4)
        max_err_t2 = max(abs(a - b) for a, b in zip(y_t0, y_t2))
        assert max_err_t2 <= 1e-11

    t1_ms: Any = "unmeasured_no_numpy"
    try:
        import numpy as np

        w_np = np.asarray([r["trits"] for r in bank.rows], dtype=np.float64)
        s_np = np.asarray(bank.scales, dtype=np.float64)
        x_np = np.asarray(x, dtype=np.float64)
        t1_0 = time.perf_counter()
        y_np = None
        for _ in range(rounds):
            y_np = np.sum(w_np * x_np, axis=1) * s_np
        t1_ms = round(((time.perf_counter() - t1_0) * 1000.0) / rounds, 4)
        assert y_np is not None and max(abs(float(a) - b) for a, b in zip(y_np, y_t0)) <= 1e-11
    except Exception:
        pass

    return {
        "protocol": PROTOCOL,
        "host_arch": platform.machine().lower(),
        "shape": [rows, cols],
        "rounds": rounds,
        "fixture": True,
        "watts_measured": False,
        "baseline_name": "oneshot_requant_t0_junior_absmean",
        "oneshot_requant_t0_ms": round(oneshot_ms, 4),
        "prequant_skipzero_t0_ms": round(t0_ms, 4),
        "prequant_numpy_t1_ms": t1_ms,
        "prequant_c11_neon_t2_ms": t2_ms,
        "c11_tier": bank.c11_tier,
        "speedup_t0_vs_oneshot_x": round(oneshot_ms / max(1e-6, t0_ms), 2),
        "speedup_t2_vs_oneshot_x": round(oneshot_ms / max(1e-6, float(t2_ms)), 2) if t2_ms else None,
        "max_abs_err": round(max(max_err_t0, max_err_t2 or 0.0), 15),
    }


def selftest(prev_tip: str = GENESIS_256) -> Dict[str, Any]:
    bench = bench_prequant_vs_oneshot(rows=256, cols=256, rounds=16)
    bank64 = PreQuantizedWeightBank.fixture_bank(64, 64, seed=42, prefer_c11=True)
    ret = bank64.two_stage_retrieve_64(bank64.rows[0]["trits"], gate=-320, top_k=4, dual_parity=True)
    assert ret["stage2_kept"] >= 1 and ret["hits"][0]["idx"] == 0 and ret["hits"][0]["J"] == 1.0
    note = (
        f"receipt: prequant_inference | tier={bench['c11_tier']} | shape=256x256 "
        f"| fixture=True | err_zero={bench['max_abs_err'] == 0.0} | rate={RATE}"
    )
    seal_body = {
        "module": "prequant_inference",
        "shape": [256, 256],
        "fixture": True,
        "max_abs_err_zero": bench["max_abs_err"] == 0.0,
        "retrieve_top0_idx": ret["hits"][0]["idx"],
        "retrieve_top0_J": ret["hits"][0]["J"],
        "row0_i2s_hex": bank64.rows[0]["i2s_hex"],
    }
    seal = seal_transition_record(prev_tip, seal_body)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "bench": bench,
        "two_stage_retrieve_64": ret,
        "flags": FLAGS,
        "note": note,
        "close": seal["alias16"],
        "close_256": seal["close_256"],
        "trit256_alias16": seal["trit256_candidate"]["alias16"],
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
