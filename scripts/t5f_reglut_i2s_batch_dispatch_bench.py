#!/usr/bin/env python3
"""t5f RegLUT + I2_S batch-aware dispatch check-and-bench (one shared t5f buffer). Stdlib only.

Lane: BitNet-mlx (Trit Pack & I2_S). Goal 2, "real pack checks": R&D staged work promoted
into the I2_S lane (RD-012 / RD-014, design notes H2 + H9, 2026-12-17).

What this file adds (new capability; not a wrapper of an existing script):
  * A JTR1 fixed-vector self-test (--selftest) with hard-coded exact bytes, I2_S 128-trit /
    64-bit-word block views, t5f byte vectors, edge cases, and corrupted cases that must be
    detected (including a real bit-order bug and a dropped-tail kernel bug).
  * One resident weight buffer in t5f form (base-3, 5 trits/byte, least-significant digit
    first, digit = trit + 1, 243 valid codes). JTR1 / I2_S frames are the interchange format
    and are converted to t5f once at load; no second resident copy is kept.
  * Batch-aware dispatch over that ONE buffer:
        B == 1  -> "reglut": activation-side tables T[group][byte], t5f byte used directly
                   as the table index (H2 / H9: the 243-code byte serves storage and compute).
        B >= 2  -> "t5_i8": the same t5f bytes decoded one row at a time into a transient
                   per-thread int8 scratch row (K bytes/thread), then int8 x fp32 dot.
                   R&D measured reglut losing to int8 from B=4 up, so B>=4 must not use it;
                   B=2..3 also take t5_i8 here (conservative default).
    Both paths are checked to receive the same buffer address (ctypes.addressof) on every call.
  * A benchmark against an int8 baseline (per-row max/127) at B = 1/4/8/16 on locally
    generated seeded Gaussian weights: time per call, speed vs int8, max abs error vs an f64
    reference built from the same codes and scales, and weight bytes vs int8.

Kernels: C source embedded below, compiled at runtime with a cc/gcc already on the box
(ctypes, temp dir, -O3 -march=native, -fopenmp when it links). AVX-512 paths when the
compiler targets them, scalar C otherwise. With no compiler the whole file falls back to
pure Python (self-test unchanged, bench on a small shape). Nothing is installed or downloaded.

Credits / provenance:
  * JuniorCloud R&D kernel-lab sandbox, 2026-12-17 (RD-012 / RD-014; src/kernels.c,
    src/tests/test_kernels.py, RESULTS_2026-12-17.md; DESIGN_JEPA_TRITPACK_2026-12-17.md
    H2, H9). k_int8, k_t5_i8 and k_t5_reglut below are adapted from R&D's kernels.c
    (JuniorCloud LLC, MIT).
  * RegLUT (arXiv 2612.08817; paper CC-BY-4.0, code MIT): idea only - register-resident
    partial sums, byte-coded g=5 weights as direct table indices, L1-sized table tiles.
    No RegLUT code is copied.
  * JTR1 layout and I2_S code map follow BitNet-mlx scripts/i2sd_jtr1_pack.py (MIT,
    JuniorCloud LLC): magic b'JTR1' + gamma f64 BE + n u32 BE + 2-bit codes MSB-first,
    0->0, +1->1, -1->2. Note R&D's lab packs 2-bit codes LSB-first as trit+1; the
    self-test pins the JTR1 order and catches that mismatch as a bug.
  * BitNet b1.58 absmean ternarization (idea only).

JTR1 layout (not GGUF):
  magic  : 4 bytes b'JTR1'
  gamma  : 8 bytes big-endian IEEE-754 float64, finite and > 0
  n      : 4 bytes big-endian uint32 (trit count)
  payload: ceil(2n/8) bytes, 2-bit I2_S codes MSB-first, zero-padded
I2_S block view: 128 trits per block = 32 payload bytes = 4 big-endian 64-bit words;
the final partial block is zero-padded.

Close rule: sha256(prev || pack || text)[:16]; pack = SELFTEST_PACK (the concatenated JTR1
fixed-vector frames below). Rate 0.05 held.
Compatible engines: BitNet-mlx, JuniorLLM, web3node, stocksnode, JuniorQuant, JuniorStock.
Ports touched: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
Bind 127.0.0.1 only (named, never opened: no sockets in this file).
mint/socket/layer_one/fetch/ue5_launch false. No model pull, no GGUF, no network, no Metal.

Usage:
  python3 t5f_reglut_i2s_batch_dispatch_bench.py --selftest
  python3 t5f_reglut_i2s_batch_dispatch_bench.py --bench [--shape 2048x2048] [--threads 1]
          [--reps 9] [--pure]
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

RATE = 0.05
MINT = False
SOCKET = False
LAYER_ONE = False
FETCH = False
UE5_LAUNCH = False
BIND = "127.0.0.1"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
ENGINES = ("BitNet-mlx", "JuniorLLM", "web3node", "stocksnode", "JuniorQuant", "JuniorStock")
MAGIC = b"JTR1"
BLOCK = 128
REGLUT_MAX_B = 1          # dispatch: reglut only at B == 1
BMAX = 256                # C accumulator array bound
EPS = 1e-12

# ----------------------------------------------------------------------------- JTR1 / I2_S
_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}


def pack_i2s(trits) -> bytes:
    """Balanced trits as 2-bit I2_S codes, MSB-first, zero-padded (JTR1 order)."""
    out = bytearray()
    acc = bits = 0
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit must be -1, 0 or 1")
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


def unpack_i2s(payload: bytes, n: int) -> list:
    out = []
    for b in payload:
        for s in (6, 4, 2, 0):
            c = (b >> s) & 3
            if c == 3:
                raise ValueError("illegal I2_S code 3")
            out.append(_DEC[c])
    if any(out[n:]):
        raise ValueError("non-zero I2_S padding")
    return out[:n]


def _check_gamma(gamma) -> float:
    g = float(gamma)
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError("gamma must be finite and > 0")
    return g


def encode_jtr1(trits, gamma) -> bytes:
    g = _check_gamma(gamma)
    trits = list(trits)
    return MAGIC + struct.pack(">dI", g, len(trits)) + pack_i2s(trits)


def decode_jtr1(frame: bytes) -> dict:
    if len(frame) < 16 or frame[:4] != MAGIC:
        raise ValueError("not a JTR1 frame")
    gamma, n = struct.unpack(">dI", frame[4:16])
    _check_gamma(gamma)
    need = 16 + (2 * n + 7) // 8
    if len(frame) != need:
        raise ValueError("JTR1 length %d != %d" % (len(frame), need))
    payload = frame[16:need]
    return {"gamma": gamma, "n": n, "trits": unpack_i2s(payload, n), "payload": payload}


def i2s_block_words(payload: bytes) -> list:
    """I2_S 128-trit blocks as lists of 4 big-endian uint64 words (zero-padded)."""
    nb = (len(payload) + 31) // 32
    padded = payload + bytes(nb * 32 - len(payload))
    return [list(struct.unpack(">4Q", padded[32 * i:32 * i + 32])) for i in range(nb)]


# ----------------------------------------------------------------------------- t5f
def t5_row_bytes(k: int) -> int:
    return (k + 4) // 5


def pack_t5(trits) -> bytes:
    """t5f: 5 trits/byte, least-significant digit first, digit = trit+1, pad digit 1 (trit 0)."""
    trits = list(trits)
    out = bytearray()
    for j in range(0, len(trits), 5):
        v, p = 0, 1
        for i in range(5):
            t = trits[j + i] if j + i < len(trits) else 0
            if t not in (-1, 0, 1):
                raise ValueError("trit must be -1, 0 or 1")
            v += (t + 1) * p
            p *= 3
        out.append(v)
    return bytes(out)


def unpack_t5(data, n: int) -> list:
    out = []
    for v in data:
        if v >= 243:
            raise ValueError("illegal t5f byte %d" % v)
        for _ in range(5):
            out.append(v % 3 - 1)
            v //= 3
    if any(out[n:]):
        raise ValueError("non-zero t5f padding")
    return out[:n]


def validate_t5_buffer(buf, m: int, k: int) -> None:
    rb = t5_row_bytes(k)
    if len(buf) != m * rb:
        raise ValueError("t5f buffer size")
    mv = memoryview(buf).cast("B")
    for r in range(m):
        unpack_t5(mv[r * rb:(r + 1) * rb], k)


def jtr1_to_t5(frame: bytes):
    d = decode_jtr1(frame)
    return d["gamma"], pack_t5(d["trits"]), d["n"]


def close_rule(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode() + pack + text.encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- fixed vectors
def _v2_trits():
    return [(-1, 0, 1)[i % 3] for i in range(130)]


FIXED = [
    # name, trits, gamma, expected JTR1 hex, expected t5f hex
    ("v1_mixed4", [1, 0, -1, 1], 1.0,
     "4a545231" "3ff0000000000000" "00000004" "49", "8c"),
    ("v2_n130_partial_block", _v2_trits(), 0.046875,
     "4a545231" "3fa8000000000000" "00000082" + "861861" * 10 + "8618" + "60",
     "6641c4" * 8 + "6641"),
    ("v3_all_neg_n128", [-1] * 128, 0.5,
     "4a545231" "3fe0000000000000" "00000080" + "aa" * 32, "00" * 25 + "6c"),
    ("v4_all_zero_n7", [0] * 7, 2.0,
     "4a545231" "4000000000000000" "00000007" "0000", "7979"),
    ("v5_all_pos_n9", [1] * 9, 0.25,
     "4a545231" "3fd0000000000000" "00000009" "555540", "f2a1"),
    ("v6_tiny_gamma_denorm", [1], 5e-324,
     "4a545231" "0000000000000001" "00000001" "40", "7a"),
    ("v7_empty_n0", [], 1.0,
     "4a545231" "3ff0000000000000" "00000000", ""),
]
V2_BLOCK_WORDS = [
    [0x8618618618618618, 0x6186186186186186, 0x1861861861861861, 0x8618618618618618],
    [0x6000000000000000, 0, 0, 0],
]
SELFTEST_PACK = b"".join(bytes.fromhex(f[3]) for f in FIXED)
SELFTEST_PACK_SHA16 = "39d3fda16e4b75df"


# ----------------------------------------------------------------------------- pure Python kernels
_T5_DIGITS = [[(v // 3 ** i) % 3 - 1 for i in range(5)] if v < 243 else [0] * 5 for v in range(256)]
_LAST_W = {"reglut": None, "t5_i8": None}


def py_reglut(buf, x_rows, scale, m, k):
    _LAST_W["reglut"] = id(buf)
    rb = t5_row_bytes(k)
    mv = memoryview(buf).cast("B")
    ys = []
    for x in x_rows:
        xs = list(x) + [0.0] * (5 * rb - k)
        tables = []
        for j in range(rb):
            g = xs[5 * j:5 * j + 5]
            tables.append([sum(d * xv for d, xv in zip(_T5_DIGITS[v], g)) for v in range(256)])
        y = []
        for r in range(m):
            row = mv[r * rb:(r + 1) * rb]
            y.append(sum(tables[j][row[j]] for j in range(rb)) * scale[r])
        ys.append(y)
    return ys


def py_t5_i8(buf, x_rows, scale, m, k, drop_tail=False):
    _LAST_W["t5_i8"] = id(buf)
    rb = t5_row_bytes(k)
    mv = memoryview(buf).cast("B")
    ys = [[0.0] * m for _ in x_rows]
    kk = (k // 16) * 16 if drop_tail else k     # drop_tail = deliberate mutant bug
    for r in range(m):
        tmp = []
        for v in mv[r * rb:(r + 1) * rb]:
            tmp.extend(_T5_DIGITS[v])
        for b, x in enumerate(x_rows):
            ys[b][r] = sum(tmp[i] * x[i] for i in range(kk)) * scale[r]
    return ys


def py_ref_f64(buf, x_rows, scale, m, k):
    """Independent f64 reference: arithmetic base-3 decode, no tables."""
    rb = t5_row_bytes(k)
    mv = memoryview(buf).cast("B")
    out = []
    for x in x_rows:
        y = []
        for r in range(m):
            acc = 0.0
            for j in range(rb):
                v = mv[r * rb + j]
                for i in range(5):
                    if 5 * j + i < k:
                        acc += float(v % 3 - 1) * float(x[5 * j + i])
                    v //= 3
            y.append(acc * float(scale[r]))
        out.append(y)
    return out


# ----------------------------------------------------------------------------- embedded C
C_SRC = r"""
/* Adapted from JuniorCloud R&D kernel-lab src/kernels.c (2026-12-17, MIT, JuniorCloud LLC).
   reglut: RegLUT idea (arXiv 2612.08817, code MIT), own implementation, no code copied. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#define TID() omp_get_thread_num()
#define NTR() omp_get_num_threads()
#else
#define TID() 0
#define NTR() 1
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define HAVE512 1
#else
#define HAVE512 0
#endif
#define BMAX 256
#define RL_TG 128
#define RL_MR 4
#define RL_BB 4
static inline int NT(int t) { return t < 1 ? 1 : t; }
static uintptr_t g_last_w[3];
uintptr_t k_last_w(int which) { return g_last_w[which]; }
int k_simd512(void) { return HAVE512; }
int k_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}
static float LUT5[256][16] __attribute__((aligned(64)));
static int8_t LUT5I[256][8] __attribute__((aligned(64)));
void k_init(void) {
    for (int v = 0; v < 256; v++) {
        int x = v;
        for (int i = 0; i < 16; i++) LUT5[v][i] = 0.f;
        for (int i = 0; i < 8; i++) LUT5I[v][i] = 0;
        for (int i = 0; i < 5; i++) {
            int d = (v < 243) ? (x % 3) : 1;
            x /= 3;
            LUT5[v][i] = (float)(d - 1);
            LUT5I[v][i] = (int8_t)(d - 1);
        }
    }
}
static inline int rb_t5(int K) { return (K + 4) / 5; }
#if HAVE512
static inline __m512 ld16f(const float *p) { return _mm512_loadu_ps(p); }
static inline __m512 cvt16_i8(const int8_t *p) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)p)));
}
#endif

/* int8 baseline: int8 weights, fp32 activations, per-row scale */
void k_int8(const int8_t *W, const float *X, float *Y, const float *scale, int M, int K, int B, int nth) {
    g_last_w[2] = (uintptr_t)W;
#pragma omp parallel for schedule(static) num_threads(NT(nth))
    for (int m = 0; m < M; m++) {
        const int8_t *w = W + (size_t)m * K;
#if HAVE512
        __m512 acc[BMAX];
        for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 wf = cvt16_i8(w + k);
            for (int b = 0; b < B; b++) acc[b] = _mm512_fmadd_ps(wf, ld16f(X + (size_t)b * K + k), acc[b]);
        }
        for (int b = 0; b < B; b++) {
            float s = _mm512_reduce_add_ps(acc[b]);
            for (int kk = k; kk < K; kk++) s += (float)w[kk] * X[(size_t)b * K + kk];
            Y[(size_t)b * M + m] = s * scale[m];
        }
#else
        for (int b = 0; b < B; b++) {
            const float *x = X + (size_t)b * K; float s = 0.f;
            for (int k = 0; k < K; k++) s += (float)w[k] * x[k];
            Y[(size_t)b * M + m] = s * scale[m];
        }
#endif
    }
}

/* t5_i8: t5f row decoded into a transient per-thread int8 scratch row, then int8 x fp32 dot */
void k_t5_i8(const uint8_t *W, const float *X, float *Y, const float *scale, int M, int K, int B, int nth) {
    g_last_w[1] = (uintptr_t)W;
    int rb = rb_t5(K);
    size_t kp = (size_t)((rb * 5 + 64 + 63) / 64) * 64;
#pragma omp parallel num_threads(NT(nth))
    {
        int8_t *tmp = aligned_alloc(64, kp);
#pragma omp for schedule(static)
        for (int m = 0; m < M; m++) {
            const uint8_t *w = W + (size_t)m * rb;
            for (int j = 0; j < rb; j++) {
                const int8_t *e = LUT5I[w[j]]; int8_t *d = tmp + 5 * j;
                d[0] = e[0]; d[1] = e[1]; d[2] = e[2]; d[3] = e[3]; d[4] = e[4];
            }
#if HAVE512
            __m512 acc[BMAX];
            for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                __m512 wf = cvt16_i8(tmp + k);
                for (int b = 0; b < B; b++) acc[b] = _mm512_fmadd_ps(wf, ld16f(X + (size_t)b * K + k), acc[b]);
            }
            for (int b = 0; b < B; b++) {
                float s = _mm512_reduce_add_ps(acc[b]);
                for (int kk = k; kk < K; kk++) s += (float)tmp[kk] * X[(size_t)b * K + kk];
                Y[(size_t)b * M + m] = s * scale[m];
            }
#else
            for (int b = 0; b < B; b++) {
                const float *x = X + (size_t)b * K; float s = 0.f;
                for (int k = 0; k < K; k++) s += (float)tmp[k] * x[k];
                Y[(size_t)b * M + m] = s * scale[m];
            }
#endif
        }
        free(tmp);
    }
}

/* reglut: per activation row b and 5-input group j, T[j][v] = sum_i trit_i(v) x[5j+i]; output is
   sum_j T[j][W5[m,j]] (t5f byte = table index). Tables tiled RL_TG groups (L1-sized), shared. */
static void rl_build(float *T, const float *xp, int j, int K) {
    float xv[5];
    for (int i = 0; i < 5; i++) { int k = 5 * j + i; xv[i] = (k < K) ? xp[k] : 0.f; }
    for (int v = 0; v < 256; v++) {
        const float *l = LUT5[v];
        T[v] = l[0] * xv[0] + l[1] * xv[1] + l[2] * xv[2] + l[3] * xv[3] + l[4] * xv[4];
    }
}
size_t k_reglut_workspace(int B) { return (size_t)B * RL_TG * 256 * sizeof(float); }
void k_t5_reglut(const uint8_t *W, const float *X, float *Y, const float *scale, int M, int K, int B, int nth) {
    g_last_w[0] = (uintptr_t)W;
    int rb = rb_t5(K);
    float *Tall = aligned_alloc(64, k_reglut_workspace(B));
#if HAVE512
    static const int32_t GOFF[16] __attribute__((aligned(64))) = {
        0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840};
#endif
#pragma omp parallel num_threads(NT(nth))
    {
        for (int j0 = 0; j0 < rb; j0 += RL_TG) {
            int j1 = j0 + RL_TG < rb ? j0 + RL_TG : rb;
            int tg = j1 - j0;
#pragma omp for schedule(static)
            for (int bj = 0; bj < B * tg; bj++) {
                int b = bj / tg, jj = bj % tg;
                rl_build(Tall + (size_t)b * RL_TG * 256 + (size_t)jj * 256, X + (size_t)b * K, j0 + jj, K);
            }
            int tid = TID(), ntr = NTR();
            int m0 = (int)((int64_t)M * tid / ntr), m1 = (int)((int64_t)M * (tid + 1) / ntr);
            int m = m0;
#if HAVE512
            const __m512i goff = _mm512_load_si512((const void *)GOFF);
            for (; m + RL_MR <= m1; m += RL_MR) {
                const uint8_t *w0 = W + (size_t)m * rb + j0;
                for (int b0 = 0; b0 < B; b0 += RL_BB) {
                    int bb = B - b0 < RL_BB ? B - b0 : RL_BB;
                    __m512 acc[RL_MR][RL_BB];
                    for (int r = 0; r < RL_MR; r++)
                        for (int b = 0; b < RL_BB; b++) acc[r][b] = _mm512_setzero_ps();
                    int j = 0;
                    for (; j + 16 <= tg; j += 16)
                        for (int b = 0; b < bb; b++) {
                            const float *Tb = Tall + ((size_t)(b0 + b) * RL_TG + j) * 256;
                            for (int r = 0; r < RL_MR; r++) {
                                __m512i idx = _mm512_add_epi32(_mm512_cvtepu8_epi32(
                                    _mm_loadu_si128((const __m128i *)(w0 + (size_t)r * rb + j))), goff);
                                acc[r][b] = _mm512_add_ps(acc[r][b], _mm512_i32gather_ps(idx, Tb, 4));
                            }
                        }
                    for (int r = 0; r < RL_MR; r++)
                        for (int b = 0; b < bb; b++) {
                            const float *Tb = Tall + (size_t)(b0 + b) * RL_TG * 256;
                            float s = _mm512_reduce_add_ps(acc[r][b]);
                            const uint8_t *wr = w0 + (size_t)r * rb;
                            for (int jj = j; jj < tg; jj++) s += Tb[(size_t)jj * 256 + wr[jj]];
                            float *y = &Y[(size_t)(b0 + b) * M + m + r];
                            *y = (j0 == 0 ? 0.f : *y) + s;
                        }
                }
            }
#endif
            for (; m < m1; m++) {
                const uint8_t *wr = W + (size_t)m * rb + j0;
                for (int b = 0; b < B; b++) {
                    const float *Tb = Tall + (size_t)b * RL_TG * 256;
                    float s = 0.f;
                    for (int j = 0; j < tg; j++) s += Tb[(size_t)j * 256 + wr[j]];
                    float *y = &Y[(size_t)b * M + m];
                    *y = (j0 == 0 ? 0.f : *y) + s;
                }
            }
#pragma omp barrier
        }
#pragma omp for schedule(static)
        for (int bm = 0; bm < B * M; bm++) Y[bm] *= scale[bm % M];
    }
    free(Tall);
}

/* f64 references (scalar, arithmetic decode; independent of the LUTs) */
void k_ref_t5_f64(const uint8_t *W, const float *X, double *Y, const float *scale, int M, int K, int B) {
    int rb = rb_t5(K);
    for (int b = 0; b < B; b++)
        for (int m = 0; m < M; m++) {
            double acc = 0.0;
            const uint8_t *w = W + (size_t)m * rb;
            for (int j = 0; j < rb; j++) {
                int v = w[j];
                for (int i = 0; i < 5; i++) {
                    int k = 5 * j + i;
                    if (k < K) acc += (double)(v % 3 - 1) * (double)X[(size_t)b * K + k];
                    v /= 3;
                }
            }
            Y[(size_t)b * M + m] = acc * (double)scale[m];
        }
}
void k_ref_i8_f64(const int8_t *W, const float *X, double *Y, const float *scale, int M, int K, int B) {
    for (int b = 0; b < B; b++)
        for (int m = 0; m < M; m++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)W[(size_t)m * K + k] * (double)X[(size_t)b * K + k];
            Y[(size_t)b * M + m] = acc * (double)scale[m];
        }
}

/* seeded data: splitmix64 + Box-Muller */
static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
void k_gauss(float *out, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; i += 2) {
        double u1 = ((sm64(&s) >> 11) + 1.0) / 9007199254740993.0;
        double u2 = (sm64(&s) >> 11) / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1));
        out[i] = (float)(r * cos(6.283185307179586 * u2));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(6.283185307179586 * u2));
    }
}
/* absmean ternarize (same arithmetic as the Python reference) -> t5f bytes + per-row gamma */
void k_quant_t5(const float *Wf, uint8_t *T, float *scale, int M, int K) {
    int rb = rb_t5(K);
    for (int m = 0; m < M; m++) {
        const float *w = Wf + (size_t)m * K;
        double s = 0.0;
        for (int k = 0; k < K; k++) s += fabs((double)w[k]);
        double g = K ? s / K : 1.0;
        if (g == 0.0) g = 1.0;
        double gd = g > 1e-12 ? g : 1e-12;
        for (int j = 0; j < rb; j++) {
            int v = 0, p = 1;
            for (int i = 0; i < 5; i++) {
                int k = 5 * j + i, t = 0;
                if (k < K) { double q = rint((double)w[k] / gd); t = q > 1 ? 1 : (q < -1 ? -1 : (int)q); }
                v += (t + 1) * p; p *= 3;
            }
            T[(size_t)m * rb + j] = (uint8_t)v;
        }
        scale[m] = (float)g;
    }
}
void k_quant_i8(const float *Wf, int8_t *Q, float *scale, int M, int K) {
    for (int m = 0; m < M; m++) {
        const float *w = Wf + (size_t)m * K;
        float a = 0.f;
        for (int k = 0; k < K; k++) a = fabsf(w[k]) > a ? fabsf(w[k]) : a;
        float s = a > 0.f ? a / 127.f : 1.f;
        for (int k = 0; k < K; k++) {
            float q = rintf(w[k] / s);
            Q[(size_t)m * K + k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        }
        scale[m] = s;
    }
}
"""


class CBackend:
    """Compiles C_SRC with an existing cc/gcc into a private temp dir; None if impossible."""

    def __init__(self):
        self.lib = None
        self.info = "pure-python (no compiler)"
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
        if not cc:
            return
        tmp = tempfile.mkdtemp(prefix="t5f_reglut_")
        try:
            src = os.path.join(tmp, "k.c")
            so = os.path.join(tmp, "k.so")
            with open(src, "w") as f:
                f.write(C_SRC)
            for flags in (["-O3", "-march=native", "-fopenmp"], ["-O3", "-march=native"], ["-O2"]):
                r = subprocess.run([cc] + flags + ["-shared", "-fPIC", "-o", so, src, "-lm"],
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    try:
                        self.lib = ctypes.CDLL(so)
                        break
                    except OSError:
                        self.lib = None
            if self.lib is None:
                return
            ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()
            L = self.lib
            L.k_init()
            L.k_last_w.restype = ctypes.c_size_t
            L.k_reglut_workspace.restype = ctypes.c_size_t
            P = ctypes.c_void_p
            for fn in (L.k_int8, L.k_t5_i8, L.k_t5_reglut):
                fn.argtypes = [P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            for fn in (L.k_ref_t5_f64, L.k_ref_i8_f64):
                fn.argtypes = [P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            L.k_gauss.argtypes = [P, ctypes.c_size_t, ctypes.c_uint64]
            L.k_quant_t5.argtypes = [P, P, P, ctypes.c_int, ctypes.c_int]
            L.k_quant_i8.argtypes = [P, P, P, ctypes.c_int, ctypes.c_int]
            self.info = "%s %s | simd512=%d openmp=%d" % (
                os.path.basename(cc), ver[0] if ver else "?", L.k_simd512(), L.k_openmp())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)   # our own temp dir; .so stays mapped


def _addr(buf) -> int:
    return ctypes.addressof(buf)


class T5FMatrix:
    """Exactly one resident weight buffer (t5f) + per-row float32 scales; batch-aware matmul."""

    def __init__(self, m: int, k: int, t5buf, scale, backend=None):
        rb = t5_row_bytes(k)
        if len(t5buf) != m * rb:
            raise ValueError("t5f buffer size")
        self.m, self.k, self.rb = m, k, rb
        self.w = t5buf                       # the ONE resident weight buffer
        self.scale = scale
        self.be = backend if (backend is not None and backend.lib is not None) else None
        self.last_path = None
        self.seen = {}

    @classmethod
    def from_jtr1_rows(cls, frames, backend=None):
        rows, scales, k = [], [], None
        for fr in frames:
            g, t5, n = jtr1_to_t5(fr)
            if k is None:
                k = n
            elif n != k:
                raise ValueError("ragged rows")
            rows.append(t5)
            scales.append(g)
        m = len(rows)
        buf = (ctypes.c_uint8 * (m * t5_row_bytes(k))).from_buffer_copy(b"".join(rows))
        sc = (ctypes.c_float * m)(*scales)
        validate_t5_buffer(buf, m, k)
        return cls(m, k, buf, sc, backend)

    def path_for(self, b: int) -> str:
        return "reglut" if b <= REGLUT_MAX_B else "t5_i8"

    def matmul(self, x_rows, path=None):
        b = len(x_rows)
        path = path or self.path_for(b)
        self.last_path = path
        if self.be is None:
            fn = py_reglut if path == "reglut" else py_t5_i8
            y = fn(self.w, x_rows, self.scale, self.m, self.k)
            self.seen[path] = _LAST_W[path]
            assert self.seen[path] == id(self.w), "path read a different weight object"
            return y
        X = (ctypes.c_float * (b * self.k))(*[v for r in x_rows for v in r])
        Y = (ctypes.c_float * (b * self.m))()
        self.matmul_raw(X, Y, b, 1, path)
        return [list(Y[i * self.m:(i + 1) * self.m]) for i in range(b)]

    def matmul_raw(self, X, Y, b, nth, path=None):
        if b > BMAX:
            raise ValueError("B > %d" % BMAX)
        path = path or self.path_for(b)
        L = self.be.lib
        fn, which = (L.k_t5_reglut, 0) if path == "reglut" else (L.k_t5_i8, 1)
        fn(self.w, X, Y, self.scale, self.m, self.k, b, nth)
        self.seen[path] = L.k_last_w(which)
        return path

    def assert_single_resident(self):
        """Both paths must have read the same buffer, and it is the only weight-sized buffer held."""
        want = id(self.w) if self.be is None else _addr(self.w)
        assert set(self.seen) == {"reglut", "t5_i8"}, "both paths must have run: %r" % self.seen
        assert self.seen["reglut"] == self.seen["t5_i8"] == want, "second weight copy: %r" % self.seen
        big = [n for n, v in vars(self).items()
               if isinstance(v, (bytes, bytearray, ctypes.Array)) and len(v) >= self.m * self.rb
               and v is not self.w]
        assert not big, "extra resident weight-sized buffers: %r" % big
        return want


# ----------------------------------------------------------------------------- self-test
class Check:
    def __init__(self):
        self.ok = self.bad = 0

    def __call__(self, cond, label):
        print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
        if cond:
            self.ok += 1
        else:
            self.bad += 1
        return cond


def raises(fn, *a):
    try:
        fn(*a)
    except ValueError as e:
        return str(e)
    return None


def check_fixed_vectors(encoder_i2s, encoder_t5, verbose=False) -> list:
    """Returns the names of fixed vectors whose bytes do not match. Used on mutants too."""
    bad = []
    for name, trits, gamma, jhex, thex in FIXED:
        frame = MAGIC + struct.pack(">dI", gamma, len(trits)) + encoder_i2s(trits)
        if frame.hex() != jhex or encoder_t5(trits).hex() != thex:
            bad.append(name)
    return bad


def max_err(y, ref):
    return max((abs(a - b) for ry, rr in zip(y, ref) for a, b in zip(ry, rr)), default=0.0)


def selftest(backend) -> int:
    c = Check()
    print("JTR1 / I2_S fixed vectors")
    pack_sha = hashlib.sha256(SELFTEST_PACK).hexdigest()[:16]
    c(pack_sha == SELFTEST_PACK_SHA16, "SELFTEST_PACK %d bytes sha16 %s pinned" % (len(SELFTEST_PACK), pack_sha))
    for name, trits, gamma, jhex, thex in FIXED:
        fr = encode_jtr1(trits, gamma)
        d = decode_jtr1(fr)
        g2, t5, n2 = jtr1_to_t5(fr)
        c(fr.hex() == jhex and d["trits"] == trits and struct.pack(">d", d["gamma"]) == struct.pack(">d", gamma)
          and t5.hex() == thex and unpack_t5(t5, n2) == trits
          and encode_jtr1(unpack_t5(t5, n2), g2) == fr,
          "%s n=%d gamma=%r: JTR1 bytes, t5f bytes, JTR1->t5f->JTR1 round trip" % (name, len(trits), gamma))
    v2 = decode_jtr1(bytes.fromhex(FIXED[1][3]))
    c(i2s_block_words(v2["payload"]) == V2_BLOCK_WORDS, "v2 I2_S 128-trit blocks as 64-bit words (2 blocks, padded)")

    print("edge cases")
    for g in (0.0, -0.0, -1.0, float("nan"), float("inf")):
        c(raises(encode_jtr1, [1], g) is not None, "gamma %r rejected on encode" % g)
    zero_g = MAGIC + struct.pack(">dI", 0.0, 1) + b"\x40"
    c(raises(decode_jtr1, zero_g) is not None, "gamma 0 frame rejected on decode")
    c(raises(pack_t5, [2]) is not None and raises(pack_i2s, [2]) is not None, "trit 2 rejected")

    print("corrupted cases (each must be DETECTED)")
    good = bytes.fromhex(FIXED[1][3])
    c(raises(decode_jtr1, b"JTR2" + good[4:]) is not None, "bad magic JTR2 -> detected")
    c(raises(decode_jtr1, good[:-1]) is not None, "truncated payload -> detected")
    c(raises(decode_jtr1, good + b"\x00") is not None, "trailing byte -> detected")
    flip3 = bytearray(good); flip3[16] |= 0xC0                    # 10 -> 11: illegal code 3
    c(raises(decode_jtr1, bytes(flip3)) is not None, "bit flip to illegal code 3 -> detected")
    pad = bytearray(good); pad[-1] |= 0x01                          # padding bit set
    c(raises(decode_jtr1, bytes(pad)) is not None, "non-zero I2_S padding -> detected")
    flip_ok = bytearray(good); flip_ok[17] ^= 0x10                 # legal 1->0 code flip
    corrupted_pack = SELFTEST_PACK.replace(good, bytes(flip_ok))
    dec_ok = raises(decode_jtr1, bytes(flip_ok)) is None
    c(dec_ok and hashlib.sha256(corrupted_pack).hexdigest()[:16] != SELFTEST_PACK_SHA16,
      "legal-code bit flip parses but pinned pack sha16 -> detected (FAIL as expected)")
    c(raises(unpack_t5, bytes([243]), 5) is not None, "t5f byte 243 -> detected")

    def lsb_first_i2s(trits):                                     # REAL bug: R&D lab order, trit+1
        out = bytearray((len(trits) + 3) // 4)
        for i, t in enumerate(trits):
            out[i // 4] |= (t + 1) << (2 * (i % 4))
        return bytes(out)

    def msd_first_t5(trits):                                      # REAL bug: digit order swapped
        return bytes(int("".join(str(t + 1) for t in (list(trits[j:j + 5]) + [0] * 5)[:5]), 3)
                     for j in range(0, len(trits), 5))

    c(check_fixed_vectors(pack_i2s, pack_t5) == [], "reference encoders match all pinned vectors")
    bad1 = check_fixed_vectors(lsb_first_i2s, pack_t5)
    c(len(bad1) > 0, "mutant LSB-first/trit+1 I2_S packer -> FAILS fixed vectors %s" % bad1)
    bad2 = check_fixed_vectors(pack_i2s, msd_first_t5)
    c(len(bad2) > 0, "mutant MSD-first t5f packer -> FAILS fixed vectors %s" % bad2)

    print("dispatch numerics (M=37, K=131: K not a multiple of 5, 16 or 128)")
    rng = random.Random(20261217)
    M, K = 37, 131
    frames = [encode_jtr1([rng.choice((-1, 0, 1)) for _ in range(K)], rng.uniform(0.01, 0.2)) for _ in range(M)]
    frames[0] = encode_jtr1([-1] * K, 1e-30)
    frames[1] = encode_jtr1([1] * K, 0.5)
    frames[2] = encode_jtr1([0] * K, 0.5)
    mats = [("pure-python", T5FMatrix.from_jtr1_rows(frames, None))]
    if backend.lib is not None:
        mats.append(("C", T5FMatrix.from_jtr1_rows(frames, backend)))
    sc32 = [float(s) for s in mats[0][1].scale]
    for label, mat in mats:
        for b in (1, 2, 3, 4, 5, 8, 16):
            xs = [[rng.uniform(-1, 1) for _ in range(K)] for _ in range(b)]
            xs = [[struct.unpack("f", struct.pack("f", v))[0] for v in r] for r in xs]   # exact fp32
            ref = py_ref_f64(mat.w, xs, sc32, M, K)
            y = mat.matmul(xs)
            bound = max(1e-30, max(s * sum(abs(v) for v in r) for r in xs for s in sc32)) * 2e-6
            e = max_err(y, ref)
            want = "reglut" if b == 1 else "t5_i8"
            c(mat.last_path == want and e <= bound,
              "%s B=%d path=%s max|err|=%.2e (bound %.1e)" % (label, b, mat.last_path, e, bound))
        xs = [[rng.uniform(-1, 1) for _ in range(K)]]
        ya, yb = mat.matmul(xs, "reglut"), mat.matmul(xs, "t5_i8")
        c(max_err(ya, yb) < 1e-5, "%s forced reglut vs t5_i8 agree at B=1" % label)
        addr = mat.assert_single_resident()
        c(True, "%s both paths read ONE t5f buffer @0x%x (%d bytes), no second resident copy"
          % (label, addr, len(mat.w)))
    # mutant kernel bug: drop K%16 tail -> must FAIL numerics
    mat = mats[0][1]
    xs = [[rng.uniform(-1, 1) for _ in range(K)] for _ in range(4)]
    ref = py_ref_f64(mat.w, xs, sc32, M, K)
    em = max_err(py_t5_i8(mat.w, xs, mat.scale, M, K, drop_tail=True), ref)
    c(em > 1e-3, "mutant t5_i8 dropping K%%16 tail -> FAILS numerics (err %.3f)" % em)

    if backend.lib is not None:
        print("C helpers vs Python")
        L = backend.lib
        m2, k2 = 6, 133
        wf = (ctypes.c_float * (m2 * k2))()
        L.k_gauss(wf, m2 * k2, 7)
        t5 = (ctypes.c_uint8 * (m2 * t5_row_bytes(k2)))()
        s5 = (ctypes.c_float * m2)()
        L.k_quant_t5(wf, t5, s5, m2, k2)
        okp = True
        for r in range(m2):
            row = [float(v) for v in wf[r * k2:(r + 1) * k2]]
            g = sum(abs(v) for v in row) / k2 or 1.0
            tr = [max(-1, min(1, int(round(v / max(g, EPS))))) for v in row]
            fr = encode_jtr1(tr, g)
            _, pt5, _ = jtr1_to_t5(fr)
            okp &= pt5 == bytes(t5[r * t5_row_bytes(k2):(r + 1) * t5_row_bytes(k2)]) and abs(s5[r] - g) <= g * 1e-7
        c(okp, "C absmean->t5f bytes == Python absmean->JTR1->t5f bytes (6x133)")
        xs = [[float(v) for v in wf[:k2]]]
        X = (ctypes.c_float * k2)(*xs[0])
        R = (ctypes.c_double * m2)()
        L.k_ref_t5_f64(t5, X, R, s5, m2, k2, 1)
        pr = py_ref_f64(t5, xs, [float(v) for v in s5], m2, k2)[0]
        c(max(abs(a - b) for a, b in zip(R, pr)) <= 1e-12, "C f64 reference == Python f64 reference")

    print("selftest: %s (%d pass, %d fail)" % ("PASS" if c.bad == 0 else "FAIL", c.ok, c.bad))
    return 0 if c.bad == 0 else 1


# ----------------------------------------------------------------------------- bench
def bench(backend, m, k, threads, reps, batches=(1, 4, 8, 16)):
    L = backend.lib
    print("backend: %s" % backend.info)
    print("shape %dx%d, threads=%d, reps=%d (median after 1 warm-up), seed 20261217" % (m, k, threads, reps))
    rb = t5_row_bytes(k)
    wf = (ctypes.c_float * (m * k))()
    L.k_gauss(wf, m * k, 20261217)
    t5 = (ctypes.c_uint8 * (m * rb))()
    s5 = (ctypes.c_float * m)()
    L.k_quant_t5(wf, t5, s5, m, k)
    q8 = (ctypes.c_int8 * (m * k))()
    s8 = (ctypes.c_float * m)()
    L.k_quant_i8(wf, q8, s8, m, k)
    del wf                                            # source floats freed; not a resident copy
    mat = T5FMatrix(m, k, t5, s5, backend)
    del t5
    bytes_t5 = m * rb + 4 * m
    bytes_i8 = m * k + 4 * m
    rows = []
    for b in batches:
        X = (ctypes.c_float * (b * k))()
        L.k_gauss(X, b * k, 1000 + b)
        Y = (ctypes.c_float * (b * m))()
        R = (ctypes.c_double * (b * m))()
        res = {}
        for name in ("int8", "reglut", "t5_i8"):
            if name == "int8":
                call = lambda: L.k_int8(q8, X, Y, s8, m, k, b, threads)
            else:
                call = (lambda nm: (lambda: mat.matmul_raw(X, Y, b, threads, nm)))(name)
            call()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                call()
                ts.append(time.perf_counter() - t0)
            if name == "int8":
                L.k_ref_i8_f64(q8, X, R, s8, m, k, b)
            else:
                L.k_ref_t5_f64(mat.w, X, R, s5, m, k, b)
            err = max(abs(Y[i] - R[i]) for i in range(b * m))
            res[name] = (statistics.median(ts) * 1e3, err)
        chosen = mat.path_for(b)
        mat.matmul_raw(X, Y, b, threads)
        rows.append((b, chosen, res))
    addr = mat.assert_single_resident()
    ws = lambda b: L.k_reglut_workspace(b)
    print("one t5f buffer @0x%x read by both paths: OK" % addr)
    print("| B | dispatch | int8 ms | reglut ms (x int8) | t5_i8 ms (x int8) | dispatched x int8 "
          "| max|err| int8 / reglut / t5_i8 | weight bytes t5f vs int8 | reglut tables |")
    print("|---|---|---|---|---|---|---|---|---|")
    for b, chosen, r in rows:
        i8 = r["int8"][0]
        print("| %d | %s | %.3f | %.3f (%.2fx) | %.3f (%.2fx) | %.2fx | %.1e / %.1e / %.1e | %d vs %d (%.2fx smaller) | %d |" % (
            b, chosen, i8, r["reglut"][0], i8 / r["reglut"][0], r["t5_i8"][0], i8 / r["t5_i8"][0],
            i8 / r[chosen][0], r["int8"][1], r["reglut"][1], r["t5_i8"][1], bytes_t5, bytes_i8,
            bytes_i8 / bytes_t5, ws(b)))
    return rows


def bench_pure(m=64, k=131, reps=3):
    print("backend: pure-python fallback, shape %dx%d (speeds are not representative)" % (m, k))
    rng = random.Random(20261217)
    frames = [encode_jtr1([rng.choice((-1, 0, 1)) for _ in range(k)], rng.uniform(0.01, 0.2)) for _ in range(m)]
    mat = T5FMatrix.from_jtr1_rows(frames, None)
    for b in (1, 4, 8, 16):
        xs = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(b)]
        t = {}
        for p in ("reglut", "t5_i8"):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter(); mat.matmul(xs, p); ts.append(time.perf_counter() - t0)
            t[p] = statistics.median(ts) * 1e3
        print("B=%d dispatch=%s reglut %.1f ms t5_i8 %.1f ms" % (b, mat.path_for(b), t["reglut"], t["t5_i8"]))
    mat.assert_single_resident()


def main(argv):
    pure = "--pure" in argv
    backend = CBackend() if not pure else type("NB", (), {"lib": None, "info": "pure-python (--pure)"})()
    if "--selftest" in argv or len(argv) == 0:
        print("t5f reglut/I2_S dispatch selftest | backend: %s" % backend.info)
        rc = selftest(backend)
        if rc:
            return rc
    if "--bench" in argv:
        shape = "2048x2048"
        threads, reps = 1, 9
        for i, a in enumerate(argv):
            if a == "--shape":
                shape = argv[i + 1]
            elif a == "--threads":
                threads = int(argv[i + 1])
            elif a == "--reps":
                reps = int(argv[i + 1])
        if backend.lib is None:
            bench_pure()
        else:
            m, k = (int(v) for v in shape.lower().split("x"))
            bench(backend, m, k, threads, reps)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
