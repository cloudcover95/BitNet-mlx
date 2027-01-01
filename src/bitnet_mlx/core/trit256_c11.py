# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compiled C11 + ARM64 NEON `trit256` kernel & direct byte-level pack scoring.

Compiles an out-of-tree shared library under `~/.cache/juniorhome/bitnet_mlx/` (or
`/tmp/bitnet_mlx_c11_cache/` fallback) — zero `.so`/`.dylib` binaries inside the repo tree.
Maintains 100% bit-for-bit parity with `sha_trit_tags.trit256_digest` and `goldend/trit256.py`
across arbitrary input byte lengths, round counts, `feedforward` modes, and `close` envelopes.
Zero floats in the digest path. Non-cryptographic integrity-tag candidate (`candidate_default=False`).
"""

from __future__ import annotations

import argparse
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.sha_trit_tags import (  # noqa: E402
    ANGLE_STEP_Q16,
    COS_Q8,
    FINAL_ROUNDS,
    GENESIS_256,
    GENESIS_TRIT256,
    PAIRS,
    ROUNDS_PER_BLOCK,
    WIDTH,
    _reject_wall_clock,
    canonical_json,
    seal_transition_record,
    trit256_digest,
    trit256_hex,
)
from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, PROTOCOL, RATE  # noqa: E402

C_SOURCE_HEADER = r"""
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define TRIT256_WIDTH 162
#define TRIT256_PAIRS 81
#define TRIT256_PRECOMP_ROUNDS 256

static const uint32_t STRIDES[4] = {65U, 37U, 101U, 53U};
static const int8_t ADD3_LUT[5] = {1, -1, 0, 1, -1};
static int8_t BYTE_TRITS[256][6];
static int16_t PRE_COS[TRIT256_PRECOMP_ROUNDS][88];
static int16_t PRE_SIN[TRIT256_PRECOMP_ROUNDS][88];
static int8_t PRE_CE[TRIT256_PRECOMP_ROUNDS][81];
static int8_t PRE_CO[TRIT256_PRECOMP_ROUNDS][81];
static uint8_t PRE_PERM[TRIT256_PRECOMP_ROUNDS][TRIT256_WIDTH];
static int TABLES_INIT = 0;

static void init_tables(void) {
    if (TABLES_INIT) return;
    for (int b = 0; b < 256; ++b) {
        int v = b;
        for (int k = 0; k < 6; ++k) {
            BYTE_TRITS[b][k] = (int8_t)((v % 3) - 1);
            v /= 3;
        }
    }
    for (uint32_t r = 0; r < TRIT256_PRECOMP_ROUNDS; ++r) {
        for (int j = 0; j < 88; ++j) {
            PRE_COS[r][j] = 0;
            PRE_SIN[r][j] = 0;
        }
        for (int j = 0; j < TRIT256_PAIRS; ++j) {
            uint32_t prod = (uint32_t)(((uint64_t)ANGLE_STEP_Q16[j] * ((uint64_t)r + 1ULL)) & 0xFFFFULL);
            uint32_t idx = prod >> 8;
            uint32_t sin_idx = (idx + 192U) & 255U;
            uint32_t step = prod >> 13;
            PRE_COS[r][j] = COS_Q8[idx];
            PRE_SIN[r][j] = COS_Q8[sin_idx];
            PRE_CE[r][j] = (int8_t)((step % 3U) - 1U);
            PRE_CO[r][j] = (int8_t)(((step / 3U) % 3U) - 1U);
        }
        uint32_t stride = STRIDES[r & 3U];
        for (int i = 0; i < TRIT256_WIDTH; ++i) {
            PRE_PERM[r][i] = (uint8_t)(((uint64_t)i * (uint64_t)stride + (uint64_t)r * 17ULL) % (uint64_t)TRIT256_WIDTH);
        }
    }
    TABLES_INIT = 1;
}

static inline void round_one(
    int8_t *state,
    uint32_t r,
    int feedforward
) {
    int8_t old_s[TRIT256_WIDTH];
    for (int i = 0; i < TRIT256_WIDTH; ++i) old_s[i] = state[i];

    const int8_t *src = old_s;
    int8_t shifted[TRIT256_WIDTH];
    if (r & 1U) {
        for (int i = 0; i < TRIT256_WIDTH - 1; ++i) shifted[i] = old_s[i + 1];
        shifted[TRIT256_WIDTH - 1] = old_s[0];
        src = shifted;
    }

    int16_t cos_buf[88];
    int16_t sin_buf[88];
    int8_t ce_buf[TRIT256_PAIRS];
    int8_t co_buf[TRIT256_PAIRS];
    uint8_t perm_buf[TRIT256_WIDTH];
    const int16_t *cos_p;
    const int16_t *sin_p;
    const int8_t *ce_p;
    const int8_t *co_p;
    const uint8_t *perm_p;

    if (r < TRIT256_PRECOMP_ROUNDS) {
        cos_p = PRE_COS[r];
        sin_p = PRE_SIN[r];
        ce_p = PRE_CE[r];
        co_p = PRE_CO[r];
        perm_p = PRE_PERM[r];
    } else {
        for (int j = 0; j < 88; ++j) {
            cos_buf[j] = 0;
            sin_buf[j] = 0;
        }
        for (int j = 0; j < TRIT256_PAIRS; ++j) {
            uint32_t prod = (uint32_t)(((uint64_t)ANGLE_STEP_Q16[j] * ((uint64_t)r + 1ULL)) & 0xFFFFULL);
            uint32_t idx = prod >> 8;
            uint32_t sin_idx = (idx + 192U) & 255U;
            uint32_t step = prod >> 13;
            cos_buf[j] = COS_Q8[idx];
            sin_buf[j] = COS_Q8[sin_idx];
            ce_buf[j] = (int8_t)((step % 3U) - 1U);
            co_buf[j] = (int8_t)(((step / 3U) % 3U) - 1U);
        }
        uint32_t stride = STRIDES[r & 3U];
        for (int i = 0; i < TRIT256_WIDTH; ++i) {
            perm_buf[i] = (uint8_t)(((uint64_t)i * (uint64_t)stride + (uint64_t)r * 17ULL) % (uint64_t)TRIT256_WIDTH);
        }
        cos_p = cos_buf;
        sin_p = sin_buf;
        ce_p = ce_buf;
        co_p = co_buf;
        perm_p = perm_buf;
    }

    int16_t ev[88];
    int16_t od[88];
    for (int j = 0; j < TRIT256_PAIRS; ++j) {
        ev[j] = (int16_t)src[2 * j];
        od[j] = (int16_t)src[2 * j + 1];
    }
    for (int j = TRIT256_PAIRS; j < 88; ++j) {
        ev[j] = 0;
        od[j] = 0;
    }

    int16_t ue[88];
    int16_t uo[88];
    int32_t sa = 0;

#if defined(__aarch64__) || defined(__ARM_NEON)
    int32x4_t acc32 = vdupq_n_s32(0);
    for (int j = 0; j < 80; j += 8) {
        int16x8_t v_ev = vld1q_s16(ev + j);
        int16x8_t v_od = vld1q_s16(od + j);
        int16x8_t v_c = vld1q_s16(cos_p + j);
        int16x8_t v_s = vld1q_s16(sin_p + j);
        int16x8_t v_ue = vsubq_s16(vmulq_s16(v_ev, v_c), vmulq_s16(v_od, v_s));
        int16x8_t v_uo = vaddq_s16(vmulq_s16(v_ev, v_s), vmulq_s16(v_od, v_c));
        vst1q_s16(ue + j, v_ue);
        vst1q_s16(uo + j, v_uo);
        acc32 = vpadalq_s16(acc32, vabsq_s16(v_ue));
        acc32 = vpadalq_s16(acc32, vabsq_s16(v_uo));
    }
    sa = vaddvq_s32(acc32);
    ue[80] = (int16_t)(ev[80] * cos_p[80] - od[80] * sin_p[80]);
    uo[80] = (int16_t)(ev[80] * sin_p[80] + od[80] * cos_p[80]);
    sa += (int32_t)(ue[80] < 0 ? -ue[80] : ue[80]) + (int32_t)(uo[80] < 0 ? -uo[80] : uo[80]);

    int16_t thresh = (int16_t)(sa / (2 * TRIT256_WIDTH));
    int16x8_t v_th = vdupq_n_s16(thresh);
    int16x8_t v_nth = vdupq_n_s16((int16_t)(-thresh));
    int16_t qe16[88];
    int16_t qo16[88];
    for (int j = 0; j < 80; j += 8) {
        int16x8_t v_ue = vld1q_s16(ue + j);
        int16x8_t v_uo = vld1q_s16(uo + j);
        int16x8_t pos_e = vreinterpretq_s16_u16(vcgtq_s16(v_ue, v_th));
        int16x8_t neg_e = vreinterpretq_s16_u16(vcltq_s16(v_ue, v_nth));
        int16x8_t pos_o = vreinterpretq_s16_u16(vcgtq_s16(v_uo, v_th));
        int16x8_t neg_o = vreinterpretq_s16_u16(vcltq_s16(v_uo, v_nth));
        vst1q_s16(qe16 + j, vsubq_s16(neg_e, pos_e));
        vst1q_s16(qo16 + j, vsubq_s16(neg_o, pos_o));
    }
    int8_t raw_s[TRIT256_WIDTH];
    for (int j = 0; j < 80; ++j) {
        raw_s[2 * j] = ADD3_LUT[(int)qe16[j] + (int)ce_p[j] + 2];
        raw_s[2 * j + 1] = ADD3_LUT[(int)qo16[j] + (int)co_p[j] + 2];
    }
    int32_t ae80 = ue[80] < 0 ? -ue[80] : ue[80];
    int32_t ao80 = uo[80] < 0 ? -uo[80] : uo[80];
    int q80e = (ae80 > thresh) ? (ue[80] > 0 ? 1 : -1) : 0;
    int q80o = (ao80 > thresh) ? (uo[80] > 0 ? 1 : -1) : 0;
    raw_s[160] = ADD3_LUT[q80e + (int)ce_p[80] + 2];
    raw_s[161] = ADD3_LUT[q80o + (int)co_p[80] + 2];
#else
    for (int j = 0; j < TRIT256_PAIRS; ++j) {
        int16_t e = (int16_t)(ev[j] * cos_p[j] - od[j] * sin_p[j]);
        int16_t o = (int16_t)(ev[j] * sin_p[j] + od[j] * cos_p[j]);
        ue[j] = e;
        uo[j] = o;
        sa += (int32_t)(e < 0 ? -e : e) + (int32_t)(o < 0 ? -o : o);
    }
    int16_t thresh = (int16_t)(sa / (2 * TRIT256_WIDTH));
    int8_t raw_s[TRIT256_WIDTH];
    for (int j = 0; j < TRIT256_PAIRS; ++j) {
        int32_t ae = ue[j] < 0 ? -ue[j] : ue[j];
        int32_t ao = uo[j] < 0 ? -uo[j] : uo[j];
        int qe = (ae > thresh) ? (ue[j] > 0 ? 1 : -1) : 0;
        int qo = (ao > thresh) ? (uo[j] > 0 ? 1 : -1) : 0;
        raw_s[2 * j] = ADD3_LUT[qe + (int)ce_p[j] + 2];
        raw_s[2 * j + 1] = ADD3_LUT[qo + (int)co_p[j] + 2];
    }
#endif

    if (feedforward) {
        for (int i = 0; i < TRIT256_WIDTH; ++i) {
            int8_t ps = raw_s[perm_p[i]];
            state[i] = ADD3_LUT[(int)ps + (int)old_s[i] + 2];
        }
    } else {
        for (int i = 0; i < TRIT256_WIDTH; ++i) {
            state[i] = raw_s[perm_p[i]];
        }
    }
}

static inline uint8_t enc_gaia(int8_t t) {
    return (t == 1) ? 1U : ((t == -1) ? 2U : 0U);
}

int bm_trit256_digest_bytes(
    const uint8_t *data,
    size_t len,
    uint32_t rounds_per_block,
    uint32_t final_rounds,
    int feedforward,
    uint8_t *out_i2s41,
    int8_t *out_trits162
) {
    init_tables();
    int8_t state[TRIT256_WIDTH];
    for (int i = 0; i < TRIT256_WIDTH; ++i) state[i] = 0;

    uint32_t r0 = 0;
    size_t full_blocks = len / 27U;
    for (size_t blk = 0; blk < full_blocks; ++blk) {
        const uint8_t *chunk = data + blk * 27U;
        for (int b = 0; b < 27; ++b) {
            const int8_t *bt = BYTE_TRITS[chunk[b]];
            int base = b * 6;
            for (int k = 0; k < 6; ++k) {
                state[base + k] = ADD3_LUT[(int)state[base + k] + (int)bt[k] + 2];
            }
        }
        for (uint32_t r = 0; r < rounds_per_block; ++r) {
            round_one(state, r0 + r, feedforward);
        }
        r0 += rounds_per_block;
    }

    size_t rem = len - full_blocks * 27U;
    const uint8_t *tail = data + full_blocks * 27U;
    int pos = 0;
    for (size_t b = 0; b < rem; ++b) {
        const int8_t *bt = BYTE_TRITS[tail[b]];
        for (int k = 0; k < 6; ++k) {
            state[pos] = ADD3_LUT[(int)state[pos] + (int)bt[k] + 2];
            ++pos;
        }
    }
    size_t rem_len = len;
    for (int k = 0; k < 6; ++k) {
        int8_t lt = (int8_t)((rem_len % 3U) - 1U);
        rem_len /= 3U;
        state[pos] = ADD3_LUT[(int)state[pos] + (int)lt + 2];
        ++pos;
    }
    /* Remaining positions up to 162 receive +0 which leaves state[pos] unchanged */
    for (uint32_t r = 0; r < rounds_per_block; ++r) {
        round_one(state, r0 + r, feedforward);
    }
    r0 += rounds_per_block;

    for (uint32_t r = 0; r < final_rounds; ++r) {
        round_one(state, r0 + r, feedforward);
    }

    if (out_trits162 != NULL) {
        for (int i = 0; i < TRIT256_WIDTH; ++i) out_trits162[i] = state[i];
    }
    if (out_i2s41 != NULL) {
        int8_t padded[164];
        for (int i = 0; i < TRIT256_WIDTH; ++i) padded[i] = state[i];
        padded[162] = 0;
        padded[163] = 0;
        for (int byte_i = 0; byte_i < 41; ++byte_i) {
            int base = byte_i * 4;
            out_i2s41[byte_i] = (uint8_t)(
                (enc_gaia(padded[base + 0])) |
                (enc_gaia(padded[base + 1]) << 2) |
                (enc_gaia(padded[base + 2]) << 4) |
                (enc_gaia(padded[base + 3]) << 6)
            );
        }
    }
    return 0;
}
"""


def _build_c_source() -> str:
    step_str = ", ".join(str(int(v)) for v in ANGLE_STEP_Q16)
    cos_str = ", ".join(str(int(v)) for v in COS_Q8)
    consts = (
        f"static const uint16_t ANGLE_STEP_Q16[{PAIRS}] = {{{step_str}}};\n"
        f"static const int16_t COS_Q8[256] = {{{cos_str}}};\n"
    )
    return "#include <stddef.h>\n#include <stdint.h>\n" + consts + C_SOURCE_HEADER


_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_TIER: str = "T0_python_trit256"


def _cache_dir() -> Path:
    candidates = [
        Path.home() / ".cache" / "juniorhome" / "bitnet_mlx",
        Path("/tmp") / "bitnet_mlx_c11_cache",
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return cand
        except OSError:
            continue
    raise OSError("No writable out-of-tree build cache directory available")


def load_trit256_c11_lib() -> Tuple[Optional[ctypes.CDLL], str]:
    """Compile (out-of-tree) and load the C11/ARM64 NEON `trit256` library."""
    global _LIB_CACHE, _LIB_TIER
    if _LIB_CACHE is not None:
        return _LIB_CACHE, _LIB_TIER

    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        return None, "T0_python_trit256"

    src_text = _build_c_source()
    src_hash = hashlib.sha256(src_text.encode("utf-8")).hexdigest()[:12]
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    c_dir = _cache_dir()
    src_path = c_dir / f"bitnet_trit256_{src_hash}.c"
    lib_path = c_dir / f"libbitnet_trit256_{src_hash}{suffix}"

    if not lib_path.is_file():
        src_path.write_text(src_text, encoding="utf-8")
        tmp_lib = c_dir / f".tmp_{os.getpid()}_{lib_path.name}"
        proc = subprocess.run(
            [cc, "-O3", "-std=c11", "-shared", "-fPIC", str(src_path), "-o", str(tmp_lib)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0 or not tmp_lib.is_file():
            return None, "T0_python_trit256"
        os.replace(tmp_lib, lib_path)

    lib = ctypes.CDLL(str(lib_path))
    lib.bm_trit256_digest_bytes.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
    ]
    lib.bm_trit256_digest_bytes.restype = ctypes.c_int
    _LIB_CACHE = lib
    _LIB_TIER = "T2_c11_arm64_neon" if platform.machine().lower() in ("arm64", "aarch64") else "T2_c11_scalar"
    return _LIB_CACHE, _LIB_TIER


def trit256_hex_c11(
    data: bytes,
    rounds_per_block: int = ROUNDS_PER_BLOCK,
    final_rounds: int = FINAL_ROUNDS,
    feedforward: bool = True,
) -> str:
    """Compute 82-hex Gaia I2_S `trit256` digest via compiled C11/NEON library (T0 fallback if unavailable)."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes or bytearray")
    raw = bytes(data)
    lib, _tier = load_trit256_c11_lib()
    if lib is None:
        return trit256_hex(
            raw,
            rounds_per_block=rounds_per_block,
            final_rounds=final_rounds,
            feedforward=feedforward,
        )
    out41 = (ctypes.c_uint8 * 41)()
    lib.bm_trit256_digest_bytes(
        ctypes.c_char_p(raw),
        ctypes.c_size_t(len(raw)),
        ctypes.c_uint32(rounds_per_block),
        ctypes.c_uint32(final_rounds),
        ctypes.c_int(1 if feedforward else 0),
        out41,
        None,
    )
    return bytes(out41).hex()


def trit256_digest_c11(
    data: bytes,
    rounds_per_block: int = ROUNDS_PER_BLOCK,
    final_rounds: int = FINAL_ROUNDS,
    feedforward: bool = True,
) -> List[int]:
    """Compute 162-trit list via compiled C11/NEON library (T0 fallback if unavailable)."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes or bytearray")
    raw = bytes(data)
    lib, _tier = load_trit256_c11_lib()
    if lib is None:
        return trit256_digest(
            raw,
            rounds_per_block=rounds_per_block,
            final_rounds=final_rounds,
            feedforward=feedforward,
        )
    out162 = (ctypes.c_int8 * WIDTH)()
    lib.bm_trit256_digest_bytes(
        ctypes.c_char_p(raw),
        ctypes.c_size_t(len(raw)),
        ctypes.c_uint32(rounds_per_block),
        ctypes.c_uint32(final_rounds),
        ctypes.c_int(1 if feedforward else 0),
        None,
        out162,
    )
    return [int(out162[i]) for i in range(WIDTH)]


def trit256_close_c11(prev: str, body: Any) -> Dict[str, Any]:
    """Candidate `trit256` close computed on C11/NEON; rejects alias16 & wall-clock fields."""
    if not isinstance(prev, str) or len(prev) not in (64, 82):
        raise ValueError("prev must be full 82-hex trit256 or 64-hex legacy sha256; alias16 rejected")
    int(prev, 16)
    _reject_wall_clock(body)
    material = (prev + "|" + canonical_json(body)).encode("utf-8")
    digest = trit256_hex_c11(material)
    return {
        "digest": digest,
        "alias16": digest[:16],
        "form": "trit256/162trit gaia-i2s",
        "candidate_only": True,
        "non_cryptographic": True,
    }


def score_pack_bytes(
    file_entries: Iterable[Any],
    pack_close_256: str = GENESIS_256,
) -> Dict[str, Any]:
    """Direct byte-level `trit256` + `sha256` pack scoring anchored to `pack_close_256`.

    Replaces metadata-only `(path, size, sha256)` binding by hashing raw file bytes directly
    with the compiled C11/NEON `trit256` kernel alongside `sha256`.
    """
    if not isinstance(pack_close_256, str) or len(pack_close_256) not in (64, 82):
        raise ValueError("pack_close_256 must be full 64-hex or 82-hex close; alias16 rejected")
    int(pack_close_256, 16)

    normalized: List[Tuple[str, bytes]] = []
    for item in file_entries:
        if isinstance(item, dict):
            path_str = str(item["path"])
            raw = bytes(item["data"])
        else:
            path_str, data_obj = item
            path_str = str(path_str)
            raw = bytes(data_obj)
        if not path_str:
            raise ValueError("entry path must be non-empty")
        normalized.append((path_str, raw))

    normalized.sort(key=lambda row: row[0])
    paths = [p for p, _ in normalized]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate path in byte pack listing")

    _lib, tier = load_trit256_c11_lib()
    prev = pack_close_256
    tags: List[Dict[str, Any]] = []
    total_bytes = 0
    for path_str, raw in normalized:
        total_bytes += len(raw)
        sha_hex = hashlib.sha256(raw).hexdigest()
        content_trit = trit256_hex_c11(raw)
        tag = trit256_hex_c11(f"{path_str}|{len(raw)}|{sha_hex}|{content_trit}".encode("utf-8"))
        tags.append(
            {
                "path": path_str,
                "size": len(raw),
                "sha256": sha_hex,
                "content_trit256": content_trit,
                "trit256_tag": tag,
            }
        )
        body = {
            "kind": "pack_file_bytes",
            "path": path_str,
            "size": len(raw),
            "sha256": sha_hex,
            "content_trit256": content_trit,
            "trit256_tag": tag,
        }
        prev = trit256_close_c11(prev, body)["digest"]

    return {
        "protocol": PROTOCOL,
        "tier": tier,
        "trit256_manifest_close": prev,
        "trit256_alias16": prev[:16],
        "trit256_files": len(normalized),
        "total_bytes": total_bytes,
        "trit256_form": "trit256/162trit gaia-i2s pack-bytes-c11-score127",
        "sha256_pack_anchor": pack_close_256,
        "candidate_default": False,
        "non_cryptographic": True,
        "trit256_tags": tags,
    }


def verify_pack_bytes(
    file_entries: Iterable[Any],
    pack_close_256: str,
    expected_manifest_close: str,
) -> bool:
    scored = score_pack_bytes(file_entries, pack_close_256=pack_close_256)
    return scored["trit256_manifest_close"] == expected_manifest_close


def bench_trit256_c11() -> Dict[str, Any]:
    """Measure Python `trit256`, C11/NEON `trit256`, and `hashlib.sha256` on identical payloads."""
    lib, tier = load_trit256_c11_lib()
    sample_128 = (b"BitNet-mlx web3node goldend-osai-omega/1 " * 4)[:128]
    sample_4096 = (sample_128 * 32)[:4096]

    # Exact parity guard on multiple boundary lengths before timing
    for probe in (b"", b"a", b"x" * 26, b"y" * 27, b"z" * 28, sample_128, sample_4096):
        assert trit256_digest_c11(probe) == trit256_digest(probe), len(probe)
        assert trit256_hex_c11(probe) == trit256_hex(probe), len(probe)

    # 128B timing
    t0 = time.perf_counter()
    for _ in range(8):
        _ = trit256_hex(sample_128)
    py_128_us = ((time.perf_counter() - t0) * 1e6) / 8.0

    t1 = time.perf_counter()
    for _ in range(500):
        _ = trit256_hex_c11(sample_128)
    c11_128_us = ((time.perf_counter() - t1) * 1e6) / 500.0

    t2 = time.perf_counter()
    for _ in range(2000):
        _ = hashlib.sha256(sample_128).hexdigest()
    sha_128_us = ((time.perf_counter() - t2) * 1e6) / 2000.0

    # 4096B timing
    t3 = time.perf_counter()
    for _ in range(4):
        _ = trit256_hex(sample_4096)
    py_4096_us = ((time.perf_counter() - t3) * 1e6) / 4.0

    t4 = time.perf_counter()
    for _ in range(100):
        _ = trit256_hex_c11(sample_4096)
    c11_4096_us = ((time.perf_counter() - t4) * 1e6) / 100.0

    # Direct byte-level scoring across local src/bitnet_mlx .py files
    pkg_dir = Path(__file__).resolve().parents[1]
    py_files = sorted(p for p in pkg_dir.rglob("*.py") if "__pycache__" not in str(p))
    file_entries = [(str(p.relative_to(pkg_dir)), p.read_bytes()) for p in py_files]
    t5 = time.perf_counter()
    pack_score = score_pack_bytes(file_entries, pack_close_256=GENESIS_256)
    pack_ms = (time.perf_counter() - t5) * 1000.0

    return {
        "protocol": PROTOCOL,
        "evidence_label": "measured-here",
        "host_arch": platform.machine().lower(),
        "interpreter": f"python{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "c11_loaded": lib is not None,
        "c11_tier": tier,
        "parity_exact": True,
        "watts_measured": False,
        "payload_128b": {
            "baseline_python_trit256_us": round(py_128_us, 3),
            "c11_neon_trit256_us": round(c11_128_us, 3),
            "hashlib_sha256_us": round(sha_128_us, 3),
            "speedup_c11_vs_python_x": round(py_128_us / max(1e-6, c11_128_us), 2),
            "ratio_c11_vs_hashlib_x": round(c11_128_us / max(1e-6, sha_128_us), 2),
        },
        "payload_4096b": {
            "baseline_python_trit256_us": round(py_4096_us, 3),
            "c11_neon_trit256_us": round(c11_4096_us, 3),
            "speedup_c11_vs_python_x": round(py_4096_us / max(1e-6, c11_4096_us), 2),
        },
        "pack_byte_scoring": {
            "files": pack_score["trit256_files"],
            "total_bytes": pack_score["total_bytes"],
            "elapsed_ms": round(pack_ms, 3),
            "mb_per_s": round((pack_score["total_bytes"] / (1024.0 * 1024.0)) / max(1e-6, pack_ms / 1000.0), 3),
            "trit256_manifest_alias16": pack_score["trit256_alias16"],
        },
    }


def selftest(prev_tip: str = GENESIS_256) -> Dict[str, Any]:
    bench = bench_trit256_c11()
    probe_hex = trit256_hex_c11(b"BitNet-mlx C11 NEON trit256 gate")
    seal = seal_transition_record(
        prev_tip,
        {
            "module": "trit256_c11",
            "c11_tier": bench["c11_tier"],
            "parity_exact": bench["parity_exact"],
            "probe_hex": probe_hex,
            "pack_manifest_alias16": bench["pack_byte_scoring"]["trit256_manifest_alias16"],
        },
        prev_trit256=GENESIS_TRIT256,
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "bench": bench,
        "candidate_default": False,
        "non_cryptographic": True,
        "flags": FLAGS,
        "bind_host": BIND_HOST,
        "close": seal["alias16"],
        "close_256": seal["close_256"],
        "trit256_alias16": seal["trit256_candidate"]["alias16"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="C11/ARM64 NEON trit256 kernel and byte-pack scorer")
    parser.add_argument("--selftest", action="store_true", help="Run parity check, M4 benchmark, and deterministic close")
    args = parser.parse_args(argv)
    if args.selftest or True:
        print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
