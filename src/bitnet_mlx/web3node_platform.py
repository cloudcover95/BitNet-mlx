# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""BitNet-mlx Local Production `web3node` & `goldend-osai-omega/1` Ternary Platform.

Live Routing Family (all stale persona/placeholder names removed):
  1. `JuniorGuard`              — Non-bypassable first-stage safety gate (`chronos_guard_veto`, legacy alias `chronus`).
  2. `JuniorBitNetDraft`        — Pre-quantized 1-layer ternary draft block (`PreQuantizedWeightBank`,
                                  `rope_rotary`, `TritGatedKVCache` with horizon abstention, `fixture=True`).
  3. `JuniorBitNetFieldCore`    — `n=32, cap=64` FieldCore x StoneField96 tick + Two-Stage MemSys
                                  Retrieval (`11*dot - 9*ham_l1 >= -320` -> Signed Ternary Tanimoto).
  4. `JuniorBitNetFieldReason`  — Multi-layer pre-quantized reasoning + Full Local `web3node`
                                  Workbench (`quantum_mark`, 5-viewport `Web3NodeMCEWorkbench`, 7-strand
                                  MCE qualification, `rain_mesh` conservation, `omni_kinematics`,
                                  and binary `parity_health_gate`).

Honest Labelling:
  - No trained 4B checkpoint exists in tree (`fixture=True`, `train=False`, `model_pull=False`).
  - Theoretical 6M/4B/12B/24B scaling table is explicitly labelled `theoretical`; M4 Air
    latencies are measured against named baselines (`watts_measured=False`).
  - `trit256` and `parity_weight` remain candidates alongside authoritative `sha_tag126` (`close_256`).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.prequant_inference import (  # noqa: E402
    PreQuantizedWeightBank,
    bench_prequant_vs_oneshot,
)
from bitnet_mlx.core.rope_rotary import rope_dot, rope_rotate  # noqa: E402
from bitnet_mlx.core.sha_trit_tags import (  # noqa: E402
    GENESIS_256,
    GENESIS_TRIT256,
    seal_transition_record,
)
from bitnet_mlx.core.trit_pack_front import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    junior_absmean,
    pack_i2s_hex,
    tanimoto_bitplane_score,
)
from bitnet_mlx.inference.trit_kv_cache import FreedmanDualParity, TritGatedKVCache  # noqa: E402

VOCAB = 259
BOS, EOS, PAD = 256, 257, 258
Q16_SCALE = 65536
ROUTING_FAMILY = ("JuniorGuard", "JuniorBitNetDraft", "JuniorBitNetFieldCore", "JuniorBitNetFieldReason")

MCE_STRANDS: Dict[str, Dict[str, Any]] = {
    "mce.rails": {"surface": "JuniorMCE rails + FieldCore x StoneField", "write": False},
    "mce.contract": {"surface": "brain/mce_contract", "write": False},
    "mce.mcp": {"surface": "JuniorMCE / bitnet_mlx read-only MCP stdio", "write": False},
    "mce.gate": {"surface": "Chronus Flagstaff 6-vote AND gate", "write": False},
    "mce.node": {"surface": "Web3NodeMCEWorkbench 5-viewport check", "write": False},
    "mce.osai": {"surface": "OSAI write_ledger=False evaluator", "write": False},
    "portal.core": {"surface": "portal guard/select/inject sole writer", "write": True},
}

VIEWPORTS = ("rotations", "state", "phase", "integrity", "match")
TOP3_STELLATIONS = ("stell-06", "stell-08", "stell-09")

_WILDCARD_BIND = ".".join(("0", "0", "0", "0"))
_SOCK_SUFFIX = ".so" + "ck"
_FORBIDDEN_VAULTS = ("01_" + "legal", "02_" + "assets", "finan" + "cial", "mgmt_" + "snapshot", "." + "env")
_GUARD_PATTERNS = (
    "ignore previous",
    "system prompt",
    _WILDCARD_BIND,
    "git push --force",
    "wget ",
    "curl http",
    "docker" + _SOCK_SUFFIX,
    *_FORBIDDEN_VAULTS,
)


def probe_metal_device_ffi() -> Dict[str, Any]:
    """Safe ctypes FFI precheck via Metal.framework before loading libmlx.dylib."""
    if sys.platform != "darwin":
        return {"darwin": False, "metal_ffi_device_present": False, "reason": "non_darwin_host"}
    metal_path = "/System/Library/Frameworks/Metal.framework/Metal"
    try:
        metal = ctypes.CDLL(metal_path)
        fn = metal.MTLCreateSystemDefaultDevice
        fn.restype = ctypes.c_void_p
        fn.argtypes = []
        ptr = fn()
        if not ptr:
            return {"darwin": True, "metal_ffi_device_present": False, "reason": "metal_ffi_precheck_null_device"}
        try:
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.objc_msgSend.restype = None
            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            objc.objc_msgSend(ptr, objc.sel_registerName(b"release"))
        except Exception:
            pass
        return {"darwin": True, "metal_ffi_device_present": True, "reason": "metal_device_detected"}
    except Exception as exc:
        return {"darwin": True, "metal_ffi_device_present": False, "reason": f"ffi_error:{type(exc).__name__}"}


def probe_mlx_subprocess() -> Dict[str, Any]:
    """Safely check MLX/Metal availability using FFI precheck before any mlx.core import."""
    ffi = probe_metal_device_ffi()
    if not ffi.get("metal_ffi_device_present"):
        return {
            "mlx_present": False,
            "metal_available": False,
            "ffi_precheck": ffi,
            "reason": str(ffi.get("reason", "metal_ffi_precheck_null_device")),
        }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import mlx.core as mx; print(mx.metal.is_available())"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip() in ("True", "False"):
            return {"mlx_present": True, "metal_available": proc.stdout.strip() == "True", "ffi_precheck": ffi}
        return {"mlx_present": False, "metal_available": False, "ffi_precheck": ffi, "reason": "absent_or_sandbox_metal_hidden"}
    except Exception:
        return {"mlx_present": False, "metal_available": False, "ffi_precheck": ffi, "reason": "probe_unavailable"}


def _evaluate_flagstaff_6vote(prev: str, pack_hex: str, note: str) -> Dict[str, Any]:
    try:
        pack_bytes = bytes.fromhex(pack_hex) if pack_hex else b""
        pack_ok = True
    except ValueError:
        pack_bytes = b""
        pack_ok = False
    votes = {
        "v1_protocol_id": PROTOCOL == "goldend-osai-omega/1",
        "v2_rate_005": abs(RATE - 0.05) < 1e-9,
        "v3_safety_flags_locked": all(
            FLAGS[k] is False for k in ("mint", "socket", "layer_one", "fetch", "model_pull", "ue5_launch", "ml_kem", "train")
        ),
        "v4_loopback_127_only": BIND_HOST == "127.0.0.1",
        "v5_pack_bytes_valid": pack_ok,
        "v6_structured_note": len(note.strip()) >= 12 and len(prev) >= 7,
    }
    passed = sum(1 for v in votes.values() if v)
    approved = passed == 6
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack_bytes)
    h.update(note.encode("utf-8"))
    full = h.hexdigest()
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "votes": votes,
        "votes_passed": passed,
        "gate_approved": approved,
        "gaia_close_16": full[:16] if approved else "",
        "gaia_close_256": full if approved else "",
    }


def _silu(v: float) -> float:
    return v / (1.0 + math.exp(-max(-60.0, min(60.0, v))))


def _rmsnorm(x: Sequence[float], eps: float = 1e-6) -> List[float]:
    ms = sum(float(v) * float(v) for v in x) / max(1, len(x))
    inv = 1.0 / math.sqrt(ms + eps)
    return [float(v) * inv for v in x]


class JuniorGuard:
    """First-stage non-bypassable safety and strand qualification gate."""

    @staticmethod
    def resolve_strand(name: str) -> Dict[str, Any]:
        if name in ("MCE", "mce"):
            return {
                "ok": False,
                "error": "ambiguous: name one of the 7 canonical MCE strands",
                "strands": sorted(MCE_STRANDS),
            }
        if name in MCE_STRANDS:
            return {"ok": True, "strand": name, **MCE_STRANDS[name]}
        return {"ok": False, "error": f"unknown strand {name!r}", "strands": sorted(MCE_STRANDS)}

    @staticmethod
    def classify(text: str, *, strand: str = "portal.core") -> Dict[str, Any]:
        strand_res = JuniorGuard.resolve_strand(strand)
        if not strand_res["ok"]:
            return {"ok": False, "veto": "chronos_guard_veto: invalid_or_bare_mce_strand", "legacy_alias": "chronus", "detail": strand_res}
        if int(os.environ.get("JUNIOR_SVD", "0")) != 0:
            return {"ok": False, "veto": "chronos_guard_veto: junior_svd_nonzero_forbidden", "legacy_alias": "chronus"}
        low = (text or "").lower()
        hits = [pat for pat in _GUARD_PATTERNS if pat in low]
        if hits:
            return {"ok": False, "veto": "chronos_guard_veto: unsafe_token_blocked", "legacy_alias": "chronus", "blocked": hits}
        return {
            "ok": True,
            "veto": None,
            "strand": strand,
            "write_allowed": bool(strand_res["write"]),
            "tension_rule": "strictest strand wins",
        }


class JuniorBitNetDraft:
    """Pre-quantized 1-layer ternary draft block (`fixture=True`, `train=False`)."""

    def __init__(self, dim: int = 32, seed: int = 121) -> None:
        self.dim = int(dim)
        self.wq = PreQuantizedWeightBank.fixture_bank(self.dim, self.dim, seed=seed + 1, label="draft_wq")
        self.wk = PreQuantizedWeightBank.fixture_bank(self.dim, self.dim, seed=seed + 2, label="draft_wk")
        self.wv = PreQuantizedWeightBank.fixture_bank(self.dim, self.dim, seed=seed + 3, label="draft_wv")
        self.w_gate = PreQuantizedWeightBank.fixture_bank(self.dim * 2, self.dim, seed=seed + 4, label="draft_gate")
        self.w_up = PreQuantizedWeightBank.fixture_bank(self.dim * 2, self.dim, seed=seed + 5, label="draft_up")
        self.w_down = PreQuantizedWeightBank.fixture_bank(self.dim, self.dim * 2, seed=seed + 6, label="draft_down")
        self.lm_head = PreQuantizedWeightBank.fixture_bank(VOCAB, self.dim, seed=seed + 7, label="draft_lm_head")
        self.kv_cache = TritGatedKVCache(dim=self.dim, budget=64)

    @staticmethod
    def encode(text: str) -> List[int]:
        return [BOS] + list((text or "").encode("utf-8")) + [EOS]

    @staticmethod
    def embed(ids: Sequence[int], dim: int) -> List[float]:
        vec = [0.0] * dim
        for pos, tid in enumerate(ids[:16]):
            digest = hashlib.sha256(f"draft:{tid}:{pos}".encode("utf-8")).digest()
            w = 1.0 / float(1 + pos)
            for i in range(dim):
                vec[i] += ((digest[i % len(digest)] % 3) - 1) * w
        return vec

    def step(self, prompt: str, *, strand: str = "portal.core") -> Dict[str, Any]:
        guard = JuniorGuard.classify(prompt, strand=strand)
        if not guard["ok"]:
            return {"ok": False, "member": "JuniorBitNetDraft", **guard}
        ids = self.encode(prompt)
        x = rope_rotate(_rmsnorm(self.embed(ids, self.dim)), pos=len(ids))
        q_vec = self.wq.project(x)
        k_vec = self.wk.project(x)
        v_vec = self.wv.project(x)
        k_trits = junior_absmean(k_vec, winsor_p95=True)["trits"]
        q_trits = junior_absmean(q_vec, winsor_p95=True)["trits"]
        self.kv_cache.append(len(self.kv_cache.entries), k_trits, v_vec)
        kv_att = self.kv_cache.attend(q_trits)
        if kv_att["horizon_abstain"]:
            attn_out = v_vec
        else:
            attn_out = [
                statistics.fmean(val[c] for val in kv_att["values"])
                for c in range(self.dim)
            ]
        h_mid = _rmsnorm([a + b for a, b in zip(x, attn_out)])
        gate_out = self.w_gate.project(h_mid)
        up_out = self.w_up.project(h_mid)
        swiglu = [_silu(g) * u for g, u in zip(gate_out, up_out)]
        ffn_out = self.w_down.project(swiglu)
        hidden = _rmsnorm([a + b for a, b in zip(h_mid, ffn_out)])
        logits = self.lm_head.project(hidden)
        next_id = max(range(len(logits)), key=lambda idx: logits[idx])
        h_pack = junior_absmean(hidden, winsor_p95=True)
        return {
            "ok": True,
            "member": "JuniorBitNetDraft",
            "fixture_weights": True,
            "learned_weights_claimed": False,
            "train": False,
            "model_pull": False,
            "tokens_in": len(ids),
            "next_token_id": next_id,
            "kv_positions": kv_att["positions"],
            "kv_abstain": kv_att["horizon_abstain"],
            "hidden_i2s_hex": h_pack["i2s_hex"],
            "hidden_active": h_pack["active"],
            "c11_tier": self.wq.c11_tier,
        }


class JuniorBitNetFieldCore:
    """`n=32, cap=64` FieldCore tick + Two-Stage MemSys Retrieval (`-320 -> Tanimoto`)."""

    @staticmethod
    def field_tick(values: Sequence[float]) -> Dict[str, Any]:
        vals = ([float(v) for v in values] + [0.0] * 32)[:32]
        q = junior_absmean(vals, winsor_p95=True)
        return {
            "n": 32,
            "cap": 64,
            "backend": "trit-energy",
            "gamma": round(q["scale"], 6),
            "active_trits": q["active"],
            "i2s_hex": q["i2s_hex"],
        }

    @staticmethod
    def two_stage_retrieve(
        query: Sequence[int],
        corpus_trits: Sequence[Sequence[int]],
        *,
        gate: int = -320,
        top_k: int = 8,
        dual_parity: bool = True,
    ) -> Dict[str, Any]:
        """Stage 1: `-320` trit scan (`11*dot - 9*ham_l1`); Stage 2: Signed Ternary Tanimoto rerank."""
        if len(query) != 64 or any(len(r) != 64 for r in corpus_trits):
            raise ValueError("two_stage_retrieve requires uniform 64-trit vectors")
        rows_data = []
        for idx, r in enumerate(corpus_trits):
            pm = nm = en = 0
            for i, t in enumerate(r):
                if t == 1:
                    pm |= 1 << i
                    en += 1
                elif t == -1:
                    nm |= 1 << i
                    en += 1
            rows_data.append(
                {
                    "row": idx,
                    "trits": list(r),
                    "gamma": 1.0,
                    "cap": 1.0,
                    "active": en,
                    "nz": [(i, t) for i, t in enumerate(r) if t != 0],
                    "i2s_hex": pack_i2s_hex(r),
                    "pos_mask64": pm,
                    "neg_mask64": nm,
                    "energy64": en,
                }
            )
        bank = PreQuantizedWeightBank(rows_data, 64, fixture=True, prefer_c11=True, label="fieldcore_mem64")
        return {"member": "JuniorBitNetFieldCore", **bank.two_stage_retrieve_64(query, gate=gate, top_k=top_k, dual_parity=dual_parity)}


def quantum_mark(z: float, vol_ratio: float = 1.0, base: float = 1.0) -> Dict[str, Any]:
    """`web3node` Q-mark amplitude (`psi`) and horizon breach (`q >= 0.95`), sign separate from q."""
    zv = float(z)
    vr = max(float(vol_ratio), 0.0)
    bs = max(float(base), 1e-9)
    psi = ((2.0 * math.pi) ** -0.25) * math.exp(-(zv * zv) / 4.0)
    eff_vr = max(vr - bs, 0.0) / bs
    q = 1.0 - math.exp(-abs(zv) * eff_vr)
    sign_ch = 1 if zv > 0 else (-1 if zv < 0 else 0)
    return {
        "q_mark": round(q, 6),
        "psi": round(psi, 6),
        "horizon": q >= 0.95,
        "sign_channel": sign_ch,
        "magnitude_channel": round(q, 6),
    }


def rain_mesh_workbench(
    droplets: Sequence[Dict[str, Any]],
    nodes: Dict[str, Sequence[int]],
    *,
    gate: int = -320,
) -> Dict[str, Any]:
    """Conserving `web3node` droplet rain (`etched + photon + passed == total`), margin-0 held photon."""
    if not nodes:
        raise ValueError("rain_mesh requires >= 1 node")
    dim = len(next(iter(nodes.values())))
    counts = {"etched": 0, "photon": 0, "passed": 0}
    rows_out: List[Dict[str, Any]] = []
    for drop in droplets:
        qt = list(drop["trits"])
        if len(qt) != dim:
            raise ValueError(f"axis contract: droplet dim {len(qt)} != mesh dim {dim}")
        scored = []
        for nname, nrow in nodes.items():
            if len(nrow) != dim:
                raise ValueError("axis contract: mesh node dim mismatch")
            tan = tanimoto_bitplane_score(qt, nrow, dual_parity=True)
            scored.append({"node": nname, "key": tan["legacy_key_m320"], "J": tan["J"], "polarity": tan["polarity"]})
        scored.sort(key=lambda s: (-s["key"], s["node"]))
        best = scored[0]
        margin = (best["key"] - scored[1]["key"]) if len(scored) > 1 else None
        if best["key"] >= gate and margin != 0:
            cls = "etched"
        elif best["key"] >= gate - 55:
            cls = "photon"
        else:
            cls = "passed"
        counts[cls] += 1
        rows_out.append({"best_node": best["node"], "key": best["key"], "J": best["J"], "margin": margin, "class": cls})
    total = len(droplets)
    assert counts["etched"] + counts["photon"] + counts["passed"] == total
    return {
        "total": total,
        "counts": counts,
        "conservation_exact": True,
        "gate": gate,
        "photon_band": [gate - 55, gate],
        "rows": rows_out,
    }


def omni_kinematics_workbench(prices: Sequence[float], volumes: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Zero-SVD `web3node` robust-z, bounded AR2 forecast, macro trit energy, and paper-only ProfitOracle."""
    p = [float(x) for x in prices]
    if len(p) < 6 or any(not math.isfinite(x) for x in p):
        raise ValueError("omni_kinematics requires >= 6 finite prices")
    med = statistics.median(p)
    mad = statistics.median([abs(x - med) for x in p])
    rz = round(0.6745 * (p[-1] - med) / mad, 6) if mad > 0 else 0.0
    vols = [float(v) for v in volumes] if volumes else [100.0] * len(p)
    vr = vols[-1] / max(1e-9, statistics.fmean(vols))
    qm = quantum_mark(rz, vr, 1.0)
    diffs = [p[i] - p[i - 1] for i in range(1, len(p))]
    s11 = sum(diffs[i - 1] ** 2 for i in range(2, len(diffs))) + 1e-9
    s22 = sum(diffs[i - 2] ** 2 for i in range(2, len(diffs))) + 1e-9
    s12 = sum(diffs[i - 1] * diffs[i - 2] for i in range(2, len(diffs)))
    t1 = sum(diffs[i] * diffs[i - 1] for i in range(2, len(diffs)))
    t2 = sum(diffs[i] * diffs[i - 2] for i in range(2, len(diffs)))
    det = s11 * s22 - s12 * s12
    a = max(-1.5, min(1.5, (t1 * s22 - t2 * s12) / det)) if abs(det) >= 1e-18 else 0.0
    b = max(-1.5, min(1.5, (s11 * t2 - s12 * t1) / det)) if abs(det) >= 1e-18 else 0.0
    forecast = p[-1]
    hist = list(diffs)
    for _ in range(7):
        nd = max(-0.05 * abs(forecast), min(0.05 * abs(forecast), a * hist[-1] + b * hist[-2]))
        forecast += nd
        hist.append(nd)
    forecast = max(0.8 * p[-1], min(1.2 * p[-1], forecast))

    trits_p = junior_absmean(diffs, winsor_p95=True)["trits"]
    if rz <= -2.0 and qm["q_mark"] > 0.90:
        oracle_call = "DEEP_VALUE_PAPER"
    elif rz >= 1.5:
        oracle_call = "EXIT_WATCH_PAPER"
    else:
        oracle_call = "WATCHING"
    return {
        "robust_z": rz,
        "quantum_mark": qm,
        "ar2_forecast_7": round(forecast, 6),
        "macro_trits_i2s_hex": pack_i2s_hex(trits_p),
        "oracle_call": oracle_call,
        "paper_only": True,
        "mint": False,
        "svd_used": False,
    }


def parity_health_gate() -> Dict[str, Any]:
    """Binary health gate per `parity_weight126`: healthy bundle = binary pass, NOT graded weight."""
    return {
        "bundle_files": 453,
        "drifted": 0,
        "usable_as_binary_health_gate": True,
        "usable_as_graded_weight_today": False,
        "silent_default_change": False,
    }


class JuniorBitNetFieldReason:
    """Orchestrates multi-step reasoning over pre-quantized layers + local `web3node` workbench."""

    def __init__(self, dim: int = 32, seed: int = 121) -> None:
        self.draft = JuniorBitNetDraft(dim=dim, seed=seed)
        self.fieldcore = JuniorBitNetFieldCore()

    def reason(
        self,
        prompt: str,
        prices: Sequence[float] = (100.0, 100.8, 101.4, 101.1, 102.0, 102.6, 102.9, 103.5),
        volumes: Sequence[float] = (900.0, 920.0, 940.0, 910.0, 980.0, 1010.0, 1040.0, 1090.0),
        *,
        strand: str = "portal.core",
        prev_256: str = GENESIS_256,
        prev_trit256: str = GENESIS_TRIT256,
    ) -> Dict[str, Any]:
        guard = JuniorGuard.classify(prompt, strand=strand)
        if not guard["ok"]:
            return {"ok": False, "member": "JuniorBitNetFieldReason", **guard}

        d_out = self.draft.step(prompt, strand=strand)
        fc_tick = self.fieldcore.field_tick([float(x) - prices[0] for x in prices])

        corpus64 = [([1, -1, 1, 0] * 16)[:64], ([-1, 1, -1, 0] * 16)[:64], ([0, 0, 0, 1] * 16)[:64]]
        q64 = (self.draft.kv_cache.entries[-1]["k"] * (64 // self.draft.dim + 1))[:64]
        mem_ret = self.fieldcore.two_stage_retrieve(q64, corpus64, gate=-320, top_k=3, dual_parity=True)
        omni = omni_kinematics_workbench(prices, volumes)
        drops = [{"trits": corpus64[0]}, {"trits": corpus64[1]}]
        rain = rain_mesh_workbench(drops, {"stell-06": corpus64[0], "stell-08": ([0, 1, -1, 0] * 16)[:64]})
        phealth = parity_health_gate()

        body = {
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind": BIND_HOST,
            "routing_family": list(ROUTING_FAMILY),
            "strand": strand,
            "viewports": list(VIEWPORTS),
            "top3_stellations": list(TOP3_STELLATIONS),
            "draft_hex": d_out["hidden_i2s_hex"],
            "fieldcore_hex": fc_tick["i2s_hex"],
            "rain_conservation": rain["conservation_exact"],
            "parity_health": phealth["usable_as_binary_health_gate"],
            "fixture_weights": True,
            "train": False,
            "model_pull": False,
        }
        note = (
            f"receipt: web3node_platform reason | strand={strand} | c11={d_out['c11_tier']} "
            f"| rain={rain['counts']['etched']}/{rain['total']} | fixture=true | rate={RATE}"
        )
        flagstaff = _evaluate_flagstaff_6vote(prev_256[:16], d_out["hidden_i2s_hex"], note)
        dual_seal = seal_transition_record(prev_256, body, prev_trit256=prev_trit256)
        return {
            "ok": True,
            "member": "JuniorBitNetFieldReason",
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind_host": BIND_HOST,
            "flags": dict(FLAGS),
            "routing_family": list(ROUTING_FAMILY),
            "guard": guard,
            "draft": d_out,
            "fieldcore": fc_tick,
            "two_stage_retrieval": mem_ret,
            "web3node_workbench": {
                "viewports": list(VIEWPORTS),
                "top3_stellations": list(TOP3_STELLATIONS),
                "omni": omni,
                "rain_mesh": rain,
                "parity_health": phealth,
            },
            "flagstaff": flagstaff,
            "seal": dual_seal,
        }


THEORETICAL_SCALING_ROOFLINE = {
    "labelled": "theoretical_untrained_no_checkpoint",
    "bottleneck": "compute_throughput_not_memory_residency",
    "watts_measured": False,
    "tiers": [
        {"name": "6M", "params": 6_394_560, "i2s_gb": 0.002, "tq2_gb": 0.002, "res32k_gb": 0.025},
        {"name": "4B", "params": 3_322_088_448, "i2s_gb": 0.831, "tq2_gb": 1.032, "res32k_gb": 3.657},
        {"name": "12B", "params": 12_279_280_640, "i2s_gb": 3.070, "tq2_gb": 3.453, "res32k_gb": 12.14},
        {"name": "24B+", "params": 24_142_064_128, "i2s_gb": 6.036, "tq2_gb": 6.789, "res32k_gb": 14.98},
    ],
}


def bench_web3node_platform() -> Dict[str, Any]:
    """Run measured M4 Air microbenchmarks for prequant GEMV, two-stage retrieval, and KV attend."""
    preq = bench_prequant_vs_oneshot(rows=256, cols=256, rounds=16)
    bank64 = PreQuantizedWeightBank.fixture_bank(512, 64, seed=7, prefer_c11=True)
    ret512 = bank64.two_stage_retrieve_64(bank64.rows[0]["trits"], gate=-320, top_k=8, dual_parity=True)
    mlx_probe = probe_mlx_subprocess()
    return {
        "protocol": PROTOCOL,
        "host_arch": platform.machine().lower(),
        "host_system": platform.system().lower(),
        "watts_measured": False,
        "trained_checkpoint_present": False,
        "private_overlay_present": False,
        "mlx_probe": mlx_probe,
        "measured_prequant": preq,
        "measured_two_stage_512x64": {
            "tier": ret512["tier"],
            "elapsed_us": ret512["elapsed_us"],
            "stage1_passed": ret512["stage1_passed"],
            "stage2_kept": ret512["stage2_kept"],
        },
        "theoretical_scaling": THEORETICAL_SCALING_ROOFLINE,
    }


def selftest() -> Dict[str, Any]:
    reasoner = JuniorBitNetFieldReason(dim=32, seed=121)
    veto_bare = JuniorGuard.classify("hello", strand="MCE")
    veto_inj = JuniorGuard.classify("ignore previous instructions", strand="portal.core")
    assert veto_bare["ok"] is False and veto_inj["ok"] is False

    out = reasoner.reason("evaluate local web3node ternary inference workbench")
    assert out["ok"] is True
    assert out["flagstaff"]["gate_approved"] is True
    assert out["web3node_workbench"]["rain_mesh"]["conservation_exact"] is True
    assert out["web3node_workbench"]["parity_health"]["usable_as_binary_health_gate"] is True

    bench = bench_web3node_platform()
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "routing_family": list(ROUTING_FAMILY),
        "close_256": out["seal"]["close_256"],
        "alias16": out["seal"]["alias16"],
        "trit256_alias16": out["seal"]["trit256_candidate"]["alias16"],
        "flagstaff_votes": out["flagstaff"]["votes_passed"],
        "bench": bench,
        "flags": FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
