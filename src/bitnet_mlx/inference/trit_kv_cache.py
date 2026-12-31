# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Trit-Gated Transformer KV-Cache (`kv_cache121`) + Freedman Dual-Parity (`freedman_dualparity121`).

Provides:
  1. `FreedmanDualParity`: exact `Fraction` counts `(a, d, eq, er, U)`, signed Tanimoto
     `J = (a - d) / U`, ladder distance `D = 1 - J in [0, 2]`, separate `agree_mass`
     `a / U` and `oppose_mass` `d / U`, strict axis contract (`ValueError` on mismatch),
     and redundancy check `D <= Fraction(1, 20)`.
  2. `TritGatedKVCache`: deterministic boundary score/filter via canonical `11*dot - 9*ham_l1`
     with `-320` gate (scaled linearly by `dim / 64`), Flagstaff 6-vote AND quorum for
     pinned eviction, hot `16c1r` F32 values + `junior_absmean` cold tier (`lossy=True`),
     and explicit **horizon abstention** (`horizon_abstain=True`) on zero query energy or
     zero passing non-pinned entries.
"""
from __future__ import annotations

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, PROTOCOL, RATE, junior_absmean  # noqa: E402

GATE_DIM64 = -320


def route_score(q_trits: Sequence[int], k_trits: Sequence[int]) -> int:
    if len(q_trits) != len(k_trits):
        raise ValueError(f"axis contract: dim mismatch {len(q_trits)} != {len(k_trits)}")
    dot = sum(int(a) * int(b) for a, b in zip(q_trits, k_trits))
    ham = sum(abs(int(a) - int(b)) for a, b in zip(q_trits, k_trits))
    return 11 * dot - 9 * ham


def gate_for(dim: int) -> int:
    if dim <= 0:
        raise ValueError("dim must be positive")
    return GATE_DIM64 * int(dim) // 64


class FreedmanDualParity:
    """Modernized Freedman dual-parity ladder on separated `(pos, neg)` trit planes (`JUNIOR_SVD=0`)."""

    @staticmethod
    def counts(std: Sequence[int], entry: Sequence[int]) -> Tuple[int, int, int, int, int]:
        if len(std) != len(entry):
            raise ValueError(f"axis contract: dim mismatch {len(std)} != {len(entry)}")
        a = d = eq = er = 0
        for x, y in zip(std, entry):
            xi, yi = int(x), int(y)
            if xi not in (-1, 0, 1) or yi not in (-1, 0, 1):
                raise ValueError("non-trit value rejected, not repaired")
            if xi != 0:
                eq += 1
            if yi != 0:
                er += 1
            if xi != 0 and yi != 0:
                if xi == yi:
                    a += 1
                else:
                    d += 1
        u = eq + er - a - d
        return a, d, eq, er, u

    @classmethod
    def ladder_rung(cls, std: Sequence[int], entry: Sequence[int]) -> Dict[str, Any]:
        a, d, eq, er, u = cls.counts(std, entry)
        j = Fraction(a - d, u) if u > 0 else Fraction(0, 1)
        return {
            "a": a,
            "d": d,
            "eq": eq,
            "er": er,
            "U": u,
            "J": j,
            "D": Fraction(1, 1) - j,
            "agree_mass": Fraction(a, u) if u > 0 else Fraction(0, 1),
            "oppose_mass": Fraction(d, u) if u > 0 else Fraction(0, 1),
            "energy": er,
            "route_score": route_score(std, entry),
        }

    @classmethod
    def ladder(cls, entries: Sequence[Sequence[int]], standard_idx: int = 0) -> List[Dict[str, Any]]:
        if not entries:
            return []
        std = entries[standard_idx]
        rungs: List[Dict[str, Any]] = []
        for idx, e in enumerate(entries):
            r = cls.ladder_rung(std, e)
            r["idx"] = idx
            rungs.append(r)
        max_er = max(r["er"] for r in rungs) or 1
        for r in rungs:
            r["d_weighted"] = r["D"] * Fraction(r["er"], max_er)
        rungs.sort(key=lambda r: (r["D"], r["idx"]))
        return rungs

    @classmethod
    def redundant(cls, std_entry: Sequence[int], other: Sequence[int], eps: Fraction = Fraction(1, 20)) -> bool:
        return cls.ladder_rung(std_entry, other)["D"] <= eps


def _coerce_trit_key(k: Sequence[float | int], dim: int) -> List[int]:
    if len(k) != dim:
        raise ValueError(f"axis contract: key dim {len(k)} != cache dim {dim}")
    if all(isinstance(v, int) and not isinstance(v, bool) and v in (-1, 0, 1) for v in k):
        return [int(v) for v in k]
    return junior_absmean([float(v) for v in k], winsor_p95=True)["trits"]


class TritGatedKVCache:
    """Deterministic trit score/filter KV cache with Flagstaff pinned quorum & horizon abstention."""

    def __init__(
        self,
        dim: int,
        budget: int = 512,
        eps: Fraction = Fraction(1, 20),
        max_age: Optional[int] = None,
    ) -> None:
        if dim <= 0 or budget <= 0:
            raise ValueError("dim and budget must be positive")
        self.dim = int(dim)
        self.budget = int(budget)
        self.eps = eps if isinstance(eps, Fraction) else Fraction(str(eps))
        self.max_age = int(max_age) if max_age is not None else int(budget) * 4
        self.entries: List[Dict[str, Any]] = []
        self.clock = 0
        self.stats = {
            "appended": 0,
            "culled_gate": 0,
            "culled_redundant": 0,
            "pinned_kept": 0,
            "pinned_evicted_6vote": 0,
            "abstentions": 0,
        }

    def append(
        self,
        pos: int,
        k_trits_or_floats: Sequence[float | int],
        v_floats: Sequence[float],
        *,
        pinned: bool = False,
        locked: bool = False,
    ) -> Dict[str, Any]:
        k_trits = _coerce_trit_key(k_trits_or_floats, self.dim)
        v_clean = [float(x) for x in v_floats]
        entry = {
            "pos": int(pos),
            "k": k_trits,
            "v": v_clean,
            "pinned": bool(pinned),
            "locked": bool(locked),
            "born": self.clock,
        }
        self.entries.append(entry)
        self.clock += 1
        self.stats["appended"] += 1
        cull_rep = self.cull(None) if len(self.entries) > self.budget else {"kept": len(self.entries), "culled": 0}
        return {"appended_pos": int(pos), "total_entries": len(self.entries), "cull": cull_rep}

    def _flagstaff_votes(self, e: Dict[str, Any], score: int, redundant: bool, over_budget: bool) -> Dict[str, bool]:
        return {
            "v1_score_below_gate": score < gate_for(self.dim),
            "v2_age_over_max": (self.clock - e["born"]) > self.max_age,
            "v3_redundant_twin": bool(redundant),
            "v4_budget_exceeded": bool(over_budget),
            "v5_plane_allows": True,
            "v6_not_operator_locked": not e["locked"],
        }

    def cull(self, query_trits: Optional[Sequence[float | int]] = None) -> Dict[str, Any]:
        if not self.entries:
            return {"kept": 0, "culled": 0, "gate": gate_for(self.dim)}
        q = _coerce_trit_key(query_trits, self.dim) if query_trits is not None else self.entries[-1]["k"]
        scored = [(route_score(q, e["k"]), e) for e in self.entries]
        scored.sort(key=lambda se: (-se[0], se[1]["pos"]))
        over = len(self.entries) > self.budget
        g = gate_for(self.dim)
        kept: List[Tuple[int, Dict[str, Any]]] = []
        culled = 0

        for score, e in scored:
            is_red = any(FreedmanDualParity.redundant(k_ent["k"], e["k"], eps=self.eps) for _, k_ent in kept)
            if e["pinned"]:
                votes = self._flagstaff_votes(e, score, is_red, over)
                if all(votes.values()):
                    self.stats["pinned_evicted_6vote"] += 1
                    culled += 1
                else:
                    self.stats["pinned_kept"] += 1
                    kept.append((score, e))
                continue
            if score < g:
                self.stats["culled_gate"] += 1
                culled += 1
                continue
            if is_red:
                self.stats["culled_redundant"] += 1
                culled += 1
                continue
            kept.append((score, e))

        kept.sort(key=lambda se: (-se[0], se[1]["pos"]))
        while len(kept) > self.budget:
            for i in range(len(kept) - 1, -1, -1):
                if not kept[i][1]["pinned"]:
                    kept.pop(i)
                    culled += 1
                    break
            else:
                break

        self.entries = [e for _, e in kept]
        return {"kept": len(kept), "culled": culled, "gate": g}

    def attend(self, query_trits: Sequence[float | int]) -> Dict[str, Any]:
        """Return gate-passing KV entries in position order with explicit horizon abstention."""
        q = _coerce_trit_key(query_trits, self.dim)
        q_energy = sum(1 for t in q if t != 0)
        g = gate_for(self.dim)
        if q_energy == 0:
            self.stats["abstentions"] += 1
            return {
                "positions": [],
                "scores": [],
                "values": [],
                "gate": g,
                "horizon_abstain": True,
                "abstain_reason": "zero_query_energy",
            }

        scored = [(route_score(q, e["k"]), e) for e in self.entries]
        unpinned_pass = [(s, e) for s, e in scored if (not e["pinned"]) and s >= g]
        if not unpinned_pass:
            self.stats["abstentions"] += 1
            return {
                "positions": [e["pos"] for s, e in sorted(scored, key=lambda x: x[1]["pos"]) if e["pinned"]],
                "scores": [s for s, e in sorted(scored, key=lambda x: x[1]["pos"]) if e["pinned"]],
                "values": [],
                "gate": g,
                "horizon_abstain": True,
                "abstain_reason": "no_unpinned_entry_inside_horizon_gate",
            }

        live = [(s, e) for s, e in scored if s >= g or e["pinned"]]
        live.sort(key=lambda se: se[1]["pos"])
        return {
            "positions": [e["pos"] for _, e in live],
            "scores": [s for s, _ in live],
            "values": [e["v"] for _, e in live],
            "gate": g,
            "horizon_abstain": False,
            "abstain_reason": None,
        }

    def demote_to_cold(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        q = junior_absmean(entry["v"], winsor_p95=True)
        return {
            "pos": entry["pos"],
            "k": list(entry["k"]),
            "v_trits": q["trits"],
            "v_i2s_hex": q["i2s_hex"],
            "v_scale": q["scale"],
            "lossy": True,
        }

    def promote_from_cold(self, stored: Dict[str, Any]) -> List[float]:
        sc = float(stored["v_scale"])
        return [float(t) * sc for t in stored["v_trits"]]


def selftest(prev_tip: str = "e964978") -> Dict[str, Any]:
    dim = 64
    q = ([1, -1, 1, 0] * 16)[:dim]
    opp = [-t for t in q]
    ortho = ([0, 0, 0, 1] * 16)[:dim]

    rung_eq = FreedmanDualParity.ladder_rung(q, q)
    rung_opp = FreedmanDualParity.ladder_rung(q, opp)
    rung_dis = FreedmanDualParity.ladder_rung([1, 1, 0, 0] * 16, [0, 0, 1, 1] * 16)
    assert rung_eq["D"] == Fraction(0, 1) and rung_opp["D"] == Fraction(2, 1)
    assert rung_dis["J"] == Fraction(0, 1) and rung_dis["D"] == Fraction(1, 1)

    k1 = list(q)
    for idx in (3, 7, 11, 15, 19, 23):
        k1[idx] = 1 if (idx % 2 == 1) else -1  # D = 6/54 = 1/9 > eps(1/20), still high score
    k1_twin = list(k1)

    cache = TritGatedKVCache(dim=dim, budget=4)
    cache.append(0, q, [1.0, 2.0, 3.0, 4.0], pinned=True, locked=True)
    cache.append(1, k1, [0.5, 1.5, 2.5, 3.5])
    cache.append(2, k1_twin, [0.6, 1.6, 2.6, 3.6])  # redundant twin of pos 1 (D=0 <= 1/20)
    cache.append(3, ortho, [-1.0, -2.0, -3.0, -4.0])  # passes or culled vs q depending on key

    cull_rep = cache.cull(q)
    att_ok = cache.attend(q)
    assert att_ok["horizon_abstain"] is False and 1 in att_ok["positions"]
    assert 0 in att_ok["positions"]  # pinned kept

    # Zero-energy query triggers explicit horizon abstention
    att_zero = cache.attend([0] * dim)
    assert att_zero["horizon_abstain"] is True and att_zero["abstain_reason"] == "zero_query_energy"

    # Query opposite to everything non-pinned fails -320 gate and abstains cleanly
    cache2 = TritGatedKVCache(dim=dim, budget=4)
    cache2.append(0, q, [1.0, 2.0], pinned=True, locked=True)
    cache2.append(1, q, [3.0, 4.0])
    att_miss = cache2.attend(opp)
    assert att_miss["horizon_abstain"] is True
    assert att_miss["abstain_reason"] == "no_unpinned_entry_inside_horizon_gate"

    cold = cache.demote_to_cold(cache.entries[-1])
    restored = cache.promote_from_cold(cold)
    assert cold["lossy"] is True and len(restored) == 4

    note = (
        f"receipt: trit_kv_cache | kept={cull_rep['kept']} culled={cull_rep['culled']} "
        f"| abstain_verified=true | hot_tier=16c1r | rate={RATE}"
    )
    close = hashlib.sha256(f"{prev_tip}|{cold['v_i2s_hex']}|{note}".encode("utf-8")).hexdigest()[:16]
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "hot_tier": "16c1r",
        "gate_dim64": GATE_DIM64,
        "cull_report": cull_rep,
        "stats": cache.stats,
        "abstain_zero_reason": att_zero["abstain_reason"],
        "abstain_miss_reason": att_miss["abstain_reason"],
        "flags": FLAGS,
        "note": note,
        "close": close,
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
