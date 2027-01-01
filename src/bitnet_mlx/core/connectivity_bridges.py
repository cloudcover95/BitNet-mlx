# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Zero-SVD (`JUNIOR_SVD=0`) Connectivity Bridges for `BitNet-mlx` / `junior_bitnet`:
  - `ManifoldQuantizer`: Deterministic power-iteration principal-direction + Winsor-P95
    `junior_absmean` 1.58-bit row quantizer (replaces forbidden hot-path SVD).
  - `TriStateRouter`: Ternary `{-1, 0, +1}` lane/expert router (`skip`, `residual_hold`,
    `active_project`) ranked by Dual-Parity Signed Ternary Tanimoto (`J = (a-d)/U`).
  - `TernaryPipeline`: End-to-end `pack_before_layer -> ManifoldQuantizer -> TriStateRouter`
    with Flagstaff 6-vote SHA-256 receipt sealing (`127.0.0.1` loopback, `model_pull=False`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Sequence

try:
    from .trit_pack_front import (
        BIND_HOST,
        FLAGS,
        PROTOCOL,
        RATE,
        junior_absmean,
        pack_before_layer,
        pack_i2s_hex,
        tanimoto_bitplane_score,
    )
except ImportError:
    from bitnet_mlx.core.trit_pack_front import (
        BIND_HOST,
        FLAGS,
        PROTOCOL,
        RATE,
        junior_absmean,
        pack_before_layer,
        pack_i2s_hex,
        tanimoto_bitplane_score,
    )


def _coerce_matrix(matrix: Iterable[Iterable[float]]) -> List[List[float]]:
    if hasattr(matrix, "tolist"):
        raw = matrix.tolist()
    else:
        raw = [list(row) for row in matrix]
    rows = [[float(x) for x in row] for row in raw]
    if not rows or not rows[0]:
        raise ValueError("ManifoldQuantizer requires non-empty 2D matrix")
    dim = len(rows[0])
    for row in rows:
        if len(row) != dim or any(not math.isfinite(x) for x in row):
            raise ValueError("ragged or non-finite matrix rejected")
    return rows


class ManifoldQuantizer:
    """Zero-SVD (`JUNIOR_SVD=0`) power-iteration + Winsor-P95 `junior_absmean` quantizer."""

    def __init__(self, power_iters: int = 4, winsor_p95: bool = True) -> None:
        self.power_iters = max(1, int(power_iters))
        self.winsor_p95 = bool(winsor_p95)

    def quantize_matrix(self, matrix: Iterable[Iterable[float]]) -> Dict[str, Any]:
        if int(os.environ.get("JUNIOR_SVD", "0")) != 0:
            raise RuntimeError("JUNIOR_SVD must remain 0 on ManifoldQuantizer hot path")
        rows = _coerce_matrix(matrix)
        dim = len(rows[0])
        v = [1.0 / math.sqrt(dim)] * dim
        for _ in range(self.power_iters):
            mv = [sum(r[j] * v[j] for j in range(dim)) for r in rows]
            mt_mv = [sum(rows[i][j] * mv[i] for i in range(len(rows))) for j in range(dim)]
            norm = math.sqrt(sum(x * x for x in mt_mv)) or 1.0
            v = [x / norm for x in mt_mv]

        axis_q = junior_absmean(v, winsor_p95=self.winsor_p95)
        q_rows: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            rq = junior_absmean(row, winsor_p95=self.winsor_p95)
            align = tanimoto_bitplane_score(axis_q["trits"], rq["trits"], dual_parity=True)
            q_rows.append(
                {
                    "row": idx,
                    "trits": rq["trits"],
                    "scale": round(rq["scale"], 6),
                    "active": rq["active"],
                    "i2s_hex": rq["i2s_hex"],
                    "axis_tanimoto_J": align["J"],
                    "axis_polarity": align["polarity"],
                }
            )
        return {
            "protocol": PROTOCOL,
            "svd_used": False,
            "junior_svd": 0,
            "rows": len(rows),
            "dim": dim,
            "principal_axis_i2s_hex": axis_q["i2s_hex"],
            "principal_axis_trits": axis_q["trits"],
            "quantized_rows": q_rows,
        }


class TriStateRouter:
    """Ternary `{-1, 0, +1}` lane router over Dual-Parity Signed Ternary Tanimoto."""

    def __init__(self, experts: Dict[str, Sequence[float]], p_num: int = 1, q_den: int = 4) -> None:
        if not experts:
            raise ValueError("TriStateRouter requires >= 1 expert")
        self.p_num = int(p_num)
        self.q_den = int(q_den)
        self.experts: Dict[str, Dict[str, Any]] = {}
        for name, vec in sorted(experts.items()):
            self.experts[name] = junior_absmean(vec, winsor_p95=True)

    def route(self, query_vec: Sequence[float]) -> Dict[str, Any]:
        qq = junior_absmean(query_vec, winsor_p95=True)
        decisions: List[Dict[str, Any]] = []
        for name, eq in self.experts.items():
            tan = tanimoto_bitplane_score(
                qq["trits"],
                eq["trits"],
                dual_parity=True,
                p_num=self.p_num,
                q_den=self.q_den,
            )
            if tan["passes_tanimoto_gate"]:
                trit_gate = 1  # active_project (polarity preserved separately)
                action = "active_project"
            elif tan["U"] > 0 and tan["abs_dot"] * 8 >= tan["U"]:
                trit_gate = 0  # residual_hold
                action = "residual_hold"
            else:
                trit_gate = -1  # skip
                action = "skip_zero"
            decisions.append(
                {
                    "expert": name,
                    "trit_gate": trit_gate,
                    "action": action,
                    "J": tan["J"],
                    "polarity": tan["polarity"],
                    "U": tan["U"],
                    "abs_dot": tan["abs_dot"],
                    "legacy_key_m320": tan["legacy_key_m320"],
                }
            )
        decisions.sort(key=lambda d: (-(d["abs_dot"] / float(max(1, d["U"]))), d["expert"]))
        return {
            "query_i2s_hex": qq["i2s_hex"],
            "top_expert": decisions[0]["expert"],
            "top_trit_gate": decisions[0]["trit_gate"],
            "decisions": decisions,
        }


class TernaryPipeline:
    """End-to-end ternary layer pack -> zero-SVD manifold quantize -> TriState route -> Flagstaff close."""

    def __init__(self, experts: Dict[str, Sequence[float]] | None = None) -> None:
        default_experts = {
            "land_touring": [((i % 5) - 2) * 0.4 for i in range(16)],
            "sea_stellation": [(((i * 3) % 5) - 2) * 0.4 for i in range(16)],
            "chronus_gate": [1.0 if i % 2 == 0 else -1.0 for i in range(16)],
        }
        self.quantizer = ManifoldQuantizer()
        self.router = TriStateRouter(experts or default_experts)

    def execute(self, layers: Dict[str, Sequence[float]], query: Sequence[float], prev_tip: str = "27e04990") -> Dict[str, Any]:
        packed_layers = pack_before_layer(layers, tier="T0")
        matrix = [list(v) for v in layers.values()]
        mq = self.quantizer.quantize_matrix(matrix)
        routed = self.router.route(query)
        gate_trits = [d["trit_gate"] for d in routed["decisions"]]
        gate_hex = pack_i2s_hex(gate_trits)
        note = (
            f"receipt: TernaryPipeline | top={routed['top_expert']} "
            f"| gate={gate_hex} | svd=false | rate={RATE} | bind={BIND_HOST}"
        )
        h = hashlib.sha256()
        h.update(prev_tip.encode("utf-8"))
        h.update(bytes.fromhex(mq["principal_axis_i2s_hex"]))
        h.update(note.encode("utf-8"))
        close_full = h.hexdigest()
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind": BIND_HOST,
            "flags": dict(FLAGS),
            "packed_layer_count": len(packed_layers),
            "manifold": mq,
            "routing": routed,
            "gate_i2s_hex": gate_hex,
            "note": note,
            "close": close_full[:16],
            "close_256": close_full,
        }


def selftest() -> Dict[str, Any]:
    pipe = TernaryPipeline()
    layers = {
        "wq": [((i % 5) - 2) * 0.4 for i in range(16)],
        "wk": [(((i * 3) % 5) - 2) * 0.4 for i in range(16)],
    }
    out = pipe.execute(layers, query=[((i % 5) - 2) * 0.4 for i in range(16)])
    assert out["manifold"]["svd_used"] is False
    assert out["routing"]["top_expert"] == "land_touring"
    assert out["routing"]["top_trit_gate"] == 1
    assert len(out["close"]) == 16
    return {"protocol": PROTOCOL, "selftest": "PASS", "top_expert": out["routing"]["top_expert"], "close": out["close"]}


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
        sys.exit(0)
    print(json.dumps(selftest(), indent=2))
