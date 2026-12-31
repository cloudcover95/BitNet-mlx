# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Local Zero-SVD (`JUNIOR_SVD=0`) Inference Kernel & Offline Consensus Node.

Aligned with `origin/main` `e964978` (sanitized exception string, zero raw traceback
leakage), `model_pull=False` (local `JUNIOR_GGUF` path only, zero remote Hub pulls),
and `JUNIOR_SVD=0` (uses `junior_absmean` gamma centroid energy by default instead of SVD).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from bitnet_mlx.core.trit_pack_front import junior_absmean, tanimoto_bitplane_score


class ProprietaryMathKernel:
    def __init__(self, h_bar_mkt: float = 0.01, nu: float = 1.0, lambda_: float = 2.0, eta: float = 0.01):
        self.h_bar_mkt = float(h_bar_mkt)
        self.nu = float(nu)
        self.lambda_ = float(lambda_)
        self.eta = float(eta)

    def compute_manifold_state(self, tensor_data: list) -> dict:
        import math
        import statistics

        rows = [[float(v) for v in r] for r in (tensor_data or []) if r]
        if not rows or len(rows[0]) < 2:
            return {"z_score": 0.0, "k_alpha": 0.0, "identity_drift": 0.0, "q_mark": 0.0, "svd_used": False}

        # Zero-SVD default (`JUNIOR_SVD=0`): centroid alignment via Winsor-P95 junior_absmean
        svd_used = False
        if os.environ.get("JUNIOR_SVD") == "1":
            import mlx.core as mx

            x_arr = mx.array(rows)
            x_centered = x_arr - mx.mean(x_arr, axis=1, keepdims=True)
            _u, _s, vt = mx.linalg.svd(x_centered)
            ident = mx.eye(vt.shape[0])
            identity_drift = float(mx.mean(mx.abs(ident - mx.matmul(vt.T, vt))).item())
            svd_used = True
        else:
            dim = len(rows[0])
            centroid = junior_absmean([statistics.fmean(r[j] for r in rows) for j in range(dim)])["trits"]
            scores = [tanimoto_bitplane_score(centroid, junior_absmean(r)["trits"])["J"] for r in rows]
            identity_drift = round(1.0 - max(0.0, statistics.fmean(scores)), 6)

        last_row = rows[-1]
        mu = statistics.fmean(last_row)
        var = statistics.fmean((x - mu) ** 2 for x in last_row)
        std = max(math.sqrt(var), 1e-8)
        z_last = (last_row[-1] - mu) / std
        returns = [(last_row[i] - last_row[i - 1]) / max(last_row[i - 1], 1e-8) for i in range(1, len(last_row))]
        base_vol = math.sqrt(statistics.fmean((r - statistics.fmean(returns)) ** 2 for r in returns)) if returns else 0.0
        tail_ret = returns[-10:]
        local_eta = (
            math.sqrt(statistics.fmean((r - statistics.fmean(tail_ret)) ** 2 for r in tail_ret)) if tail_ret else 0.0
        ) + self.eta
        momentum = returns[-1] if returns else 0.0
        nonlinear_growth = (self.lambda_ / 2.0) * (momentum * momentum)
        k_alpha = nonlinear_growth / (local_eta + 1e-8)
        q_mark = 1.0 - math.exp(-abs(z_last) * (local_eta / max(base_vol, self.h_bar_mkt)))
        return {
            "z_score": round(z_last, 6),
            "k_alpha": round(k_alpha, 6),
            "identity_drift": round(identity_drift, 6),
            "q_mark": round(q_mark, 6),
            "svd_used": svd_used,
        }


class SovereignBitNetInference:
    def __init__(self, model_path: Optional[str] = None, calibrate: bool = False):
        self.math_kernel = ProprietaryMathKernel()
        self.calibrator = None
        if calibrate:
            from .quantization_calibration import MLXQuantCalibrator

            self.calibrator = MLXQuantCalibrator()
        self.model = None
        self.tokenizer = None
        self.active = False

        local_path = model_path if model_path is not None else os.environ.get("JUNIOR_GGUF", "")
        if local_path:
            resolved = Path(local_path).expanduser()
            if resolved.exists():
                try:
                    import mlx_lm

                    self.model, self.tokenizer = mlx_lm.load(str(resolved))
                    self.active = True
                except Exception:
                    self.active = False

    def generate_consensus(self, ticker: str, raw_tensor: list) -> dict:
        start_t = time.time()
        state_matrix = self.math_kernel.compute_manifold_state(raw_tensor)

        if not self.active or self.model is None or self.tokenizer is None:
            return {"status": "FAULT", "error": "BitNet Offline", "model_pull": False, "math_state": state_matrix}

        prompt = (
            f"SYSTEM: You are the offline JuniorCloud consensus node.\n"
            f"USER: Analyze this state. Symbol: {ticker}. "
            f"Q-Mark: {state_matrix['q_mark']:.4f}. KPZ-Alpha: {state_matrix['k_alpha']:.4f}. "
            f"Identity Drift: {state_matrix['identity_drift']:.4f}.\n"
            f"ASSISTANT:"
        )

        try:
            import mlx_lm

            reasoning = mlx_lm.generate(
                self.model, self.tokenizer, prompt=prompt, max_tokens=64, verbose=False
            )
        except Exception:
            reasoning = "Inference failure: offline_or_runtime"

        return {
            "status": "SUCCESS",
            "ticker": ticker,
            "model_pull": False,
            "latency_ms": round((time.time() - start_t) * 1000, 2),
            "math_state": state_matrix,
            "bitnet_consensus": reasoning.strip(),
        }

    def calibrate_model_weights(self, weight_tensor: Any) -> Dict[str, Any]:
        if self.calibrator is None:
            vals = weight_tensor.tolist() if hasattr(weight_tensor, "tolist") else list(weight_tensor)
            return junior_absmean(vals, winsor_p95=True)
        return self.calibrator.calibrate_weights(weight_tensor, per_channel=True)
