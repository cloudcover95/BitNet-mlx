# SPDX-License-Identifier: MIT
# path: BitNet-mlx/src/quantization/manifold_quantizer.py
#!/usr/bin/env python3
"""ManifoldFoldingQuantizer — direct Winsor-P95 junior_absmean / gamma ternary projection.

Defaults to zero-SVD canonical Winsor-P95 ``junior_absmean`` -> ``{-1, 0, +1}`` projection,
optional ``numpy`` (pure stdlib fallback when absent), and lazy MLX inspection (never
eagerly importing ``mlx.core`` when Metal is absent/hidden).
SVD remains strictly fail-closed behind ``JUNIOR_SVD=1`` and ``include_advanced=True``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - stdlib-only Python runtime
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

from bitnet_mlx.core.trit_pack_front import gamma_of, junior_absmean

logging.basicConfig(level=logging.INFO, format="[*] %(asctime)s - %(message)s")


def _active_mlx() -> Any:
    """Return loaded ``mlx.core`` module without crashing Metal-restricted sandboxes."""
    return sys.modules.get("mlx.core")


def _is_mlx_array(x: Any) -> bool:
    mx = _active_mlx()
    return mx is not None and isinstance(x, mx.array)


def _seq_shape(x: Any) -> Tuple[int, ...]:
    if isinstance(x, (list, tuple)):
        if not x:
            return (0,)
        return (len(x),) + _seq_shape(x[0])
    return ()


def _seq_flatten(x: Any) -> List[float]:
    if isinstance(x, (list, tuple)):
        out: List[float] = []
        for item in x:
            out.extend(_seq_flatten(item))
        return out
    return [float(x)]


def _seq_reshape(flat: List[float], shape: Tuple[int, ...]) -> Any:
    if not shape:
        return flat[0] if flat else 0.0
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [_seq_reshape(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _to_array(x: Any) -> Any:
    if HAS_NUMPY:
        if _is_mlx_array(x):
            return np.array(x, dtype=np.float64)
        return np.asarray(x, dtype=np.float64)
    if _is_mlx_array(x):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [(_to_array(item) if isinstance(item, (list, tuple)) else float(item)) for item in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    return [float(x)]


def _shape_of(arr: Any) -> Tuple[int, ...]:
    if HAS_NUMPY and isinstance(arr, np.ndarray):
        return tuple(int(d) for d in arr.shape)
    return _seq_shape(arr)


def _flatten_floats(arr: Any) -> List[float]:
    if HAS_NUMPY and isinstance(arr, np.ndarray):
        return [float(v) for v in arr.reshape(-1).tolist()]
    return _seq_flatten(arr)


def _wrap_like(flat: List[float], shape: Tuple[int, ...], like: Any = None) -> Any:
    mx = _active_mlx()
    if HAS_NUMPY:
        np_arr = np.asarray(flat, dtype=np.float64).reshape(shape)
        if mx is not None and (like is None or _is_mlx_array(like)):
            return mx.array(np_arr)
        return np_arr
    nested = _seq_reshape(flat, shape)
    if mx is not None and (like is None or _is_mlx_array(like)):
        return mx.array(nested)
    return nested


def junior_absmean_gamma_quantization(state: Any, *, winsor_p95: bool = True) -> Any:
    """Canonical Winsor-P95 ``junior_absmean`` / ``gamma`` projection to ``{-1, 0, +1}``."""
    arr = _to_array(state)
    shape = _shape_of(arr)
    flat = _flatten_floats(arr)
    res = gamma_of(flat) if winsor_p95 else junior_absmean(flat, winsor_p95=False)
    trits = [float(t) for t in res["trits"]]
    return _wrap_like(trits, shape, like=state)


def abs_mean_quantization(state: Any, epsilon: float = 1e-5, *, winsor_p95: bool = True) -> Any:
    """Quantize to ``{-1, 0, +1}`` (defaults to canonical Winsor-P95 ``junior_absmean``)."""
    if winsor_p95:
        return junior_absmean_gamma_quantization(state, winsor_p95=True)
    arr = _to_array(state)
    shape = _shape_of(arr)
    flat = _flatten_floats(arr)
    if not flat:
        return _wrap_like([], shape, like=state)
    scale = (sum(abs(v) for v in flat) / len(flat)) + epsilon
    quantized = [max(-1.0, min(1.0, float(round(v / scale)))) for v in flat]
    return _wrap_like(quantized, shape, like=state)


def fold_manifold(
    state: Any,
    output_dim: Optional[int] = None,
    include_advanced: bool = False,
    *,
    winsor_p95: bool = True,
) -> Dict[str, Any]:
    """Direct ternary projection path; SVD is gated strictly behind ``JUNIOR_SVD=1``."""
    arr = _to_array(state)
    shape = _shape_of(arr)
    flat = _flatten_floats(arr)
    ternary = junior_absmean_gamma_quantization(arr, winsor_p95=winsor_p95)
    meta = gamma_of(flat) if winsor_p95 else junior_absmean(flat, winsor_p95=False)

    result: Dict[str, Any] = {
        "ternary_embedding": _wrap_like(_flatten_floats(_to_array(ternary)), shape, like=state),
        "original_shape": shape,
        "method": "winsor_p95_junior_absmean" if winsor_p95 else "absmean",
        "cap": float(meta["cap"]),
        "gamma": float(meta.get("gamma", meta.get("scale", 0.0))),
        "svd_used": False,
    }

    svd_allowed = os.environ.get("JUNIOR_SVD") == "1"
    if include_advanced and output_dim is not None and len(shape) >= 2:
        if not svd_allowed:
            result["svd_skipped"] = True
            result["svd_reason"] = "JUNIOR_SVD!=1"
        elif not HAS_NUMPY:
            result["svd_skipped"] = True
            result["svd_reason"] = "numpy_absent"
        else:
            np_arr = np.asarray(arr, dtype=np.float64)
            U, S, Vt = np.linalg.svd(np_arr, full_matrices=False)
            k = min(output_dim, len(S))
            reduced = (U[:, :k] * S[:k]) @ Vt[:k, :]
            ternary_reduced = junior_absmean_gamma_quantization(reduced, winsor_p95=winsor_p95)
            result["reduced_ternary"] = _wrap_like(_flatten_floats(_to_array(ternary_reduced)), _shape_of(ternary_reduced), like=state)
            denom = float(np.sum(S)) or 1.0
            result["svd_energy"] = float(np.sum(S[:k]) / denom)
            result["svd_used"] = True

    if include_advanced:
        result["tda"] = compute_ternary_tda(ternary)
        result["persistence_signature"] = get_persistence_signature(ternary)

    return result


def compute_ternary_tda(ternary_tensor: Any) -> Dict[str, Any]:
    vals = [int(round(v)) for v in _flatten_floats(_to_array(ternary_tensor))]
    counts = Counter(vals)
    return {
        "betti_numbers": {"beta_0": len(counts)},
        "persistence": {str(k): float(counts[k]) for k in sorted(counts)},
    }


def get_persistence_signature(ternary_tensor: Any) -> Dict[str, Any]:
    tda = compute_ternary_tda(ternary_tensor)
    flat = _flatten_floats(_to_array(ternary_tensor))
    coherence = (sum(abs(v) for v in flat) / len(flat)) if flat else 0.0
    return {
        "signature": tda,
        "coherence": float(coherence),
    }


class ManifoldFoldingQuantizer:
    def __init__(self, output_dim: Optional[int] = None):
        self.output_dim = output_dim
        logging.info("ManifoldFoldingQuantizer initialized (winsor_p95 junior_absmean, JUNIOR_SVD gated)")

    def __call__(self, state: Any, include_advanced: bool = False) -> Dict[str, Any]:
        return fold_manifold(state, output_dim=self.output_dim, include_advanced=include_advanced)


_manifold_quantizer = ManifoldFoldingQuantizer()


def fold_manifold_full(state: Any) -> Dict[str, Any]:
    return _manifold_quantizer(state, include_advanced=True)
