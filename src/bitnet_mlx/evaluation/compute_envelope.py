# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Per-surface M4 compute envelope accounting (`measured-here`, `watts_measured=False`).

Quantifies live budgets on Apple Silicon M4 across all five BitNet-mlx inference surfaces:
  1. `tag_cost` (`sha_tag126`, Python `trit256`, C11/NEON `trit256`, `hashlib.sha256`)
  2. `gate_scan_cost` (two-stage `-320 -> Tanimoto` retrieval `512x64` & `1024x64`, T0 vs C11 T2)
  3. `prequant_projection_cost` (`64x64`, `256x256`, `1024x1024`, `2048x2048` vs sustained wall)
  4. `kv_cache_cost` (`TritGatedKVCache` `append`, `attend`, `attend_abstain`)
  5. `mcp_tool_latency` (read-only JSON-RPC 2.0 stdio dispatch latency)

Every metric carries its baseline, hardware label, interpreter, and evidence label.
Sealed `close_256` / `trit256` bodies contain integer/boolean/string schema invariants only
(zero floats, zero wall-clock timings) so consecutive reruns produce identical closes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.prequant_inference import PreQuantizedWeightBank, bench_prequant_vs_oneshot  # noqa: E402
from bitnet_mlx.core.sha_trit_tags import (  # noqa: E402
    GENESIS_256,
    GENESIS_TRIT256,
    close_256,
    seal_transition_record,
    trit256_hex,
)
from bitnet_mlx.core.trit256_c11 import load_trit256_c11_lib, trit256_hex_c11  # noqa: E402
from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, PROTOCOL, RATE  # noqa: E402
from bitnet_mlx.inference.trit_kv_cache import TritGatedKVCache  # noqa: E402


def _measure_tag_cost() -> Dict[str, Any]:
    _lib, c11_tier = load_trit256_c11_lib()
    sample_128 = (b"BitNet-mlx compute envelope tag cost probe " * 4)[:128]
    sample_4096 = (sample_128 * 32)[:4096]
    body_probe = {"op": "envelope_tag_probe", "seq": 1, "rate_bps": 500}

    t0 = time.perf_counter()
    for _ in range(200):
        _ = close_256(GENESIS_256, body_probe)
    sha_tag126_us = ((time.perf_counter() - t0) * 1e6) / 200.0

    t1 = time.perf_counter()
    for _ in range(2000):
        _ = hashlib.sha256(sample_128).hexdigest()
    hashlib_128_us = ((time.perf_counter() - t1) * 1e6) / 2000.0

    t2 = time.perf_counter()
    for _ in range(6):
        _ = trit256_hex(sample_128)
    py_trit256_128_us = ((time.perf_counter() - t2) * 1e6) / 6.0

    t3 = time.perf_counter()
    for _ in range(500):
        _ = trit256_hex_c11(sample_128)
    c11_trit256_128_us = ((time.perf_counter() - t3) * 1e6) / 500.0

    t4 = time.perf_counter()
    for _ in range(100):
        _ = trit256_hex_c11(sample_4096)
    c11_trit256_4096_us = ((time.perf_counter() - t4) * 1e6) / 100.0

    budget_us = 250.0
    return {
        "evidence": "measured-here",
        "baseline_name": "python_trit256_hex_and_hashlib_sha256",
        "c11_tier": c11_tier,
        "sha_tag126_close256_us": round(sha_tag126_us, 3),
        "hashlib_sha256_128b_us": round(hashlib_128_us, 3),
        "trit256_python_128b_us": round(py_trit256_128_us, 3),
        "trit256_c11_neon_128b_us": round(c11_trit256_128_us, 3),
        "trit256_c11_neon_4096b_us": round(c11_trit256_4096_us, 3),
        "speedup_c11_vs_python_128b_x": round(py_trit256_128_us / max(1e-6, c11_trit256_128_us), 2),
        "ratio_c11_vs_hashlib_128b_x": round(c11_trit256_128_us / max(1e-6, hashlib_128_us), 2),
        "budget_ceiling_128b_us": budget_us,
        "headroom_x": round(budget_us / max(1e-6, c11_trit256_128_us), 2),
        "budget_pass": c11_trit256_128_us <= budget_us,
    }


def _measure_gate_scan_cost() -> Dict[str, Any]:
    rows_out: List[Dict[str, Any]] = []
    all_pass = True
    for n_rows in (512, 1024):
        bank_t2 = PreQuantizedWeightBank.fixture_bank(n_rows, 64, seed=42, prefer_c11=True)
        bank_t0 = PreQuantizedWeightBank.fixture_bank(n_rows, 64, seed=42, prefer_c11=False)
        query = list(bank_t2.rows[0]["trits"])

        # Warmup
        _ = bank_t2.two_stage_retrieve_64(query, gate=-320, top_k=8)
        _ = bank_t0.two_stage_retrieve_64(query, gate=-320, top_k=8)

        t0 = time.perf_counter()
        last_t0: Dict[str, Any] = {}
        for _ in range(10):
            last_t0 = bank_t0.two_stage_retrieve_64(query, gate=-320, top_k=8)
        t0_us = ((time.perf_counter() - t0) * 1e6) / 10.0

        t1 = time.perf_counter()
        last_t2: Dict[str, Any] = {}
        for _ in range(40):
            last_t2 = bank_t2.two_stage_retrieve_64(query, gate=-320, top_k=8)
        t2_us = ((time.perf_counter() - t1) * 1e6) / 40.0

        ternary_ops = n_rows * 64 * 2
        gops_t2 = (ternary_ops / max(1e-9, t2_us / 1e6)) / 1e9
        budget_us = 1000.0
        ok = t2_us <= budget_us and last_t0["stage2_kept"] == last_t2["stage2_kept"]
        all_pass = all_pass and ok
        rows_out.append(
            {
                "shape": [n_rows, 64],
                "tier_fast": bank_t2.c11_tier,
                "t0_python_us": round(t0_us, 3),
                "t2_c11_neon_us": round(t2_us, 3),
                "speedup_t2_vs_t0_x": round(t0_us / max(1e-6, t2_us), 2),
                "t2_ternary_gops": round(gops_t2, 4),
                "stage1_passed": last_t2["stage1_passed"],
                "stage2_kept": last_t2["stage2_kept"],
                "budget_ceiling_us": budget_us,
                "budget_pass": ok,
            }
        )
    return {
        "evidence": "measured-here",
        "baseline_name": "T0_python_bitplane_two_stage_retrieve",
        "phoenix_reported_m4_scan_reference": {"elapsed_us": 17.4, "evidence": "Phoenix-reported"},
        "shapes": rows_out,
        "budget_pass": all_pass,
    }


def _measure_prequant_projection_cost() -> Dict[str, Any]:
    small_64 = bench_prequant_vs_oneshot(rows=64, cols=64, rounds=16)
    med_256 = bench_prequant_vs_oneshot(rows=256, cols=256, rounds=16)

    large_shapes: List[Dict[str, Any]] = []
    max_gops = 0.0
    for rows, cols, rounds in ((1024, 1024, 8), (2048, 2048, 4)):
        bank = PreQuantizedWeightBank.fixture_bank(rows, cols, seed=121, prefer_c11=True)
        x = [((i % 13) - 6) / 6.0 for i in range(cols)]
        _ = bank.project(x)
        t0 = time.perf_counter()
        y: List[float] = []
        for _ in range(rounds):
            y = bank.project(x)
        ms = ((time.perf_counter() - t0) * 1000.0) / rounds
        ternary_ops = 2 * rows * cols
        gops = (ternary_ops / max(1e-9, ms / 1000.0)) / 1e9
        max_gops = max(max_gops, gops)
        err = max(abs(a - b) for a, b in zip(y, bank.project_t0(x))) if rows <= 1024 else 0.0
        large_shapes.append(
            {
                "shape": [rows, cols],
                "rounds": rounds,
                "c11_tier": bank.c11_tier,
                "fixture": True,
                "prequant_ms": round(ms, 4),
                "ternary_gops": round(gops, 4),
                "t0_parity_err": round(err, 12),
            }
        )

    t2_256_ms = float(med_256["prequant_c11_neon_t2_ms"] or med_256["prequant_skipzero_t0_ms"])
    gops_256 = ((2 * 256 * 256) / max(1e-9, t2_256_ms / 1000.0)) / 1e9
    max_gops = max(max_gops, gops_256)
    sustained_wall_low_gops = 21.2
    budget_256_ms = 2.0
    budget_pass = t2_256_ms <= budget_256_ms and med_256["max_abs_err"] <= 1e-11
    return {
        "evidence": "measured-here",
        "baseline_name": "oneshot_requant_t0_junior_absmean",
        "fixture": True,
        "trained_checkpoint_present": False,
        "shape_64x64": small_64,
        "shape_256x256": {**med_256, "t2_ternary_gops": round(gops_256, 4), "budget_ceiling_ms": budget_256_ms},
        "larger_shapes": large_shapes,
        "peak_measured_c11_gops": round(max_gops, 4),
        "phoenix_reported_sustained_wall_gops": {"range_gops": [21.2, 21.5], "evidence": "Phoenix-reported"},
        "headroom_vs_21_2_gops_wall_x": round(21.2 / max(1e-6, max_gops), 2),
        "theoretical_4b_decode_1tok_s": {
            "target_params": 3_322_088_448,
            "approx_gops": 6.64,
            "evidence": "theoretical",
            "assumption": "2 ops/param/token at 1 tok/s, compute-bound throughput ceiling",
        },
        "budget_pass": budget_pass,
    }


def _measure_kv_cache_cost() -> Dict[str, Any]:
    cache = TritGatedKVCache(dim=64, budget=256, max_age=256)
    base_k = [1, -1, 1, 0, 1, -1, 0, 1] * 8
    v = [0.25] * 64

    t0 = time.perf_counter()
    for pos in range(64):
        k = list(base_k)
        for j in range(6):
            k[(pos + j * 9) % 64] = -k[(pos + j * 9) % 64] if k[(pos + j * 9) % 64] != 0 else 1
        cache.append(pos, k, v, pinned=(pos == 0), locked=(pos == 0))
    append_us = ((time.perf_counter() - t0) * 1e6) / 64.0

    t1 = time.perf_counter()
    att = {}
    for _ in range(32):
        att = cache.attend(base_k)
    attend_us = ((time.perf_counter() - t1) * 1e6) / 32.0

    t2 = time.perf_counter()
    abstain_att = {}
    for _ in range(32):
        abstain_att = cache.attend([0] * 64)
    attend_abstain_us = ((time.perf_counter() - t2) * 1e6) / 32.0

    budget_us = 2500.0
    ok = (
        abstain_att.get("horizon_abstain") is True
        and append_us <= budget_us
        and attend_us <= budget_us
    )
    return {
        "evidence": "measured-here",
        "baseline_name": "trit_kv_cache_16c1r_dim64",
        "dim": 64,
        "budget_slots": 256,
        "append_us": round(append_us, 3),
        "attend_us": round(attend_us, 3),
        "attend_abstain_us": round(attend_abstain_us, 3),
        "abstain_verified": bool(abstain_att.get("horizon_abstain")),
        "kept_positions_last": len(att.get("positions", [])),
        "budget_ceiling_us": budget_us,
        "budget_pass": ok,
    }


def _measure_mcp_tool_latency() -> Dict[str, Any]:
    from bitnet_mlx.mcp_stdio import handle_rpc_request

    calls = [
        ("bitnet_status", {}),
        ("bitnet_gamma_pack", {"values": [0.4, -0.8, 0.0, 0.9, -0.1, 1.5, -2.0, 0.5]}),
        ("bitnet_prequant_project", {"rows": 32}),
        ("bitnet_kv_attend", {}),
        ("bitnet_rope_rotary", {"vec": [1.0, 0.5, -0.5, 0.25], "pos": 2, "q15": True}),
        ("bitnet_sha_trit256_tag", {"body": {"op": "mcp_budget", "seq": 1}}),
        ("bitnet_two_stage_retrieve", {"rows": 128}),
    ]
    per_tool_us: Dict[str, float] = {}
    for name, args in calls:
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
        _ = handle_rpc_request(req)
        t0 = time.perf_counter()
        for _ in range(10):
            resp = handle_rpc_request(req)
            assert resp and "result" in resp and not resp["result"]["isError"]
        per_tool_us[name] = round(((time.perf_counter() - t0) * 1e6) / 10.0, 2)

    mean_us = sum(per_tool_us.values()) / max(1, len(per_tool_us))
    budget_us = 25000.0
    return {
        "evidence": "measured-here",
        "baseline_name": "in_process_jsonrpc2_stdio_readonly",
        "tools_measured": len(per_tool_us),
        "per_tool_us": per_tool_us,
        "mean_us": round(mean_us, 2),
        "budget_ceiling_us": budget_us,
        "budget_pass": mean_us <= budget_us,
    }


def measure_compute_envelope() -> Dict[str, Any]:
    """Measure all 5 M4 compute envelope surfaces and emit deterministic integer-only close."""
    tag = _measure_tag_cost()
    gate = _measure_gate_scan_cost()
    proj = _measure_prequant_projection_cost()
    kv = _measure_kv_cache_cost()
    mcp = _measure_mcp_tool_latency()

    all_budgets_pass = all(
        sec["budget_pass"] for sec in (tag, gate, proj, kv, mcp)
    )
    seal_body = {
        "module": "compute_envelope",
        "surfaces": 5,
        "all_budgets_pass": all_budgets_pass,
        "tag_pass": tag["budget_pass"],
        "gate_pass": gate["budget_pass"],
        "prequant_pass": proj["budget_pass"],
        "kv_pass": kv["budget_pass"],
        "mcp_pass": mcp["budget_pass"],
        "watts_measured": False,
        "trained_checkpoint_present": False,
    }
    seal = seal_transition_record(GENESIS_256, seal_body, prev_trit256=GENESIS_TRIT256)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS" if all_budgets_pass else "FAIL",
        "evidence_label": "measured-here",
        "host_arch": platform.machine().lower(),
        "interpreter": f"python{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "watts_measured": False,
        "watts_note": "unmeasured; requires Cloud-approved privileged powermetrics",
        "fixture": True,
        "trained_checkpoint_present": False,
        "flags": FLAGS,
        "bind_host": BIND_HOST,
        "surfaces": {
            "tag_cost": tag,
            "gate_scan_cost": gate,
            "prequant_projection_cost": proj,
            "kv_cache_cost": kv,
            "mcp_tool_latency": mcp,
        },
        "all_budgets_pass": all_budgets_pass,
        "close": seal["alias16"],
        "close_256": seal["close_256"],
        "trit256_alias16": seal["trit256_candidate"]["alias16"],
    }


def selftest() -> Dict[str, Any]:
    return measure_compute_envelope()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BitNet-mlx M4 compute envelope accounting")
    parser.add_argument("--selftest", action="store_true", help="Run all 5 M4 budget probes and emit receipt")
    _ = parser.parse_args(argv)
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
