#!/usr/bin/env python3
# filepath: src/bitnet_mlx/core/mem_ledger.py
# SPDX-License-Identifier: MIT
"""Core engine ledger alignment: inference-run records, registry32.

Aligns BitNet-mlx core workflows with goldend/web3node mem ledger:
juniorllm-inference-run/1 records, close-linked prev/close chain,
32 controlled inference variables, Flagstaff 6-vote pore.
Pure research tool, no UI. Protocol goldend-osai-omega/1, rate 0.05,
loopback only; mint/socket/fetch/model_pull/ue5_launch/ml_kem/train
all False hard. Candidates labelled, never defaults; sealed raise.
Deterministic seals: no wall-clock, no floats in record body.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
FLAGS = {"mint": False, "socket": False, "fetch": False,
         "model_pull": False, "ue5_launch": False, "ml_kem": False,
         "train": False}
MEM_REGISTRY32 = {'tile_size': (4, (2, 8), 'candidate', 'vault_array134 tile4 robust'), 'tile_offsets': ('0,2', ('0', '0,2', '0,1,2,3'), 'candidate', 'two-halves analogue offsets'), 'tile_alpha': (1, (1, 10), 'candidate', 'Laplace smoothing count'), 'survivors': (32, (8, 128), 'candidate', 'Betti survivor graph topN'), 'edge_key_thr': (0, (-320, 320), 'candidate', 'survivor edge key>thr'), 'b1_thr_mode': ('inner_median', ('inner_median',), 'candidate', 'threshold from inner-validation only'), 'margin_thr_mode': ('inner_median', ('inner_median',), 'candidate', 'threshold from inner-validation only'), 'gate320': (-320, (-320, -320), 'default', 'legacy scorer gate dim64, frozen'), 'scorer_policy': ('legacy_11dot_9ham', ('legacy_11dot_9ham', 'tanimoto_rerank_candidate', 'soft_meteor_candidate', 'tile_array_candidate'), 'default', 'candidates labelled, never default'), 'pore_votes': (6, (6, 6), 'default', 'Flagstaff 6-vote AND frozen'), 'confidence_temp_milli': (0, (0, 32000), 'candidate', '0=calibrate inner-val; else fixed T'), 'confidence_bins': (10, (5, 20), 'candidate', 'ECE reliability bins'), 'jepa_lambda_milli': (500, (500, 500), 'sealed', 'lambda0.5 candidate, seed4 NOT_RUN sealed'), 'seed4_status': ('NOT_RUN_SEALED', ('NOT_RUN_SEALED',), 'sealed', 'execution needs Cloud explicit word'), 'train': (False, (False,), 'sealed', 'train=false HARD'), 'model_pull': (False, (False,), 'sealed', 'model_pull=false HARD'), 'polyp_gate_mode': ('inner_median_retracted', ('inner_median_retracted',), 'candidate', 'retract thr inner-validation only'), 'polyp_unit': ('tile_position', ('tile_position',), 'candidate', 'one polyp per tile position per offset array'), 'skeleton_strut_min_weight': (8, (1, 128), 'candidate', 'co-survivor strut kept at weight>=min'), 'skeleton_passes': ('inner_then_heldout', ('inner_then_heldout',), 'candidate', 'skeleton secreted inner, read heldout'), 'bleach_loss_milli': (250, (0, 500), 'candidate', 'admin node-loss fraction simulated'), 'bleach_alert_milli': (700, (0, 1000), 'candidate', 'fragmented fraction alert threshold'), 'regrowth_recruit': (32, (0, 64), 'candidate', 'larval recruits beyond top32 survivors'), 'coral_policy': ('coral_candidate', ('coral_candidate',), 'candidate', 'candidate labelled, never default'), 'mem_chain_passes': (3, (1, 8), 'candidate', 'sequential train-eligible chain chunks'), 'mem_context_topk': (8, (1, 32), 'candidate', 'MemSys rerank context size'), 'mem_rerank_pool': (50, (8, 128), 'candidate', 'legacy STARS topN before Tanimoto rerank'), 'mem_longform_min_tokens': (1024, (0, 2048), 'candidate', 'long-form record threshold tokens_est'), 'mem_fusion_lambda_milli': (0, (0, 4000), 'candidate', '0=select inner-val; else fixed lambda'), 'mem_retrieval_policy': ('two_stage_tanimoto_candidate', ('two_stage_tanimoto_candidate',), 'candidate', 'MemSys 0.5315 candidate, never default'), 'mem_chain_anchor': ('canonical_ledger126_tip', ('canonical_ledger126_tip',), 'candidate', 'genesis prev_close anchor, drift labelled'), 'mem_policy': ('longchain_mem_candidate', ('longchain_mem_candidate',), 'candidate', 'candidate labelled, never default')}


class VariableViolation(RuntimeError):
    pass


def resolve_mem_vars(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    snap = {k: v[0] for k, v in MEM_REGISTRY32.items()}
    for k, val in (overrides or {}).items():
        if k not in MEM_REGISTRY32:
            raise VariableViolation(f"unknown inference variable {k!r}")
        default, allowed, label, _src = MEM_REGISTRY32[k]
        if label == "sealed" and val != default:
            raise VariableViolation(f"{k} sealed at {default!r}")
        if len(allowed) == 2 and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in allowed):
            if not (allowed[0] <= val <= allowed[1]):
                raise VariableViolation(f"{k}={val!r} outside {allowed}")
        elif val not in allowed:
            raise VariableViolation(f"{k}={val!r} not in {allowed}")
        snap[k] = val
    return snap


def flagstaff_route(votes: List[bool]) -> str:
    if len(votes) != 6:
        raise VariableViolation("Flagstaff pore requires exactly 6 votes")
    return "routed" if all(votes) else "abstain_labelled"


def emit_record(seq: int, prev_close: str, source: str,
                metrics_milli: Dict[str, int],
                variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    snap = resolve_mem_vars(variables)
    rec = {"schema": "juniorllm-inference-run/1", "seq": seq,
           "prev_close": prev_close, "source": source,
           "protocol": PROTOCOL, "rate": RATE, "bind_host": BIND_HOST,
           "flags": dict(FLAGS), "weights_state": "weights_absent",
           "track": "C_deterministic_labelled",
           "abstention": "weights_absent",
           "metrics_milli": dict(metrics_milli), "variables": snap,
           "variables_close": hashlib.sha256(json.dumps(
               snap, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16],
           "candidate_never_default": True}
    blob = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
    rec["close_256"] = hashlib.sha256(blob).hexdigest()
    rec["close"] = rec["close_256"][:16]
    return rec


def verify_chain(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    prev = records[0]["prev_close"] if records else "0" * 16
    for i, rec in enumerate(records):
        if rec["prev_close"] != prev:
            return {"ok": False, "entries": len(records), "first_bad": i}
        body = {k: v for k, v in rec.items() if k not in ("close", "close_256")}
        blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(blob).hexdigest()[:16] != rec["close"]:
            return {"ok": False, "entries": len(records), "first_bad": i}
        prev = rec["close"]
    return {"ok": True, "entries": len(records), "tip": prev}
