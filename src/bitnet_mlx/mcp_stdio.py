# SPDX-License-Identifier: MIT
"""Read-only JSON-RPC 2.0 MCP stdio server for BitNet-mlx & local web3node compute.

Matches the JuniorMCP read-only surface contract:
- read_only = True, write_tools = []
- Loopback / stdio only (bind=127.0.0.1 contract, socket=False, mint=False, model_pull=False)
- Exposes all 13 modernized ternary / web3node inference tools with fail-closed validation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_SRC_ROOT = Path(__file__).resolve().parents[1]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from bitnet_mlx.core.gaia_receipt import gaia_receipt_v126
from bitnet_mlx.core.prequant_inference import (
    PreQuantizedWeightBank,
    bench_prequant_vs_oneshot,
)
from bitnet_mlx.core.rope_rotary import (
    angle_table_q15,
    rope_rotate,
    rope_rotate_q15,
)
from bitnet_mlx.core.sha_trit_tags import (
    GENESIS_256,
    GENESIS_TRIT256,
    alias16,
    close_256,
    measure_trit256_avalanche_and_bias,
    seal_transition_record,
    trit256_close,
)
from bitnet_mlx.core.trit_pack_front import (
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    WIRE_MATH,
    capped_sum_pair,
    gamma_of,
    merge_gamma_pairs,
    pack_i2s_hex,
    pack_i2s_ms_hex,
    tanimoto_bitplane_score,
    unpack_i2s_strict,
)
from bitnet_mlx.inference.trit_kv_cache import (
    TritGatedKVCache,
)
from bitnet_mlx.web3node_platform import (
    MCE_STRANDS,
    ROUTING_FAMILY,
    THEORETICAL_SCALING_ROOFLINE,
    VIEWPORTS,
    JuniorBitNetFieldReason,
    JuniorGuard,
    parity_health_gate,
    probe_mlx_subprocess,
)

SERVER_INFO = {
    "name": "bitnet-mlx-trit-mcp",
    "version": "1.2.0",
    "protocol": PROTOCOL,
    "readOnly": True,
    "writeTools": [],
}
PROTOCOL_VERSION = "2024-11-05"
WRITE_TOOLS: List[str] = []
READ_ONLY = True


def _tool_bitnet_status(args: Dict[str, Any]) -> Dict[str, Any]:
    bank = PreQuantizedWeightBank.fixture_bank(16, 16, seed=121, prefer_c11=True, label="status_probe")
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "wire_math": WIRE_MATH,
        "read_only": READ_ONLY,
        "write_tools": list(WRITE_TOOLS),
        "routing_family": list(ROUTING_FAMILY),
        "mce_strands": list(MCE_STRANDS),
        "viewports": list(VIEWPORTS),
        "flags": dict(FLAGS),
        "trained_checkpoint_present": False,
        "private_overlay_present": False,
        "watts_measured": False,
        "bank_tier": bank.c11_tier,
        "c11_loaded": bank.c11_loaded,
        "mlx_probe": probe_mlx_subprocess(),
    }


def _tool_bitnet_gamma_pack(args: Dict[str, Any]) -> Dict[str, Any]:
    values = [float(v) for v in args.get("values", [0.4, -0.8, 0.0, 0.9, -0.1, 1.5, -2.0, 0.5])]
    if not values:
        raise ValueError("values must be non-empty")
    res = gamma_of(values)
    trits = list(res["trits"])
    gaia_hex = pack_i2s_hex(trits)
    rail = str(args.get("rail", "gaia")).lower()
    if rail not in ("gaia", "ms"):
        raise ValueError("rail must be 'gaia' or 'ms'")
    ms_hex = pack_i2s_ms_hex(trits)
    roundtrip = unpack_i2s_strict(ms_hex if rail == "ms" else gaia_hex, len(trits), rail=rail)
    out: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "wire_math": WIRE_MATH,
        "cap": res["cap"],
        "gamma": res["gamma"],
        "thresh": res["thresh"],
        "active": res["active"],
        "trits": trits,
        "gaia_i2s_hex": gaia_hex,
        "ms_export_hex_labelled": ms_hex,
        "roundtrip_exact": roundtrip == trits,
    }
    other = args.get("other_values")
    if other is not None:
        other_vals = [float(v) for v in other]
        other_g = gamma_of(other_vals)
        common_cap = max(float(res["cap"]), float(other_g["cap"]))
        pair_a = capped_sum_pair(values, common_cap)
        pair_b = capped_sum_pair(other_vals, common_cap)
        merged = merge_gamma_pairs([pair_a, pair_b])
        full_set = gamma_of(values + other_vals)
        out["l4_merge"] = {
            "common_cap": common_cap,
            "merged_gamma": merged,
            "full_set_gamma": full_set["gamma"],
            "merge_abs_err": abs(merged - float(full_set["gamma"])),
        }
    return out


def _tool_bitnet_prequant_project(args: Dict[str, Any]) -> Dict[str, Any]:
    rows = int(args.get("rows", 32))
    x = [float(v) for v in args.get("x", [((i % 7) - 3) / 3.0 for i in range(32)])]
    if rows <= 0 or rows > 1024 or not x or len(x) > 1024:
        raise ValueError("rows and len(x) must be in 1..1024")
    seed = int(args.get("seed", 121))
    prefer_c11 = bool(args.get("prefer_c11", True))
    bank = PreQuantizedWeightBank.fixture_bank(rows, len(x), seed=seed, prefer_c11=prefer_c11, label="mcp_prequant")
    logits = bank.project(x)
    t0_logits = bank.project_t0(x)
    max_abs_err = max((abs(a - b) for a, b in zip(logits, t0_logits)), default=0.0)
    return {
        "protocol": PROTOCOL,
        "fixture": True,
        "metadata": bank.metadata(),
        "logits": logits,
        "max_abs_err_vs_t0": max_abs_err,
    }


def _tool_bitnet_kv_attend(args: Dict[str, Any]) -> Dict[str, Any]:
    query = [int(v) if int(v) == v and abs(v) <= 1 else float(v) for v in args.get("query", [1, -1, 1, 0, 1, -1, 0, 1] * 2)]
    if not query:
        raise ValueError("query must be non-empty")
    dim = len(query)
    budget = int(args.get("budget", 16))
    max_age = args.get("max_age")
    cache = TritGatedKVCache(dim=dim, budget=budget, max_age=int(max_age) if max_age is not None else None)
    entries = args.get("entries")
    if not entries:
        entries = [
            {"pos": 0, "k": [1 if (i % 2 == 0) else -1 for i in range(dim)], "v": [0.5 if i == 0 else 0.0 for i in range(dim)], "pinned": True, "locked": True},
            {"pos": 1, "k": query, "v": [1.0 if i == 1 else 0.0 for i in range(dim)], "pinned": False, "locked": False},
            {"pos": 2, "k": query, "v": [2.0 if i == 1 else 0.0 for i in range(dim)], "pinned": False, "locked": False},
        ]
    for item in entries:
        cache.append(
            pos=int(item["pos"]),
            k_trits_or_floats=item["k"],
            v_floats=[float(v) for v in item["v"]],
            pinned=bool(item.get("pinned", False)),
            locked=bool(item.get("locked", False)),
        )
    cull_info = cache.cull(query)
    attend_info = cache.attend(query)
    return {
        "protocol": PROTOCOL,
        "cull": cull_info,
        "attend": attend_info,
    }


def _tool_bitnet_rope_rotary(args: Dict[str, Any]) -> Dict[str, Any]:
    vec = [float(v) for v in args.get("vec", [1.0, 0.5, -0.5, 0.25])]
    if not vec or len(vec) % 2 != 0:
        raise ValueError("vec must have non-empty even length")
    pos = int(args.get("pos", 1))
    base = float(args.get("base", 10000.0))
    use_q15 = bool(args.get("q15", False))
    if use_q15:
        q15_vec = [int(round(v * 1024)) for v in vec]
        table = angle_table_q15(len(vec), max(pos + 1, 2), base=base)
        rotated_q15 = rope_rotate_q15(q15_vec, pos, table)
        return {
            "protocol": PROTOCOL,
            "mode": "q15_fixed_point",
            "pos": pos,
            "rotated_q15": rotated_q15,
            "runtime_floats": 0,
        }
    rotated = rope_rotate(vec, pos=pos, base=base)
    return {
        "protocol": PROTOCOL,
        "mode": "canonical_float",
        "pos": pos,
        "rotated": rotated,
    }


def _tool_bitnet_sha_trit256_tag(args: Dict[str, Any]) -> Dict[str, Any]:
    body = args.get("body", {"op": "mcp_tag_probe", "rate": RATE})
    prev_256 = str(args.get("prev_256", GENESIS_256))
    prev_trit256 = str(args.get("prev_trit256", GENESIS_TRIT256))
    sealed = seal_transition_record(prev_256, body, prev_trit256=prev_trit256)
    receipt = gaia_receipt_v126(body, prev_256=prev_256, prev_trit256=prev_trit256)
    return {
        "protocol": PROTOCOL,
        "sealed": sealed,
        "receipt": receipt,
        "trit256_status": "candidate_non_cryptographic",
    }


def _tool_bitnet_two_stage_retrieve(args: Dict[str, Any]) -> Dict[str, Any]:
    query_trits = [int(v) for v in args.get("query_trits", [1 if (i % 3 != 2) else -1 for i in range(64)])]
    rows = int(args.get("rows", 128))
    gate = int(args.get("gate", -320))
    top_k = int(args.get("top_k", 8))
    if not query_trits or rows <= 0 or rows > 2048:
        raise ValueError("invalid query_trits or rows")
    bank = PreQuantizedWeightBank.fixture_bank(rows, len(query_trits), seed=121, prefer_c11=True, label="mcp_retrieve")
    return bank.two_stage_retrieve_64(query_trits, gate=gate, top_k=top_k, dual_parity=True)


def _tool_bitnet_web3node_workbench(args: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(args.get("prompt", "analyze SOL kinetic trajectory in 5 viewport lens"))
    strand = str(args.get("strand", "portal.core"))
    prices = tuple(float(v) for v in args.get("prices", (100.0, 100.8, 101.4, 101.1, 102.0, 102.6, 102.9, 103.5)))
    volumes = tuple(float(v) for v in args.get("volumes", (900.0, 920.0, 940.0, 910.0, 980.0, 1010.0, 1040.0, 1090.0)))
    reasoner = JuniorBitNetFieldReason()
    result = reasoner.reason(prompt, prices=prices, volumes=volumes, strand=strand)
    result["parity_health"] = parity_health_gate()
    return result


def _tool_bitnet_gguf_probe(args: Dict[str, Any]) -> Dict[str, Any]:
    raw_path = str(args.get("path", "") or os.environ.get("JUNIOR_GGUF", "")).strip()
    if any(raw_path.lower().startswith(p) for p in ("http://", "https://", "hf://", "ftp://")):
        raise ValueError("remote model URL rejected (model_pull=False)")
    if not raw_path:
        return {
            "protocol": PROTOCOL,
            "present": False,
            "model_pull": False,
            "trained_checkpoint_present": False,
            "reason": "no_local_gguf_staged",
        }
    p = Path(raw_path).expanduser()
    if not p.is_file():
        return {
            "protocol": PROTOCOL,
            "present": False,
            "path": str(p),
            "model_pull": False,
            "trained_checkpoint_present": False,
            "reason": "local_gguf_not_found",
        }
    with p.open("rb") as fh:
        hdr = fh.read(24)
    if len(hdr) < 24 or hdr[:4] != b"GGUF":
        raise ValueError("invalid GGUF header magic")
    version, tensor_count, kv_count = struct.unpack("<IQQ", hdr[4:24])
    return {
        "protocol": PROTOCOL,
        "present": True,
        "path": str(p),
        "model_pull": False,
        "gguf_version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "size_bytes": int(p.stat().st_size),
    }


def _tool_bitnet_bench_measured(args: Dict[str, Any]) -> Dict[str, Any]:
    rows = int(args.get("rows", 64))
    cols = int(args.get("cols", 64))
    rounds = int(args.get("rounds", 8))
    if rows <= 0 or rows > 512 or cols <= 0 or cols > 512 or rounds <= 0 or rounds > 64:
        raise ValueError("bench bounds: rows,cols in 1..512, rounds in 1..64")
    measured = bench_prequant_vs_oneshot(rows=rows, cols=cols, rounds=rounds)
    avalanche = measure_trit256_avalanche_and_bias(flips=24)
    return {
        "protocol": PROTOCOL,
        "watts_measured": False,
        "trained_checkpoint_present": False,
        "measured_prequant": measured,
        "measured_trit256": avalanche,
        "theoretical_scaling": THEORETICAL_SCALING_ROOFLINE,
    }


TOOL_REGISTRY: List[Tuple[str, str, Dict[str, Any], Callable[[Dict[str, Any]], Dict[str, Any]]]] = [
    (
        "bitnet_status",
        "Inspect read-only BitNet-mlx / web3node protocol status, safety flags, MCE strands, and active compute tier.",
        {"type": "object", "properties": {}},
        _tool_bitnet_status,
    ),
    (
        "bitnet_gamma_pack",
        "Quantize floats via canonical Winsor-P95 junior_absmean / gamma, pack Gaia I2_S (0x24) and labelled MS export (0x49), and optionally verify L4 shard merge.",
        {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "number"}},
                "other_values": {"type": "array", "items": {"type": "number"}},
                "rail": {"type": "string", "enum": ["gaia", "ms"]},
            },
        },
        _tool_bitnet_gamma_pack,
    ),
    (
        "bitnet_prequant_project",
        "Project an input vector using pre-quantized Gaia I2_S fixture weights (PreQuantizedWeightBank) and compare against Python T0 reference.",
        {
            "type": "object",
            "properties": {
                "x": {"type": "array", "items": {"type": "number"}},
                "rows": {"type": "integer"},
                "seed": {"type": "integer"},
                "prefer_c11": {"type": "boolean"},
            },
        },
        _tool_bitnet_prequant_project,
    ),
    (
        "bitnet_kv_attend",
        "Run trit-gated KV cache culling (D <= 1/20, Flagstaff 6-vote pins, lossy cold tier) and attention with explicit horizon abstention.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "array", "items": {"type": "number"}},
                "entries": {"type": "array", "items": {"type": "object"}},
                "budget": {"type": "integer"},
                "max_age": {"type": "integer"},
            },
        },
        _tool_bitnet_kv_attend,
    ),
    (
        "bitnet_rope_rotary",
        "Apply canonical RoPE rotary embedding (float or precomputed fixed-point Q15 table with zero runtime float).",
        {
            "type": "object",
            "properties": {
                "vec": {"type": "array", "items": {"type": "number"}},
                "pos": {"type": "integer"},
                "base": {"type": "number"},
                "q15": {"type": "boolean"},
            },
        },
        _tool_bitnet_rope_rotary,
    ),
    (
        "bitnet_sha_trit256_tag",
        "Seal a deterministic ledger transition with full close_256, display alias16, arc_key_16, and non-cryptographic trit256 candidate tag (rejecting wall-clock keys and alias16 prev).",
        {
            "type": "object",
            "properties": {
                "body": {"type": ["object", "array", "string"]},
                "prev_256": {"type": "string"},
                "prev_trit256": {"type": "string"},
            },
        },
        _tool_bitnet_sha_trit256_tag,
    ),
    (
        "bitnet_two_stage_retrieve",
        "Run MemSys-style two-stage retrieval: -320 ternary gate followed by dual-parity Tanimoto bitplane rerank.",
        {
            "type": "object",
            "properties": {
                "query_trits": {"type": "array", "items": {"type": "integer"}},
                "rows": {"type": "integer"},
                "gate": {"type": "integer"},
                "top_k": {"type": "integer"},
            },
        },
        _tool_bitnet_two_stage_retrieve,
    ),
    (
        "bitnet_web3node_workbench",
        "Evaluate a prompt and series through JuniorGuard, 7strand MCE qualification, TOP-3 stellations, rain conservation, omni kinematics, and Flagstaff 6-vote Gaia receipt.",
        {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "strand": {"type": "string"},
                "prices": {"type": "array", "items": {"type": "number"}},
                "volumes": {"type": "array", "items": {"type": "number"}},
            },
        },
        _tool_bitnet_web3node_workbench,
    ),
    (
        "bitnet_gguf_probe",
        "Inspect local GGUF header metadata (read-only; model_pull=False; rejects remote URLs).",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
        },
        _tool_bitnet_gguf_probe,
    ),
    (
        "bitnet_bench_measured",
        "Run live M4 Air micro-benchmarks comparing PreQuantizedWeightBank against named oneshot_requant_t0_junior_absmean baseline alongside trit256 avalanche check.",
        {
            "type": "object",
            "properties": {
                "rows": {"type": "integer"},
                "cols": {"type": "integer"},
                "rounds": {"type": "integer"},
            },
        },
        _tool_bitnet_bench_measured,
    ),
    (
        "bitnet_trit256_c11_score",
        "Compute direct byte-level C11/ARM64 NEON trit256 content tags and manifest close anchored to pack_close_256 (read-only).",
        {
            "type": "object",
            "properties": {
                "entries": {"type": "array", "items": {"type": "object"}},
                "pack_close_256": {"type": "string"},
            },
        },
        lambda args: _tool_bitnet_trit256_c11_score(args),
    ),
    (
        "bitnet_compute_envelope",
        "Measure M4 per-surface compute envelope budgets across tag, gate_scan, prequant, kv_cache, and mcp tools (read-only).",
        {"type": "object", "properties": {}},
        lambda args: _tool_bitnet_compute_envelope(args),
    ),
    (
        "bitnet_v00_package_status",
        "Inspect JuniorGOOS v00 lean headless research package status, MIT/zero-base-deps invariants, and lean6 content close.",
        {"type": "object", "properties": {}},
        lambda args: _tool_bitnet_v00_package_status(args),
    ),
]


def _tool_bitnet_trit256_c11_score(args: Dict[str, Any]) -> Dict[str, Any]:
    from bitnet_mlx.core.trit256_c11 import score_pack_bytes

    pack_close = str(args.get("pack_close_256", GENESIS_256))
    raw_entries = args.get("entries")
    if not raw_entries:
        entries = [("probe.txt", b"BitNet-mlx C11 NEON byte pack score probe")]
    else:
        entries = []
        for item in raw_entries:
            p_str = str(item["path"])
            if "hex" in item:
                data_b = bytes.fromhex(str(item["hex"]))
            else:
                data_b = str(item.get("text", "")).encode("utf-8")
            entries.append((p_str, data_b))
    return score_pack_bytes(entries, pack_close_256=pack_close)


def _tool_bitnet_compute_envelope(_args: Dict[str, Any]) -> Dict[str, Any]:
    from bitnet_mlx.evaluation.compute_envelope import measure_compute_envelope

    return measure_compute_envelope()


def _tool_bitnet_v00_package_status(_args: Dict[str, Any]) -> Dict[str, Any]:
    from bitnet_mlx.package_status import package_status

    return package_status()

_TOOL_MAP = {name: handler for name, _desc, _schema, handler in TOOL_REGISTRY}


def list_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": name,
            "description": desc,
            "annotations": {"readOnlyHint": True, "destructiveHint": False},
            "inputSchema": schema,
        }
        for name, desc, schema, _handler in TOOL_REGISTRY
    ]


def handle_rpc_request(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = payload.get("id")
    method = payload.get("method")
    params = payload.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": dict(SERVER_INFO),
            },
        }
    if method in ("notifications/initialized", "initialized"):
        return None
    if method == "ping":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"status": "ok", "protocol": PROTOCOL, "read_only": READ_ONLY},
        }
    if method in ("tools/list", "list_tools"):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": list_tools()},
        }
    if method in ("tools/call", "call_tool"):
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        if name not in _TOOL_MAP:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown read-only tool: {name}"},
            }
        try:
            out = _TOOL_MAP[name](dict(args))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}],
                    "structuredContent": out,
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        else:
            resp = handle_rpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def run_selftest() -> Dict[str, Any]:
    init_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp and init_resp["result"]["serverInfo"]["readOnly"] is True
    assert handle_rpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    ping_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp and ping_resp["result"]["read_only"] is True
    tools_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert tools_resp and len(tools_resp["result"]["tools"]) == 13

    call_results: Dict[str, Any] = {}
    sample_args: Dict[str, Dict[str, Any]] = {
        "bitnet_gamma_pack": {"values": [0.4, -0.8, 0.0, 0.9, -0.1, 1.5, -2.0, 0.5], "other_values": [0.2, -0.3, 0.7, -0.4]},
        "bitnet_rope_rotary": {"vec": [1.0, 0.5, -0.5, 0.25], "pos": 2, "q15": True},
        "bitnet_kv_attend": {"query": [1, -1, 1, 0, 1, -1, 0, 1] * 2},
    }
    for idx, (tool_name, _desc, _schema, _handler) in enumerate(TOOL_REGISTRY, start=10):
        resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": sample_args.get(tool_name, {})},
            }
        )
        assert resp and "result" in resp and not resp["result"]["isError"], (tool_name, resp)
        call_results[tool_name] = resp["result"]["structuredContent"]

    # Fail-closed checks: unknown tool, wall-clock inside seal, remote GGUF URL, bare MCE
    bad_tool = handle_rpc_request({"jsonrpc": "2.0", "id": 90, "method": "tools/call", "params": {"name": "write_file", "arguments": {}}})
    assert bad_tool and bad_tool["error"]["code"] == -32602
    bad_tag = handle_rpc_request({"jsonrpc": "2.0", "id": 91, "method": "tools/call", "params": {"name": "bitnet_sha_trit256_tag", "arguments": {"body": {"timestamp": "2026-12-30"}}}})
    assert bad_tag and "error" in bad_tag
    bad_gguf = handle_rpc_request({"jsonrpc": "2.0", "id": 92, "method": "tools/call", "params": {"name": "bitnet_gguf_probe", "arguments": {"path": "https://example.com/model.gguf"}}})
    assert bad_gguf and "error" in bad_gguf
    bare_mce = handle_rpc_request({"jsonrpc": "2.0", "id": 93, "method": "tools/call", "params": {"name": "bitnet_web3node_workbench", "arguments": {"prompt": "test", "strand": "MCE"}}})
    assert bare_mce
    bare_sc = bare_mce["result"]["structuredContent"]
    assert bare_sc["ok"] is False and "invalid_or_bare_mce_strand" in bare_sc.get("veto", "")

    seal = seal_transition_record(
        GENESIS_256,
        {
            "op": "mcp_stdio_selftest",
            "tools_verified": len(TOOL_REGISTRY),
            "read_only": True,
            "gamma_roundtrip": call_results["bitnet_gamma_pack"]["roundtrip_exact"],
            "kv_positions": len(call_results["bitnet_kv_attend"]["attend"]["positions"]),
        },
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "read_only": READ_ONLY,
        "write_tools": list(WRITE_TOOLS),
        "tools_verified": len(TOOL_REGISTRY),
        "tools": [name for name, *_ in TOOL_REGISTRY],
        "fail_closed_checks": {
            "write_tool_rejected": True,
            "wall_clock_rejected": True,
            "remote_gguf_rejected": True,
            "bare_mce_refused": True,
        },
        "close": seal["alias16"],
        "close_256": seal["close_256"],
        "alias16": seal["alias16"],
        "trit256_alias16": seal["trit256_candidate"]["alias16"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BitNet-mlx read-only MCP stdio server")
    parser.add_argument("--selftest", action="store_true", help="Run JSON-RPC 2.0 selftest (zero disk writes)")
    args = parser.parse_args(argv)
    if args.selftest:
        print(json.dumps(run_selftest(), indent=2))
        return 0
    return run_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
