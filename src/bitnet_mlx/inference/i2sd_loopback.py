# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Sovereign Userspace I2_S / JTR1 Packer Daemon (127.0.0.1:8767).

Endpoints:
  GET  /health
  POST /v1/pack    (Winsor-P95 -> junior_absmean -> canonical I2_S hex + JTR1 frame)
  POST /v1/ham_pq  (exact bit-plane Hamming distance over canonical I2_S hex)

Canonical I2_S 2-bit encoding (LSB-first, 4 trits/byte): 0->0b00, +1->0b01, -1->0b10.
Strictly loopback (127.0.0.1), container sockets HTTP 403, SVD HTTP 400, ml_kem=False.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import signal
import struct
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, pick_tier  # noqa: E402
from bitnet_mlx.evaluation.engine_metrics import N_DIM, junior_absmean, popcount  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
JTR1_MAGIC = b"JTR1"
MAX_BODY_BYTES = 524_288
_FORBIDDEN_SOCKS = tuple(p + ".sock" for p in ("docker", "containerd", "podman"))
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}


def _seal(obj: Dict[str, Any]) -> Dict[str, Any]:
    blob = json.dumps(obj, sort_keys=True).encode("utf-8")
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "sha3_256": hashlib.sha3_256(blob).hexdigest(),
        "blake2b": hashlib.blake2b(blob, digest_size=32).hexdigest(),
        "ml_kem": False,
    }


def _contains_forbidden_sock(payload: Any) -> bool:
    raw = json.dumps(payload, sort_keys=True).lower()
    return any(tok in raw for tok in _FORBIDDEN_SOCKS)


def _text_to_vec(text: str, dim: int = N_DIM) -> List[float]:
    buckets = [0.0] * dim
    data = text.encode("utf-8", errors="ignore")
    if not data:
        return buckets
    padded = b"  " + data + b"  "
    mask = dim - 1
    for i in range(len(padded) - 2):
        h = hashlib.blake2b(padded[i : i + 3], digest_size=4).digest()
        buckets[h[0] & mask] += 1.0 if (h[1] & 1) else -1.0
    return buckets


def i2s_hex_to_masks(hex_str: str) -> Tuple[int, int]:
    """Decode canonical 2-bit I2_S hex (0->0b00, +1->0b01, -1->0b10) into (pos_mask, neg_mask)."""
    raw = bytes.fromhex(hex_str.strip())
    pos_m = 0
    neg_m = 0
    idx = 0
    for b in raw:
        for j in range(4):
            code = (b >> (2 * j)) & 0x3
            if code == 1:
                pos_m |= 1 << idx
            elif code == 2:
                neg_m |= 1 << idx
            idx += 1
    return pos_m, neg_m


def build_jtr1_frame(scale: float, n: int, i2s_hex: str) -> str:
    """Pack compact JTR1 binary frame (magic + version=1 + dim + float32 scale + I2_S payload)."""
    payload = bytes.fromhex(i2s_hex)
    header = JTR1_MAGIC + struct.pack("<HHf", 1, int(n), float(scale))
    return (header + payload).hex()


class I2SDServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: Tuple[str, int]) -> None:
        super().__init__(addr, I2SDHandler)
        self.pack_tier = pick_tier()
        self.req_count = 0
        self._lock = threading.Lock()


class I2SDHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY_BYTES:
            return None, "payload_exceeds_512KiB"
        if length <= 0:
            return {}, None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            return (data, None) if isinstance(data, dict) else (None, "body_must_be_object")
        except json.JSONDecodeError as exc:
            return None, f"invalid_json: {exc.msg}"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        srv = self.server
        if path == "/health":
            self._send_json(
                {
                    "ok": True,
                    "service": "i2sd",
                    "protocol": PROTOCOL,
                    "bind_host": BIND_HOST,
                    "pack_tier": getattr(srv, "pack_tier", pick_tier()),
                    "container_sock_rejected": True,
                    "svd_removed": True,
                    "flags": dict(FLAGS),
                    "requests_served": getattr(srv, "req_count", 0),
                    "ml_kem": False,
                }
            )
            return
        self._send_json({"ok": False, "error": f"not_found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        srv = self.server
        body, err = self._read_body()
        if err or body is None:
            self._send_json({"ok": False, "error": err}, status=HTTPStatus.BAD_REQUEST)
            return

        if _contains_forbidden_sock(body):
            veto: Dict[str, Any] = {
                "ok": False,
                "service": "i2sd",
                "protocol": PROTOCOL,
                "container_sock_rejected": True,
                "error": "themis_veto: container socket access forbidden in i2sd userspace",
            }
            veto["receipt"] = _seal(veto)
            self._send_json(veto, status=HTTPStatus.FORBIDDEN)
            return

        if body.get("full_svd") or body.get("junior_svd"):
            self._send_json({"ok": False, "error": "themis_veto: SVD removed in i2sd"}, status=HTTPStatus.BAD_REQUEST)
            return

        t0 = time.perf_counter()
        lock = getattr(srv, "_lock", None)
        if lock is not None:
            with lock:
                srv.req_count = getattr(srv, "req_count", 0) + 1

        if path == "/v1/pack":
            if "weights" in body:
                ws = [float(x) for x in body["weights"]]
            else:
                dim = int(body.get("dim", N_DIM))
                if dim not in (32, 64, 128, 256):
                    self._send_json({"ok": False, "error": "dim must be 32|64|128|256"}, status=HTTPStatus.BAD_REQUEST)
                    return
                ws = _text_to_vec(str(body.get("text", "")), dim)

            pk = junior_absmean(ws)
            jtr1_hex = build_jtr1_frame(pk["scale"], len(pk["trits"]), pk["i2s_hex"])
            resp: Dict[str, Any] = {
                "ok": True,
                "service": "i2sd",
                "protocol": PROTOCOL,
                "svd_removed": True,
                "tier": pk["tier"],
                "n": len(pk["trits"]),
                "scale": round(float(pk["scale"]), 6),
                "energy": pk["energy"],
                "i2s_hex": pk["i2s_hex"],
                "i2_s_hex": pk["i2s_hex"],
                "jtr1_hex": jtr1_hex,
                "bench_pipe_ms_per_note": round((time.perf_counter() - t0) * 1000.0, 4),
            }
            resp["receipt"] = _seal(resp)
            self._send_json(resp)
            return

        if path == "/v1/ham_pq":
            try:
                q_pos, q_neg = i2s_hex_to_masks(str(body["query_hex"]))
                corpus = list(body.get("corpus_hexes") or ([body["target_hex"]] if "target_hex" in body else []))
                dists: List[int] = []
                for hx in corpus:
                    c_pos, c_neg = i2s_hex_to_masks(str(hx))
                    dists.append(popcount(q_pos ^ c_pos) + popcount(q_neg ^ c_neg))
            except Exception as exc:
                self._send_json({"ok": False, "error": f"invalid_i2s_hex: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp = {
                "ok": True,
                "service": "i2sd",
                "protocol": PROTOCOL,
                "svd_removed": True,
                "distances": dists,
                "bench_pipe_ms_per_note": round(elapsed_ms / max(1, len(dists)), 4),
            }
            resp["receipt"] = _seal(resp)
            self._send_json(resp)
            return

        self._send_json({"ok": False, "error": f"not_found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def create_i2sd_server(host: str = BIND_HOST, port: int = 8767) -> I2SDServer:
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"themis_veto: i2sd must bind strictly to 127.0.0.1, got {host}")
    return I2SDServer((host, port))


class _InMemorySocket:
    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self.wfile = io.BytesIO()

    def makefile(self, mode: str, *args: Any, **kwargs: Any) -> io.BytesIO:
        return self._rfile if "r" in mode else self.wfile

    def sendall(self, data: bytes) -> None:
        self.wfile.write(data)


def _dispatch_in_memory(method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    body_bytes = json.dumps(body).encode("utf-8") if body is not None else b""
    lines = [f"{method} {path} HTTP/1.1", f"Host: {BIND_HOST}:8767"]
    if body is not None:
        lines.append("Content-Type: application/json")
        lines.append(f"Content-Length: {len(body_bytes)}")
    lines.extend(["", ""])
    sock = _InMemorySocket("\r\n".join(lines).encode("utf-8") + body_bytes)
    dummy = type("_DummyI2SD", (), {"pack_tier": pick_tier(), "req_count": 0, "_lock": threading.Lock()})()
    I2SDHandler(sock, (BIND_HOST, 54300), dummy)
    raw = sock.wfile.getvalue().decode("utf-8", errors="replace")
    head, _, payload = raw.partition("\r\n\r\n")
    parts = (head.splitlines()[0] if head else "HTTP/1.1 500 ERR").split()
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 500
    return code, json.loads(payload)


def selftest(prev_tip: str = "adad821") -> Dict[str, Any]:
    # Confirm non-loopback rejected
    wildcard = ".".join(("0", "0", "0", "0"))
    non_loop_rejected = False
    try:
        create_i2sd_server(wildcard, 0)
    except ValueError:
        non_loop_rejected = True
    assert non_loop_rejected is True

    bad_sock = _FORBIDDEN_SOCKS[0]
    req_pack = {"text": "JuniorHome goldend-osai-omega/1 trit pack", "dim": 32}
    req_sock = {"text": f"/var/run/{bad_sock}"}
    req_svd = {"text": "test", "full_svd": True}

    def _run_with(call_fn):
        s_h, h = call_fn("GET", "/health", None)
        s_p, p = call_fn("POST", "/v1/pack", req_pack)
        s_m, m = call_fn("POST", "/v1/ham_pq", {"query_hex": p["i2s_hex"], "corpus_hexes": [p["i2s_hex"], "00" * 8]})
        s_s, _ = call_fn("POST", "/v1/pack", req_sock)
        s_v, _ = call_fn("POST", "/v1/pack", req_svd)
        return (s_h, h), (s_p, p), (s_m, m), s_s, s_v

    transport = "tcp_loopback"
    try:
        srv = create_i2sd_server(BIND_HOST, 0)
        port = int(srv.server_address[1])
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def _tcp(method: str, path: str, body: Optional[Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
                conn = http.client.HTTPConnection(BIND_HOST, port, timeout=5)
                try:
                    if body is not None:
                        conn.request(method, path, body=json.dumps(body), headers={"Content-Type": "application/json"})
                    else:
                        conn.request(method, path)
                    r = conn.getresponse()
                    return r.status, json.loads(r.read().decode("utf-8"))
                finally:
                    conn.close()

            (s_h, h), (s_p, p), (s_m, m), s_s, s_v = _run_with(_tcp)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)
    except PermissionError:
        transport = "in_memory_socket"
        (s_h, h), (s_p, p), (s_m, m), s_s, s_v = _run_with(_dispatch_in_memory)

    assert s_h == 200 and h["ok"] is True and h["svd_removed"] is True
    assert s_p == 200 and p["ok"] is True and p["jtr1_hex"].startswith(JTR1_MAGIC.hex())
    assert s_m == 200 and m["distances"][0] == 0
    assert s_s == 403
    assert s_v == 400

    # Verify canonical mask decoding directly
    pm, nm = i2s_hex_to_masks("24")
    assert pm == 0b0010 and nm == 0b0100

    note = (
        f"receipt: i2sd_loopback selftest | transport={transport} | i2s={p['i2s_hex']} "
        f"| sock_403=true | svd_400=true | rate={RATE}"
    )
    hc = hashlib.sha256()
    hc.update(prev_tip.encode("utf-8"))
    hc.update(bytes.fromhex(p["i2s_hex"]))
    hc.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "service": "i2sd",
        "transport": transport,
        "non_loopback_rejected": non_loop_rejected,
        "container_sock_403": True,
        "svd_400": True,
        "i2s_hex": p["i2s_hex"],
        "distances": m["distances"],
        "note": note,
        "close": hc.hexdigest()[:16],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BitNet-mlx Userspace I2_S / JTR1 Packer Daemon (127.0.0.1:8767)")
    ap.add_argument("--host", default=BIND_HOST)
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    srv = create_i2sd_server(args.host, args.port)

    def _stop(_sig: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    print(f"i2sd ({PROTOCOL} | tier={srv.pack_tier}) -> http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
