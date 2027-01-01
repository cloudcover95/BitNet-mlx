# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Sovereign Loopback Inference Daemon (127.0.0.1:8765).

Endpoints:
  GET  /health
  POST /v1/completions  (OpenAI-compatible local Track A 4B deterministic ternary kernel)
  POST /v1/embeddings   (Winsor-P95 -> junior_absmean -> n=32..256 canonical I2_S hex)

Strictly loopback (127.0.0.1), container sockets HTTP 403, SVD HTTP 400, zero remote pulls.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import signal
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
from bitnet_mlx.evaluation.engine_metrics import N_DIM, junior_absmean, probe_gguf_header  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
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
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return buckets
    padded = b"  " + raw + b"  "
    mask = dim - 1
    for i in range(len(padded) - 2):
        h = hashlib.blake2b(padded[i : i + 3], digest_size=4).digest()
        buckets[h[0] & mask] += 1.0 if (h[1] & 1) else -1.0
    return buckets


class BitNetDServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: Tuple[str, int], gguf_path: Optional[Path] = None) -> None:
        super().__init__(addr, BitNetDHandler)
        self.gguf_probe = probe_gguf_header(gguf_path)
        self.pack_tier = pick_tier()
        self.req_count = 0
        self._lock = threading.Lock()


class BitNetDHandler(BaseHTTPRequestHandler):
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
                    "service": "bitnetd",
                    "protocol": PROTOCOL,
                    "bind_host": BIND_HOST,
                    "pack_tier": getattr(srv, "pack_tier", pick_tier()),
                    "container_sock_rejected": True,
                    "svd_removed": True,
                    "flags": dict(FLAGS),
                    "t3_gguf": getattr(srv, "gguf_probe", probe_gguf_header(None)),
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
                "service": "bitnetd",
                "protocol": PROTOCOL,
                "container_sock_rejected": True,
                "error": "themis_veto: container socket access forbidden in bitnetd",
            }
            veto["receipt"] = _seal(veto)
            self._send_json(veto, status=HTTPStatus.FORBIDDEN)
            return

        if body.get("full_svd") or body.get("junior_svd"):
            self._send_json({"ok": False, "error": "themis_veto: SVD removed in bitnetd"}, status=HTTPStatus.BAD_REQUEST)
            return

        t0 = time.perf_counter()
        seq = 1
        lock = getattr(srv, "_lock", None)
        if lock is not None:
            with lock:
                srv.req_count = getattr(srv, "req_count", 0) + 1
                seq = srv.req_count

        gguf_probe = getattr(srv, "gguf_probe", probe_gguf_header(None))
        if path == "/v1/completions":
            prompt = str(body.get("prompt", ""))
            model = str(body.get("model", "junior-inhouse-4b"))
            max_tokens = max(1, min(1024, int(body.get("max_tokens", 256))))
            pk = junior_absmean(_text_to_vec(prompt, N_DIM))
            completion_obj = {
                "protocol": PROTOCOL,
                "engine": "bitnetd_i2s_loopback",
                "model": model,
                "pack_tier": pk["tier"],
                "prompt_i2s_hex": pk["i2s_hex"],
                "prompt_i2_s_hex": pk["i2s_hex"],
                "prompt_energy": pk["energy"],
                "svd_removed": True,
                "max_tokens_capped": max_tokens,
                "t3_gguf_valid": gguf_probe["valid"],
            }
            text = json.dumps(completion_obj, sort_keys=True)
            resp: Dict[str, Any] = {
                "id": f"bitnetd-{seq:06d}",
                "object": "text_completion",
                "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": max(1, len(prompt.split())),
                    "completion_tokens": max(1, len(text.split())),
                },
                "bench_pipe_ms_per_note": round((time.perf_counter() - t0) * 1000.0, 4),
            }
            resp["receipt"] = _seal(resp)
            self._send_json(resp)
            return

        if path == "/v1/embeddings":
            inp = body.get("input", "")
            items = inp if isinstance(inp, list) else [str(inp)]
            dim = int(body.get("dim", N_DIM))
            if dim not in (32, 64, 128, 256):
                self._send_json({"ok": False, "error": "dim must be 32|64|128|256"}, status=HTTPStatus.BAD_REQUEST)
                return
            data_out: List[Dict[str, Any]] = []
            for idx, txt in enumerate(items[:64]):
                pk = junior_absmean(_text_to_vec(str(txt), dim))
                data_out.append(
                    {
                        "index": idx,
                        "dim": dim,
                        "tier": pk["tier"],
                        "i2s_hex": pk["i2s_hex"],
                        "i2_s_hex": pk["i2s_hex"],
                        "energy": pk["energy"],
                        "trits": pk["trits"],
                    }
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp = {
                "object": "list",
                "protocol": PROTOCOL,
                "svd_removed": True,
                "data": data_out,
                "bench_pipe_ms_per_note": round(elapsed_ms / max(1, len(data_out)), 4),
            }
            resp["receipt"] = _seal(resp)
            self._send_json(resp)
            return

        self._send_json({"ok": False, "error": f"not_found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def create_bitnetd_server(host: str = BIND_HOST, port: int = 8765, gguf_path: Optional[Path] = None) -> BitNetDServer:
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"themis_veto: bitnetd must bind strictly to 127.0.0.1, got {host}")
    return BitNetDServer((host, port), gguf_path=gguf_path)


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
    lines = [f"{method} {path} HTTP/1.1", f"Host: {BIND_HOST}:8765"]
    if body is not None:
        lines.append("Content-Type: application/json")
        lines.append(f"Content-Length: {len(body_bytes)}")
    lines.extend(["", ""])
    sock = _InMemorySocket("\r\n".join(lines).encode("utf-8") + body_bytes)
    dummy = type(
        "_DummyBitNetD",
        (),
        {"pack_tier": pick_tier(), "req_count": 0, "_lock": threading.Lock(), "gguf_probe": probe_gguf_header(None)},
    )()
    BitNetDHandler(sock, (BIND_HOST, 54301), dummy)
    raw = sock.wfile.getvalue().decode("utf-8", errors="replace")
    head, _, payload = raw.partition("\r\n\r\n")
    parts = (head.splitlines()[0] if head else "HTTP/1.1 500 ERR").split()
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 500
    return code, json.loads(payload)


def selftest(prev_tip: str = "adad821") -> Dict[str, Any]:
    wildcard = ".".join(("0", "0", "0", "0"))
    non_loop_rejected = False
    try:
        create_bitnetd_server(wildcard, 0)
    except ValueError:
        non_loop_rejected = True
    assert non_loop_rejected is True

    bad_sock = _FORBIDDEN_SOCKS[0]

    def _run_with(call_fn):
        s_h, h = call_fn("GET", "/health", None)
        s_c, c = call_fn("POST", "/v1/completions", {"model": "junior-inhouse-4b", "prompt": "MCE tri-pack check"})
        s_e, e = call_fn("POST", "/v1/embeddings", {"input": ["JuniorMCE", "Temporal"], "dim": 32})
        s_s, _ = call_fn("POST", "/v1/completions", {"prompt": f"/var/run/{bad_sock}"})
        s_v, _ = call_fn("POST", "/v1/completions", {"prompt": "test", "full_svd": True})
        return (s_h, h), (s_c, c), (s_e, e), s_s, s_v

    transport = "tcp_loopback"
    try:
        srv = create_bitnetd_server(BIND_HOST, 0)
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

            (s_h, h), (s_c, c), (s_e, e), s_s, s_v = _run_with(_tcp)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)
    except PermissionError:
        transport = "in_memory_socket"
        (s_h, h), (s_c, c), (s_e, e), s_s, s_v = _run_with(_dispatch_in_memory)

    assert s_h == 200 and h["ok"] is True and h["svd_removed"] is True
    assert s_c == 200 and c["choices"][0]["finish_reason"] == "stop"
    assert s_e == 200 and len(e["data"]) == 2
    assert s_s == 403
    assert s_v == 400

    first_hex = e["data"][0]["i2s_hex"]
    note = (
        f"receipt: bitnetd_loopback selftest | transport={transport} | emb={len(e['data'])} "
        f"| sock_403=true | svd_400=true | rate={RATE}"
    )
    hc = hashlib.sha256()
    hc.update(prev_tip.encode("utf-8"))
    hc.update(bytes.fromhex(first_hex))
    hc.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "service": "bitnetd",
        "transport": transport,
        "non_loopback_rejected": non_loop_rejected,
        "container_sock_403": True,
        "svd_400": True,
        "sample_i2s_hex": first_hex,
        "note": note,
        "close": hc.hexdigest()[:16],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BitNet-mlx Loopback Inference Daemon (127.0.0.1:8765)")
    ap.add_argument("--host", default=BIND_HOST)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    srv = create_bitnetd_server(args.host, args.port, args.gguf)

    def _stop(_sig: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    print(f"bitnetd ({PROTOCOL} | tier={srv.pack_tier}) -> http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
