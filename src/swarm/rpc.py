# SPDX-License-Identifier: MIT
# path: BitNet-mlx/src/swarm/rpc.py
"""Deterministic loopback-only Swarm transport (zero ZeroMQ, zero wildcard bind).

Enforces ``127.0.0.1`` loopback addressing, ``socket=False`` by default (in-memory + optional JSONL
handoff), and ``JUNIOR_SVD=0`` with no eager ``mlx.core`` import.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from bitnet_mlx.core.trit_pack_front import BIND_HOST, FLAGS, PROTOCOL, RATE

logger = logging.getLogger("JuniorSwarm")

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _to_wire_payload(x: Any) -> Dict[str, Any]:
    if hasattr(x, "shape") and hasattr(x, "tolist"):
        shape = list(x.shape)
        data = x.tolist()
    elif isinstance(x, list):
        shape = [len(x), len(x[0])] if x and isinstance(x[0], list) else [len(x)]
        data = x
    else:
        raise TypeError("Expected sequence or array-like input")
    return {"protocol": PROTOCOL, "rate": RATE, "shape": shape, "data": data}


def _from_wire_payload(payload: Dict[str, Any], like: Any = None) -> Any:
    data = payload["data"]
    if like is not None and type(like).__module__.startswith("mlx.") and hasattr(like, "shape"):
        import mlx.core as mx  # lazy only when caller already holds an mx.array

        return mx.array(data).reshape(tuple(payload["shape"]))
    return data


class SwarmNode:
    """Loopback ``127.0.0.1`` deterministic transport for BitNet-mlx / web3node shards."""

    def __init__(self, port: int = 8767, is_worker: bool = True, log_path: Optional[str] = None):
        self.bind_host = BIND_HOST
        self.port = int(port)
        self.is_worker = bool(is_worker)
        self.socket_enabled = bool(FLAGS["socket"])
        self.peer_host: str = BIND_HOST
        self._handler: Optional[Callable[[Any], Any]] = None
        self._log_path = Path(log_path) if log_path else None
        self.history: List[Dict[str, Any]] = []
        logger.info(
            "SwarmNode initialized (%s, loopback=%s:%d, socket=%s)",
            "worker" if self.is_worker else "dispatcher",
            self.bind_host,
            self.port,
            self.socket_enabled,
        )

    def connect(self, host: str = "127.0.0.1") -> None:
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"Non-loopback swarm host rejected: {host!r}; bind/connect strictly on 127.0.0.1")
        self.peer_host = host
        logger.info("Loopback swarm peer paired at %s:%d (in-process transport)", host, self.port)

    def attach_worker(self, execute_fn: Callable[[Any], Any]) -> None:
        self._handler = execute_fn

    def dispatch_tensor(self, x: Any, execute_fn: Optional[Callable[[Any], Any]] = None) -> Any:
        """Serialize and process tensor payload over deterministic loopback transport."""
        req_bytes = json.dumps(_to_wire_payload(x), sort_keys=True).encode("utf-8")
        req_dict = json.loads(req_bytes.decode("utf-8"))
        fn = execute_fn or self._handler or (lambda v: v)
        out = fn(req_dict["data"])
        res_bytes = json.dumps(_to_wire_payload(out), sort_keys=True).encode("utf-8")
        res_dict = json.loads(res_bytes.decode("utf-8"))
        record = {"host": self.peer_host, "port": self.port, "req_shape": req_dict["shape"], "res_shape": res_dict["shape"]}
        self.history.append(record)
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        return _from_wire_payload(res_dict, like=x)

    def listen(self, execute_fn: Callable[[Any], Any], requests: Optional[List[Any]] = None) -> List[Any]:
        """Attach handler and replay any supplied local loopback requests deterministically."""
        self.attach_worker(execute_fn)
        if not requests:
            return []
        return [self.dispatch_tensor(item, execute_fn=execute_fn) for item in requests]
