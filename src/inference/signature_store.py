# SPDX-License-Identifier: MIT
# path: BitNet-mlx/src/inference/signature_store.py
#!/usr/bin/env python3
"""Signature Store — stdlib append-only JSONL persistence sealed with sha_tag126 + trit256.

Zero pyarrow/parquet dependencies; chains ``close_256`` and candidate ``trit256`` across records
while excluding wall-clock keys from deterministic seal bodies.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from bitnet_mlx.core.sha_trit_tags import (
    GENESIS_256,
    GENESIS_TRIT256,
    WALL_CLOCK_KEYS,
    seal_transition_record,
)

from .ternary_signature import TernarySignature

logging.basicConfig(level=logging.INFO, format="[*] %(asctime)s - %(message)s")


def _jsonl_filename(filename: str) -> str:
    if filename.endswith(".parquet"):
        return filename[:-len(".parquet")] + ".jsonl"
    if not filename.endswith(".jsonl"):
        return filename + ".jsonl"
    return filename


class SignatureStore:
    """Append-only JSONL store for ``TernarySignature`` records (no Parquet)."""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logging.info("SignatureStore (JSONL) initialized at %s", self.base_path)

    def _tail_heads(self, file_path: Path) -> tuple[str, str]:
        if not file_path.exists():
            return GENESIS_256, GENESIS_TRIT256
        prev_256 = GENESIS_256
        prev_trit256 = GENESIS_TRIT256
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                seal = obj.get("seal") or {}
                if isinstance(seal.get("close_256"), str):
                    prev_256 = seal["close_256"]
                trit = seal.get("trit256_candidate") or {}
                if isinstance(trit.get("digest"), str):
                    prev_trit256 = trit["digest"]
        return prev_256, prev_trit256

    def save(self, signature: TernarySignature, filename: str = "signatures.jsonl") -> Dict[str, Any]:
        target_name = _jsonl_filename(filename)
        file_path = self.base_path / target_name
        payload = signature.to_dict()
        # Exclude wall-clock keys (e.g. timestamp) from deterministic close_256 / trit256 seal body.
        seal_body = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in payload.items()
            if k not in WALL_CLOCK_KEYS
        }
        prev_256, prev_trit256 = self._tail_heads(file_path)
        seal = seal_transition_record(prev_256, seal_body, prev_trit256=prev_trit256)
        entry = {"signature": payload, "seal": seal}
        with file_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        logging.info("Saved sealed JSONL signature to %s (alias16=%s)", file_path, seal["alias16"])
        return entry

    def load_records(self, filename: str = "signatures.jsonl") -> List[Dict[str, Any]]:
        file_path = self.base_path / _jsonl_filename(filename)
        if not file_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if raw:
                    rows.append(json.loads(raw))
        return rows

    def load_all(self, filename: str = "signatures.jsonl") -> List[TernarySignature]:
        sigs: List[TernarySignature] = []
        for entry in self.load_records(filename):
            rec = dict(entry.get("signature", entry))
            if isinstance(rec.get("input_shape"), list):
                rec["input_shape"] = tuple(rec["input_shape"])
            if isinstance(rec.get("ternary_shape"), list):
                rec["ternary_shape"] = tuple(rec["ternary_shape"])
            sigs.append(TernarySignature(**rec))
        return sigs
