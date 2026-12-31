# Local Compute & Loopback Bindings

- Loopback services: `127.0.0.1:8770` (hook) | `127.0.0.1:8767` (`i2sd`) | stdio MCP (`src/bitnet_mlx/mcp_stdio.py`, `read_only=True`, `10` tools). Never bind wildcard host or use `zmq`.
- Canonical quant / shard merge: `junior_absmean` (`gamma`), column-sharded under common `cap = max(cap_i)` via `capped_sum_pair` and `merge_gamma_pairs`.
- Vault & Logs: read-only `ObsidianVaultMCP` (`create_if_missing=False`); append-only sealed JSONL ledgers (`signatures.jsonl`, `logs/training_*.jsonl`) with full `close_256` and `trit256` candidate tags (no `.parquet`).
