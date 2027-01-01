# BitNet-mlx

> Pure-research, headless 1.58-bit ternary math and local `web3node` compute engine (`goldend-osai-omega/1`) for Apple Silicon M4 and JuniorGOOS `v00` lean profile.

**BitNet-mlx** is a pure research tool (`dependencies = []`, MIT License, zero UI/dashboard surfaces, zero network fetches (`model_pull: false`), zero sockets/Docker (`socket: false`, `127.0.0.1` loopback only), and zero unguarded SVD (`JUNIOR_SVD=0`)). Every native MLX GPU check gates behind an explicit `MTLCreateSystemDefaultDevice` ctypes FFI precheck before touching `mlx.core`.

## Architecture & Modernized Surfaces

| Surface | Module | Role |
| :--- | :--- | :--- |
| Canonical Quant & Gaia `I2_S` | [`src/bitnet_mlx/core/trit_pack_front.py`](src/bitnet_mlx/core/trit_pack_front.py) | Winsor-P95 `junior_absmean` / `gamma`, Gaia `I2_S` (`0->0, +1->1, -1->2`, LSB-first, `0x24`), labelled MS export (`0x49`), L4 `merge_gamma_pairs`, T0/T1/T2 parity |
| Pre-Quantized Inference | [`src/bitnet_mlx/core/prequant_inference.py`](src/bitnet_mlx/core/prequant_inference.py) | Default pre-quantized row bank (`PreQuantizedWeightBank`) + out-of-tree C11/ARM64 NEON (`T2`), NumPy (`T1`), Python skip-zero (`T0`), measured vs `oneshot_requant_t0_junior_absmean` |
| Canonical RoPE | [`src/bitnet_mlx/core/rope_rotary.py`](src/bitnet_mlx/core/rope_rotary.py) | Single RoPE implementation + precomputed `Q15` fixed-point angle schedule (zero runtime float) |
| Dual Seals & C11 `trit256` | [`src/bitnet_mlx/core/sha_trit_tags.py`](src/bitnet_mlx/core/sha_trit_tags.py) · [`src/bitnet_mlx/core/trit256_c11.py`](src/bitnet_mlx/core/trit256_c11.py) | Exact `sha_tag126` (`close_256`, display-only `alias16`, `arc_key_16`, wall-clock rejection, legacy verifiers) + compiled C11/ARM64 NEON `trit256` candidate (162 trits / 82 hex Gaia `I2_S`, byte-level pack scoring, `candidate_default=False`) |
| Trit-Gated KV Cache | [`src/bitnet_mlx/inference/trit_kv_cache.py`](src/bitnet_mlx/inference/trit_kv_cache.py) | `16c1r` hot tier, `-320` gate, `FreedmanDualParity` redundancy culling (`D <= 1/20`), Flagstaff 6-vote pinned eviction, `lossy=True` cold tier, explicit horizon abstention |
| Local `web3node` Platform | [`src/bitnet_mlx/web3node_platform.py`](src/bitnet_mlx/web3node_platform.py) | 4-member routing family (`JuniorGuard`, `JuniorBitNetDraft`, `JuniorBitNetFieldCore`, `JuniorBitNetFieldReason`), 7-strand MCE qualification, `quantum_mark`, TOP-3 stellations, `rain_mesh` conservation, `omni_kinematics`, binary `parity_health_gate`, Flagstaff 6-vote receipts |
| MLX Metal, Envelope & Adversarial | [`src/bitnet_mlx/evaluation/mlx_metal_verify.py`](src/bitnet_mlx/evaluation/mlx_metal_verify.py) · [`compute_envelope.py`](src/bitnet_mlx/evaluation/compute_envelope.py) · [`trit256_adversarial.py`](src/bitnet_mlx/evaluation/trit256_adversarial.py) | FFI-prechecked Metal GPU kernel parity & timing, 5-surface M4 compute envelope budgets, and 4-class gamma-fold / sponge adversarial review |
| `v00` Headless Status & Read-Only MCP | [`src/bitnet_mlx/package_status.py`](src/bitnet_mlx/package_status.py) · [`src/bitnet_mlx/mcp_stdio.py`](src/bitnet_mlx/mcp_stdio.py) | Single `bitnet-mlx` CLI entry (`dependencies = []`, `ui_surfaces = 0`) + 13-tool read-only JSON-RPC 2.0 MCP stdio server (`write_tools = []`) |
| Sealed JSONL Persistence | [`src/inference/signature_store.py`](src/inference/signature_store.py) | Append-only JSONL ledger replacing `.parquet`; wall-clock keys excluded from seal bodies |

## Verification

```bash
make gate
PYTHONPATH=src python3 -m bitnet_mlx.package_status --selftest
PYTHONPATH=src python3 -m bitnet_mlx.core.trit256_c11 --selftest
PYTHONPATH=src python3 -m bitnet_mlx.evaluation.compute_envelope --selftest
PYTHONPATH=src python3 -m bitnet_mlx.evaluation.trit256_adversarial --selftest
PYTHONPATH=src:. /usr/bin/python3 -m bitnet_mlx.evaluation.mlx_metal_verify --require-metal  # outside Metal sandbox
```

MIT License · JuniorCloud LLC (`cloudcover95`) · Local-first, `$0/mo`, pure research headless profile.
