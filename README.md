# BitNet-mlx

> Core 1.58-bit ternary math engine for JuniorCloud LLC. Runs Winsor-P95 -> trit `{-1,0,1}` -> `I2_S` hex via `trit_pack_front` (T0 Python / T1 NumPy bit-plane / T2 C), MLX `DynamicBitLinear`, local GGUF v3 header probe (no pull), CLI (`bitnet-mlx`), and `127.0.0.1` MCP server across JuniorOS Linux 6.18 overlay and Apple Silicon (M1–M4).

**BitNet-mlx** is the sovereign ternary compute engine powering JuniorCloud LLC's edge stack across Apple Silicon (M1–M4), Asahi Linux, and the JuniorOS Linux 6.18 userspace overlay (`cloudcover95/JuniorLLM` `rails/linux`). Every weight tensor passes through [`src/bitnet_mlx/core/trit_pack_front.py`](src/bitnet_mlx/core/trit_pack_front.py) (T0 pure-Python, T1 NumPy `pos`/`neg` uint8 bit-planes, T2 optional local C packer) before layer selection—enforcing Winsor-P95 -> `junior_absmean` -> trit `{-1,0,1}` -> canonical 2-bit `I2_S` hex (`0 -> 0b00`, `+1 -> 0b01`, `-1 -> 0b10`) with zero network pulls, zero socket opens, and `JUNIOR_SVD=1`-gated SVD.

## Interfaces & Core Modules

| Surface | Path | Role |
| :--- | :--- | :--- |
| Front-Stage Packer | `src/bitnet_mlx/core/trit_pack_front.py` | T0/T1/T2 ternary packing + `junior_absmean` Winsor-P95 -> `I2_S` hex |
| Gate #4 Viability | `src/bitnet_mlx/t5f_viability_gate.py` | `gu-only t5f` vs `i8sd` peak memory cut (`1.5714x >= 1.5x`) & `max_rel <= 1e-6` |
| `bench_pipe` Eval | `src/bitnet_mlx/evaluation/bench_pipe.py` | Real `ms/note` latency across T0/T1/T2 & Winsor-P95 `I2_S` |
| Swarm Templates | `src/bitnet_mlx/templates/swarm_recipe.py` | `goldend-osai-omega/1` Core-Value Tag frontmatter parser/validator |
| JuniorCoach Runner | `src/bitnet_mlx/swarm/coach_runner.py` | Offline `[planner, executor, critic]` Flagstaff 6-vote runner + JSONL receipts |
| CLI & Loopback MCP | `src/bitnet_mlx/cli/main.py` · `inference/mcp_server.py` | `127.0.0.1` stdio MCP & local CLI (`model_pull: false`) |
| Pin Core Tags | `.trit/pin_core.toml` · `config/dependabot.template.yml` | Standardized 25-repo core-value tags (`ml_kem: false`, `ue5_launch: false`) |

## Core-Value Tags (`goldend-osai-omega/1`)

`proto:goldend-osai-omega-1` · `math:winsor-p95-trit-i2s` · `tier:t0-t1-t2` · `net:loopback-127-0-0-1` · `mesh:gaia-jsonl` · `pq:hashlib-now-mlkem-false` · `iface:linux618-cli-mcp` · `git:additive-no-actions`

## Verification

```bash
make gate
python3 src/bitnet_mlx/core/trit_pack_front.py
python3 src/bitnet_mlx/core/trit_pack_front.py --selftest
python3 src/bitnet_mlx/evaluation/bench_pipe.py --selftest
python3 src/bitnet_mlx/swarm/coach_runner.py --selftest
```

MIT License · JuniorCloud LLC (`cloudcover95`) · Local-first, `$0/mo`, zero Docker default.
