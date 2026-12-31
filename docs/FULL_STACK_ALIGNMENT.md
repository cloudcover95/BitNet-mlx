# BitNet-mlx Full-Stack Alignment

Protocol `goldend-osai-omega/1`, rate 0.05, loopback 127.0.0.1 only.
Flags false: mint, socket, fetch, model_pull, ue5_launch, ml_kem, train.
`JUNIOR_SVD=0`. Pure-research headless tool: no UI, no dashboard, no
presentation layer; `--ui`/`--dashboard`/`serve` declined by design.
License: MIT.

## Canonical contracts (all consumers)
- Quant: Winsor-P95 `junior_absmean` / gamma front-stage, symbol frozen.
  Gamma merges only via `(capped_sum, n)` under the common full-set cap;
  never average shard gammas, never merge under `max(cap_i)` alone.
- Wire: gaia I2_S internal (`0->00, +1->01, -1->10`, LSB-first,
  `[0,+1,-1,0] = 0x24`); MS I2_S export-only, labelled (`0x49`),
  never conflated, translate at boundary only.
- Retrieval: pre-quantized rows, two-stage gate-320 then dual-parity
  Tanimoto rerank; legacy scorer remains DEFAULT_POLICY, candidates
  never become defaults without explicit operator approval.
- Sealing: sha256 `close_256` is record, 16-hex close display alias
  only; trit256 dual-tag candidate, non-cryptographic,
  candidate_default=false (structural gaps measured 2026-12-31:
  dead k=5 lane, mod-729 length wrap, feedforward load-bearing).
- Naming: Chronos canonical; Chronus superseded alias, legacy read
  compat only. Routing family JuniorGuard / JuniorBitNetDraft /
  JuniorBitNetFieldCore / JuniorBitNetFieldReason, offline only.
- Native: capability probe before any crash-prone native load
  (FFI Metal precheck); absent = labelled skip, never crash, never
  silent fallback. Python stdlib reference is oracle; compiled form
  licensed only after bit-exact parity.
- MCP surface: 13 read-only tools. No socket, no ZeroMQ, no Docker,
  no Parquet on hot paths.

## Consumer map
JuniorHome (control plane, stdlib twin, kernel/tag), goldend
(protocol kernel), web3node (MCE inference), JuniorStock
(I2_S/trit signal packing), JuniorLand/JuniorSea (domain kernels),
edge packs. This repo owns MLX/Metal kernels on Darwin; do not
vendor a second AbsMean packer; Linux trit-pack C and Vulkan rails
live elsewhere.

## Agent discipline (standing, all automation)
1. Slice budget: one repo, one slice, named files, per run.
   Ecosystem-wide prompts are split before dispatch.
2. Discovery cap: preflight reads limited to named surfaces;
   state comes from recorded state files, not re-audit.
3. Receipt-per-slice: a chained receipt is appended after every
   completed slice, before starting the next, so any cutoff
   leaves resumable state.
4. Stop-on-second-failure: the same gate failing twice halts
   the run with the exact failure logged unmasked. No retry loop.
5. Operator gate before git mutation: held slices stay held
   until explicit approval naming the slice.
6. Honest negatives labelled in the receipt body (legacy defects,
   unmeasured watts), never masked to pass a gate.
Automation roles are read-only surfaces by default; registry pins
label tasks and never grant permission. train=false stands;
no model downloads, no trading or daemon execution, secrets
never printed.

## Evidence labels
Claims are labelled measured-here / measured on target hardware /
external, with dates. Watts unmeasured until operator
powermetrics exist. Legacy GPU defects labelled, not masked:
STE variance fidelity 0.4398 vs 0.90 assertion; QLoRA
`named_children` incompatibility on mlx 0.29.3. Largest measured
STE training run is 856,160 parameters; 4B scale is unproven.
