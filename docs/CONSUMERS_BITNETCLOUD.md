# BitNet-mlx Consumer Contract (`goldend-osai-omega/1`)

- **Canonical Quant:** All consumers (`JuniorHome`, `JuniorLLM` / `junior_bitnet`, `web3node`, edge packs) share Winsor-P95 `junior_absmean` / `gamma` (`cap = p95(|W|)`, `gamma = mean(clip(|W|, cap))`, threshold `0.5 * gamma`) -> `{-1, 0, +1}`.
- **Internal Wire Map:** Gaia `I2_S` (`0 -> 00`, `+1 -> 01`, `-1 -> 10`, LSB-first, `pack_i2s_hex`). Microsoft BitNet export (`pack_i2s_ms_hex`, `rail="ms"`) is strictly labelled and never conflated with Gaia `I2_S`.
- **Inference & Retrieval:** `PreQuantizedWeightBank` keeps ternary weights packed ahead of inference; two-stage retrieval applies the `-320` gate followed by dual-parity Tanimoto reranking.
- **Control Plane:** `JuniorGuard`, `JuniorBitNetDraft`, `JuniorBitNetFieldCore`, and `JuniorBitNetFieldReason` run strictly offline (`model_pull: false`, `JUNIOR_SVD=0`, `train: false`, `scale_knockback: false`). FrameForge kinetic knockback logic stays separate from LLM token/lattice compute.
