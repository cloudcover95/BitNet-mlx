# mask232 — BitNet-mlx full stack, mask-native

Bool is not optimal on Metal. Hot path is uint64
pos/neg masks + popcount scorer; booleans only at the
record boundary, expanded from `vote_mask`/`flag_mask`.

Stack: quantize (`junior_absmean` Winsor-P95 integer
milli, strict deadband, gamma outside) → 6-plane rows
(`present_mask`, absent null, hard `split_id`) → infer
(scorer `11*dot-9*ham`, gate-320, tie photon-held,
pore `vote_mask == 63` deny=held) → glass reflect
folds + bit-sliced column fold → Gaia I2_S pack
(`0x24` internal, MS `0x49` export-labelled) →
`juniorllm-inference-run/1` record with quant +
telemetry (`float_bytes=0`, weights absent) → cloneable
blackbox, tuple state. `prepare()` once, batch reuse,
`summary_masks()` close=None not a record.

Beside mem224 / now225 / quant226 / modern227.
Probe mlx/metal/neon/c11 = `skip_absent`; native only
after bit-exact parity vs this Python oracle. Watts
unmeasured. `JUNIOR_SVD=0`, flags false sealed incl.
train, goldend slot28 consumed never forked, registry
28/22, Apache culled, pure research no UI. No accuracy
claim; custody overlap185/split198 unchanged.

Run: `python3 mask.py` · `python3 -m unittest test_mask`
MIT. AS IS, not responsible.
