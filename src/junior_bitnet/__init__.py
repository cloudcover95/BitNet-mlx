# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compatibility alias `junior_bitnet` -> `bitnet_mlx` connectivity bridges (`CONNECTIVITY.md`)."""
from __future__ import annotations

from bitnet_mlx.core.connectivity_bridges import ManifoldQuantizer, TernaryPipeline, TriStateRouter
from bitnet_mlx.core.prequant_inference import PreQuantizedWeightBank, bench_prequant_vs_oneshot
from bitnet_mlx.core.rope_rotary import angle_table_q15, rope_rotate
from bitnet_mlx.core.sha_trit_tags import arc_key_16, close_256, trit256_hex
from bitnet_mlx.core.trit_pack_front import (
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    cap_of,
    capped_sum_pair,
    gamma_of,
    junior_absmean,
    merge_gamma_pairs,
    pack_before_layer,
    pack_i2s_hex,
    tanimoto_bitplane_score,
    unpack_i2s_hex,
)
from bitnet_mlx.inference.trit_kv_cache import FreedmanDualParity, TritGatedKVCache
from bitnet_mlx.web3node_platform import (
    JuniorBitNetDraft,
    JuniorBitNetFieldCore,
    JuniorBitNetFieldReason,
    JuniorGuard,
    bench_web3node_platform,
)

__all__ = [
    "PROTOCOL",
    "RATE",
    "BIND_HOST",
    "FLAGS",
    "ManifoldQuantizer",
    "TriStateRouter",
    "TernaryPipeline",
    "cap_of",
    "capped_sum_pair",
    "gamma_of",
    "junior_absmean",
    "merge_gamma_pairs",
    "pack_before_layer",
    "pack_i2s_hex",
    "unpack_i2s_hex",
    "tanimoto_bitplane_score",
    "PreQuantizedWeightBank",
    "bench_prequant_vs_oneshot",
    "rope_rotate",
    "angle_table_q15",
    "close_256",
    "arc_key_16",
    "trit256_hex",
    "TritGatedKVCache",
    "FreedmanDualParity",
    "JuniorGuard",
    "JuniorBitNetDraft",
    "JuniorBitNetFieldCore",
    "JuniorBitNetFieldReason",
    "bench_web3node_platform",
]
