# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""BitNet-mlx sovereign 1.58-bit ternary math engine (goldend-osai-omega/1)."""

__protocol__ = "goldend-osai-omega/1"
__rate__ = 0.05

from .core.connectivity_bridges import (
    ManifoldQuantizer,
    TernaryPipeline,
    TriStateRouter,
)
from .core.gaia_receipt import gaia_receipt, gaia_receipt_v126
from .core.prequant_inference import PreQuantizedWeightBank, bench_prequant_vs_oneshot
from .core.rope_rotary import (
    angle_table,
    angle_table_q15,
    rope_dot,
    rope_rotate,
    rope_rotate_q15,
    rope_rotate_tabled,
)
from .core.sha_trit_tags import (
    alias16,
    arc_key_16,
    close_256,
    seal_transition_record,
    trit256_hex,
)
from .core.trit_pack_4b import pack_4b_manifest, synthetic_4b_slices
from .core.trit_pack_front import (
    BIND_HOST,
    FLAGS,
    cap_of,
    capped_sum_pair,
    gamma_of,
    junior_absmean,
    merge_gamma_pairs,
    pack_before_layer,
    pack_i2s_hex,
    pack_i2s_ms_hex,
    tanimoto_bitplane_score,
    unpack_i2s_hex,
    unpack_i2s_strict,
)
from .evaluation.engine_metrics import (
    bench_pipe,
    ham_pq,
    jepa_trit_loss,
    popcount,
    probe_gguf_header,
    ternary_tda_betti,
    ternary_tda_filtration,
)
from .core.trit256_c11 import (
    bench_trit256_c11,
    load_trit256_c11_lib,
    score_pack_bytes,
    trit256_close_c11,
    trit256_digest_c11,
    trit256_hex_c11,
    verify_pack_bytes,
)
from .evaluation.compute_envelope import measure_compute_envelope
from .evaluation.mlx_metal_verify import probe_metal_device_ffi
from .evaluation.trit256_adversarial import run_adversarial_review
from .inference.trit_kv_cache import FreedmanDualParity, TritGatedKVCache
from .package_status import package_status
from .templates.recipe_engine import (
    build_default_recipe_spec,
    parse_swarm_recipe,
    validate_recipe_policy,
)
from .web3node_platform import (
    JuniorBitNetDraft,
    JuniorBitNetFieldCore,
    JuniorBitNetFieldReason,
    JuniorGuard,
    bench_web3node_platform,
)

__all__ = [
    "__protocol__",
    "__rate__",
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
    "pack_i2s_ms_hex",
    "tanimoto_bitplane_score",
    "unpack_i2s_hex",
    "unpack_i2s_strict",
    "PreQuantizedWeightBank",
    "bench_prequant_vs_oneshot",
    "rope_rotate",
    "rope_dot",
    "angle_table",
    "rope_rotate_tabled",
    "angle_table_q15",
    "rope_rotate_q15",
    "close_256",
    "alias16",
    "arc_key_16",
    "trit256_hex",
    "seal_transition_record",
    "trit256_hex_c11",
    "trit256_digest_c11",
    "trit256_close_c11",
    "score_pack_bytes",
    "verify_pack_bytes",
    "bench_trit256_c11",
    "load_trit256_c11_lib",
    "measure_compute_envelope",
    "probe_metal_device_ffi",
    "run_adversarial_review",
    "package_status",
    "gaia_receipt",
    "gaia_receipt_v126",
    "TritGatedKVCache",
    "FreedmanDualParity",
    "JuniorGuard",
    "JuniorBitNetDraft",
    "JuniorBitNetFieldCore",
    "JuniorBitNetFieldReason",
    "bench_web3node_platform",
    "pack_4b_manifest",
    "synthetic_4b_slices",
    "popcount",
    "ham_pq",
    "jepa_trit_loss",
    "ternary_tda_betti",
    "ternary_tda_filtration",
    "probe_gguf_header",
    "bench_pipe",
    "build_default_recipe_spec",
    "parse_swarm_recipe",
    "validate_recipe_policy",
]
