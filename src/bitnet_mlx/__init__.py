# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""BitNet-mlx sovereign 1.58-bit ternary math engine (goldend-osai-omega/1)."""

__protocol__ = "goldend-osai-omega/1"
__rate__ = 0.05

from .core.trit_pack_4b import pack_4b_manifest, synthetic_4b_slices
from .core.trit_pack_front import (
    BIND_HOST,
    FLAGS,
    junior_absmean,
    pack_before_layer,
    pack_i2s_hex,
    unpack_i2s_hex,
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
from .templates.recipe_engine import (
    build_default_recipe_spec,
    parse_swarm_recipe,
    validate_recipe_policy,
)

__all__ = [
    "__protocol__",
    "__rate__",
    "BIND_HOST",
    "FLAGS",
    "junior_absmean",
    "pack_before_layer",
    "pack_i2s_hex",
    "unpack_i2s_hex",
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
