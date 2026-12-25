# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""BitNet-mlx sovereign 1.58-bit ternary math engine (goldend-osai-omega/1)."""

__protocol__ = "goldend-osai-omega/1"
__rate__ = 0.05

from .core.trit_pack_front import (
    BIND_HOST,
    FLAGS,
    junior_absmean,
    pack_before_layer,
    pack_i2s_hex,
    unpack_i2s_hex,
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
]
