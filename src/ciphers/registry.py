"""Central plugin registry for 3 Puzzle Hunt + 4 Grand Synthesis + 3 Photo-Native + 14 classic + 11 Mastermind/cryptic + 1 Dual-Geo ciphers."""
from __future__ import annotations

import hashlib
from typing import Any

from .base import CipherPlugin
from .circle_ciphers import CaesarWheelCipher, ClockDialCipher, RailFenceCipher
from .cryptic_visual_ciphers import CRYPTIC_VISUAL_CIPHERS
from .dual_geo_cipher import DualGeoChainCipher
from .glyph_ciphers import IdiomCrosswordCipher, RadicalCombineCipher, StrokeTransformCipher
from .grand_synthesis import GRAND_SYNTHESIS_CIPHERS
from .grid_ciphers import BinaryGridCipher, BookCipher, GridWalkCipher
from .mastermind_ciphers import MASTERMIND_CIPHERS
from .perspective_ciphers import ConvergingRayCipher, VPCrosshairCipher
from .photo_native_ciphers import PHOTO_NATIVE_CIPHERS
from .puzzlehunt_ciphers import PUZZLE_HUNT_CIPHERS
from .symmetry_ciphers import AtbashCipher, MirrorTextCipher, MirrorZoneCipher

ALL_CIPHERS: tuple[CipherPlugin, ...] = (
    # grid (3)
    BookCipher(),
    GridWalkCipher(),
    BinaryGridCipher(),
    # circle (3)
    CaesarWheelCipher(),
    ClockDialCipher(),
    RailFenceCipher(),
    # symmetry (3)
    MirrorZoneCipher(),
    MirrorTextCipher(),
    AtbashCipher(),
    # perspective (2)
    VPCrosshairCipher(),
    ConvergingRayCipher(),
    # glyph (3)
    RadicalCombineCipher(),
    IdiomCrosswordCipher(),
    StrokeTransformCipher(),
)

ALL_MASTERMIND_CIPHERS: tuple[CipherPlugin, ...] = MASTERMIND_CIPHERS + CRYPTIC_VISUAL_CIPHERS
DUAL_GEO_CIPHERS: tuple[CipherPlugin, ...] = (DualGeoChainCipher(),)

CIPHER_REGISTRY: dict[str, CipherPlugin] = {c.name: c for c in ALL_CIPHERS}
MASTERMIND_REGISTRY: dict[str, CipherPlugin] = {c.name: c for c in ALL_MASTERMIND_CIPHERS}
PHOTO_NATIVE_REGISTRY: dict[str, CipherPlugin] = {c.name: c for c in PHOTO_NATIVE_CIPHERS}
GRAND_SYNTHESIS_REGISTRY: dict[str, CipherPlugin] = {c.name: c for c in GRAND_SYNTHESIS_CIPHERS}
PUZZLE_HUNT_REGISTRY: dict[str, CipherPlugin] = {c.name: c for c in PUZZLE_HUNT_CIPHERS}
DUAL_GEO_REGISTRY: dict[str, CipherPlugin] = {c.name: c for c in DUAL_GEO_CIPHERS}

ALL_REGISTERED_CIPHERS: tuple[CipherPlugin, ...] = (
    PUZZLE_HUNT_CIPHERS
    + GRAND_SYNTHESIS_CIPHERS
    + PHOTO_NATIVE_CIPHERS
    + ALL_CIPHERS
    + ALL_MASTERMIND_CIPHERS
    + DUAL_GEO_CIPHERS
)
FULL_CIPHER_REGISTRY: dict[str, CipherPlugin] = {
    **PUZZLE_HUNT_REGISTRY,
    **GRAND_SYNTHESIS_REGISTRY,
    **PHOTO_NATIVE_REGISTRY,
    **CIPHER_REGISTRY,
    **MASTERMIND_REGISTRY,
    **DUAL_GEO_REGISTRY,
}

DEFAULT_CIPHER_BY_MODE: dict[str, str] = {
    "grid": "book_cipher",
    "circle": "caesar_wheel",
    "symmetry": "mirror_zone",
    "perspective": "vp_crosshair",
    "glyph": "radical_combine",
}

# Core 10 zero-option visual/deductive Mastermind ciphers (mirror_logic_chain is retained in
# MASTERMIND_REGISTRY for backward compatibility, not in the default Mastermind auto pool).
MASTERMIND_CORE_POOL: tuple[str, ...] = (
    "mirror_xor_reveal",
    "anamorphic_vp",
    "polar_semaphore",
    "cardan_grille",
    "depth_strata",
    "vigenere_deduction",
    "visual_crypto",
    "rgb_filter",
    "scytale_wrap",
    "hidden_arch_code",
)

MASTERMIND_AFFINITY_BY_MODE: dict[str, tuple[str, ...]] = {
    "symmetry": ("mirror_xor_reveal", "visual_crypto", "hidden_arch_code", "depth_strata", "vigenere_deduction"),
    "perspective": ("anamorphic_vp", "rgb_filter", "hidden_arch_code", "depth_strata", "vigenere_deduction"),
    "circle": ("polar_semaphore", "scytale_wrap", "hidden_arch_code", "vigenere_deduction", "depth_strata"),
    "grid": ("cardan_grille", "hidden_arch_code", "visual_crypto", "scytale_wrap", "depth_strata"),
    "glyph": ("vigenere_deduction", "hidden_arch_code", "visual_crypto", "rgb_filter", "depth_strata"),
}


def get_cipher(name: str) -> CipherPlugin:
    key = str(name).strip().lower()
    if key not in FULL_CIPHER_REGISTRY:
        valid = ", ".join(FULL_CIPHER_REGISTRY.keys())
        raise ValueError(f"Unknown cipher {name!r}. Available ciphers: {valid}")
    return FULL_CIPHER_REGISTRY[key]


def list_ciphers(mode: str | None = None, *, include_mastermind: bool = False) -> list[CipherPlugin]:
    if mode == "puzzle_hunt":
        return list(PUZZLE_HUNT_CIPHERS)
    if mode == "grand_synthesis":
        return list(GRAND_SYNTHESIS_CIPHERS)
    if mode == "photo_native":
        return list(PHOTO_NATIVE_CIPHERS)
    if mode == "mastermind":
        return list(ALL_MASTERMIND_CIPHERS)
    if mode == "dual_geo":
        return list(DUAL_GEO_CIPHERS)
    pool = ALL_REGISTERED_CIPHERS if include_mastermind else ALL_CIPHERS
    if mode is None:
        return list(pool)
    return [c for c in pool if c.mode == mode]


def select_cipher(
    analysis: dict[str, Any],
    *,
    cipher_name: str | None = None,
    seed_key: str = "",
    difficulty: str = "normal",
) -> CipherPlugin:
    """Select an applicable cipher plugin.

    - `cipher_name == "puzzle_hunt"`: smartly routes across the 3 PuzzleCat-style Puzzle Hunt
      mechanics (`arch_isis_extract`, `facade_star_battle`, `facade_nonogram`) deterministically.
    - `cipher_name == "grand_synthesis"`: smartly routes across the 4 Grand Synthesis
      multi-feature dossiers deterministically.
    - `cipher_name == "photo_native"`: smartly routes across the 3 Photo-Native canvas
      mechanics (`tracing_overlay`, `witness_trace`, `gorogoa_slices`) deterministically.
    - Explicit cipher name (puzzle_hunt, grand_synthesis, photo_native, classic, or mastermind): returns that exact plugin.
    - `difficulty == "mastermind"` and `cipher_name in (None, "auto")`: routes each geometry mode
      to its signature zero-option visual-reveal Mastermind cipher.
    - `cipher_name is None`: returns the mode's classic default cipher (backward compatibility).
    - `cipher_name == "auto"`: filters by `can_handle(analysis)` within the analysis mode and
      deterministically picks a diverse cipher using `seed_key` hash.
    """
    mode = str(analysis.get("mode", "grid"))

    if cipher_name is not None:
        req = str(cipher_name).strip().lower()
        if req == "puzzle_hunt":
            digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
            return PUZZLE_HUNT_CIPHERS[digest % len(PUZZLE_HUNT_CIPHERS)]
        if req == "grand_synthesis":
            digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
            return GRAND_SYNTHESIS_CIPHERS[digest % len(GRAND_SYNTHESIS_CIPHERS)]
        if req == "photo_native":
            digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
            return PHOTO_NATIVE_CIPHERS[digest % len(PHOTO_NATIVE_CIPHERS)]
        if req != "auto":
            return get_cipher(req)

    if difficulty == "mastermind":
        primary_by_mode = {
            "symmetry": "mirror_xor_reveal",
            "perspective": "anamorphic_vp",
            "circle": "polar_semaphore",
            "grid": "cardan_grille",
        }
        if mode in primary_by_mode:
            return MASTERMIND_REGISTRY[primary_by_mode[mode]]

        preferred_names = MASTERMIND_AFFINITY_BY_MODE.get(
            mode,
            ("depth_strata", "vigenere_deduction", "cardan_grille"),
        )
        candidates = [
            MASTERMIND_REGISTRY[name]
            for name in preferred_names
            if MASTERMIND_REGISTRY[name].can_handle(analysis)
        ]
        if not candidates:
            candidates = [MASTERMIND_REGISTRY[name] for name in MASTERMIND_CORE_POOL]
        digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
        top_pool = candidates[:2] if len(candidates) >= 2 else candidates
        return top_pool[digest % len(top_pool)]

    if cipher_name is None:
        default_name = DEFAULT_CIPHER_BY_MODE.get(mode)
        if default_name is None:
            raise ValueError(f"Unsupported puzzle mode: {mode!r}")
        return CIPHER_REGISTRY[default_name]

    candidates = [c for c in ALL_CIPHERS if c.mode == mode and c.can_handle(analysis)]
    if not candidates:
        fallback_name = DEFAULT_CIPHER_BY_MODE.get(mode)
        if fallback_name is None:
            raise ValueError(f"Unsupported puzzle mode: {mode!r}")
        return CIPHER_REGISTRY[fallback_name]

    digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    return candidates[digest % len(candidates)]
