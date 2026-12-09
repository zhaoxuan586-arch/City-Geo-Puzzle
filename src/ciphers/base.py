"""Base interfaces and shared utilities for pluggable geometric cipher modules."""
from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

DEFAULT_GLYPH_RIDDLES_PATH = Path(__file__).resolve().parents[2] / "data" / "glyph_riddles.json"
DEFAULT_GLYPH_IDIOMS_PATH = Path(__file__).resolve().parents[2] / "data" / "glyph_idioms.json"

DEFAULT_SECRETS: dict[str, list[str]] = {
    "grid": ["SIYUAN", "BABEL", "LIBRARY", "EASTGATE", "MATRIX", "CODEX"],
    "circle": ["SIYUAN", "LIBRARY", "NORTH", "COMPASS", "ASTROLOBE", "MERIDIAN"],
    "symmetry": ["VALDRADA", "MIRROR", "REFLECT", "TWINHALL", "AXIS", "PARADOX"],
    "perspective": ["HORIZON", "CORRIDOR", "VANISH", "NORTHGATE", "FOCUS", "VECTOR"],
}

SHORT_4_SECRETS: dict[str, list[str]] = {
    "grid": ["GATE", "ARCH", "CODE", "GRID", "DOOR", "HALL"],
    "circle": ["NOON", "TIME", "DOME", "RING", "STAR", "DIAL"],
    "symmetry": ["TWIN", "AXIS", "ECHO", "HALF", "DUAL", "VOID"],
    "perspective": ["PATH", "LINE", "DEEP", "GATE", "BEAM", "ROAD"],
}

SHORT_5_SECRETS: dict[str, list[str]] = {
    "grid": ["BABEL", "CODEX", "VAULT", "PLAZA", "TOWER"],
    "circle": ["NORTH", "CLOCK", "ORBIT", "ROUND", "SPOKE"],
    "symmetry": ["GLASS", "PRISM", "TWINS", "SHADE", "ALIGN"],
    "perspective": ["DEPTH", "VISTA", "FOCUS", "POINT", "TRAIL"],
}

DECOY_POOL: dict[str, list[str]] = {
    "grid": [
        "CORRIDOR", "ARCHIVE", "STAIRWAY", "LANTERN", "PAVILION", "GALLERY",
        "COURTYARD", "MONOLITH", "TERRACE", "ATRIUM", "ARCADE", "BALCONY",
        "CLOISTER", "FOUNTAIN", "ROTUNDA", "BELFRY", "PORTICO", "VERANDA",
        "PARAPET", "FACADE", "LATTICE", "CHAMBER", "PASSAGE", "ALCOVE",
        "OBELISK", "PIAZZA", "SOLSTICE", "MERIDIAN", "EQUINOX", "ZENITH",
        "COMPASS", "CHRONO", "CIPHER", "CODEX", "FOLIO", "INDEX",
        "LEDGER", "SCROLL", "SIGIL", "PRISM", "APEX", "NEXUS",
        "ORBIT", "VAULT", "SPIRE", "TOWER", "PLAZA", "GATEWAY",
    ],
    "symmetry": [
        "VALDRADA", "MIRROR", "REFLECT", "TWINHALL", "AXIS", "SHADOW",
        "PHANTOM", "SILHOUET", "ECLIPSE", "PARADOX", "CHIMERA", "DUALITY",
    ],
    "perspective": [
        "HORIZON", "CORRIDOR", "VANISH", "NORTHGATE", "FOCUS", "VECTOR",
        "CONVERGE", "INFINITY", "DEPTH", "PATHWAY", "VISTA", "AVENUE",
        "TUNNEL", "PASSAGE", "TERMINUS",
    ],
    "circle": [
        "COMPASS", "MERIDIAN", "ROTUNDA", "SUNDIAL", "EQUINOX", "SOLSTICE",
        "PENDULUM", "ASTROLOBE", "CHRONOS", "AZIMUTH", "ZENITH", "HOROLOGY",
    ],
}

MIRROR_ROWS = [("top", "上部"), ("middle", "中部"), ("bottom", "下部")]
MIRROR_COLS = [("left", "左翼"), ("right", "右翼")]


def normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).upper()


def stable_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def caesar_shift_text(text: str, shift: int) -> str:
    """Shift ASCII uppercase letters by `shift` mod 26; preserve digits/spaces/symbols."""
    out = []
    step = int(shift) % 26
    for ch in text.upper():
        if "A" <= ch <= "Z":
            out.append(chr((ord(ch) - ord("A") + step) % 26 + ord("A")))
        else:
            out.append(ch)
    return "".join(out)


def atbash_transform(text: str) -> str:
    """Apply Atbash mirror substitution (A<->Z, B<->Y, ...) to ASCII letters."""
    out = []
    for ch in text.upper():
        if "A" <= ch <= "Z":
            out.append(chr(ord("Z") - (ord(ch) - ord("A"))))
        else:
            out.append(ch)
    return "".join(out)


def rail_fence_encrypt(text: str, rails: int) -> str:
    """Encrypt text using classic zigzag Rail Fence cipher with `rails` rails."""
    clean = str(text)
    if rails <= 1 or rails >= len(clean):
        return clean
    buckets: list[list[str]] = [[] for _ in range(rails)]
    row = 0
    direction = 1
    for ch in clean:
        buckets[row].append(ch)
        if row == 0:
            direction = 1
        elif row == rails - 1:
            direction = -1
        row += direction
    return "".join("".join(b) for b in buckets)


def rail_fence_decrypt(ciphertext: str, rails: int) -> str:
    """Decrypt a Rail Fence ciphertext with `rails` rails (used for verification & tests)."""
    n = len(ciphertext)
    if rails <= 1 or rails >= n:
        return ciphertext
    pattern: list[int] = []
    row, direction = 0, 1
    for _ in range(n):
        pattern.append(row)
        if row == 0:
            direction = 1
        elif row == rails - 1:
            direction = -1
        row += direction
    counts = [pattern.count(r) for r in range(rails)]
    rails_chars: list[list[str]] = []
    idx = 0
    for c in counts:
        rails_chars.append(list(ciphertext[idx:idx + c]))
        idx += c
    cursors = [0] * rails
    out = []
    for r in pattern:
        out.append(rails_chars[r][cursors[r]])
        cursors[r] += 1
    return "".join(out)


def pick_default_secret(mode: str, rng: random.Random, *, length: int | None = None) -> str:
    if length == 4:
        pool = SHORT_4_SECRETS.get(mode, SHORT_4_SECRETS["grid"])
    elif length == 5:
        pool = SHORT_5_SECRETS.get(mode, SHORT_5_SECRETS["grid"])
    else:
        pool = DEFAULT_SECRETS.get(mode, DEFAULT_SECRETS["grid"])
    return pool[rng.randrange(len(pool))]


def pick_decoys(mode: str, count: int, exclude: str, rng: random.Random) -> list[str]:
    norm_ex = normalize_answer(exclude)
    base = [w for w in DECOY_POOL.get(mode, DECOY_POOL["grid"]) if normalize_answer(w) != norm_ex]
    offset = rng.randrange(len(base)) if base else 0
    rotated = base[offset:] + base[:offset]
    while len(rotated) < count:
        rotated.append(f"CODE{len(rotated) + 1:02d}")
    return rotated[:count]


def split_secret_into_chunks(secret: str, n: int) -> list[str]:
    if n <= 1:
        return [secret]
    q, rem = divmod(len(secret), n)
    chunks = []
    idx = 0
    for i in range(n):
        size = q + (1 if i < rem else 0)
        chunks.append(secret[idx:idx + size])
        idx += size
    return chunks


def extract_hanzi(text: str) -> list[str]:
    return [ch for ch in str(text) if "\u4e00" <= ch <= "\u9fff"]


def load_glyph_riddles(riddles_path: str | Path = DEFAULT_GLYPH_RIDDLES_PATH) -> dict[str, list[dict[str, Any]]]:
    path = Path(riddles_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Glyph riddles at {path} must be a non-empty JSON object")
    return data


def load_glyph_idioms(idioms_path: str | Path = DEFAULT_GLYPH_IDIOMS_PATH) -> dict[str, list[dict[str, Any]]]:
    path = Path(idioms_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Glyph idioms at {path} must be a non-empty JSON object")
    return data


class CipherPlugin(ABC):
    """Abstract base class for all 14 geometric cipher plugins."""

    name: str
    mode: str
    display_name: str
    badge_en: str
    description: str

    @abstractmethod
    def can_handle(self, analysis: dict[str, Any]) -> bool:
        """Return True if this cipher can deterministically generate a puzzle from `analysis`."""

    @abstractmethod
    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        """Generate a puzzle core dict containing submode, riddle_title, riddle_body, cipher_payload, hint, answer, solution_steps."""
