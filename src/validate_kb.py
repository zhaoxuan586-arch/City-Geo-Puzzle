"""Audit and validate the expanded literature KB and Chinese glyph riddle catalog."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.glyph_matcher import GLYPH_CATALOG

DEFAULT_KB_DIR = ROOT / "data" / "kb"
DEFAULT_LEGACY_KB = ROOT / "data" / "literature_kb.json"
DEFAULT_GLYPH_RIDDLES = ROOT / "data" / "glyph_riddles.json"

VALID_CATEGORIES = {"grid", "symmetry", "circle", "perspective", "cross_scene"}
VALID_GENRES = {
    "classical_poetry",
    "world_literature",
    "mystery",
    "architecture_math",
    "scifi_modern",
}
REQUIRED_LIT_FIELDS = (
    "id",
    "category",
    "genre",
    "author",
    "work",
    "excerpt",
    "retrieval_text",
    "mood",
    "scene_tags",
    "is_verbatim",
)
REQUIRED_RIDDLE_FIELDS = (
    "answer",
    "riddle_type",
    "radical",
    "formula_hint",
    "clue_prose",
    "shuowen_note",
)
VALID_RIDDLE_TYPES = {"compose", "stroke", "poetry_shuowen"}


def validate_literature_kb(
    kb_dir: Path = DEFAULT_KB_DIR,
    min_entries: int = 200,
    min_retrieval_len: int = 20,
    max_retrieval_len: int = 45,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    files = sorted(kb_dir.glob("*.json"))
    if not files:
        errors.append(f"No JSON files found under {kb_dir}")
        return errors, {}

    all_entries: list[tuple[str, dict[str, Any]]] = []
    file_counts: dict[str, int] = {}
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{fp.name}: JSON parse error: {exc}")
            continue
        if not isinstance(data, list) or not data:
            errors.append(f"{fp.name}: must be a non-empty JSON array")
            continue
        file_counts[fp.name] = len(data)
        for item in data:
            all_entries.append((fp.name, item))

    total = len(all_entries)
    if total < min_entries:
        errors.append(f"Total literature entries {total} < required minimum {min_entries}")

    seen_ids: dict[str, str] = {}
    seen_excerpts: dict[str, str] = {}
    seen_retrievals: dict[str, str] = {}
    by_category: Counter[str] = Counter()
    by_genre: Counter[str] = Counter()
    by_verbatim: Counter[str] = Counter()
    retrieval_lengths: list[int] = []
    excerpt_lengths: list[int] = []

    for fname, entry in all_entries:
        if not isinstance(entry, dict):
            errors.append(f"{fname}: non-object entry found")
            continue
        eid = str(entry.get("id", "<missing>"))
        for field in REQUIRED_LIT_FIELDS:
            if field not in entry:
                errors.append(f"{fname} [{eid}]: missing required field '{field}'")

        cat = entry.get("category")
        if cat not in VALID_CATEGORIES:
            errors.append(f"{fname} [{eid}]: invalid category {cat!r}")
        else:
            by_category[cat] += 1

        genre = entry.get("genre")
        if genre not in VALID_GENRES:
            errors.append(f"{fname} [{eid}]: invalid genre {genre!r}")
        else:
            by_genre[genre] += 1

        is_verb = entry.get("is_verbatim")
        if not isinstance(is_verb, bool):
            errors.append(f"{fname} [{eid}]: is_verbatim must be bool, got {type(is_verb).__name__}")
        else:
            by_verbatim["verbatim" if is_verb else "paraphrase"] += 1

        tags = entry.get("scene_tags")
        if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
            errors.append(f"{fname} [{eid}]: scene_tags must be a non-empty list of non-empty strings")

        for str_field in ("id", "author", "work", "excerpt", "retrieval_text", "mood"):
            val = entry.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{fname} [{eid}]: field '{str_field}' must be a non-empty string")

        rtext = str(entry.get("retrieval_text", "")).strip()
        rlen = len(rtext)
        retrieval_lengths.append(rlen)
        if rlen < min_retrieval_len or rlen > max_retrieval_len:
            errors.append(
                f"{fname} [{eid}]: retrieval_text length {rlen} outside [{min_retrieval_len}, {max_retrieval_len}]: {rtext!r}"
            )

        excerpt = str(entry.get("excerpt", "")).strip()
        elen = len(excerpt)
        excerpt_lengths.append(elen)
        min_elen = 10 if is_verb is True else 20
        if elen < min_elen or elen > 200:
            errors.append(f"{fname} [{eid}]: excerpt length {elen} outside [{min_elen}, 200]")

        if eid in seen_ids:
            errors.append(f"Duplicate id '{eid}' in {fname} (already in {seen_ids[eid]})")
        else:
            seen_ids[eid] = fname

        if excerpt in seen_excerpts:
            errors.append(f"Duplicate excerpt in {fname} [{eid}] (already in {seen_excerpts[excerpt]})")
        else:
            seen_excerpts[excerpt] = f"{fname}[{eid}]"

        if rtext in seen_retrievals:
            errors.append(f"Duplicate retrieval_text in {fname} [{eid}] (already in {seen_retrievals[rtext]})")
        else:
            seen_retrievals[rtext] = f"{fname}[{eid}]"

    stats = {
        "total_entries": total,
        "files": file_counts,
        "by_category": dict(sorted(by_category.items())),
        "by_genre": dict(sorted(by_genre.items())),
        "by_verbatim": dict(by_verbatim),
        "retrieval_len_min": min(retrieval_lengths) if retrieval_lengths else 0,
        "retrieval_len_max": max(retrieval_lengths) if retrieval_lengths else 0,
        "excerpt_len_min": min(excerpt_lengths) if excerpt_lengths else 0,
        "excerpt_len_max": max(excerpt_lengths) if excerpt_lengths else 0,
    }
    return errors, stats


def validate_glyph_catalog_and_riddles(
    riddles_path: Path = DEFAULT_GLYPH_RIDDLES,
    min_glyphs: int = 60,
    min_riddles: int = 150,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    catalog_chars = [item["char"] for item in GLYPH_CATALOG]
    if len(catalog_chars) != len(set(catalog_chars)):
        dups = [ch for ch, cnt in Counter(catalog_chars).items() if cnt > 1]
        errors.append(f"Duplicate characters in GLYPH_CATALOG: {dups}")
    if len(catalog_chars) < min_glyphs:
        errors.append(f"GLYPH_CATALOG count {len(catalog_chars)} < required minimum {min_glyphs}")

    try:
        riddles = json.loads(riddles_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"{riddles_path.name}: JSON parse error: {exc}")
        return errors, {}

    if not isinstance(riddles, dict):
        errors.append(f"{riddles_path.name}: root must be a JSON object")
        return errors, {}

    catalog_set = set(catalog_chars)
    riddle_keys = set(riddles.keys())
    missing_in_riddles = sorted(catalog_set - riddle_keys)
    extra_in_riddles = sorted(riddle_keys - catalog_set)
    if missing_in_riddles:
        errors.append(f"Characters in GLYPH_CATALOG missing from glyph_riddles.json: {missing_in_riddles}")
    if extra_in_riddles:
        errors.append(f"Characters in glyph_riddles.json not in GLYPH_CATALOG: {extra_in_riddles}")

    total_riddles = 0
    by_type: Counter[str] = Counter()
    min_per_char = 999
    max_per_char = 0
    seen_clues: dict[str, str] = {}

    for base_char, entries in riddles.items():
        if not isinstance(entries, list) or len(entries) < 2:
            errors.append(f"glyph '{base_char}': must have at least 2 riddles, got {len(entries) if isinstance(entries, list) else type(entries).__name__}")
            continue
        min_per_char = min(min_per_char, len(entries))
        max_per_char = max(max_per_char, len(entries))
        seen_answers_for_char: set[str] = set()
        for idx, entry in enumerate(entries, start=1):
            total_riddles += 1
            for field in REQUIRED_RIDDLE_FIELDS:
                val = entry.get(field)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"glyph '{base_char}' #{idx}: missing or empty '{field}'")
            rtype = entry.get("riddle_type")
            if rtype not in VALID_RIDDLE_TYPES:
                errors.append(f"glyph '{base_char}' #{idx}: invalid riddle_type {rtype!r}")
            else:
                by_type[rtype] += 1

            ans = str(entry.get("answer", "")).strip()
            if ans == base_char:
                errors.append(f"glyph '{base_char}' #{idx}: answer '{ans}' should not equal base char")
            if ans in seen_answers_for_char:
                errors.append(f"glyph '{base_char}' #{idx}: duplicate answer '{ans}' for same base char")
            seen_answers_for_char.add(ans)

            clue = str(entry.get("clue_prose", "")).strip()
            if clue in seen_clues:
                errors.append(f"glyph '{base_char}' #{idx}: duplicate clue_prose (already in {seen_clues[clue]})")
            else:
                seen_clues[clue] = f"{base_char}#{idx}"

    if total_riddles < min_riddles:
        errors.append(f"Total glyph riddles {total_riddles} < required minimum {min_riddles}")

    stats = {
        "glyph_catalog_count": len(catalog_chars),
        "riddle_base_chars": len(riddles),
        "total_riddles": total_riddles,
        "min_riddles_per_char": min_per_char if riddles else 0,
        "max_riddles_per_char": max_per_char,
        "by_riddle_type": dict(sorted(by_type.items())),
    }
    return errors, stats


def run_validation(
    kb_dir: Path = DEFAULT_KB_DIR,
    riddles_path: Path = DEFAULT_GLYPH_RIDDLES,
) -> tuple[bool, dict[str, Any]]:
    lit_errors, lit_stats = validate_literature_kb(kb_dir)
    glyph_errors, glyph_stats = validate_glyph_catalog_and_riddles(riddles_path)
    all_errors = lit_errors + glyph_errors
    report = {
        "passed": len(all_errors) == 0,
        "literature": lit_stats,
        "glyphs": glyph_stats,
        "error_count": len(all_errors),
        "errors": all_errors,
    }
    return len(all_errors) == 0, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--riddles", type=Path, default=DEFAULT_GLYPH_RIDDLES)
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args()

    passed, report = run_validation(args.kb_dir, args.riddles)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        lit = report["literature"]
        gl = report["glyphs"]
        print("=" * 64)
        print("city_geo_puzzle Knowledge Base & Glyph Riddle Audit")
        print("=" * 64)
        print(f"Literature KB total : {lit.get('total_entries', 0)} entries")
        print(f"  By file           : {lit.get('files', {})}")
        print(f"  By category       : {lit.get('by_category', {})}")
        print(f"  By genre          : {lit.get('by_genre', {})}")
        print(f"  Verbatim vs para  : {lit.get('by_verbatim', {})}")
        print(
            f"  retrieval_text len: {lit.get('retrieval_len_min', 0)} ~ {lit.get('retrieval_len_max', 0)} chars"
        )
        print("-" * 64)
        print(f"Glyph catalog chars : {gl.get('glyph_catalog_count', 0)}")
        print(
            f"Glyph riddles total : {gl.get('total_riddles', 0)} "
            f"({gl.get('min_riddles_per_char', 0)}~{gl.get('max_riddles_per_char', 0)} per char)"
        )
        print(f"  By riddle_type    : {gl.get('by_riddle_type', {})}")
        print("=" * 64)
        if passed:
            print("STATUS: PASS (0 errors)")
        else:
            print(f"STATUS: FAIL ({report['error_count']} errors)")
            for err in report["errors"]:
                print(f"  - {err}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
