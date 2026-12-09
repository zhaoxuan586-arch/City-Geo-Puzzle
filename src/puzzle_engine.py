"""Cross-modal literary matching and pluggable 14-cipher deterministic puzzle engine."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

from src.ciphers import (
    DEFAULT_GLYPH_IDIOMS_PATH,
    DEFAULT_GLYPH_RIDDLES_PATH,
    apply_hard_layer,
    atbash_transform,
    caesar_shift_text,
    list_ciphers,
    load_glyph_idioms,
    load_glyph_riddles,
    normalize_answer,
    rail_fence_decrypt,
    rail_fence_encrypt,
    select_cipher,
    verify_tracing_overlay,
    verify_witness_trace,
)
from src.ciphers.base import stable_seed

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KB_PATH = ROOT_DIR / "data" / "literature_kb.json"
DEFAULT_KB_DIR = ROOT_DIR / "data" / "kb"
DEFAULT_EMBED_CACHE_DIR = ROOT_DIR / "outputs" / "cache"


def load_literature_kb(kb_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load literature KB from a single JSON file or auto-merged directory (`data/kb/*.json`)."""
    if kb_path is None:
        if DEFAULT_KB_DIR.is_dir() and any(DEFAULT_KB_DIR.glob("*.json")):
            path = DEFAULT_KB_DIR
        else:
            path = DEFAULT_KB_PATH
    else:
        path = Path(kb_path)

    if path.is_dir():
        entries: list[dict[str, Any]] = []
        for fp in sorted(path.glob("*.json")):
            chunk = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(chunk, list):
                entries.extend(chunk)
        if not entries:
            raise ValueError(f"Literature KB directory {path} contains no entries")
        return entries

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Literature KB at {path} must be a non-empty JSON list")
    return data


def _kb_fingerprint(kb_entries: list[dict[str, Any]], vision: Any) -> str:
    h = hashlib.sha256()
    lora_tag = str(getattr(vision, "clip_lora_path", "") or "base")
    h.update(lora_tag.encode("utf-8"))
    for entry in kb_entries:
        h.update(str(entry.get("id", "")).encode("utf-8"))
        h.update(b":")
        h.update(str(entry.get("retrieval_text", "")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def get_or_compute_text_embeddings(
    kb_entries: list[dict[str, Any]],
    vision: Any,
    *,
    cache_dir: str | Path = DEFAULT_EMBED_CACHE_DIR,
) -> tuple[np.ndarray, bool]:
    """Compute or load cached normalized text embeddings for `kb_entries`."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    fp = _kb_fingerprint(kb_entries, vision)
    cache_file = cdir / f"kb_text_embeds_{fp}.npz"
    if cache_file.is_file():
        try:
            loaded = np.load(cache_file)
            mat = np.asarray(loaded["embeddings"], dtype=np.float32)
            if mat.shape[0] == len(kb_entries):
                return mat, True
        except Exception:
            pass

    texts = [str(e.get("retrieval_text", "")) for e in kb_entries]
    mat = np.asarray(vision.encode_texts(texts), dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-8)
    np.savez_compressed(cache_file, embeddings=mat)
    return mat, False


def compute_verify_hash(puzzle_id: str, answer: str) -> str:
    token = f"{puzzle_id}:{normalize_answer(answer)}".encode("utf-8")
    return hashlib.sha256(token).hexdigest()


def verify_puzzle_answer(
    puzzle: dict[str, Any],
    user_answer: str | list[str] | dict[str, Any],
) -> dict[str, Any]:
    puzzle_id = str(puzzle.get("puzzle_id", ""))
    cipher_name = str(puzzle.get("cipher", ""))
    payload = puzzle.get("cipher_payload") or {}
    ptype = str(payload.get("type", ""))

    # Structured Photo-Native verification: tracing_overlay alignment
    if cipher_name == "tracing_overlay" or ptype == "tracing_overlay":
        res = verify_tracing_overlay(payload, user_answer)
        return {
            **res,
            "puzzle_id": puzzle_id,
            "mode": puzzle.get("mode"),
            "cipher": cipher_name or "tracing_overlay",
            "difficulty": puzzle.get("difficulty", "normal"),
            "submitted": user_answer,
        }

    # Structured Photo-Native verification: witness_trace node path
    if cipher_name == "witness_trace" or ptype == "witness_trace":
        res = verify_witness_trace(payload, user_answer)
        return {
            **res,
            "puzzle_id": puzzle_id,
            "mode": puzzle.get("mode"),
            "cipher": cipher_name or "witness_trace",
            "difficulty": puzzle.get("difficulty", "normal"),
            "submitted": user_answer,
        }

    # Text-based verification (classic, mastermind, and gorogoa_slices Hanzi)
    if isinstance(user_answer, dict):
        raw_text = str(user_answer.get("answer") or "")
    else:
        raw_text = str(user_answer or "")

    expected_hash = str(puzzle.get("verify_hash", ""))
    cleaned = normalize_answer(raw_text)
    passed = bool(cleaned) and compute_verify_hash(puzzle_id, cleaned) == expected_hash
    return {
        "passed": passed,
        "puzzle_id": puzzle_id,
        "mode": puzzle.get("mode"),
        "cipher": puzzle.get("cipher"),
        "difficulty": puzzle.get("difficulty", "normal"),
        "submitted": raw_text.strip(),
        "message": "解密成功！几何坐标与文学密文完全匹配。" if passed else "密码不正确，请重新核对实景几何特征与提示。",
    }


def match_literature(
    image_bgr: np.ndarray,
    mode: str,
    kb_entries: list[dict[str, Any]],
    *,
    vision: Any = None,
    use_lora: bool = False,
    genre: str | None = None,
    top_k: int = 3,
    cache_dir: str | Path = DEFAULT_EMBED_CACHE_DIR,
) -> dict[str, Any]:
    """Match the scene image to the best literary excerpt in `mode` (and optional `genre`)."""
    pool = list(kb_entries)
    if genre:
        genre_filtered = [e for e in pool if e.get("genre") == genre]
        if genre_filtered:
            pool = genre_filtered
    mode_filtered = [e for e in pool if e.get("category") in (mode, "cross_scene")]
    candidates = mode_filtered or pool
    cand_indices = [kb_entries.index(e) for e in candidates]

    if vision is not None:
        # Fast cached embedding path when vision exposes encode_texts + encode_image.
        if hasattr(vision, "encode_texts") and hasattr(vision, "encode_image"):
            try:
                text_mat, cache_hit = get_or_compute_text_embeddings(kb_entries, vision, cache_dir=cache_dir)
                img_vec = np.asarray(vision.encode_image(image_bgr), dtype=np.float32).reshape(-1)
                img_vec = img_vec / max(float(np.linalg.norm(img_vec)), 1e-8)
                sub_mat = text_mat[cand_indices]
                sims = sub_mat @ img_vec
                order = np.argsort(-sims)
                k = max(1, min(int(top_k), len(order)))
                top_cands = [
                    {**candidates[int(idx)], "similarity_score": round(float(sims[int(idx)]), 4)}
                    for idx in order[:k]
                ]
                chosen = top_cands[0]
                base_method = "chinese_clip_lora" if use_lora else "chinese_clip"
                method = f"{base_method}_cached" if cache_hit else base_method
                return {
                    **chosen,
                    "matching_method": method,
                    "cache_hit": cache_hit,
                    "top_candidates": top_cands,
                }
            except Exception:
                pass

        # Fallback classify() interface
        if hasattr(vision, "classify"):
            prompts = {entry["id"]: entry["retrieval_text"] for entry in candidates}
            try:
                winner_id, scores = vision.classify(image_bgr, prompts)
                ranked = sorted(
                    candidates,
                    key=lambda e: float(scores.get(e["id"], 0.0)),
                    reverse=True,
                )
                k = max(1, min(int(top_k), len(ranked)))
                top_cands = [
                    {**e, "similarity_score": round(float(scores.get(e["id"], 0.0)), 4)}
                    for e in ranked[:k]
                ]
                chosen = next((c for c in top_cands if c["id"] == winner_id), top_cands[0])
                return {
                    **chosen,
                    "matching_method": "chinese_clip_lora" if use_lora else "chinese_clip",
                    "cache_hit": False,
                    "top_candidates": top_cands,
                }
            except Exception:
                pass

    # Deterministic offline fallback
    sig = f"{mode}:{genre or ''}:{image_bgr.shape}:{float(np.mean(image_bgr)):.3f}"
    start = stable_seed(sig) % len(candidates)
    k = max(1, min(int(top_k), len(candidates)))
    top_cands = [
        {**candidates[(start + i) % len(candidates)], "similarity_score": None}
        for i in range(k)
    ]
    return {
        **top_cands[0],
        "matching_method": "deterministic_fallback",
        "cache_hit": False,
        "top_candidates": top_cands,
    }


def _ensure_three_tier_hints(
    core: dict[str, Any],
    mode: str,
    difficulty: str,
) -> list[str]:
    """Guarantee every puzzle exposes a 3-tier progressive hint ladder [微光, 破局, 明示规则]."""
    raw_hints = core.get("hints")
    if isinstance(raw_hints, list) and len(raw_hints) >= 3:
        return [str(h) for h in raw_hints[:3]]

    base_hint = str(core.get("hint", "")).strip()
    mode_nudges = {
        "grid": (
            "先不要急着读文字，把目光投向建筑立面整齐排布的窗格阵列，寻找与众不同的行与列。",
            "数清实景立面的行列坐标（或明暗/异常窗格的位置），再对照下方密码矩阵逐格映射。",
        ),
        "circle": (
            "留意实景照片中的圆形轮廓、辐射辐条或表盘指针方向，圆环角度往往藏着关键数字。",
            "将画面中的指针朝向或辐条数量转化为表盘刻度/移位步数，再配合下方交互转盘尝试逆推。",
        ),
        "symmetry": (
            "沿着画面正中央的中轴线向左右两侧仔细比对，哪一侧出现了打破完美镜面的细微差异？",
            "根据左右对称破缺的方位或整体对称度，在下方镜像规则中筛选出对应的口令或逆序操作。",
        ),
        "perspective": (
            "顺着建筑长廊两侧向远方收束的线条延伸视线，先找到所有平行线交汇的「消失点」。",
            "判断消失点落于画面的哪个象限或偏左/中/右位置，再沿对应的透视射线依次读取字符。",
        ),
        "glyph": (
            "把建筑当成一幅巨大的线描剪影，退后一步眯眼看，它的主干线条最像哪一个汉字？",
            "确定建筑主干所对应的象形汉字后，将其代入下方的字谜推演式或十字成语交汇格中求解。",
        ),
    }
    t1, t2 = mode_nudges.get(
        mode,
        (
            "静心观察实景照片中最突出的几何秩序与异常细节，它们与下方文学密文一一对应。",
            "将画面中提取的几何特征（方位、数量或轮廓）代入下方交互工作台逐步尝试验证。",
        ),
    )
    if difficulty == "hard":
        t2 = "本关为双层套娃谜题：先由实景几何解出第一层中间密钥，再按第二层公式派生凯撒偏移量 K₂。"
    t3 = base_hint or "结合实景几何特征与密文规则逐步逆推，即可还原最终通关密码。"
    return [t1, t2, t3]


def build_puzzle_from_analysis(
    analysis: dict[str, Any],
    literature: dict[str, Any],
    *,
    secret: str | None = None,
    diagnostic_image: str | None = None,
    source_image: str | None = None,
    glyph_match: list[dict[str, Any]] | None = None,
    glyph_overlay_image: str | None = None,
    cipher: str | None = None,
    difficulty: str = "normal",
    seed: int | None = None,
    riddle_seed: str | None = None,
    image_bgr: np.ndarray | None = None,
    wireframe_lines: Any = None,
    slices_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic, verifiable puzzle JSON dict via the pluggable cipher registry."""
    if difficulty not in ("normal", "hard", "mastermind"):
        raise ValueError(
            f"Unsupported difficulty: {difficulty!r} (expected 'normal', 'hard', or 'mastermind')"
        )

    mode = str(analysis["mode"])
    metrics = dict(analysis.get("metrics") or {})
    image_info = dict(analysis.get("image") or {})
    effective_glyphs = list(
        glyph_match
        if glyph_match is not None
        else (analysis.get("glyph_match") or metrics.get("glyph_match") or [])
    )

    enriched_analysis = {
        **analysis,
        "metrics": metrics,
        "image": image_info,
        "glyph_match": effective_glyphs,
        "riddle_seed": riddle_seed,
        "_source_image": source_image or image_info.get("filename"),
    }
    if image_bgr is not None:
        enriched_analysis["_image_bgr"] = image_bgr
    if wireframe_lines is not None:
        enriched_analysis["_wireframe_lines"] = wireframe_lines
    if slices_dir is not None:
        enriched_analysis["_slices_dir"] = str(slices_dir)

    seed_suffix = f":{riddle_seed}" if riddle_seed is not None else ""
    base_seed_key = f"{source_image or image_info.get('filename', 'scene')}:{mode}:{literature.get('id', '')}{seed_suffix}"
    plugin = select_cipher(
        enriched_analysis,
        cipher_name=cipher,
        seed_key=base_seed_key,
        difficulty=difficulty,
    )

    is_mastermind_plugin = plugin.mode == "mastermind"
    is_photo_native_plugin = plugin.mode == "photo_native"
    is_grand_synthesis_plugin = plugin.mode == "grand_synthesis"
    is_puzzle_hunt_plugin = plugin.mode == "puzzle_hunt"
    effective_difficulty = "mastermind" if (is_mastermind_plugin and difficulty == "normal") else difficulty

    if is_grand_synthesis_plugin or is_puzzle_hunt_plugin:
        from src.multifeature_extractor import extract_multifeature_profile

        enriched_analysis["_multifeature"] = extract_multifeature_profile(
            image_bgr,
            analysis=enriched_analysis,
            wireframe_lines=wireframe_lines,
            glyph_match=effective_glyphs,
        )

    rng_seed = seed if seed is not None else stable_seed(f"{base_seed_key}:{plugin.name}:{effective_difficulty}")
    rng = random.Random(rng_seed)

    skip_hard_layer = is_photo_native_plugin or is_grand_synthesis_plugin or is_puzzle_hunt_plugin
    layer1_secret = None if (effective_difficulty == "hard" and not skip_hard_layer) else secret
    enriched_analysis["_difficulty"] = effective_difficulty
    core = plugin.generate(enriched_analysis, literature, layer1_secret, rng)

    if effective_difficulty == "hard" and not skip_hard_layer:
        core = apply_hard_layer(core, mode, literature, secret, rng)

    hints = _ensure_three_tier_hints(core, mode, effective_difficulty)

    id_seed = (
        base_seed_key
        if (cipher is None and effective_difficulty == "normal")
        else f"{base_seed_key}:{plugin.name}:{effective_difficulty}"
    )
    puzzle_id = f"geo-{mode}-{hashlib.sha256(id_seed.encode('utf-8')).hexdigest()[:8]}"
    answer = core["answer"]
    verify_hash = compute_verify_hash(puzzle_id, answer)

    return {
        "schema_version": 2,
        "puzzle_id": puzzle_id,
        "mode": mode,
        "cipher": plugin.name,
        "cipher_display_name": plugin.display_name,
        "cipher_badge_en": plugin.badge_en,
        "difficulty": effective_difficulty,
        "submode": core["submode"],
        "reliable": bool(analysis.get("reliable", False)),
        "status": analysis.get("status", metrics.get("status")),
        "source_image": source_image or image_info.get("filename"),
        "diagnostic_image": diagnostic_image or (analysis.get("outputs") or {}).get("diagnostic"),
        "glyph_overlay_image": glyph_overlay_image,
        "glyph_match": effective_glyphs,
        "literature": {
            "id": literature["id"],
            "author": literature["author"],
            "work": literature["work"],
            "excerpt": literature["excerpt"],
            "similarity_score": literature.get("similarity_score"),
            "matching_method": literature.get("matching_method"),
        },
        "riddle_title": core["riddle_title"],
        "riddle_body": core["riddle_body"],
        "cipher_payload": core["cipher_payload"],
        "hint": core["hint"],
        "hints": hints,
        "answer": answer,
        "verify_hash": verify_hash,
        "solution_steps": core["solution_steps"],
        "warnings": list(analysis.get("warnings") or []),
    }


__all__ = [
    "DEFAULT_EMBED_CACHE_DIR",
    "DEFAULT_GLYPH_IDIOMS_PATH",
    "DEFAULT_GLYPH_RIDDLES_PATH",
    "DEFAULT_KB_DIR",
    "DEFAULT_KB_PATH",
    "atbash_transform",
    "build_puzzle_from_analysis",
    "caesar_shift_text",
    "compute_verify_hash",
    "get_or_compute_text_embeddings",
    "list_ciphers",
    "load_glyph_idioms",
    "load_glyph_riddles",
    "load_literature_kb",
    "match_literature",
    "normalize_answer",
    "rail_fence_decrypt",
    "rail_fence_encrypt",
    "verify_puzzle_answer",
]
