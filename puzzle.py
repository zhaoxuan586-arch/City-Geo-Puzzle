"""CLI entry for generating interactive geo-literary puzzles and verifying answers."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2

import main as analyzer_main
from src.ciphers import (
    ALL_MASTERMIND_CIPHERS,
    ALL_REGISTERED_CIPHERS,
    FULL_CIPHER_REGISTRY,
    compute_depth_strata_features,
    estimate_symmetry_axis_x,
    get_cipher,
)
from src.glyph_matcher import match_chinese_glyph, render_glyph_overlay
from src.puzzle_card import render_puzzle_card_html
from src.puzzle_engine import (
    DEFAULT_KB_PATH,
    build_puzzle_from_analysis,
    load_literature_kb,
    match_literature,
    verify_puzzle_answer,
)
from src.vision_models import VisionModels, detect_opencv_lines

PUZZLE_MODES = (*analyzer_main.MODES, "glyph")
CIPHER_CHOICES = ("auto", "grand_synthesis", "photo_native", *FULL_CIPHER_REGISTRY.keys())

MODE_ORDER = ("grand_synthesis", "photo_native", "grid", "circle", "symmetry", "perspective", "glyph", "mastermind")
MODE_TITLES = {
    "grand_synthesis": "全维综合档案 (grand_synthesis · 首推)",
    "photo_native": "实景画布模式 (photo_native)",
    "grid": "网格模式 (grid)",
    "circle": "圆环模式 (circle)",
    "symmetry": "对称模式 (symmetry)",
    "perspective": "透视模式 (perspective)",
    "glyph": "象形字模式 (glyph)",
    "mastermind": "Mastermind 侦探烧脑级 (全模式通用)",
}


def cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-ciphers",
        action="store_true",
        help="List all 25 pluggable cipher modes (14 classic + 11 Mastermind)",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    gen = sub.add_parser("generate", help="Analyze a photo and generate a playable puzzle card")
    gen.add_argument("--image", type=Path, required=True, help="Input scene photo path")
    gen.add_argument("--mode", choices=PUZZLE_MODES, default="auto")
    gen.add_argument(
        "--cipher",
        choices=CIPHER_CHOICES,
        default="auto",
        help="Cipher plugin name or 'auto' for diverse deterministic selection",
    )
    gen.add_argument(
        "--difficulty",
        choices=("normal", "hard", "mastermind"),
        default="normal",
        help="Puzzle difficulty: 'normal', 'hard' (two-layer chained), or 'mastermind' (detective tier)",
    )
    gen.add_argument("--clip-lora", type=Path, help="Optional local Chinese-CLIP LoRA adapter directory")
    gen.add_argument("--secret", type=str, default=None, help="Optional custom answer string")
    gen.add_argument("--out", type=Path, default=Path("outputs/puzzles"))
    gen.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    gen.add_argument("--local-files-only", action="store_true", help="Never download weights")
    gen.add_argument("--geometry-only", action="store_true", help="Offline OpenCV geometry baseline")
    gen.add_argument("--full-diagnostic", action="store_true", help="Include all auxiliary maps in 2x2 panel")
    gen.add_argument(
        "--low-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Release each model immediately after inference (8GB Orin safe)",
    )
    gen.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH, help="Path to literature_kb.json")
    gen.add_argument(
        "--from-analysis",
        type=Path,
        default=None,
        help="Optional precomputed *_analysis.json from main.py to skip re-running vision models",
    )
    gen.add_argument("--json", action="store_true", help="Print puzzle JSON directly to stdout")

    ver = sub.add_parser("verify", help="Verify a player's answer against a generated *_puzzle.json")
    ver.add_argument("--puzzle", type=Path, required=True, help="Path to *_puzzle.json")
    ver.add_argument("--answer", type=str, required=True, help="Player submitted answer")
    return parser


def print_cipher_catalog() -> None:
    print("=" * 78)
    print(
        f"城市实景几何谜题引擎 · 已注册 {len(ALL_REGISTERED_CIPHERS)} 种插件化解密玩法"
        f"（14 经典 + {len(ALL_MASTERMIND_CIPHERS)} Mastermind）"
    )
    print("=" * 78)
    idx = 1
    for mode in MODE_ORDER:
        ciphers = [c for c in ALL_REGISTERED_CIPHERS if c.mode == mode]
        print(f"\n[{MODE_TITLES[mode]}] — 共 {len(ciphers)} 种")
        for c in ciphers:
            print(f"  {idx:02d}. {c.name:<18s} | {c.display_name} ({c.badge_en})")
            print(f"      {c.description}")
            idx += 1
    print("\n" + "-" * 78)
    print("用法示例：")
    print("  python puzzle.py generate --image <图片> --cipher auto --difficulty normal")
    print("  python puzzle.py generate --image <图片> --cipher grid_walk --difficulty hard")
    print("  python puzzle.py generate --image <图片> --cipher auto --difficulty mastermind")
    print("=" * 78)


def _print_payload_summary(payload: dict) -> None:
    ptype = payload.get("type", "")
    if ptype == "hard_chained":
        print("【第一层密文载荷】")
        _print_payload_summary(payload.get("layer1") or {})
        l2 = payload.get("layer2") or {}
        print(f"【第二层凯撒密文】{l2.get('ciphertext')}")
        print(f"【第二层派生规则】{l2.get('key_rule')}")
        return
    if ptype == "cardan_grille":
        size = payload.get("size", 5)
        print(f"【建筑光栅矩阵】{size}×{size}（开孔数: {payload.get('hole_count')}，来源: {payload.get('hole_source')}）")
        for idx, row in enumerate(payload.get("grid") or []):
            print(f"  R{idx + 1}  " + " ".join(str(ch) for ch in row))
    elif ptype == "depth_strata":
        print(f"【光学景深分层】来源: {payload.get('depth_source_label')} | 层数: {len(payload.get('layers') or [])}")
        print("  请在交互 HTML 谜题卡中拖动「景深对焦环」逐层合焦解密。")
    elif ptype == "vigenere_deduction":
        print(f"【多表密文】{payload.get('ciphertext')}  (长度: {payload.get('cipher_length')})")
    elif ptype == "mirror_xor_reveal":
        print(
            f"【镜像消对称矢量蓝图】总线段: {len(payload.get('segments') or [])} "
            f"(对称干扰线: {payload.get('distractor_count')} + 密码笔画: {payload.get('glyph_segment_count')})"
        )
        print("  请在交互 HTML 谜题卡中拖动「镜像中轴滑尺」并开启「镜像消影」显影通关密码。")
    elif ptype == "anamorphic_vp":
        print(
            f"【3D 透视变形画】矢量笔画: {len(payload.get('segments') or [])} | "
            f"纵向拉伸倍率: {payload.get('stretch_y')}×"
        )
        print("  请在交互 HTML 谜题卡中拖动「2D 透视视点瞄准板」对齐照片消失点还原密码。")
    elif ptype == "polar_semaphore":
        print(
            f"【极坐标星盘符文】符文数: {payload.get('rune_count')} | "
            f"双环 {payload.get('sectors')} 等分（外环 A-M / 内环 N-Z）"
        )
        print("  请在交互 HTML 谜题卡中旋转「极坐标双环译码罗盘」逐字破译。")
    elif ptype == "mirror_logic_chain":
        print(f"【{payload.get('axiom_title', '现场勘查法典')}】")
        print(f"  {payload.get('photo_axiom', '')}")
        print("【5 份嫌疑卷宗证词（每份全真或全假）】")
        for d in payload.get("dossiers") or []:
            print(f"  {d['id']} [{d['wing_cn']}] {d['code']} ：「{d['statement']}」")
    elif ptype == "visual_crypto":
        print(
            f"【雪花视觉密码】尺寸: {payload.get('width')}×{payload.get('height')} | "
            f"初始错位: ({payload.get('init_dx')}, {payload.get('init_dy')}) | "
            f"180°倒置: {payload.get('init_rotated_180')}"
        )
        print("  请在交互 HTML 谜题卡中拖动上层雪花底片进行像素级对齐显影。")
    elif ptype == "rgb_filter":
        print("【三原色光学滤镜】通道: R / G / B 正交光学隐写")
        print("  请在交互 HTML 谜题卡中拖动红/绿/蓝三枚光学滤镜剥离杂色并按顺序拼合。")
    elif ptype == "scytale_wrap":
        print(
            f"【斯巴达密码棒】羊皮纸带长度: {len(str(payload.get('ribbon', '')))} | "
            f"缠绕圈数: {payload.get('turns')}"
        )
        print("  请在交互 HTML 谜题卡中拖动「圆柱周长滑块」绕柱还原横读密语。")
    elif ptype == "hidden_arch_code":
        print(
            f"【建筑隐匿密码】变体: {payload.get('variant_label')} | "
            f"符号数: {payload.get('symbol_count')}"
        )
        print("  请在交互 HTML 谜题卡中逐一破译建筑符号（26 字母对照表默认隐藏于第 3 阶提示内）。")
    elif ptype == "caesar_cipher":
        print(f"【凯撒密文】{payload.get('ciphertext')}")
    elif ptype == "rail_fence":
        print(f"【栅栏密文】{payload.get('ciphertext')}  (公式: {payload.get('formula')})")
    elif ptype == "clock_dial":
        dial = payload.get("dial_chars") or []
        labels = [f"{12 if i == 0 else i}点:{ch}" for i, ch in enumerate(dial)]
        print(f"【表盘12刻度】{' | '.join(labels)}  (步长: +{payload.get('step')})")
    elif ptype in ("glyph_riddle", "stroke_transform"):
        print(f"【推演式】{payload.get('formula_hint')}")
    elif ptype == "idiom_crossword":
        print(f"【横向成语】{''.join(payload.get('across_chars') or [])}  ({payload.get('across_clue')})")
        print(f"【纵向成语】{''.join(payload.get('down_chars') or [])}  ({payload.get('down_clue')})")
    elif ptype in ("grid_matrix", "grid_walk"):
        if ptype == "grid_walk":
            print(f"【走步指令】{payload.get('start_rule')}  |  步序: {payload.get('step_string')}")
        r0 = int(payload.get("row_start", 1))
        c0 = int(payload.get("col_start", 1))
        mat = payload.get("matrix") or []
        header = "      " + " ".join(f"C{c0 + c:<8d}" for c in range(len(mat[0]) if mat else 0))
        print("【密码矩阵】")
        print(header)
        for idx, row in enumerate(mat):
            print(f"  R{r0 + idx:<2d} " + " ".join(f"{str(cell):<9s}" for cell in row))
    elif ptype == "binary_grid":
        print(f"【二进制点阵】(位权: {payload.get('weights')}, 模式: {payload.get('encoding_mode')})")
        r0 = int(payload.get("row_start", 1))
        for idx, bits in enumerate(payload.get("bit_matrix") or []):
            sym = " ".join("●" if int(b) else "○" for b in bits)
            print(f"  R{r0 + idx:<2d}  {sym}  ({''.join(str(b) for b in bits)})")
    elif ptype == "mirror_text":
        print(f"【左翼镜像】{payload.get('left_reversed')}   |   【右翼镜像】{payload.get('right_reversed')}")
    elif ptype == "atbash":
        print(f"【Atbash密文】{payload.get('ciphertext')}  (对称度: {payload.get('symmetry_percent')}%)")
    elif ptype == "converging_ray":
        print("【纵深透视梯形阵】")
        rows = payload.get("rows") or []
        max_len = len(rows[0]) if rows else 0
        for row in rows:
            pad = " " * (max_len - len(row))
            print("  " + pad + " ".join(str(x) for x in row))
    elif ptype == "mirror_6grid":
        print("【镜像六宫格】")
        for row in payload.get("table") or []:
            print("  " + " | ".join(f"{c['region']}: {c['code']}" for c in row))
    elif ptype == "perspective_9grid":
        print("【透视九宫格】")
        for row in payload.get("table") or []:
            print("  " + " | ".join(f"{c['quadrant']}: {c['code']}" for c in row))
    elif ptype in ("dimension_table", "symmetry_score_table"):
        print("【对照口令表】")
        for entry in payload.get("entries") or []:
            key = entry.get("dimension") or entry.get("range")
            print(f"  {key:<12s} -> {entry['code']}")


def _print_terminal_summary(puzzle: dict, puzzle_json_path: Path, card_html_path: Path) -> None:
    lit = puzzle["literature"]
    sim = f"{lit['similarity_score']:.4f}" if lit.get("similarity_score") is not None else "offline"
    print("=" * 68)
    print(f"【谜题标题】{puzzle['riddle_title']}")
    print(
        f"【模式/玩法】mode={puzzle['mode']} | cipher={puzzle.get('cipher')} "
        f"| difficulty={puzzle.get('difficulty', 'normal')} | reliable={puzzle['reliable']}"
    )
    print(f"【文学意象】{lit['author']} {lit['work']}  (match={lit.get('matching_method')}, sim={sim})")
    print(f"           “{lit['excerpt']}”")
    print("-" * 68)
    print(f"【谜面】{puzzle['riddle_body']}")
    _print_payload_summary(puzzle.get("cipher_payload") or {})
    print(f"【1阶微光提示】{puzzle['hint']}")
    print("-" * 68)
    print(f"【交互谜题卡】{card_html_path}")
    print(f"【谜题 JSON】{puzzle_json_path}")
    if puzzle.get("glyph_overlay_image"):
        print(f"【象形叠字图】{puzzle['glyph_overlay_image']}")
    print(f"【本地校验】python puzzle.py verify --puzzle \"{puzzle_json_path}\" --answer \"你的答案\"")
    print("=" * 68)
    glyphs = puzzle.get("glyph_match") or []
    glyph_top = " / ".join(f"{g['char']}({g['score']*100:.0f}%)" for g in glyphs[:3])
    print(f"[调试参考答案 - 正式游玩时请遮挡] {puzzle['answer']}  |  Top-3 建筑象形字: {glyph_top}")


def _extract_lines_for_glyph(image_bgr, args: argparse.Namespace) -> tuple[list, str]:
    if args.geometry_only or args.from_analysis is not None:
        return detect_opencv_lines(image_bgr), "opencv_lsd"
    vision = None
    try:
        vision = VisionModels(
            device=args.device,
            local_files_only=args.local_files_only,
            low_memory=args.low_memory,
        )
        with contextlib.redirect_stdout(sys.stderr):
            return vision.detect_lines(image_bgr)
    except Exception:
        return detect_opencv_lines(image_bgr), "opencv_lsd"
    finally:
        if vision is not None:
            vision.release()


def _extract_depth_strata_for_scene(image_bgr, args: argparse.Namespace) -> dict:
    """Try Depth Anything V2 for 3D focal strata; fall back deterministically if offline/unavailable."""
    depth_map = None
    if not args.geometry_only and args.from_analysis is None:
        vision = None
        try:
            vision = VisionModels(
                device=args.device,
                local_files_only=args.local_files_only,
                low_memory=args.low_memory,
            )
            with contextlib.redirect_stdout(sys.stderr):
                depth_map = vision.estimate_depth(image_bgr)
        except Exception:
            depth_map = None
        finally:
            if vision is not None:
                vision.release()
    return compute_depth_strata_features(image_bgr, depth_map=depth_map)


def _infer_offline_geometry_mode(image_path: Path, cipher_name: str) -> str:
    stem_low = image_path.stem.lower()
    if "grid" in stem_low:
        return "grid"
    if "circle" in stem_low:
        return "circle"
    if "persp" in stem_low:
        return "perspective"
    if cipher_name == "cardan_grille":
        return "grid"
    return "perspective"


def run_generate(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    image_bgr = analyzer_main.load_photo(args.image)
    h, w = image_bgr.shape[:2]
    stem = args.image.stem

    # If user picked a specific classic cipher while leaving --mode auto, infer its geometry mode.
    effective_mode = args.mode
    if args.cipher != "auto" and effective_mode == "auto":
        plugin_mode = get_cipher(args.cipher).mode
        if plugin_mode != "mastermind":
            effective_mode = plugin_mode
        elif args.geometry_only:
            effective_mode = _infer_offline_geometry_mode(args.image, args.cipher)
    elif args.geometry_only and effective_mode == "auto":
        effective_mode = _infer_offline_geometry_mode(args.image, args.cipher)

    diag_path: Path | None = None
    wireframe_lines = None

    if effective_mode == "glyph":
        wireframe_lines, line_backend = _extract_lines_for_glyph(image_bgr, args)
        glyph_match = match_chinese_glyph(wireframe_lines, (h, w), mode=None, top_k=3)
        analysis = {
            "schema_version": 1,
            "mode": "glyph",
            "requested_mode": "glyph",
            "status": "ok" if glyph_match else "no_glyph_match",
            "reliable": bool(glyph_match and glyph_match[0]["score"] >= 0.30),
            "image": {"filename": args.image.name, "width": w, "height": h},
            "models": {"wireframe": line_backend},
            "metrics": {"glyph_match": glyph_match, "line_count": len(wireframe_lines)},
            "warnings": [],
            "outputs": {},
        }
    elif args.from_analysis is not None:
        analysis = json.loads(args.from_analysis.read_text(encoding="utf-8"))
        cand = Path((analysis.get("outputs") or {}).get("diagnostic", ""))
        if cand.is_file():
            diag_path = cand
        else:
            fallback = args.from_analysis.with_name(f"{stem}_diagnostic.png")
            diag_path = fallback if fallback.is_file() else None
        wireframe_lines = detect_opencv_lines(image_bgr)
        glyph_match = match_chinese_glyph(wireframe_lines, (h, w), mode=str(analysis["mode"]), top_k=3)
    else:
        main_args = SimpleNamespace(
            image=args.image,
            mode=effective_mode,
            out=args.out,
            device=args.device,
            clip_lora=args.clip_lora if effective_mode == "auto" else None,
            local_files_only=args.local_files_only,
            geometry_only=args.geometry_only,
            low_memory=args.low_memory,
            full_diagnostic=args.full_diagnostic,
        )
        analysis = json.loads(analyzer_main.run(main_args))
        cand = Path((analysis.get("outputs") or {}).get("diagnostic", ""))
        diag_path = cand if cand.is_file() else None
        wireframe_lines = detect_opencv_lines(image_bgr)
        glyph_match = match_chinese_glyph(wireframe_lines, (h, w), mode=str(analysis["mode"]), top_k=3)

    # Enrich depth_strata & symmetry_axis_x when Mastermind / visual ciphers are active
    if args.cipher in ("depth_strata", "mirror_xor_reveal") or args.difficulty == "mastermind" or analysis.get("mode") == "symmetry":
        metrics_dict = dict(analysis.get("metrics") or {})
        if (args.cipher == "depth_strata" or args.difficulty == "mastermind") and "depth_strata" not in metrics_dict:
            metrics_dict["depth_strata"] = _extract_depth_strata_for_scene(image_bgr, args)
        if (args.cipher == "mirror_xor_reveal" or args.difficulty == "mastermind" or analysis.get("mode") == "symmetry") and "symmetry_axis_x" not in metrics_dict:
            est_ax = estimate_symmetry_axis_x(image_bgr)
            if est_ax is not None:
                metrics_dict["symmetry_axis_x"] = est_ax
        analysis["metrics"] = metrics_dict

    glyph_overlay_path: Path | None = None
    if glyph_match:
        top1 = glyph_match[0]
        overlay_bgr = render_glyph_overlay(
            image_bgr,
            wireframe_lines or [],
            top1["char"],
            score=top1["score"],
            matched_lines=top1.get("matched_lines"),
        )
        ok, png = cv2.imencode(".png", overlay_bgr)
        if ok:
            glyph_overlay_path = args.out / f"{stem}_glyph_overlay.png"
            analyzer_main._atomic_write(glyph_overlay_path, png.tobytes())

    kb_entries = load_literature_kb(args.kb)
    mode = str(analysis["mode"])

    vision = None
    if not args.geometry_only and args.from_analysis is None:
        try:
            vision = VisionModels(
                device=args.device,
                clip_lora_path=args.clip_lora,
                local_files_only=args.local_files_only,
                low_memory=args.low_memory,
            )
            with contextlib.redirect_stdout(sys.stderr):
                literature = match_literature(
                    image_bgr,
                    mode,
                    kb_entries,
                    vision=vision,
                    use_lora=args.clip_lora is not None,
                )
        except Exception:
            literature = match_literature(image_bgr, mode, kb_entries, vision=None, use_lora=False)
        finally:
            if vision is not None:
                vision.release()
    else:
        literature = match_literature(image_bgr, mode, kb_entries, vision=None, use_lora=False)

    puzzle = build_puzzle_from_analysis(
        analysis,
        literature,
        secret=args.secret,
        diagnostic_image=str(diag_path) if diag_path and diag_path.is_file() else None,
        source_image=str(args.image),
        glyph_match=glyph_match,
        glyph_overlay_image=str(glyph_overlay_path) if glyph_overlay_path else None,
        cipher=args.cipher,
        difficulty=args.difficulty,
        image_bgr=image_bgr,
        wireframe_lines=wireframe_lines,
        slices_dir=args.out / "slices",
    )

    # Preserve clean filenames; include explicit cipher / difficulty suffix so demos don't clobber each other.
    suffix_parts = []
    if args.cipher != "auto":
        suffix_parts.append(puzzle["cipher"])
    elif mode == "glyph":
        suffix_parts.append("glyph")
    if args.difficulty == "hard":
        suffix_parts.append("hard")
    elif args.difficulty == "mastermind" and args.cipher == "auto":
        suffix_parts.append("mastermind")
    suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""

    puzzle_json_path = args.out / f"{stem}{suffix}_puzzle.json"
    card_html_path = args.out / f"{stem}{suffix}_puzzle_card.html"

    html_doc = render_puzzle_card_html(
        puzzle,
        source_image_path=args.image,
        diagnostic_image_path=diag_path if diag_path and diag_path.is_file() else None,
        glyph_overlay_path=glyph_overlay_path,
    )
    analyzer_main._atomic_write(
        puzzle_json_path,
        (json.dumps(puzzle, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )
    analyzer_main._atomic_write(card_html_path, html_doc.encode("utf-8"))

    if args.json:
        sys.stdout.write(json.dumps(puzzle, ensure_ascii=False, indent=2) + "\n")
    else:
        _print_terminal_summary(puzzle, puzzle_json_path, card_html_path)
    return puzzle


def run_verify(args: argparse.Namespace) -> dict:
    puzzle = json.loads(args.puzzle.read_text(encoding="utf-8"))
    verdict = verify_puzzle_answer(puzzle, args.answer)
    sys.stdout.write(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n")
    return verdict


def main() -> int:
    parser = cli_parser()
    args = parser.parse_args()
    try:
        if args.list_ciphers:
            print_cipher_catalog()
            return 0
        if not args.command:
            parser.print_help()
            return 2
        if args.command == "generate":
            run_generate(args)
            return 0
        verdict = run_verify(args)
        return 0 if verdict["passed"] else 2
    except Exception as exc:
        print(f"city_geo_puzzle puzzle: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
