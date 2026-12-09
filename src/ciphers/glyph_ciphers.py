"""Glyph-mode cipher plugins: radical_combine, idiom_crossword, stroke_transform."""
from __future__ import annotations

import random
from typing import Any

from .base import (
    DEFAULT_GLYPH_IDIOMS_PATH,
    DEFAULT_GLYPH_RIDDLES_PATH,
    CipherPlugin,
    load_glyph_idioms,
    load_glyph_riddles,
    normalize_answer,
    stable_seed,
)

# Curated deterministic stroke addition/subtraction/modification riddles for architectural glyphs.
STROKE_TRANSFORMS: dict[str, list[dict[str, str]]] = {
    "田": [
        {"op": "中竖向上出头", "answer": "由", "type": "modify", "clue": "给建筑象形字正中的竖画向上探出方框之顶，化作追根溯源之一字。"},
        {"op": "中竖向下出头", "answer": "甲", "type": "modify", "clue": "将建筑象形字正中的竖画向下延展出框底，化作天干之首一字。"},
        {"op": "中竖上下贯通出头", "answer": "申", "type": "modify", "clue": "令建筑象形字正中的竖画同时上下穿出方框，化作舒展申明之一字。"},
    ],
    "日": [
        {"op": "脚下添一横地平线", "answer": "旦", "type": "add", "clue": "在建筑象形字脚下平添一道「一」横地平线，如旭日东升，化为一字。"},
        {"op": "框内再添一横", "answer": "目", "type": "add", "clue": "往建筑象形字的方框之中再添一横，恰似明察秋毫的双眸一字。"},
        {"op": "顶上添一撇", "answer": "白", "type": "add", "clue": "在建筑象形字顶端轻轻挑出一「撇」，化作素净澄明之本色一字。"},
        {"op": "一竖穿心而过", "answer": "申", "type": "add", "clue": "用一笔垂直长竖自上而下贯穿建筑象形字正中，化为一字。"},
    ],
    "目": [
        {"op": "去框内一横", "answer": "日", "type": "remove", "clue": "从建筑象形字内部减省去一道横画，便化作照耀大地的光明一字。"},
        {"op": "顶添一撇", "answer": "自", "type": "add", "clue": "在建筑象形字头顶轻轻加上一「撇」，便化作回归己身之一字。"},
    ],
    "口": [
        {"op": "一竖穿心", "answer": "中", "type": "add", "clue": "给眼前方正的建筑象形字添上「一竖穿心」，不偏不倚，化为一字。"},
        {"op": "框内添一横", "answer": "日", "type": "add", "clue": "在建筑象形字正中添上一道水平横画，便化作旭日东升之字。"},
    ],
    "中": [
        {"op": "去穿心一竖", "answer": "口", "type": "remove", "clue": "抽去贯穿建筑象形字正中的那一笔长竖，仅留四周方框，化为一字。"},
        {"op": "添一框相串", "answer": "串", "type": "add", "clue": "沿着建筑象形字的中轴再套上一枚方框，上下相连，化为一字。"},
    ],
    "门": [
        {"op": "门内添一横闩", "answer": "闩", "type": "add", "clue": "在建筑象形字双扉之间横添一「一」横门栓，紧闭守护，化为一字。"},
        {"op": "门内添一点", "answer": "闪", "type": "modify", "clue": "在建筑象形字框内纳一「人」掠影穿行，疾如电光，化为一字。"},
    ],
    "山": [
        {"op": "双山上下叠立", "answer": "出", "type": "add", "clue": "将两座建筑象形字上下重叠、中轴贯通，便化作破境而行之一字。"},
    ],
    "井": [
        {"op": "去左一竖撇", "answer": "开", "type": "remove", "clue": "若将建筑象形字左侧的竖撇化去顶部出头，敞开两横之下，化作启扉之一字。"},
    ],
    "回": [
        {"op": "拆去外层大框", "answer": "口", "type": "remove", "clue": "剥去建筑象形字最外层围合的方框，只留正中核心小框，化为一字。"},
    ],
    "王": [
        {"op": "右下格添一点", "answer": "玉", "type": "add", "clue": "在建筑象形字右下方轻点一「点」，瞬间化作温润无瑕的珍宝一字。"},
        {"op": "顶端正中添一点", "answer": "主", "type": "add", "clue": "在建筑象形字最上方正中点亮一「点」灯火，便化作执掌全局之一字。"},
        {"op": "去顶上一横", "answer": "土", "type": "remove", "clue": "抹去建筑象形字最上方那一横，留下厚重基座，化为一字。"},
    ],
    "工": [
        {"op": "中竖上穿出头", "answer": "土", "type": "modify", "clue": "让建筑象形字的中柱向上穿透短横，稳扎大地，化作厚重之一字。"},
        {"op": "中间再添一横", "answer": "王", "type": "add", "clue": "在建筑象形字上下两横的正中再加一横，三横贯竖，化为一字。"},
    ],
    "土": [
        {"op": "顶添一横", "answer": "王", "type": "add", "clue": "在建筑象形字顶端平添一道横梁，三横并立，化作庄严之一字。"},
        {"op": "中竖拉长下穿", "answer": "干", "type": "modify", "clue": "将建筑象形字上下翻转倒置、竖画下延，化作枝干挺立之一字。"},
    ],
    "人": [
        {"op": "腰间添一横", "answer": "大", "type": "add", "clue": "在建筑象形字的腰间展开双臂添上一「横」，化作宏阔轩昂之一字。"},
        {"op": "添二横", "answer": "天", "type": "add", "clue": "给建筑象形字腰间与头顶各添一横，便化作苍穹至高之一字。"},
    ],
    "大": [
        {"op": "头顶添一横", "answer": "天", "type": "add", "clue": "在建筑象形字头顶平添一道苍穹之「横」，合为至高无上之一字。"},
        {"op": "两腿间添一点", "answer": "太", "type": "add", "clue": "在建筑象形字两斜画之间轻点一「点」，化作太阳之首字。"},
        {"op": "中撇上穿出头", "answer": "夫", "type": "modify", "clue": "先于顶添一横，再令中撇向上穿出顶横，化作顶天立地之一字。"},
    ],
    "天": [
        {"op": "撇画上穿顶横", "answer": "夫", "type": "modify", "clue": "让建筑象形字的中轴撇画向上穿透顶横出头，化作另一常见汉字。"},
        {"op": "去顶上一横", "answer": "大", "type": "remove", "clue": "拂去建筑象形字最顶上那一横，便回归张臂而立的宏阔一字。"},
    ],
    "十": [
        {"op": "顶添一撇", "answer": "千", "type": "add", "clue": "在建筑象形字顶端轻轻斜添一「撇」，数值瞬间扩大百倍，化为一字。"},
        {"op": "底添一横", "answer": "土", "type": "add", "clue": "在建筑象形字脚下平铺一道大地之「横」，化作厚重基石之一字。"},
        {"op": "顶添一横", "answer": "干", "type": "add", "clue": "在建筑象形字头顶再添一道短横，化作挺拔树干之一字。"},
    ],
    "木": [
        {"op": "根部添一横", "answer": "本", "type": "add", "clue": "在建筑象形字下部靠近根基处添一道短横，意指事物根源，化为一字。"},
        {"op": "顶添一撇", "answer": "禾", "type": "add", "clue": "在建筑象形字顶端添上一笔垂穗之「撇」，化作田间嘉谷之一字。"},
        {"op": "上部添一长横", "answer": "未", "type": "add", "clue": "在建筑象形字原有横画上方再添一道短横，化作未来之一字。"},
    ],
    "水": [
        {"op": "左侧添一点", "answer": "冰", "type": "add", "clue": "在建筑象形字左侧凝结一枚寒冬之「点」，化作晶莹坚固之一字。"},
        {"op": "顶端添一点", "answer": "永", "type": "add", "clue": "在建筑象形字正上方添一滴源头之「点」，化作长流不息之一字。"},
    ],
    "白": [
        {"op": "头顶添一横", "answer": "百", "type": "add", "clue": "在建筑象形字头顶平添一道「一」横，化作整数大数之一字。"},
        {"op": "去顶上一撇", "answer": "日", "type": "remove", "clue": "抹去建筑象形字顶角挑出的那一撇，便露出炽烈光明之一字。"},
    ],
    "百": [
        {"op": "去顶上一横", "answer": "白", "type": "remove", "clue": "拂去建筑象形字最上方那一横平檐，露出素雅洁净的本色一字。"},
    ],
    "正": [
        {"op": "去顶上一横", "answer": "止", "type": "remove", "clue": "去掉建筑象形字最上方的平直顶横，便化作驻足停步之一字。"},
    ],
    "止": [
        {"op": "顶添一横", "answer": "正", "type": "add", "clue": "给建筑象形字头顶平添一道「一」横，守一而止，化作端方之一字。"},
    ],
    "上": [
        {"op": "左添一短竖", "answer": "止", "type": "add", "clue": "在建筑象形字左侧底横之上再添一笔短竖，便化作停步驻足之一字。"},
    ],
    "下": [
        {"op": "去顶上一横", "answer": "卜", "type": "remove", "clue": "抹去建筑象形字最上方那一横顶梁，便化作古代占问吉凶之一字。"},
    ],
    "八": [
        {"op": "两笔顶端相靠", "answer": "人", "type": "modify", "clue": "将建筑象形字原本分开的撇捺顶端靠拢相接，便化作顶天立地之一字。"},
    ],
    "米": [
        {"op": "去四角点撇", "answer": "木", "type": "remove", "clue": "拭去建筑象形字上方两点，保留中轴与斜撑，化作林木之本字。"},
    ],
    "交": [
        {"op": "去顶上一点一横", "answer": "父", "type": "modify", "clue": "省去建筑象形字顶部的点横，保留双八与交叉，化作长辈称谓之一字。"},
    ],
    "干": [
        {"op": "两翼添点撇", "answer": "平", "type": "add", "clue": "在建筑象形字两横之间的左右两侧各添对称点撇，化作安稳端正之一字。"},
        {"op": "去顶上一横", "answer": "十", "type": "remove", "clue": "拂去建筑象形字最上方的短横，回归横竖正交的数字一字。"},
    ],
    "串": [
        {"op": "减省一个方框", "answer": "中", "type": "remove", "clue": "从建筑象形字中减去一枚方框，仅留一框一轴，化作居中之一字。"},
    ],
    "森": [
        {"op": "减省顶端一木", "answer": "林", "type": "remove", "clue": "将建筑象形字顶端的一木移去，留双木并肩，化作清雅树林一字。"},
    ],
    "林": [
        {"op": "顶端再叠一木", "answer": "森", "type": "add", "clue": "在建筑象形字上方再叠立一株木，化作幽深繁茂之一字。"},
    ],
    "众": [
        {"op": "减省一人", "answer": "从", "type": "remove", "clue": "从建筑象形字中减省去一人，化作双人相随而行之一字。"},
    ],
    "从": [
        {"op": "脚下添一横", "answer": "丛", "type": "add", "clue": "在建筑象形字脚下平铺一道大地之「横」，万物聚生，化为一字。"},
    ],
    "旦": [
        {"op": "去底下一横", "answer": "日", "type": "remove", "clue": "抹去建筑象形字最下方的地平线一横，仅留高悬光明之一字。"},
    ],
    "圆": [
        {"op": "去外层大口框", "answer": "员", "type": "remove", "clue": "卸下建筑象形字外周的闭合大口框，仅留核心一字。"},
    ],
    "团": [
        {"op": "去外层大口框", "answer": "才", "type": "remove", "clue": "拆去建筑象形字外围的闭合大口框，露出框内俊杰一字。"},
    ],
    "围": [
        {"op": "去外层大口框", "answer": "韦", "type": "remove", "clue": "拆去建筑象形字最外层的闭合大口框，露出内部「韦编三绝」首字。"},
    ],
    "川": [
        {"op": "三流间添三点", "answer": "州", "type": "add", "clue": "在建筑象形字三道竖画间点缀三点沙洲，化作九州大地之一字。"},
    ],
    "双": [
        {"op": "减半留一侧", "answer": "又", "type": "remove", "clue": "将成对并立的建筑象形字减半、仅留单侧，化作极简一字。"},
    ],
}


def _top_glyph(analysis: dict[str, Any]) -> dict[str, Any]:
    metrics = analysis.get("metrics") or {}
    glyphs = analysis.get("glyph_match") or metrics.get("glyph_match") or []
    if glyphs:
        return dict(glyphs[0])
    return {"char": "门", "score": 0.5, "reason": "中轴对称门廊结构"}


def _legacy_seed_key(analysis: dict[str, Any], literature: dict[str, Any]) -> str:
    image_info = analysis.get("image") or {}
    rs = analysis.get("riddle_seed")
    rs_part = f":{rs}" if rs is not None else ""
    return f"{image_info.get('filename', 'scene')}:{analysis.get('mode', 'glyph')}:{literature.get('id', '')}{rs_part}"


class RadicalCombineCipher(CipherPlugin):
    name = "radical_combine"
    mode = "glyph"
    display_name = "建筑象形组字谜"
    badge_en = "RADICAL COMBINE"
    description = "从建筑线框轮廓识出核心象形汉字，结合谜面给出的偏旁意象合成为目标汉字。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        metrics = analysis.get("metrics") or {}
        return str(analysis.get("mode", "")) == "glyph" or bool(analysis.get("glyph_match") or metrics.get("glyph_match"))

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        riddles_map = load_glyph_riddles(DEFAULT_GLYPH_RIDDLES_PATH)
        top = _top_glyph(analysis)
        base_char = str(top["char"])
        score = float(top.get("score", 0.0))
        reason = str(top.get("reason", "建筑几何轮廓"))
        seed_key = _legacy_seed_key(analysis, literature)

        options = riddles_map.get(base_char) or riddles_map["门"]
        chosen = options[stable_seed(f"{seed_key}:{base_char}") % len(options)]
        answer = normalize_answer(secret) if secret else normalize_answer(chosen["answer"])
        radical = str(chosen["radical"])
        formula_hint = str(chosen["formula_hint"])
        shuowen = str(chosen.get("shuowen_note", ""))

        riddle_title = f"实景象形组字谜 · 《{literature['work'].strip('《》')}》"
        riddle_body = str(chosen["clue_prose"])
        hint = f"仔细凝视实景建筑的主体骨架轮廓（呈现「{reason}」的特征），先看出它像哪个常见独体/几何汉字，再结合「{radical}」合成一个常用汉字。"
        solution_steps = [
            f"1. 建筑线框与汉字象形引擎通过双向倒角距离与边缘方向匹配，识别出建筑最像汉字「{base_char}」（相似度 {score * 100:.1f}%，特征：{reason}）。",
            f"2. 将建筑象形字「{base_char}」与谜面暗藏意象「{radical}」依规则组合：{formula_hint.replace('【建筑象形字】', f'「{base_char}」').replace('？', f'「{answer}」')}。",
            f"3. {shuowen}" if shuowen else f"3. 最终通关密钥为：{answer}。",
        ]
        return {
            "submode": "glyph_char_riddle",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "glyph_riddle",
                "formula_hint": formula_hint,
                "radical_clue": radical,
                "shuowen_note": shuowen,
                "answer_length": len(answer),
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class IdiomCrosswordCipher(CipherPlugin):
    name = "idiom_crossword"
    mode = "glyph"
    display_name = "象形十字成语填字"
    badge_en = "IDIOM CROSSWORD"
    description = "以建筑象形字作为两条四字成语的唯一交叉中心字，渲染十字填字棋盘格，观形填字通关。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        metrics = analysis.get("metrics") or {}
        return str(analysis.get("mode", "")) == "glyph" or bool(analysis.get("glyph_match") or metrics.get("glyph_match"))

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        idioms_map = load_glyph_idioms(DEFAULT_GLYPH_IDIOMS_PATH)
        top = _top_glyph(analysis)
        raw_char = str(top["char"])
        score = float(top.get("score", 0.0))
        reason = str(top.get("reason", "建筑几何轮廓"))

        # Pick matching char from idioms map; fall back to next matched glyph or "门".
        metrics = analysis.get("metrics") or {}
        all_glyphs = list(analysis.get("glyph_match") or metrics.get("glyph_match") or [])
        base_char = raw_char if raw_char in idioms_map else None
        if base_char is None:
            for g in all_glyphs:
                if str(g.get("char")) in idioms_map:
                    base_char = str(g["char"])
                    score = float(g.get("score", score))
                    reason = str(g.get("reason", reason))
                    break
        if base_char is None:
            base_char = "门"

        pairs = idioms_map[base_char]
        chosen = pairs[rng.randrange(len(pairs))]
        across = str(chosen["across"])
        down = str(chosen["down"])
        a_idx = int(chosen["across_idx"])
        d_idx = int(chosen["down_idx"])

        across_masked = [ch if i != a_idx else "？" for i, ch in enumerate(across)]
        down_masked = [ch if i != d_idx else "？" for i, ch in enumerate(down)]

        answer = normalize_answer(secret) if secret else normalize_answer(base_char)

        riddle_title = f"象形十字成语填字 · 《{literature['work'].strip('《》')}》"
        riddle_body = (
            "下方十字棋盘格由横向与纵向两条四字成语正交组成，它们正中金色高亮的交叉格共缺同一个汉字——"
            "而这个字，恰好藏在实景建筑的主体几何轮廓之中！请结合建筑象形轮廓与两条成语释义，填入中心共享汉字即可通关。"
        )
        hint = (
            f"建筑轮廓呈现「{reason}」的几何特征；横向成语意为「{chosen['across_clue']}」，"
            f"纵向成语意为「{chosen['down_clue']}」。"
        )
        solution_steps = [
            f"1. 建筑线框象形引擎识别出主体轮廓最契合汉字「{base_char}」（相似度 {score * 100:.1f}%，特征：{reason}）。",
            f"2. 将「{base_char}」填入十字交叉中心格，横向组成「{across}」，纵向组成「{down}」，完全吻合。",
            f"3. 最终通关密钥为：{answer}。",
        ]
        return {
            "submode": "idiom_crossword",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "idiom_crossword",
                "across_chars": across_masked,
                "down_chars": down_masked,
                "across_idx": a_idx,
                "down_idx": d_idx,
                "across_clue": str(chosen["across_clue"]),
                "down_clue": str(chosen["down_clue"]),
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }


class StrokeTransformCipher(CipherPlugin):
    name = "stroke_transform"
    mode = "glyph"
    display_name = "加减笔画变字谜"
    badge_en = "STROKE TRANSFORM"
    description = "以建筑象形字为基底，通过清晰的加笔、减笔或延展笔画规则，推导出变化后的目标汉字。"

    def can_handle(self, analysis: dict[str, Any]) -> bool:
        metrics = analysis.get("metrics") or {}
        return str(analysis.get("mode", "")) == "glyph" or bool(analysis.get("glyph_match") or metrics.get("glyph_match"))

    def generate(
        self,
        analysis: dict[str, Any],
        literature: dict[str, Any],
        secret: str | None,
        rng: random.Random,
    ) -> dict[str, Any]:
        top = _top_glyph(analysis)
        raw_char = str(top["char"])
        score = float(top.get("score", 0.0))
        reason = str(top.get("reason", "建筑几何轮廓"))

        metrics = analysis.get("metrics") or {}
        all_glyphs = list(analysis.get("glyph_match") or metrics.get("glyph_match") or [])
        base_char = raw_char if raw_char in STROKE_TRANSFORMS else None
        if base_char is None:
            for g in all_glyphs:
                if str(g.get("char")) in STROKE_TRANSFORMS:
                    base_char = str(g["char"])
                    score = float(g.get("score", score))
                    reason = str(g.get("reason", reason))
                    break
        if base_char is None:
            # Also check glyph_riddles.json for any stroke-type entry before falling back to "日".
            riddles_map = load_glyph_riddles(DEFAULT_GLYPH_RIDDLES_PATH)
            stroke_opts = [r for r in riddles_map.get(raw_char, []) if r.get("riddle_type") == "stroke"]
            if stroke_opts:
                chosen_r = stroke_opts[rng.randrange(len(stroke_opts))]
                base_char = raw_char
                op = str(chosen_r["radical"])
                clue = str(chosen_r["clue_prose"])
                target_ans = str(chosen_r["answer"])
                t_type = "modify"
            else:
                base_char = "日"
                chosen_s = STROKE_TRANSFORMS[base_char][rng.randrange(len(STROKE_TRANSFORMS[base_char]))]
                op, clue, target_ans, t_type = chosen_s["op"], chosen_s["clue"], chosen_s["answer"], chosen_s["type"]
        else:
            opts = STROKE_TRANSFORMS[base_char]
            chosen_s = opts[rng.randrange(len(opts))]
            op, clue, target_ans, t_type = chosen_s["op"], chosen_s["clue"], chosen_s["answer"], chosen_s["type"]

        answer = normalize_answer(secret) if secret else normalize_answer(target_ans)
        sym = "+" if t_type == "add" else ("−" if t_type == "remove" else "↻")
        formula_hint = f"【建筑象形字】 {sym} 【{op}】 = ？"

        riddle_title = f"加减笔画变字谜 · 《{literature['work'].strip('《》')}》"
        riddle_body = (
            f"先观察实景建筑主体骨架，辨认出其对应的象形汉字；随后按笔画变换指令「{op}」对其加以改造——"
            f"{clue}"
        )
        hint = f"建筑主体骨架呈现「{reason}」之象，先锁定原字，再执行「{op}」即可得出答案。"
        solution_steps = [
            f"1. 建筑线框象形引擎识别出建筑基底汉字为「{base_char}」（相似度 {score * 100:.1f}%，特征：{reason}）。",
            f"2. 对「{base_char}」执行笔画变换「{op}」，演变为目标汉字「{answer}」。",
            f"3. 最终通关密钥为：{answer}。",
        ]
        return {
            "submode": "stroke_transform",
            "riddle_title": riddle_title,
            "riddle_body": riddle_body,
            "cipher_payload": {
                "type": "stroke_transform",
                "operation": op,
                "transform_type": t_type,
                "formula_hint": formula_hint,
                "answer_length": len(answer),
            },
            "hint": hint,
            "answer": answer,
            "solution_steps": solution_steps,
        }
