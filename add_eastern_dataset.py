#!/usr/bin/env python3
"""Incremental Eastern/Chinese architecture & campus/street photography dataset builder.

Fetches real photographs from Wikimedia Commons (with Openverse fallback), applies strict
Pillow validation & resizing, global MD5/SHA-256 deduplication against existing images,
assigns Chinese-CLIP-safe (20-45 Hanzi) captions matched to each sub-scene, backs up
existing JSONL splits to .bak, performs stratified 80/20 merge, validates zero cross-split
duplicates, and updates data/dataset_summary.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
TRAIN_JSONL = DATA_DIR / "train_pairs.jsonl"
VAL_JSONL = DATA_DIR / "val_pairs.jsonl"
TRAIN_BAK = DATA_DIR / "train_pairs.jsonl.bak"
VAL_BAK = DATA_DIR / "val_pairs.jsonl.bak"
SUMMARY_PATH = DATA_DIR / "dataset_summary.txt"
STATE_PATH = DATA_DIR / ".eastern_addon_state.json"

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
USER_AGENT = (
    "CityGeoPuzzleDatasetBuilder/1.0 "
    "(https://commons.wikimedia.org; academic research) python-requests"
)

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_SIDE = 320
MAX_SIDE = 1024
MIN_ASPECT = 0.45
MAX_ASPECT = 2.35
JPEG_QUALITY = 90

# Filter out non-photographic, diagram, map, portrait, or noisy files by title/metadata.
BLOCKED_TITLE_RE = re.compile(
    r"\b("
    r"map|diagram|plan|floorplan|blueprint|drawing|sketch|painting|watercolor|woodcut|"
    r"illustration|vector|logo|icon|flag|emblem|seal|coat[ _-]?of[ _-]?arms|poster|"
    r"stamp|chart|graph|table|portrait|selfie|group[ _-]?photo|wedding|ceremony|"
    r"food|dish|meal|menu|book|page|manuscript|calligraphy|newspaper|magazine|"
    r"ticket|receipt|screenshot|collage|montage|signboard|plaque|inscription|"
    r"statue[ _-]?head|bust|coin|medal|banknote|model[ _-]?kit|maquette|toy|lego|"
    r"rendering|3d[ _-]?model|cgi|panoramic[ _-]?strip"
    r")\b",
    re.IGNORECASE,
)

# Category search plan: each category has two balanced sub-buckets:
#   - traditional (~50%): Eastern / Chinese traditional architecture & gardens
#   - daily_modern (~50%): Chinese daily campus, residential facades, metro & city streets
SEARCH_PLAN: dict[str, dict[str, list[tuple[str, str]]]] = {
    "grid": {
        "traditional": [
            ("Suzhou garden lattice window", "lattice"),
            ("Chinese traditional wooden window grid", "lattice"),
            ("Chinese garden window latticework", "lattice"),
            ("shoji window grid Japan", "shoji"),
            ("Yu Garden window lattice", "lattice"),
            ("Humble Administrator's Garden window", "lattice"),
            ("Chinese wooden lattice door", "lattice"),
            ("traditional Chinese window frame", "lattice"),
            ("Lingering Garden window Suzhou", "lattice"),
        ],
        "daily_modern": [
            ("Hong Kong apartment building facade windows", "apartment"),
            ("China residential building facade grid", "apartment"),
            ("Shanghai apartment windows facade", "apartment"),
            ("modern university building facade China", "campus"),
            ("Beijing apartment building facade", "apartment"),
            ("Hong Kong public housing facade", "apartment"),
            ("Shenzhen office building facade windows", "modern_facade"),
            ("Chinese library bookshelves", "campus_grid"),
            ("university building windows China", "campus"),
        ],
    },
    "symmetry": {
        "traditional": [
            ("Chinese paifang gate symmetry", "paifang"),
            ("Forbidden City symmetrical architecture", "palace"),
            ("Chinese garden pavilion water reflection", "reflection"),
            ("Temple of Heaven symmetrical facade", "temple"),
            ("Chinese temple entrance symmetrical", "temple"),
            ("symmetrical courtyard architecture China", "courtyard"),
            ("Summer Palace pavilion reflection", "reflection"),
            ("Hall of Supreme Harmony Forbidden City", "palace"),
            ("Meridian Gate Forbidden City", "palace"),
        ],
        "daily_modern": [
            ("Chinese university main gate", "campus_gate"),
            ("Tsinghua University gate", "campus_gate"),
            ("Peking University west gate", "campus_gate"),
            ("Wuhan University administration building", "campus_building"),
            ("Chinese university auditorium", "campus_building"),
            ("Shanghai symmetrical building facade", "modern_sym"),
            ("Beijing symmetrical modern building", "modern_sym"),
            ("Nanjing University building facade", "campus_building"),
            ("Sichuan University gate", "campus_gate"),
        ],
    },
    "circle": {
        "traditional": [
            ("Chinese moon gate garden", "moon_gate"),
            ("round window Chinese garden", "moon_gate"),
            ("Chinese caisson ceiling circular", "caisson"),
            ("Fujian Tulou circular architecture", "tulou"),
            ("Tianluokeng Tulou", "tulou"),
            ("Chengqilou Tulou", "tulou"),
            ("Temple of Heaven ceiling", "caisson"),
            ("Suzhou garden moon gate", "moon_gate"),
            ("Chinese garden round doorway", "moon_gate"),
        ],
        "daily_modern": [
            ("spiral staircase modern building Asia", "spiral"),
            ("circular pedestrian bridge China", "bridge"),
            ("Lujiazui circular pedestrian bridge", "bridge"),
            ("clock tower China building", "clock"),
            ("Shanghai Customs House clock", "clock"),
            ("circular skylight building China", "skylight"),
            ("spiral staircase China", "spiral"),
            ("spiral staircase Japan", "spiral"),
            ("Guangzhou Circle building", "bridge"),
        ],
    },
    "perspective": {
        "traditional": [
            ("Summer Palace Long Corridor", "corridor"),
            ("Chinese garden covered corridor", "corridor"),
            ("Beijing hutong alley perspective", "hutong"),
            ("Chinese temple red wall corridor", "red_wall"),
            ("Forbidden City red wall", "red_wall"),
            ("torii gates tunnel perspective", "torii"),
            ("Suzhou garden corridor", "corridor"),
            ("Fushimi Inari torii tunnel", "torii"),
            ("Chinese courtyard corridor", "corridor"),
        ],
        "daily_modern": [
            ("university campus tree lined road China", "campus_road"),
            ("Shanghai metro station corridor perspective", "metro"),
            ("campus building hallway corridor", "hallway"),
            ("Beijing subway station corridor", "metro"),
            ("China university avenue trees", "campus_road"),
            ("pedestrian overpass corridor China", "overpass"),
            ("Shenzhen metro station corridor", "metro"),
            ("Guangzhou metro station corridor", "metro"),
            ("Hong Kong footbridge corridor", "overpass"),
        ],
    },
}

# 18 diverse captions per category (strictly 20-45 Chinese characters, well within Chinese-CLIP 52 tokens).
# Each entry is (subtheme, caption).
CAPTIONS: dict[str, list[tuple[str, str]]] = {
    "grid": [
        ("lattice", "江南园林的雕花木窗格阵列，规整方格间光影明暗交替，暗藏书本密码坐标"),
        ("lattice", "中式古典花窗的冰裂与回纹木格栅，横平竖直的框景网格隐喻城市定向谜题"),
        ("lattice", "古雅中式木格门窗排布整齐如棋盘，透入庭院天光，适合提取行列坐标密文"),
        ("lattice", "苏式园林漏窗与木棂构成的几何方格阵，疏密错落间藏匿古典诗词密码表"),
        ("lattice", "雕花木棂将院落切分为规整矩形网格，光影投射出东方美学的书本密码阵"),
        ("shoji", "东亚传统障子纸门与木框方格阵列，细腻均分的几何线条构成秩序井然的坐标网"),
        ("shoji", "素雅木质格栅门窗的规整方阵，半透明纸格明暗微变，隐喻极简二进制密码"),
        ("apartment", "高密度居民楼立面整齐排布的窗户矩阵，明暗亮灯与开合构成城市二进制编码"),
        ("apartment", "中国城市住宅楼立面的巨型方格窗阵，百扇窗户如书页行列交汇的定向坐标"),
        ("apartment", "港澳与内地高层公寓的密集矩形窗格，错落晾晒与光影暗藏城市解谜点阵"),
        ("apartment", "规整排列的居民楼阳台与窗洞网格，纵横建筑线条勾勒出日常街景的密码棋盘"),
        ("apartment", "城市居民楼立面的对称方格窗户矩阵，开窗与拉帘状态构成可破译的摩斯阵"),
        ("campus", "日常校园教学楼整齐的窗户矩阵，亮灯与暗窗构成城市定向二进制编码"),
        ("campus", "中国大学教学楼立面的规整矩形窗格，横纵混凝土框架划分出清晰坐标阵列"),
        ("campus", "校园实验楼外墙对称排布的方格窗阵，玻璃折射晴空，隐喻秩序井然的密码表"),
        ("modern_facade", "现代城市办公楼玻璃幕墙的精密几何格栅，横纵网格线锁定解谜行列坐标"),
        ("campus_grid", "高校图书馆书架与方格地砖阵列，如巴别图书馆般延展，暗藏书本索引密码"),
        ("campus_grid", "整齐拼接的校园方格地砖与窗格立面，重复几何模块构筑严谨的东方空间网格"),
    ],
    "symmetry": [
        ("paifang", "中轴严格对称的中式牌坊与校门立面，如水中镜像般庄重，暗藏破缺找茬线索"),
        ("paifang", "飞檐翘角的中式传统牌楼正面构图，左右石柱与匾额严格对映，尽显古典秩序"),
        ("palace", "故宫式红墙黄瓦宫殿的中轴对称正立面，重檐斗拱镜像排布，气势庄严恢宏"),
        ("palace", "中式古建殿门与丹陛沿中轴线左右对称，庄重比例中潜藏对称破缺解谜机关"),
        ("temple", "传统中式寺庙山门与大殿的居中对称立面，双侧廊柱与石阶精准镜像对映"),
        ("temple", "天坛式东方古典礼制建筑的严格中轴对称，庄严肃穆的几何轮廓暗藏找茬线索"),
        ("reflection", "中式园林亭台倒映在平静水面的上下镜像对称，水天一色间隐匿虚实破缺密码"),
        ("reflection", "江南水景与古典楼阁构成的完美倒影对称，微澜轻动处隐藏现实与镜像之差"),
        ("courtyard", "四合院与中式庭院沿中轴展开的对称构图，左右厢房与抄手游廊互为空间镜像"),
        ("courtyard", "传统书院与园林厅堂的居中对称布局，门窗柱列平衡对映，考验细微破缺洞察"),
        ("campus_gate", "中国大学庄重对称的标志性校门立面，左右门柱与牌匾镜像排布，充满仪式感"),
        ("campus_gate", "高校古典中式校门的中轴对称全景，飞檐与石狮左右呼应，暗藏校园定向线索"),
        ("campus_building", "中国大学大礼堂与主教学楼的对称正立面，居中钟楼与双翼楼体精准镜像对映"),
        ("campus_building", "校园历史建筑正立面的严谨中轴对称，左右窗棂与台阶呼应，适合对称破缺解谜"),
        ("campus_building", "日常高校图书馆与行政楼的平衡对称构图，规整几何立面展现庄重的秩序之美"),
        ("modern_sym", "现代中国城市地标建筑的中轴对称立面，玻璃与石材左右镜像，构筑几何秩序"),
        ("modern_sym", "城市广场与现代公共建筑的严格对称视角，双侧几何体块对映，隐藏细微差异"),
        ("modern_sym", "当代东方建筑正立面的居中镜像构图，简洁线条沿中轴延展，呈现静谧对称感"),
    ],
    "circle": [
        ("moon_gate", "中式园林经典的圆形月洞门框景，圆弧轮廓清晰如转盘，隐藏凯撒偏移密钥"),
        ("moon_gate", "粉墙黛瓦间一轮规整的中式月洞门，借景入画如天然圆盘，暗藏圆心角线索"),
        ("moon_gate", "江南园林圆窗与月洞门的饱满圆弧构图，框住竹影假山，构成古典几何密码盘"),
        ("moon_gate", "中式庭院白墙上的圆形漏窗与拱门，圆满轮廓如满月悬墙，指向旋转解密坐标"),
        ("caisson", "中式古建华美繁复的圆形藻井穹顶仰视，层层斗拱向圆心收束，宛如星盘刻度"),
        ("caisson", "传统殿宇彩绘圆形藻井天花板，同心环纹与放射构件划分扇区，暗藏角度密码"),
        ("caisson", "古典礼制建筑圆形穹顶的同心几何结构，由外向内层层递进，隐喻天圆地方密码"),
        ("tulou", "福建圆形土楼宏伟壮观的环形夯土建筑，同心圆院落如巨型罗盘，暗藏位移密码"),
        ("tulou", "俯拍或仰拍福建客家圆形土楼的环形回廊，层层圆环结构宛如东方时空转盘"),
        ("tulou", "东方传统圆形土楼的完整环状几何轮廓，中心天井与外环墙体锁定圆心坐标"),
        ("spiral", "现代亚洲建筑内部流畅的旋转楼梯曲线，扶手盘旋如几何漩涡，指向圆心角密码"),
        ("spiral", "俯拍现代楼宇螺旋阶梯的同心圆环构图，级级盘绕如凯撒密码转盘般精密"),
        ("bridge", "中国城市街头醒目的圆形过街天桥，完整环形步道串联十字路口，构成几何圆盘"),
        ("bridge", "现代都市环形人行天桥与圆形立交构图，饱满圆弧如城市罗盘，暗藏方位刻度"),
        ("clock", "中国校园与历史钟楼上的圆形大钟表盘，十二等分刻度与指针构成天然密码转盘"),
        ("clock", "城市地标钟楼的经典圆形表盘特写，清晰圆周刻度与指针夹角隐喻时间偏移密钥"),
        ("skylight", "现代建筑中庭的圆形采光天井与环形穹顶，放射状钢架划分角度扇区与坐标"),
        ("skylight", "城市公共空间的圆形天窗与环状中庭仰视，光影投射出清晰的同心圆几何谜题"),
    ],
    "perspective": [
        ("corridor", "颐和园式彩绘长廊的强纵深一点透视，朱红廊柱向画面中央消失点延伸收束"),
        ("corridor", "江南园林蜿蜒或笔直的木构回廊，梁枋与花窗沿透视线递减，指引远方焦点"),
        ("corridor", "中式园林长廊的居中纵深构图，光影在立柱间节律交替，精准锁定中心消失点"),
        ("red_wall", "故宫红墙深巷的强烈纵深透视，两侧高耸朱墙向远端收束，构筑古典空间瞄准线"),
        ("red_wall", "中式寺庙与宫苑红墙夹道的笔直通道，琉璃瓦檐与墙线共同汇聚于中央消失点"),
        ("hutong", "北京胡同灰墙青瓦的深邃窄巷透视，电线与屋檐向远方焦点收束，充满京味纵深"),
        ("hutong", "中国传统老街深巷的一点透视构图，青砖墙面沿直线向画面深处延展指引方向"),
        ("torii", "东亚朱红鸟居连续排列构成的纵深隧道，重复门框层层递进直指远端消失点"),
        ("torii", "密集朱红廊柱与鸟居形成的强透视通道，几何框架向中心焦点收束，气势幽深"),
        ("campus_road", "笔直延伸的中国大学校园林荫大道，两侧行道树冠向地平线中心消失点强烈汇聚"),
        ("campus_road", "高校校园笔直主干道与林荫步廊，树影与路缘线共同勾勒出清晰的一点透视坐标"),
        ("campus_road", "日常大学校园绿荫掩映的笔直大道，对称树列引导视线直抵远方建筑焦点"),
        ("hallway", "中国大学教学楼笔直深邃的室内长廊，教室门窗与顶灯沿透视线收束于远端"),
        ("hallway", "日常校园教学楼对称走廊的居中视角，地砖与墙面线条形成精准的空间瞄准路径"),
        ("metro", "中国现代地铁站笔直深邃的换乘通道，顶部灯带与墙面沿透视线直指中心消失点"),
        ("metro", "都市地铁站宽敞对称的地下长廊透视，流线型天花与地砖向远方亮点强烈汇聚"),
        ("overpass", "城市现代过街廊桥与封闭步行天桥的纵深视角，玻璃钢架沿直线向中心点收束"),
        ("overpass", "日常城市人行天桥与连廊的一点透视构图，重复立柱与扶手锁定远端消失点坐标"),
    ],
}


def count_hanzi(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def validate_caption_catalog() -> None:
    for cat, items in CAPTIONS.items():
        seen = set()
        if len(items) < 15:
            raise ValueError(f"Category {cat} has only {len(items)} captions (<15)")
        for sub, text in items:
            hz = count_hanzi(text)
            if not (20 <= hz <= 45):
                raise ValueError(f"Caption Hanzi count {hz} out of [20, 45]: {text}")
            if len(text) > 48:
                raise ValueError(f"Caption total len {len(text)} > 48: {text}")
            if text in seen:
                raise ValueError(f"Duplicate caption in {cat}: {text}")
            seen.add(text)


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_existing_hashes() -> tuple[set[str], set[str], dict[str, int]]:
    md5s: set[str] = set()
    sha256s: set[str] = set()
    counts: dict[str, int] = Counter()
    for cat_dir in sorted(IMAGES_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        for f in sorted(cat_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                raw = f.read_bytes()
                md5s.add(md5_bytes(raw))
                sha256s.add(sha256_bytes(raw))
                counts[cat_dir.name] += 1
    return md5s, sha256s, dict(counts)


def load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"items": [], "seen_source_ids": []}


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 25,
    max_retries: int = 4,
) -> requests.Response | None:
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504}:
                wait = min(15.0, (1.8 ** attempt) + random.uniform(0.3, 1.0))
                time.sleep(wait)
                continue
            return None
        except requests.RequestException:
            time.sleep(min(10.0, (1.5 ** attempt) + 0.5))
    return None


def search_wikimedia(
    session: requests.Session, query: str, limit: int = 50, offset: int = 0
) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": min(limit, 50),
        "gsroffset": offset,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": MAX_SIDE,
    }
    resp = request_with_retry(session, COMMONS_API, params=params, timeout=25)
    if resp is None:
        return []
    try:
        data = resp.json()
    except ValueError:
        return []
    pages = data.get("query", {}).get("pages", {})
    results: list[dict[str, Any]] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 9999)):
        title = page.get("title", "")
        if BLOCKED_TITLE_RE.search(title):
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime not in ALLOWED_MIMES:
            continue
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if min(w, h) < MIN_SIDE:
            continue
        aspect = w / max(1, h)
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue

        # Prefer thumburl when it still meets MIN_SIDE (faster, politer to Wikimedia)
        thumb_url = info.get("thumburl")
        tw = int(info.get("thumbwidth") or 0)
        th = int(info.get("thumbheight") or 0)
        if thumb_url and min(tw, th) >= MIN_SIDE:
            dl_url = thumb_url
        else:
            dl_url = info.get("url")
        if not dl_url:
            continue

        ext = info.get("extmetadata") or {}
        lic = (ext.get("LicenseShortName") or {}).get("value", "Wikimedia Commons")
        lic = re.sub(r"<[^>]+>", "", str(lic)).strip() or "Wikimedia Commons"
        desc = (ext.get("ImageDescription") or {}).get("value", "")
        if BLOCKED_TITLE_RE.search(str(desc)[:200]):
            continue

        results.append(
            {
                "source": "wikimedia",
                "source_id": f"wm:{page.get('pageid')}",
                "title": title,
                "url": dl_url,
                "license": lic,
            }
        )
    return results


def search_openverse(
    session: requests.Session, query: str, page: int = 1
) -> list[dict[str, Any]]:
    params = {
        "q": query,
        "page_size": 20,
        "page": page,
        "category": "photograph",
    }
    resp = request_with_retry(session, OPENVERSE_API, params=params, timeout=20)
    if resp is None:
        return []
    try:
        data = resp.json()
    except ValueError:
        return []
    results: list[dict[str, Any]] = []
    for item in data.get("results", []):
        title = item.get("title") or ""
        if BLOCKED_TITLE_RE.search(title):
            continue
        w = int(item.get("width") or 0)
        h = int(item.get("height") or 0)
        if w and h:
            if min(w, h) < MIN_SIDE:
                continue
            aspect = w / max(1, h)
            if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
                continue
        dl_url = item.get("url")
        if not dl_url:
            continue
        lic = f"CC {item.get('license', '').upper()} {item.get('license_version', '')}".strip()
        results.append(
            {
                "source": "openverse",
                "source_id": f"ov:{item.get('id')}",
                "title": title,
                "url": dl_url,
                "license": lic or "Openverse CC",
            }
        )
    return results


def download_and_process(
    session: requests.Session, url: str
) -> tuple[bytes, int, int, str] | None:
    resp = request_with_retry(session, url, timeout=30, max_retries=3)
    if resp is None:
        return None
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype or "xml" in ctype or "svg" in ctype or "gif" in ctype:
        return None
    raw = resp.content
    if len(raw) < 8_000:
        return None
    raw_md5 = md5_bytes(raw)
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if (im.format or "").upper() in {"GIF", "SVG", "ICO"}:
                return None
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if min(w, h) < MIN_SIDE:
                return None
            aspect = w / max(1, h)
            if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
                return None
            # Convert to RGB safely (handle alpha/palette/CMYK)
            if im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            ):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")

            # Reject flat / near-blank / corrupted images
            gray_small = im.convert("L").resize((64, 64))
            stat = ImageStat.Stat(gray_small)
            if stat.stddev[0] < 14.0:
                return None

            # Resize longest side to MAX_SIDE if needed
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / float(max(w, h))
                nw = max(MIN_SIDE, int(round(w * scale)))
                nh = max(MIN_SIDE, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                w, h = im.size

            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            out_bytes = buf.getvalue()
    except Exception:
        return None

    # Double-check saved JPEG decodes cleanly
    try:
        with Image.open(io.BytesIO(out_bytes)) as check_im:
            check_im.load()
            cw, ch = check_im.size
            if check_im.mode != "RGB" or min(cw, ch) < MIN_SIDE or max(cw, ch) > MAX_SIDE:
                return None
    except Exception:
        return None

    return out_bytes, w, h, raw_md5


def pick_caption(category: str, subtheme: str, usage_counter: Counter[str]) -> str:
    pool = [text for sub, text in CAPTIONS[category] if sub == subtheme]
    if not pool:
        pool = [text for _, text in CAPTIONS[category]]
    # Pick least-used caption in the matching subtheme pool for high diversity
    pool.sort(key=lambda t: (usage_counter[t], random.random()))
    chosen = pool[0]
    usage_counter[chosen] += 1
    return chosen


def collect_category(
    session: requests.Session,
    category: str,
    target_count: int,
    state: dict[str, Any],
    seen_md5s: set[str],
    seen_sha256s: set[str],
    seen_raw_md5s: set[str],
    seen_source_ids: set[str],
) -> None:
    cat_dir = IMAGES_DIR / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    existing_items = [x for x in state["items"] if x["category"] == category]
    bucket_counts = Counter(x["bucket"] for x in existing_items)
    usage_counter = Counter(x["text"] for x in existing_items)
    next_idx = len(existing_items) + 1

    trad_target = target_count // 2 + (target_count % 2)  # e.g., 28 for 55
    daily_target = target_count - trad_target  # e.g., 27 for 55
    bucket_targets = {"traditional": trad_target, "daily_modern": daily_target}

    print(
        f"\n[{category}] Starting collection: have {len(existing_items)}/{target_count} "
        f"(traditional={bucket_counts['traditional']}/{trad_target}, "
        f"daily_modern={bucket_counts['daily_modern']}/{daily_target})",
        flush=True,
    )

    def try_candidates(candidates: list[dict[str, Any]], bucket: str, subtheme: str, limit_for_bucket: int) -> None:
        nonlocal next_idx
        for cand in candidates:
            if bucket_counts[bucket] >= limit_for_bucket:
                return
            if len(existing_items) >= target_count:
                return
            sid = cand["source_id"]
            if sid in seen_source_ids:
                continue
            seen_source_ids.add(sid)

            res = download_and_process(session, cand["url"])
            time.sleep(0.18)
            if res is None:
                continue
            out_bytes, w, h, raw_md5 = res
            f_md5 = md5_bytes(out_bytes)
            f_sha = sha256_bytes(out_bytes)
            if f_md5 in seen_md5s or f_sha in seen_sha256s or raw_md5 in seen_raw_md5s:
                continue

            filename = f"{category}_cn_{next_idx:03d}.jpg"
            out_path = cat_dir / filename
            out_path.write_bytes(out_bytes)

            seen_md5s.add(f_md5)
            seen_sha256s.add(f_sha)
            seen_raw_md5s.add(raw_md5)

            caption = pick_caption(category, subtheme, usage_counter)
            item = {
                "image": f"data/images/{category}/{filename}",
                "text": caption,
                "category": category,
                "bucket": bucket,
                "subtheme": subtheme,
                "width": w,
                "height": h,
                "md5": f_md5,
                "sha256": f_sha,
                "source": cand["source"],
                "source_id": sid,
                "license": cand["license"],
                "title": cand["title"],
            }
            state["items"].append(item)
            state["seen_source_ids"] = sorted(seen_source_ids)
            existing_items.append(item)
            bucket_counts[bucket] += 1
            next_idx += 1

            if len(existing_items) % 10 == 0 or len(existing_items) == target_count:
                save_state(state)
                print(
                    f"  [{category}] {len(existing_items)}/{target_count} saved "
                    f"(trad={bucket_counts['traditional']}, daily={bucket_counts['daily_modern']})",
                    flush=True,
                )

    # Pass 1: Wikimedia Commons for each sub-bucket (offset 0, then offset 50 if needed)
    for bucket in ("traditional", "daily_modern"):
        b_target = bucket_targets[bucket]
        queries = SEARCH_PLAN[category][bucket]
        for offset in (0, 50):
            if bucket_counts[bucket] >= b_target:
                break
            for query, subtheme in queries:
                if bucket_counts[bucket] >= b_target:
                    break
                cands = search_wikimedia(session, query, limit=40, offset=offset)
                time.sleep(0.15)
                try_candidates(cands, bucket, subtheme, b_target)

    # Pass 2: Openverse fallback if either sub-bucket is still short
    for bucket in ("traditional", "daily_modern"):
        b_target = bucket_targets[bucket]
        if bucket_counts[bucket] >= b_target:
            continue
        print(f"  [{category}/{bucket}] Using Openverse fallback...", flush=True)
        for query, subtheme in SEARCH_PLAN[category][bucket]:
            if bucket_counts[bucket] >= b_target:
                break
            cands = search_openverse(session, query, page=1)
            time.sleep(0.25)
            try_candidates(cands, bucket, subtheme, b_target)

    # Pass 3: If one bucket still slightly short, allow the other bucket to top up to target_count
    if len(existing_items) < target_count:
        for bucket in ("traditional", "daily_modern"):
            if len(existing_items) >= target_count:
                break
            for query, subtheme in SEARCH_PLAN[category][bucket]:
                if len(existing_items) >= target_count:
                    break
                cands = search_wikimedia(session, query, limit=50, offset=100)
                time.sleep(0.15)
                try_candidates(cands, bucket, subtheme, target_count)

    save_state(state)
    print(
        f"[{category}] Completed: {len(existing_items)}/{target_count} "
        f"(traditional={bucket_counts['traditional']}, daily_modern={bucket_counts['daily_modern']})",
        flush=True,
    )


def backup_original_splits() -> None:
    if not TRAIN_BAK.exists():
        shutil.copy2(TRAIN_JSONL, TRAIN_BAK)
        print(f"Backed up {TRAIN_JSONL.name} -> {TRAIN_BAK.name}")
    if not VAL_BAK.exists():
        shutil.copy2(VAL_JSONL, VAL_BAK)
        print(f"Backed up {VAL_JSONL.name} -> {VAL_BAK.name}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(content, encoding="utf-8")


def merge_and_validate(state: dict[str, Any], seed: int = 2026) -> dict[str, Any]:
    backup_original_splits()
    orig_train = read_jsonl(TRAIN_BAK)
    orig_val = read_jsonl(VAL_BAK)

    new_items = state["items"]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for item in new_items:
        by_cat.setdefault(item["category"], []).append(item)

    rng = random.Random(seed)
    new_train_rows: list[dict[str, Any]] = []
    new_val_rows: list[dict[str, Any]] = []

    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.20)))
        val_slice = items[:n_val]
        train_slice = items[n_val:]
        for x in train_slice:
            new_train_rows.append(
                {"image": x["image"], "text": x["text"], "category": x["category"]}
            )
        for x in val_slice:
            new_val_rows.append(
                {"image": x["image"], "text": x["text"], "category": x["category"]}
            )

    merged_train = orig_train + new_train_rows
    merged_val = orig_val + new_val_rows
    rng.shuffle(merged_train)
    rng.shuffle(merged_val)

    write_jsonl(TRAIN_JSONL, merged_train)
    write_jsonl(VAL_JSONL, merged_val)

    # Full post-merge verification
    def verify_split(rows: list[dict[str, Any]], split_name: str):
        md5s, sha256s = set(), set()
        cat_counts = Counter()
        dims: dict[str, list[tuple[int, int]]] = {}
        captions_by_cat: dict[str, set[str]] = {}
        for idx, r in enumerate(rows, 1):
            rel = Path(r["image"])
            full = (PROJECT_ROOT / rel).resolve()
            if not full.is_file():
                raise RuntimeError(f"[{split_name} #{idx}] Missing image: {full}")
            if not full.is_relative_to(IMAGES_DIR.resolve()):
                raise RuntimeError(f"[{split_name} #{idx}] Image outside data/images/: {full}")
            raw = full.read_bytes()
            m, s = md5_bytes(raw), sha256_bytes(raw)
            if m in md5s or s in sha256s:
                raise RuntimeError(f"[{split_name} #{idx}] Duplicate image inside {split_name}: {rel}")
            md5s.add(m)
            sha256s.add(s)
            with Image.open(full) as im:
                im.load()
                w, h = im.size
                if im.mode != "RGB":
                    raise RuntimeError(f"[{split_name} #{idx}] Non-RGB image ({im.mode}): {rel}")
                if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
                    raise RuntimeError(f"[{split_name} #{idx}] Out-of-bounds dims {w}x{h}: {rel}")
            cat = r["category"]
            cat_counts[cat] += 1
            dims.setdefault(cat, []).append((w, h))
            captions_by_cat.setdefault(cat, set()).add(r["text"])
        return md5s, sha256s, cat_counts, dims, captions_by_cat

    tr_md5, tr_sha, tr_cats, tr_dims, tr_caps = verify_split(merged_train, "train")
    va_md5, va_sha, va_cats, va_dims, va_caps = verify_split(merged_val, "val")

    overlap_md5 = tr_md5 & va_md5
    overlap_sha = tr_sha & va_sha
    if overlap_md5 or overlap_sha:
        raise RuntimeError(
            f"Cross-split duplicate detected! MD5 overlap={len(overlap_md5)}, SHA256 overlap={len(overlap_sha)}"
        )

    # Also verify every new caption obeys 20-45 Hanzi
    for x in new_items:
        hz = count_hanzi(x["text"])
        if not (20 <= hz <= 45):
            raise RuntimeError(f"Caption length violation ({hz} Hanzi): {x['text']}")

    stats = {
        "orig_train": len(orig_train),
        "orig_val": len(orig_val),
        "new_train": len(new_train_rows),
        "new_val": len(new_val_rows),
        "merged_train": len(merged_train),
        "merged_val": len(merged_val),
        "tr_cats": dict(tr_cats),
        "va_cats": dict(va_cats),
        "tr_dims": tr_dims,
        "va_dims": va_dims,
        "tr_caps": tr_caps,
        "va_caps": va_caps,
    }
    update_summary(stats, new_items, orig_train, orig_val)
    return stats


def update_summary(
    stats: dict[str, Any],
    new_items: list[dict[str, Any]],
    orig_train: list[dict[str, Any]],
    orig_val: list[dict[str, Any]],
) -> None:
    total_all = stats["merged_train"] + stats["merged_val"]
    orig_total = stats["orig_train"] + stats["orig_val"]
    new_total = stats["new_train"] + stats["new_val"]

    orig_cat_counts = Counter(r["category"] for r in orig_train + orig_val)
    new_cat_counts = Counter(x["category"] for x in new_items)
    new_bucket_by_cat: dict[str, Counter[str]] = {}
    for x in new_items:
        new_bucket_by_cat.setdefault(x["category"], Counter())[x["bucket"]] += 1

    all_dims: list[tuple[int, int]] = []
    cat_lines: list[str] = []
    for cat in ("grid", "symmetry", "circle", "perspective"):
        tr_n = stats["tr_cats"].get(cat, 0)
        va_n = stats["va_cats"].get(cat, 0)
        tot_n = tr_n + va_n
        dims = stats["tr_dims"].get(cat, []) + stats["va_dims"].get(cat, [])
        all_dims.extend(dims)
        avg_w = int(round(sum(w for w, _ in dims) / max(1, len(dims))))
        avg_h = int(round(sum(h for _, h in dims) / max(1, len(dims))))
        caps = stats["tr_caps"].get(cat, set()) | stats["va_caps"].get(cat, set())
        b = new_bucket_by_cat.get(cat, Counter())
        cat_lines.append(
            f"   - {cat:<11} | 原有: {orig_cat_counts[cat]:>2} 张 | 新增: {new_cat_counts[cat]:>2} 张 "
            f"(东方传统 {b['traditional']} + 校园街景 {b['daily_modern']}) | 合并总计: {tot_n:>3} 张 "
            f"(训练 {tr_n} / 验证 {va_n}) | 平均分辨率: {avg_w}x{avg_h} px | 描述多样性: {len(caps)} 条"
        )

    overall_w = int(round(sum(w for w, _ in all_dims) / max(1, len(all_dims))))
    overall_h = int(round(sum(h for _, h in all_dims) / max(1, len(all_dims))))

    lic_counts = Counter(x.get("license", "Wikimedia Commons") for x in new_items)
    lic_lines = [
        f"       * {lic}: {cnt} 张" for lic, cnt in lic_counts.most_common()
    ]

    summary = "\n".join(
        [
            "=" * 74,
            "  Geo Puzzle Architectural Geometry Dataset (Chinese-CLIP Fine-Tuning)",
            "  [Updated with Eastern Architecture & Chinese Campus/Street Addon]",
            "=" * 74,
            "",
            "1. 数据集总览 (Dataset Overview)",
            f"   - 原有图片数: {orig_total} 张 (训练 {stats['orig_train']} / 验证 {stats['orig_val']})",
            f"   - 本次新增东方建筑与日常校园/街景图片: {new_total} 张 (训练 {stats['new_train']} / 验证 {stats['new_val']})",
            f"   - 合并后总有效图片数: {total_all} 张 (全部为真实摄影照片，严格 Pillow 校验)",
            f"   - 训练集 (data/train_pairs.jsonl): {stats['merged_train']} 条 ({stats['merged_train'] / total_all * 100:.1f}%)",
            f"   - 验证集 (data/val_pairs.jsonl):   {stats['merged_val']} 条 ({stats['merged_val'] / total_all * 100:.1f}%)",
            "   - 图像格式规范: RGB JPEG (quality=90)，宽/高均 >= 320px，长边 <= 1024px",
            "   - 去重与防泄漏校验: 全局 MD5 与 SHA-256 零重复，训练集与验证集跨集合重复图严格为 0 张",
            f"   - 合并后整体平均分辨率: {overall_w} x {overall_h} px",
            "   - 备份文件: data/train_pairs.jsonl.bak, data/val_pairs.jsonl.bak",
            "",
            "2. 各类别明细 (Per-Category Breakdown)",
            *cat_lines,
            "",
            "3. 新增东方/校园子集文本标注规范 (Chinese-CLIP Caption Specs)",
            "   - 目标模型: OFA-Sys/chinese-clip-vit-base-patch16 (上下文上限 52 tokens)",
            "   - 新增子集每类配置 18 条互不重复的东方建筑与日常校园/街景中文描述，按子场景精准匹配",
            "   - 每条新增描述严格控制在 20 ~ 45 个汉字以内，融合物理几何特征与城市定向密码线索",
            "",
            "4. 本次新增图源与许可统计 (Addon Sources & Licenses)",
            "   - 数据来源: Wikimedia Commons (https://commons.wikimedia.org/) 与 Openverse 开放摄影图库",
            "   - 新增图片许可分布:",
            *lic_lines,
            "   - 使用说明: 全部图片均来自开放许可摄影图库，适用于模型微调研究与非排他性训练；",
            "     若对外公开发布含原图的衍生作品，请遵循对应 Creative Commons 署名及相同方式共享条款。",
            "",
        ]
    )
    SUMMARY_PATH.write_text(summary, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--per-category",
        type=int,
        default=55,
        help="Target number of new images per category (default: 55, total 220).",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip downloading and only run backup/merge/validation on already collected items.",
    )
    args = parser.parse_args()

    validate_caption_catalog()
    state = load_state()

    # Reconcile state against disk in case any file was manually removed
    valid_items = []
    for item in state.get("items", []):
        p = PROJECT_ROOT / item["image"]
        if p.is_file():
            valid_items.append(item)
    state["items"] = valid_items

    seen_md5s, seen_sha256s, existing_counts = load_existing_hashes()
    seen_raw_md5s: set[str] = set()
    seen_source_ids: set[str] = set(state.get("seen_source_ids", []))
    print(f"Existing images on disk: {existing_counts} (total unique MD5: {len(seen_md5s)})")

    if not args.merge_only:
        session = make_session()
        for cat in ("grid", "symmetry", "circle", "perspective"):
            collect_category(
                session=session,
                category=cat,
                target_count=args.per_category,
                state=state,
                seen_md5s=seen_md5s,
                seen_sha256s=seen_sha256s,
                seen_raw_md5s=seen_raw_md5s,
                seen_source_ids=seen_source_ids,
            )

    stats = merge_and_validate(state)
    print("\n=== Merge & Validation Passed ===")
    print(
        f"Original: {stats['orig_train']} train / {stats['orig_val']} val | "
        f"Added: {stats['new_train']} train / {stats['new_val']} val | "
        f"Merged: {stats['merged_train']} train / {stats['merged_val']} val"
    )
    print(f"Per-category train: {stats['tr_cats']}")
    print(f"Per-category val:   {stats['va_cats']}")
    print(f"Updated summary: {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
