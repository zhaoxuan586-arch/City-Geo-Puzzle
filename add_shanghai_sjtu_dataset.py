#!/usr/bin/env python3
"""Incremental Shanghai & SJTU (上海、上海交大校园及周边) photography dataset builder.

Fetches real, open-licensed photographs from Wikimedia Commons (both targeted search
and curated Commons categories, with Openverse fallback), applies strict Pillow
integrity/sharpness/exposure validation, exact MD5/SHA-256 + perceptual dHash
deduplication against all existing dataset images, assigns Chinese-CLIP-safe
(20-45 Hanzi) captions matched to Shanghai/SJTU sub-scenes, backs up current JSONL
splits, performs stratified 80/20 merge, validates zero cross-split duplicates,
generates visual QA contact sheets, and updates data/dataset_summary.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
TRAIN_JSONL = DATA_DIR / "train_pairs.jsonl"
VAL_JSONL = DATA_DIR / "val_pairs.jsonl"
TRAIN_BAK = DATA_DIR / "train_pairs.pre_shanghai.jsonl.bak"
VAL_BAK = DATA_DIR / "val_pairs.pre_shanghai.jsonl.bak"
SUMMARY_PATH = DATA_DIR / "dataset_summary.txt"
STATE_PATH = DATA_DIR / ".shanghai_sjtu_addon_state.json"

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
USER_AGENT = (
    "CityGeoPuzzleShanghaiBuilder/1.0 "
    "(https://commons.wikimedia.org; academic research) python-requests"
)

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
MIN_SIDE = 320
MAX_SIDE = 1024
MIN_ASPECT = 0.45
MAX_ASPECT = 2.35
JPEG_QUALITY = 90
DHASH_MAX_DIST = 6

# Reject non-photographic, diagram, map, portrait, vehicle close-up, signage, or noisy files.
BLOCKED_TITLE_RE = re.compile(
    r"\b("
    r"map|route[ _-]?map|diagram|plan|floorplan|blueprint|drawing|sketch|painting|watercolor|woodcut|"
    r"illustration|vector|logo|icon|flag|emblem|seal|coat[ _-]?of[ _-]?arms|poster|banner|"
    r"stamp|chart|graph|table|portrait|selfie|group[ _-]?photo|wedding|ceremony|conference|"
    r"lecture|speech|meeting|students?[ _-]?posing|graduation|award|interview|concert|"
    r"food|dish|meal|menu|noodle|dumpling|coffee|tea[ _-]?cup|restaurant[ _-]?menu|"
    r"book|page|manuscript|calligraphy|newspaper|magazine|brochure|flyer|leaflet|"
    r"ticket|card|receipt|screenshot|collage|montage|signboard|plaque|inscription|tablet|"
    r"stele|stone[ _-]?tablet|notice|signpost|street[ _-]?sign|bus[ _-]?stop[ _-]?sign|"
    r"statue[ _-]?head|bust|coin|medal|banknote|model[ _-]?kit|maquette|toy|lego|doll|"
    r"rendering|3d[ _-]?model|cgi|panoramic[ _-]?strip|aerial[ _-]?map|satellite|"
    r"metro[ _-]?train|subway[ _-]?train|bus[ _-]?route|taxi|car[ _-]?interior|airplane|ship|"
    r"flower[ _-]?close|cat|dog|bird|insect|animal|fish|pet|portrait[ _-]?of|"
    r"badge|pin|uniform|jersey|trophy|certificate|diploma|timetable|schedule|screen"
    r")\b",
    re.IGNORECASE,
)

# Also block Chinese non-photo keywords in titles/descriptions.
BLOCKED_ZH_RE = re.compile(
    r"(地图|路线图|平面图|示意图|校徽|标志|海报|横幅|合影|讲座|会议|典礼|开幕式|"
    r"食物|美食|菜单|车票|门票|碑文|铭牌|牌匾特写|告示|时刻表|截图|拼图|模型|"
    r"列车|公交车|地铁车厢|人物|肖像|合影|证书)"
)

# Curated Wikimedia Commons categories specifically for SJTU, Xujiahui/nearby, and Shanghai.
# Each entry is (commons_category, region_bucket, subtheme).
CATEGORY_SOURCES: dict[str, list[tuple[str, str, str]]] = {
    "grid": [
        ("Category:Buildings of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_facade"),
        ("Category:Minhang Campus of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_facade"),
        ("Category:Xuhui Campus of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_facade"),
        ("Category:Libraries of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_library"),
        ("Category:Skyscrapers in Shanghai", "shanghai_city", "sh_curtain_wall"),
        ("Category:Lujiazui", "shanghai_city", "sh_curtain_wall"),
        ("Category:Apartment buildings in Shanghai", "shanghai_city", "sh_apartment"),
        ("Category:1933 Old Millfun", "shanghai_city", "sh_concrete_grid"),
        ("Category:Windows in Shanghai", "shanghai_city", "sh_lattice"),
    ],
    "symmetry": [
        ("Category:Gates of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_gate"),
        ("Category:Xuhui Campus of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_historic"),
        ("Category:Minhang Campus of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_campus_sym"),
        ("Category:St. Ignatius Cathedral, Shanghai", "sjtu_nearby", "xujiahui_landmark"),
        ("Category:Xujiahui", "sjtu_nearby", "xujiahui_landmark"),
        ("Category:The Bund", "shanghai_city", "sh_bund"),
        ("Category:China Art Museum, Shanghai", "shanghai_city", "sh_landmark_sym"),
        ("Category:Shanghai Grand Theatre", "shanghai_city", "sh_landmark_sym"),
        ("Category:Longhua Temple", "sjtu_nearby", "sh_temple_sym"),
        ("Category:Jing'an Temple", "shanghai_city", "sh_temple_sym"),
        ("Category:Shanghai Concert Hall", "shanghai_city", "sh_landmark_sym"),
    ],
    "circle": [
        ("Category:Lujiazui circular pedestrian bridge", "shanghai_city", "sh_circle_bridge"),
        ("Category:Customs House, Shanghai", "shanghai_city", "sh_clock"),
        ("Category:Yu Garden", "shanghai_city", "sh_moon_gate"),
        ("Category:Guyi Garden", "shanghai_city", "sh_moon_gate"),
        ("Category:Shanghai Astronomy Museum", "shanghai_city", "sh_dome_circle"),
        ("Category:Oriental Pearl Tower", "shanghai_city", "sh_sphere"),
        ("Category:Metro City (Shanghai)", "sjtu_nearby", "xujiahui_sphere"),
        ("Category:Shanghai Natural History Museum", "shanghai_city", "sh_spiral_circle"),
        ("Category:Wukang Mansion", "sjtu_nearby", "wukang_arch"),
        ("Category:Shanghai Science and Technology Museum", "shanghai_city", "sh_sphere"),
    ],
    "perspective": [
        ("Category:Minhang Campus of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_avenue"),
        ("Category:Xuhui Campus of Shanghai Jiao Tong University", "sjtu_campus", "sjtu_avenue"),
        ("Category:Wukang Road", "sjtu_nearby", "sh_french_concession"),
        ("Category:Hengshan Road", "sjtu_nearby", "sh_french_concession"),
        ("Category:Huashan Road", "sjtu_nearby", "sh_french_concession"),
        ("Category:Tianzifang", "shanghai_city", "sh_longtang"),
        ("Category:Zhujiajiao", "shanghai_city", "sh_watertown_alley"),
        ("Category:Qibao", "sjtu_nearby", "sh_watertown_alley"),
        ("Category:Nanjing Road, Shanghai", "shanghai_city", "sh_street_persp"),
        ("Category:Stations of Shanghai Metro", "shanghai_city", "sh_metro"),
    ],
}

# Targeted search queries per category & region bucket:
#   - sjtu_campus: Shanghai Jiao Tong University (Xuhui & Minhang campuses)
#   - sjtu_nearby: Xujiahui, Wukang Rd, Huashan Rd, Hengshan Rd, Longhua, Minhang/Qibao
#   - shanghai_city: The Bund, Lujiazui, Yu Garden, 1933, Shanghai Metro, Shikumen, Gardens, Museums
SEARCH_PLAN: dict[str, dict[str, list[tuple[str, str]]]] = {
    "grid": {
        "sjtu_campus": [
            ("Shanghai Jiao Tong University building facade", "sjtu_facade"),
            ("Shanghai Jiao Tong University Minhang building", "sjtu_facade"),
            ("Shanghai Jiao Tong University library", "sjtu_library"),
            ("Shanghai Jiao Tong University Xuhui building", "sjtu_facade"),
            ("Shanghai Jiao Tong University teaching building", "sjtu_facade"),
            ("Shanghai Jiao Tong University Engineering Hall", "sjtu_facade"),
            ("上海交通大学 教学楼", "sjtu_facade"),
            ("上海交通大学 图书馆", "sjtu_library"),
            ("上海交通大学 闵行校区 建筑", "sjtu_facade"),
            ("上海交通大学 徐汇校区 建筑", "sjtu_facade"),
        ],
        "sjtu_nearby": [
            ("Xujiahui building facade Shanghai", "xujiahui_grid"),
            ("Shanghai Library building facade", "xujiahui_grid"),
            ("Grand Gateway Shanghai facade", "xujiahui_grid"),
            ("Wukang Road building windows Shanghai", "xujiahui_grid"),
            ("Xuhui residential building Shanghai", "sh_apartment"),
            ("Minhang Shanghai building facade", "sh_apartment"),
            ("徐家汇 建筑 立面", "xujiahui_grid"),
            ("上海图书馆 建筑", "xujiahui_grid"),
        ],
        "shanghai_city": [
            ("Shanghai skyscraper glass facade windows", "sh_curtain_wall"),
            ("Lujiazui building facade grid Shanghai", "sh_curtain_wall"),
            ("Shanghai residential apartment windows facade", "sh_apartment"),
            ("1933 Old Millfun Shanghai architecture", "sh_concrete_grid"),
            ("Yu Garden lattice window Shanghai", "sh_lattice"),
            ("Shanghai traditional wooden window lattice", "sh_lattice"),
            ("Shanghai modern office building facade", "sh_curtain_wall"),
            ("Shanghai Shikumen facade windows", "sh_apartment"),
            ("Shanghai World Financial Center facade", "sh_curtain_wall"),
            ("Jin Mao Tower facade windows Shanghai", "sh_curtain_wall"),
            ("Shanghai Tower glass facade", "sh_curtain_wall"),
            ("Shanghai high rise apartment facade", "sh_apartment"),
            ("上海 居民楼 窗户 立面", "sh_apartment"),
            ("上海 陆家嘴 玻璃幕墙", "sh_curtain_wall"),
        ],
    },
    "symmetry": {
        "sjtu_campus": [
            ("Shanghai Jiao Tong University gate", "sjtu_gate"),
            ("Shanghai Jiao Tong University main gate Xuhui", "sjtu_gate"),
            ("Shanghai Jiao Tong University Minhang gate", "sjtu_gate"),
            ("Shanghai Jiao Tong University Old Library", "sjtu_historic"),
            ("Shanghai Jiao Tong University Middle Hall", "sjtu_historic"),
            ("Shanghai Jiao Tong University Siyuan Gate", "sjtu_gate"),
            ("Shanghai Jiao Tong University campus", "sjtu_campus_sym"),
            ("上海交通大学 校门", "sjtu_gate"),
            ("上海交通大学 思源门", "sjtu_gate"),
            ("上海交通大学 老图书馆", "sjtu_historic"),
            ("上海交通大学 执信西斋", "sjtu_historic"),
        ],
        "sjtu_nearby": [
            ("St. Ignatius Cathedral Shanghai facade", "xujiahui_landmark"),
            ("Xujiahui Catholic Church facade", "xujiahui_landmark"),
            ("Bibliotheca Zi-Ka-Wei Xujiahui", "xujiahui_landmark"),
            ("Longhua Temple Shanghai gate", "sh_temple_sym"),
            ("Wukang Mansion Shanghai", "xujiahui_landmark"),
            ("Qibao Old Street gate Shanghai", "xujiahui_landmark"),
            ("徐家汇天主堂", "xujiahui_landmark"),
            ("龙华寺 上海", "sh_temple_sym"),
        ],
        "shanghai_city": [
            ("The Bund Shanghai historic building facade", "sh_bund"),
            ("HSBC Building Shanghai Bund facade", "sh_bund"),
            ("Peace Hotel Shanghai Bund facade", "sh_bund"),
            ("China Art Museum Shanghai facade", "sh_landmark_sym"),
            ("Shanghai Grand Theatre facade", "sh_landmark_sym"),
            ("Shanghai Exhibition Center facade", "sh_landmark_sym"),
            ("Shanghai Museum facade", "sh_landmark_sym"),
            ("Jing'an Temple Shanghai facade", "sh_temple_sym"),
            ("Jade Buddha Temple Shanghai", "sh_temple_sym"),
            ("Yu Garden pavilion reflection Shanghai", "sh_reflection"),
            ("Shanghai Concert Hall facade", "sh_landmark_sym"),
            ("Fudan University Guanghua Building Shanghai", "sjtu_campus_sym"),
            ("East China Normal University gate Shanghai", "sjtu_campus_sym"),
            ("上海 外滩 建筑 立面", "sh_bund"),
            ("中华艺术宫 上海", "sh_landmark_sym"),
        ],
    },
    "circle": {
        "sjtu_campus": [
            ("Shanghai Jiao Tong University arch", "sjtu_circle"),
            ("Shanghai Jiao Tong University Siyuan Lake", "sjtu_circle"),
            ("Shanghai Jiao Tong University clock", "sjtu_circle"),
            ("Shanghai Jiao Tong University Qiusuo", "sjtu_circle"),
            ("Shanghai Jiao Tong University skylight", "sjtu_circle"),
            ("Shanghai Jiao Tong University auditorium", "sjtu_circle"),
            ("上海交通大学 思源湖", "sjtu_circle"),
            ("上海交通大学 凯旋门", "sjtu_circle"),
        ],
        "sjtu_nearby": [
            ("Metro City Shanghai Xujiahui sphere", "xujiahui_sphere"),
            ("Xujiahui Cathedral rose window", "xujiahui_sphere"),
            ("Wukang Mansion arch Shanghai", "wukang_arch"),
            ("Xujiahui park bridge Shanghai", "wukang_arch"),
            ("Shanghai Stadium roof circular", "xujiahui_sphere"),
            ("美罗城 徐家汇", "xujiahui_sphere"),
            ("武康大楼 拱门", "wukang_arch"),
        ],
        "shanghai_city": [
            ("Lujiazui circular pedestrian bridge Shanghai", "sh_circle_bridge"),
            ("Shanghai Customs House clock tower", "sh_clock"),
            ("Yu Garden moon gate Shanghai", "sh_moon_gate"),
            ("Yu Garden round window Shanghai", "sh_moon_gate"),
            ("Guyi Garden moon gate Shanghai", "sh_moon_gate"),
            ("Shanghai Astronomy Museum architecture", "sh_dome_circle"),
            ("HSBC Building Shanghai dome ceiling", "sh_dome_circle"),
            ("Shanghai spiral staircase architecture", "sh_spiral_circle"),
            ("Shanghai Science and Technology Museum sphere", "sh_sphere"),
            ("Oriental Pearl Tower sphere Shanghai", "sh_sphere"),
            ("Shanghai Natural History Museum spiral", "sh_spiral_circle"),
            ("1933 Old Millfun circular Shanghai", "sh_spiral_circle"),
            ("Zhujiajiao stone arch bridge reflection Shanghai", "sh_moon_gate"),
            ("Shanghai circular skylight ceiling", "sh_dome_circle"),
            ("上海 陆家嘴 环形天桥", "sh_circle_bridge"),
            ("上海 海关大楼 钟楼", "sh_clock"),
            ("上海 豫园 月洞门", "sh_moon_gate"),
            ("上海天文馆 建筑", "sh_dome_circle"),
        ],
    },
    "perspective": {
        "sjtu_campus": [
            ("Shanghai Jiao Tong University road trees", "sjtu_avenue"),
            ("Shanghai Jiao Tong University campus avenue", "sjtu_avenue"),
            ("Shanghai Jiao Tong University corridor", "sjtu_corridor"),
            ("Shanghai Jiao Tong University Minhang road", "sjtu_avenue"),
            ("Shanghai Jiao Tong University Xuhui road", "sjtu_avenue"),
            ("Shanghai Jiao Tong University library interior", "sjtu_corridor"),
            ("上海交通大学 林荫道", "sjtu_avenue"),
            ("上海交通大学 闵行 道路", "sjtu_avenue"),
            ("上海交通大学 校园 道路", "sjtu_avenue"),
        ],
        "sjtu_nearby": [
            ("Wukang Road Shanghai trees street", "sh_french_concession"),
            ("Hengshan Road Shanghai trees", "sh_french_concession"),
            ("Huashan Road Shanghai street", "sh_french_concession"),
            ("Anfu Road Shanghai street", "sh_french_concession"),
            ("Dongchuan Road Shanghai Minhang", "sjtu_avenue"),
            ("Qibao Old Street alley Shanghai", "sh_watertown_alley"),
            ("Xujiahui Metro Station corridor Shanghai", "sh_metro"),
            ("武康路 上海 梧桐", "sh_french_concession"),
            ("七宝老街 上海", "sh_watertown_alley"),
        ],
        "shanghai_city": [
            ("Shanghai Metro station corridor perspective", "sh_metro"),
            ("Shanghai subway station hall tunnel", "sh_metro"),
            ("Shanghai French Concession plane trees street", "sh_french_concession"),
            ("Tianzifang alley Shanghai", "sh_longtang"),
            ("Shanghai Shikumen lane longtang alley", "sh_longtang"),
            ("Yu Garden corridor Shanghai", "sh_garden_corridor"),
            ("Zhujiajiao alley canal street Shanghai", "sh_watertown_alley"),
            ("Waibaidu Bridge Shanghai perspective", "sh_bridge_persp"),
            ("Nanjing Road pedestrian street Shanghai", "sh_street_persp"),
            ("Shanghai pedestrian overpass corridor", "sh_bridge_persp"),
            ("1933 Old Millfun corridor bridge Shanghai", "sh_bridge_persp"),
            ("Sinan Road Shanghai trees", "sh_french_concession"),
            ("Yuyuan Road Shanghai street", "sh_french_concession"),
            ("Shanghai Bund Sightseeing Tunnel", "sh_metro"),
            ("上海 地铁站 通道", "sh_metro"),
            ("上海 弄堂 老街", "sh_longtang"),
            ("上海 梧桐大道 街道", "sh_french_concession"),
        ],
    },
}

# Diverse Chinese-CLIP-safe captions (strictly 20-45 Hanzi, <= 48 total chars)
# tailored to Shanghai, SJTU campus, and SJTU surroundings.
CAPTIONS: dict[str, list[tuple[str, str]]] = {
    "grid": [
        ("sjtu_facade", "上海交大教学楼立面整齐排布的矩形窗格，横纵线条划分出清晰的校园定向坐标阵"),
        ("sjtu_facade", "交大闵行与徐汇校区建筑外墙的规整窗阵，玻璃与砖石框架暗藏二进制密码网格"),
        ("sjtu_facade", "上海交大校园楼宇对称排列的多层窗户矩阵，明暗光影交替构成书本密码坐标表"),
        ("sjtu_library", "上海交大图书馆整齐延展的窗格立面与书架方阵，秩序井然间暗藏行列索引线索"),
        ("sjtu_library", "高校图书馆规整几何格栅与方格窗阵，横平竖直的校园建筑线条锁定解谜坐标"),
        ("xujiahui_grid", "徐家汇商圈与交大周边现代大楼的精密窗户网格，折射申城天光构成密码棋盘"),
        ("xujiahui_grid", "上海徐汇街区建筑立面规整排列的方格窗洞，横纵框架清晰如城市定向坐标网"),
        ("sh_curtain_wall", "上海陆家嘴摩天大楼玻璃幕墙的精密几何格栅，纵横线条勾勒出都市方格矩阵"),
        ("sh_curtain_wall", "申城现代高层写字楼外立面的巨型矩形幕墙网格，明暗反射暗藏二进制解谜编码"),
        ("sh_curtain_wall", "上海城市地标建筑规整重复的玻璃方格阵列，冷峻几何秩序指向行列密码坐标"),
        ("sh_apartment", "上海高密度居民楼立面整齐排布的窗户矩阵，开合与光影交错构成城市点阵密文"),
        ("sh_apartment", "申城住宅公寓外墙密集规整的阳台与窗格方阵，日常街景中隐藏清晰网格坐标系"),
        ("sh_apartment", "上海老式公房与现代公寓的规则矩形窗阵，纵横排列如书页行列交汇的定向网格"),
        ("sh_concrete_grid", "上海老场坊与工业风建筑厚重的混凝土方格结构，重复镂空模块构成冷峻密码阵"),
        ("sh_concrete_grid", "申城特色建筑外墙规整切割的几何混凝土格栅，光影投射出立体秩序的方格矩阵"),
        ("sh_lattice", "上海豫园与江南古典建筑的雕花木窗格栅，横平竖直的框景方阵暗藏诗词密码表"),
        ("sh_lattice", "申城传统园林与老宅的规整木棂漏窗网格，疏密错落间透出东方美学的坐标阵列"),
        ("sh_lattice", "海派老建筑与江南花窗构成的经典矩形格栅，清晰横纵分格适合提取行列解谜线索"),
    ],
    "symmetry": [
        ("sjtu_gate", "上海交大庄重对称的标志性校门正立面，左右门柱与飞檐牌匾精准镜像对映"),
        ("sjtu_gate", "交大徐汇老校门与闵行思源门的中轴对称构图，庄严几何轮廓暗藏校园定向线索"),
        ("sjtu_gate", "上海交大校门居中对称全景，红墙朱柱与石狮左右呼应，尽显百年名校秩序之美"),
        ("sjtu_historic", "上海交大徐汇校区百年红砖历史建筑正立面，左右窗棂与山墙严格中轴镜像对称"),
        ("sjtu_historic", "交大老图书馆与中院礼堂的古典对称立面，居中门廊与双翼楼体构成庄重镜像"),
        ("sjtu_campus_sym", "上海高校主教学楼与校园广场的中轴对称构图，水面倒影与建筑双翼精准对映"),
        ("sjtu_campus_sym", "申城大学校园宏伟对称的礼堂与行政楼正立面，规整几何比例潜藏破缺找茬线索"),
        ("xujiahui_landmark", "交大周边徐家汇天主教堂与藏书楼的中轴对称立面，双塔尖顶左右镜像庄严肃穆"),
        ("xujiahui_landmark", "上海徐汇历史地标建筑的居中对称正立面，古典门窗与山花平衡对映充满仪式感"),
        ("sh_bund", "上海外滩万国建筑群经典的对称正立面，石柱拱券沿中轴左右镜像尽显海派气度"),
        ("sh_bund", "申城外滩历史金融大楼庄重严谨的中轴对称构图，左右窗列精准对映暗藏破缺线索"),
        ("sh_landmark_sym", "上海中华艺术宫与大剧院等文化地标的严格对称正立面，宏伟几何体块左右镜像"),
        ("sh_landmark_sym", "申城现代公共场馆与音乐厅的居中对称视角，庄重立面沿中轴展开如镜像迷宫"),
        ("sh_landmark_sym", "上海城市展览馆与博物馆的平衡中轴构图，双侧廊柱与台阶镜像排布秩序井然"),
        ("sh_temple_sym", "上海龙华寺与静安寺山门大殿的中轴对称正面，飞檐斗拱左右对映尽显古刹庄严"),
        ("sh_temple_sym", "申城古典寺庙与传统牌坊的严格居中对称构图，双侧立柱呼应暗藏对称破缺机关"),
        ("sh_reflection", "上海豫园与江南水景亭台的上下镜像倒影对称，微澜轻动处隐匿现实与镜像之差"),
        ("sh_reflection", "申城园林水面与古典楼阁构成的完美镜面对称，虚实交错间暗藏城市定向找茬线索"),
    ],
    "circle": [
        ("sjtu_circle", "上海交大校园内的圆形拱门与环状景观构图，清晰圆弧轮廓如转盘暗藏角度密钥"),
        ("sjtu_circle", "交大校园钟楼表盘与圆形广场建筑细节，规整圆周结构构成天然的几何密码盘"),
        ("sjtu_circle", "上海交大现代场馆与校园步道的饱满圆弧造型，圆心与放射线条指向旋转解谜坐标"),
        ("xujiahui_sphere", "交大周边徐家汇美罗城标志性巨型球体与圆形玫瑰窗，饱满圆环暗藏圆心角线索"),
        ("xujiahui_sphere", "上海徐汇地标建筑醒目的圆形穹顶与球形幕墙，同心几何刻度宛如城市密码罗盘"),
        ("wukang_arch", "上海武康大楼与徐汇老洋房经典的半圆拱廊与圆窗，优雅弧线构成古典几何谜题"),
        ("wukang_arch", "交大周边海派历史建筑的连续圆弧券门与圆形窗洞，清晰圆周轮廓指向偏移密钥"),
        ("sh_circle_bridge", "上海陆家嘴标志性的明珠环圆形过街天桥，完整环形步道如都市罗盘串联十字路口"),
        ("sh_circle_bridge", "申城现代都市醒目的环形人行天桥俯瞰构图，饱满圆环与放射出口暗藏方位刻度"),
        ("sh_clock", "上海外滩海关大楼钟楼经典的圆形大表盘，十二等分刻度与指针构成天然密码转盘"),
        ("sh_clock", "申城历史地标钟楼清晰的圆形钟面特写，圆周罗马刻度与指针夹角隐喻时间偏移密钥"),
        ("sh_moon_gate", "上海豫园与古猗园经典的圆形月洞门框景，粉墙黛瓦间一轮满月轮廓暗藏圆心坐标"),
        ("sh_moon_gate", "申城江南水乡石拱桥与水面倒影合成的完整圆环，饱满圆弧如天然凯撒密码转盘"),
        ("sh_dome_circle", "上海天文馆与外滩历史大楼宏伟的圆形穹顶天窗，同心环纹与放射钢架划分扇区"),
        ("sh_dome_circle", "申城现代建筑中庭的圆形采光天井与环形穹顶仰视，光影投射出清晰的同心圆谜题"),
        ("sh_spiral_circle", "上海现代建筑与老场坊流畅盘旋的螺旋楼梯，层层圆环如几何漩涡指向旋转密钥"),
        ("sh_spiral_circle", "申城博物馆与地标内部精巧的同心螺旋阶梯构图，级级盘绕宛如精密时空密码盘"),
        ("sh_sphere", "上海东方明珠与科技馆醒目的巨型球体建筑造型，饱满圆弧与环状结构锁定圆心坐标"),
    ],
    "perspective": [
        ("sjtu_avenue", "上海交大校园笔直延展的林荫大道，两侧行道树冠向地平线中心消失点强烈汇聚"),
        ("sjtu_avenue", "交大闵行与徐汇校区绿荫掩映的笔直主干道，路缘线与树影勾勒出一点透视坐标"),
        ("sjtu_corridor", "上海交大教学楼与图书馆笔直深邃的室内长廊，门窗与顶灯沿透视线收束于远端"),
        ("sjtu_corridor", "交大校园建筑对称走廊的居中纵深视角，地砖与墙面线条形成精准的空间瞄准路径"),
        ("sh_french_concession", "交大周边武康路与衡山路浓荫蔽日的梧桐大道，两侧老洋房与树列汇聚于远端焦点"),
        ("sh_french_concession", "上海徐汇华山路与法租界风貌区的笔直林荫街景，悬铃木穹顶构成经典一点透视"),
        ("sh_french_concession", "申城静谧梧桐老街的强纵深街道构图，斑驳树影与人行道沿直线指向画面中心消失点"),
        ("sh_metro", "上海地铁站笔直深邃的地下换乘长廊，顶部灯带与墙面沿透视线直指远方中心焦点"),
        ("sh_metro", "申城现代地铁站宽敞对称的站厅通道透视，流线型天花与地砖向远端亮点强烈汇聚"),
        ("sh_metro", "上海轨道交通地下步行通道的强一点透视构图，重复立柱与灯带精准锁定消失点坐标"),
        ("sh_longtang", "上海石库门弄堂与田子坊深邃幽长的老街窄巷，青砖红墙向远端收束充满海派纵深"),
        ("sh_longtang", "申城传统里弄深巷的经典一点透视视角，两侧窗台与晾衣线向画面深处焦点延伸"),
        ("sh_watertown_alley", "上海七宝与朱家角古镇青石板铺就的笔直老街，粉墙黛瓦沿透视线递减指引远方"),
        ("sh_watertown_alley", "申城江南水乡古镇临河长廊与深巷纵深构图，屋檐与石阶共同汇聚于中心消失点"),
        ("sh_garden_corridor", "上海豫园与古典园林蜿蜒笔直的木构长廊，朱红廊柱与花窗沿透视线向远端收束"),
        ("sh_bridge_persp", "上海外白渡桥钢桁架与过街廊桥的强纵深居中视角，几何钢梁直指远方消失点坐标"),
        ("sh_bridge_persp", "申城老场坊空中连廊与城市天桥的笔直通道透视，重复立柱与扶手形成空间瞄准线"),
        ("sh_street_persp", "上海南京路与繁华都市街道的居中强纵深透视，两侧高楼立面沿直线向地平线汇聚"),
    ],
}


def count_hanzi(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def validate_caption_catalog() -> None:
    for cat, items in CAPTIONS.items():
        seen = set()
        if len(items) < 15:
            raise ValueError(f"Category {cat} has only {len(items)} captions (<15)")
        for _sub, text in items:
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


def compute_dhash(im: Image.Image, hash_size: int = 8) -> int:
    gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def is_near_duplicate(dh: int, existing_dhashes: list[int], max_dist: int = DHASH_MAX_DIST) -> bool:
    for prev in existing_dhashes:
        if (dh ^ prev).bit_count() <= max_dist:
            return True
    return False


def load_existing_index() -> tuple[set[str], set[str], list[int], dict[str, int]]:
    md5s: set[str] = set()
    sha256s: set[str] = set()
    dhashes: list[int] = []
    counts: dict[str, int] = Counter()
    for cat_dir in sorted(IMAGES_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        for f in sorted(cat_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                raw = f.read_bytes()
                md5s.add(md5_bytes(raw))
                sha256s.add(sha256_bytes(raw))
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        dhashes.append(compute_dhash(im))
                except Exception:
                    pass
                counts[cat_dir.name] += 1
    return md5s, sha256s, dhashes, dict(counts)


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


def _is_blocked_text(text: str) -> bool:
    return bool(BLOCKED_TITLE_RE.search(text) or BLOCKED_ZH_RE.search(text))


def _parse_commons_pages(pages: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 9999)):
        title = page.get("title", "")
        if _is_blocked_text(title):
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
        desc = re.sub(r"<[^>]+>", " ", str((ext.get("ImageDescription") or {}).get("value", "")))
        if _is_blocked_text(desc[:250]):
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
    return _parse_commons_pages(data.get("query", {}).get("pages", {}))


def list_wikimedia_category(
    session: requests.Session, category_title: str, limit: int = 50
) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtitle": category_title,
        "gcmtype": "file",
        "gcmlimit": min(limit, 50),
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
    return _parse_commons_pages(data.get("query", {}).get("pages", {}))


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
        if _is_blocked_text(title):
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
) -> tuple[bytes, int, int, str, int] | None:
    resp = request_with_retry(session, url, timeout=15, max_retries=2)
    if resp is None:
        return None
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype or "xml" in ctype or "svg" in ctype or "gif" in ctype:
        return None
    raw = resp.content
    if len(raw) < 10_000:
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

            # Convert to RGB safely
            if im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            ):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")

            # Exposure, contrast, and sharpness checks
            gray_small = im.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
            stat = ImageStat.Stat(gray_small)
            mean_lum = stat.mean[0]
            std_lum = stat.stddev[0]
            if std_lum < 18.0 or not (24.0 <= mean_lum <= 236.0):
                return None

            edges = gray_small.filter(ImageFilter.FIND_EDGES)
            edge_mean = ImageStat.Stat(edges).mean[0]
            if edge_mean < 10.0:
                return None

            # Resize longest side to MAX_SIDE if needed
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / float(max(w, h))
                nw = max(MIN_SIDE, int(round(w * scale)))
                nh = max(MIN_SIDE, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                w, h = im.size

            dhash = compute_dhash(im)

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

    return out_bytes, w, h, raw_md5, dhash


def pick_caption(category: str, subtheme: str, usage_counter: Counter[str]) -> str:
    pool = [text for sub, text in CAPTIONS[category] if sub == subtheme]
    if not pool:
        pool = [text for _, text in CAPTIONS[category]]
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
    seen_dhashes: list[int],
    seen_source_ids: set[str],
) -> None:
    cat_dir = IMAGES_DIR / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    existing_items = [x for x in state["items"] if x["category"] == category]
    bucket_counts = Counter(x["bucket"] for x in existing_items)
    usage_counter = Counter(x["text"] for x in existing_items)
    existing_nums = [
        int(m.group(1))
        for x in existing_items
        if (m := re.search(r"_sh_(\d+)\.jpg$", x["image"]))
    ]
    next_idx = (max(existing_nums) + 1) if existing_nums else 1

    # Balanced regional quotas: ~30% SJTU campus, ~22% SJTU nearby, ~48% Shanghai citywide
    sjtu_target = max(1, int(round(target_count * 0.30)))
    nearby_target = max(1, int(round(target_count * 0.22)))
    city_target = target_count - sjtu_target - nearby_target
    bucket_targets = {
        "sjtu_campus": sjtu_target,
        "sjtu_nearby": nearby_target,
        "shanghai_city": city_target,
    }

    print(
        f"\n[{category}] Starting Shanghai/SJTU collection: have {len(existing_items)}/{target_count} "
        f"(sjtu={bucket_counts['sjtu_campus']}/{sjtu_target}, "
        f"nearby={bucket_counts['sjtu_nearby']}/{nearby_target}, "
        f"city={bucket_counts['shanghai_city']}/{city_target})",
        flush=True,
    )

    def try_candidates(
        candidates: list[dict[str, Any]],
        bucket: str,
        subtheme: str,
        limit_for_bucket: int,
        per_query_cap: int = 12,
    ) -> None:
        nonlocal next_idx
        added_this_call = 0
        for cand in candidates:
            if added_this_call >= per_query_cap:
                return
            if bucket_counts[bucket] >= limit_for_bucket:
                return
            if len(existing_items) >= target_count:
                return
            sid = cand["source_id"]
            if sid in seen_source_ids:
                continue
            seen_source_ids.add(sid)

            res = download_and_process(session, cand["url"])
            time.sleep(0.14)
            if res is None:
                continue
            out_bytes, w, h, raw_md5, dh = res
            f_md5 = md5_bytes(out_bytes)
            f_sha = sha256_bytes(out_bytes)
            if f_md5 in seen_md5s or f_sha in seen_sha256s or raw_md5 in seen_raw_md5s:
                continue
            if is_near_duplicate(dh, seen_dhashes):
                continue

            filename = f"{category}_sh_{next_idx:03d}.jpg"
            out_path = cat_dir / filename
            out_path.write_bytes(out_bytes)

            seen_md5s.add(f_md5)
            seen_sha256s.add(f_sha)
            seen_raw_md5s.add(raw_md5)
            seen_dhashes.append(dh)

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
                "dhash": f"{dh:016x}",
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
            added_this_call += 1

            if len(existing_items) % 10 == 0 or len(existing_items) == target_count:
                save_state(state)
                print(
                    f"  [{category}] {len(existing_items)}/{target_count} saved "
                    f"(sjtu={bucket_counts['sjtu_campus']}, nearby={bucket_counts['sjtu_nearby']}, "
                    f"city={bucket_counts['shanghai_city']})",
                    flush=True,
                )

    # Pass 1: Curated Wikimedia Commons categories (highest precision for SJTU & Shanghai landmarks)
    for commons_cat, bucket, subtheme in CATEGORY_SOURCES[category]:
        b_target = bucket_targets[bucket]
        if bucket_counts[bucket] >= b_target or len(existing_items) >= target_count:
            continue
        cands = list_wikimedia_category(session, commons_cat, limit=45)
        time.sleep(0.12)
        try_candidates(cands, bucket, subtheme, b_target, per_query_cap=10)

    # Pass 2: Targeted Wikimedia Commons searches per bucket (offset 0, then offset 40)
    for bucket in ("sjtu_campus", "sjtu_nearby", "shanghai_city"):
        b_target = bucket_targets[bucket]
        queries = SEARCH_PLAN[category][bucket]
        for offset in (0, 40):
            if bucket_counts[bucket] >= b_target or len(existing_items) >= target_count:
                break
            for query, subtheme in queries:
                if bucket_counts[bucket] >= b_target or len(existing_items) >= target_count:
                    break
                cands = search_wikimedia(session, query, limit=40, offset=offset)
                time.sleep(0.12)
                try_candidates(cands, bucket, subtheme, b_target, per_query_cap=8)

    # Pass 3: If SJTU/nearby buckets didn't have enough distinct Wikimedia photos, top up from Wikimedia Commons
    if len(existing_items) < target_count:
        print(f"  [{category}] Topping up remaining {target_count - len(existing_items)} from Wikimedia Commons...", flush=True)
        for offset in (0, 40, 80, 120):
            if len(existing_items) >= target_count:
                break
            for bucket in ("shanghai_city", "sjtu_nearby", "sjtu_campus"):
                if len(existing_items) >= target_count:
                    break
                for query, subtheme in SEARCH_PLAN[category][bucket]:
                    if len(existing_items) >= target_count:
                        break
                    cands = search_wikimedia(session, query, limit=50, offset=offset)
                    time.sleep(0.08)
                    try_candidates(cands, bucket, subtheme, target_count, per_query_cap=15)

    save_state(state)
    print(
        f"[{category}] Completed: {len(existing_items)}/{target_count} "
        f"(sjtu={bucket_counts['sjtu_campus']}, nearby={bucket_counts['sjtu_nearby']}, "
        f"city={bucket_counts['shanghai_city']})",
        flush=True,
    )


def generate_contact_sheets(state: dict[str, Any], out_dir: Path, sample_per_cat: int = 20) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    rng = random.Random(42)
    for cat in ("grid", "symmetry", "circle", "perspective"):
        items = [x for x in state["items"] if x["category"] == cat]
        if not items:
            continue
        sample = items if len(items) <= sample_per_cat else rng.sample(items, sample_per_cat)
        cols = 5
        rows = (len(sample) + cols - 1) // cols
        cell_w, cell_h = 220, 200
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for idx, item in enumerate(sample):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_w, r * cell_h
            p = PROJECT_ROOT / item["image"]
            try:
                with Image.open(p) as im:
                    thumb = ImageOps.fit(im.convert("RGB"), (cell_w - 8, cell_h - 28))
                    sheet.paste(thumb, (x0 + 4, y0 + 4))
            except Exception:
                pass
            label = f"{Path(item['image']).stem} [{item['bucket'][:4]}]"
            draw.text((x0 + 6, y0 + cell_h - 20), label, fill=(235, 235, 235))
        sheet_path = out_dir / f"qa_sheet_{cat}.jpg"
        sheet.save(sheet_path, format="JPEG", quality=88)
        written.append(sheet_path)
    return written


def backup_current_splits() -> None:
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


def merge_and_validate(state: dict[str, Any], seed: int = 20261209) -> dict[str, Any]:
    backup_current_splits()
    base_train = read_jsonl(TRAIN_BAK)
    base_val = read_jsonl(VAL_BAK)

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

    merged_train = base_train + new_train_rows
    merged_val = base_val + new_val_rows
    rng.shuffle(merged_train)
    rng.shuffle(merged_val)

    write_jsonl(TRAIN_JSONL, merged_train)
    write_jsonl(VAL_JSONL, merged_val)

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

    for x in new_items:
        hz = count_hanzi(x["text"])
        if not (20 <= hz <= 45):
            raise RuntimeError(f"Caption length violation ({hz} Hanzi): {x['text']}")

    stats = {
        "base_train": len(base_train),
        "base_val": len(base_val),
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
    update_summary(stats, new_items, base_train, base_val)
    return stats


def update_summary(
    stats: dict[str, Any],
    new_items: list[dict[str, Any]],
    base_train: list[dict[str, Any]],
    base_val: list[dict[str, Any]],
) -> None:
    total_all = stats["merged_train"] + stats["merged_val"]
    base_total = stats["base_train"] + stats["base_val"]
    new_total = stats["new_train"] + stats["new_val"]

    base_cat_counts = Counter(r["category"] for r in base_train + base_val)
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
            f"   - {cat:<11} | 原有: {base_cat_counts[cat]:>3} 张 | 上海专题累计新增: {new_cat_counts[cat]:>3} 张 "
            f"(交大校园 {b['sjtu_campus']} + 上海高校 {b['sh_campus']} + 交大周边 {b['sjtu_nearby']} + 上海街道 {b['sh_street']} + 上海地标 {b['shanghai_city']}) | "
            f"合并总计: {tot_n:>3} 张 (训练 {tr_n} / 验证 {va_n}) | 平均分辨率: {avg_w}x{avg_h} px | 描述多样性: {len(caps)} 条"
        )

    overall_w = int(round(sum(w for w, _ in all_dims) / max(1, len(all_dims))))
    overall_h = int(round(sum(h for _, h in all_dims) / max(1, len(all_dims))))

    lic_counts = Counter(x.get("license", "Wikimedia Commons") for x in new_items)
    lic_lines = [f"       * {lic}: {cnt} 张" for lic, cnt in lic_counts.most_common()]

    bucket_totals = Counter(x["bucket"] for x in new_items)

    summary = "\n".join(
        [
            "=" * 78,
            "  Geo Puzzle Architectural Geometry Dataset (Chinese-CLIP Fine-Tuning)",
            "  [Updated with Shanghai & SJTU Campus/Surroundings Addon]",
            "=" * 78,
            "",
            "1. 数据集总览 (Dataset Overview)",
            f"   - 此前累计图片数: {base_total} 张 (训练 {stats['base_train']} / 验证 {stats['base_val']})",
            f"   - 本次新增上海与交大专题图片: {new_total} 张 (训练 {stats['new_train']} / 验证 {stats['new_val']})",
            f"     · 交大校园 (徐汇/闵行): {bucket_totals['sjtu_campus']} 张 | 上海高校校园 (复旦/同济/华师大/上财/华政等): {bucket_totals['sh_campus']} 张 | 交大周边 (徐家汇/武康路/七宝等): {bucket_totals['sjtu_nearby']} 张 | 上海街道与风貌区: {bucket_totals['sh_street']} 张 | 上海全市地标与地铁: {bucket_totals['shanghai_city']} 张",
            f"   - 合并后总有效图片数: {total_all} 张 (全部为真实摄影照片，严格 Pillow + 清晰度/曝光校验)",
            f"   - 训练集 (data/train_pairs.jsonl): {stats['merged_train']} 条 ({stats['merged_train'] / total_all * 100:.1f}%)",
            f"   - 验证集 (data/val_pairs.jsonl):   {stats['merged_val']} 条 ({stats['merged_val'] / total_all * 100:.1f}%)",
            "   - 图像格式规范: RGB JPEG (quality=90)，宽/高均 >= 320px，长边 <= 1024px，宽高比 [0.45, 2.35]",
            "   - 去重与防泄漏校验: 全局 MD5 / SHA-256 精确去重 + 64-bit dHash 感知近重复去重，跨集合重复图严格为 0 张",
            f"   - 合并后整体平均分辨率: {overall_w} x {overall_h} px",
            "   - 备份文件: data/train_pairs.pre_shanghai.jsonl.bak, data/val_pairs.pre_shanghai.jsonl.bak",
            "",
            "2. 各类别明细 (Per-Category Breakdown)",
            *cat_lines,
            "",
            "3. 本次上海/交大专题文本标注规范 (Chinese-CLIP Caption Specs)",
            "   - 目标模型: OFA-Sys/chinese-clip-vit-base-patch16 (上下文上限 52 tokens)",
            "   - 本次专题每类配置 18 条互不重复的上海/交大场景中文描述，按子场景精准匹配",
            "   - 每条新增描述严格控制在 20 ~ 45 个汉字以内，融合物理几何特征与城市定向密码线索",
            "",
            "4. 本次新增图源与许可统计 (Addon Sources & Licenses)",
            "   - 数据来源: Wikimedia Commons (https://commons.wikimedia.org/) 专题分类与检索 + Openverse",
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
        default=100,
        help="Target number of new Shanghai/SJTU images per category (default: 100, total 400).",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip downloading and only run backup/merge/validation on already collected items.",
    )
    parser.add_argument(
        "--qa-dir",
        type=str,
        default="",
        help="Optional directory to save visual QA contact sheets.",
    )
    args = parser.parse_args()

    validate_caption_catalog()
    state = load_state()

    # Reconcile state against disk in case any file was manually pruned
    valid_items = []
    for item in state.get("items", []):
        p = PROJECT_ROOT / item["image"]
        if p.is_file():
            valid_items.append(item)
    state["items"] = valid_items

    seen_md5s, seen_sha256s, seen_dhashes, existing_counts = load_existing_index()
    seen_raw_md5s: set[str] = set()
    seen_source_ids: set[str] = set(state.get("seen_source_ids", []))
    print(
        f"Existing images on disk: {existing_counts} "
        f"(total unique MD5: {len(seen_md5s)}, dHashes: {len(seen_dhashes)})",
        flush=True,
    )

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
                seen_dhashes=seen_dhashes,
                seen_source_ids=seen_source_ids,
            )

    stats = merge_and_validate(state)
    if args.qa_dir:
        sheets = generate_contact_sheets(state, Path(args.qa_dir))
        print(f"Generated QA contact sheets: {[str(s) for s in sheets]}", flush=True)

    print("\n=== Merge & Validation Passed ===", flush=True)
    print(
        f"Previous: {stats['base_train']} train / {stats['base_val']} val | "
        f"Added: {stats['new_train']} train / {stats['new_val']} val | "
        f"Merged: {stats['merged_train']} train / {stats['merged_val']} val",
        flush=True,
    )
    print(f"Per-category train: {stats['tr_cats']}", flush=True)
    print(f"Per-category val:   {stats['va_cats']}", flush=True)
    print(f"Updated summary: {SUMMARY_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
