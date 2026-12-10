# 城隅几何眼（City Geo Puzzle）全项目资料总览手册

> 一套融合**多模态视觉感知、微调大模型路由、传统计算机视觉几何解析、跨学科密码学与城市定向越野**的端到端实景建筑解谜系统。

---

## 1. 系统定位与总体架构

**核心理念**：拍下任意一张城市或校园建筑照片，系统自动识别建筑的几何秩序（网格、对称、圆环/拱券、纵深透视、线框象形字），匹配契合意境的中外文学典籍，并**将真实照片中的物理几何参数直接锁入密码学机关**，生成零外链（Zero-CDN）可交互的单文件 HTML 解谜卡片，或驱动「4 站实景打卡 + 1 终极汇合关」的城市定向越野赛事。

### 端到端数据流

```text
实景建筑照片
   │
   ├─► [1. 多模态视觉感知层] src/vision_models.py + src/mode_arbitrator.py
   │     • Chinese-CLIP (ViT-B/16) + 自训练 LoRA 适配器：场景分类、多标签检测、文学语义检索
   │     • Depth-Anything-V2-Small：3D 单目景深估计（用于天空屏蔽、景深分层、空间频偏）
   │     • M-LSD (lllyasviel/Annotators) / OpenCV LSD：建筑主体直线骨架提取
   │     • DINOv2-Small：细粒度视觉结构表征
   │
   ├─► [2. 几何解析与五维特征融合层]
   │     • src/geometry_analyzers.py：网格行列/异常窗格、中轴对称度/破缺翼、圆环辐条/指针角、透视消失点/九宫
   │     • src/glyph_matcher.py：建筑线框轮廓 ↔ 汉字象形字库匹配（Top-K 候选）
   │     • src/multifeature_extractor.py：单图同步提取 5 维实景特征（供全维综合档案互锁）
   │
   ├─► [3. 文学检索与 41 种密码出题引擎] src/puzzle_engine.py + src/ciphers/
   │     • 6 大出题体系（共 41 种注册密码）：PuzzleCat解谜工坊(8，含双人非对称协作) / 全维综合(4) / 实景画布(3) / 经典几何(14) / 侦探烧脑(11) / 一图双关(1)
   │     • 支持 normal / hard（双层套娃）/ mastermind 难度，内置 3 阶渐进提示；正式卡走服务端核验，练习卡支持离线 SHA-256 校验
   │
   └─► [4. 交互呈现与应用层]
         • src/puzzle_card.py & grand_synthesis_render.py：零外链（Zero-CDN）单文件交互 HTML 卡片
         • web_app.py + src/web/index.html：FastAPI Web 双模式平台（城市定向闯关 + 单图出题工坊）
         • src/campaign_manager.py：定向赛事会话、防作弊验真、碎片收集、积分榜与电子通关证书
```

---

## 2. 数据集与知识库资产

### 2.1 建筑几何视觉数据集（用于 Chinese-CLIP LoRA 微调）

- **总规模**：**916 张**真实建筑摄影照片（RGB JPEG，长边 ≤ 1024px，宽/高 ≥ 320px，平均分辨率 `938 × 796 px`，完整统计见 `data/dataset_summary.txt`，版权署名见根目录 `ATTRIBUTIONS.md`）。
  - 初始通用子集：270 张
  - 东方传统建筑与日常校园/街景子集（`add_eastern_dataset.py`）：220 张
  - 上海与交大校园/周边专题子集（`add_shanghai_sjtu_dataset.py`）：426 张（交大校园 41 / 上海高校 46 / 交大周边 76 / 上海街道 54 / 上海地标与地铁 209）
- **防泄漏校验**：全局 MD5 / SHA-256 精确去重 + 64-bit dHash 感知去重，训练集与验证集跨集合重复图为 **0 张**。
- **数据集切分**：
  - 单标签图文对：`data/train_pairs.jsonl`（733 条，80.0%）/ `data/val_pairs.jsonl`（183 条，20.0%）
  - 多标签图文对：`data/train_multilabel.jsonl` / `data/val_multilabel.jsonl`

| 几何类别 | 总图片数 | 训练集 | 验证集 | 上海与交大专题新增 | 平均分辨率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `grid`（网格立面） | 234 | 187 | 47 | 109 | 913 × 824 |
| `circle`（圆环/穹顶/拱券） | 226 | 181 | 45 | 101 | 933 × 811 |
| `symmetry`（中轴对称） | 225 | 180 | 45 | 105 | 953 × 774 |
| `perspective`（纵深透视） | 231 | 185 | 46 | 111 | 953 × 774 |
| **合计** | **916** | **733** | **183** | **426** | **938 × 796** |

### 2.2 文学典籍与汉字谜题知识库

- **分场景文学知识库**（`data/kb/`，合计 **220 条**，支持 Chinese-CLIP 向量缓存 `.embeddings_cache` 与流派过滤）：
  - `lit_grid.json`（46 条）、`lit_circle.json`（46 条）、`lit_symmetry.json`（46 条）、`lit_perspective.json`（46 条）、`lit_cross_scene.json`（36 条）
  - 兼容总库：`data/literature_kb.json`（36 条）
- **建筑象形字谜库**：`data/glyph_riddles.json`（67 个核心建筑象形汉字的偏旁组字与加减笔画谜面）
- **建筑象形十字成语库**：`data/glyph_idioms.json`（50 组可精确交叉的四字成语对）
- **定向越野路线配置**：`data/campaigns/sjtu_geometry_hunt.json`（《寻迹交大 · 几何诗境》4 站 + Shell Meta）与 `data/campaigns/puzzlecat_city_hunt.json`（《城隅解谜猫 · 纯逻辑建筑巡礼》4 站 + Shell Meta）

---

## 3. 视觉模型栈与 LoRA 微调训练

### 3.1 四大预训练视觉基座（`src/vision_models.py`）

| 模型组件 | HuggingFace 模型 ID | 核心职责 | 工程特性 |
| :--- | :--- | :--- | :--- |
| **Chinese-CLIP** | `OFA-Sys/chinese-clip-vit-base-patch16` | 建筑几何四分类路由、多标签检测、图文文学检索 | 支持挂载自训练 PEFT LoRA 适配器；文本上下文上限 52 tokens |
| **Depth Anything V2** | `depth-anything/Depth-Anything-V2-Small-hf` | 单目相对深度估计 | 用于对称检测时屏蔽顶部天空/云层、景深分层密码、空间频偏计算 |
| **M-LSD** | `lllyasviel/Annotators` | 建筑结构直线骨架检测 | 支撑象形字轮廓匹配、描图纸局部线框提取；无权重时自动回退 OpenCV LSD |
| **DINOv2** | `facebook/dinov2-small` | 细粒度建筑纹理与结构特征 | 辅助视觉结构分析与特征扩展 |

> 所有模型均支持 `--low-memory` 按需加载与推理后显存/内存释放（`release_model`），以及 `--geometry-only` 纯 OpenCV 离线极速运行（兼容 `cuda` / Apple Silicon `mps` / `cpu`）。

### 3.2 Chinese-CLIP LoRA 训练体系（`src/train_chinese_clip_lora.py` & `train.sh`）

- **一键启动脚本**：`./train.sh [--check|--smoke] [--epochs N] [--batch-size N] [--device auto|mps|cuda|cpu]`，训练前自动校验图文完整性与防数据泄漏。
- **历史 v1 基线训练实验对比**（以下记录基于扩充上海专题前的 **v1 数据集：392 训练 / 98 验证，共 490 图**，10 轮，`seed=42`，`max_text_length=52`；当前 916 图 v2 数据集统计见 `data/dataset_summary.txt`，新权重评估待在独立现场集上刷新）：

| 训练版本（`checkpoints/cn_clip_geo_lora/`） | 训练目标与核心配置 | LoRA 规格 | `val_loss`（注 1） | 类别检索 `val_cat_top1` | 分类 / 多标签核心指标（注 2） |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`run-20261209-183329-BpfQ0N`** | 纯图文对比学习（InfoNCE），`bs=4, grad_acc=2, lr=5e-5` | `r=8, alpha=16` | 0.4427 | 91.84% | `val_i2t_top1 = 26.53%` |
| **`run-v2-cls`** | 对比学习 + 分类联合损失（`cls_loss_weight=0.65`），`bs=16, grad_acc=2, lr=1.5e-4` | `r=16, alpha=32` | 1.8105 | 88.78% | 训练期验证集 `val_cls_acc = 90.82%` |
| **`run-v3-multilabel`** | 基于 `run-v2-cls` 生成的多标签集联合训练（`multilabel=true, margin=0.24`），支撑「一图双关」 | `r=16, alpha=32` | 1.1875 | 90.82%（单轮峰值 93.88%） | `val_cls_acc = 81.63%`，`val_ml_f1 = 74.19%`，`val_i2t_top1 = 29.59%` |

> 注 1：纯 InfoNCE 损失与含分类项/多标签项的联合损失目标函数不同，表格中的 `val_loss` **不可跨行直接比较**。
> 注 2：`run-v2-cls` 在 §3.2 记录的 `90.82%` 为训练循环内按单图分类头/提示评估的最优轮次指标，§3.3 的 `86.73%` 为 `src/eval_lora.py` 使用完整推理提示词集合（`PROMPTS`）在同批 98 张 v1 验证集上的独立评测口径。

### 3.3 零样本 vs LoRA 评估提升（v1 98 图验证集，`src/eval_lora.py` → `outputs/eval_lora_report.json`）

在 v1 98 张验证集图片上对比原始 `OFA-Sys/chinese-clip-vit-base-patch16` 与 `run-v2-cls` 适配器（样本量约每类 24–25 张，扩充至 916 图后的新训练/验证切分与旧权重存在潜在样本重叠，后续评估需重新在 916 图上重训并结合现场实拍测试集验收）：

| 评估维度 | 零样本 Zero-Shot | 微调后 LoRA (`run-v2-cls`) | 提升幅度 |
| :--- | :---: | :---: | :---: |
| **总体四分类准确率 (`cls_accuracy`)** | 61.22% | **86.73%** | **+25.51%** |
| `grid`（网格立面，25 张） | 52.00% | **96.00%** | +44.00% |
| `circle`（圆环/穹顶，25 张） | 40.00% | **72.00%** | +32.00% |
| `perspective`（纵深透视，24 张） | 62.50% | **87.50%** | +25.00% |
| `symmetry`（中轴对称，24 张） | 91.67% | **91.67%** | 持平 |
| **图文类别 Top-1 (`i2t_category_top1`)** | 73.47% | **88.78%** | **+15.31%** |

---

## 4. 全部 41 种出题方式全景（6 大体系）

所有密码插件均继承 `CipherPlugin`（`src/ciphers/base.py`）并统一注册于 `src/ciphers/registry.py`（总计 **41 种**）。

### 体系零：PuzzleCat 解谜工坊（Puzzle Hunt · 8 种 · **零 CV 计数误差 · 纯逻辑 & 视觉字谜 & 双人协作**）
> 借鉴经典 Puzzle Hunt（PuzzleCat / P&KU）与《Keep Talking and Nobody Explodes》设计哲学，彻底杜绝机器数窗格导致的识别歧义：所有实景照片线索均为清晰 SVG 测绘覆层、100% 数学唯一解纯逻辑推演、汉字典籍视觉字谜或双人信息隔离接力。

1. **`facade_star_battle`（实景立面星战 · 5×5 Nikoli Star Battle）**：在建筑立面划分 5 个不规则采光色区，内置 8 套经回溯验证 100% 唯一解的 5×5 盘面；每行/每列/每色区放恰 1 颗互不相邻（含斜角）的星灯，从顶层到底层连读提取五言诗句。
2. **`facade_nonogram`（实景灯火数织 · 5×5 Nikoli Nonogram）**：内置 8 套 100% 唯一解的 5×5 像素古字数织；按行列数字点亮灯窗显影古字，再结合二段诗意合字线索推出最终单字。
3. **`arch_isis_extract`（建筑 ISIS 四步提取）**：经典 Identify → Sort → Index → Solve 四步机制；照片上叠加 4 枚由左至右排列的建筑测绘徽记（各带 1~4 颗清晰圆点），先解 4 道成语微谜，再按徽记顺序排列并按圆点数抠字拼出四字暗语。
4. **`arch_logic_zebra`（建筑档案逻辑网格 · 4×4 爱因斯坦斑马谜题）**：内置 6 套经 `solve_zebra_4x4` 验证 100% 唯一解的 4×4 建筑测绘档案推理矩阵（楼层 × 材质 × 朝向 × 徽记字），互动三态消元工作台辅助推演，按最终楼层顺序提取四字暗语。
5. **`facade_slitherlink`（实景立面数回 · 4×4 Nikoli Slitherlink）**：内置 6 套经 `solve_slitherlink_4x4` 验证 100% 唯一单闭环的数回谜题；点击外立面格线连成不交叉、不分叉的闭合光环，浏览器端实时 BFS 闭环检测与射线法高亮环内 4 枚汉字提取暗语。
6. **`hanzi_dropquote`（建筑立面落字诗 · 5×2 Column Dropquote）**：6 套古典名句对仗落字矩阵；每列上方给出打乱的 2 枚候选汉字，垂直落入下方两行窗格还原工整诗句，再按 4 处金色槽位（`①②③④`）提取四字成语。
7. **`photo_aha_rebus`（视觉双关拆字画谜 · 4-Frame SVG Rebus）**：6 套零外链内联 SVG 中文视觉构字谜题，涵盖左右合字、上下叠字、外框包围、去部首减字、三叠构形等 5 种构形机关，逐格拆解拼出四字成语。
8. **`asymmetric_coop`（双人非对称协作 · 盲导星廊）**：专为组队打造的双人信息物理隔离接力模式（6 套经 `solve_coop_maze_5x5` 验证 100% 唯一通道的 5×5 建筑生成树迷宫，每套配 2 张干扰蓝图）；自动生成独立的 `role_a`（观测员：实景地标 + 5×5 汉字盘，不含任何迷宫墙体）与 `role_b`（档案员：三张迷宫蓝图与星标中继点，不含实景照片与汉字）两份零外链 HTML 卡片，支持一键复制队友 B 链接手机分屏协作。

### 体系一：全维实景综合档案（Grand Synthesis · 4 种 · **跨学科多特征互锁**）
> 同步调用 `src/multifeature_extractor.py` 从同一张照片提取 5 维实景特征，与跨学科符号体系**三重互锁**。无滑块试错、无选择题，任一几何维度读错均无法还原真密语，附可折叠纯参考图鉴与侦探草稿纸。

1. **`greek_polybius_manuscript`（亚历山大失落手稿）**：`窗格行+列`（波利比奥斯 5×5 方阵左移）+ `对称破缺翼`（左翼阴 ☽ 触发古希腊牛耕式 Β/Δ 行倒读）+ `透视九宫`（25 字母表逆退 $K$），密文为古希腊数字对（`Α–Ε`）。
2. **`alchemy_pigpen_astrolabe`（中世纪炼金星盘暗码）**：`主倾角四元素相位`（🜂火0°/🜁风90°/🜄水180°/🜃土270° 烘焙进猪圈 SVG 路径）+ `对称阴阳`（Atbash `A↔Z` 镜像）+ `象形字笔画数`（最终退位）。
3. **`periodic_morse_telegraph`（元素周期表与光频密电）**：`SVG 摩斯点划灯组` + `对称阴阳顺逆` + `空间频偏 Δ = 消失点九宫 + 景深层数 + 窗格行数`，减 Δ 还原真实 IUPAC 原子序数并拼合化学元素符号成词。
4. **`oriental_bagua_architecture`（东方营造星宿罗盘）**：`象形笔画 + 窗格行数`（天干行移 `dr`）+ `主轴钟点 + 消失点八方罗盘`（地支列移 `dc`）+ `对称阴阳顺逆`，由 4 枚朱砂干支 SVG 印章在 6×6 星宿矩阵中破译四字建筑/人文成语。

### 体系二：实景画布互动玩法（Photo-Native · 3 种）
> 直接把高清建筑照片本身作为交互式解谜画布。

5. **`tracing_overlay`（建筑描图纸叠印）**：提取实景局部 28%–38% M-LSD 建筑线框，随机施加平移 + 旋转 + 缩放 + 50% 概率水平镜像翻转；无距离提示，需在原图严丝合缝对齐（位置 < 3%、角度 < 6°、缩放 < 8%、镜像一致）。
6. **`witness_trace`（《见证者》建筑轮廓寻路）**：在真实建筑窗棂/立柱 4×5 或 5×5 交点网格上叠加必经星标、**金/青双色区域分隔**与障碍断口，回溯求解器严格保证可解。
7. **`gorogoa_slices`（《画中世界》实景切片拼字）**：从照片裁切构成隐藏汉字的 3–4 块实景笔画切片并混入 1 块同楼干扰片，随机旋转后需在叠影画框中剔除干扰、叠出本字并结合诗句合字。

### 体系三：经典几何密码（Classic · 14 种，按 5 种单几何模式归类）

| 模式 | 密码插件（`name`） | 核心机制 |
| :--- | :--- | :--- |
| **`grid`** (3) | `book_cipher`、`grid_walk`、`binary_grid` | 异常亮窗坐标查文学方阵 / 亮窗起点棋盘走步 / 窗格明暗二进制转十进制或 A1Z26 |
| **`circle`** (3) | `caesar_wheel`、`clock_dial`、`rail_fence` | 指针角或辐条数驱动凯撒转盘 / 12 刻度表盘跳格解码 / 圆环栅栏密码 |
| **`symmetry`** (3) | `mirror_zone`、`mirror_text`、`atbash` | 破缺象限 2×3 六宫格口令 / 镜轴两侧水平镜像反转 / Atbash 首尾镜像 |
| **`perspective`** (2) | `vp_crosshair`、`converging_ray` | 消失点 3×3 九宫格瞄准 / 纵深梯形射线自外向内读字 |
| **`glyph`** (3) | `radical_combine`、`idiom_crossword`、`stroke_transform` | 建筑象形字偏旁组字 / 十字成语交叉填字 / 加减笔画变字谜 |

### 体系四：高阶侦探与视觉光学密码（Mastermind & Cryptic Visual · 11 种）
> 依托纯数学矢量笔画字体 `src/ciphers/vector_glyphs.py`（杜绝 HTML 明文 `<text>` 穿帮）与光学/密码学机关：

- **零选项视觉显影主力**：`mirror_xor_reveal`（60 条对称干扰线中轴消影）、`anamorphic_vp`（消失点 5.5 倍透视拉伸还原）、`polar_semaphore`（双环 13 等分极坐标星盘符文）、`cardan_grille`（建筑光栅唯一旋转角镂空）、`depth_strata`（3D 景深三层光学对焦环）、`vigenere_deduction`（建筑象形字拼音密钥维吉尼亚推理）。
- **硬核视觉密码学**：`visual_crypto`（Naor-Shamir 2-out-of-2 雪花视觉密码）、`rgb_filter`（三原色正交光谱滤镜）、`scytale_wrap`（斯巴达多棱柱滚木密码棒）、`hidden_arch_code`（国际盲文/猪圈/旗语隐匿编码）、`mirror_logic_chain`（实景锚定真假话逻辑悖论）。

### 体系五：复合双几何连环（Dual-Geo · 1 种）
- **`dual_geo_chain`（一图双关）**：当多标签分类器检测到同一张建筑同时具备两种几何结构时触发，先由第一重几何提取密钥 $K_1$，再代入第二重几何机关完成二级解密。

### 难度与安全防剧透机制
- **`normal` / `hard` / `mastermind`**：`hard` 模式通过 `src/ciphers/hard_mode.py` 为经典密码追加双层套娃加密；全系列卡片严格满足 **Zero-CDN（0 外部 `http://`/`https://` 依赖）**。练习/离线题卡内置纯 JS SHA-256（`verify_hash`）便于脱离服务演示，而正式/定向赛题卡（`strip_solution=True`）不嵌入 `verify_hash`，全部通过服务端 `POST /api/verify` 核验。
- **比赛题卡去明文解答 & 服务端提示托管**：定向闯关题卡默认启用 `strip_solution=True`，HTML 内不嵌入明文解题步骤、完整文学原句与校验哈希，须通过 `/api/verify` 验真后动态拉取；提示阶数与终极关提示由 `POST /api/campaigns/session/{session_id}/hint` 服务端按阶递进下发并单调计扣分。
- **静态资源与接口权限隔离**：`web_app.py` 通过 `SafeOutputsStaticFiles` 挂载 `/outputs`，仅放行白名单静态资源，拦截 `.json`/`.jsonl` 与 `.private`/证书目录并返回 `HTTP 403`；管理接口采用 Fail-Closed 令牌鉴权（`CITY_GEO_ADMIN_TOKEN` 或启动临时令牌），核心核验/加队/提示接口均受滑动窗口限流与失败锁定保护。

---

## 5. 双模式产品形态与运行入口

### 5.1 城市/校园定向越野模式（Campaign Mode · 双 Shell Meta 战役）
- **核心模块**：`src/campaign_manager.py` + 双战役剧本：
  1. `data/campaigns/sjtu_geometry_hunt.json`（**《寻迹交大 · 几何诗境》**）：4 站实景解谜（`facade_star_battle` / `arch_isis_extract` / `facade_nonogram` / `periodic_morse_telegraph`）→ 赢取 4 枚 Feeder 密匙（`集思广益 / 世外桃源 / 学以致用 / 远见卓识`）→ 黄金子午线 Shell Meta 提取第 `2, 4, 3, 1` 字 → **`思源致远`**。
  2. `data/campaigns/puzzlecat_city_hunt.json`（**《城隅解谜猫 · 纯逻辑建筑巡礼》**）：4 站纯逻辑与视觉字谜巡礼（`facade_slitherlink` / `arch_logic_zebra` / `hanzi_dropquote` / `photo_aha_rebus`）→ 赢取 4 枚 Feeder 密匙（`曲尽其妙 / 大相径庭 / 四通八达 / 探幽索隐`）→ 黄金子午线 Shell Meta 提取第 `1, 3, 2, 2` 字 → **`曲径通幽`**。
- **完整闭环**：组队建档 → 移动端 Canvas 自动压缩 + 现场拍照打卡（防作弊验真：拦截纯色/模糊/非匹配几何图，并基于 SHA-256 拦截跨站点重复上传同一张照片）→ 4 站实景解谜集齐 Feeder → 解锁 Shell Meta 终极关 → 计分扣时、排行榜、电子通关证书与 `/api/device/trigger` 外设联动。

### 5.2 单图自由出题工坊（Web Studio & CLI）
- **Web 服务**：`./run_web.sh`（启动 `web_app.py` FastAPI 服务 + `src/web/index.html` 单页交互界面，内置 `(image_sha256, effective_mode, full_diagnostic)` 视觉分析 LRU 缓存加速同图换题、前端 Canvas 自动压图、**PuzzleCat 解谜工坊** 与 **全维综合档案** 快捷预设、样例图快选与历史记录）。
- **命令行工具**：
  - `python puzzle.py generate <image> --cipher puzzle_hunt`（生成零误差 PuzzleCat 实景解谜卡）
  - `python puzzle.py generate <image> --cipher grand_synthesis`（生成全维综合密档 JSON + 零外链 HTML 卡片 + 2×2 几何诊断图）
  - `python puzzle.py --list-ciphers`（查看全部 41 种密码清单）
  - `python main.py --image <image> --out outputs/`（纯几何视觉分析与诊断图生成）
  - `./train.sh`（本地一键微调 Chinese-CLIP LoRA）与 `python -m src.eval_lora`（输出 4×4 混淆矩阵与错分样本诊断）

---

## 6. 自动化测试与质量保障

`tests/` 目录下覆盖视觉模型、几何分析器、模式仲裁器、象形字匹配、LoRA 加载与评估、全部 41 种密码（含 `test_puzzlehunt.py` 的 Star Battle / Nonogram / Zebra / Slitherlink / Co-op Maze 数学唯一解回溯校验、双人物理 A/B 隔离与零剧透/Zero-CDN 渲染校验）、`/outputs` 403 安全隔离、视觉分析 LRU 缓存命中、外设触发、跨站重复照片防作弊与双 Shell Meta 定向越野全流程：
- 核心密码与引擎测试：`test_puzzlehunt.py`、`test_grand_synthesis.py`、`test_photo_native_ciphers.py`、`test_ciphers.py`、`test_mastermind.py`、`test_cryptic_visual_ciphers.py`、`test_puzzle.py`。
- 端到端集成测试：`test_web_app.py`、`test_campaign.py`、`test_dual_geo.py`、`test_geometry.py`、`test_glyph.py`、`test_lora.py`、`test_mode_arbitrator.py`、`test_models.py`、`smoke_test.py`。
