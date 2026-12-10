# City Geo Puzzle · 城市视觉几何引擎

面向城市定向解谜的视觉几何分析与出题系统：输入单张建筑或街景照片，提取原始像素坐标下的几何锚点（网格立面、对称轴、圆环/拱门、消失点透视），输出结构化 JSON、2×2 诊断图与交互式谜题卡，并内置 Web 工作台与 Chinese-CLIP LoRA 微调管线。

> 自动路由与几何检测结果均作为候选证据，不会修改或覆盖原图。

## 项目结构

```text
.
├── main.py                      # 视觉几何分析 CLI 入口（JSON + 2×2 诊断图）
├── puzzle.py                    # 命令行出题、玩法目录与答案校验（41 种玩法）
├── web_app.py                   # FastAPI Web 工作台（出题 / 解密 / 校园定向闯关）
├── run_web.sh                   # 一键启动 Web 工作台（自动探测虚拟环境，支持 --https）
├── train.sh                     # 一键 Chinese-CLIP LoRA 微调与数据完整性校验
├── add_eastern_dataset.py       # 东方建筑/校园街景增量抓取与分层合并脚本
├── add_shanghai_sjtu_dataset.py # 上海与高校/街道专题增量抓取、质检与合并脚本
├── LICENSE                      # 项目源码 MIT 许可协议
├── ATTRIBUTIONS.md              # 数据集图片来源与 Creative Commons 版权署名清单
├── src/                         # 共享编排管线、几何分析、密码引擎、模型封装与 Web 前端
├── data/                        # 916 张平衡数据集（train 733 / val 183）与典籍/字谜库
├── checkpoints/                 # 已筛选的 LoRA 权重（run-v2-cls / run-v3-multilabel）
├── deploy/                      # Jetson Orin Nano 部署、systemd 模板与同步脚本
├── openclaw_skill/              # OpenClaw 边缘代理 Skill 与外设联动桥接
├── docs/                        # 项目手册、Orin 部署指南与历史归档验收记录
└── tests/                       # 几何、密码、Web、安全加固、LoRA 与硬件桥接测试
```

## 快速开始（新设备 / 协作者）

建议 **Python 3.10 或 3.11**。克隆仓库后先建虚拟环境，安装匹配平台的 PyTorch / torchvision，再安装项目依赖：

```bash
git clone git@github.com:zhaoxuan586-arch/City-Geo-Puzzle.git
cd City-Geo-Puzzle

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Apple Silicon Mac / Linux CPU（CUDA 环境请替换为对应 PyTorch wheel）
python -m pip install 'torch>=2.6' torchvision
python -m pip install -r requirements.txt

# 可选：神经线框检测（MLSD）；未安装或检测失败会自动回退到 OpenCV LSD
python -m pip install controlnet-aux==0.0.10
```

> `run_web.sh` 与 `train.sh` 会自动探测项目内 `.venv/bin/python`、`$HOME/.venvs/city_geo_puzzle/bin/python` 或当前激活的 `VIRTUAL_ENV`，也可通过 `CITY_GEO_PYTHON=/绝对路径/bin/python` 显式指定。

- **设备选择**：默认按 `CUDA → MPS → CPU` 自动选择，也可用 `--device mps|cuda|cpu` 显式指定。CPU/MPS 使用 FP32；若遇到不支持的 MPS 算子，可在进程启动前设置 `PYTORCH_ENABLE_MPS_FALLBACK=1` 或切到 CPU。参见 [PyTorch MPS 指南](https://docs.pytorch.org/docs/stable/notes/mps.html)。
- **Jetson Orin Nano**：在目标机确认 JetPack/L4T 和 Python ABI，按 [NVIDIA 安装指南](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) 选 NVIDIA 对应的 PyTorch + torchvision wheel 或容器，装好后再装 `requirements.txt`。当前 Chinese-CLIP 官方权重使用 `.bin`，Transformers 安全加载要求 PyTorch 2.6+；8GB 设备部署建议使用 `--low-memory` 或 `--geometry-only`。
- **中国大陆模型下载**：运行前执行 `export HF_ENDPOINT=https://hf-mirror.com` 可使用镜像下载公开模型权重；缓存完成后可加 `--local-files-only` 离线运行。所有图片均在本机处理，不会上传。

如果只想跑基础几何与单元测试（不安装 PyTorch、不下载权重）：

```bash
python -m pip install -r requirements-geometry.txt
python -m unittest discover -s tests -v
python -m tests.smoke_test --out outputs
```

## 推理

```sh
python main.py --image ./building.jpg --mode auto --device mps --out outputs/
python main.py --image ./facade.jpg --mode grid --out outputs/
python main.py --image ./clock.jpg --mode circle --geometry-only --out outputs/
python main.py --image ./building.jpg --mode auto \
    --clip-lora checkpoints/cn_clip_geo_lora/ --out outputs/
```

完整运行下载并调用 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)、[DINOv2 Small](https://huggingface.co/facebook/dinov2-small)、可选 [MLSD](https://github.com/huggingface/controlnet_aux)，以及仅 auto 模式调用的 [Chinese-CLIP ViT-B/16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)。完整权重需要额外磁盘空间。CLI 在 `--geometry-only` 下仅支持 `grid`/`circle`/`perspective`（`symmetry` 严格依赖真实 DINOv2 patch，不做近似替代）；Web 工作台在 `--geometry-only` 演示模式下会显式标注 `backend="opencv_bilateral_fallback"` 提供降级对称演示。如果完整模式中辅助模型加载失败，也会在 JSON 标明；auto 路由失败请手选模式。Auto 的 softmax 分数只是在内置四类中文提示间的相对匹配度，不是校准后的置信度。

每次输出 `<图名>_analysis.json` 及 `<图名>_diagnostic.png`。标准输出是同一份 JSON，进度/报错走 stderr。视图按 EXIF 方向校正后统一使用左上原点、x 向右、y 向下。
- **grid**：行列边界按线段聚类，`anomalous_cells` 从 1 起算。亮度/相对深度是供人复核的证据，不自动断定亮灯或开窗。
- **symmetry**：在近似正对建筑的前提下做局部特征容错，返回 0–1 分数和最大显著区域。框坐标同时给原图像素和相对图幅的归一化值；单张图无法定出真实异常侧时不强猜。重透视、遮挡和明显偏离画面中心的建筑需要先裁正。
- **circle**：图像坐标从 12 点顺时针计角，按 12 扇区回绕量化 `sector = floor((angle_deg + 15) / 30) % 12`（359° 与 1° 均稳定归入 12 点扇区 `0`）；在 15°/45°/…/345° 扇区边界 ±4° 死区内标记 `status="boundary_ambiguous"`、`reliable=false`、`caesar_shift=null`，不硬取整。
- **perspective**：只给主导斜线的消失点；它可能在画面外，画上会指示方向，不把坐标夹到边缘。证据不足时返回空值，不伪造锚点。
- 几何阈值在 `src/geometry_analyzers.py` 文件顶部；Zero-shot 提示词与共享编排管线在 `src/pipeline.py`（`main.py` 保留兼容重导出）。

## Chinese-CLIP LoRA 微调与数据集

当前内置数据集共 **916 张**真实摄影图片（训练集 `data/train_pairs.jsonl` 733 条 / 验证集 `data/val_pairs.jsonl` 183 条，80/20 分层切分，跨集合零重复，完整统计见 `data/dataset_summary.txt`）：
- `grid`：234 张（训练 187 / 验证 47）
- `symmetry`：225 张（训练 180 / 验证 45）
- `circle`：226 张（训练 181 / 验证 45）
- `perspective`：231 张（训练 185 / 验证 46）

### 一键训练（`train.sh`）

```bash
# 仅核对数据路径、图片解码与跨集合零重复（不加载模型）
./train.sh --check

# 冒烟训练自检（最多 4 对图文跑 1 轮，验证环境与设备可用）
./train.sh --smoke

# 新设备首次训练（自动从 Hugging Face 下载 Chinese-CLIP 基座权重）
./train.sh --download-model

# 已缓存权重后直接离线训练（默认 12 轮、batch 16、梯度累积 1、lr 1e-4）
./train.sh

# 16GB 内存设备如遇显存压力，可切回 batch 8 × 梯度累积 2
./train.sh --batch-size 8 --grad-accum 2
```

默认启用 **QKVO rsLoRA（r=16, alpha=32）+ 几何增强 + EMA（0.99）+ WiSE-FT + Tip-Adapter 缓存**。每次正式训练生成独立的 `checkpoints/cn_clip_geo_lora/run-*/`（含 `training.log`、`training_curves.png` 与 `adapter/`），不会覆盖历史权重。

## 常用命令行速查

除自带环境探测的 `./run_web.sh` 与 `./train.sh` 外，运行 `python ...` 命令前先进入仓库根目录并激活虚拟环境（如 `source .venv/bin/activate`）。

### 1. 启动本地 Web 工作台（网页出题 / 解密 / 校园定向闯关）

```bash
# 一键启动（默认自动加载最新 LoRA、监听 0.0.0.0:8000，并打印本机与局域网手机访问地址）
./run_web.sh

# 启用局域网 HTTPS（自动在 .private/certs/ 生成自签名证书，解锁手机端 GPS 定位与剪贴板）
./run_web.sh --https

# 指定端口或设备；8GB Jetson Orin Nano 部署时开启低显存卸载
./run_web.sh --port 8080 --device mps
./run_web.sh --low-memory

# 禁用 LoRA（零样本 Base）/ 仅读本地缓存 / 纯 OpenCV 离线几何模式
./run_web.sh --clip-lora none --local-files-only
./run_web.sh --geometry-only
```

启动后本机访问 `http://127.0.0.1:8000`（启用 `--https` 时为 `https://...`），同 Wi-Fi 手机端访问终端打印的局域网 IP 地址。

### 2. 命令行出题、查看玩法与校验答案（`puzzle.py`）

```bash
# 查看全部已注册玩法目录（41 种）
python puzzle.py --list-ciphers

# 零识别误差 PuzzleCat 解谜工坊（5×5 星战 / 灯火数织 / 建筑 ISIS 提取）
python puzzle.py generate --image data/images/grid/grid_001.jpg --cipher puzzle_hunt

# 全自动智能出题（输出 *_puzzle.json、2×2 诊断图、象形叠字图与独立交互 HTML 谜题卡）
python puzzle.py generate --image data/images/circle/circle_001.jpg --device mps --local-files-only

# 指定模式、玩法、难度（normal / hard / mastermind）与自定义答案
python puzzle.py generate \
  --image data/images/grid/grid_001.jpg \
  --mode grid --cipher grid_walk --difficulty hard \
  --secret SIYUAN --full-diagnostic \
  --clip-lora checkpoints/cn_clip_geo_lora/run-v2-cls/adapter

# 离线纯 OpenCV 几何出题 & 校验玩家答案
python puzzle.py generate --image data/images/grid/grid_001.jpg --mode grid --geometry-only
python puzzle.py verify --puzzle outputs/puzzles/grid_001_puzzle.json --answer "SIYUAN"
```

### 3. 准确率评测、知识库校验与自动化测试

```bash
# 对比零样本 Base 与指定 LoRA 权重在验证集上的准确率、4×4 混淆矩阵与错分样本诊断
python -m src.eval_lora \
  --clip-lora checkpoints/cn_clip_geo_lora/run-v2-cls/adapter \
  --device mps --local-files-only

# 审计文学典籍库（data/kb/*.json）与象形字谜库（data/glyph_riddles.json）
python -m src.validate_kb

# 增量扩充数据集并执行去重与 80/20 分层合并
python add_shanghai_sjtu_dataset.py --merge-only

# 运行全部单元测试与端到端视觉几何冒烟测试
python -m unittest discover -s tests -p "test_*.py" -v
python -m tests.smoke_test --out outputs
```

### 4. Web 安全、防作弊、缓存与移动端说明

- **正式计分、强制地理围栏与私有赛题目录**：定向模式区分 `official`（正式计分，禁止内置样图、宽容模式与手动指定玩法）与 `practice`（课堂演示）双赛道独立计榜；设置 `CITY_GEO_ENFORCE_GEOFENCE=1`（或单站 `enforce_geofence: true`）可在正式模式强制拦截缺定位或超围栏打卡；正式赛事可通过 `CITY_GEO_CAMPAIGNS_DIR=/私有路径` 加载仓库外赛题，避免密匙暴露在公开仓库。
- **正式题卡纯服务端验真与提示托管**：定向闯关及正式题卡默认启用 `strip_solution=True`，HTML 源码不内嵌明文解题步骤、完整诗句或 `verify_hash`，答案全部提交 `POST /api/verify` 由服务端核验（练习/离线题卡保留本地 SHA-256 校验，适合课堂演示而非对抗穷举）；提示由 `POST /api/campaigns/session/{session_id}/hint` 服务端按阶下发并单调计扣分。
- **接口鉴权、输入边界与限流锁定**：管理接口默认 Fail-Closed——未设置 `CITY_GEO_ADMIN_TOKEN` 时自动生成启动临时令牌并打印到终端（仅显式设 `CITY_GEO_ALLOW_LOCALHOST_ADMIN=1` 且无代理头时允许本机免令牌）；`/api/verify`、`join`、`hint`、`solve` 均已启用字段长度上限与滑动窗口限流/连续失败锁定（HTTP 429 + `Retry-After`）；`/outputs` 白名单拦截 `.json`/`.jsonl` 及 `.private`/证书目录并返回 `HTTP 403`。
- **视觉打卡验真与防重复作弊**：`verify_checkin_geometry()` 自动拦截空白与纯随机噪点图，启用 CLIP 时以 CLIP 分类匹配为主判据（阈值默认 `0.38`，下限 `0.35`）；`CampaignManager.checkin_stage()` 基于 SHA-256 拦截跨站点重复照片，并采用“短锁校验 → 无锁推理 → 短锁提交”三段式防阻塞。
- **视觉分析 LRU 缓存与移动端压图**：按 `(image_sha256, effective_mode, full_diagnostic)` 缓存视觉分析结果（上限 24 条），前端上传前自动 Canvas 压缩超宽（> 1600px）或超大（> 1.5 MB）照片。

## 协作开发规范

1. **分支与提交流程**：建议从 `main` 切出功能分支（`git checkout -b feat/your-feature`），自测通过后再提 PR 或合并回 `main`。
2. **提交前自检**：改动代码后运行 `python -m unittest discover -s tests -p "test_*.py" -v`；改动 `data/` 后运行 `./train.sh --check` 确认跨集合零重复。
3. **版本跟踪边界**：`.venv/`、`outputs/`、`.private/`、`*.bak`、本地状态文件及临时训练输出 `checkpoints/cn_clip_geo_lora/run-*` 均已加入 `.gitignore`；仅在验证集指标有明确提升时，再将精选权重纳入仓库跟踪。

## 许可协议与版权署名

- **项目源码**：采用 [MIT License](LICENSE)。
- **数据集图片**：`data/images/` 共 916 张建筑照片，其中 646 张已逐张记录 Wikimedia Commons 原始链接与许可协议（CC BY / CC BY-SA / CC0 / Public Domain），其余 270 张为早期基础样本（未记录单张 URL），完整清单与说明见 [ATTRIBUTIONS.md](ATTRIBUTIONS.md)。

## 文档与验收记录

- 项目全貌手册：[docs/PROJECT_HANDBOOK.md](docs/PROJECT_HANDBOOK.md)
- 数据集统计报告（脚本生成）：[data/dataset_summary.txt](data/dataset_summary.txt)
- Jetson Orin Nano + OpenClaw 部署指南：[docs/ORIN_OPENCLAW_QUICKSTART.md](docs/ORIN_OPENCLAW_QUICKSTART.md)
- 历史归档：第一阶段合成图验收记录：[docs/archive/validation_phase1.md](docs/archive/validation_phase1.md)
