# City Geo Puzzle · 城市视觉几何引擎

第一阶段：单张建筑/街景照片 → 原始像素坐标下的几何锚点、结构化 JSON 和 2×2 诊断图。不生成或求解谜题，也不覆盖源图。自动路由和几何结果是候选证据，不能把任意街景都当作有密码。

## 本机 Mac：从这里开始

**当前使用的项目目录：「文稿 → city_geo_puzzle」（`~/Documents/city_geo_puzzle`）。** 源码、文档和生成结果都在这里。先看结果可以双击「先看这里 - 几何诊断示例.png」，或打开 `outputs/full_mps/synthetic_grid_diagnostic.png`。`data/sample_train_pairs.jsonl` 是训练格式示例，不是可视化入口或应用程序。

Python 环境独立放在 `~/.venvs/city_geo_puzzle`，不是另一份源码，也不在 iCloud 文稿里。本机已安装好，直接从项目目录运行：

```sh
cd "$HOME/Documents/city_geo_puzzle"
source "$HOME/.venvs/city_geo_puzzle/bin/activate"
python main.py --image outputs/synthetic_grid.png --mode auto --device mps --local-files-only --out outputs/mps/
```

## 安装（仅新电脑或需要重建环境时）

建议 Python 3.10 或 3.11。先建虚拟环境，先装与平台匹配的 PyTorch/torchvision，再装项目依赖。

```sh
cd ~/Documents/city_geo_puzzle  # 其他电脑换成仓库目录
python3.11 -m venv "$HOME/.venvs/city_geo_puzzle"
source "$HOME/.venvs/city_geo_puzzle/bin/activate"
python -m pip install --upgrade pip
# Apple Silicon Mac；Linux 请看下面的说明。
python -m pip install 'torch>=2.6' torchvision
python -m pip install -r requirements.txt
# 可选：神经线框；不安装或检测失败会回退到 OpenCV LSD。
python -m pip install -r requirements.txt controlnet-aux==0.0.10
```

- 设备自动按 CUDA → MPS → CPU 选择，也可使用 `--device mps` 等显式指定。CPU/MPS 使用 FP32，不使用 CUDA 专属量化库。遇到确有不支持的 MPS 算子，可在进程启动前设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，或显式切到 CPU。参见 [PyTorch MPS 指南](https://docs.pytorch.org/docs/stable/notes/mps.html)。
- **Jetson Orin Nano**：在目标机确认 JetPack/L4T 和 Python ABI，按 [NVIDIA 安装指南](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) 选 NVIDIA 对应的 PyTorch + torchvision wheel 或容器。CUDA 构建装好后再装项目依赖，不要用普通 PyPI wheel 覆盖它。当前 Chinese-CLIP 官方检查点使用 `.bin`，Transformers 的安全加载要求 PyTorch 2.6+；不要绕过这一限制。若现装 JetPack 没有合适构建，先用 `--geometry-only` 或更新匹配环境。运行前检查 `torch.cuda.is_available()`。本项目用单图、逐模型释放来降低峰值内存，不宣称在尚未实测的 8 GB Jetson 上达到某个时延或内存预算。
- **中国大陆模型下载**：在运行 Python 前执行 `export HF_ENDPOINT=https://hf-mirror.com` 可选用第三方镜像。默认走官方源；镜像只用于公开权重，不要把私人 token 或照片交给镜像。权重缓存好后可用 `--local-files-only`。推理与训练在本机读图，不把图片上传给 Hugging Face。

如果只想跑基础几何和测试，不用装 torch 或下载权重：

```sh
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

完整运行下载并调用 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)、[DINOv2 Small](https://huggingface.co/facebook/dinov2-small)、可选 [MLSD](https://github.com/huggingface/controlnet_aux)，以及仅 auto 模式调用的 [Chinese-CLIP ViT-B/16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)。完整权重需要额外磁盘空间。设 `--geometry-only` 时只支持 grid/circle/perspective，深度和 DINOv2 面板会明确标注不可用；如果完整模式中辅助模型加载失败，也会在 JSON 标明。symmetry 模式需要真实的 DINOv2 patch，不用其它方法冒充；auto 路由失败请手选模式。Auto 的 softmax 分数只是在内置四类中文提示间的相对匹配度，不是校准后的置信度。

每次输出 `<图名>_analysis.json` 及 `<图名>_diagnostic.png`。标准输出是同一份 JSON，进度/报错走 stderr。视图按 EXIF 方向校正后统一使用左上原点、x 向右、y 向下。
- **grid**：行列边界按线段聚类，`anomalous_cells` 从 1 起算。亮度/相对深度是供人复核的证据，不自动断定亮灯或开窗。
- **symmetry**：在近似正对建筑的前提下做局部特征容错，返回 0–1 分数和最大显著区域。框坐标同时给原图像素和相对图幅的归一化值；单张图无法定出真实异常侧时不强猜。重透视、遮挡和明显偏离画面中心的建筑需要先裁正。
- **circle**：图像坐标从 12 点顺时针计角，shift = `round(angle_deg / 30) % 26`。这条指定公式对一圈只产生 0–12，不是均匀覆盖 26 个移位；没有可靠指针时不给移位。
- **perspective**：只给主导斜线的消失点；它可能在画面外，画上会指示方向，不把坐标夹到边缘。证据不足时返回空值，不伪造锚点。
- 几何阈值在 `src/geometry_analyzers.py` 文件顶部；Zero-shot 提示词在 `main.py`。

## Chinese-CLIP LoRA

### 一条命令训练（已放好数据的本机 Mac）

在任何终端位置执行，不用先进入目录或手动激活环境：

```sh
~/Documents/city_geo_puzzle/train.sh
```

默认使用本机已缓存的 Chinese-CLIP、自动选设备、本机走 MPS、训练 3 轮。实际每批 4 张图，梯度累积 2，适合内存较紧的 Mac。脚本会先核对 `data/train_pairs.jsonl` 和 `data/val_pairs.jsonl` 的路径、图片解码与跨集合的字节级重复；只用训练集更新权重，验证集不会被用于训练，也不自动计算准确率。相近但字节不同的照片仍需另外检查。

- `./train.sh --check`：只核对数据和分组，不加载模型。
- `./train.sh --smoke`：用至多 4 对真实图文做一次训练更新，权重仅用于自检。
- `./train.sh --epochs 1`：用完整训练集先跑一轮。
- 新电脑没有缓存时，安装依赖后可用 `./train.sh --download-model` 下载官方公开权重；图片仍在本机处理。

每次正式训练生成独立的 `checkpoints/cn_clip_geo_lora/run-*/`，里面有 `training.log` 与 `adapter/`，不会覆盖以前的权重。推理时把该轮的 `adapter/` 路径传给 `main.py --clip-lora`。

### 手动调用底层训练脚本

如还没有训练清单，可复制 `data/sample_train_pairs.jsonl` 为 `data/train_pairs.jsonl` 并换成真实文件及文本。每行一个 JSON 对象；相对图片路径默认从 JSONL 所在文件夹起算。下面命令为本项目使用 `data/images/...` 路径的清单显式指定项目根目录；自建相对 JSONL 的清单则省略 `--image-root .`。样例路径故意是占位。

```sh
python -m src.train_chinese_clip_lora --check-data --image-root .
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.train_chinese_clip_lora \
    --image-root . --device mps --batch-size 8 --gradient-accumulation-steps 2
# 16 GB Mac 如有内存压力，先缩小实际批次，同时保留梯度累积。
python -m src.train_chinese_clip_lora --image-root . --device mps --batch-size 4 \
    --gradient-accumulation-steps 4
```

只训练注意力投影中的 LoRA 参数，采用双向对比损失。梯度累积不会增加单个微批次内的对比负样本数；至少要有两组可区分的图文对。输出目录 `checkpoints/cn_clip_geo_lora/` 保存 adapter config 和 safetensors；部署时配同一个 [Chinese-CLIP 基座](https://huggingface.co/docs/transformers/v4.57.3/model_doc/chinese_clip) 和处理器，以 [PEFT 标准方式](https://huggingface.co/docs/peft/main/en/guides/peft_model_config) 加载，不需要训练数据。

## 常用命令行速查

除自带环境探测的 `./run_web.sh` 与 `./train.sh` 外，运行 `python ...` 命令前先进入项目目录并激活虚拟环境：

```bash
cd ~/Documents/city_geo_puzzle
source ~/.venvs/city_geo_puzzle/bin/activate
```

### 1. 启动本地 Web 工作台（网页出题 / 解密 / 校园定向闯关）

```bash
# 一键启动（默认自动加载最新 LoRA、监听 0.0.0.0:8000，并打印本机与局域网手机访问地址）
./run_web.sh

# 指定端口或设备；8GB Jetson Orin Nano 部署时开启低显存卸载
./run_web.sh --port 8080 --device mps
./run_web.sh --low-memory

# 禁用 LoRA（零样本 Base）/ 仅读本地缓存 / 纯 OpenCV 离线几何模式
./run_web.sh --clip-lora none --local-files-only
./run_web.sh --geometry-only
```

也可直接调用 `python web_app.py`（支持相同参数）。启动后本机访问 `http://127.0.0.1:8000`，同 Wi-Fi 手机端访问终端打印的局域网 IP 地址。

### 2. 命令行出题、查看玩法与校验答案（`puzzle.py`）

```bash
# 查看全部已注册玩法目录（PuzzleCat 3 + 全维综合 4 + 实景画布 3 + 经典 14 + Mastermind 11 + 一图双关 1 = 36 种）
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
  --clip-lora checkpoints/cn_clip_geo_lora/run-20261209-182432-OM62xh/adapter

# 直接生成 Mastermind 烧脑级玩法
python puzzle.py generate --image data/images/perspective/perspective_001.jpg --difficulty mastermind

# 离线纯 OpenCV 几何出题
python puzzle.py generate --image data/images/grid/grid_001.jpg --mode grid --geometry-only

# 命令行校验玩家答案
python puzzle.py verify --puzzle outputs/puzzles/grid_001_puzzle.json --answer "SIYUAN"
```

### 3. 训练与准确率评测（Chinese-CLIP LoRA）

```bash
# 仅检查训练/验证集图片解码与跨集合零重复（不加载模型）
./train.sh --check

# 冒烟训练自检（最多 4 对图文跑 1 轮）
./train.sh --smoke

# 一键正式训练（默认 10 轮、batch=4、梯度累积=2、仅读本地缓存）
./train.sh

# 对比零样本 Base 与指定 LoRA 权重在验证集（data/val_pairs.jsonl）上的准确率、4×4 混淆矩阵与错分样本诊断
python -m src.eval_lora \
  --clip-lora checkpoints/cn_clip_geo_lora/run-v2-cls/adapter \
  --device mps --local-files-only
```

评测结果会在终端打印对比表格、4×4 混淆矩阵与 Top 错分样本明细，并将完整 JSON 报告写入 `outputs/eval_lora_report.json`（可用 `--out` 指定路径）。

### 4. 知识库校验、数据集扩充与自动化测试

```bash
# 审计文学典籍库（data/kb/*.json）与象形字谜库（data/glyph_riddles.json）
python -m src.validate_kb

# 增量抓取东方建筑/校园街景图片并做 80/20 分层合并与去重校验
python add_eastern_dataset.py --per-category 55
python add_eastern_dataset.py --merge-only

# 运行全部单元测试 / PuzzleCat 专项测试 / Web 接口与防作弊测试 / 端到端视觉几何冒烟测试
python -m unittest discover -s tests -p "test_*.py" -v
python -m unittest tests/test_puzzlehunt.py tests/test_web_app.py tests/test_campaign.py -v
python -m tests.smoke_test --out outputs
```

### 5. Web 安全、缓存与移动端优化说明

- **防剧透静态目录隔离**：`web_app.py` 的 `/outputs` 挂载采用 `SafeOutputsStaticFiles`，放行交互 `.html` 卡片与 `.png`/`.jpg` 诊断图，直接拦截所有 `.json`/`.jsonl`（含 `*_puzzle.json`、`sessions.json`、外设日志）并返回 `HTTP 403`。
- **定向打卡跨站防重复作弊**：`CampaignManager.checkin_stage()` 对打卡照片计算 SHA-256 摘要，严格模式下禁止跨站点重复上传同一张照片（演示宽容模式可放行）。
- **视觉分析 LRU 缓存**：`PuzzleWebService` 按 `(image_sha256, effective_mode, full_diagnostic)` 缓存视觉分析与诊断图结果（上限 24 条），同图「换一种玩法重出」免重复跑深度/线框/DINO 推理。
- **移动端上传压缩**：`src/web/index.html` 在上传前自动通过浏览器 Canvas 将超宽（> 1600px）或超大（> 1.5 MB）手机照片压缩为 JPEG，加速弱网打卡。

## 验收记录

见 [docs/validation.md](docs/validation.md)。
