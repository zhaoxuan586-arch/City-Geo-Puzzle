# City Geo Puzzle · 城市视觉几何引擎

第一阶段：单张建筑/街景照片 → 原始像素坐标下的几何锚点、结构化 JSON 和 2×2 诊断图。不生成或求解谜题，也不覆盖源图。自动路由和几何结果是候选证据，不能把任意街景都当作有密码。

## 安装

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

赵轩的 Mac 已安装好一个可直接运行的环境，位于个人目录而非 iCloud 文稿。无需重新装依赖，可在项目目录执行：

```sh
source "$HOME/city_geo_puzzle/.venv/bin/activate"
python main.py --image outputs/synthetic_grid.png --mode auto --device mps --local-files-only --out outputs/mps/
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

复制 `data/sample_train_pairs.jsonl` 为 `data/train_pairs.jsonl` 并换成真实文件及文本。每行一个 JSON 对象；相对图片路径默认从 JSONL 所在文件夹起算。样例路径故意是占位。

```sh
python -m src.train_chinese_clip_lora --check-data
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m src.train_chinese_clip_lora \
    --device mps --batch-size 8 --gradient-accumulation-steps 2
# 16 GB Mac 如有内存压力，先缩小实际批次，同时保留梯度累积。
python -m src.train_chinese_clip_lora --device mps --batch-size 4 \
    --gradient-accumulation-steps 4
```

只训练注意力投影中的 LoRA 参数，采用双向对比损失。梯度累积不会增加单个微批次内的对比负样本数；至少要有两组可区分的图文对。输出目录 `checkpoints/cn_clip_geo_lora/` 保存 adapter config 和 safetensors；部署时配同一个 [Chinese-CLIP 基座](https://huggingface.co/docs/transformers/v4.57.3/model_doc/chinese_clip) 和处理器，以 [PEFT 标准方式](https://huggingface.co/docs/peft/main/en/guides/peft_model_config) 加载，不需要训练数据。

## 验收记录

见 [docs/validation.md](docs/validation.md)。
