> **归档说明（Archived 2026-12-09）**：本文件为项目早期「第一阶段合成图验收记录」，仅覆盖离线合成测试与 API 连通性验证，不代表后续 916 张真实摄影数据集与 LoRA 评估结果。最新项目状态请见 [README.md](../../README.md)、[docs/PROJECT_HANDBOOK.md](../PROJECT_HANDBOOK.md) 与 [data/dataset_summary.txt](../../data/dataset_summary.txt)。

# 第一阶段验收

实测机器：Apple M4 / ARM64 / 24 GB Mac；Python 3.11、PyTorch 2.15.0、torchvision 0.29.2、Transformers 4.57.3、PEFT 0.18.0。没有用真实街景图片训练或验收算法精度。

## 可离线复现

```sh
python -m py_compile main.py src/*.py tests/*.py
python -m unittest discover -s tests -v
python -m tests.smoke_test --out outputs/
```

15 项通过，其中几何和 CLI 8 项、LoRA 3 项、模型封装 4 项。几何-only 环境会跳过依赖 PyTorch/Transformers/PEFT 的测试。网格用内置 4×5 图得到唯一异常 `[2,3]`，另覆盖仅深度异常和空特征；钟盘夹角 90° 对应移位 3；透视交点误差在合成图上小于 6 px。设定阈值可查分析器顶部配置。

## 官方权重与设备

- Depth Anything V2 Small + DINOv2 Small：MPS 关闭 CPU fallback 时跑通 grid、symmetry 两条入口，归一化深度、DINO 热力图、JSON 与 1328×919 诊断 PNG 均输出。
- Chinese-CLIP：合成网格走内置提示词路由到 grid（首次 OpenCV LSD 回退记录含四类分数），定位 `[2,3]`；这不是现实街景识别精度。
- MLSD：`controlnet-aux 0.0.10` + 官方 Annotators 权重在 CPU 和 MPS 都返回 195 条线段（另一张合成立面）。完整 auto 在 MPS 中调用 MLSD、Chinese-CLIP、Depth Anything V2、DINOv2 四个官方权重，仍命中 4×5 网格的 `[2,3]`。测试故意使 MLSD 解码失败，确认走 OpenCV LSD。
- LoRA：用官方 Chinese-CLIP、8 张合成图和 8 条文本，在 MPS FP32 做 1 次优化更新（实际批次 8、累积配置 2、最后一批正常更新），保存约 3.4 MiB 的 adapter-only safetensors；同一 adapter 在 MPS 复跑 auto 和 CPU 标准 PEFT 回载通过，CPU 对照类分数最大改变量约 0.01283。此 adapter 是测试产物，未装入默认生产路径。

本轮拉取的官方快照：Depth `5426e4f`、DINOv2 `ed25f3a`、Chinese-CLIP `36e679e`、Annotators `982e7ed`。这些是本次实测记录，默认程序仍按 Hugging Face 的本地缓存/解析结果加载。

没有实测 Jetson Orin、NVIDIA CUDA、16 GB Mac 的长期训练峰值或实景泛化效果。当前结果仅证明软件流程、模型 API 和本机 MPS/CPU 运行。
