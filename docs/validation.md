# 验收记录索引

早期第一阶段（合成图与 API 连通性）验收记录已归档至：[docs/archive/validation_phase1.md](archive/validation_phase1.md)（归档日期：2026-12-09）。

当前项目的数据集规模、LoRA 评估口径与自动化测试说明，请统一参考：
- 数据集统计脚本输出：[data/dataset_summary.txt](../data/dataset_summary.txt)
- 项目全貌手册：[docs/PROJECT_HANDBOOK.md](PROJECT_HANDBOOK.md)
- CI 自动化自检配置：[`.github/workflows/ci.yml`](../.github/workflows/ci.yml)

## 真实照片纯 OpenCV 路径基线复测（2026-12-10）

针对外部评审指出的“纯 OpenCV 路径（`--geometry-only`）在真实街景照片上的稳定性与耗时问题”，本轮在内置数据集真实图片上完成了优化前后对比实测：

- **圆环分析耗时与无指针误报（`analyze_circle_angle`）**：
  - 将内部检测上限 `CircleConfig.max_detection_side` 从 `850` 下调至 `480`，并新增圆盘内边缘杂乱度门槛（`max_interior_edge_density = 0.12`）及提高辐条置信度阈值（`min_spoke_confidence = 0.62`）。
  - 典型误报样本 `data/images/circle/circle_cn_019.jpg`（园林月洞门，无真实指针）：单图耗时从 **3.90 s** 降至 **0.41 s**（约 9.5× 加速），且不再输出虚假指针角或移位（返回 `reliable: false`, `status: cluttered_interior`）；8 张真实圆环样图合计耗时 **1.88 s**，放行比例从 `7/8` 降至 `2/8`（仅 `circle_002.jpg` 与 `circle_003.jpg` 两张具有清晰放射状穹顶肋条的样本通过 `ok_spokes`，已人工目视复核）。
- **透视消失点尺度稳定性（`analyze_perspective`）**：
  - 20 张真实 `perspective` 照片中 `13/20` 判为 `reliable: true`；缩放到 80% 后 **`13/13` 仍保持可靠**，归一化消失点坐标偏移中位数仅 **0.00356（约画幅 0.36%）**，是当前纯 OpenCV 路径下尺度最稳定的几何特征。
- **网格尺度一致性与局限说明（`analyze_grid` + `detect_opencv_lines`）**：
  - 在 `detect_opencv_lines()` 中将大图统一归一化至长边 `640 px` 再运行 LSD，并收紧 `GridConfig` 离群阈值（`luma_deviation: 0.20`, `mad_multiplier: 3.5`）。
  - 20 张真实 `grid` 照片缩放到 80% 后的行列精确一致率从 **0/19** 提升至 **5/19**，但仍受街景纹理与抗锯齿影响。**结论**：纯 OpenCV 路径下 `grid` 的整数行列数与异常格坐标在开放街景中不具备 100% 尺度不变性，应定位于“视觉辅助证据”而非精确密码学密钥；涉及唯一解的赛题已统一使用逻辑求解器驱动的 PuzzleCat 玩法。
- **运行期唯一解自检加固**：已将 `src/ciphers/` 中全部 11 处运行期 `assert` 替换为显式 `RuntimeError`，确保 `python -O` 模式下仍强制执行唯一解与编解码往返校验。
