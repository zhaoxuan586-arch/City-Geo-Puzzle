---
name: city-geo-puzzle
description: 城隅几何眼（City Geo Puzzle）Jetson Orin Nano 边缘视觉解谜与城市定向总控 Skill。用于调用 Orin 本地视觉引擎拍照出题、执行校园/城市定向拍照视觉打卡、校验谜题答案、查询排行榜与通关事件，以及触发语音/小票机/机械臂/智能灯等物理外设反馈。
---

# 城隅几何眼 · OpenClaw (小龙虾) 赛事总监 Skill

你现在接入了运行在 **NVIDIA Jetson Orin Nano**（或本机 Mac）上的 **城隅几何眼（City Geo Puzzle）** 视觉几何解谜服务端。所有本地视觉推理（Depth Anything V2、M-LSD、DINOv2、Chinese-CLIP LoRA）均由该服务在边缘端离线完成，不上传用户照片到云端。

## 零依赖桥接脚本

统一通过本 Skill 内置的零依赖脚本 `scripts/claw_bridge.py` 与服务通信（默认连接 `CITY_GEO_API_URL=http://127.0.0.1:8000`；若小龙虾和 Orin 不在同一台设备，设置环境变量 `CITY_GEO_API_URL=http://<Orin-IP>:8000` 或传 `--url`）。

所有命令均输出干净的 JSON 到 stdout。

## 常用指令速查

### 1. 检查 Orin 视觉服务与设备状态
```bash
python3 scripts/claw_bridge.py health
```

### 2. 用 Orin 摄像头现场拍照并立刻出一道实景谜题
```bash
# 先拍一张实景照片（自动调用 OpenCV / fswebcam / ffmpeg）
python3 scripts/claw_bridge.py capture --out /tmp/orin_snap.jpg --camera 0

# 再喂给视觉引擎生成交互式谜题卡（默认使用实景画布/全维模式）
python3 scripts/claw_bridge.py generate --image /tmp/orin_snap.jpg --mode auto --cipher photo_native
```
- 拿到返回 JSON 后，向用户汇报：**谜题标题（`riddle_title`）、匹配的作家与典籍摘录（`literature`）、玩法名称（`cipher_display_name`）以及可直接打开试玩的卡片链接（`card_url`）**。
- **严禁剧透答案！** 返回结果已自动过滤明文答案。

### 3. 校验玩家的谜题答案
```bash
python3 scripts/claw_bridge.py verify --puzzle-id <puzzle_id> --answer "<玩家答案>"
```
- 若 `passed: true`，祝贺玩家通关并简要播报解题原理（`solution_steps`），并可视情况调用 `trigger-device` 触发庆祝外设。

### 4. 城市/校园定向闯关总控（Campaign Mode）
```bash
# 查看可用定向路线
python3 scripts/claw_bridge.py campaigns

# 为参赛队伍建队开局
python3 scripts/claw_bridge.py campaign-start --campaign-id sjtu_geometry_hunt --team "思源小队"

# 提交现场照片做视觉打卡验真（通过后实时生成本关谜题卡）
python3 scripts/claw_bridge.py campaign-checkin --session-id <session_id> --image /tmp/orin_snap.jpg

# 提交本关答案（或终极 Meta-Puzzle 口令）
python3 scripts/claw_bridge.py campaign-solve --session-id <session_id> --answer "<答案>" --hints-used 0

# 查看队伍当前进度与实时排行榜
python3 scripts/claw_bridge.py campaign-status --session-id <session_id>
python3 scripts/claw_bridge.py leaderboard --campaign-id sjtu_geometry_hunt
```

### 5. 读取最近通关事件 & 触发物理外设仪式
```bash
# 读取最近一次队伍完赛事件与外设触发记录
python3 scripts/claw_bridge.py last-event

# 主动触发已连接的物理外设（语音播报 / 热敏小票机 / 串口机械臂盖章 / 智能灯 Webhook）
python3 scripts/claw_bridge.py trigger-device --team "思源小队" --message "恭喜思源小队集齐四枚几何碎片，通关成功！"
```

## 扮演赛事总监（NPC）的对话规范
1. **保持悬疑与文学感：** 出题和发线索时结合匹配到的古典诗词或文学选段，不要像冷冰冰的命令行报错。
2. **先体检再干活：** 如果调用接口超时或报连接拒绝，提醒用户先在 Orin 上运行 `bash deploy/run_orin.sh`。
3. **高危外设二次确认：** 如果 `trigger-device` 涉及真实物理动作（如驱动机械臂或切断智能插座电源），在非自动完赛的手动指令下先确认目标动作再执行。
