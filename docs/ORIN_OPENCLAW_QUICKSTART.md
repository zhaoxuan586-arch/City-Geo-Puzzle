# 城隅几何眼 · Orin Nano + OpenClaw（小龙虾）即插即用接入指南

本指南覆盖从 Mac 一键同步到 NVIDIA Jetson Orin Nano、板端启动与体检、接入 OpenClaw Skill，以及切换外设（语音播报 / 热敏小票 / 串口机械臂 / Webhook）的完整流程。

## 架构速览

- **视觉推理与闯关服务（Orin Nano 本地）**：`web_app.py`（默认监听 `0.0.0.0:8000`，8GB 板端通过 `--low-memory` 推理后释放显存，自动加载最新 Chinese-CLIP LoRA）。
- **OpenClaw（小龙虾）Skill**：`openclaw_skill/city-geo-puzzle/`，内置零第三方依赖的 Python 桥接脚本 `scripts/claw_bridge.py`，通过 HTTP 调用 Orin 服务，也可直接调用 USB 摄像头抓拍。
- **物理外设桥接器**：`src/hardware_bridge.py`，通关定向路线时由 `CampaignManager` 自动触发，也可由 OpenClaw 或 `POST /api/device/trigger` 手动触发。

## 一、Mac 端配置与一键同步到 Orin

1. 复制环境配置模板并填入 Orin 的 SSH 地址：

```bash
cp deploy/orin.env.example deploy/orin.env
# 编辑 deploy/orin.env，修改 ORIN_HOST=nvidia@<Orin的IP>
```

2. 先做一次空跑确认同步清单，再正式同步（默认自动带上最新训练好的 `run-*/adapter` LoRA 权重、典籍库、定向路线、OpenClaw Skill 和演示样例图）：

```bash
./deploy/sync_to_orin.sh --dry-run
./deploy/sync_to_orin.sh
```

如果需要把整个 `data/images/` 训练集也同步过去，加上 `--with-all-images`。

## 二、Orin Nano 端首次初始化与日常启动

SSH 登录 Orin 后进入项目目录（默认 `~/city_geo_puzzle`）：

1. **首次初始化（保留 JetPack CUDA PyTorch，不覆盖为 CPU 版）**：

```bash
bash deploy/orin_setup.sh --warmup
```

`--warmup` 会在有网时提前缓存 Chinese-CLIP / Depth-Anything-V2 / DINOv2 权重，答辩现场可完全断网运行。

2. **日常一键启动**：

```bash
bash deploy/run_orin.sh
```

启动后自动通过 `set -a` 导出 `deploy/orin.env` 中的环境变量（含管理员令牌与外设配置）、开启 `--low-memory`、挂载 `CAMPAIGN_COMPLETE_CMD` 外设桥接器。局域网手机或电脑直接访问 `http://<Orin_IP>:8000`（需手机 GPS 时可加 `--https`）。

3. **演示前 1 分钟体检**：

```bash
bash deploy/orin_check.sh
```

会依次检查板卡型号、内存、功耗模式、PyTorch CUDA、USB 摄像头 (`/dev/video*`)、串口 (`/dev/ttyUSB*`/`/dev/ttyACM*`)、热敏打印机 (`/dev/usb/lp*`) 以及 `/api/health`。

4. **可选：开机自启（systemd）**：

参考 `deploy/city-geo-puzzle.service.template`，将其中的 `<ORIN_USER>` 与实际项目路径替换后复制到 `/etc/systemd/system/city-geo-puzzle.service`（或作为实例化模板使用），执行 `sudo systemctl enable --now city-geo-puzzle`。

## 三、接入 OpenClaw（小龙虾）

在运行 OpenClaw 的机器上（Orin 本机或同局域网 Mac 均可）安装 Skill：

```bash
bash openclaw_skill/install_skill.sh
```

- 如果 OpenClaw 和 `web_app.py` 跑在**同一台 Orin** 上，默认 `CITY_GEO_API_URL=http://127.0.0.1:8000`，无需额外配置。
- 如果 OpenClaw 跑在**另一台机器**上，在 OpenClaw 环境中设置：

```bash
export CITY_GEO_API_URL=http://<Orin_IP>:8000
```

安装完成后即可通过小龙虾直接操作，也可以手动在终端自测桥接脚本：

```bash
python3 openclaw_skill/city-geo-puzzle/scripts/claw_bridge.py health
python3 openclaw_skill/city-geo-puzzle/scripts/claw_bridge.py campaigns
python3 openclaw_skill/city-geo-puzzle/scripts/claw_bridge.py trigger-device --team 交大几何队 --message "演示测试成功" --mode log
```

## 四、外设切换对照表

在 `deploy/orin.env` 中修改 `DEVICE_TRIGGER_MODE`（支持逗号组合，例如 `log,tts,thermal_printer`），重启 `bash deploy/run_orin.sh` 即可生效：

| 模式 | 触发效果 | 关键环境变量 |
| --- | --- | --- |
| `log`（默认常开） | 写入 `outputs/campaigns/hardware_trigger_log.jsonl` 与 `last_device_trigger.json` | 无 |
| `tts` | 本地语音播报通关贺词（macOS `say` / Linux `espeak-ng`、`spd-say`） | `TTS_VOICE_MAC`（可选） |
| `thermal_printer` | 输出 ESC/POS 纪念小票并保存 `outputs/campaigns/last_ticket.txt` 预览 | `THERMAL_PRINTER_DEV`（如 `/dev/usb/lp0`） |
| `serial_arm` | 向 USB 串口机械臂/单片机发送动作指令 | `SERIAL_ARM_PORT`、`SERIAL_ARM_BAUD`、`SERIAL_ARM_CMD` |
| `webhook` | 向外部设备或 OpenClaw 回调地址 POST JSON 事件 | `DEVICE_WEBHOOK_URL`、`OPENCLAW_WEBHOOK_URL` |

手动测试外设：

```bash
python3 -m src.hardware_bridge --test --mode log,tts
```
