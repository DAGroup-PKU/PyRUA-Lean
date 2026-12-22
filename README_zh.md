<div align="center">

# PyRUA-Skydive

### 让 OpenAI Skydive 走出桌面 — 直连具身机器人的实时视频控制

<p>
  <a href="https://openai.com/index/meet-skydive/"><img src="https://img.shields.io/badge/OpenAI-Skydive-10a37f.svg" alt="OpenAI Skydive"></a> &ensp;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><img src="https://img.shields.io/badge/Base-PyRUA--Coder-8C0000.svg" alt="PyRUA-Coder Base"></a> &ensp;
  <a href="#工作原理"><img src="https://img.shields.io/badge/Protocol-WebRTC%20%2B%20SCTP-1f4e8c.svg" alt="Protocol: WebRTC + SCTP"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+"></a>
</p>
<p>
  <a href="docs/skydive/RECIPE.md"><b>Docs / Recipe</b></a> &middot;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><b>PyRUA-Coder</b></a> &middot;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean"><b>PyRUA-Lean</b></a> &middot;
  <a href="#引用"><b>引用</b></a>
</p>
<p><a href="README.md">English</a> | <b>简体中文</b></p>

</div>

**把 OpenAI Skydive 直接接进具身机器人。15 Hz 实时多相机画面输入，3D 物理操作实时输出。**

**[OpenAI Skydive](https://openai.com/index/meet-skydive/)** 天生用于实时观看屏幕并操控桌面。**PyRUA-Skydive** 让 OpenAI Skydive 打破桌面边界，直接连入**具身机器人**——直连 OpenAI Skydive 原生 WebRTC/SCTP 协议，持续推流 15 Hz 多相机机器人实时视频，将 Skydive 的实时点击、文本与快捷键直接转化为 **LIBERO**、**RoboDojo** 与 **RoboCasa365** 中的 3D 机械臂操作。

在 [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) 上启用 `--runtime skydive`，即可复用同一套 `RobotBase` 动作原语、任务卡、SAM3 感知与基准评测器——无需桌面环境、无需显示器、告别多轮静态截图等待。

## 工作原理

```mermaid
flowchart LR
    SIM["仿真环境<br/>LIBERO / RoboDojo / RoboCasa365"] --> HUD["多相机 HudCanvas<br/>1280x720 · 15 Hz"]
    HUD --> PIPE["无头 SimPipe<br/>WebRTC + SCTP"]
    PIPE <-->|"15 Hz 实时视频与 SCTP"| SKYDIVE["OpenAI Skydive"]
    SKYDIVE --> BRIDGE["实时动作桥接<br/>click → 3D back_project<br/>text → RobotBase · 快捷键"]
    BRIDGE --> EXEC["机器人执行<br/>单原语实时闭环"]
    EXEC -->|"步进与实时画面"| SIM
    EXEC -->|"结构化回执"| PIPE
```

- **15 Hz 实时 WebRTC 视频闭环**：用持续 `1280×720` 多相机 H.264 视频流和有序 SCTP 控制通道直连 OpenAI Skydive，取代传统多轮 HTTP 静态截图交互。
- **无头 `SimPipe` 桥接**：将仿真器原始画面与控制事件直接送入 Rust `freefall-rtc`，零桌面、零显示器、零系统输入依赖，并支持本地离线 WebRTC 回环验证。
- **原生 Skydive 动作到机器人映射**：将 Skydive 的点击、文本与快捷键转化为干净的单原语实时闭环控制（`max_calls=1`），并支持在拼接 `HudCanvas` 画面上直接点击完成像素到 3D `back_project` 反投影。
- **即插即用 `--runtime skydive`**：与 [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) 共享完全一致的 `RobotBase` 原语、任务卡、SAM3 感知与基准评测器。

| Skydive 动作 | 机器人控制 |
| :--- | :--- |
| `computer.text` | 执行单条 `RobotBase` 原语（`locate`、`segment`、`back_project`、`move_to`、`set_gripper`、`home`、`state`、`task`、`finish`）并返回结构化回执与最新画面（`max_calls=1`） |
| `computer.click(x, y)` | 将 `HudCanvas` 任意像素经对应相机与深度图反投影（`back_project`），直接返回米制 3D 表面坐标 `xyz_m` |
| `computer.press` | 快捷控制键：`S`（`state`）、`H` / `Home`（`home`）、`E` / `D`（右夹爪开/合）、`Q` / `A`（双臂场景左夹爪开/合） |

| 维度 | `PyRUA-Coder`（`--runtime openai`） | `PyRUA-Skydive`（`--runtime skydive`） |
| :--- | :--- | :--- |
| **传输协议** | 回合制 HTTP Chat Completions | 实时 15 Hz WebRTC H.264 视频 + 有序 SCTP DataChannel |
| **视觉输入** | 逐回合静态图像快照 | 持续 `1280×720` 多相机 `HudCanvas` 实时视频流 |
| **动作表示** | 多行 Python 代码 + RCR | 原生 Skydive `click`（3D `back_project`）、`text` 与快捷键 |
| **控制闭环** | 沙箱多调用回合执行 | 单原语实时闭环控制（`max_calls=1`） |
| **共用底座** | `RobotBase`、任务卡、SAM3、仿真环境与评测器 | 完全一致的 `RobotBase`、任务卡、SAM3、仿真环境与评测器 |

## 快速开始

需 Linux、Python 3.11+、近期稳定版 Rust（2024 edition）、C/C++ 构建工具与 FFmpeg（`libx264`）。完整依赖清单与 RoboCasa365 配置见 [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md)。

**1. 克隆并构建**

```bash
git clone --single-branch -b Skydive https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'

# 构建 Rust SimPipe 二进制（可运行 scripts/skydive/offline_selftest.sh 做本地 WebRTC 回环自检）
scripts/skydive/build_freefall.sh --fetch
```

**2. 登录账号** — 安装 [Codex CLI](https://github.com/openai/codex) 并使用已开通 Skydive 的 ChatGPT 账号登录：

```bash
export PATH="$PWD/third_party/skydive-freefall/target/release:$PATH"
freefall --login
```

**3. 运行 LIBERO / RoboDojo / RoboCasa365** — 运行 LIBERO 与 RoboCasa365 前先启动共享 SAM3 服务（需先接受 [SAM3 许可](https://huggingface.co/facebook/sam3) 并执行 `hf auth login`）：

```bash
bash install/sam3.sh envs/sam3 && source envs/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0
```

```bash
# LIBERO
bash install/libero.sh envs/libero && source envs/libero/pyrua-libero.env
pyrualean play --runtime skydive --robot libero_xpl \
  --suite libero_spatial_swap --task 0 --seed 0 \
  --sam3-endpoint localhost:8455 --out runs/libero-swap
```

```bash
# RoboDojo（Isaac Sim + XPolicyLab；SAM3 在进程内运行）
bash install/robodojo.sh envs/robodojo && source envs/robodojo/pyrua-robodojo.env
conda activate "$PYRUA_ROBODOJO_POLICY_ENV" && policy_python=$(command -v python)
conda activate "$PYRUA_ROBODOJO_SIM_ENV"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$PWD/integrations/xpolicylab/PyRUA_Lean/checkpoints/sam3.pt}"
"$policy_python" -m pyrualean play --runtime skydive --robot robodojo_xpl \
  --suite arx_x5 --task stack_blocks --eval-seed 0 --seed 2 \
  --cuda-device 0 --out runs/dojo-stack
```

```bash
# RoboCasa365（完整环境配置见 docs/skydive/RECIPE.md 与 install/README.md）
pyrualean play --runtime skydive --robot robocasa_coder \
  --suite target --task PickPlaceCounterToStove --seed 14 \
  --render egl --sam3-endpoint localhost:8455 --out runs/casa-stove
```

每次运行会生成 `skydive.mp4`、`skydive_steps.mp4`、`skydive_events.jsonl`、`calls.jsonl` 与 `timeline.json`。给任意命令加上 `--skydive-loopback` 即可在不登录的情况下本地跑通仿真闭环；完整使用手册见 [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md) 与 [`install/README.md`](install/README.md)。

## 接入自定义与真机机器人

任何 `RobotBase` 实现（无论是自定义仿真还是物理真机）都可直接接入 `HudCanvas` 与 `run_skydive_agent(...)`：
- 实现一个 `RobotBase` 子类，对接你的 RGB-D 相机、状态读取与运动/夹爪原语。
- 将机器人实例传入 `run_skydive_agent(...)`，即可开箱获得 15 Hz `HudCanvas` 实时推流，以及 OpenAI Skydive 的 3D `back_project` 点击、文本原语与快捷键实时闭环控制。

## 致谢

- Ivan Malison 的 **[Freefall](https://github.com/colonelpanic8/freefall/tree/ddb6e899aea7ecb4f1964348f37c77e47e961743)**（[MIT 协议](third_party/skydive-freefall/LICENSE)）——Rust WebRTC 客户端架构与 Skydive 协议基础。
- **[WebRTC.rs](https://github.com/webrtc-rs/webrtc)（`webrtc-sctp`）**（[MIT 协议](third_party/skydive-freefall/LICENSE-webrtc-sctp)）——SCTP 传输层。

## 引用

如果目前需要在研究中引用 PyRUA-Skydive，请先引用 [PyRUA-Coder 1.0](https://arxiv.org/abs/2612.17172)：

```bibtex
@article{pyruacoder2026,
  title   = {{PyRUA-Coder} 1.0: Towards a Real-Time Open-World Robot-Use Agent},
  author  = {Si, Ruiyang and Lv, Guodong and Huang, Jiayu and Wang, Haoqing and
             Zhang, Xiaoyi and Zhang, Kewei and Ruan, Feixiang and Zhang, Yintianrun and
             Deng, Yufan and Liu, Yichen and Huang, Xu and Huang, Ye and Zhang, Yihao and
             Chen, Hao and Gong, Shukai and Wang, Duomin and Feng, Haiwen and
             Li, Xiuyu and Dong, Zhen and Zhou, Daquan},
  journal = {arXiv preprint arXiv:2612.17172},
  year    = {2026}
}
```

## 开源协议

本项目基于 [Apache-2.0](LICENSE) 协议开源，第三方组件声明见 [NOTICE](NOTICE)。
