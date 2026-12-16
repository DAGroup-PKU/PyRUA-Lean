<div align="center">

# PyRUA-Skydive

### 面向具身机器人仿真的协议级实时视频控制框架

<p>
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><img src="https://img.shields.io/badge/Base-PyRUA--Coder-8C0000.svg" alt="PyRUA-Coder Base"></a> &ensp;
  <a href="#协议级接入原理protocol-level-integration"><img src="https://img.shields.io/badge/Protocol-WebRTC%20%2B%20SCTP-1f4e8c.svg" alt="Protocol: WebRTC + SCTP"></a> &ensp;
  <a href="third_party/skydive-freefall"><img src="https://img.shields.io/badge/Rust-Freefall%20SimPipe-b7410e?logo=rust&logoColor=white" alt="Rust Freefall SimPipe"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+"></a>
</p>

<p>
  <a href="docs/skydive/RECIPE.md"><b>Docs / Recipe</b></a> &middot;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><b>PyRUA-Coder</b></a> &middot;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean"><b>PyRUA-Lean</b></a>
</p>

<p>
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

</div>

---

**PyRUA-Skydive** 为 [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) 机器人仿真体系提供原生协议级实时视频控制能力。本分支完整沿用 `PyRUA-Coder` 的 `RobotBase` 动作原语、任务卡、仿真 Host 与评测器，新增 `--runtime skydive` 运行时（默认 `--runtime openai` 模式继续保持可用）。

不同于依赖桌面录屏或操作系统键鼠注入的方案，本分支通过定制的 Rust **SimPipe** 传输层将多相机 `1280×720` `I420`/`RGB3` 画面直喂 `freefall-rtc` 的 **WebRTC H.264 视频轨**，并经由预协商的 **SCTP DataChannel** 将 Skydive 原生计算机控制动作（`computer.text`、`computer.click`、`computer.press`）无损映射为严格受控的单原语（`max_calls=1`）执行闭环与结构化回执。

---

## 协议级接入原理（Protocol-Level Integration）

```mermaid
flowchart LR
    SIM["Simulator<br/>(RoboDojo / LIBERO / RoboCasa)"] --> HUD["Multi-Cam + HUD Canvas<br/>(1280x720 RGB3 / I420)"]
    HUD --> PIPE["SimPipe Binary Framing<br/>(stdin: I420/RGB3/EVNT | stdout: NDJSON)"]
    PIPE --> RTC["Rust freefall-rtc<br/>(WebRTC H.264/Opus + SCTP Stream-0 Reservation)"]
    RTC <-->|"15 Hz 实时视频流 & 有序 SCTP"| MODEL["Skydive Model"]
    RTC --> BRIDGE["SCTP Action Bridge<br/>(computer.text / hotkeys / click & cursor)"]
    BRIDGE --> EXEC["Single-Primitive Executor<br/>(AST 字面量解析, max_calls=1)"]
    EXEC --> RECEIPT["Structured Receipt + Live Frame Feedback<br/>(sim.result + pyrua.result + 15 Hz 实时帧)"]
    EXEC --> SIM
    RECEIPT --> PIPE
```

### 1. 为什么用 WebRTC 持续视频流 + SCTP DataChannel 替代传统多轮静态图 HTTP

传统多轮 HTTP 机器人代理将每步静态截图编码后随对话历史反复请求，存在请求-响应往返延迟与离散观测割裂。`PyRUA-Skydive` 直接在实时媒体与控制传输层构建端到端感知-决策闭环：

- **解耦的 15 Hz 持续视频推送**：独立发送线程（`_transmit`）按 **15 Hz** 读取最新发布的不可变 `1280×720` 平面 `I420` 帧（基于 BT.601 限幅 Y 分量与 2×2 均值降采样 U/V，无 JPEG 编解码损耗），经 OpenH264 编码直推 WebRTC `Sendonly` H.264 视频轨（配 Opus 音轨）。
- **低延迟有序控制通道**：控制指令与结构化执行回执均走预协商的有序 **SCTP DataChannel**（流 ID `0`、空标签 `""`），实时视觉反馈与仿真器同步步进完全解耦。

### 2. `SimPipe` 二进制帧协议与 `freefall-rtc` 无头桥接

`third_party/skydive-freefall` 新增 `Mode::SimPipe`（`Capture::SimPipe`、`Input::Disabled`），彻底脱离真实桌面环境、Wayland/X11 显示服务与系统级键鼠驱动：

- **Python → Rust（`stdin` 二进制帧封装）**：通过 4 字节魔数标签在同一管道上复用原始图像帧与控制事件：
  - `I420`（`1,382,400` 字节）或 `RGB3`（`2,764,800` 字节）：定长 `1280×720` 原始像素直传 `freefall-rtc`，零拷贝借用给 OpenH264 编码器。
  - `EVNT`（`"EVNT"` + 4 字节大端长度 + UTF-8 JSON，单包上限 `8,192` 字节；Python 侧为 `input.text.append` 预留 `7,500` 字节预算，超长回执自动按 `pyrua.result.part` Base64 分片发送）。
- **Rust → Python（`stdout` 逐行 NDJSON）**：输出 `ready` 就绪通知、编码器确认的帧回执（`frame` / `skipped`）以及去重后的 `action` 指令（含 `command_id`、`frame`、`command`）。
- **最新帧语义与控制无阻塞**：`session/sim_pipe.rs` 始终最多保留 1 帧在途，来不及发送的旧帧自动丢弃并上报 `skipped: superseded`，确保 `sim.result` / `EVNT` 控制回执绝不被视频背压阻塞。
- **离线本地 WebRTC 回环自检**：`freefall-rtc` 内置双端本地回环桥（`bridge/loopback.rs`、`bridge/video.rs`），在无外部信令、无账号、无显示器的环境下完整跑通本地 ICE/DTLS/SCTP 协商及真实 H.264 RTP 封包、解包与解码（`--sim-loopback` / `offline_selftest.sh`）。

### 3. `webrtc-sctp` Stream 0 预留补丁的作用

Skydive 控制面使用预协商的 **SCTP Stream 0**（空标签 `""`）。在原版 `webrtc-sctp 0.17.4` 中，如果握手后服务端下发的 `session.created` 早于本地读循环完成流 0 注册，就会与本地 DataChannel 建流发生竞态冲突。

`scripts/skydive/build_freefall.sh` 在构建时校验 `webrtc-sctp-0.17.4.crate` 的 SHA-256，并应用 Freefall 的 `reserve-stream-zero.patch`，在读循环启动前确定性地预留流 0，彻底消除该握手竞态。

### 4. 计算机动作到机器人原语的无损映射与 `max_calls=1` 严格单原语闭环

`HudCanvas` 将所有机器人相机画面无黑边拼接为 `1280×720` 统一画布（按 4:2:0 色度采样对齐偶数接缝，例如 3 相机自动排布为左侧 `720×720` + 右侧上下两块 `560×360`），并在提示词布局描述、渲染器与点击反投影解码器之间共享同一份 `Region` 几何定义：

| Skydive 动作 | `SkydiveRuntime` 映射逻辑 | 语义说明 |
| :--- | :--- | :--- |
| `computer.text` | `parse_call(text, tools)`（`max_calls=1`） | 基于 AST 校验当前 `RobotBase` 公开原语（`locate`、`segment`、`back_project`、`move_to`、`set_gripper`、`home`、`state`、`task`、`finish`）。仅接受有限标量/序列字面量并执行签名绑定；拒绝任意 Python 代码及多条拼接调用（如 `state(); home()` 整条拒收）。 |
| `computer.click(x, y)` | `HudCanvas.camera_pixel(x, y)` → `back_project(row, col, camera)` | 将 720p 画布像素反算为对应相机 `(row, col)` 并读取深度，返回以米为单位的 3D 表面坐标 `xyz_m`。 |
| `computer.press` | 快捷控制键 | `S` → `state()`；`H` / `Home` → `home('both' \| 'right')`；`E` / `D` → 右夹爪开/合；`Q` / `A` → 双臂场景左夹爪开/合。 |
| `computer.move` / `hover` / `ink` | 指针与标注处理 | 维护绝对/相对光标坐标；`ink` 仅作视觉标注确认，不触发物理运动。 |

Rust 侧 `SimBridgeBackend` 对每批 `computer.commands` 按 `command_id` 去重（仅处理 `op == "ready"`）并通过 `oneshot` 通道等待同步确认：

1. Python 在仿真主线程严格执行**单个**机器人原语（`max_calls=1`）。
2. 执行完成后立即回写 `sim.result`（`command_id`、`succeeded`），驱动 Rust 侧发出 SCTP 协议确认。
3. 随后通过 `input.text.append` 发送结构化 `pyrua.result` JSON 回执（含 `status` ∈ `SUCCESS` / `ERROR` / `BLOCKED` / `MISSED` / `EMPTY` / `TRUNCATED`、`results`、可选 `xyz_m` 及紧凑更新后的 `state`），并向 15 Hz 视频流发布最新帧。模型每步均基于最新状态与画面决策，避免依据旧画面盲目连发动作。

`SUCCESS` 仅表示本次原语调用成功；整局任务是否完成由仿真环境评测器判定（见 `result.json` 的 `environment_success`）。

### 5. `PyRUA-Coder` 与 `PyRUA-Skydive` 架构对比

| 维度 | `PyRUA-Coder`（`--runtime openai`） | `PyRUA-Skydive`（`--runtime skydive`） |
| :--- | :--- | :--- |
| **传输协议** | 回合制 HTTP Chat Completions（支持 `previous_response_id` 增量复用） | 实时 WebRTC（15 Hz H.264 视频 + Opus）+ 有序 SCTP DataChannel（Stream 0） |
| **视觉观测** | 逐回合离散静态图像快照 | 持续 `1280×720` 多相机 `I420`/`RGB3` 实时视频流（`HudCanvas`） |
| **动作空间** | 面向 `robo` API 的多行 Python 脚本与 RCR | 原生计算机动作（`computer.text` / `click` / `press`）无损映射至 `RobotBase` 原语 |
| **执行粒度** | 沙箱内多语句回合执行 | 严格单原语闭环（`max_calls=1`）+ AST 字面量白名单校验 |
| **反馈闭环** | 回合文本输出 + 下一轮截图 | 两阶段有序回执（`sim.result` + `pyrua.result` JSON）+ 15 Hz 实时画面刷新 |
| **共用底座** | `RobotBase` 原语、任务卡、SAM3、仿真环境与评测器 | 完全复用同一套 `RobotBase` 原语、任务卡、SAM3、仿真环境与评测器 |

---

## 快速开始

### 环境要求

Linux、Python 3.11+、支持 Rust 2024 的近期稳定版 Rust 工具链、C/C++ 构建工具及 FFmpeg（录像需支持 `libx264`）。完整 Debian/Ubuntu 依赖清单见 [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md#安装)。

### 1. 克隆仓库、构建 Freefall SimPipe 并运行离线自检

```bash
git clone --single-branch -b Skydive https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean

python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'

# 拉取固定版本 Freefall 与 webrtc-sctp，校验 SHA-256、打补丁并构建 release 二进制
scripts/skydive/build_freefall.sh --fetch

# 本地 WebRTC 回环自检（无需账号与外部信令）
scripts/skydive/offline_selftest.sh
```

离线自检会把合成 RGB-D 场景送入本地双端 WebRTC 回环，端到端验证 OpenH264 编解码、点击反投影测量、动作下发与 SCTP 回执。

### 2. 在线会话登录

安装 [Codex CLI](https://github.com/openai/codex)，使用已开通 Skydive 访问权限的 ChatGPT 账号执行登录（无需配置 `PyRUA-Coder` 模型端点）：

```bash
export PATH="$PWD/third_party/skydive-freefall/target/release:$PATH"
freefall --login
```

> 提示：给任意 `pyrualean play` 命令加上 `--skydive-loopback`，即可在不登录的情况下启动仿真、完成一次本地回环 `state()` 读取并退出。

### 3. 运行仿真环境（LIBERO / RoboDojo / RoboCasa365）

在 LIBERO 或 RoboCasa365 中使用 `segment` / `locate` 前，先在具备 NVIDIA GPU 的终端启动共享 SAM3 服务（需先在 Hugging Face 接受 [SAM3 权重许可](https://huggingface.co/facebook/sam3) 并执行 `hf auth login`）：

```bash
bash install/sam3.sh envs/sam3 && source envs/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0
```

- **LIBERO**

```bash
bash install/libero.sh envs/libero && source envs/libero/pyrua-libero.env
pyrualean play --runtime skydive --robot libero_xpl \
  --suite libero_spatial_swap --task 0 --seed 0 \
  --sam3-endpoint localhost:8455 --out runs/libero-swap
```

- **RoboDojo**（Conda Isaac Sim + XPolicyLab 策略环境；SAM3 在策略进程内运行）

```bash
bash install/robodojo.sh envs/robodojo && source envs/robodojo/pyrua-robodojo.env
conda activate "$PYRUA_ROBODOJO_POLICY_ENV" && policy_python=$(command -v python)
conda activate "$PYRUA_ROBODOJO_SIM_ENV"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$PWD/integrations/xpolicylab/PyRUA_Lean/checkpoints/sam3.pt}"
"$policy_python" -m pyrualean play --runtime skydive --robot robodojo_xpl \
  --suite arx_x5 --task stack_blocks --eval-seed 0 --seed 2 \
  --cuda-device 0 --out runs/dojo-stack
```

- **RoboCasa365**

```bash
pyrualean play --runtime skydive --robot robocasa_coder \
  --suite target --task PickPlaceCounterToStove --seed 14 \
  --render egl --sam3-endpoint localhost:8455 --out runs/casa-stove
```

每次运行会自动记录 `skydive_events.jsonl`（命令级回执）、`calls.jsonl`（底层工具调用）、`timeline.json`、`skydive.mp4`（决策时刻画面）与 `skydive_steps.mp4`（仿真步录像）。完整 RoboCasa365 环境搭建、提示词复查（`pyrualean prompt`）及对比录像工具请参阅 [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md) 与 [`install/README.md`](install/README.md)。

---

## 接入真机参考

本分支自带开箱即用的仿真环境（LIBERO、RoboDojo 与 RoboCasa365）。由于整套 Skydive 协议链路（`HudCanvas` → `SimPipe` → `freefall-rtc` → `SkydiveRuntime`）仅依赖标准的 `RobotBase` 抽象契约（`CAMERAS`、`ARMS`、`image()`、`state()`、`back_project()` 与运动/夹爪原语），社区开发者可以直接参考本分支的 `SimPipe` 协议适配与原语桥接接口自行接入真机：

1. 基于真机底层控制器、安全护栏与标定好的 RGB-D 相机流实现一个 `RobotBase` 子类。
2. 将同步多相机画面送入 `HudCanvas`（`1280×720` `I420`/`RGB3`），并将真机实例传入 `run_skydive_agent(...)`。
3. 无需改动 Rust WebRTC 桥接层，即可直接复用 `SkydiveRuntime` 的 `max_calls=1` AST 字面量解析、画布像素 3D `back_project` 点击测量以及有序 `sim.result` / `pyrua.result` 回执闭环。

---

## 致谢（Acknowledgements）

感谢接入 Skydive 协议时所参考的开源项目：

- Ivan Malison 的 **[Freefall](https://github.com/colonelpanic8/freefall/tree/ddb6e899aea7ecb4f1964348f37c77e47e961743)**（[MIT 协议](third_party/skydive-freefall/LICENSE)）——本分支基于其 Skydive 协议说明与 Rust WebRTC 客户端架构实现了 `SimPipe`。
- **[WebRTC.rs](https://github.com/webrtc-rs/webrtc)（`webrtc-sctp`）**（[MIT 协议](third_party/skydive-freefall/LICENSE-webrtc-sctp)）——及 Freefall 提供的 Stream 0 预留补丁（`reserve-stream-zero.patch`）。

---

## 开源协议（License）

本项目基于 [Apache-2.0](LICENSE) 协议开源，第三方组件声明见 [NOTICE](NOTICE)。
