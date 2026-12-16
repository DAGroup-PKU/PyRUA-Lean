# PyRUA-Skydive 运行手册

## 安装

在 `Skydive` 分支仓库根目录执行。推荐 Linux、Python 3.11 和支持 Rust 2024 的最新稳定版 Rust。以下为 Debian / Ubuntu 构建依赖：

```bash
sudo apt-get install build-essential git curl patch pkg-config cmake clang libclang-dev nasm \
  libpipewire-0.3-dev libwayland-dev libxkbcommon-dev libxkbcommon-x11-dev \
  libxcb1-dev libxdo-dev libegl-mesa0 libgl1-mesa-dri ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
scripts/skydive/build_freefall.sh --fetch
export PATH="$PWD/third_party/skydive-freefall/target/release:$PATH"
scripts/skydive/offline_selftest.sh
```

首次构建获取固定版本的 Freefall 和 Cargo 依赖，校验 SCTP 源码包后应用补丁。缓存齐全后可用 `--offline`。`freefall` 和 `freefall-rtc` 放在同一目录。自检把合成 RGB-D 场景送上本地 WebRTC 回环，检查视频解码、点击测量、动作和回执。录像需要支持 libx264 的 FFmpeg。

## 登录

安装 [Codex CLI](https://github.com/openai/codex)，执行 `freefall --login`，在浏览器中用拥有 Skydive 访问权限的 ChatGPT 账号登录。Freefall 使用本机 Codex 登录状态处理信令。在线模式会向服务发送仿真视频、任务说明和动作反馈。

每个新终端都要从仓库根目录设置上面的 `PATH`，也可向 `play` 传入 `--skydive-binary "$PWD/third_party/skydive-freefall/target/release/freefall"`。给任一示例加 `--skydive-loopback` 可在不登录的情况下启动仿真、读取一次状态并退出。

## 运行仿真

各环境分开安装，每次使用新的 `--out` 目录。`--max-turns` 控制整局命令预算，`--budget-s` 限制时长。默认 `--episode-end finish` 等待单独的 `finish(status='success', summary='Task complete')`；`--episode-end evaluator` 在环境判定成功时结束。

### SAM3

LIBERO 和 RoboCasa 的 `segment`、`locate` 可共用一个 SAM3 服务。先在 Hugging Face 接受 [SAM3 权重许可](https://huggingface.co/facebook/sam3)，执行 `hf auth login`。在有 NVIDIA GPU 的终端运行：

```bash
bash install/sam3.sh envs/sam3
source envs/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0
```

### LIBERO

```bash
bash install/libero.sh envs/libero
source envs/libero/pyrua-libero.env
pyrualean play --runtime skydive --robot libero_xpl \
  --suite libero_spatial_swap --task 0 --seed 0 \
  --sam3-endpoint localhost:8455 --out runs/libero-swap
```

`--suite` 选择任务集，`--task` 是集内索引，`--seed` 选择初始状态。更多任务集见[环境安装说明](../../install/README.md)。

### RoboDojo

用 Conda 安装 Isaac Sim、RoboDojo 资源及带 SAM3 的策略环境。仿真子进程使用当前环境的 `python`；用策略环境的解释器启动 PyRUA，让两个环境通过 XPolicyLab 交换观测和动作。

```bash
bash install/robodojo.sh envs/robodojo
source envs/robodojo/pyrua-robodojo.env
conda activate "$PYRUA_ROBODOJO_POLICY_ENV"
policy_python=$(command -v python)
conda activate "$PYRUA_ROBODOJO_SIM_ENV"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$PWD/integrations/xpolicylab/PyRUA_Lean/checkpoints/sam3.pt}"
"$policy_python" -m pyrualean play --runtime skydive --robot robodojo_xpl \
  --suite arx_x5 --task stack_blocks --eval-seed 0 --seed 2 \
  --cuda-device 0 --out runs/dojo-stack
```

`--eval-seed` 选择布局集合，`--seed` 选择集合内的布局。这里的 SAM3 在策略进程内运行。

### RoboCasa365

按 [RoboCasa 安装指南](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e#installation) 准备 robosuite、RoboCasa 和厨房资源。下面使用独立的 Python 3.11 环境：

```bash
python3.11 -m venv envs/casa
source envs/casa/bin/activate
python -m pip install -e .
git clone https://github.com/ARISE-Initiative/robosuite.git envs/robosuite
git -C envs/robosuite checkout 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
python -m pip install -e envs/robosuite
git clone https://github.com/robocasa/robocasa.git envs/robocasa
git -C envs/robocasa checkout 8471065f52d088a0070d310c0d6ed599d099089e
python -m pip install -e envs/robocasa
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets
pyrualean play --runtime skydive --robot robocasa_coder \
  --suite target --task PickPlaceCounterToStove --seed 14 \
  --render egl --sam3-endpoint localhost:8455 --out runs/casa-stove
```

移动底座使用厨房的世界坐标系，`state()` 包含底座位姿。头部、导航和腕部相机分别为 `cam_head`、`cam_nav`、`cam_right_wrist`。

## 从画面到动作

1. `play` 选择仿真 host，创建场景、任务卡、Robot API 和评测器。与 `Coder` 共用原语和计分逻辑；`--runtime skydive` 将 Python 生成循环换成视频控制循环。
2. Python 把多相机 RGB 拼成 1280×720 画面，通过 SimPipe 将 `I420` 或 `RGB3` 帧写给 Freefall。独立发送线程按 15 Hz 读取最新画面，仿真线程执行动作。WebRTC 使用 H.264 视频和 Opus 音轨。
3. 命令和反馈走预协商的有序 SCTP 数据通道（ID 0、空标签）。Freefall 的补丁在读循环启动前预留流 0，避免早到的 `session.created` 与本地建流冲突。Freefall 按 `command_id` 去重，向 Python 输出逐行 JSON；反向 `EVNT` 帧包含大端长度和 UTF-8 JSON。
4. `computer.text` 每条只接受一个已注册原语，例如 `locate('bowl')`。解析器按 `max_calls=1` 检查整条消息、字面量和签名，`state(); home()` 会整条拒绝。执行后先回 `sim.result`，再用 `input.text.append` 发送 `pyrua.result`、动作结果与当前状态。读取反馈后再决定下一步，避免依据旧画面连续动作。

`computer.click` 将画面像素映射回相机行列并读取深度，返回以米为单位的表面坐标。`S` 读状态，`H` 回到初始姿态，`E/D` 打开或闭合右夹爪，双臂场景另有 `Q/A` 控制左夹爪。`SUCCESS` 表示本次调用成功，整局结论看 `result.json` 的 `environment_success`。

## 查看结果

`skydive_events.jsonl` 按命令记录反馈，`calls.jsonl` 记录底层工具调用，`timeline.json` 对齐时间。`skydive.mp4` 保存决策时刻，`skydive_steps.mp4` 保存仿真步画面。复查任务提示和录像选项：

```bash
pyrualean prompt runs/libero-swap/card.json --runtime skydive
python -m pyrualean.skydive.compose_compare_video --help
```
