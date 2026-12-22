<div align="center">

# PyRUA-Skydive

### Break OpenAI Skydive Out of the Desktop — Live Video Control for Embodied Robots

<p>
  <a href="https://openai.com/index/meet-skydive/"><img src="https://img.shields.io/badge/OpenAI-Skydive-10a37f.svg" alt="OpenAI Skydive"></a> &ensp;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><img src="https://img.shields.io/badge/Base-PyRUA--Coder-8C0000.svg" alt="PyRUA-Coder Base"></a> &ensp;
  <a href="#how-it-works"><img src="https://img.shields.io/badge/Protocol-WebRTC%20%2B%20SCTP-1f4e8c.svg" alt="Protocol: WebRTC + SCTP"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+"></a>
</p>
<p>
  <a href="docs/skydive/RECIPE.md"><b>Docs / Recipe</b></a> &middot;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><b>PyRUA-Coder</b></a> &middot;
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean"><b>PyRUA-Lean</b></a> &middot;
  <a href="#citation"><b>Citation</b></a>
</p>
<p><b>English</b> | <a href="README_zh.md">简体中文</a></p>

</div>

**Put OpenAI Skydive in the driver's seat of a robot. Live 15 Hz cameras in, real-time 3D manipulation out.**

**[OpenAI Skydive](https://openai.com/index/meet-skydive/)** was built to watch a screen in real time and control a desktop. **PyRUA-Skydive** breaks OpenAI Skydive out of the desktop and wires it straight into **embodied robots** — connecting directly to OpenAI Skydive's native WebRTC/SCTP wire protocol to stream live 15 Hz multi-camera robot video and turn Skydive's live clicks, text, and hotkeys directly into 3D robotic manipulation across **LIBERO**, **RoboDojo**, and **RoboCasa365**.

Enable `--runtime skydive` on top of [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) and run on the exact same `RobotBase` primitives, task cards, SAM3 perception, and benchmark evaluators — no desktop compositor, no display server, no turn-based screenshot loop.

## How It Works

```mermaid
flowchart LR
    SIM["Simulators<br/>LIBERO / RoboDojo / RoboCasa365"] --> HUD["Multi-Cam HudCanvas<br/>1280x720 · 15 Hz"]
    HUD --> PIPE["Headless SimPipe<br/>WebRTC + SCTP"]
    PIPE <-->|"Live 15 Hz Video & SCTP"| SKYDIVE["OpenAI Skydive"]
    SKYDIVE --> BRIDGE["Live Action Bridge<br/>click → 3D back_project<br/>text → RobotBase · hotkeys"]
    BRIDGE --> EXEC["Robot Execution<br/>Closed-Loop Control"]
    EXEC -->|"Step & Live Video"| SIM
    EXEC -->|"Structured Receipts"| PIPE
```

- **Real-time 15 Hz WebRTC video loop**: Streams continuous `1280×720` multi-camera H.264 video and ordered SCTP control messages directly to OpenAI Skydive instead of turn-based HTTP screenshots.
- **Headless `SimPipe` bridge**: Feeds raw simulator frames and control events straight into Rust `freefall-rtc` with zero desktop, display, or OS input dependency — plus an offline WebRTC loopback for local end-to-end verification.
- **Native Skydive-to-robot action mapping**: Turns Skydive's live clicks, text, and hotkeys into clean single-primitive closed-loop robot control (`max_calls=1`), including direct pixel-to-3D `back_project` clicks across tiled `HudCanvas` cameras.
- **Drop-in `--runtime skydive`**: Shares the exact same `RobotBase` primitives, task cards, SAM3 perception, and benchmark evaluators as [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder).

| Skydive Action | Robot Control |
| :--- | :--- |
| `computer.text` | Executes one `RobotBase` primitive (`locate`, `segment`, `back_project`, `move_to`, `set_gripper`, `home`, `state`, `task`, `finish`) and returns a structured receipt + live frame (`max_calls=1`) |
| `computer.click(x, y)` | Projects any `HudCanvas` pixel back through its camera and depth map (`back_project`) into 3D surface coordinates `xyz_m` in metres |
| `computer.press` | Instant hotkeys: `S` (`state`), `H` / `Home` (`home`), `E` / `D` (right gripper open/close), `Q` / `A` (left gripper open/close on bimanual robots) |

| Dimension | `PyRUA-Coder` (`--runtime openai`) | `PyRUA-Skydive` (`--runtime skydive`) |
| :--- | :--- | :--- |
| **Transport** | Turn-based HTTP Chat Completions | Live 15 Hz WebRTC H.264 video + ordered SCTP DataChannel |
| **Visual Input** | Per-turn static image snapshots | Continuous `1280×720` multi-camera `HudCanvas` video stream |
| **Actions** | Multi-line Python code + RCR | Native Skydive `click` (3D `back_project`), `text`, and hotkeys |
| **Control Loop** | Multi-call sandboxed turn | Single-primitive real-time closed loop (`max_calls=1`) |
| **Shared Stack** | `RobotBase`, task cards, SAM3, simulators, evaluators | Identical `RobotBase`, task cards, SAM3, simulators, evaluators |

## Quick Start

Requires Linux, Python 3.11+, stable Rust (2024 edition), C/C++ build tools, and FFmpeg (`libx264`). See [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md) for full dependencies and RoboCasa365 setup.

**1. Clone & Build**

```bash
git clone --single-branch -b Skydive https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'

# Build Rust SimPipe binaries (run scripts/skydive/offline_selftest.sh for local WebRTC loopback verification)
scripts/skydive/build_freefall.sh --fetch
```

**2. Login** — Install [Codex CLI](https://github.com/openai/codex) and sign in with a Skydive-enabled ChatGPT account:

```bash
export PATH="$PWD/third_party/skydive-freefall/target/release:$PATH"
freefall --login
```

**3. Run LIBERO / RoboDojo / RoboCasa365** — For LIBERO and RoboCasa365, start the shared SAM3 service first (accept the [SAM3 license](https://huggingface.co/facebook/sam3) and run `hf auth login`):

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
# RoboDojo (Isaac Sim + XPolicyLab; SAM3 runs in-process)
bash install/robodojo.sh envs/robodojo && source envs/robodojo/pyrua-robodojo.env
conda activate "$PYRUA_ROBODOJO_POLICY_ENV" && policy_python=$(command -v python)
conda activate "$PYRUA_ROBODOJO_SIM_ENV"
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-$PWD/integrations/xpolicylab/PyRUA_Lean/checkpoints/sam3.pt}"
"$policy_python" -m pyrualean play --runtime skydive --robot robodojo_xpl \
  --suite arx_x5 --task stack_blocks --eval-seed 0 --seed 2 \
  --cuda-device 0 --out runs/dojo-stack
```

```bash
# RoboCasa365 (full environment setup in docs/skydive/RECIPE.md & install/README.md)
pyrualean play --runtime skydive --robot robocasa_coder \
  --suite target --task PickPlaceCounterToStove --seed 14 \
  --render egl --sam3-endpoint localhost:8455 --out runs/casa-stove
```

Every run writes `skydive.mp4`, `skydive_steps.mp4`, `skydive_events.jsonl`, `calls.jsonl`, and `timeline.json`. Append `--skydive-loopback` to smoke-test any simulator locally without signing in; full recipes live in [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md) and [`install/README.md`](install/README.md).

## Bring Your Own Robot

Any `RobotBase` implementation — simulated or physical — plugs directly into `HudCanvas` and `run_skydive_agent(...)`:
- Implement a `RobotBase` subclass for your robot's RGB-D cameras, state, and motion/gripper primitives.
- Pass your robot to `run_skydive_agent(...)` to stream tiled `HudCanvas` cameras at 15 Hz and drive it live with OpenAI Skydive's 3D `back_project` clicks, text primitives, and hotkeys.

## Acknowledgements

- **[Freefall](https://github.com/colonelpanic8/freefall/tree/ddb6e899aea7ecb4f1964348f37c77e47e961743)** by Ivan Malison ([MIT License](third_party/skydive-freefall/LICENSE)) — Rust WebRTC client architecture and Skydive protocol foundation.
- **[WebRTC.rs](https://github.com/webrtc-rs/webrtc) (`webrtc-sctp`)** ([MIT License](third_party/skydive-freefall/LICENSE-webrtc-sctp)) — SCTP transport layer.

## Citation

If you use PyRUA-Skydive in your research, please cite [PyRUA-Coder 1.0](https://arxiv.org/abs/2612.17172) for now:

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

## License

Released under the [Apache-2.0 License](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
