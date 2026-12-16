<div align="center">

# PyRUA-Skydive

### Protocol-Level Real-Time Video Control for Embodied Robot Simulation

<p>
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder"><img src="https://img.shields.io/badge/Base-PyRUA--Coder-8C0000.svg" alt="PyRUA-Coder Base"></a> &ensp;
  <a href="#protocol-level-integration"><img src="https://img.shields.io/badge/Protocol-WebRTC%20%2B%20SCTP-1f4e8c.svg" alt="Protocol: WebRTC + SCTP"></a> &ensp;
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
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

</div>

---

**PyRUA-Skydive** brings native real-time video control to the [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) simulation stack. Built on the exact same `RobotBase` primitives, task cards, hosts, and benchmark evaluators, this branch introduces `--runtime skydive`—bridging headless robot simulators directly to Skydive over a live **WebRTC H.264 media stream** and a pre-negotiated **SCTP DataChannel**, while keeping the default `--runtime openai` harness intact.

Instead of capturing a desktop compositor or injecting OS pointer events, a custom Rust **SimPipe** transport feeds multi-camera `1280×720` `I420`/`RGB3` frames directly into `freefall-rtc` and translates Skydive's computer-use actions (`computer.text`, `computer.click`, `computer.press`) into strictly bounded, single-primitive (`max_calls=1`) robot executions with structured receipts.

---

## Protocol-Level Integration

```mermaid
flowchart LR
    SIM["Simulator<br/>(RoboDojo / LIBERO / RoboCasa)"] --> HUD["Multi-Cam + HUD Canvas<br/>(1280x720 RGB3 / I420)"]
    HUD --> PIPE["SimPipe Binary Framing<br/>(stdin: I420/RGB3/EVNT | stdout: NDJSON)"]
    PIPE --> RTC["Rust freefall-rtc<br/>(WebRTC H.264/Opus + SCTP Stream-0 Reservation)"]
    RTC <-->|"Live 15 Hz Video & Ordered SCTP"| MODEL["Skydive Model"]
    RTC --> BRIDGE["SCTP Action Bridge<br/>(computer.text / hotkeys / click & cursor)"]
    BRIDGE --> EXEC["Single-Primitive Executor<br/>(AST Literal Parser, max_calls=1)"]
    EXEC --> RECEIPT["Structured Receipt + Live Frame Feedback<br/>(sim.result + pyrua.result + 15 Hz Frame)"]
    EXEC --> SIM
    RECEIPT --> PIPE
```

### 1. Continuous WebRTC Video + SCTP DataChannel vs. Multi-Turn HTTP

Conventional robot-use harnesses serialize static camera snapshots into multi-turn HTTP Chat Completions, coupling visual perception to discrete request-response round trips. `PyRUA-Skydive` moves the perception–action loop onto a continuous real-time media and control transport:

- **Decoupled 15 Hz media push**: A dedicated Python sender thread (`_transmit`) reads immutable published `1280×720` planar `I420` frames (converted via BT.601 limited-range Y + 2×2 box-downsampled U/V with zero JPEG round trip) and streams them at **15 Hz** into an OpenH264 H.264 `Sendonly` video track alongside an Opus track.
- **Low-latency ordered control**: Commands and execution receipts travel over a pre-negotiated, ordered **SCTP DataChannel** (ID `0`, empty label `""`), keeping live visual feedback decoupled from synchronous simulator stepping.

### 2. Headless `SimPipe` Binary Framing & `freefall-rtc` Bridge

The Rust adapter in `third_party/skydive-freefall` introduces `Mode::SimPipe` (`Capture::SimPipe`, `Input::Disabled`), eliminating any dependency on Wayland/X11 displays, desktop capture portals, or OS HID injection:

- **Framed `stdin` (Python → Rust)**: 4-byte magic tags multiplex raw video planes and control events on one pipe:
  - `I420` (`1,382,400` bytes) or `RGB3` (`2,764,800` bytes): fixed-size `1280×720` frames borrowed directly by `freefall-rtc` for OpenH264 encoding.
  - `EVNT` (`"EVNT"` + 4-byte big-endian length + UTF-8 JSON, up to `8,192` bytes; Python budgets `7,500` bytes per `input.text.append` and chunks oversized payloads into `pyrua.result.part` base64 segments).
- **NDJSON `stdout` (Rust → Python)**: emits `ready`, encoder-confirmed frame notices (`frame` / `skipped`), and deduplicated `action` dispatches (`command_id`, `frame`, `command`).
- **Latest-frame non-blocking transport**: `session/sim_pipe.rs` keeps at most one frame in flight and drops superseded frames (`skipped: superseded`), guaranteeing that control receipts (`sim.result` / `EVNT`) never stall behind video backpressure.
- **Offline WebRTC loopback**: `freefall-rtc` ships a local two-peer bridge (`bridge/loopback.rs`, `bridge/video.rs`) that runs real local ICE/DTLS/SCTP negotiation and real H.264 RTP packetization, depacketization, and decoding—enabling full-stack self-tests (`--sim-loopback` / `offline_selftest.sh`) with no external signaling or account credentials.

### 3. `webrtc-sctp` Stream 0 Reservation Patch

Skydive establishes its control channel on pre-negotiated **SCTP Stream 0** (`""`). Without reserving stream 0 before the SCTP read loop begins, an early remote `session.created` message arriving immediately after handshake can race with local DataChannel stream registration.

`scripts/skydive/build_freefall.sh` pins and SHA-256-verifies `webrtc-sctp-0.17.4.crate`, then applies Freefall's `reserve-stream-zero.patch` at build time so stream 0 is reserved deterministically before any inbound packet is processed.

### 4. Lossless Computer-Action → Robot-Primitive Mapping & Strict `max_calls=1` Loop

`HudCanvas` tiles all active robot cameras full-bleed onto a `1280×720` canvas with even seams for 4:2:0 chroma subsampling (for example, 3 cameras map to `(0, 0, 720, 720)` plus two `560×360` tiles on the right). The same `Region` geometry drives the prompt layout, frame compositor, and pixel-to-camera click decoder:

| Skydive Action | Mapping in `SkydiveRuntime` | Semantics |
| :--- | :--- | :--- |
| `computer.text` | `parse_call(text, tools)` (`max_calls=1`) | AST-validated single call against the live `RobotBase` API (`locate`, `segment`, `back_project`, `move_to`, `set_gripper`, `home`, `state`, `task`, `finish`). Finite scalar/sequence literals only; signature-bound; chained calls like `state(); home()` are rejected atomically. |
| `computer.click(x, y)` | `HudCanvas.camera_pixel(x, y)` → `back_project(row, col, camera)` | Maps a 720p canvas pixel back to exact camera `(row, col)` and depth, returning surface `xyz_m` in metres. |
| `computer.press` | Hardware-style shortcuts | `S` → `state()`; `H` / `Home` → `home('both' \| 'right')`; `E` / `D` → right gripper open / close; `Q` / `A` → left gripper open / close (bimanual robots). |
| `computer.move` / `hover` / `ink` | Cursor & annotation handlers | Tracks absolute/relative cursor coordinates; `ink` is acknowledged as visual annotation only. |

Every incoming `computer.commands` batch is deduplicated by `command_id` in Rust (`SimBridgeBackend`) and gated on an explicit `oneshot` confirmation:

1. Python executes **exactly one** primitive (`max_calls=1`) on the simulator thread.
2. Python immediately sends `sim.result` (`command_id`, `succeeded`) so Rust emits the SCTP protocol acknowledgment.
3. Python sends a structured `pyrua.result` JSON receipt over `input.text.append` (`status` ∈ `SUCCESS` / `ERROR` / `BLOCKED` / `MISSED` / `EMPTY` / `TRUNCATED`, `results`, optional `xyz_m`, compact updated `state`) and publishes the post-action frame to the 15 Hz video stream.

`SUCCESS` reports call-level execution only; episode success is determined solely by the benchmark environment evaluator (`result.json` → `environment_success`).

### 5. `PyRUA-Coder` vs. `PyRUA-Skydive`

| Dimension | `PyRUA-Coder` (`--runtime openai`) | `PyRUA-Skydive` (`--runtime skydive`) |
| :--- | :--- | :--- |
| **Transport Protocol** | Turn-based HTTP Chat Completions (`previous_response_id` reuse) | Live WebRTC (15 Hz H.264 video + Opus) + ordered SCTP DataChannel (Stream 0) |
| **Visual Input** | Discrete per-turn image snapshots | Continuous `1280×720` multi-camera `I420`/`RGB3` video stream (`HudCanvas`) |
| **Action Representation** | Multi-line Python code + RCR against `robo` | Native computer-use actions (`computer.text`, `click`, `press`) → single `RobotBase` primitive |
| **Execution Granularity** | Multi-call Python turn inside sandbox | Strict single-primitive closed loop (`max_calls=1`) with AST literal validation |
| **Feedback Mechanism** | Turn output text + next-turn snapshots | Ordered two-stage receipt (`sim.result` + `pyrua.result` JSON) + live 15 Hz video update |
| **Shared Harness Layer** | `RobotBase` primitives, task cards, SAM3, simulators, and evaluators | Identical `RobotBase` primitives, task cards, SAM3, simulators, and evaluators |

---

## Quick Start

### Prerequisites

Linux, Python 3.11+, a recent stable Rust toolchain (Rust 2024 edition), C/C++ build tools, and FFmpeg (with `libx264` for video recording). See the full Debian/Ubuntu dependency list in [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md#安装).

### 1. Clone, Build Freefall SimPipe & Run Offline Self-Test

```bash
git clone --single-branch -b Skydive https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean

python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'

# Fetches pinned Freefall + webrtc-sctp, verifies SHA-256, applies patches, and builds release binaries
scripts/skydive/build_freefall.sh --fetch

# Local WebRTC loopback self-test (no account or network signaling required)
scripts/skydive/offline_selftest.sh
```

The offline self-test streams a synthetic RGB-D scene through a local two-peer WebRTC loopback and verifies OpenH264 decoding, click back-projection, action dispatch, and SCTP receipts.

### 2. Sign In for Online Sessions

Install [Codex CLI](https://github.com/openai/codex) and authenticate with a Skydive-enabled ChatGPT account (no `PyRUA-Coder` model endpoint is needed):

```bash
export PATH="$PWD/third_party/skydive-freefall/target/release:$PATH"
freefall --login
```

> Tip: Append `--skydive-loopback` to any `pyrualean play` command to launch the simulator, verify one loopback `state()` observation, and exit without signing in.

### 3. Run Simulations (LIBERO / RoboDojo / RoboCasa365)

Before using `segment` or `locate` in LIBERO or RoboCasa365, start the shared SAM3 service on an NVIDIA GPU terminal (accept the [SAM3 checkpoint license](https://huggingface.co/facebook/sam3) and run `hf auth login` first):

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

- **RoboDojo** (Conda Isaac Sim + XPolicyLab policy environment; SAM3 runs in-process)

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

Every run writes `skydive_events.jsonl` (per-command receipts), `calls.jsonl` (underlying tool calls), `timeline.json`, `skydive.mp4` (decision frames), and `skydive_steps.mp4` (simulator steps). See [`docs/skydive/RECIPE.md`](docs/skydive/RECIPE.md) and [`install/README.md`](install/README.md) for full RoboCasa365 setup, prompt inspection (`pyrualean prompt`), and comparison video tools.

---

## Extending to Real Robots

This branch ships ready-to-run simulation suites (LIBERO, RoboDojo, and RoboCasa365). Because the entire Skydive pipeline (`HudCanvas` → `SimPipe` → `freefall-rtc` → `SkydiveRuntime`) interacts strictly through the `RobotBase` contract (`CAMERAS`, `ARMS`, `image()`, `state()`, `back_project()`, and motion/gripper primitives), community developers can reuse the exact same `SimPipe` binary transport and single-primitive action bridge to connect physical robots:

1. Implement a `RobotBase` subclass backed by your real robot controller, safety guards, and calibrated RGB-D camera streams.
2. Feed synchronized camera frames into `HudCanvas` (`1280×720` `I420`/`RGB3`) and pass the robot instance to `run_skydive_agent(...)`.
3. Reuse `SkydiveRuntime`'s `max_calls=1` AST literal parser, pixel-to-3D `back_project` click decoder, and ordered `sim.result` / `pyrua.result` receipt loop without modifying the Rust WebRTC bridge.

---

## Acknowledgements

We gratefully acknowledge the open-source projects referenced for Skydive protocol integration:

- **[Freefall](https://github.com/colonelpanic8/freefall/tree/ddb6e899aea7ecb4f1964348f37c77e47e961743)** by Ivan Malison ([MIT License](third_party/skydive-freefall/LICENSE)) — for its Skydive protocol documentation and Rust WebRTC client architecture upon which `SimPipe` is built.
- **[WebRTC.rs](https://github.com/webrtc-rs/webrtc) (`webrtc-sctp`)** ([MIT License](third_party/skydive-freefall/LICENSE-webrtc-sctp)) — together with Freefall's Stream 0 reservation patch (`reserve-stream-zero.patch`).

---

## License

Released under the [Apache-2.0 License](LICENSE). See [NOTICE](NOTICE) for full third-party attribution.
