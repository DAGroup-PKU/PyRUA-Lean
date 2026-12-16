# PyRUA-Skydive

用实时视频控制机器人仿真。`Skydive` 分支沿用 [PyRUA-Coder](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) 的仿真环境、任务卡、动作原语和评测器，新增 `--runtime skydive`。默认的 `openai` 模式仍可用。

仿真相机画面经 Freefall 编码为 WebRTC 视频。Skydive 通过 SCTP 数据通道下发动作，Python 每次只执行一个原语（`max_calls=1`），再回传结果和最新状态。任务是否成功由仿真环境判定。

## 快速开始

Linux、Python 3.11、近期稳定版 Rust、C/C++ 构建工具、FFmpeg 和系统开发库，见[安装清单](docs/skydive/RECIPE.md#安装)。

```bash
git clone --single-branch -b Skydive https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'
scripts/skydive/build_freefall.sh --fetch
scripts/skydive/offline_selftest.sh
```

自检使用本地 WebRTC 回环，无需账号。在线运行需安装 Codex CLI，用已开通 Skydive 的 ChatGPT 账号完成 `freefall --login`。无需配置 Coder 模型端点。

```bash
export PATH="$PWD/third_party/skydive-freefall/target/release:$PATH"
freefall --login
bash install/libero.sh envs/libero
source envs/libero/pyrua-libero.env
pyrualean play --runtime skydive --robot libero_xpl \
  --suite libero_spatial_swap --task 0 --seed 0 --out runs/libero
```

使用 `segment` 或 `locate` 前启动 SAM3。[运行手册](docs/skydive/RECIPE.md) 提供 SAM3、RoboDojo、LIBERO 和 RoboCasa 的完整命令，以及离线回环、协议和录像说明。

## Acknowledgements

感谢 Ivan Malison 的 [Freefall](https://github.com/colonelpanic8/freefall/tree/ddb6e899aea7ecb4f1964348f37c77e47e961743)（[MIT](third_party/skydive-freefall/LICENSE)）。本分支基于其 Skydive 协议说明和 Rust 客户端实现 SimPipe，并沿用其针对 [WebRTC.rs](https://github.com/webrtc-rs/webrtc) `webrtc-sctp` 的流 0 预留补丁（[MIT](third_party/skydive-freefall/LICENSE-webrtc-sctp)）。

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE)
