<div align="center">

# PyRUA-Coder 1.0

### Towards a Real-Time Open-World Robot-Use Agent

<p>
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/coder/"><img src="https://img.shields.io/badge/Project-Page-8C0000.svg" alt="Project Page"></a> &ensp;
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/arXiv-2612.17172-b31b1b.svg" alt="arXiv 2612.17172"></a> &ensp;
  <a href="https://pyrua-coder-api.pku-dagroup.com/"><img src="https://img.shields.io/badge/API-PyRUA--Coder%201.0-1f4e8c.svg" alt="PyRUA-Coder 1.0 API"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a> &ensp;
  <a href="#community"><img src="https://img.shields.io/badge/WeChat-Community-07C160?logo=wechat&logoColor=white" alt="WeChat community group"></a>
</p>

</div>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="PyRUA-Coder 1.0">
</p>

## About

PyRUA-Coder 1.0 is a 27B robot-use agent, built on Qwen3.8-27B and trained only in simulation.
It acts by writing Python against a single Robot API, and Residual Contextual Reasoning (RCR),
line-level annotations that carry the task-relevant context its code does not express, takes the
place of a long chain of thought.

- **Real-Time**: about 1 s per turn on a single 48 GB RTX 4090.
- **Open-World**: zero-shot on unseen tasks, environments, objects and embodiments, including an
  unseen physical dual-arm Franka.

This branch releases its harness. The model is served through the
[PyRUA-Coder API](https://pyrua-coder-api.pku-dagroup.com/).

## News

- [2026/12/12] We open the PyRUA-Coder 1.0 (27B) API at
  [pyrua-coder-api.pku-dagroup.com](https://pyrua-coder-api.pku-dagroup.com/) and release its harness.

## Demos

Zero-shot on an unseen dual-arm Franka, whole runs sped up as marked:

<table>
<tr>
<td align="center" valign="top"><img src="assets/real/copy-painting.gif" width="172" alt="Copy Painting"><br><b>Copy Painting</b><br><sub>40×</sub></td>
<td align="center" valign="top"><img src="assets/real/toy-sorting.gif" width="172" alt="Toy Sorting"><br><b>Toy Sorting</b><br><sub>60×</sub></td>
<td align="center" valign="top"><img src="assets/real/clutter-search.gif" width="172" alt="Clutter Search"><br><b>Clutter Search</b><br><sub>30×</sub></td>
<td align="center" valign="top"><img src="assets/real/chemistry.gif" width="172" alt="Chemistry Experiment"><br><b>Chemistry Experiment</b><br><sub>20×</sub></td>
</tr>
<tr>
<td align="center" valign="top"><img src="assets/real/block-arrangement.gif" width="172" alt="Block Arrangement"><br><b>Block Arrangement</b><br><sub>10×</sub></td>
<td align="center" valign="top"><img src="assets/real/goal-stacking.gif" width="172" alt="Goal-Image Stacking"><br><b>Goal-Image Stacking</b><br><sub>20×</sub></td>
<td align="center" valign="top"><img src="assets/real/towel-folding.gif" width="172" alt="Towel Folding"><br><b>Towel Folding</b><br><sub>20×</sub></td>
<td align="center" valign="top"><img src="assets/real/desk-tidying.gif" width="172" alt="Desk Tidying"><br><b>Desk Tidying</b><br><sub>30×</sub></td>
</tr>
</table>

In simulation, with this release:

<table>
<tr>
<td align="center" valign="top"><img src="assets/sim/libero.gif" width="240" alt="LIBERO"><br><b>LIBERO</b></td>
<td align="center" valign="top"><img src="assets/sim/libero-pro.gif" width="240" alt="LIBERO-PRO"><br><b>LIBERO-PRO</b></td>
<td align="center" valign="top"><img src="assets/sim/robodojo.gif" width="240" alt="RoboDojo"><br><b>RoboDojo</b></td>
</tr>
<tr>
<td align="center" valign="top"><img src="assets/sim/robotwin-burger.gif" width="240" alt="RoboTwin 2.0"><br><b>RoboTwin 2.0</b> <sub>(unseen)</sub></td>
<td align="center" valign="top"><img src="assets/sim/robotwin-hammer.gif" width="240" alt="RoboTwin 2.0"><br><b>RoboTwin 2.0</b> <sub>(unseen)</sub></td>
<td align="center" valign="top"><img src="assets/sim/robolab.gif" width="240" alt="RoboLab-120"><br><b>RoboLab-120</b> <sub>(unseen)</sub></td>
</tr>
</table>

## Getting Started

For a CPU-only harness with RoboDojo, use the [Chansey backend](eval/chansey/README.md).
Chansey runs the simulator, RGB-D cameras, perception and checker. Choose
[MuJoCo](eval/chansey/README.md#mujoco-development-episodes) for CPU stacking
development or Isaac Sim with SAM3 for official RoboDojo verdicts.
The instructions below use local simulators.

Sign in at [pyrua-coder-api.pku-dagroup.com](https://pyrua-coder-api.pku-dagroup.com/) with
GitHub and create an API key. The harness runs the simulator and SAM3 on your machine and asks the
API for the code to run. You need Linux with an NVIDIA GPU (about 7 GB free for SAM3), Python 3.11
(`install/sam3.sh` and `install/libero.sh` take `PYTHON=`, for example `PYTHON=$(uv python find 3.11)`
after `uv python install 3.11`) and the SAM3 checkpoint, which Hugging Face gates; see
[install/README.md](install/README.md).

```bash
git clone -b Coder --single-branch https://github.com/DAGroup-PKU/PyRUA-Lean.git && cd PyRUA-Lean

# terminal 1: SAM3, the segmentation model behind robo.locate
bash install/sam3.sh envs/sam3 && source envs/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0    # ready at "serving on http://127.0.0.1:8455"

# terminal 2, in PyRUA-Lean: check the API, then run the LIBERO benchmark through it
export PYRUA_CODER_API_KEY=<your key>
bash install/libero.sh envs/libero && source envs/libero/pyrua-libero.env
python serve/check_server.py --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
    --api-key-env PYRUA_CODER_API_KEY
python eval/run.py --bench libero --out runs/libero --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
    --api-key-env PYRUA_CODER_API_KEY --sam3 127.0.0.1:8455 --slots "0:8"
python eval/summarize.py runs/libero
```

`check_server.py` sends the harness's first LIBERO request and prints `OK: 7629 prompt tokens` when
the API renders it as in training. The API serves requests built by this harness; other prompts are
refused. An account runs up to 8 requests at a time; for more calls, contact ruiyangsi0329@gmail.com.
`summarize.py` prints the success rate next to the paper's run on the same cells (LIBERO: 88.5% of
200). The simulators of the other benchmarks are installed as in [install/README.md](install/README.md).

### Incremental uploads for the hosted PyRUA-Coder API

Response ID reuse is a **PyRUA-specific extension** to Chat Completions. The evaluation harness
enables it automatically only for `https://pyrua-coder-api.pku-dagroup.com/v1`. No extra flag is
needed. Local vLLM, SGLang and other endpoints keep sending the full history by default.

The harness sends the first turn with `store: true`. The API temporarily caches the conversation.
Later turns send the new observation and the last reply's ID as `previous_response_id`.
The harness keeps the full transcript locally and resends it once if the ID expires.
This reduces upload traffic. The complete conversation still counts toward the context limit.

- To disable reuse, set `export PYRUA_REUSE_RESPONSES=0` before running the harness.
- Only use `export PYRUA_REUSE_RESPONSES=1` for a deployment implementing the same extension.
- Run `unset PYRUA_REUSE_RESPONSES` to restore automatic selection.

Streaming, thinking and multi-choice requests keep their original format.

### Timing and queueing

Every reply of the API says where its time went on the server (`pyrua_timing`): when the request
arrived, when the model started and finished, the seconds it waited in line (`queue_s`) and the
model's seconds (`inference_s`). Client latency also includes image uploads and network overhead.
`run.py` prints the split per episode, `summarize.py` totals it, and the console at
[pyrua-coder-api.pku-dagroup.com](https://pyrua-coder-api.pku-dagroup.com/) shows the model's recent
speed. When the server is busy, requests wait in a line shared fairly between accounts, and `run.py`
says so.

## Supported Environments

| Environment | Robot | Simulator | Evaluation |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Franka Panda | MuJoCo | in domain |
| [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | Franka Panda | MuJoCo | in domain |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) | dual-arm ARX-X5 | Isaac Sim | in domain |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) | dual-arm Aloha-AgileX | SAPIEN | zero-shot |
| [RoboLab-120](https://github.com/NVlabs/RoboLab) | Franka Panda with a Robotiq gripper | Isaac Sim | zero-shot |

## Repository Structure

```text
src/pyrualean/   the harness: prompt, agent loop, Python sandbox, Robot API, stations
serve/           check_server.py, the check that an endpoint renders prompts as in training
                 (the SGLang scripts next to it serve the checkpoint, which is not released)
eval/            benchmark protocols, runner and summary
install/         environment scripts for SAM3 and the simulators
integrations/    XPolicyLab policies for RoboDojo's and RoboTwin's evaluation clients
tests/           unit tests (pytest)
```

Not included: the model weights (the model is served through the API), the training code and data,
the real-robot station, and the FP8 serving stack behind the 1 s turns.

## Acknowledgment

PyRUA-Coder is built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and uses
[SAM3](https://github.com/facebookresearch/sam3) for segmentation. Its robot classes follow the
tool schemas of [RPent](https://github.com/RLinf/RPent), and it is evaluated through
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) and the benchmarks above.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the third-party software this
release builds on.

## Citation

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

## Community

Join the PyRUA community group on WeChat (the code is renewed every week):

<p align="center">
  <img src="assets/wechat-group.jpg" width="240" alt="PyRUA community WeChat group">
</p>
