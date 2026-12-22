# PyRUA-Lean

Write a robot policy as a Python function and evaluate it against a simulator's
native success criterion. PyRUA-Lean provides the robot API, command line,
agent loop and episode logs.

[Documentation](https://dagroup-pku.github.io/PyRUA-Lean/docs/) ·
[Source and examples](https://github.com/DAGroup-PKU/PyRUA-Lean) ·
[Project](https://dagroup-pku.github.io/PyRUA-Lean/)

## Explore offline

Python 3.10 or newer is required. The core package has no runtime dependencies.

```bash
python -m pip install pyrualean
pyrualean doctor
pyrualean list robots
pyrualean api
pyrualean prompt --system-only
```

## PyRUA-Coder

Use the same CLI for the Lean and Coder harnesses. The Coder extra adds
the dependencies for multimodal Chat Completions, robot observations and
XPolicyLab. Run these checks offline.

```bash
python -m pip install 'pyrualean[coder]'
pyrualean coder doctor
pyrualean coder list benchmarks
pyrualean coder eval --bench libero --limit 2 --dry-run
```

With `PYRUA_CODER_API_KEY` set, `pyrualean coder check-server` sends a small
test request to the team service. For a custom vision model with function calling,
use `pyrualean coder check-server --base-url http://127.0.0.1:8000/v1 --model my-model`.
Pass `--api-key-env MY_MODEL_KEY` if it requires authentication. The same options
work for `coder play` and `coder eval`. Simulator environments, model weights
and SAM3 require separate setup. See the [Coder guide](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/coder/).

## Run a simulation

Use a fresh Python 3.11 environment and a working MuJoCo rendering backend.
On headless Linux, configure EGL or OSMesa before running the probe.

```bash
python -m pip install 'pyrualean[uni,robouse]'
pyrualean doctor --profile robouse
pyrualean list tasks --json > tasks.json
pyrualean probe --robouse-task libero-style/libero-push-block-to-pad --out runs/check
```

The probe consumes one fresh episode and records RGB frames, two hold steps
and the simulator verdict. It needs no model or API key. A stationary arm is
expected to leave this push task unsolved. Use a new output directory per run.

`pyrualean play --help` lists planner options for Codex, Claude and
OpenAI-compatible providers. The model runs Python code. Use an isolated
environment with access only to resources needed for the task.

RPent stacks, simulator assets, native workers and the GenieSim IK wheel
require separate installation. For RoboUniverse and Gymnasium Robotics Fetch
tasks with a locked gripper, install the [tested Uni source revision](https://github.com/Open-RUA/uni-robot-agent/tree/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8)
in the host and service environments after installing the Uni extra. The
public wheel and this source revision share the same version number.

```bash
python -m pip install --force-reinstall --no-deps 'uni-robot-agent[benchmarks] @ git+https://github.com/Open-RUA/uni-robot-agent.git@4736d8848c5f2b6ee12eaac4bd69ffd69044ada8'
```

PyRUA-Lean is licensed under Apache-2.0. The included GenieSim G2 description
files use MPL-2.0. See NOTICE for details. Simulator and dataset terms apply separately.
