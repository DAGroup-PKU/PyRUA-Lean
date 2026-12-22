# Quick Start

Install [`pyrualean` from PyPI](https://pypi.org/project/pyrualean/). Version **0.1.0**
includes Lean and PyRUA-Coder 1.0. You can inspect the robot API and preview an evaluation
before setting up a simulator or a model account.

## 1. Install Lean

Start in an empty directory with Python 3.10 or newer. Choose Python 3.11 if you also plan to try Uni.
These examples use a POSIX shell. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`
in PowerShell.

=== "pip"

    ```bash
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install pyrualean
    ```

=== "uv"

    ```bash
    uv venv --python 3.11
    source .venv/bin/activate
    uv pip install pyrualean
    ```

Run these commands in the activated environment.

```bash
pyrualean --version
pyrualean doctor
pyrualean list robots
pyrualean api
```

The first command prints `0.1.0` for this release. The doctor reports the active interpreter
and package versions. The robot list includes `libero` and `uni_gripper`. The API describes
what a Lean policy can call on `robo`. To read the generation instructions, run
`pyrualean prompt --system-only`.

!!! tip "If the command is missing"
    Run `python -m pyrualean doctor` in the same environment you installed into.
    If you used the standalone Coder branch, create a fresh environment. That branch also
    installed under the name `pyrualean`.

## 2. Preview two benchmark episodes

Add the Coder dependencies to the same environment. With uv, use `uv pip install` for the first line.

```bash
python -m pip install 'pyrualean[coder]'
pyrualean coder doctor
pyrualean coder list benchmarks
pyrualean coder eval --bench libero --limit 2 --dry-run
```

The preview returns JSON with `"count": 2`. Look for `libero_spatial_t0_s40` and
`libero_spatial_t1_s40` in the list. No simulator starts, no files are written and no API calls
are made. The [five protocols](../robots/coder.md#prepare-the-simulator) contain 1,755 episodes.

## 3. Choose a model or simulator

=== "Hosted Coder"

    Set `PYRUA_CODER_API_KEY` in your environment using your [team service](https://pyrua-coder-api.pku-dagroup.com/) key.

    ```bash
    pyrualean coder check-server
    ```

    The check sends a prompt, two synthetic images and tool definitions. The service should count
    7,629 prompt tokens. It requests one output token and can consume quota.

=== "Your own model"

    Start a vision model with an OpenAI-compatible Chat Completions endpoint and function calling.
    Replace the URL and model name with those served by your endpoint.

    ```bash
    pyrualean coder check-server --base-url http://127.0.0.1:8000/v1 --model my-model
    ```

    This sends a test request. For authentication, add `--api-key-env MY_MODEL_KEY` and set that
    variable in the shell. Custom URLs receive no credentials by default. Use the same flags
    for `coder play` and `coder eval`. When serving the Coder checkpoint yourself, add
    `--wire-format coder` to use its training template.

=== "Simulation only"

    Use a fresh Python 3.11 environment with MuJoCo rendering available. On a headless Linux
    host, configure EGL or OSMesa first. No model key is needed.

    ```bash
    python -m pip install 'pyrualean[uni,robouse]'
    pyrualean doctor --profile robouse
    pyrualean probe --robouse-task libero-style/libero-push-block-to-pad \
      --seed 0 --out runs/first-probe
    ```

    Open `runs/first-probe/probe.json`. For this task, `front` and `top` should each report
    `[320, 320, 3]` and `steps` should be `2`. The probe holds the arm still, so the block
    stays in place and `task_success` is `false`. A zero exit code means the probe passed.
    Choose a fresh output directory for every probe. Continue with [Uni simulations](../robots/uni.md).

## 4. Run an agent

Each simulator needs its own assets and environment. The wheel includes the command line,
robot interfaces and Coder protocols. Install the simulator and perception services separately.
Run model-written Python in an isolated environment with only the resources the task needs.

| Goal | Guide | Result |
| --- | --- | --- |
| Run one Coder episode or a resumable batch | [Prepare LIBERO and SAM3, then run Coder](../robots/coder.md#run-an-episode-or-a-subset) | `result.json` for one run or `rows.jsonl` for a batch |
| Run a Lean policy through Uni | [Direct and Clean](../robots/uni.md#start-with-mujoco) | RGB observations and the simulator verdict |
| Reproduce the Lean paper example | [LIBERO-PRO with RPent](rpent.md) | A video, code cells and the success check |
| Use the official RoboDojo evaluation client | [RoboDojo on XPolicyLab](../robots/robodojo.md) | Native RoboDojo scores and episode logs |

To install Lean, Coder and the Uni simulation dependencies together, run
`python -m pip install 'pyrualean[uni,robouse,coder]'` in a Python 3.11 environment. See the [CLI reference](../guide/cli.md) for options and the [robot catalog](../robots/index.md)
for simulator-specific requirements.
