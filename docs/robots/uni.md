# Uni simulations

Use `pyrualean play --robot uni_gripper` to run a Lean policy in a
[Uni](https://github.com/Open-RUA/uni-robot-agent/tree/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8)
gripper simulation. The native simulator owns the task, physics, step limit and
evaluation. Lean owns the agent loop, Python execution, observations and ledger.
Each invocation consumes one fresh episode. Hybrid and physical hardware are out of scope.

## Start with MuJoCo

Use a fresh Python 3.11 or 3.12 environment with working MuJoCo rendering. On headless Linux,
configure EGL or OSMesa first. Choose a new output directory for each invocation.

```bash
python -m pip install 'pyrualean[uni,robouse]'
pyrualean doctor --profile robouse
pyrualean list integrations
pyrualean list tasks --json > uni-tasks.json
pyrualean probe --robouse-task libero-style/libero-push-block-to-pad \
  --seed 0 --out runs/tabletop-probe
```

For source installs, run `python -m pip install -e '.[uni,robouse]'` from the repository root.
Later examples using `requirements/` or `examples/` assume a [source checkout](https://github.com/DAGroup-PKU/PyRUA-Lean).
The core package supports Python 3.10. Uni requires Python 3.11 or newer.
The offline doctor reports installed package versions for the current interpreter.
It does not boot a simulator or check graphics, game assets or other interpreters.
Use `--json` for automation. A failed dependency check exits with code 1.

The public Uni 0.2.0 wheel lacks RoboUniverse and the locked-gripper fix for
Gymnasium Robotics Fetch Push and Reach. For those tasks install the tested
source revision in the host and service environments. Both builds report 0.2.0.

```bash
python -m pip install --force-reinstall --no-deps -r requirements/uni-source.txt
```

For `play`, a Uni source option selects `--robot uni_gripper` and defaults to
`--arm cells`. Supply `--arm program` to use whole programs. Explicit robot and
arm arguments remain supported. For RPent, keep specifying `--arm`.

The probe needs no model or API key. It captures RGB, holds for two control commands,
checks step accounting and camera coverage, rejects uniform RGB frames,
then reads the verdict. Expect
`task_success=false` for an untouched push task. A setup or protocol error exits
with a nonzero code. Inspect `runs/tabletop-probe/probe.json` for camera and step checks.

To run a planner with a configured OpenAI-compatible endpoint,
set `OPENAI_API_KEY`, `BASE_URL` and `MODEL` in your shell.

```bash
pyrualean play --robot uni_gripper --arm cells --tool-profile direct \
  --robouse-task libero-style/libero-push-block-to-pad --seed 0 \
  --runtime openai --base-url "$BASE_URL" --model "$MODEL" --out runs/tabletop-play
```

The default profile is `direct`. Pass `--tool-profile clean` for a smaller action
set. Both profiles supply `robo.state()`, `robo.image(camera)`, `robo.show(camera)`,
`robo.capture()`, `robo.hold(steps)` and `robo.move(targets)`. Direct also has
`robo.grasp(arms)`, `robo.release(arms)` and, when available, `robo.locate(...)`.
The task card lists the actual camera names and available localization methods.
For Direct only, use `--depth` on a local server that provides depth, or
`--sam3-endpoint` with a prepared SAM3 HTTP URL. Use a fresh RGB server for Clean.

```python
scene = robo.capture()
arm = next(iter(scene.arms))
pose = list(scene.arms[arm]["pose"])
pose[2] += 0.02
motion = robo.move([{"arm": arm, "pose": pose, "gripper": 1.0}], profile="precision")
print(motion.state.step, motion.feedback)
```

Targets are absolute world-frame grasp poses in metres and fixed XYZ radians.
Gripper commands range from 0 (closed) to 1 (open). For calibrated arms, Lean
scales this to the maximum pad gap for each arm. Supply `gripper_opening_m`
for an explicit metric gap on those arms. Omitting the opening retains the
command. Use one target per arm in a simultaneous move. A motion may advance
several native steps. Historical state and images exist at recorded steps only.

## Choose the simulator

Choose exactly one of `--robouse-task`, `--native-config` or `--env-url`.
Local launches bind a child process on loopback. Use `--env-python` for a
separate service interpreter with the same Uni revision installed. Use
`--worker-python` for the additional RoboUse worker. Native assets and simulator
installations remain external.

| Integration | Local selection | Native requirements |
|---|---|---|
| `robouse` | Bundled path or absolute task directory via `--robouse-task` | RoboUse 0.4.1 and the matching backend |
| `libero_plus` | `--suite libero_spatial --task 0` | Pinned Plus checkout, assets, Wand and ImageMagick |
| `libero_pro` | `--suite libero_spatial_swap --task 0` | Pinned PRO checkout, matching BDDL and initial states |
| `calvin` | `--task open_drawer` | PyBullet and paired native and benchmark roots |
| `robotwin` | `--suite demo_clean --task beat_block_hammer` | Linux, SAPIEN, motion planners and RoboTwin assets |
| `rmbench` | `--suite demo_clean --task press_button` | Linux, SAPIEN, CuRobo and RMBench assets |
| `robodojo` | Native task ID, seed 0 | Isaac Sim, native root, layout and its SHA-256 |
| `robolab` | Native task ID | Headless Isaac Lab with RoboLab, RGB only |
| `robouniverse` | Prepared URL only, Direct | Uni source revision, external Harbor episode and evaluator |

### Prepared service

Install just `.[uni]` in the Lean host. Start a fresh
[Uni service](https://github.com/Open-RUA/uni-robot-agent/blob/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/docs/integrations.md)
in its native runtime, then point Lean at the service URL. The service can run
on another machine behind a tunnel. Keep credentials out of URLs. Optional
`--task`, `--suite`, `--seed` and `--run-id` assert identity before any motion.

```bash
pyrualean probe --integration robotwin --env-url http://127.0.0.1:18783 \
  --suite demo_clean --task beat_block_hammer --seed 1 --out runs/twin-probe
```

For `play`, use the same source arguments in place of `--robouse-task`. Restart
the service after the probe. Lean closes its session and leaves ownership of
an external service with the caller.

### RoboUse backends

The pinned admission rules accept 390 bundled task directories. Of these,
224 use the main MuJoCo runtime, 130 use stock LIBERO, 24 use RoboCasa and 12
use ManiSkill CPU. The catalog also lists 20 external GPU IDs (12 ManiSkill,
3 Genesis and 5 Isaac Lab Factory). These IDs need real task directories.
Catalog admission alone gives no evidence of execution or success.

| Backend | Example path for `--robouse-task` |
|---|---|
| Tabletop | `libero-style/libero-push-block-to-pad` |
| MetaWorld | `metaworld/metaworld-assembly` |
| Gymnasium Robotics Fetch | `gymrobotics/gymrobotics-fetch-push-s0` |
| Kitchen | `kitchen/kitchen-bottom-burner` |
| robosuite | `robosuite/robosuite-lift-panda` |
| Menagerie | `menagerie/menagerie-aloha-clutter-retrieval` |
| Composed | `composed/bimanual-relay--aloha-2--tabletop--s4` |
| Stock LIBERO | `libero/libero-spatial-0` |
| ManiSkill CPU | `maniskill/maniskill-pick-cube` |
| RoboCasa | `robocasa/robocasa-close-drawer-kitchen10` |

For Menagerie and composed tasks run
`robouse fetch-assets --robot franka_emika_panda --robot aloha`.
Stock LIBERO needs a separate service with robosuite 1.4.0, hf-libero 0.1.4,
assets and `LIBERO_CONFIG_PATH`. RoboCasa needs its own worker as described below.
Other MuJoCo tasks use robosuite 1.5.2.
The macOS LIBERO launcher selects offscreen CGL in the child process.
See the [pinned runtime recipes](https://github.com/Open-RUA/uni-robot-agent/tree/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/uni_robot_agent/integrations/robouse/recipes)
for worker dependencies and assets. For a prepared worker on Linux, run

```bash
pyrualean probe --robouse-task maniskill/maniskill-pick-cube \
  --worker-python /opt/maniskill/bin/python --out runs/maniskill-probe
pyrualean probe --robouse-task /data/tasks/factory-peg-insert \
  --worker-python /opt/factory/bin/python --out runs/factory-probe
```

### RoboCasa when Box is unreachable

Use a dedicated Python 3.11 worker with RoboUse 0.4.1 and Uni installed.
The [RoboCasa recipe](https://github.com/Open-RUA/uni-robot-agent/blob/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/uni_robot_agent/integrations/robouse/recipes/robocasa.toml)
pins RoboCasa to `2ce1aecdd76e29b52d32fdb160436c5a3e230b07` and robosuite to
`5ce6643f3092639d08f7b0f90ed1c6a84f50552c`. Install both checkouts in
editable mode in that worker and use the numerical package versions in the recipe.
Point `--root` at the RoboCasa checkout imported by the worker.

Run the following commands from the Lean environment with the Uni extra.
The installer can fetch the three ZIPs (1.86 GB total) from a
[pinned public mirror](https://huggingface.co/datasets/twilighted/Robocasa365-Assets/tree/605c647591fd95911a805ce09001fa53aacb50ed).
It checks the SHA-256 values from Uni before extraction and refuses to replace
conflicting files. Keep the archive directory to reuse it across checkouts.

```bash
pyrualean setup robocasa --root /opt/src/robocasa \
  --archive-dir /data/robocasa-zips --endpoint https://huggingface.co
pyrualean probe --robouse-task robocasa/robocasa-close-drawer-kitchen10 \
  --worker-python /opt/casa/bin/python --out runs/casa-direct
```

For offline installation omit `--endpoint` and supply `textures.zip`,
`fixtures.zip` and `lightwheel.zip` (also accepted as `objects.zip`) in
`--archive-dir`. The objects archive belongs under `robocasa/models/assets/objects/`.
An HTTPS Hugging Face mirror that supports byte ranges, such as
`https://hf-mirror.com`, can also serve as the endpoint. Repeat the installer
command to resume interrupted downloads. Run the probe again with
`--tool-profile clean --out runs/casa-clean` to exercise Clean.

To check native success through `play`, run the fixed kitchen 1 kettle-lid
trajectory in both profiles. This test uses a local chat fixture and seed 0.

```bash
PYRUALEAN_TEST_ROBOUSE=1 PYRUALEAN_ROBOCASA_PYTHON=/opt/casa/bin/python \
  python -m pytest -q tests/test_uni_play.py -k robocasa_close_kettle_lid
```

### Linux GPU checks

Install the pinned Uni package in the service and worker environments so that
RoboUse can discover the worker entry point. A source tree on `PYTHONPATH`
alone does not register it. The ManiSkill CPU profile also needs GPU rendering.
Expose the NVIDIA graphics libraries, EGL vendor file and Vulkan ICD inside
the container. For NVIDIA Container Toolkit, include `graphics` in
`NVIDIA_DRIVER_CAPABILITIES` when starting the container. Verify that Vulkan
sees the assigned GPU.

The following command writes **synthetic smoke inputs** for the 20 registered
GPU worker IDs into a new directory. These files only select the native scenes.
Use the actual task directories with their original instructions for evaluation.

```bash
python examples/uni_probe.py --write-worker-probes runs/worker-probes
pyrualean probe --robouse-task "$PWD/runs/worker-probes/peg-insertion-side" \
  --worker-python /opt/maniskill/bin/python --out runs/peg-direct
pyrualean probe --robouse-task "$PWD/runs/worker-probes/peg-insertion-side" \
  --worker-python /opt/maniskill/bin/python --tool-profile clean --out runs/peg-clean
```

For an end-to-end check of `play` with the bundled CPU physics profile, use
a ManiSkill 3.0.1 worker with the dependencies in the CPU recipe.

```bash
PYRUALEAN_TEST_ROBOUSE=1 PYRUALEAN_MANISKILL_PYTHON=/opt/maniskill/bin/python \
  python -m pytest -q tests/test_uni_play.py -k maniskill_pick
```

The scripted PickCube-v1 test uses seed 1, moves to the public visual target
and checks the final native verdict and step count in Direct and Clean.
Reissuing the absolute pose while the controller settles prevents upward drift
observed with a long hold. Reaching the goal once can still produce a failed
final verdict.

### Experimental Genesis 0.3.3 worker

The pinned RoboUse 0.4.1 water tasks require compatibility changes on Linux.
Genesis expects a named glass joint, two DFSPH neighbor calls have missing or
incorrect indices, and its IK interface takes a hand link pose without the
`local_point` parameter. The optional patch names the joint, passes the particle
and batch indices, and converts the requested TCP pose to the hand pose using
RoboUse's own offset. The OSMesa change uses framebuffer objects for the
requested 640 × 480 camera views. Otherwise the default 32 × 32 buffer can
produce a solid color. This requires OSMesa with OpenGL 3.3 framebuffer support.
The patch leaves the task thresholds and grader unchanged.
Record this as a **patched** simulator in any results. Some fluid particles
appeared outside the glass after two hold steps at seed 0. Validate fluid
behavior against a reference run before using this setup for reported scores.

Use a disposable worker virtual environment containing both pinned packages.
The following commands modify only that worker. Lean never patches a worker
automatically. Recreate the environment to revert.

```bash
worker=/opt/genesis-test/bin/python
site=$("$worker" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
patchfile=examples/uni/genesis-033.patch
patch -d "$site" -p1 --dry-run --fuzz=0 < "$patchfile" &&
  patch -d "$site" -p1 --fuzz=0 < "$patchfile"
```

On the tested headless container EGL crashed inside `glVertexAttribPointer`.
Run GPU physics with OSMesa for offscreen rendering. Use PyOpenGL 3.1.10
in the isolated worker and make `libOSMesa.so.8` available to the loader.
Generate the smoke inputs above before running this probe.

```bash
PYOPENGL_PLATFORM=osmesa MUJOCO_GL=osmesa LIBGL_ALWAYS_SOFTWARE=1 \
  pyrualean probe --robouse-task "$PWD/runs/worker-probes/pour-water" \
  --worker-python "$worker" --out runs/water-direct
```

### Native services

Use an integration-specific JSON object. Paths are relative to the launch
directory. The host controls the port, output, episode ID and server flags.
Use unmodified native checkouts at the revisions required by Uni.
The sample paths in `examples/uni/` are conventions for local setup.

```bash
pyrualean probe --integration calvin --task open_drawer --seed 0 \
  --native-config examples/uni/calvin.json --env-python .venv/calvin/bin/python \
  --depth --out runs/calvin-probe
pyrualean probe --integration libero_pro --suite libero_spatial_swap \
  --task 0 --seed 0 --native-config examples/uni/libero_pro.json \
  --env-python .venv/prorun/bin/python --out runs/pro-probe
```

- [CALVIN](https://github.com/Open-RUA/uni-robot-agent/blob/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/docs/calvin.md)
  uses `native_root`, `benchmark_root`, `scene` and either `scene_reset` for a
  smoke test or `initial_state` for a supplied NPZ. The example uses the CPU
  renderer and scene D. Only single-task evaluation is supported.
- [LIBERO extensions](https://github.com/Open-RUA/uni-robot-agent/blob/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/docs/libero-extensions.md)
  accept `native_root`, `init_state_index`, `settle_steps` and `max_steps`. Keep
  the service interpreter free of other installed LIBERO packages. See the
  upstream instructions for trusted legacy initial states on PyTorch 2.6+.
  Lean leaves the PyTorch loading policy unchanged.
- [RoboTwin](https://github.com/Open-RUA/uni-robot-agent/blob/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/docs/robotwin.md)
  and [RMBench](https://github.com/Open-RUA/uni-robot-agent/blob/4736d8848c5f2b6ee12eaac4bd69ffd69044ada8/docs/rmbench.md)
  use `native_root` and optional `instruction_type` and `max_steps`. The suite
  selects the native task configuration.
- RoboDojo needs `native_root`, `layout` and `layout_sha256`. For RGB alone,
  `no_camera_calibration` is optional. RoboLab accepts `device`,
  `instruction_type`, `record_video` and `compact_gpu_buffers`.

### Isaac Sim 5.1

Install the pinned Uni SDK in each service environment. Select its
`robodojo` or `robolab` extra as appropriate. RoboLab's robot model imports
`python-fcl` and `trimesh` after scene startup. Check their availability in
the service interpreter before allocating a GPU.

Use separate environments for the following integrations. Follow the NVIDIA
license and asset setup for your deployment. The host needs only the Uni
dependencies for a native service. Factory also needs the RoboUse service.
Set up Kit's extension cache in a writable location. On the cluster a
read-only Kit installation failed to link downloaded extensions. We ran with a
private copy of the Isaac Lab app configuration, disabled the registry and used
the preinstalled URDF importer 2.4.30 for the Isaac Lab 2.3.2 services
in place of the requested 2.4.31.
No files in the shared Isaac installation were changed.

- Factory uses the pinned Isaac Lab 2.3.0 and MuJoCo 3.3.1 worker recipe.
  Use `ROBOUSE_IL_RTX=0`. Isaac Lab simulates the parts and the upstream
  MuJoCo proxy renders the scene and close views. Use the generated GPU smoke
  inputs for interface checks only.
- RoboDojo uses the official checkout and its recursive submodules, including
  its own Isaac Lab and CuRobo. Keep other CuRobo checkouts out of the working
  directory and off the import path. Use the Uni asset preparation step to
  generate the per-installation robot configurations. The example pins a
  frozen layout by SHA-256. Early exit without a completion
  submission can leave `task_success` null.
- RoboLab needs the [pinned RoboLab 0.3.1 checkout](https://github.com/NVlabs/RoboLab/tree/ad45d4f974725d020f82c2b0d77d78533aeba2b3)
  and materialized Git LFS assets for the robot, scene, fixtures, objects and
  textures. Use the canonical task class name. This service is RGB only.

```bash
ROBOUSE_IL_RTX=0 pyrualean probe \
  --robouse-task "$PWD/runs/worker-probes/factory-peg-insert" \
  --worker-python /opt/factory/bin/python --out runs/factory-peg
pyrualean probe --integration robodojo --task align_blocks --seed 0 \
  --native-config examples/uni/robodojo.json --env-python .venv/robodojo/bin/python \
  --out runs/dojo-align
pyrualean probe --integration robolab --task BananaInBowlTask --seed 0 \
  --native-config examples/uni/robolab.json --env-python .venv/robolab/bin/python \
  --out runs/lab-banana
```

## Evidence and tests

Check `card.json` for the task, `uni_episode.json` for identity and reset
metadata, `frames/` for recorded images and `uni/` for SDK evidence. Local
servers also write `environment.log` and `environment/`. In a play run, compare
`result.json` with the native verdict. An external verdict can remain null
and is excluded from the known-result success rate.

```bash
python -m pip install -e '.[dev,uni,robouse]'
PYRUALEAN_TEST_ROBOUSE=1 python -m pytest -q tests/test_uni.py tests/test_uni_play.py
PYRUALEAN_CALVIN_PYTHON=.venv/calvin/bin/python python -m pytest -q tests/test_uni_calvin.py
```

The HTTP fixture tests the SDK contract across the integration profiles.
The RoboUse tests run real MuJoCo with scripted chat responses for the push
task, a negative control and a depth/gripper check. The CALVIN regression
uses a scripted drawer pull and the native predicate. These checks measure
adapter behavior and cannot estimate model performance.

## Base policy API

The live prompt adds cameras and Direct methods after connecting.

<!-- api-reference: uni_gripper -->
