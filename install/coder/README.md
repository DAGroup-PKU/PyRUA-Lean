# Environments

Each simulator brings its own Python stack, so each has its own script, and SAM3 (the segmentation
model behind `locate` and `segment`) runs as a service that the simulator hosts share. A script takes
the directory to build into, writes an env file there to `source` before running, and can be run
again: it reuses what is already there.

| Script | Builds | Used by |
|---|---|---|
| `sam3.sh` | the SAM3 service | `libero_xpl`, `robotwin_xpl`, `robolab_xpl` (`--sam3-endpoint`, `pyrualean coder eval --sam3`) |
| `libero.sh` | LIBERO and LIBERO-PRO | `libero_xpl` (`pyrualean coder eval --bench libero`, `--bench libero_pro`) |
| `robotwin.sh` | RoboTwin 2.0 | `robotwin_xpl` |
| `robodojo.sh` | RoboDojo | `robodojo_xpl` |
| `robolab.sh` | RoboLab | `robolab_xpl` |

## SAM3: `sam3.sh`

```bash
bash install/coder/sam3.sh <venv-dir> [<checkpoint-dir>]
source <venv-dir>/pyrua-sam3.env
pyrualean coder sam3 --port 8455 --gpu 0       # listens on 127.0.0.1 (--host)
```

1. Creates a virtual environment at `<venv-dir>` from `$PYTHON` (default `python3.11`).
2. Installs torch `2.7.0+cu128` and torchvision `0.22.0+cu128` from PyTorch's index, then everything
   else from PyPI: the CUDA 12.8 libraries torch asks for, the `sam3` package
   ([RLinf/sam3](https://github.com/RLinf/sam3) at `c1f6b1e`, the revision the masks were measured
   with), what its image model imports without declaring it (`einops`, `pycocotools`, `psutil`),
   numpy 1.26 and this repository. torch goes in two steps because PyTorch's cu128 index links the
   CUDA libraries to pypi.nvidia.com, which not every network reaches.
3. On a machine whose GPUs have compute capability 10.3 (B300) or 12.1, installs NVRTC 12.9 into
   `<venv-dir>/nvrtc-12.9`, and the env file preloads it. torch 2.7.0+cu128 compiles a few kernels
   when they first run with NVRTC 12.8, which does not know these GPUs: without the preload every
   text prompt fails with `nvrtc: error: invalid value for --gpu-architecture (-arch)`.
4. Takes the checkpoint from `SAM3_CHECKPOINT_PATH` when it is set; otherwise downloads `sam3.pt`
   (3.4 GB) from [facebook/sam3](https://huggingface.co/facebook/sam3) into `<checkpoint-dir>`
   (default: `sam3-checkpoint/` next to the venv). The repository is gated: request access on
   Hugging Face and, once it is granted, log in (`hf auth login`, or `HF_TOKEN`) first. Without
   access, take the same file from ModelScope
   (`pip install modelscope && modelscope download --model facebook/sam3 sam3.pt --local_dir <dir>`)
   and set `SAM3_CHECKPOINT_PATH=<dir>/sam3.pt`.
5. Writes `<venv-dir>/pyrua-sam3.env` and checks the result: loads SAM3 on GPU `$SAM3_CHECK_GPU`
   and segments a test picture with a text prompt and with a point.

| Variable | Read by | Meaning |
|---|---|---|
| `PYTHON` | the script | the interpreter the venv is made from (3.10 to 3.12; 3.11 verified) |
| `SAM3_CHECKPOINT_PATH` | the script, the service | a `sam3.pt` already on disk: no download |
| `SAM3_CHECK_GPU` | the script | the GPU of the final check (default 0), or `none` to skip it |
| `HF_TOKEN` | `hf download` | a Hugging Face token with access to facebook/sam3 |

The env file sets `SAM3_CHECKPOINT_PATH`, on B300-class machines `LD_PRELOAD` (NVRTC 12.9), and
activates the venv. Run the script on the machine the service will run on: the NVRTC choice depends
on its GPUs. The service needs a driver that supports CUDA 12.8 (570 or newer) and holds about
6.5 GiB of GPU memory. Its first request compiles kernels and takes from a few seconds to about a
minute; later ones take a few tenths of a second. On B300 the first requests also print
`'sm_103a' is not a recognized processor for this target (ignoring processor)`, from the compiler
inside Triton 3.3, which predates that GPU; the masks are not affected.

**Verified** on 2026-12-10 (Ubuntu 24.04, NVIDIA B300 with driver 580.159.04, Python 3.11.18):
about 4 minutes from an empty pip cache, model check included, checkpoint not downloaded; the venv
takes 6.8 GB (the checkpoint 3.4 GB more). torch 2.7.0+cu128, torchvision 0.22.0+cu128, triton
3.3.0, sam3 0.1.0 (`c1f6b1e`), numpy 1.26.4, einops 0.8.1, pycocotools 2.0.11, psutil 5.9.8, timm
1.0.30, pillow 11.3.0, huggingface_hub 0.36.2, NVRTC 12.9.86 preloaded. Text prompts and a point on
a 640 x 480 camera image gave the same scores, boxes and masks, bit for bit, as the service in the
environment the paper's numbers were produced with.

## LIBERO and LIBERO-PRO: `libero.sh`

```bash
bash install/coder/libero.sh <venv-dir> [<assets-dir>]
source <venv-dir>/pyrua-libero.env
pyrualean coder play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
    --out runs/demo --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY \
    --sam3-endpoint 127.0.0.1:8455
```

1. Creates a virtual environment at `<venv-dir>` from `$PYTHON` (default `python3.11`).
2. Installs robosuite 1.5.2, MuJoCo 3.3.0, BDDL 3.6.0, numpy 1.26.4, RLinf's builds of LIBERO and
   LIBERO-PRO on robosuite 1.5 ([RLinf/LIBERO](https://github.com/RLinf/LIBERO) at `a832307`,
   [RLinf/LIBERO-PRO](https://github.com/RLinf/LIBERO-PRO) at `d1e11fb`), a CPU build of torch
   (LIBERO-PRO's benchmark module imports torch and reads the initial states with `torch.load`; no
   GPU is used), what the scenes, the renderer and the episode driver import, and this repository.
3. Repairs four LIBERO-PRO tasks with the files in `libero-pro-fixes/`. At that commit
   `libero_10_task` task 2, `libero_10_object` task 4 and `libero_spatial_task` tasks 3 and 7 cannot
   start: their BDDL files are malformed (a goal without its `And`, objects of a kind that does not
   exist) and their initial-state files are empty, so 20 of the 800 LIBERO-PRO episodes would fail to
   boot. The environment the paper's numbers were produced in had these four BDDL files repaired and
   50 initial states generated for each task; `libero-pro-fixes/` holds those eight files
   (`SHA256SUMS` lists them), and the script copies them over the installed package's.
4. Downloads the scene assets (meshes and textures) from the Hugging Face datasets
   [RLinf/LIBERO-PRO-assets](https://huggingface.co/datasets/RLinf/LIBERO-PRO-assets) (617 MB, at
   `e4b10c9`) and [RLinf/LIBERO-assets](https://huggingface.co/datasets/RLinf/LIBERO-assets) (405 MB,
   at `3ba7840`) into `<assets-dir>/libero-pro` and `<assets-dir>/libero` (default `<assets-dir>`:
   `libero-assets/` next to the venv).
5. Writes LIBERO's config file, `<venv-dir>/libero-config/config.yaml`: LIBERO-PRO's suites, BDDL
   files and initial states inside the installed package (LIBERO and LIBERO-PRO both read the one
   file named by `LIBERO_CONFIG_PATH`; the robot runs LIBERO-PRO's, which include LIBERO's four
   suites). Links each package's `assets/` directory to the downloaded assets (LIBERO-PRO's link step
   prints that it replaces the package's own `assets/` directory, which holds only a few helper
   scripts the download has too), and writes `<venv-dir>/pyrua-libero.env`.
6. Checks the result: builds the scene of `libero_goal` task 0 (seed 40), renders its head camera,
   and loads the initial states of the four repaired tasks.

The host renders on the CPU with Mesa's EGL (llvmpipe, 4 threads a scene), so the machine needs
Mesa's EGL (Debian/Ubuntu: `apt-get install libegl1 libegl-mesa0 libgl1-mesa-dri`) and no GPU;
`--render egl:<device>` (or `PYRUALEAN_LIBERO_RENDER=egl:<device>`) renders on a GPU's EGL device
instead. robosuite pulls in `pynput`, whose Linux backend `evdev` is built from source, so the
machine also needs a C compiler and the kernel headers (`apt-get install build-essential`).

| Variable | Read by | Meaning |
|---|---|---|
| `PYTHON` | the script | the interpreter the venv is made from (3.10 to 3.12; 3.11 verified) |
| `PYRUALEAN_LIBERO_RENDER` | the script's check, the host | `cpu` (default) or `egl:<device>` |

The env file sets `LIBERO_CONFIG_PATH`; `LIBERO_PRO_ASSET_PATH` and `LIBERO_ASSET_PATH` (the
downloaded assets); `LIBERO_TYPE=pro`; `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`;
`PYRUALEAN_SAM3_ENDPOINT`, unless it is set already, to `127.0.0.1:8455` (what `--sam3-endpoint` and
`pyrualean coder eval --sam3` default to); adds `127.0.0.1,localhost` to `no_proxy`, since the SAM3 service is
local; and activates the venv.

**Verified** on 2026-12-10 (Ubuntu 24.04 with Mesa 25.2, Python 3.11.18): about 5 minutes from an
empty pip cache, assets included; the venv takes 2.3 GB and the assets 1.0 GB. robosuite 1.5.2, mujoco
3.3.0, bddl 3.6.0, numpy 1.26.4, torch 2.7.1+cpu, rpent-libero 0.2.0 (`a832307`), rpent-liberopro
0.2.0 (`d1e11fb`, repaired as above), PyOpenGL 3.1.10, numba 0.68.1, scipy 1.17.1, opencv-python
4.11.0.86, pillow 12.3.0, httpx 0.28.1, huggingface_hub 0.36.2. The installed LIBERO and LIBERO-PRO
packages and the LIBERO-PRO assets are file for file those of the environment the paper's numbers
were produced in. Against PyRUA-Coder 1.0 served as in `serve/` and a SAM3 service,
`pyrualean coder check-server` printed `OK: 7629 prompt tokens, as in the paper's evaluation`; the episode
above ended `completed` with `finish("success")` and the task solved (at native action 72 of 300,
after 7 `python` cells), and a repaired cell (`libero_spatial_task` task 3, seed 0) was solved too
(at native action 175 of 220). Both prompts were byte-identical to those episodes' prompts in the
paper's run. Through the API (2026-12-12), from a fresh clone and these steps, `check_server.py`
printed the same line and `pyrualean coder eval --bench libero --every 50` solved its 4 cells.

## RoboTwin 2.0: `robotwin.sh`

```bash
bash install/coder/robotwin.sh <dir> [<conda env, default pyrua-robotwin>]
source <dir>/pyrua-robotwin.env
pyrualean coder play --robot robotwin_xpl --suite demo_randomized --task adjust_bottle \
    --seed 100000 --out runs/demo --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY \
    --sam3-endpoint 127.0.0.1:8455 --cuda-device 0
```

1. Clones [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) into `<dir>/RoboTwin` at
   `ea8b211` (the commit of the paper's numbers), with its submodules.
2. Creates the conda env (Python 3.10) and runs RoboTwin's own installer (`scripts/_install.sh`:
   SAPIEN, mplib, cuRobo, pytorch3d ...) and asset download (`scripts/_download_assets.sh`, about
   3 GB).
3. Installs this repository into the same env, with what its host needs beyond RoboTwin's packages
   (`websockets`, `msgpack-numpy`). The host runs XPolicyLab's policy server in its own process and
   starts RoboTwin's client with `ROBOTWIN_CLIENT_PYTHON`; the repository must stay installed in
   editable mode, since the host starts `src/pyrualean/coder/integrations/xpolicylab/PyRUA_Lean_RoboTwin/robotwin_client.py`
   from the checkout.
4. Writes `<dir>/pyrua-robotwin.env`: `ROBOTWIN_SOURCE_ROOT`, `ROBOTWIN_CLIENT_PYTHON`,
   `ROBOTWIN_RT_DENOISER=optix` (RoboTwin asks its ray tracer for the OIDN denoiser, which on some
   GPUs cannot create a device and returns grainy frames without an error; OptiX was used for the
   paper's numbers), and `PYRUALEAN_SAM3_ENDPOINT`.

SAPIEN renders with Vulkan: the machine needs the NVIDIA driver's Vulkan ICD (if Vulkan finds no
GPU, point `VK_ICD_FILENAMES` at `nvidia_icd.json`). RoboTwin's installer is RoboTwin's: if it fails
on your machine, follow [its install guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
at the same commit, then run steps 3 and 4 of the script by hand. The evaluation uses a SAM3
service (`sam3.sh`).

## RoboDojo: `robodojo.sh`

```bash
bash install/coder/robodojo.sh <dir> [<simulator env, default pyrua-sim>] [<policy env, default pyrua-policy>]
source <dir>/pyrua-robodojo.env
```

RoboDojo is evaluated the way RoboDojo evaluates every policy: its own `scripts/robodojo.sh eval`
starts the simulator client in one conda env and the policy server in another, and the policy is
this repository's XPolicyLab policy (`src/pyrualean/coder/integrations/xpolicylab/PyRUA_Lean`, see its README).

1. Clones [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) into `<dir>/RoboDojo` at
   `cb2a37d`, with its XPolicyLab submodule (`53c5da5`).
2. The simulator's conda env (Python 3.11): RoboDojo's own installer (`scripts/install.sh`: Isaac
   Sim 5.1, Isaac Lab, cuRobo ...) and its assets at the revision of the paper's numbers
   (`scripts/init_assets.sh` with `HF_REVISION=0a709fe`, about 40 GB from the Hugging Face dataset
   RoboDojo-Benchmark/RoboDojo), plus PyYAML for the policy's `client_root.py`.
3. Links the policy into `XPolicyLab/policy/PyRUA_Lean`.
4. The policy's conda env (Python 3.11): torch 2.7.0+cu128 in two steps (as in `sam3.sh`), then the
   policy's own `install.sh` (XPolicyLab, this repository, the `sam3` package) and SAM3's
   checkpoint (`download_assets.sh`; facebook/sam3 is gated, log in first, or set
   `SAM3_CHECKPOINT_PATH`). The policy server loads SAM3 itself (about 8 GB of GPU memory).
5. On a machine with B300-class GPUs, NVRTC 12.9 next to the envs, preloaded by the env file (as in
   `sam3.sh`).
6. Writes `<dir>/pyrua-robodojo.env`: `ROBODOJO_SOURCE_ROOT` and the two env names
   `pyrualean coder eval --bench robodojo` hands RoboDojo's script.

The script ends by printing a check that needs no model (`EVAL_ENV_TYPE=debug`).

**Verified** on 2026-12-10 for steps 3 and 4: in a new conda env, torch, `install.sh` and `pip
check` succeeded, SAM3 segmented a test picture, and XPolicyLab's offline closed loop
(`EVAL_ENV_TYPE=debug`, plain and encoded observations) ran to the end. Steps 1 and 2 are
RoboDojo's own installer at the pinned commit; if it fails on your machine, follow
[RoboDojo's install guide](https://robodojo-benchmark.com/doc/usage/install-and-download/).

## RoboLab: `robolab.sh`

```bash
bash install/coder/robolab.sh <dir>
source <dir>/pyrua-robolab.env
pyrualean coder eval --bench robolab --out runs/robolab --python "$ROBOLAB_PY" \
    --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY --sam3 127.0.0.1:8455 --slots "0:3"
```

1. Clones [RoboLab](https://github.com/NVlabs/RoboLab) into `<dir>/RoboLab` at `dc33838`; its
   assets (about 7 GB) come with the clone through git-lfs.
2. Builds RoboLab's environment with uv, the way RoboLab documents it (`uv sync --extra isaac51`:
   Isaac Sim 5.1, Isaac Lab 2.3.2.post1, Python 3.11) into `<dir>/RoboLab/.venv-51`, and installs
   this repository into it.
3. On a machine with B300-class GPUs, NVRTC 12.9 to preload (as in `sam3.sh`).
4. Writes `<dir>/pyrua-robolab.env` (the Omniverse EULA variables, `ROBOLAB_PY`,
   `PYRUALEAN_SAM3_ENDPOINT`).

Needs uv, git, git-lfs, ffmpeg and an NVIDIA RTX-class GPU (an Isaac Sim episode holds about 20 GB
of GPU memory); accepting NVIDIA's Omniverse EULA is part of running Isaac Sim. RoboLab's
installation is RoboLab's: if `uv sync` fails on your machine, follow RoboLab's README at the same
commit, then install this repository into that environment.
