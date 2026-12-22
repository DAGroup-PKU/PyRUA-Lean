#!/usr/bin/env bash
# LIBERO and LIBERO-PRO for the robot `libero_xpl`: robosuite and MuJoCo, the LIBERO-PRO package the
# host builds its scenes from, its scene assets, and this repository, in one Python virtual
# environment.  The scenes render on the CPU (Mesa's EGL); no GPU and no CUDA are needed here: SAM3
# runs as its own service (install/coder/sam3.sh).
#
#   bash install/coder/libero.sh <venv-dir> [<assets-dir>]
#   source <venv-dir>/pyrua-libero.env
#
# 1. creates the venv from $PYTHON (default python3.11, the version this was verified with);
# 2. installs the pinned packages: robosuite, MuJoCo, BDDL, LIBERO and LIBERO-PRO (RLinf's builds on
#    robosuite 1.5, at fixed commits), a CPU build of torch (LIBERO-PRO reads its initial states
#    with torch.load), and this repository; then repairs four LIBERO-PRO tasks with the files in
#    install/coder/libero-pro-fixes (below);
# 3. downloads the scene assets (meshes and textures, about 1 GB) from the Hugging Face datasets
#    RLinf/LIBERO-PRO-assets and RLinf/LIBERO-assets, at fixed revisions, into <assets-dir> (default:
#    libero-assets/ next to the venv);
# 4. writes LIBERO's config file (<venv-dir>/libero-config/config.yaml: the suites' BDDL and
#    initial-state files inside the package), links each package's assets/ directory to the
#    downloaded assets, and writes <venv-dir>/pyrua-libero.env;
# 5. checks the result: builds the scene of libero_goal task 0 and renders a camera image (on the
#    CPU; PYRUALEAN_LIBERO_RENDER=egl:<device> renders on that GPU's EGL device instead).
#
# The machine needs Mesa's EGL for the CPU renderer (Debian/Ubuntu: apt-get install libegl1
# libegl-mesa0 libgl1-mesa-dri) and a C compiler (apt-get install build-essential): robosuite pulls
# in pynput, whose Linux backend evdev is built from source.  Running the script again reuses what
# is already there.
set -euo pipefail
VENV=$(mkdir -p "${1:?usage: libero.sh <venv-dir> [<assets-dir>]}" && cd "$1" && pwd)
ASSETS=${2:-$(dirname "$VENV")/libero-assets}
ASSETS=$(mkdir -p "$ASSETS" && cd "$ASSETS" && pwd)
PYTHON=${PYTHON:-python3.11}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

LIBERO_COMMIT=a8323074d93a09e32bd898630a70531b1f51bc77      # github.com/RLinf/LIBERO
LIBERO_PRO_COMMIT=d1e11fb181b8544487d27742c0caa3a4d46452ad  # github.com/RLinf/LIBERO-PRO
LIBERO_ASSETS_REVISION=3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f      # RLinf/LIBERO-assets
LIBERO_PRO_ASSETS_REVISION=e4b10c9adc5735c9c8776917527178e693ef10b3  # RLinf/LIBERO-PRO-assets
TORCH=2.7.1+cpu
PACKAGES=(
  "rpent-libero @ https://github.com/RLinf/LIBERO/archive/$LIBERO_COMMIT.tar.gz"
  "rpent-liberopro @ https://github.com/RLinf/LIBERO-PRO/archive/$LIBERO_PRO_COMMIT.tar.gz"
  robosuite==1.5.2 mujoco==3.3.0 bddl==3.6.0 numpy==1.26.4 "torch==$TORCH"
  # what the scenes, the renderer and the episode driver import, at the versions verified
  PyOpenGL==3.1.10 numba==0.68.1 scipy==1.17.1 opencv-python==4.11.0.86 pillow==12.3.0
  httpx==0.28.1 PyYAML==6.0.3 huggingface_hub==0.36.2
)
say() { echo "[libero] $*"; }

if ! command -v "$PYTHON" >/dev/null; then
  say "no $PYTHON: set PYTHON to a Python 3.11 interpreter (uv python install 3.11; PYTHON=\$(uv python find 3.11))" >&2
  exit 1
fi
[ -f /usr/share/glvnd/egl_vendor.d/50_mesa.json ] ||
  say "WARNING: no Mesa EGL (/usr/share/glvnd/egl_vendor.d/50_mesa.json): the CPU renderer will not start" >&2
command -v cc >/dev/null || say "WARNING: no C compiler: building evdev (robosuite -> pynput) will fail" >&2

# 1. the venv
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
PY="$VENV/bin/python"
"$PY" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' ||
  { say "the venv needs Python 3.10 to 3.12 (3.11 verified), not $("$PY" -V)" >&2; exit 1; }
pip_install() { "$PY" -m pip install --disable-pip-version-check "$@"; }
pip_install --upgrade "pip>=25.1"

# 2. the packages.  torch comes from PyTorch's CPU index without its dependencies first; listing it
# again below resolves those from PyPI.
pip_install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==$TORCH"
pip_install "${PACKAGES[@]}" -e "${REPO}[coder]"
# LIBERO-PRO at that commit has four tasks that cannot start (libero_10_task 2, libero_10_object 4,
# libero_spatial_task 3 and 7): their BDDL files are malformed and their initial-state files empty.
# The environment the paper's numbers were produced in had them repaired: those eight files are in
# install/coder/libero-pro-fixes, and go over the installed package's.
PKG=$("$PY" -c 'import importlib.util, os; print(os.path.join(importlib.util.find_spec("liberopro").submodule_search_locations[0], "liberopro"))')
FIXES="$REPO/install/coder/libero-pro-fixes"
(cd "$FIXES" && sha256sum --check --quiet SHA256SUMS)
(cd "$FIXES" && find bddl_files init_files -type f) | while read -r f; do cp "$FIXES/$f" "$PKG/$f"; done

# 3. the assets
"$VENV/bin/hf" download RLinf/LIBERO-PRO-assets --repo-type dataset \
  --revision "$LIBERO_PRO_ASSETS_REVISION" --local-dir "$ASSETS/libero-pro" --quiet
"$VENV/bin/hf" download RLinf/LIBERO-assets --repo-type dataset \
  --revision "$LIBERO_ASSETS_REVISION" --local-dir "$ASSETS/libero" --quiet

# 4. LIBERO's config: LIBERO-PRO's suites, BDDL and initial-state files (both packages read the one
# file named by LIBERO_CONFIG_PATH; the robot runs LIBERO-PRO's, which include LIBERO's suites).
# Then each package's assets/ becomes a link to the downloaded assets: the scene code looks for its
# meshes there (LIBERO-PRO's link step says it replaces the package's own assets/ directory, which
# holds only a few helper scripts the download has too).
export LIBERO_CONFIG_PATH="$VENV/libero-config"
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<CONFIG
benchmark_root: '$PKG'
bddl_files: '$PKG/bddl_files'
init_states: '$PKG/init_files'
datasets: '$PKG/../datasets'
assets: '$PKG/assets'
CONFIG
"$VENV/bin/liberopro-download-assets" --link "$ASSETS/libero-pro"
"$VENV/bin/libero-download-assets" --link "$ASSETS/libero"

cat > "$VENV/pyrua-libero.env" <<ENVFILE
# source this file before running the robot libero_xpl (pyrualean coder play --robot libero_xpl,
# pyrualean coder eval --bench libero / libero_pro)
export LIBERO_CONFIG_PATH='$LIBERO_CONFIG_PATH'
export LIBERO_PRO_ASSET_PATH='$ASSETS/libero-pro'
export LIBERO_ASSET_PATH='$ASSETS/libero'
export LIBERO_TYPE=pro
# MuJoCo renders through EGL: on the CPU (Mesa) unless --render egl:<device> asks for a GPU
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYRUALEAN_SAM3_ENDPOINT=\${PYRUALEAN_SAM3_ENDPOINT:-127.0.0.1:8455}
# the model server and the SAM3 service are local: keep them out of any HTTP proxy
case ",\${no_proxy:-}," in *,127.0.0.1,*) ;; *) export no_proxy="\${no_proxy:+\$no_proxy,}127.0.0.1,localhost" NO_PROXY="\${NO_PROXY:+\$NO_PROXY,}127.0.0.1,localhost" ;; esac
source '$VENV/bin/activate'
ENVFILE

# 5. the check
(
  source "$VENV/pyrua-libero.env"
  python - <<'PY'
import importlib.metadata as md
import os

from pyrualean.coder.hosts import libero_dojo  # noqa: F401 - the host of the robot libero_xpl
from pyrualean.coder.hosts.libero_scene import LiberoScene, libero_pro

# LIBERO-PRO's suite, BDDL file, initial state and assets, rendered as the host renders by default
scene = LiberoScene("libero_goal", 0, 40, render=os.environ.get("PYRUALEAN_LIBERO_RENDER", "cpu"))
image = scene.view("cam_head")["color"]
print(f"[libero] libero_goal task 0 ({scene.task_language!r}) built, rendered {scene.render_mode}: "
      f"cam_head {image.shape[1]} x {image.shape[0]}, mean {image.mean():.1f}")
scene.close()
lib = libero_pro()
for suite, task in (("libero_10_task", 2), ("libero_10_object", 4), ("libero_spatial_task", 3), ("libero_spatial_task", 7)):
    states = len(lib["bench"].get_benchmark(suite)().get_task_init_states(task))
    assert states == 50, f"{suite} task {task}: {states} initial states (install/coder/libero-pro-fixes not applied?)"
print("[libero] LIBERO-PRO's four repaired tasks have their 50 initial states each")
print("[libero] " + ", ".join(f"{p} {md.version(p)}" for p in (
    "robosuite", "mujoco", "bddl", "numpy", "torch", "rpent-libero", "rpent-liberopro", "pyrualean")))
PY
)
say "done: source $VENV/pyrua-libero.env"
