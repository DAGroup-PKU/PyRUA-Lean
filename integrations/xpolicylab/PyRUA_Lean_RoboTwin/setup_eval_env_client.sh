#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"

policy_name="$(basename "${SCRIPT_DIR}")"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

if [[ "${bench_name}" != "RoboTwin" ]]; then
    echo "[CLIENT][ERROR] ${policy_name} is the RoboTwin adapter (bench_name=${bench_name}); RoboDojo's is PyRUA_Lean." >&2
    exit 2
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda deactivate || true
conda activate "${eval_env_conda_env}"

# RoboTwin's client (scripts/eval_policy.sh -> scripts/eval_policy_xpolicylab.py) through this
# adapter's wrapper of it: see robotwin_client.py for what it adds.  The arguments are the
# ones XPolicyLab's utils/run_sim_env_client.sh passes; ROBOTWIN_EVAL_ARGS_FILE (per-job
# options of RoboTwin's scheduler: --task_config, --test_num ...) is read by the wrapper.
export PYRUALEAN_ROBOTWIN_INSTRUCTION_COUNT="${PYRUALEAN_ROBOTWIN_INSTRUCTION_COUNT:-100}"
cd "${BENCH_ROOT}"
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    python "${SCRIPT_DIR}/robotwin_client.py" \
        --bench_name "${bench_name}" \
        --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" \
        --policy_name "${policy_name}" \
        --host "${policy_server_ip}" \
        --port "${policy_server_port}" \
        --protocol ws \
        --eval_batch false \
        --root_dir "${BENCH_ROOT}" \
        --device_id "${env_gpu_id}" \
        --additional_info "${additional_info}" \
        --seed "${seed}"
