#!/usr/bin/env bash
# Launch 11.5-hour Target HoMM3 Battle AI (`EHGT` + Async Actor-Learner + Elastic RAM Replay + League)
# Hardware layout:
# - GPU 0 + GPU 1 (`torchrun --nproc_per_node=2`): Continuous DDP Learners (`BF16` + 49k RAM Replay)
# - GPU 2 (`actor_device=cuda:2`): 2 Asynchronous Actor Collector Servers (`60` C++ VCMI arenas)

ROOT="${HOMM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
set +u; source "$ROOT/activate.sh"; set -u
set -euo pipefail

export PYTHONPATH="${ROOT}:${ROOT}/vcmi-gym:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="1"
export MKL_NUM_THREADS="1"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"

RUN_DIR="${1:-${ROOT}/checkpoints/target_ehgt_v15_12h}"
shift || true

MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-1800}"

check_gpus_ready() {
    local free_list
    free_list=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    local idx=0
    for free_mib in $free_list; do
        if (( free_mib < MIN_FREE_MIB )); then
            echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] GPU ${idx} has only ${free_mib} MiB free (< ${MIN_FREE_MIB} MiB required)."
            return 1
        fi
        idx=$((idx + 1))
    done
    return 0
}

while ! check_gpus_ready; do
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Waiting ${POLL_INTERVAL_SEC}s for all 3 GPUs to become available..."
    sleep "${POLL_INTERVAL_SEC}"
done

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] All 3 GPUs ready. Launching Target EHGT Async Training -> ${RUN_DIR}"
nvidia-smi --query-gpu=index,name,power.draw,power.limit,memory.free,temperature.gpu --format=csv

exec torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=2 \
    ${ROOT}/training/run_train_async.py \
    --run-dir "${RUN_DIR}" \
    --profile 3gpu_target_12h \
    --algo dna \
    --auto-resume \
    "$@"
