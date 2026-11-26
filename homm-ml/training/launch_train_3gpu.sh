#!/usr/bin/env bash
# Launch or resume 3x RTX 3090 DDP training for HoMM3 Battle AI (v15 GNN).
# Verifies all 3 GPUs have >= MIN_FREE_MIB free VRAM before starting.

set -eo pipefail

ROOT="${HOMM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
set +u; source "$ROOT/activate.sh"; set -u
set -u

MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
RUN_DIR="${RUN_DIR:-${ROOT}/checkpoints/simple_v15_3gpu}"
MAX_SECONDS="${MAX_SECONDS:-7200}"
ALGO="${ALGO:-dna}"

check_gpus_free() {
    local pass_label="$1"
    mapfile -t FREE_VRAM < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [ "${#FREE_VRAM[@]}" -lt 3 ]; then
        echo "[ERROR] Expected at least 3 GPUs, found ${#FREE_VRAM[@]}"
        exit 2
    fi
    for gpu_id in 0 1 2; do
        local free_mib="${FREE_VRAM[$gpu_id]}"
        echo "[GPU Check ${pass_label}] GPU ${gpu_id}: ${free_mib} MiB free (required >= ${MIN_FREE_MIB} MiB)"
        if [ "${free_mib}" -lt "${MIN_FREE_MIB}" ]; then
            echo "[BUSY] GPU ${gpu_id} has insufficient free VRAM (${free_mib} < ${MIN_FREE_MIB} MiB). Aborting launch."
            exit 3
        fi
    done
}

# Two-sample check (15s apart) to avoid colliding with external jobs restarting between runs
check_gpus_free "1/2"
sleep 15
check_gpus_free "2/2"

export CUDA_VISIBLE_DEVICES=0,1,2
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NCCL_IB_DISABLE=1

mkdir -p "${RUN_DIR}"
cd ${ROOT}

echo "[LAUNCH] Starting 3x RTX 3090 DDP training in ${RUN_DIR} (max_seconds=${MAX_SECONDS}, algo=${ALGO})..."
exec torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=3 \
    ${ROOT}/training/run_train.py \
    --run-dir "${RUN_DIR}" \
    --profile 3gpu_simple \
    --algo "${ALGO}" \
    --envs-per-rank 16 \
    --num-vsteps 64 \
    --max-microbatch-graphs 128 \
    --max-microbatch-edges 1800000 \
    --max-seconds "${MAX_SECONDS}" \
    --auto-resume \
    "$@"
