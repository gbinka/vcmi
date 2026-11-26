#!/usr/bin/env bash
# Activate the isolated HoMM3 AI environment (C++ build tools + Python 3.12 + CUDA PyTorch).
#
#   source <workspace>/activate.sh
#
# HOMM_ROOT is the workspace created by homm-ml/bootstrap.sh (it contains .env/, vcmi-gym/,
# training/, checkpoints/, Data/, ...). bootstrap.sh generates <workspace>/activate.sh which
# sets HOMM_ROOT and sources this file.
if [[ -z "${HOMM_ROOT:-}" ]]; then
  HOMM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
export HOMM_ROOT
export VCMI_GYM_ROOT="${VCMI_GYM_ROOT:-$HOMM_ROOT/vcmi-gym}"

MICROMAMBA_BIN="${MICROMAMBA_BIN:-$(command -v micromamba 2>/dev/null || echo "$HOME/.local/bin/micromamba")}"
eval "$("$MICROMAMBA_BIN" shell hook --shell bash)"
micromamba activate "$HOMM_ROOT/.env"

export ONNXRUNTIME_ROOT="$HOMM_ROOT/.env"
export CMAKE_PREFIX_PATH="$HOMM_ROOT/.env"
export LD_LIBRARY_PATH="$HOMM_ROOT/.env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$HOMM_ROOT:$VCMI_GYM_ROOT:${PYTHONPATH:-}"
