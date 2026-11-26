#!/usr/bin/env bash
# Creates the isolated toolchain + Python env in <workspace>/.env (no system packages needed):
# conda-forge C++ deps (cmake, boost, SDL2, tbb, onnxruntime-cpp, ...), Python 3.12,
# PyTorch 2.11 (CUDA 12.8), PyG, gymnasium, onnx, wandb + libsquish 1.15 built from source.
#
#   homm-ml/setup_env.sh <workspace>        # USE_LOCK=0 to resolve from environment.yml instead
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$(cd "${1:?usage: setup_env.sh <workspace-dir>}" && pwd)"
ENV="$W/.env"

MM="$(command -v micromamba 2>/dev/null || echo "$HOME/.local/bin/micromamba")"
if [[ ! -x "$MM" ]]; then
  echo "[env] installing micromamba to ~/.local/bin ..."
  mkdir -p "$HOME/.local"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME/.local" bin/micromamba
  MM="$HOME/.local/bin/micromamba"
fi

if [[ ! -d "$ENV/conda-meta" ]]; then
  if [[ "${USE_LOCK:-1}" == "1" ]]; then
    "$MM" create -y -p "$ENV" -f "$HERE/env/environment.lock.yml" \
      || { echo "[env] lock file failed, falling back to environment.yml"; rm -rf "$ENV"; "$MM" create -y -p "$ENV" -f "$HERE/env/environment.yml"; }
  else
    "$MM" create -y -p "$ENV" -f "$HERE/env/environment.yml"
  fi
fi

PY="$ENV/bin/python"
"$PY" -m pip install -q uv
"$PY" -m uv pip install --python "$PY" \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --find-links https://data.pyg.org/whl/torch-2.11.0+cu128.html \
  --index-strategy unsafe-best-match \
  -r "$HERE/env/requirements.txt"

# libsquish 1.15 (static, PIC, without OpenMP - otherwise vcmiclient/mlclient-cli fail to link: GOMP_parallel)
if [[ ! -f "$ENV/lib/libsquish.a" ]]; then
  SRC="$(mktemp -d)"
  curl -fsSL -o "$SRC/libsquish.tgz" "https://sourceforge.net/projects/libsquish/files/libsquish-1.15.tgz/download"
  tar -xzf "$SRC/libsquish.tgz" -C "$SRC"
  "$ENV/bin/cmake" -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$ENV/bin/ninja" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ENV" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON -DBUILD_SQUISH_EXTRA=OFF
  "$ENV/bin/cmake" --build "$SRC/build" --target install
  rm -rf "$SRC"
fi

echo "[env] ready: source $W/activate.sh"
