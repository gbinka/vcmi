#!/usr/bin/env bash
# Configures + builds VCMI (mmai-ml, ENABLE_ML/ENABLE_MMAI) and the vcmi-gym pybind11 connectors.
#
#   homm-ml/build_vcmi.sh <workspace>     # incremental; RECONFIGURE=1 to re-run cmake
set -euo pipefail

W="$(cd "${1:?usage: build_vcmi.sh <workspace-dir>}" && pwd)"
set +u; source "$W/activate.sh"; set -u
VCMI="$W/vcmi-gym/vcmi"

if [[ ! -f "$VCMI/rel/build.ninja" || "${RECONFIGURE:-0}" == "1" ]]; then
  # ENABLE_DISCORD=OFF is critical: the python connector segfaults in Discord::setPlayingStatus otherwise.
  cmake -S "$VCMI" -B "$VCMI/rel" -G Ninja -Wno-dev \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$HOMM_ROOT/.env" \
    -DENABLE_CCACHE=ON \
    -DENABLE_NULLKILLER2_AI=OFF \
    -DENABLE_LAUNCHER=OFF \
    -DENABLE_EDITOR=OFF \
    -DENABLE_TRANSLATIONS=OFF \
    -DENABLE_VIDEO=OFF \
    -DENABLE_DISCORD=OFF \
    -DENABLE_CLIENT=ON \
    -DENABLE_ML=ON \
    -DENABLE_MMAI=ON \
    -DONNXRUNTIME_ROOT="$HOMM_ROOT/.env"
fi
cmake --build "$VCMI/rel" -- -j"$(nproc)"

# pybind11 connectors (connector_v15.so etc.) used by vcmi_gym.VcmiEnv
make -C "$W/vcmi-gym" vastai-build-connector

echo "[build] OK: $VCMI/rel/bin (vcmiclient, vcmiserver, mlclient-cli)"
