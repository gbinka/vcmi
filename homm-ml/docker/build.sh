#!/usr/bin/env bash
# Builds the Docker image "homm-novnc" (VCMI + MMAI models + HoMM3 Data/Maps/Mp3 + noVNC).
#
#   docker/build.sh                 # rebuild VCMI, stage context, build image on $DOCKER_BUILD_HOST
#   SKIP_VCMI_BUILD=1 docker/build.sh
#   STAGE_ONLY=1 docker/build.sh    # only prepare dist/docker-context/
#   PREBUILT=1 DOCKER_BUILD_HOST=local docker/build.sh
#                                   # no compilation: use $HOMM_ROOT/prebuilt/bundle from the assets ZIP
#
# DOCKER_BUILD_HOST=local       build with the local docker daemon
# DOCKER_BUILD_HOST=<ssh-host>  rsync the context to that host and run "docker build" there
set -euo pipefail

ROOT_DIR="${HOMM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DOCKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VCMI_DIR="$ROOT_DIR/vcmi-gym/vcmi"
CTX_DIR="$ROOT_DIR/dist/docker-context"
IMAGE="${IMAGE:-homm-novnc:latest}"
DOCKER_BUILD_HOST="${DOCKER_BUILD_HOST:-}"
REMOTE_DIR="${REMOTE_DIR:-homm-novnc}"

if [[ -z "$DOCKER_BUILD_HOST" && "${STAGE_ONLY:-0}" != "1" ]]; then
  echo "Set DOCKER_BUILD_HOST=local (local docker) or DOCKER_BUILD_HOST=<ssh-host> (build on a server)" >&2
  exit 1
fi

mkdir -p "$CTX_DIR"
if [[ "${PREBUILT:-0}" == "1" ]]; then
  echo "[build] Using prebuilt binaries from $ROOT_DIR/prebuilt/bundle + assets from $ROOT_DIR"
  rm -rf "$CTX_DIR/bundle"
  cp -a "$ROOT_DIR/prebuilt/bundle" "$CTX_DIR/bundle"
  cp -aL "$ROOT_DIR/Data" "$ROOT_DIR/Mp3" "$CTX_DIR/bundle/"
  mkdir -p "$CTX_DIR/bundle/Maps" "$CTX_DIR/bundle/Mods/mmai/models"
  find -L "$ROOT_DIR/Maps" -maxdepth 1 -type f -exec cp -aL {} "$CTX_DIR/bundle/Maps/" \;
  cp -aL "$ROOT_DIR"/models/*.onnx "$CTX_DIR/bundle/Mods/mmai/models/"
else
  if [[ "${SKIP_VCMI_BUILD:-0}" != "1" ]]; then
    echo "[build] Compiling VCMI (incremental)..."
    # shellcheck disable=SC1091
    set +u; source "$ROOT_DIR/activate.sh"; set -u
    cmake --build "$VCMI_DIR/rel" -- -j"$(nproc)"
  fi
  echo "[build] Staging bundle with all assets and models..."
  "$DOCKER_DIR/../package_client.sh" --with-assets --stage-only --out "$CTX_DIR" --name bundle
fi

BUNDLE="$CTX_DIR/bundle"
# Container-specific config: all models from Mods/mmai/models are already copied;
# keep the repo's mmai-settings.json (defaults = newest trained model) and use
# a settings.json sized for the VNC screen.
cp -f "$VCMI_DIR/Mods/mmai/config/mmai-settings.json" "$BUNDLE/Mods/mmai/config/mmai-settings.json"
cp -f "$DOCKER_DIR/settings.json" "$BUNDLE/data/config/settings.json"
rm -rf "$BUNDLE/glibc" "$BUNDLE/data/Saves/ai_models"   # same glibc in the image; ML-cli models not needed
cp -f "$DOCKER_DIR/Dockerfile" "$DOCKER_DIR/entrypoint.sh" "$DOCKER_DIR/novnc-index.html" "$CTX_DIR/"
echo "[build] Context ready: $CTX_DIR ($(du -sh "$CTX_DIR" | cut -f1))"
ls "$BUNDLE/Mods/mmai/models"

if [[ "${STAGE_ONLY:-0}" == "1" ]]; then
  exit 0
fi

if [[ "$DOCKER_BUILD_HOST" == "local" ]]; then
  docker build -t "$IMAGE" "$CTX_DIR"
else
  echo "[build] Uploading context to $DOCKER_BUILD_HOST:$REMOTE_DIR/context ..."
  ssh "$DOCKER_BUILD_HOST" "mkdir -p $REMOTE_DIR/context"
  rsync -a --delete --info=stats1 "$CTX_DIR/" "$DOCKER_BUILD_HOST:$REMOTE_DIR/context/"
  rsync -a "$DOCKER_DIR/docker-compose.yml" "$DOCKER_BUILD_HOST:$REMOTE_DIR/"
  echo "[build] Building image $IMAGE on $DOCKER_BUILD_HOST ..."
  ssh "$DOCKER_BUILD_HOST" "cd $REMOTE_DIR && docker build -t $IMAGE context"
fi
echo "[build] Done: $IMAGE"
