#!/usr/bin/env bash
# Builds (docker/build.sh) and (re)starts the homm-novnc container on the server.
#   DOCKER_BUILD_HOST=<ssh-host> docker/deploy.sh
# The container publishes noVNC on 127.0.0.1 only - expose it through your own reverse proxy (TLS + auth).
set -euo pipefail

DOCKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${DOCKER_BUILD_HOST:?set DOCKER_BUILD_HOST=<ssh-host>}"
REMOTE_DIR="${REMOTE_DIR:-homm-novnc}"

"$DOCKER_DIR/build.sh"

echo "[deploy] Restarting container on $HOST ..."
ssh "$HOST" "cd $REMOTE_DIR && docker compose up -d --force-recreate && docker image prune -f >/dev/null"
ssh "$HOST" "for i in \$(seq 30); do curl -fsS -o /dev/null http://127.0.0.1:\${HOMM_NOVNC_PORT:-6091}/vnc.html && echo '[deploy] noVNC is up' && exit 0; sleep 1; done; echo '[deploy] noVNC did not come up' >&2; docker logs --tail 50 homm-novnc; exit 1"
