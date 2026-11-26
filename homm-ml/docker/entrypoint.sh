#!/usr/bin/env bash
# Starts: Xvnc (X server + VNC on localhost:5901) -> websockify/noVNC on :$NOVNC_PORT -> VCMI client loop
set -euo pipefail

: "${VNC_GEOMETRY:=1280x800}"
: "${NOVNC_PORT:=6080}"
export DISPLAY=:1

rm -f /tmp/.X1-lock /tmp/.X11-unix/X1

Xvnc :1 -geometry "$VNC_GEOMETRY" -depth 24 \
     -SecurityTypes None -interface 127.0.0.1 -rfbport 5901 \
     -AlwaysShared -desktop "HoMM3 MMAI" &
XVNC_PID=$!

for _ in $(seq 100); do
  xdpyinfo >/dev/null 2>&1 && break
  sleep 0.1
done

websockify --web /usr/share/novnc "$NOVNC_PORT" 127.0.0.1:5901 &
WS_PID=$!

trap 'kill $XVNC_PID $WS_PID 2>/dev/null || true; exit 0' TERM INT

# The game is restarted whenever the player quits it (or it crashes).
cd /opt/vcmi
while kill -0 "$XVNC_PID" 2>/dev/null; do
  nice -n 10 ./vcmiclient --disable-video -i "$@" || echo "[homm] vcmiclient exited with $?, restarting" >&2
  sleep 2
done
