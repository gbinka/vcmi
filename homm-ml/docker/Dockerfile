# HoMM3 (VCMI 1.8.0 mmai-ml + MMAI battle AI models) playable in a browser via noVNC.
# Build context is produced by docker/build.sh (dist/docker-context/).
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tigervnc-standalone-server novnc python3-websockify \
      libx11-6 libxext6 libxrandr2 libxcursor1 libxi6 libxfixes3 libxss1 libxtst6 \
      libxkbcommon0 libxkbcommon-x11-0 libxinerama1 libxrender1 \
      x11-utils x11-apps xdotool fonts-dejavu-core ca-certificates procps \
 && rm -rf /var/lib/apt/lists/*

COPY bundle /opt/vcmi
COPY entrypoint.sh /usr/local/bin/homm-entrypoint
COPY novnc-index.html /usr/share/novnc/index.html

RUN chmod +x /usr/local/bin/homm-entrypoint \
 && (getent passwd 1000 >/dev/null && userdel -r "$(getent passwd 1000 | cut -d: -f1)" || true) \
 && useradd -m -u 1000 -s /bin/bash player \
 && cd /opt/vcmi && ./_ensure_assets.sh \
 && mkdir -p /opt/vcmi/data/Saves \
 && chown -R player:player /opt/vcmi/data /opt/vcmi/Maps

USER player
WORKDIR /opt/vcmi

ENV DISPLAY=:1 \
    VNC_GEOMETRY=1280x800 \
    NOVNC_PORT=6080 \
    SDL_AUDIODRIVER=dummy \
    SDL_RENDER_DRIVER=software \
    SDL_FRAMEBUFFER_ACCELERATION=0 \
    LP_NUM_THREADS=1 \
    LD_LIBRARY_PATH=/opt/vcmi/lib

EXPOSE 6080
VOLUME ["/opt/vcmi/data/Saves"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD xdpyinfo -display :1 >/dev/null 2>&1 && pgrep -f websockify >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/homm-entrypoint"]
