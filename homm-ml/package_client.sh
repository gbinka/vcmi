#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${HOMM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
VCMI_DIR="$ROOT_DIR/vcmi-gym/vcmi"
REL_BIN_DIR="$VCMI_DIR/rel/bin"
ENV_LIB_DIR="$ROOT_DIR/.env/lib"

OUT_DIR="$ROOT_DIR/dist"
WITH_ASSETS=0
CUSTOM_MODEL=""
KEEP_STAGING=0
STAGE_ONLY=0
BUNDLE_NAME_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: ./package_client.sh [options]

Builds a portable Linux x86_64 archive of VCMI 1.8.0 (vcmiclient, vcmiserver,
mlclient-cli) preconfigured with the trained MMAI v15 ONNX battle AI.

Options:
  --with-assets      Include Data/ (861 MB), full Maps/ (5 MB), and Mp3/ (76 MB)
                     for a 100% standalone ~1 GB archive.
                     Without this flag (default), creates a ~100 MB "lite" archive
                     containing binaries, libs, config, Mods (with ONNX model),
                     and Maps/gym/; play.sh will auto-detect or link Data/Mp3
                     on the target PC (e.g. ~/.local/share/vcmi or Flatpak VCMI).
  --model <path>     Path to a specific .onnx model file to bundle as
                     homm_simple_v15_best.onnx (defaults to current Mods/mmai/models/
                     homm_simple_v15_best.onnx or checkpoints/.../best_model.onnx).
  --out <dir>        Output directory for the archive (default: ./dist).
  --keep-staging     Keep the unpacked staging directory next to the archive.
  --stage-only       Only create the unpacked staging directory (no .tar.gz);
                     used by docker/build.sh.
  --name <dir>       Fixed name of the staging directory / archive.
  -h, --help         Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-assets)
      WITH_ASSETS=1
      shift
      ;;
    --model)
      CUSTOM_MODEL="${2:?Missing path for --model}"
      shift 2
      ;;
    --out)
      OUT_DIR="${2:?Missing path for --out}"
      shift 2
      ;;
    --keep-staging)
      KEEP_STAGING=1
      shift
      ;;
    --stage-only)
      STAGE_ONLY=1
      KEEP_STAGING=1
      shift
      ;;
    --name)
      BUNDLE_NAME_OVERRIDE="${2:?Missing value for --name}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

for req in "$REL_BIN_DIR/vcmiclient" "$REL_BIN_DIR/vcmiserver" "$REL_BIN_DIR/mlclient-cli"; do
  if [[ ! -x "$req" ]]; then
    echo "Error: missing compiled binary: $req" >&2
    exit 1
  fi
done

STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ "$WITH_ASSETS" -eq 1 ]]; then
  BUNDLE_NAME="vcmi-mmai-client-full-${STAMP}"
else
  BUNDLE_NAME="vcmi-mmai-client-lite-${STAMP}"
fi

if [[ -n "$BUNDLE_NAME_OVERRIDE" ]]; then
  BUNDLE_NAME="$BUNDLE_NAME_OVERRIDE"
fi

mkdir -p "$OUT_DIR"
STAGE_DIR="$OUT_DIR/$BUNDLE_NAME"
ARCHIVE_PATH="$OUT_DIR/${BUNDLE_NAME}.tar.gz"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"/{lib,glibc,data/config,data/Saves/ai_models,Maps}

echo "[1/6] Copying VCMI binaries and shared libraries..."
cp -a "$REL_BIN_DIR/vcmiclient" "$STAGE_DIR/.vcmiclient.bin"
cp -a "$REL_BIN_DIR/vcmiserver" "$STAGE_DIR/.vcmiserver.bin"
cp -a "$REL_BIN_DIR/mlclient-cli" "$STAGE_DIR/.mlclient-cli.bin"
for vcmi_so in "$REL_BIN_DIR"/lib*.so*; do
  [[ -e "$vcmi_so" ]] && cp -aL "$vcmi_so" "$STAGE_DIR/lib/"
done

echo "[2/6] Collecting non-glibc .so dependencies from .env and system..."
copy_so_with_soname() {
  local src="$1"
  local dst_dir="$2"
  local base real_src real_base
  base="$(basename "$src")"
  real_src="$(readlink -f "$src")"
  real_base="$(basename "$real_src")"

  cp -uL "$real_src" "$dst_dir/$real_base"
  if [[ "$base" != "$real_base" && ! -e "$dst_dir/$base" ]]; then
    ln -s "$real_base" "$dst_dir/$base"
  fi
}

# Collect all resolved library paths via ldd across our ELF binaries and VCMI libs.
# Skip core glibc / ld-linux and hardware-specific graphics/audio libs (loaded from target host).
mapfile -t LDD_LIBS < <(
  LD_LIBRARY_PATH="$ENV_LIB_DIR:$REL_BIN_DIR:${LD_LIBRARY_PATH:-}" \
    ldd "$REL_BIN_DIR/vcmiclient" \
        "$REL_BIN_DIR/vcmiserver" \
        "$REL_BIN_DIR/mlclient-cli" \
        "$REL_BIN_DIR/libvcmi.so" \
        "$REL_BIN_DIR/libmlclient.so" \
        "$REL_BIN_DIR/libmlserverplugin.so" \
    | awk '/=> \// {print $3}' \
    | sort -u
)

for lib_path in "${LDD_LIBS[@]}"; do
  lib_base="$(basename "$lib_path")"
  case "$lib_base" in
    libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|librt.so.*|libresolv.so.*|ld-linux-x86-64.so.*)
      continue
      ;;
    libvcmi.so*|libmlclient.so*|libmlserverplugin.so*)
      continue
      ;;
    *)
      copy_so_with_soname "$lib_path" "$STAGE_DIR/lib"
      ;;
  esac
done

# sdl2-compat dlopens libSDL3.so.0 at runtime, so ldd does not list it directly.
for sdl3 in "$ENV_LIB_DIR"/libSDL3.so*; do
  if [[ -e "$sdl3" && "$sdl3" != *.a ]]; then
    copy_so_with_soname "$sdl3" "$STAGE_DIR/lib"
  fi
done

echo "[3/6] Bundling glibc fallback (for older distros such as Ubuntu 22.04/24.04)..."
GLIBC_LIBS=(
  ld-linux-x86-64.so.2
  libc.so.6
  libm.so.6
  libdl.so.2
  libpthread.so.0
  librt.so.1
  libresolv.so.2
  libnss_files.so.2
  libnss_dns.so.2
)
for g in "${GLIBC_LIBS[@]}"; do
  for search_dir in /lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu /lib64; do
    if [[ -e "$search_dir/$g" ]]; then
      copy_so_with_soname "$search_dir/$g" "$STAGE_DIR/glibc"
      break
    fi
  done
done
chmod +x "$STAGE_DIR/glibc/ld-linux-x86-64.so.2"

echo "[4/6] Copying config, scripts, Mods, and trained MMAI ONNX model..."
cp -aL "$VCMI_DIR/config" "$STAGE_DIR/config"
cp -aL "$VCMI_DIR/scripts" "$STAGE_DIR/scripts"
cp -aL "$VCMI_DIR/Mods" "$STAGE_DIR/Mods"

# Copy non-asset data configs/saves (excluding Data/Maps/Mp3 symlinks & huge logs)
for cfg in filesystem.json keyBindingsConfig.json modSettings.json modSettings-mods.json persistentStorage.json; do
  if [[ -f "$VCMI_DIR/data/config/$cfg" ]]; then
    cp -aL "$VCMI_DIR/data/config/$cfg" "$STAGE_DIR/data/config/$cfg"
  fi
done

# Ensure settings.json enables MMAI in combat and EmptyAI on adventure map
# (Nullkiller2 is disabled in this build: -DENABLE_NULLKILLER2_AI=OFF).
cat > "$STAGE_DIR/data/config/settings.json" <<'EOF'
{
  "adventure" : {
    "enemyMoveTime" : 25,
    "heroMoveTime" : 25
  },
  "ai" : {
    "adventureAlliedAI" : "EmptyAI",
    "adventureEnemyAI" : "EmptyAI",
    "combatAlliedAI" : "BattleAI",
    "combatEnemyAI" : "MMAI",
    "combatNeutralAI" : "MMAI"
  },
  "general" : {
    "music" : 40,
    "sound" : 70
  },
  "mods" : {
    "validation" : "off"
  },
  "video" : {
    "resolution" : {
      "width" : 1280,
      "height" : 720
    },
    "fullscreen" : false
  }
}
EOF

# Install requested or latest best ONNX model
mkdir -p "$STAGE_DIR/Mods/mmai/models" "$STAGE_DIR/Mods/mmai/config"
if [[ -n "$CUSTOM_MODEL" ]]; then
  if [[ ! -f "$CUSTOM_MODEL" ]]; then
    echo "Error: --model not found: $CUSTOM_MODEL" >&2
    exit 1
  fi
  cp -f "$CUSTOM_MODEL" "$STAGE_DIR/Mods/mmai/models/homm_simple_v15_best.onnx"
  cp -f "$CUSTOM_MODEL" "$STAGE_DIR/data/Saves/ai_models/homm_simple_v15_best.onnx"
else
  for candidate in \
    "$VCMI_DIR/Mods/mmai/models/homm_simple_v15_best.onnx" \
    "$ROOT_DIR/checkpoints/simple_v15_3gpu/best_model.onnx" \
    "$ROOT_DIR/checkpoints/simple_v15_3gpu/latest_model.onnx"; do
    if [[ -f "$candidate" ]]; then
      cp -f "$candidate" "$STAGE_DIR/Mods/mmai/models/homm_simple_v15_best.onnx"
      cp -f "$candidate" "$STAGE_DIR/data/Saves/ai_models/homm_simple_v15_best.onnx"
      echo "    Bundled ONNX model: $candidate"
      break
    fi
  done
  if [[ -f "$VCMI_DIR/Mods/mmai/models/homm_simple_v15_latest.onnx" ]]; then
    cp -f "$VCMI_DIR/Mods/mmai/models/homm_simple_v15_latest.onnx" "$STAGE_DIR/Mods/mmai/models/homm_simple_v15_latest.onnx"
  fi
fi

cat > "$STAGE_DIR/Mods/mmai/config/mmai-settings.json" <<'EOF'
{
  "models": {
    "attacker": "homm_simple_v15_best.onnx",
    "defender": "homm_simple_v15_best.onnx"
  },
  "fallback": "BattleAI",
  "temperature": 0,
  "seed": 0
}
EOF

echo "[5/6] Copying maps/assets and generating portable launchers..."
if [[ -d "$ROOT_DIR/vcmi-gym/maps/gym" ]]; then
  cp -aL "$ROOT_DIR/vcmi-gym/maps/gym" "$STAGE_DIR/Maps/gym"
fi

if [[ "$WITH_ASSETS" -eq 1 ]]; then
  for asset_dir in Data Mp3; do
    if [[ -d "$ROOT_DIR/$asset_dir" ]]; then
      cp -aL "$ROOT_DIR/$asset_dir" "$STAGE_DIR/$asset_dir"
    fi
  done
  if [[ -d "$ROOT_DIR/Maps" ]]; then
    # Copy .h3m/.tut maps without clobbering Maps/gym
    find "$ROOT_DIR/Maps" -maxdepth 1 -type f -exec cp -aL {} "$STAGE_DIR/Maps/" \;
  fi
fi

cat > "$STAGE_DIR/_exec_vcmi.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_BIN="$1"
shift

cd "$BUNDLE_DIR"

if [[ "${VCMI_USE_BUNDLED_GLIBC:-}" == "1" ]]; then
  exec "$BUNDLE_DIR/glibc/ld-linux-x86-64.so.2" \
    --library-path "$BUNDLE_DIR/lib:$BUNDLE_DIR/glibc" \
    "$BUNDLE_DIR/.${TARGET_BIN}.bin" "$@"
fi

# Probe whether host glibc satisfies the binaries' symbol requirements.
if LD_LIBRARY_PATH="$BUNDLE_DIR/lib:${LD_LIBRARY_PATH:-}" "$BUNDLE_DIR/.vcmiclient.bin" --version >/dev/null 2>&1; then
  export LD_LIBRARY_PATH="$BUNDLE_DIR/lib:${LD_LIBRARY_PATH:-}"
  exec "$BUNDLE_DIR/.${TARGET_BIN}.bin" "$@"
fi

export VCMI_USE_BUNDLED_GLIBC=1
exec "$BUNDLE_DIR/glibc/ld-linux-x86-64.so.2" \
  --library-path "$BUNDLE_DIR/lib:$BUNDLE_DIR/glibc" \
  "$BUNDLE_DIR/.${TARGET_BIN}.bin" "$@"
EOF
chmod +x "$STAGE_DIR/_exec_vcmi.sh"

for bin_name in vcmiclient vcmiserver mlclient-cli; do
  cat > "$STAGE_DIR/$bin_name" <<EOF
#!/usr/bin/env bash
BUNDLE_DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
exec "\$BUNDLE_DIR/_exec_vcmi.sh" "$bin_name" "\$@"
EOF
  chmod +x "$STAGE_DIR/$bin_name"
done

cat > "$STAGE_DIR/_ensure_assets.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS_HINT="${1:-${HOMM_ASSETS_DIR:-}}"

ensure_link_if_missing() {
  local src="$1"
  local dst="$2"
  if [[ -e "$src" && ! -e "$dst" ]]; then
    ln -s "$src" "$dst"
  fi
}

find_assets_root() {
  local candidates=()
  if [[ -n "$ASSETS_HINT" ]]; then
    candidates+=("$ASSETS_HINT")
  fi
  candidates+=(
    "$HOME/.local/share/vcmi"
    "$HOME/.var/app/eu.vcmi.VCMI/data/vcmi"
    "${HOMM_ROOT:-/nonexistent}"
  )
  for c in "${candidates[@]}"; do
    if [[ -d "$c/Data" ]]; then
      echo "$c"
      return 0
    fi
  done
  return 1
}

if [[ ! -d "$BUNDLE_DIR/Data" ]]; then
  if FOUND_ROOT="$(find_assets_root)"; then
    echo "[assets] Using HoMM3 assets from: $FOUND_ROOT"
    ensure_link_if_missing "$FOUND_ROOT/Data" "$BUNDLE_DIR/Data"
    ensure_link_if_missing "$FOUND_ROOT/Mp3" "$BUNDLE_DIR/Mp3"
    if [[ -d "$FOUND_ROOT/Maps" ]]; then
      for m in "$FOUND_ROOT/Maps"/*; do
        [[ -e "$m" ]] || continue
        base="$(basename "$m")"
        [[ "$base" == "gym" ]] && continue
        ensure_link_if_missing "$m" "$BUNDLE_DIR/Maps/$base"
      done
    fi
  else
    cat >&2 <<'ERR'
[ERROR] Missing HoMM3 game assets (Data/ directory with H3bitmap.lod, etc.).

Either:
  1) Pass your existing HoMM3 folder (containing Data/, Maps/, Mp3/):
       HOMM_ASSETS_DIR=/path/to/homm ./play.sh
     or link them manually into this folder:
       ln -s /path/to/homm/Data ./Data
       ln -s /path/to/homm/Mp3  ./Mp3
  2) Or rebuild the archive on the training server with:
       ./package_client.sh --with-assets
ERR
    exit 1
  fi
fi

# VCMI ML build resolves ./data/* when running from BUNDLE_DIR
ensure_link_if_missing "$BUNDLE_DIR/Data" "$BUNDLE_DIR/data/Data"
ensure_link_if_missing "$BUNDLE_DIR/Maps" "$BUNDLE_DIR/data/Maps"
ensure_link_if_missing "$BUNDLE_DIR/Mp3" "$BUNDLE_DIR/data/Mp3"
ensure_link_if_missing "$BUNDLE_DIR/Mods" "$BUNDLE_DIR/data/Mods"
EOF
chmod +x "$STAGE_DIR/_ensure_assets.sh"

cat > "$STAGE_DIR/play.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$BUNDLE_DIR/_ensure_assets.sh" "${HOMM_ASSETS_DIR:-}"

cd "$BUNDLE_DIR"
exec "$BUNDLE_DIR/vcmiclient" --disable-video -i "$@"
EOF
chmod +x "$STAGE_DIR/play.sh"

cat > "$STAGE_DIR/watch_ai_battle.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$BUNDLE_DIR/_ensure_assets.sh" "${HOMM_ASSETS_DIR:-}"

cd "$BUNDLE_DIR"
# Runs a live GUI battle of our trained MMAI_MODEL against BattleAI on gym/ml-eval.vmap.
exec "$BUNDLE_DIR/mlclient-cli" \
  --map "${VCMI_MAP:-gym/ml-eval.vmap}" \
  --left-ai MMAI_MODEL \
  --left-model SAVES/ai_models/homm_simple_v15_best.onnx \
  --right-ai "${VCMI_OPP:-BattleAI}" \
  --random-armies \
  --random-obstacles 1 \
  --random-terrain-chance 100 \
  "$@"
EOF
chmod +x "$STAGE_DIR/watch_ai_battle.sh"

cat > "$STAGE_DIR/README.txt" <<'EOF'
VCMI 1.8.0 (mmai-ml) + Trained MMAI v15 Battle AI — Portable Linux x86_64 Bundle
===============================================================================

Quick start:
  1. Unpack on your Linux desktop:
       tar -xzf vcmi-mmai-client-*.tar.gz
       cd vcmi-mmai-client-*

  2. Play HoMM3 against the trained MMAI battle AI:
       ./play.sh
     Or jump straight into a gym test map:
       ./play.sh --testmap gym/ml-eval.vmap

     (If this is a "lite" archive without Data/, play.sh auto-detects Data/Mp3
      in ~/.local/share/vcmi or ~/.var/app/eu.vcmi.VCMI/data/vcmi, or you can
      point it to your HoMM3 folder with:
        HOMM_ASSETS_DIR=/path/to/homm ./play.sh)

  3. Watch a random-army GUI battle (trained MMAI_MODEL vs BattleAI):
       ./watch_ai_battle.sh
     (You can override opponent or map, e.g.:
        VCMI_OPP=VIPBot ./watch_ai_battle.sh
        ./watch_ai_battle.sh --right-ai MMAI_MODEL --right-model SAVES/ai_models/homm_simple_v15_best.onnx)

Notes:
  - data/config/settings.json is preconfigured with:
      combatEnemyAI = "MMAI", combatNeutralAI = "MMAI",
      adventureEnemyAI = "EmptyAI" (because Nullkiller2 is disabled in this build).
  - The bundled ONNX model is in Mods/mmai/models/homm_simple_v15_best.onnx
    (and mirrored in data/Saves/ai_models/homm_simple_v15_best.onnx for mlclient-cli).
    To test a newer checkpoint later, just replace that single 18 MB .onnx file.
  - Bundled glibc fallback is included in glibc/ so it also runs on older
    distros (Ubuntu 22.04 / 24.04) where system glibc < 2.43.
EOF

if [[ "$STAGE_ONLY" -eq 1 ]]; then
  echo "[6/6] Staging only (no archive): $STAGE_DIR"
  exit 0
fi

echo "[6/6] Packing archive: $ARCHIVE_PATH"
tar -C "$OUT_DIR" -czf "$ARCHIVE_PATH" "$BUNDLE_NAME"

if [[ "$KEEP_STAGING" -eq 0 ]]; then
  rm -rf "$STAGE_DIR"
fi

ls -lh "$ARCHIVE_PATH"
echo "Done! Copy to your desktop with:"
echo "  scp $(whoami)@$(hostname -I | awk '{print $1}'):$ARCHIVE_PATH ."
