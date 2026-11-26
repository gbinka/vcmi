#!/usr/bin/env bash
# Packs everything that must NOT go to GitHub into one ZIP (homm-mmai-assets/...):
#   Data/ Mp3/ Maps/   original HoMM3 files (copyrighted - keep private)
#   models/            all trained / official MMAI .onnx models
#   checkpoints/       run configs, metrics, tournaments + resumable best/final checkpoints
#   prebuilt/bundle/   portable Linux x86_64 VCMI build (binaries + libs, no assets/models)
#
#   source <workspace>/activate.sh && homm-ml/pack_assets_zip.sh [out.zip]
# Restore on another machine with: homm-ml/bootstrap.sh <workspace> <zip>
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${HOMM_ROOT:?source <workspace>/activate.sh first}"
OUT="${1:-$W/dist/homm-mmai-assets-$(date +%Y%m%d).zip}"
STAGE="$(mktemp -d "$W/dist/.zipstage.XXXXXX")"
A="$STAGE/homm-mmai-assets"
mkdir -p "$A"/{models,checkpoints,prebuilt,Maps}

echo "[zip] staging in $STAGE"
ln -s "$W/Data" "$A/Data"
ln -s "$W/Mp3" "$A/Mp3"
find -L "$W/Maps" -maxdepth 1 -type f -exec ln -s {} "$A/Maps/" \;
for m in "$W/vcmi-gym/vcmi/Mods/mmai/models"/*.onnx; do ln -s "$(readlink -f "$m")" "$A/models/"; done

copy_run() {  # run_dir, checkpoint tags...
  local run="$1"; shift
  local name; name="$(basename "$run")"
  mkdir -p "$A/checkpoints/$name/checkpoints"
  for f in "$run"/*.json "$run"/metrics.jsonl "$run"/train.log; do
    [[ -e "$f" ]] && ln -s "$f" "$A/checkpoints/$name/"
  done
  for tag in "$@"; do
    [[ -d "$run/checkpoints/$tag" ]] && ln -s "$run/checkpoints/$tag" "$A/checkpoints/$name/checkpoints/$tag"
  done
}
copy_run "$W/checkpoints/target_ehgt_v15_12h" best final
copy_run "$W/checkpoints/simple_v15_3gpu" best final

echo "[zip] staging prebuilt client bundle ..."
"$HERE/package_client.sh" --stage-only --out "$STAGE/pb" --name bundle >/dev/null
rm -f "$STAGE/pb/bundle/Mods/mmai/models/"*.onnx "$STAGE/pb/bundle/data/Saves/ai_models/"*.onnx
mv "$STAGE/pb/bundle" "$A/prebuilt/bundle"

cat > "$A/README.txt" <<'EOF'
HoMM3 MMAI assets (private - do not publish: contains original HoMM3 game files)

Restore on a Linux x86_64 machine:
  git clone -b homm-mmai-training git@github.com:gbinka/vcmi.git ~/homm-src/vcmi
  ~/homm-src/vcmi/homm-ml/bootstrap.sh ~/homm /path/to/this.zip
Then follow homm-ml/README.md (Docker/noVNC without compiling, or full training setup).

Resume training:  checkpoints/<run>/checkpoints/{best,final}/checkpoint.pt (--auto-resume picks the newest)
Models:           models/*.onnx (homm_target_v15_best = champion EHGT, used by default)
EOF

echo "[zip] writing $OUT ..."
mkdir -p "$(dirname "$OUT")"
python3 - "$STAGE" "$OUT" <<'PY'
import os, sys, zipfile
stage, out = sys.argv[1], sys.argv[2]
store = {'.lod', '.snd', '.vid', '.mp3', '.pac', '.zip', '.gz', '.png'}
n = 0
with zipfile.ZipFile(out, 'w', allowZip64=True) as z:
    for root, dirs, files in os.walk(os.path.join(stage, 'homm-mmai-assets'), followlinks=True):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            arc = os.path.relpath(p, stage)
            if os.path.islink(p) and not os.readlink(p).startswith('/'):
                # relative symlink inside the prebuilt bundle (libfoo.so.1 -> libfoo.so.1.2): keep it a link
                info = zipfile.ZipInfo(arc)
                info.external_attr = (0o120777 << 16)
                z.writestr(info, os.readlink(p))
                n += 1
                continue
            if os.path.islink(p) and not os.path.exists(p):
                continue
            ext = os.path.splitext(f)[1].lower()
            comp = zipfile.ZIP_STORED if ext in store else zipfile.ZIP_DEFLATED
            z.write(p, arc, compress_type=comp, compresslevel=6 if comp == zipfile.ZIP_DEFLATED else None)
            n += 1
print(f"[zip] {n} files")
PY
rm -rf "$STAGE"
ls -lh "$OUT"
