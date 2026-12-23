#!/bin/bash
# Gaussian Blending "2x2" variant (render at twice the test size, box-average) on the trained official GB
# models of the Mip-NeRF 360 zoom-out runs. No training. Result: gb_official/<scene>/gb_2x2/gb_2x2.json.
#
#   run_m360_gb_2x2.sh <scene> [<scene> ...]

ROOT=<ws>
PYTHON=$ROOT/.venv/bin/python
GB_REPO=$ROOT/third_party/gaussian_blending
GB_OUT=$ROOT/runs/m360_20261215/gb_official
OUTDOOR="bicycle flowers garden stump treehill"

scene_dir() {
  local scene=$1
  if [ -d "$ROOT/data/mipnerf360/$scene/images" ]; then
    echo "$ROOT/data/mipnerf360/$scene"
  else
    echo "$ROOT/data/mipnerf360_extra/$scene"
  fi
}

base_factor() {
  local scene=$1
  case " $OUTDOOR " in
    *" $scene "*) echo 4 ;;
    *) echo 2 ;;
  esac
}

cd "$ROOT/sss" || exit 1
for scene in "$@"; do
  PYTHONPATH=$ROOT/ext_gb "$PYTHON" scripts/m360_gb_2x2.py --gb_root "$GB_REPO" \
    --model "$GB_OUT/$scene" --source "$(scene_dir "$scene")" --factor "$(base_factor "$scene")" \
    --out "$GB_OUT/$scene/gb_2x2" > "$GB_OUT/$scene.gb_2x2.log" 2>&1
  echo "gb 2x2 $scene exit=$?"
  grep -E "^gb" "$GB_OUT/$scene.gb_2x2.log"
done
echo GB_2X2_DONE
