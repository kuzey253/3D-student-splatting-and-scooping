#!/bin/bash
# Re-run the official Gaussian Blending render.py on the trained Mip-NeRF 360 models with --vis, so that
# its renders and ground-truth images are saved (test_<scale>/ours_-1/{renders,gt}) for the cross-check
# of scripts/m360_crosscheck.py. No training; same flags as run_m360_followup.sh plus --vis.
#
#   run_m360_gb_rerender.sh <scene> [<scene> ...]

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

cd "$GB_REPO" || exit 1
for scene in "$@"; do
  PYTHONPATH=$ROOT/ext_gb "$PYTHON" render.py -m "$GB_OUT/$scene" -s "$(scene_dir "$scene")" \
    --filter3d --white_background --eval -r "$(base_factor "$scene")" --train_res 1.0 \
    --skip_train --lpips --vis --quiet > "$GB_OUT/$scene.rerender.log" 2>&1
  echo "gb rerender $scene exit=$? PSNR: $(grep -o 'psnr_avg: [0-9.]*' "$GB_OUT/$scene.rerender.log" | awk '{printf "%s ", $2}')"
done
echo GB_RERENDER_DONE
