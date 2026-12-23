#!/bin/bash
# Mip-NeRF 360, zoom-out protocol of Gaussian Blending: train plain SSS at the benchmark's standard
# resolution (outdoor 1/4, indoor 1/2) on box-downsampled images, one scene after another.
# Same model settings as the multi-scale Blender runs (nu fixed at 1e4, no filter, no window), with the
# per-scene budget and schedule of the SSS configs. Evaluation at the four test scales is a separate step
# (scripts/window_eval_360.py).
#
#   run_m360_train.sh <scene> [<scene> ...]
#
# Output: runs/m360_20261215/<scene>_nu1e4/{config.json,train.log,model}; one line per scene in
# runs/driver_m360.log, then M360_TRAIN_DONE.

ROOT=<ws>
PYTHON=$ROOT/.venv/bin/python
OUT_ROOT=$ROOT/runs/m360_20261215
LOG=$ROOT/runs/driver_m360.log
export PYTHONPATH=$ROOT/ext_window

scene_dir() {
  local scene=$1
  if [ -d "$ROOT/data/mipnerf360/$scene/images" ]; then
    echo "$ROOT/data/mipnerf360/$scene"
  else
    echo "$ROOT/data/mipnerf360_extra/$scene"
  fi
}

# flowers and treehill have no SSS config; they use the config of bicycle (outdoor, same resolution).
config_of() {
  local scene=$1
  if [ -f "$ROOT/sss/configs/$scene.json" ]; then
    echo "$ROOT/sss/configs/$scene.json"
  else
    echo "$ROOT/sss/configs/bicycle.json"
  fi
}

train_scene() {
  local scene=$1
  local out=$OUT_ROOT/${scene}_nu1e4
  local data
  data=$(scene_dir "$scene")

  if [ -e "$out/model" ]; then
    echo "$scene skipped: $out/model exists" >> "$LOG"
    return 0
  fi
  if [ ! -d "$data/images_box" ]; then
    echo "$scene skipped: no images_box folder" >> "$LOG"
    return 1
  fi
  mkdir -p "$out"

  "$PYTHON" "$ROOT/sss/scripts/m360_make_config.py" --base "$(config_of "$scene")" --out "$out/config.json" || return 1

  local start_seconds
  start_seconds=$(date +%s)
  "$PYTHON" train.py -s "$data" -m "$out/model" --config "$out/config.json" > "$out/train.log" 2>&1
  local exit_code=$?
  local minutes=$(( ($(date +%s) - start_seconds) / 60 ))

  local last_test
  last_test=$(grep 'Evaluating test' "$out/train.log" | tail -1 | sed 's/.*PSNR //')
  echo "m360 train $scene exit=$exit_code minutes=$minutes test PSNR (training scale, in-training) $last_test $(date +%H:%M)" >> "$LOG"
}

cd "$ROOT/sss" || exit 1
mkdir -p "$OUT_ROOT"
for scene in "$@"; do
  train_scene "$scene"
done
echo "M360_TRAIN_DONE $(date +%H:%M)" >> "$LOG"
