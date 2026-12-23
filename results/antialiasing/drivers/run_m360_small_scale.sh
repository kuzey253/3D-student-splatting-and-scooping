#!/bin/bash
# Mip-NeRF 360 zoom-out: SSS trained with small-scale iterations (utils/small_scale_train.py), then
# evaluated at the four test scales under all render modes. Same data, budget and schedule as
# run_m360_train.sh; the only change is small_scale_prob / small_scale_window.
#
#   run_m360_small_scale.sh <probability> <windows> <scene> [<scene> ...]
#
# Output: runs/m360_20261215/<scene>_small_p<probability>_w<windows>/; one line per scene in
# runs/driver_m360_small.log, then M360_SMALL_DONE.

ROOT=<ws>
PYTHON=$ROOT/.venv/bin/python
OUT_ROOT=$ROOT/runs/m360_20261215
LOG=$ROOT/runs/driver_m360_small.log
export PYTHONPATH=$ROOT/ext_window

PROBABILITY=$1
WINDOWS=$2
shift 2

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

train_and_evaluate() {
  local scene=$1
  local out=$OUT_ROOT/${scene}_small_p${PROBABILITY}_w${WINDOWS}

  if [ -e "$out/model" ]; then
    echo "$scene skipped: $out/model exists" >> "$LOG"
    return 0
  fi
  mkdir -p "$out"

  "$PYTHON" "$ROOT/sss/scripts/m360_make_config.py" --base "$(config_of "$scene")" --out "$out/config.json" \
    --set "small_scale_prob=$PROBABILITY" "small_scale_window=$WINDOWS" || return 1

  local start_seconds
  start_seconds=$(date +%s)
  "$PYTHON" train.py -s "$(scene_dir "$scene")" -m "$out/model" --config "$out/config.json" > "$out/train.log" 2>&1
  local train_exit=$?
  local minutes=$(( ($(date +%s) - start_seconds) / 60 ))

  "$PYTHON" scripts/window_eval_360.py --model "$out/model" --out "$out/window_eval_360" > "$out/window_eval_360.log" 2>&1
  local eval_exit=$?

  echo "m360 small $scene p=$PROBABILITY w=$WINDOWS train exit=$train_exit minutes=$minutes eval exit=$eval_exit $(date +%H:%M)" >> "$LOG"
}

cd "$ROOT/sss" || exit 1
for scene in "$@"; do
  train_and_evaluate "$scene"
done
echo "M360_SMALL_DONE $(date +%H:%M)" >> "$LOG"
