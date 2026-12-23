#!/bin/bash
# Follow-up of run_m360_train.sh, Mip-NeRF 360 zoom-out protocol:
#   1. wait for the SSS training queue to finish,
#   2. evaluate every trained SSS model at the four test scales under all render modes
#      (scripts/window_eval_360.py),
#   3. train and evaluate the official Gaussian Blending code on the same scenes with the commands of
#      its README (single-scale training at x1; its own render.py scores the four test scales).
#
#   run_m360_followup.sh <scene> [<scene> ...]
#
# Log: runs/driver_m360.log (lines `m360 eval ...`, `m360 gb ...`, then M360_FOLLOWUP_DONE).

ROOT=<ws>
PYTHON=$ROOT/.venv/bin/python
OUT_ROOT=$ROOT/runs/m360_20261215
GB_REPO=$ROOT/third_party/gaussian_blending
GB_OUT=$OUT_ROOT/gb_official
LOG=$ROOT/runs/driver_m360.log
OUTDOOR="bicycle flowers garden stump treehill"

scene_dir() {
  local scene=$1
  if [ -d "$ROOT/data/mipnerf360/$scene/images" ]; then
    echo "$ROOT/data/mipnerf360/$scene"
  else
    echo "$ROOT/data/mipnerf360_extra/$scene"
  fi
}

# Downsampling factor of the training resolution: 4 outdoor, 2 indoor.
base_factor() {
  local scene=$1
  case " $OUTDOOR " in
    *" $scene "*) echo 4 ;;
    *) echo 2 ;;
  esac
}

evaluate_sss() {
  local scene=$1
  local run=$OUT_ROOT/${scene}_nu1e4
  if [ -f "$run/window_eval_360/window_eval_360.json" ]; then
    echo "m360 eval $scene skipped: result exists" >> "$LOG"
    return 0
  fi
  cd "$ROOT/sss" || return 1
  PYTHONPATH=$ROOT/ext_window "$PYTHON" scripts/window_eval_360.py \
    --model "$run/model" --out "$run/window_eval_360" > "$run/window_eval_360.log" 2>&1
  echo "m360 eval $scene exit=$? $(date +%H:%M)" >> "$LOG"
}

train_and_score_gb() {
  local scene=$1
  local out=$GB_OUT/$scene
  local data
  local factor
  data=$(scene_dir "$scene")
  factor=$(base_factor "$scene")

  if [ -e "$out" ]; then
    echo "m360 gb $scene skipped: $out exists" >> "$LOG"
    return 0
  fi
  mkdir -p "$GB_OUT"
  cd "$GB_REPO" || return 1

  local start_seconds
  start_seconds=$(date +%s)
  PYTHONPATH=$ROOT/ext_gb "$PYTHON" train.py -m "$out" -s "$data" \
    --filter3d --white_background --eval -r "$factor" --train_res 1.0 --quiet > "$GB_OUT/$scene.train.log" 2>&1
  local train_exit=$?
  local minutes=$(( ($(date +%s) - start_seconds) / 60 ))

  PYTHONPATH=$ROOT/ext_gb "$PYTHON" render.py -m "$out" -s "$data" \
    --filter3d --white_background --eval -r "$factor" --train_res 1.0 --skip_train --lpips --quiet > "$GB_OUT/$scene.render.log" 2>&1
  local render_exit=$?

  local psnr_line
  psnr_line=$(grep -o 'psnr_avg: [0-9.]*' "$GB_OUT/$scene.render.log" | awk '{printf "%s ", $2}')
  echo "m360 gb $scene train exit=$train_exit minutes=$minutes render exit=$render_exit PSNR 1, 1/2, 1/4, 1/8: $psnr_line $(date +%H:%M)" >> "$LOG"
}

until grep -q M360_TRAIN_DONE "$LOG" 2>/dev/null; do
  sleep 60
done

for scene in "$@"; do
  evaluate_sss "$scene"
done
echo "M360_SSS_EVAL_DONE $(date +%H:%M)" >> "$LOG"

for scene in "$@"; do
  train_and_score_gb "$scene"
done
echo "M360_FOLLOWUP_DONE $(date +%H:%M)" >> "$LOG"
