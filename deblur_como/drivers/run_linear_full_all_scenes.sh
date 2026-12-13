#!/bin/bash
# Linear-light CoMoGaussian (third_party/CoMoGaussian/train_linear.py) trained to the full 40k iterations
# on the five Deblur-NeRF synthetic scenes, CoMoGaussian's pose copy. Same length as the paper, so the
# result is compared with the paper's numbers directly (no rerun of the original).
#
#   run_linear_full_all_scenes.sh <port>

PORT=$1

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
LOG=$ROOT/runs/driver_como.log
SCENES="blurfactory blurcozy2room blurpool blurtanabata blurwine"

run_scene() {
  local scene=$1
  local out=$ROOT/runs/como_20261208/linear_full/$scene

  if [ -e "$out" ]; then
    echo "$out exists already; remove it by hand to rerun"
    return 1
  fi
  mkdir -p "$out"

  local start_seconds
  start_seconds=$(date +%s)
  "$PYTHON" train_linear.py \
    -s "$DATA/$scene" -m "$out/model" --eval -r 1 --port "$PORT" \
    --test_iterations 8000 16000 24000 32000 40000 \
    --save_iterations 40000 \
    > "$out/train.log" 2>&1
  local exit_code=$?
  local minutes=$(( ($(date +%s) - start_seconds) / 60 ))

  local psnr_line
  local last_metrics
  psnr_line=$(grep PSNR "$out/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
  last_metrics=$(grep SSIM "$out/model/psnr.txt" 2>/dev/null | tail -1 | awk '{print "SSIM", $(NF-2), "LPIPS", $NF}')
  echo "linear_full $scene exit=$exit_code minutes=$minutes PSNR 8k/16k/24k/32k/40k: $psnr_line 40k: $last_metrics $(date +%H:%M)" >> "$LOG"
}

cd "$ROOT/third_party/CoMoGaussian" || exit 1
for scene in $SCENES; do
  run_scene "$scene"
done
echo "LINEAR_FULL_ALL_SCENES_DONE $(date +%H:%M)" >> "$LOG"
