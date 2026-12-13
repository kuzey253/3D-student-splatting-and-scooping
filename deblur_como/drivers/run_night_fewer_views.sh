#!/bin/bash
# Night queue 2026-12-10: how much does ORIGINAL CoMoGaussian depend on the number of blurry views?
# Deblur-NeRF synthetic, CoMoGaussian's pose copy, every run stopped at 16k, one run at a time.
# Per scene: all training views (step 1), every 2nd (step 2), every 4th (step 4).
# factory with all views exists already (blurfactory_cd: 25.92 / 28.50 / 29.26 / 29.46), so it is skipped.
#
# Results: <run>/model/psnr.txt (test PSNR at 4k / 8k / 12k / 16k); one line per run in driver_como.log.

RUNS=<ws>/runs
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT_ROOT=$RUNS/como_20261208/fewer_views
LOG=$RUNS/driver_como.log
STOP_ITERATION=16000
PORT=6090

wait_for_phys_probes() {
  # the three phys probes share the GPU; each writes one "stopped at" line when it ends
  local waited_minutes=0
  while [ "$(grep -c 'phys_.* stopped at' "$LOG")" -lt 3 ] && [ "$waited_minutes" -lt 120 ]; do
    sleep 60
    waited_minutes=$((waited_minutes + 1))
  done
}

train_one() {
  local scene=$1
  local step=$2
  local out=$OUT_ROOT/${scene}_step$step

  if [ -e "$out" ]; then
    echo "$scene step $step: $out exists, skipped" >> "$LOG"
    return
  fi
  mkdir -p "$out"

  TRAIN_VIEW_STEP=$step STOP_AFTER=$STOP_ITERATION "$PYTHON" train_fewer_views.py \
    -s "$DATA/$scene" -m "$out/model" --eval -r 1 --port "$PORT" \
    --test_iterations 4000 8000 12000 16000 \
    --save_iterations 16000 \
    > "$out/train.log" 2>&1
  local exit_code=$?

  local psnr_line
  psnr_line=$(grep PSNR "$out/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
  echo "fewer_views $scene step $step exit=$exit_code PSNR 4k/8k/12k/16k: $psnr_line $(date +%H:%M)" >> "$LOG"
}

cd <ws>/third_party/CoMoGaussian || exit 1
mkdir -p "$OUT_ROOT"
wait_for_phys_probes
echo "NIGHT fewer_views queue started $(date +%H:%M)" >> "$LOG"

train_one blurfactory 2
train_one blurfactory 4
for scene in blurcozy2room blurtanabata blurwine blurpool; do
  for step in 1 2 4; do
    train_one "$scene" "$step"
  done
done

echo "NIGHT_FEWER_VIEWS_DONE $(date +%H:%M)" >> "$LOG"
