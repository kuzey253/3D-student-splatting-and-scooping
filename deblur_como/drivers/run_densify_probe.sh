#!/bin/bash
# Original CoMoGaussian with a lower densification threshold (their --densify_grad_threshold, default 0.0002),
# CoMoGaussian's pose copy, stopped at 16k. Question: is the missing fine detail a lack of Gaussians?
# The default ends with about 61k Gaussians on factory; two default runs gave 28.92 and 29.46 at 16k.
#
#   run_densify_probe.sh <scene> <threshold> <port>

SCENE=$1
THRESHOLD=$2
PORT=$3

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$ROOT/runs/como_20261208/densify/${SCENE}_threshold$THRESHOLD
LOG=$ROOT/runs/driver_como.log
STOP_ITERATION=16000

if [ -e "$OUT" ]; then
  echo "$OUT exists already; remove it by hand to rerun"
  exit 1
fi
mkdir -p "$OUT"
cd "$ROOT/third_party/CoMoGaussian" || exit 1

START_SECONDS=$(date +%s)
STOP_AFTER=$STOP_ITERATION "$PYTHON" train_orig_keep_kernel.py \
  -s "$DATA/$SCENE" -m "$OUT/model" --eval -r 1 --port "$PORT" \
  --densify_grad_threshold "$THRESHOLD" \
  --test_iterations 4000 8000 12000 16000 \
  --save_iterations 16000 \
  > "$OUT/train.log" 2>&1
EXIT_CODE=$?
MINUTES=$(( ($(date +%s) - START_SECONDS) / 60 ))

PSNR_LINE=$(grep PSNR "$OUT/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
GAUSSIANS=$(grep -a -m1 "element vertex" "$OUT/model/point_cloud/iteration_$STOP_ITERATION/point_cloud.ply" | awk '{print $3}')
echo "densify $SCENE threshold $THRESHOLD exit=$EXIT_CODE minutes=$MINUTES gaussians=$GAUSSIANS PSNR 4k/8k/12k/16k: $PSNR_LINE $(date +%H:%M)" >> "$LOG"
