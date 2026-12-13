#!/bin/bash
# Original CoMoGaussian with more poses along the exposure trajectory (their --num_warp, default 9),
# CoMoGaussian's pose copy, stopped at 16k. Question: is their quality limited by the 9 poses?
# Compare on factory with the 9-pose original: 25.92 / 28.50 / 29.26 / 29.46 at 4k / 8k / 12k / 16k.
#
#   run_num_poses_probe.sh <scene> <number of poses> <port>

SCENE=$1
NUM_POSES=$2
PORT=$3

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$ROOT/runs/como_20261208/num_poses/${SCENE}_poses$NUM_POSES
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
  --num_warp "$NUM_POSES" \
  --test_iterations 4000 8000 12000 16000 \
  --save_iterations 8000 16000 \
  > "$OUT/train.log" 2>&1
EXIT_CODE=$?
MINUTES=$(( ($(date +%s) - START_SECONDS) / 60 ))

PSNR_LINE=$(grep PSNR "$OUT/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
echo "num_poses $SCENE $NUM_POSES exit=$EXIT_CODE minutes=$MINUTES PSNR 4k/8k/12k/16k: $PSNR_LINE $(date +%H:%M)" >> "$LOG"
