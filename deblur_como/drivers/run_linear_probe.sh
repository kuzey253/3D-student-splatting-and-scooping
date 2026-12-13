#!/bin/bash
# Original CoMoGaussian with the exposure averaged in linear light (third_party/CoMoGaussian/train_linear.py),
# CoMoGaussian's pose copy, stopped at 16k. Diagnostic: how much of their missing detail is the
# image-formation mismatch? Two default runs on factory gave 28.92 and 29.46 at 16k, so every variant is
# run more than once (<repeat> only names the output folder).
#
#   run_linear_probe.sh <scene> <repeat> <port>

SCENE=$1
REPEAT=$2
PORT=$3

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$ROOT/runs/como_20261208/linear/${SCENE}_repeat$REPEAT
LOG=$ROOT/runs/driver_como.log
STOP_ITERATION=16000

if [ -e "$OUT" ]; then
  echo "$OUT exists already; remove it by hand to rerun"
  exit 1
fi
mkdir -p "$OUT"
cd "$ROOT/third_party/CoMoGaussian" || exit 1

START_SECONDS=$(date +%s)
STOP_AFTER=$STOP_ITERATION "$PYTHON" train_linear.py \
  -s "$DATA/$SCENE" -m "$OUT/model" --eval -r 1 --port "$PORT" \
  --test_iterations 4000 8000 12000 16000 \
  --save_iterations 16000 \
  > "$OUT/train.log" 2>&1
EXIT_CODE=$?
MINUTES=$(( ($(date +%s) - START_SECONDS) / 60 ))

PSNR_LINE=$(grep PSNR "$OUT/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
LPIPS_16K=$(grep LPIPS "$OUT/model/psnr.txt" 2>/dev/null | tail -1 | awk '{print $NF}')
echo "linear $SCENE repeat $REPEAT exit=$EXIT_CODE minutes=$MINUTES PSNR 4k/8k/12k/16k: $PSNR_LINE LPIPS 16k: $LPIPS_16K $(date +%H:%M)" >> "$LOG"
