#!/bin/bash
# Original CoMoGaussian trained to its full 40k iterations on CoMoGaussian's pose copy, with the
# trajectory network saved next to every point cloud (train_orig_keep_kernel.py). The 40k model is the
# reference for the error breakdown of their method (paper: factory 29.32, 5-scene mean 31.02).
#
#   run_como_full.sh <scene> <port>

SCENE=$1
PORT=$2

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$ROOT/runs/como_20261208/full/$SCENE
LOG=$ROOT/runs/driver_como.log

if [ -e "$OUT" ]; then
  echo "$OUT exists already; remove it by hand to rerun"
  exit 1
fi
mkdir -p "$OUT"
cd "$ROOT/third_party/CoMoGaussian" || exit 1

START_SECONDS=$(date +%s)
"$PYTHON" train_orig_keep_kernel.py \
  -s "$DATA/$SCENE" -m "$OUT/model" --eval -r 1 --port "$PORT" \
  --test_iterations 8000 16000 24000 32000 40000 \
  --save_iterations 16000 40000 \
  > "$OUT/train.log" 2>&1
EXIT_CODE=$?
MINUTES=$(( ($(date +%s) - START_SECONDS) / 60 ))

PSNR_LINE=$(grep PSNR "$OUT/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
echo "full $SCENE exit=$EXIT_CODE minutes=$MINUTES PSNR 8k/16k/24k/32k/40k: $PSNR_LINE $(date +%H:%M)" >> "$LOG"
