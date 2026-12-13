#!/bin/bash
# CoMoGaussian with a stochastic exposure (third_party/CoMoGaussian/train_stoch.py): per iteration only
# <fresh> of the 9 trajectory poses are rendered, the others come from a cache. CoMoGaussian's pose copy.
# Compare on factory with the original (10 renders per iteration): two runs gave 28.21 / 28.50 at 8k and
# 28.92 / 29.46 at 16k, about 25 minutes to 16k on a free GPU.
#
#   run_stoch_probe.sh <scene> <fresh poses per iteration> <port> [stop iteration, default 16000]

SCENE=$1
FRESH=$2
PORT=$3
STOP_ITERATION=${4:-16000}

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$ROOT/runs/como_20261208/stoch/${SCENE}_fresh${FRESH}_stop$STOP_ITERATION
LOG=$ROOT/runs/driver_como.log

if [ -e "$OUT" ]; then
  echo "$OUT exists already; remove it by hand to rerun"
  exit 1
fi
mkdir -p "$OUT"
cd "$ROOT/third_party/CoMoGaussian" || exit 1

START_SECONDS=$(date +%s)
STOCH_FRESH=$FRESH STOP_AFTER=$STOP_ITERATION "$PYTHON" train_stoch.py \
  -s "$DATA/$SCENE" -m "$OUT/model" --eval -r 1 --port "$PORT" \
  --test_iterations 4000 8000 12000 16000 24000 32000 40000 \
  --save_iterations 16000 40000 \
  > "$OUT/train.log" 2>&1
EXIT_CODE=$?
MINUTES=$(( ($(date +%s) - START_SECONDS) / 60 ))

PSNR_LINE=$(grep PSNR "$OUT/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
echo "stoch $SCENE fresh $FRESH stop $STOP_ITERATION exit=$EXIT_CODE minutes=$MINUTES PSNR every 4k then 8k: $PSNR_LINE $(date +%H:%M)" >> "$LOG"
