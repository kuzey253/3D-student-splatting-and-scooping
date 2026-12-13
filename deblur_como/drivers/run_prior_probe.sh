#!/bin/bash
# Original CoMoGaussian + external sharp-image prior (third_party/CoMoGaussian/train_prior.py),
# CoMoGaussian's pose copy, stopped at 16k. Prior images: NAFNet-GoPro outputs of the blurry training views
# (tools/nafnet_deblur.py -> data/deblur/nafnet_prior/<scene>/gopro).
# Compare on factory with the original: 25.92 / 28.50 / 29.26 / 29.46 at 4k / 8k / 12k / 16k.
#
#   run_prior_probe.sh <scene> <tag> <prior weight> <iteration where the weight reaches zero, 0 = constant> <port>

SCENE=$1
TAG=$2
WEIGHT=$3
UNTIL=$4
PORT=$5

ROOT=<ws>
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=$ROOT/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
PRIOR=$ROOT/data/deblur/nafnet_prior/$SCENE/gopro
OUT=$ROOT/runs/como_20261208/prior/${SCENE}_$TAG
LOG=$ROOT/runs/driver_como.log
STOP_ITERATION=16000

if [ ! -d "$PRIOR" ]; then
  echo "no prior images in $PRIOR"
  exit 1
fi
if [ -e "$OUT" ]; then
  echo "$OUT exists already; remove it by hand to rerun"
  exit 1
fi
mkdir -p "$OUT"
cd "$ROOT/third_party/CoMoGaussian" || exit 1

PRIOR_DIR=$PRIOR PRIOR_WEIGHT=$WEIGHT PRIOR_UNTIL=$UNTIL STOP_AFTER=$STOP_ITERATION "$PYTHON" train_prior.py \
  -s "$DATA/$SCENE" -m "$OUT/model" --eval -r 1 --port "$PORT" \
  --test_iterations 4000 8000 12000 16000 \
  --save_iterations 8000 16000 \
  > "$OUT/train.log" 2>&1
EXIT_CODE=$?

PSNR_LINE=$(grep PSNR "$OUT/model/psnr.txt" 2>/dev/null | awk '{printf "%s ", $NF}')
echo "prior $SCENE $TAG (weight $WEIGHT until $UNTIL) exit=$EXIT_CODE PSNR 4k/8k/12k/16k: $PSNR_LINE $(date +%H:%M)" >> "$LOG"
