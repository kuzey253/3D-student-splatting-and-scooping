#!/bin/bash
# CoMoGaussian with a physically constrained exposure model (third_party/CoMoGaussian/train_phys.py),
# factory, CoMoGaussian's pose copy, stopped at 16k. Compare with the original: 25.92 / 28.50 / 29.26 / 29.46.
#
#   run_phys_probe.sh <variant> <port>
#
#   anchor   trajectory passes through the given pose; their weights and mask kept
#   uniform  plain mean of the renders, no mask; trajectory free
#   full     plain mean, no mask, trajectory through the given pose

VARIANT=$1
PORT=$2

RUNS=<ws>/runs
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$RUNS/como_20261208/blurfactory_cd_phys_$VARIANT
STOP_ITERATION=16000

case "$VARIANT" in
  anchor)  export PHYS_ANCHOR=1 ;;
  uniform) export PHYS_UNIFORM=1 PHYS_NO_MASK=1 ;;
  full)    export PHYS_UNIFORM=1 PHYS_NO_MASK=1 PHYS_ANCHOR=1 ;;
  *) echo "unknown variant: $VARIANT"; exit 1 ;;
esac

if [ -e "$OUT" ]; then
  echo "$OUT exists already; remove it by hand to rerun"
  exit 1
fi
mkdir -p "$OUT"
cd <ws>/third_party/CoMoGaussian || exit 1

STOP_AFTER=$STOP_ITERATION "$PYTHON" train_phys.py \
  -s "$DATA/blurfactory" -m "$OUT/model" --eval -r 1 --port "$PORT" \
  --test_iterations 4000 8000 12000 16000 \
  --save_iterations 4000 8000 12000 16000 \
  > "$OUT/train.log" 2>&1

echo "blurfactory phys_$VARIANT stopped at $STOP_ITERATION, exit=$? $(date +%H:%M)" >> "$RUNS/driver_como.log"
