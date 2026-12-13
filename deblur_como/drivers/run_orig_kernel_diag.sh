#!/bin/bash
# Diagnostic only: CoMoGaussian's ORIGINAL training on factory (their pose copy), with the
# trajectory network saved at 4k / 8k / 12k and the run stopped after 12k.
# Purpose: see where the original's learned trajectories sit relative to the given poses
# (third_party/CoMoGaussian/tw_shift_source_check.py --plain_passes).

RUNS=<ws>/runs
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
OUT=$RUNS/como_20261208/blurfactory_cd_kerneldiag
STOP_ITERATION=12000

mkdir -p "$OUT"
cd <ws>/third_party/CoMoGaussian || exit 1

STOP_AFTER=$STOP_ITERATION "$PYTHON" train_orig_keep_kernel.py \
  -s "$DATA/blurfactory" -m "$OUT/model" --eval -r 1 --port 6075 \
  --test_iterations 4000 8000 12000 \
  --save_iterations 4000 8000 12000 \
  > "$OUT/train.log" 2>&1

echo "blurfactory original (kernel diag) stopped at $STOP_ITERATION, exit=$? $(date +%H:%M)" >> "$RUNS/driver_como.log"
