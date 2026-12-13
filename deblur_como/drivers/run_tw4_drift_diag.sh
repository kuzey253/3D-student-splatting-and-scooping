#!/bin/bash
# Diagnostic rerun (user OK 2026-12-09): CoMoGaussian + 4 windows on factory, CoMo's own pose copy.
# Purpose: find why this setup stalls 5 dB below the original. Same settings as the stopped run
# (como_20261208/blurfactory_tw4_cd); the only difference is that train_tw.py now saves the
# trajectory network next to every saved point cloud (every 4000 iterations).
# It writes to its own folder and is meant to be stopped by hand once enough checkpoints exist.

CODE_DIR=<ws>/third_party/CoMoGaussian
DATA=<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur/blurfactory
OUT=<ws>/runs/como_20261208/blurfactory_tw4_cd_diag
PYTHON=<conda>/envs/comogaussian/bin/python
LOG=<ws>/runs/driver_como.log

mkdir -p "$OUT"
cd "$CODE_DIR" || exit 1
TW_WINDOWS=4 "$PYTHON" train_tw.py -s "$DATA" -m "$OUT/model" --eval -r 1 --port 6073 > "$OUT/train.log" 2>&1
echo "blurfactory como+tw4_cd_diag train exit=$? $(date +%H:%M)" >> "$LOG"
