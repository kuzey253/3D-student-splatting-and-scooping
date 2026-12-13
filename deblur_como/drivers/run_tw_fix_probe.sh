#!/bin/bash
# Probe runs for the scene-shift problem of CoMoGaussian + temporal window (factory, their pose copy).
# Each run stops itself after the save at 16k; raw test PSNR every 4k is in <out>/model/psnr.txt.
#
#   run_tw_fix_probe.sh nosharp     window passes only, no sharp render at the given pose   (TW_NO_SHARP=1)
#   run_tw_fix_probe.sh frominit    window training continued from the ORIGINAL training's 4k state
#   run_tw_fix_probe.sh both        both of the above

VARIANT=$1
RUNS=<ws>/runs
PYTHON=<conda>/envs/comogaussian/bin/python
DATA=<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur
ORIGINAL_STATE=$RUNS/como_20261208/blurfactory_cd_kerneldiag/model
OUT=$RUNS/como_20261208/blurfactory_tw4_cd_$VARIANT

case "$VARIANT" in
  nosharp)  export TW_NO_SHARP=1; PORT=6076 ;;
  frominit) export TW_INIT_MODEL=$ORIGINAL_STATE TW_INIT_ITER=4000; PORT=6077 ;;
  both)     export TW_NO_SHARP=1 TW_INIT_MODEL=$ORIGINAL_STATE TW_INIT_ITER=4000; PORT=6078 ;;
  *) echo "usage: $0 nosharp|frominit|both"; exit 1 ;;
esac
export TW_WINDOWS=4 TW_STOP_AFTER=16000

mkdir -p "$OUT"
cd <ws>/third_party/CoMoGaussian || exit 1
"$PYTHON" train_tw.py -s "$DATA/blurfactory" -m "$OUT/model" --eval -r 1 --port "$PORT" > "$OUT/train.log" 2>&1
echo "blurfactory tw4_cd_$VARIANT probe ended, exit=$? $(date +%H:%M)" >> "$RUNS/driver_como.log"
