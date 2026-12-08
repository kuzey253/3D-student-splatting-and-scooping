#!/bin/bash
# One-factor-at-a-time ablation around the fair setup (twa, free poses, K=4, TW_PX=5, POSE_LR=1e-3, cap 300k),
# on two tuning scenes (cozy2room = short blur, factory = long blur). Results -> driver_abl.log
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_abl.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_twindow
cd <ws>/sss
one() {  # tag K TW_PX POSE_LR config
  for s in blurcozy2room blurfactory; do
    out=$O/abl/${s}_$1
    if [ ! -d $out/model/point_cloud/iteration_30000 ]; then
      rm -rf $out; mkdir -p $out
      /usr/bin/time -f "%e" -o $out/train_seconds env ARM=twa POSE_FREE=1 POSE_K=$2 TW_PX=$3 POSE_LR=$4 HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/$5 --eval --test_iterations 30000 --save_iterations 30000 > $out/train.log 2>&1
      echo "$s $1 train exit=$? $(tail -1 $out/train_seconds)s passes $(tr '\r' '\n' < $out/train.log | grep -oE 'mean passes so far [0-9.]+' | tail -1 | grep -oE '[0-9.]+$') $(date +%H:%M)" >> $LOG
    fi
    [ -d $out/model/point_cloud/iteration_30000 ] || continue
    echo "$s $1 $(env HOLD=8 TP_STEPS=1500 TP_LR=2e-3 TP_WINDOW=1 $PY scripts/deblur_testpose_eval.py $out/model 2>&1 | grep RESULT)" >> $LOG
  done
}
one px3      4 3 1e-3 synth.json
one K2       2 5 1e-3 synth.json
one plr3e-3  4 5 3e-3 synth.json
one plr3e-4  4 5 3e-4 synth.json
one px8      4 8 1e-3 synth.json
one K6       6 5 1e-3 synth.json
one cap600k  4 5 1e-3 synth_cap600k.json
echo ABL_DONE >> $LOG
