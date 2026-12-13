#!/bin/bash
# Trajectory from a small network on a per-image embedding (POSE_NET=1) instead of free control offsets; everything else = twa_anchK4_gamma.
# GAMMA=1: scene in linear radiance, gamma 2.2 after the exposure average. Prediction: brightness bias -> ~0, PSNR up on factory + cozy2room.
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_fair.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export POSE_LR=1e-4 PYTHONPATH=<ws>/ext_twindow GAMMA=1
cd <ws>/sss
TAG=twa_anchK4_gamma_net_lr1e4
for s in ${SCENES:-blurcozy2room}; do
  out=$O/${s}_$TAG
  if [ ! -d $out/model/point_cloud/iteration_30000 ]; then
    rm -rf $out; mkdir -p $out
    /usr/bin/time -f "%e" -o $out/train_seconds env ARM=twa POSE_FREE=1 POSE_ANCHOR=1 POSE_NET=1 POSE_K=4 HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 30000 --save_iterations 30000 > $out/train.log 2>&1
    echo "$s $TAG train exit=$? $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
  fi
  [ -d $out/model/point_cloud/iteration_30000 ] || continue
  echo "$s $TAG $(env HOLD=8 TP_STEPS=1500 TP_LR=2e-3 TP_WINDOW=1 $PY scripts/deblur_testpose_eval.py $out/model 2>&1 | grep RESULT)" >> $LOG
done
echo "FAIR_DONE $TAG" >> $LOG
