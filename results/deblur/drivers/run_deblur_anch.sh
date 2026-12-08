#!/bin/bash
# Anchored variant: curved trajectory with its mid point pinned to the dataset pose, so RAW test scores are valid (CoMoGaussian paper protocol).
# with the rivals' test-pose alignment (deblur_testpose_eval.py). Usage: run_deblur_fair.sh <arm> <K>   -> dirs <scene>_<arm>_freeK<K>
ARM=$1; K=$2; TAG=${ARM}_anchK$K
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_fair.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_twindow
cd <ws>/sss
for s in blurcozy2room blurfactory blurtanabata blurwine blurpool; do
  out=$O/${s}_$TAG
  if [ ! -d $out/model/point_cloud/iteration_30000 ]; then
    rm -rf $out; mkdir -p $out
    /usr/bin/time -f "%e" -o $out/train_seconds env ARM=$ARM POSE_FREE=1 POSE_ANCHOR=1 POSE_K=$K HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 30000 --save_iterations 30000 > $out/train.log 2>&1
    echo "$s $TAG train exit=$? $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
  fi
  [ -d $out/model/point_cloud/iteration_30000 ] || continue
  for w in "" 1; do
    echo "$s $TAG $(env HOLD=8 TP_STEPS=1500 TP_LR=2e-3 TP_WINDOW=$w $PY scripts/deblur_testpose_eval.py $out/model 2>&1 | grep RESULT)" >> $LOG
  done
done
echo "FAIR_DONE $TAG" >> $LOG
