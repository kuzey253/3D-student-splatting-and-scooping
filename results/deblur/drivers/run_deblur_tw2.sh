#!/bin/bash
# Causal test 2026-12-05: factory with the exposure cut into 2 temporal windows (arm tw2, 2 passes).
# Prediction if the one-window residual at long blur is the cause of the tw drop: no fall after 7k, test PSNR near ms5 (22.41).
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_deblur.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_twindow
cd <ws>/sss
for s in blurfactory; do
  out=$O/${s}_tw2; [ -d $out/model/point_cloud/iteration_30000 ] && continue
  rm -rf $out; mkdir -p $out
  /usr/bin/time -f "%e" -o $out/train_seconds env ARM=tw2 HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 15000 30000 --save_iterations 30000 > $out/train.log 2>&1
  echo "$s tw2 exit=$? $(grep -a 'ITER 30000\] Evaluating test' $out/train.log | sed 's/.*PSNR/PSNR/' | cut -c1-12) $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
done
echo DEBLUR_TW2_DONE >> $LOG
