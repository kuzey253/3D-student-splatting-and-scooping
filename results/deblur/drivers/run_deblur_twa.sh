#!/bin/bash
# Adaptive temporal windows (arm twa): passes per image = ceil(median blur / 5 px), at most 8. 5 scenes, factory first.
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_deblur.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_twindow
cd <ws>/sss
for s in blurfactory blurcozy2room blurtanabata blurwine blurpool; do
  out=$O/${s}_twa; [ -d $out/model/point_cloud/iteration_30000 ] && continue
  rm -rf $out; mkdir -p $out
  /usr/bin/time -f "%e" -o $out/train_seconds env ARM=twa HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 15000 30000 --save_iterations 30000 > $out/train.log 2>&1
  echo "$s twa exit=$? $(grep -a 'ITER 30000\] Evaluating test' $out/train.log | sed 's/.*PSNR/PSNR/' | cut -c1-12) $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
done
echo DEBLUR_TWA_DONE >> $LOG
