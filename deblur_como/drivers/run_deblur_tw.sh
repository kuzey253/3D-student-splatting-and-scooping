#!/bin/bash
# One-pass temporal window (arm tw, ext_twindow build, checks passed 2026-12-05) on the 5 Deblur-NeRF synthetic scenes,
# same wrapper / config / learned camera motion as the ms arms.
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_deblur.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_twindow
cd <ws>/sss
for s in blurcozy2room blurfactory blurpool blurtanabata blurwine; do
  out=$O/${s}_tw; [ -d $out/model/point_cloud/iteration_30000 ] && continue
  rm -rf $out; mkdir -p $out
  /usr/bin/time -f "%e" -o $out/train_seconds env ARM=tw HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 30000 --save_iterations 30000 > $out/train.log 2>&1
  echo "$s tw exit=$? $(grep -a 'ITER 30000\] Evaluating test' $out/train.log | sed 's/.*PSNR/PSNR/' | cut -c1-12) $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
done
echo DEBLUR_TW_DONE >> $LOG
