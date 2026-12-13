#!/bin/bash
# Baseline on the field's benchmark: plain SSS (no blur model) on the 5 Deblur-NeRF synthetic camera-motion scenes
# (Deblurring-3DGS release: COLMAP poses + points, 600 x 400, every 8th image = sharp test view). train.py prints the
# test PSNR at 30k; full metrics follow from a separate evaluation.
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_deblur.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_window
cd <ws>/sss
echo "start $(date +%H:%M)" >> $LOG
for s in blurcozy2room blurfactory blurpool blurtanabata blurwine; do
  out=$O/${s}_sss; [ -d $out/model/point_cloud/iteration_30000 ] && continue
  mkdir -p $out
  $PY train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 30000 --save_iterations 30000 > $out/train.log 2>&1
  echo "$s sss exit=$? $(grep -a 'ITER 30000\] Evaluating test' $out/train.log | sed 's/.*PSNR/PSNR/' | cut -c1-12) $(date +%H:%M)" >> $LOG
done
echo DEBLUR_BASE_DONE >> $LOG
