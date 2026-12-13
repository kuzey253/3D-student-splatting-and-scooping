#!/bin/bash
# Our own code on the field's benchmark (Deblur-NeRF synthetic camera motion, 5 scenes): SSS + learned per-image camera
# motion (scripts/deblur_train.py), blurry image = mean of N sharp renders (ms5, then ms2, ms10). Reference numbers for the
# one-pass temporal window (arm tw), which is added to the queue by hand once its rasterizer build passes its checks.
R=<ws>/runs; PY=<ws>/.venv/bin/python; O=$R/deblur_20261204; LOG=$R/driver_deblur.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
export PYTHONPATH=<ws>/ext_window
cd <ws>/sss
echo "ms start $(date +%H:%M)" >> $LOG
for arm in ms5 ms2 ms10; do for s in blurcozy2room blurfactory blurpool blurtanabata blurwine; do
  out=$O/${s}_$arm; [ -d $out/model/point_cloud/iteration_30000 ] && continue
  rm -rf $out; mkdir -p $out
  /usr/bin/time -f "%e" -o $out/train_seconds env ARM=$arm HOLD=8 $PY scripts/deblur_train.py -s $D/$s -m $out/model --config $O/synth.json --eval --test_iterations 7000 30000 --save_iterations 30000 > $out/train.log 2>&1
  echo "$s $arm exit=$? $(grep -a 'ITER 30000\] Evaluating test' $out/train.log | sed 's/.*PSNR/PSNR/' | cut -c1-12) $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
done; done
echo DEBLUR_MS_DONE >> $LOG
