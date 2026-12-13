#!/bin/bash
# run_como_repro_cd.sh = run_como_repro.sh on CoMoGaussian's OWN data copy (their COLMAP; images are byte-identical to ours, sparse/ differs in 4 of 5 scenes). Tag suffix _cd.
# Reproduce CoMoGaussian (official code, third_party/CoMoGaussian, commit cd6d536 + two missing #include lines) on the Deblur-NeRF synthetic scenes,
# their defaults (40k iterations, 9 poses), our copy of the data. Scoring: both prints of render.py, before (raw) and after (aligned) its test-pose optimization.
R=<ws>/runs; PY=<conda>/envs/comogaussian/bin/python; O=$R/como_20261208; LOG=$R/driver_como.log
D=${DATA:-<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur}; SFX=${SFX:-_cd}; PORT=${PORT:-6071}
cd <ws>/third_party/CoMoGaussian
for s in ${SCENES:-blurfactory}; do
  out=$O/$s$SFX
  if [ ! -d $out/model/point_cloud/iteration_40000 ]; then
    rm -rf $out; mkdir -p $out
    /usr/bin/time -f "%e" -o $out/train_seconds $PY train.py -s $D/$s -m $out/model --eval -r 1 --port $PORT > $out/train.log 2>&1
    echo "$s como$SFX train exit=$? $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
  fi
  [ -d $out/model/point_cloud/iteration_40000 ] || continue
  $PY render.py -m $out/model --skip_train --skip_video --pose_optimize False > $out/render.log 2>&1  # the README flag; argparse type=bool reads "False" as True, so test poses ARE optimized
  echo "$s como$SFX RESULT $(tr '\r' '\n' < $out/render.log | grep -E '^PSNR' | awk 'NR==1{printf "raw %.2f ",$3} NR==2{printf "aligned %.2f",$3}')" >> $LOG
done
echo "COMO_DONE" >> $LOG
