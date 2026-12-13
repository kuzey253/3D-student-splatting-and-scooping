#!/bin/bash
# CoMoGaussian with OUR temporal window: train_tw.py = their train.py with the num_warp renders replaced by TW_WINDOWS window passes
# (rasterizer submodules/diff-gaussian-rasterization-tw). Everything else = their defaults (40k iterations, same trajectory network,
# pixel weights and mask). Scoring as run_como_repro.sh: raw (test poses as given) and aligned (their test-pose optimization).
R=<ws>/runs; PY=<conda>/envs/comogaussian/bin/python; O=$R/como_20261208; LOG=$R/driver_como.log
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur
NW=${TW_WINDOWS:-4}; PORT=${PORT:-6031}
cd <ws>/third_party/CoMoGaussian
for s in ${SCENES:-blurfactory}; do
  out=$O/${s}_tw$NW
  if [ ! -d $out/model/point_cloud/iteration_40000 ]; then
    rm -rf $out; mkdir -p $out
    /usr/bin/time -f "%e" -o $out/train_seconds env TW_WINDOWS=$NW $PY train_tw.py -s $D/$s -m $out/model --eval -r 1 --port $PORT > $out/train.log 2>&1
    echo "$s como+tw$NW train exit=$? $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
  fi
  [ -d $out/model/point_cloud/iteration_40000 ] || continue
  $PY render.py -m $out/model --skip_train --skip_video --pose_optimize False > $out/render.log 2>&1
  echo "$s como+tw$NW RESULT $(tr '\r' '\n' < $out/render.log | grep -E '^PSNR' | awk 'NR==1{printf "raw %.2f ",$3} NR==2{printf "aligned %.2f",$3}')" >> $LOG
done
echo "COMO_TW_DONE tw$NW" >> $LOG
