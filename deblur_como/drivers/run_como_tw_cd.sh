#!/bin/bash
# run_como_tw_cd.sh = run_como_tw2.sh on CoMoGaussian's OWN data copy (their COLMAP poses); tag suffix _cd. User decision 2026-12-09: their pose copy is the standard.
# NUM_WARP=<n>: number of trajectory poses (default 9); TW_WINDOWS=8 needs NUM_WARP=17.
# run_como_tw2.sh = run_como_tw.sh + TW_GAMMA=1 option (linear-light formation, tag suffix g, scored with render_gamma.py). TW_GAMMA is inherited by train_tw.py from the environment.
# CoMoGaussian with OUR temporal window: train_tw.py = their train.py with the num_warp renders replaced by TW_WINDOWS window passes
# (rasterizer submodules/diff-gaussian-rasterization-tw). Everything else = their defaults (40k iterations, same trajectory network,
# pixel weights and mask). Scoring as run_como_repro.sh: raw (test poses as given) and aligned (their test-pose optimization).
R=<ws>/runs; PY=<conda>/envs/comogaussian/bin/python; O=$R/como_20261208; LOG=$R/driver_como.log
D=${DATA:-<ws>/data/deblur/comogaussian/dataset/synthetic_camera_motion_blur}; CD=${CD-_cd}
NW=${TW_WINDOWS:-4}; PORT=${PORT:-6031}; SFX=${TW_GAMMA:+g}; EXTRA=""; [ -n "$NUM_WARP" ] && EXTRA="--num_warp $NUM_WARP"; RENDER=render.py; [ -n "$TW_GAMMA" ] && RENDER=render_gamma.py
cd <ws>/third_party/CoMoGaussian
for s in ${SCENES:-blurfactory}; do
  out=$O/${s}_tw$NW$SFX$CD
  if [ ! -d $out/model/point_cloud/iteration_40000 ]; then
    rm -rf $out; mkdir -p $out
    /usr/bin/time -f "%e" -o $out/train_seconds env TW_WINDOWS=$NW $PY train_tw.py -s $D/$s -m $out/model --eval -r 1 --port $PORT $EXTRA > $out/train.log 2>&1
    echo "$s como+tw$NW$SFX$CD train exit=$? $(tail -1 $out/train_seconds)s $(date +%H:%M)" >> $LOG
  fi
  [ -d $out/model/point_cloud/iteration_40000 ] || continue
  $PY $RENDER -m $out/model --skip_train --skip_video --pose_optimize False > $out/render.log 2>&1
  echo "$s como+tw$NW$SFX$CD RESULT $(tr '\r' '\n' < $out/render.log | grep -E '^PSNR' | awk 'NR==1{printf "raw %.2f ",$3} NR==2{printf "aligned %.2f",$3}')" >> $LOG
done
echo "COMO_TW_DONE tw$NW$SFX" >> $LOG
