#!/bin/bash
# Night queue 2026-12-08/09 (goal: CoMoGaussian vs CoMoGaussian + window on the 5 synthetic scenes, then timings on an empty GPU).
# Lanes already running when this starts: chain_como.sh (tw4 factory, then original cozy2room + wine, port 6009),
# run_como_tw.sh 2733192 (tw4 tanabata + pool, port 6033), run_como_tw.sh 2733191 (tw2 factory, port 6032).
cd <ws>/runs
LOG=driver_como.log
waitpid() { while kill -0 $1 2>/dev/null; do sleep 30; done; }
( waitpid 2733192; TW_WINDOWS=4 PORT=6033 SCENES="blurcozy2room blurwine" ./run_como_tw.sh ) &
L1=$!
( waitpid 2733191; TW_WINDOWS=2 PORT=6032 SCENES="blurtanabata" ./run_como_tw.sh; TW_WINDOWS=1 PORT=6032 SCENES="blurfactory blurtanabata" ./run_como_tw.sh ) &
L2=$!
waitpid 2657771; wait $L1 $L2
echo "NIGHT quality runs done $(date +%H:%M)" >> $LOG
# Timings: factory, one run at a time, nothing else of ours on the GPU. Other users' GPU processes are logged before and after each run.
PY=<conda>/envs/comogaussian/bin/python; O=$PWD/como_20261208/timing
D=<ws>/data/deblur/deblur_dataset/synthetic_camera_motion_blur/blurfactory
mkdir -p $O; cd <ws>/third_party/CoMoGaussian
gpu() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';'; }
for arm in orig tw1 tw2 tw4; do
  out=$O/$arm; [ -f $out/done ] && continue
  rm -rf $out; mkdir -p $out; before=$(gpu)
  if [ $arm = orig ]; then
    /usr/bin/time -f "%e" -o $out/train_seconds $PY train.py -s $D -m $out/model --eval -r 1 --port 6041 > $out/train.log 2>&1
  else
    /usr/bin/time -f "%e" -o $out/train_seconds env TW_WINDOWS=${arm#tw} $PY train_tw.py -s $D -m $out/model --eval -r 1 --port 6041 > $out/train.log 2>&1
  fi
  rc=$?; [ $rc = 0 ] && touch $out/done
  echo "TIMING factory $arm exit=$rc $(tail -1 $out/train_seconds)s | gpu before: $before | gpu after: $(gpu) | $(grep 'ITER 40000' $out/model/psnr.txt | head -1)" >> <ws>/runs/$LOG
done
echo "NIGHT_DONE $(date +%H:%M)" >> <ws>/runs/$LOG
