#!/bin/bash
# M7 queue (after run_resume.sh): full-view CUDA evaluation of the 8 plain-trained models, then training with
# 1 window per pixel on all 8 scenes (+ evaluation), then with 4 windows. Sequential. Uses the M7 build in ext_window.
R=<ws>/runs
cd <ws>/sss; PY=../.venv/bin/python
export PYTHONPATH=<ws>/ext_window
export M0_MIP=<ws>/third_party/mip-splatting M0_ROOT=$R/run_20261130_ms8 M0_DATA=<ws>/data/blender_ms
M0=$M0_ROOT; LOG=$R/driver_window.log
SCENES="lego chair drums ficus hotdog materials mic ship"
base() { if [ "$1" = lego ]; then echo $R/run_20261128_fixed_nu/lego_nu1e4/model; else echo $M0/${1}_nu1e4/model; fi; }
until grep -q ALL_DONE $R/driver_adapt8.log; do sleep 30; done
for s in $SCENES; do
  $PY scripts/window_eval.py --model $(base $s) --out $M0/${s}_nu1e4/window_eval > $M0/${s}_nu1e4/window_eval.log 2>&1
  echo "$s base eval exit=$?" >> $LOG
done
for K in 1 4; do
  for s in $SCENES; do
    $PY scripts/colab/m0_pipeline.py --runs "${s}_w$K:$s:protocol=stmt,degree_lr=0,nu_degree=10000,mip_window=$K" >> $M0/pipeline_window.log 2>&1
    echo "$s w$K train exit=$?" >> $LOG
    $PY scripts/window_eval.py --model $M0/${s}_w$K/model --out $M0/${s}_w$K/window_eval > $M0/${s}_w$K/window_eval.log 2>&1
    echo "$s w$K eval exit=$?" >> $LOG
  done
  echo "W${K}_DONE" >> $LOG
done
echo ALL_DONE >> $LOG
