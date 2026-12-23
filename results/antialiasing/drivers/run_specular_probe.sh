#!/bin/bash
# Specular zoom-in probe: train the given Blender scenes at 1/8 (exact pixel-area forward model, the "C" setting of
# run_zoomin.sh), then damp the high spherical-harmonic bands at render time and score the full-resolution test views.
# The full-resolution models of run_20261130_ms8 are scored the same way as the control.
#
#   bash run_specular_probe.sh drums materials

WORKSPACE=<ws>
RUNS=$WORKSPACE/runs
PYTHON=$WORKSPACE/.venv/bin/python
OUT=$RUNS/specular_20261217
LOG=$RUNS/driver_specular.log
DATA=$WORKSPACE/data/blender_ms
CONFIG=$RUNS/zoomin_20261202/blender.json
FULL_RES_RUN=$RUNS/run_20261130_ms8

export PYTHONPATH=$WORKSPACE/ext_window
cd $WORKSPACE/sss
mkdir -p $OUT

train_low_resolution() {
  local scene=$1
  local model=$OUT/${scene}_C/model
  if [ -d $model/point_cloud/iteration_30000 ]; then
    return
  fi
  TRAIN_DOWN=8 SS_TRAIN=1 $PYTHON scripts/zoomin_train.py \
    -s $DATA/$scene -m $model --config $CONFIG --eval --data_device cpu \
    --test_iterations 30000 --save_iterations 30000 > $OUT/${scene}_C.train.log 2>&1
  echo "specular $scene train exit=$?" >> $LOG
}

probe() {
  local label=$1
  local model=$2
  $PYTHON scripts/specular_sh_probe.py --model $model --out $OUT/$label.sh_probe.json > $OUT/$label.sh_probe.log 2>&1
  echo "specular $label probe exit=$?" >> $LOG
}

for scene in "$@"; do
  probe ${scene}_full $FULL_RES_RUN/${scene}_nu1e4/model
  train_low_resolution $scene
  probe ${scene}_C $OUT/${scene}_C/model
done
echo SPECULAR_DONE >> $LOG
