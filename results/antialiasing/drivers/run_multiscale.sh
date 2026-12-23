#!/bin/bash
# Multi-scale training on multi-scale Blender: 40% of the iterations at full resolution, 20% each at 1/2, 1/4, 1/8
# (training images box-downsampled after compositing, rendered with 4 windows). Evaluation: 200 test views, 4 scales.
#   bash run_multiscale.sh chair drums
WORKSPACE=<ws>
RUNS=$WORKSPACE/runs
PYTHON=$WORKSPACE/.venv/bin/python
OUT=$RUNS/multiscale_20261222
LOG=$RUNS/driver_multiscale.log
export PYTHONPATH=$WORKSPACE/ext_window
export OMP_NUM_THREADS=4
cd $WORKSPACE/sss

for scene in "$@"; do
  mkdir -p $OUT/$scene
  $PYTHON train.py -s $WORKSPACE/data/blender_ms/$scene -m $OUT/$scene/model \
    --config $OUT/blender_multiscale.json --eval \
    --test_iterations 30000 --save_iterations 30000 > $OUT/$scene/train.log 2>&1
  echo "$scene train exit=$? after ${SECONDS}s" >> $LOG
  $PYTHON scripts/window_eval.py --model $OUT/$scene/model --out $OUT/$scene/window_eval \
    --modes point w1 w4 ss > $OUT/$scene/window_eval.log 2>&1
  echo "$scene eval exit=$? after ${SECONDS}s" >> $LOG
done
echo "LANE_DONE $*" >> $LOG
