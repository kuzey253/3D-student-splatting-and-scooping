#!/bin/bash
# Footprint probe (scripts/group_footprint_probe.py) on the given Blender scenes, one after the other.
#   bash run_group_footprint.sh chair drums
WORKSPACE=<ws>
RUNS=$WORKSPACE/runs
OUT=$RUNS/group_footprint_20261222
export PYTHONPATH=$WORKSPACE/ext_window
export OMP_NUM_THREADS=2
cd $WORKSPACE/sss
mkdir -p $OUT

model_dir() {
  local model=$RUNS/run_20261130_ms8/$1_nu1e4/model
  if [ ! -d $model/point_cloud/iteration_30000 ]; then
    model=$RUNS/run_20261128_fixed_nu/$1_nu1e4/model
  fi
  echo $model
}

for scene in "$@"; do
  nice -n 10 taskset -c 16-23 $WORKSPACE/.venv/bin/python scripts/group_footprint_probe.py \
    --model $(model_dir $scene) --out $OUT/$scene.json --step 10 --train_step 10 --check > $OUT/$scene.log 2>&1
  echo "$scene exit=$? after ${SECONDS}s"
done
