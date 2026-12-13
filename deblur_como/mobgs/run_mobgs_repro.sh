#!/bin/bash
# Reproduce MoBGS (official code, third_party/MoBGS, commit 0a1e0d3, unmodified) on its
# preprocessed Stereo Blur data, with the commands of its README (train, eval, metrics).
#
#   SCENES="seesaw street" ./run_mobgs_repro.sh
#
# Outputs: runs/mobgs_20261209/output/<scene>  (MoBGS writes to ./output, which is a link to it)
# Log:     one "mobgs <scene> ..." line per step in runs/mobgs_20261209/driver_mobgs.log

RUN_DIR=<ws>/runs/mobgs_20261209
CODE_DIR=<ws>/third_party/MoBGS
DATA_DIR=<ws>/data/dynblur/mobgs/stereo_unzipped
PYTHON=<conda>/envs/mobgs/bin/python
LOG=$RUN_DIR/driver_mobgs.log
PORT=${PORT:-6081}
ITERATIONS=10000

mkdir -p "$RUN_DIR/output"
[ -e "$CODE_DIR/output" ] || ln -s "$RUN_DIR/output" "$CODE_DIR/output"
cd "$CODE_DIR" || exit 1

for scene in ${SCENES:-seesaw}; do
  scene_data=$DATA_DIR/$scene/dense/
  config=arguments/stereo/$scene.py
  checkpoint=output/$scene/point_cloud/iteration_$ITERATIONS
  scene_logs=$RUN_DIR/logs/$scene
  mkdir -p "$scene_logs"

  if [ ! -d "$checkpoint" ]; then
    /usr/bin/time -f "%e" -o "$scene_logs/train_seconds" \
      "$PYTHON" train.py -s "$scene_data" --port "$PORT" --expname "$scene" --configs "$config" \
      > "$scene_logs/train.log" 2>&1
    echo "mobgs $scene train exit=$? $(tail -1 "$scene_logs/train_seconds")s $(date +%H:%M)" >> "$LOG"
  fi
  [ -d "$checkpoint" ] || continue

  "$PYTHON" eval.py -s "$scene_data" --port "$PORT" --expname "$scene" --configs "$config" \
    --checkpoint "$checkpoint" > "$scene_logs/eval.log" 2>&1
  echo "mobgs $scene eval exit=$?" >> "$LOG"

  "$PYTHON" metrics.py --datadir "$scene_data" --scene_name "$scene" --output_dir output \
    > "$scene_logs/metrics.log" 2>&1
  echo "mobgs $scene METRICS exit=$? $(tail -3 "$scene_logs/metrics.log" | tr '\n' ' ')" >> "$LOG"
done
echo "MOBGS_DONE $(date +%H:%M)" >> "$LOG"
