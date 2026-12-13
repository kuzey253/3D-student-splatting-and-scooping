#!/bin/bash
# Linear-light diagnostic on the other four synthetic scenes, next to default runs of the same length (16k).
# Factory is done (run_linear_probe.sh, two repeats). Default cozy2room at 16k exists already
# (fewer_views/blurcozy2room_step1: 33.23), so default runs are made for tanabata, wine and pool only.
# Runs go one after another; results are appended to driver_como.log as "linear ..." and "num_poses ... 9 ...".

RUNS=<ws>/runs
PORT=6110

for SCENE in blurtanabata blurwine blurpool blurcozy2room; do
  bash "$RUNS/run_linear_probe.sh" "$SCENE" 1 "$PORT"
done

for SCENE in blurtanabata blurwine blurpool; do
  bash "$RUNS/run_num_poses_probe.sh" "$SCENE" 9 "$PORT"
done

echo "LINEAR_ALL_SCENES_DONE $(date +%H:%M)" >> "$RUNS/driver_como.log"
