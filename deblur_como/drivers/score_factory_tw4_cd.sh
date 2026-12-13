#!/bin/bash
# The scene loop of run_como_tw_cd.sh was stopped (user cancelled cozy2room, tanabata, wine).
# This waits for the still-running factory training, then scores it with the same driver.
# The driver skips training when the final checkpoint exists, so it only renders and logs.
TRAINING_PID=2990307
CHECKPOINT=<ws>/runs/como_20261208/blurfactory_tw4_cd/model/point_cloud/iteration_40000

cd <ws>/runs
while kill -0 "$TRAINING_PID" 2>/dev/null; do
  sleep 30
done
if [ -d "$CHECKPOINT" ]; then
  TW_WINDOWS=4 PORT=6072 SCENES="blurfactory" ./run_como_tw_cd.sh
else
  echo "blurfactory como+tw4_cd training ended without a final checkpoint $(date +%H:%M)" >> driver_como.log
fi
