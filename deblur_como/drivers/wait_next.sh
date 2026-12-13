#!/bin/bash
# Wait (at most ~9.5 min) until driver_como.log gets a new line; print the new lines, or one progress line if none came.
L=<ws>/runs/driver_como.log; n0=$(wc -l < $L); t=0
while [ $t -lt 570 ] && [ "$(wc -l < $L)" -eq "$n0" ]; do sleep 15; t=$((t+15)); done
if [ "$(wc -l < $L)" -gt "$n0" ]; then date -u +%H:%M; tail -n +$((n0+1)) $L; else echo "$(date -u +%H:%M) no new line; free GPU MiB $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)"; fi
