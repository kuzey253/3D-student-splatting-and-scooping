#!/bin/bash
# Start the per-pixel-weights queue once the GPU has at least 9 GB free on three checks one minute apart.
ok=0
while [ $ok -lt 3 ]; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$f" -ge 9000 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 60
done
cd <ws>/runs && exec ./run_deblur_pixw.sh
