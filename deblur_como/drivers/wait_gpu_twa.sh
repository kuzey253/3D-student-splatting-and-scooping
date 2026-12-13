#!/bin/bash
# Relaunch factory twa once the GPU has at least 8 GB free (other projects' jobs fill it; never touch them).
while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 8000 ]; do sleep 120; done
<ws>/runs/run_deblur_twa.sh
