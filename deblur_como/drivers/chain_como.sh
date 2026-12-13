#!/bin/bash
# After the running reproduction queue: wait for GPU memory, then CoMo + 4 windows on factory, then the two reproduction scenes that never started.
cd <ws>/runs
while kill -0 2548564 2>/dev/null; do sleep 30; done
ok=0; while [ $ok -lt 3 ]; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); if [ "$f" -ge 7000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
TW_WINDOWS=4 SCENES=blurfactory ./run_como_tw.sh
SCENES="blurcozy2room blurwine" ./run_como_repro.sh
