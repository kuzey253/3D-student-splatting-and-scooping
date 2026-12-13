#!/bin/bash
# Waits until the diagnostic run (run_tw4_drift_diag.sh) has written its 12000-iteration
# checkpoint, measures the trajectory offsets at 8000 and 12000, then stops that training.
# Output: runs/como_20261208/diag/drift_tw4_cd_diag.txt

RUN=<ws>/runs/como_20261208/blurfactory_tw4_cd_diag
CODE_DIR=<ws>/third_party/CoMoGaussian
PYTHON=<conda>/envs/comogaussian/bin/python
REPORT=<ws>/runs/como_20261208/diag/drift_tw4_cd_diag.txt
LAST_KERNEL=$RUN/model/point_cloud/iteration_12000/como_kernel.pth

training_pid() {
  pgrep -f "train_tw.py .*blurfactory_tw4_cd_diag/model" | head -1
}

until [ -f "$LAST_KERNEL" ] || [ -z "$(training_pid)" ]; do
  sleep 20
done

cd "$CODE_DIR" || exit 1
: > "$REPORT"
for iteration in 4000 8000 12000; do
  [ -f "$RUN/model/point_cloud/iteration_$iteration/como_kernel.pth" ] || continue
  echo "== iteration $iteration" >> "$REPORT"
  TW_WINDOWS=4 "$PYTHON" tw_drift_check.py -m "$RUN/model" --iteration "$iteration" 2>&1 \
    | grep -E "^view|ALL VIEWS|Traceback|Error" >> "$REPORT"
done
grep PSNR "$RUN/model/psnr.txt" >> "$REPORT"

pid=$(training_pid)
if [ -n "$pid" ]; then
  kill "$pid"
fi
grep -E "==|ALL VIEWS|PSNR" "$REPORT"
